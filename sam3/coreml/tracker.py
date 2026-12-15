# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Core ML components for the SAM 3.1 multiplex tracker."""

from copy import deepcopy

import torch
from sam3.model.decoder import (
    SimpleRoPEAttention,
    TransformerEncoderDecoupledCrossAttention,
)
from sam3.model.memory import SimpleMaskEncoder
from sam3.sam.rope import apply_rotary_enc_real
from torch import nn
from torch.nn.functional import scaled_dot_product_attention


class _FeatureProjections(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.level0 = decoder.conv_s0
        self.level1 = decoder.conv_s1

    def forward(self, level0, level1):
        return self.level0(level0), self.level1(level1)


class _InteractionHead(nn.Module):
    def __init__(self, prompt_encoder, decoder, multimask_output):
        super().__init__()
        self.prompt_encoder = prompt_encoder
        self.decoder = decoder
        self.multimask_output = multimask_output

    def forward(self, frame, level0, level1, coords, labels, mask=None):
        encoder = self.prompt_encoder
        sparse = encoder._embed_points(coords, labels, pad=False)
        if mask is None:
            dense = encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                coords.shape[0], -1, *encoder.image_embedding_size
            )
        else:
            dense = encoder._embed_masks(mask)
        return self.decoder(
            image_embeddings=frame,
            image_pe=encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=self.multimask_output,
            repeat_image=True,
            high_res_features=[level0, level1],
        )


class _PropagationHead(nn.Module):
    def __init__(self, decoder, multimask_output):
        super().__init__()
        self.decoder = decoder
        self.multimask_output = multimask_output

    def forward(self, frame, position, level0, level1, output_embeddings):
        out = self.decoder(
            image_embeddings=frame,
            image_pe=position,
            multimask_output=self.multimask_output,
            high_res_features=[level0, level1],
            extra_per_object_embeddings=output_embeddings,
        )
        return (
            out["masks"],
            out["iou_pred"],
            out["sam_tokens_out"],
            out["object_score_logits"],
        )


class _MemoryEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, frame, masks):
        masks = self.encoder.mask_downsampler.encoder(masks)
        return self.encoder.fuse_features(frame, masks)


class _RealRoPEAttention(SimpleRoPEAttention):
    """Apply the same rotation without complex buffers or in-place writes in the trace."""

    def __init__(self, attention):
        nn.Module.__init__(self)
        self.num_heads = attention.num_heads
        self.repeat_freqs_k = attention.rope_k_repeat
        self.register_buffer("freqs_real", attention.freqs_cis.real.contiguous())
        self.register_buffer("freqs_imag", attention.freqs_cis.imag.contiguous())

    def forward(self, q, k, v, num_k_exclude_rope=0):
        batch, query_length, channels = q.shape
        key_length = k.shape[1]
        q = q.reshape(batch, query_length, self.num_heads, -1).transpose(1, 2)
        k = k.reshape(batch, key_length, self.num_heads, -1).transpose(1, 2)
        v = v.reshape(batch, key_length, self.num_heads, -1).transpose(1, 2)
        spatial_key_length = key_length - num_k_exclude_rope
        q, spatial_keys = apply_rotary_enc_real(
            q,
            k[:, :, :spatial_key_length],
            self.freqs_real,
            self.freqs_imag,
            repeat_freqs_k=self.repeat_freqs_k,
        )
        if num_k_exclude_rope:
            k = torch.cat((spatial_keys, k[:, :, spatial_key_length:]), dim=2)
        else:
            k = spatial_keys
        out = scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).reshape(batch, query_length, channels)


class _MemoryAttention(nn.Module):
    def __init__(self, encoder, has_pointers):
        super().__init__()
        self.encoder = encoder
        self.has_pointers = has_pointers

    def forward(
        self, image, src, memory_image, memory, src_pos, memory_image_pos, memory_pos
    ):
        pointer_tokens = (
            memory.shape[0] - memory_image.shape[0] if self.has_pointers else 0
        )
        return self.encoder(
            image=image,
            src=src,
            memory_image=memory_image,
            memory=memory,
            src_pos=src_pos,
            memory_image_pos=memory_image_pos,
            memory_pos=memory_pos,
            num_obj_ptr_tokens=pointer_tokens,
        )["memory"]


class _Tracker:
    def __init__(self, model, runtime):
        self.runtime = runtime
        self.interactive_projections = _FeatureProjections(
            model.interactive_sam_mask_decoder
        ).eval()
        self.propagation_projections = _FeatureProjections(
            model.sam_mask_decoder
        ).eval()
        self.prompt_encoder = model.interactive_sam_prompt_encoder
        self.interactive_decoder = model.interactive_sam_mask_decoder
        self.propagation_decoder = model.sam_mask_decoder
        self.memory_encoder = _MemoryEncoder(model.maskmem_backbone).eval()
        self.memory_attention = deepcopy(model.transformer.encoder)
        self.max_cond_frames = model.max_cond_frames_in_attn
        self.max_recent_frames = model.num_maskmem - 1
        self.max_recent_pointers = model.max_obj_ptrs_in_encoder - 1
        self.bucket_size = model.multiplex_count
        for layer in self.memory_attention.layers:
            layer.self_attention_rope = _RealRoPEAttention(layer.self_attention_rope)
            layer.cross_attention_rope = _RealRoPEAttention(layer.cross_attention_rope)

    def project_features(self, level0, level1, *, interactive):
        if interactive:
            name, module = "tracker_interactive_fpn", self.interactive_projections
        else:
            name, module = "tracker_propagation_fpn", self.propagation_projections
        return self.runtime.run(name, module, (level0, level1))

    def interact(self, frame, high_res, coords, labels, mask, multimask):
        output = "multiple" if multimask else "single"
        prompt = "mask" if mask is not None else "points"
        # Core ML inputs cannot be empty when a user clears the last point.
        coords = torch.cat((coords, coords.new_zeros((coords.shape[0], 1, 2))), dim=1)
        padding = torch.full(
            (labels.shape[0], 1), -1, dtype=torch.int32, device=labels.device
        )
        labels = torch.cat((labels, padding), dim=1)
        inputs = (frame, *high_res, coords, labels)
        if mask is not None:
            inputs = (*inputs, mask)
        module = _InteractionHead(
            self.prompt_encoder, self.interactive_decoder, multimask
        )
        return self.runtime.run(
            f"tracker_interaction_{prompt}_{output}", module.eval(), inputs
        )

    def propagate(self, frame, position, high_res, output_embeddings, multimask):
        output = "multiple" if multimask else "single"
        module = _PropagationHead(self.propagation_decoder, multimask)
        return self.runtime.run(
            f"tracker_propagation_{output}",
            module.eval(),
            (frame, position, *high_res, output_embeddings),
        )

    def encode_memory(self, frame, masks):
        encoder = self.memory_encoder.encoder
        masks = encoder.mask_downsampler.resize(masks)
        (features,) = self.runtime.run(
            "tracker_memory_encoder", self.memory_encoder, (frame, masks)
        )
        return {
            "vision_features": features,
            "vision_pos_enc": [encoder.position_encoding(features).to(features.dtype)],
        }

    def attend(
        self,
        image,
        src,
        memory_image,
        memory,
        src_pos,
        memory_image_pos,
        memory_pos,
        pointer_tokens,
    ):
        if memory.shape[0] - memory_image.shape[0] != pointer_tokens:
            raise ValueError("SAM 3.1 memory does not match the object pointer count")
        dynamic_shapes = None
        if self.max_cond_frames >= 0:
            # A layer sees complete spatial grids followed by unrotated pointer tokens.
            spatial = (
                image.shape[0],
                image.shape[0] * (self.max_cond_frames + self.max_recent_frames),
            )
            total = spatial
            if pointer_tokens:
                total = (
                    spatial[0] + self.bucket_size,
                    spatial[1]
                    + self.bucket_size
                    * (self.max_cond_frames + self.max_recent_pointers),
                )
            dynamic_shapes = {
                2: {0: spatial},
                3: {0: total},
                5: {0: spatial},
                6: {0: total},
            }
        module = _MemoryAttention(self.memory_attention, bool(pointer_tokens))
        (features,) = self.runtime.run(
            "tracker_memory_attention",
            module.eval(),
            (image, src, memory_image, memory, src_pos, memory_image_pos, memory_pos),
            dynamic_shapes=dynamic_shapes,
        )
        return features


def install_tracker(tracker_model, runtime):
    """Route learned tensor operations while preserving the predictor's session state."""
    if (
        tracker_model.training
        or tracker_model.device.type != "cpu"
        or not tracker_model.save_image_features
        or tracker_model.share_necks
        or not tracker_model.use_high_res_features_in_sam
        or not tracker_model.add_output_suppression_embeddings
        or not isinstance(tracker_model.maskmem_backbone, SimpleMaskEncoder)
        or not isinstance(
            tracker_model.transformer.encoder, TransformerEncoderDecoupledCrossAttention
        )
    ):
        raise ValueError(
            "Core ML requires the SAM 3.1 multiplex tracker in CPU eval mode"
        )
    tracker_model._coreml_tracker = _Tracker(tracker_model, runtime)
