# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Tensor boundaries for the SAM 3.1 Core ML detector."""

from copy import copy

import torch

from sam3.model.data_misc import NestedTensor
from sam3.model.sam3_image import Sam3Image
from sam3.model.vl_combiner import SAM3VLBackboneTri
from torch import nn


def install_detector(detector, runtime):
    if detector.training or detector.device.type != "cpu":
        raise ValueError("Core ML detector inference requires a CPU eval model")
    if not isinstance(detector.backbone, SAM3VLBackboneTri):
        raise ValueError("Core ML requires the SAM 3.1 tri-neck detector")
    detector._coreml_runtime = runtime
    detector.backbone._coreml_runtime = runtime
    detector.backbone.language_backbone._coreml_runtime = runtime


class _VisionStem(nn.Module):
    def __init__(self, trunk):
        super().__init__()
        self.trunk = trunk

    def forward(self, image):
        return self.trunk._embed(image)[0]


class _VisionProjections(nn.Module):
    def __init__(self, projections):
        super().__init__()
        self.projections = nn.ModuleList(projections)

    def forward(self, feature):
        return tuple(conv(feature) for levels in self.projections for conv in levels)


def encode_vision(
    backbone, runtime, samples, need_sam3, need_interactive, need_propagation
):
    if samples.ndim != 4 or samples.shape[1:] != (3, 1008, 1008):
        raise ValueError("Core ML SAM 3.1 expects normalized 1008 × 1008 RGB frames")

    neck = backbone.vision_backbone
    streams = [
        (key, convs)
        for keep, key, convs in (
            (need_sam3, "sam3", neck.convs),
            (need_interactive, "interactive", neck.interactive_convs),
            (need_propagation, "sam2_backbone_out", neck.propagation_convs),
        )
        if keep
    ]
    if not streams:
        return {}

    trunk = neck.trunk
    stem = _VisionStem(trunk).eval()
    stops = [index + 1 for index in trunk.full_attn_ids]
    # Keep each native ViT graph within the compiler's working set.
    groups = [
        (
            f"detector_vision_blocks_{start:02}_{stop:02}",
            nn.Sequential(
                *trunk.blocks[start:stop],
                *([trunk.ln_post] if stop == stops[-1] else []),
            ).eval(),
        )
        for start, stop in zip([0, *stops[:-1]], stops)
    ]
    projections = _VisionProjections([convs for _, convs in streams]).eval()
    name = "detector_vision_neck_" + "_".join(key for key, _ in streams)
    features = []
    for sample in samples.split(1):
        (feature,) = runtime.run("detector_vision_stem", stem, (sample,))
        for group_name, group in groups:
            (feature,) = runtime.run(group_name, group, (feature,))
        features.append(runtime.run(name, projections, (feature.permute(0, 3, 1, 2),)))
    result = {}
    start = 0
    for key, convs in streams:
        end = start + len(convs)
        end_with_scalp = end - backbone.scalp
        levels = (
            list(features[0][start:end_with_scalp])
            if len(features) == 1
            else [
                torch.cat(batches, dim=0)
                for batches in zip(*(batch[start:end_with_scalp] for batch in features))
            ]
        )
        stream_data = {
            "vision_features": levels[-1],
            "vision_mask": None,
            "vision_pos_enc": [
                neck.position_encoding(level).to(level.dtype) for level in levels
            ],
            "backbone_fpn": [NestedTensor(level, None) for level in levels],
        }
        if key == "sam3":
            result.update(stream_data)
        else:
            result[key] = stream_data
        start = end
    return result


class _TextEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, tokens):
        return self.encoder.encode_tokens(tokens)


def encode_text(encoder, runtime, tokenized):
    wrapper = _TextEncoder(encoder).eval()
    encoded = [
        runtime.run("detector_text", wrapper, (tokens.to(torch.int32),))
        for tokens in tokenized.split(1)
    ]
    return tuple(torch.cat(batches, dim=1) for batches in zip(*encoded))


class _GeometryEncoder(nn.Module):
    def __init__(self, encoder, has_points, has_boxes):
        super().__init__()
        self.geometry = encoder
        self.has_points = has_points
        self.has_boxes = has_boxes

    def forward(self, visual, positions, *inputs):
        parts = []
        if self.has_points:
            features, points, labels, *inputs = inputs
            point_tokens, _ = self.geometry._encode_points(
                points, None, labels, features
            )
            parts.append(point_tokens)
        if self.has_boxes:
            boxes, labels, samples = inputs
            box_tokens, _ = self.geometry._encode_boxes(
                boxes, None, labels, None, box_samples=samples
            )
            parts.append(box_tokens)
        parts.append(self.geometry.cls_embed.weight[:, None])
        embeds = torch.cat(parts, dim=0)
        mask = torch.zeros((1, embeds.size(0)), dtype=torch.bool, device=visual.device)
        return self.geometry._project_and_encode(embeds, mask, visual, positions)


def encode_geometry(geometry, runtime, prompt, features, positions, image_size):
    geometry_batches = []
    for row in range(features.size(1)):
        visual = features[:, row : row + 1]
        visual_pos = positions[:, row : row + 1]
        points = prompt.point_embeddings[~prompt.point_mask[row], row : row + 1]
        point_labels = prompt.point_labels[~prompt.point_mask[row], row : row + 1]
        boxes = prompt.box_embeddings[~prompt.box_mask[row], row : row + 1]
        box_labels = prompt.box_labels[~prompt.box_mask[row], row : row + 1]
        has_points = points.size(0) > 0
        has_boxes = boxes.size(0) > 0
        inputs = (visual, visual_pos)
        if has_points or has_boxes:
            (normalized,) = runtime.run(
                "detector_geometry_norm", geometry.img_pre_norm, (visual,)
            )
            spatial = normalized.permute(1, 2, 0).reshape(
                1, geometry.d_model, *image_size
            )
            if has_points:
                inputs += (spatial, points, point_labels.to(torch.int32))
            if has_boxes:
                # RoIAlign's adaptive sampling has no equivalent Core ML operation.
                samples = geometry._pool_boxes(boxes, spatial)
                inputs += (boxes, box_labels.to(torch.int32), samples)
        wrapper = _GeometryEncoder(geometry, has_points, has_boxes).eval()
        name = f"detector_geometry_points{int(has_points)}_boxes{int(has_boxes)}"
        (embedding,) = runtime.run(name, wrapper, inputs)
        geometry_batches.append(embedding)

    # Core ML encodes each prompt independently. Restore the model's batch padding.
    lengths = [embed.size(0) for embed in geometry_batches]
    max_len = max(lengths)
    padded = [
        nn.functional.pad(embed, (0, 0, 0, 0, 0, max_len - length))
        for embed, length in zip(geometry_batches, lengths)
    ]
    mask = (
        torch.arange(max_len, device=features.device)
        >= torch.tensor(lengths, device=features.device)[:, None]
    )
    return torch.cat(padded, dim=1), mask


class _GroundEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, image, pos, prompt, mask):
        memory = self.encoder(
            src=[image.flatten(2).permute(2, 0, 1)],
            src_pos=[pos.flatten(2).permute(2, 0, 1)],
            prompt=prompt,
            prompt_pos=torch.zeros_like(prompt),
            prompt_key_padding_mask=mask.bool(),
            feat_sizes=[image.shape[-2:]],
        )
        return memory["memory"], memory["pos_embed"]


_DECODE_KEYS = (
    "presence_feats",
    "queries",
    "presence_logit_dec",
    "pred_logits",
    "pred_boxes",
    "pred_boxes_xyxy",
)


class _GroundDecoder(nn.Module):
    _update_scores_and_boxes = Sam3Image._update_scores_and_boxes

    def __init__(self, detector, spatial_shape):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.decoder = detector.transformer.decoder
        self.dot_prod_scoring = detector.dot_prod_scoring
        self.use_dot_prod_scoring = detector.use_dot_prod_scoring
        self.supervise_joint_box_scores = detector.supervise_joint_box_scores
        self.detach_presence_in_joint_score = detector.detach_presence_in_joint_score
        self.spatial_shape = tuple(spatial_shape)

    def forward(self, memory, position, prompt, mask):
        out, hidden = Sam3Image._run_decoder(
            self,
            pos_embed=position,
            memory=memory,
            src_mask=None,
            out={},
            prompt=prompt,
            prompt_mask=mask.bool(),
            encoder_out={
                "level_start_index": torch.zeros(
                    1, dtype=torch.long, device=memory.device
                ),
                "spatial_shapes": torch.tensor(
                    [self.spatial_shape], device=memory.device
                ),
                "valid_ratios": torch.ones(
                    (1, 1, 2), device=memory.device, dtype=memory.dtype
                ),
            },
        )
        return (*(out[key] for key in _DECODE_KEYS), hidden)


class _GroundSegmentation(nn.Module):
    def __init__(self, segmentation):
        super().__init__()
        self.segmentation = copy(segmentation)
        # Activation checkpointing inserts a training-only autograd Python op.
        self.segmentation.act_ckpt = False

    def forward(self, fine, middle, coarse, hidden, memory, prompt, mask):
        result = self.segmentation(
            backbone_feats=[fine, middle, coarse],
            obj_queries=hidden,
            image_ids=torch.zeros(1, dtype=torch.long, device=fine.device),
            encoder_hidden_states=memory,
            prompt=prompt,
            prompt_mask=mask.bool(),
        )
        return result["pred_masks"], result["semantic_seg"]


def ground(detector, runtime, backbone_out, image_ids, prompts, masks):
    if backbone_out.get("id_mapping") is not None:
        image_ids = backbone_out["id_mapping"][image_ids]

    encoder = _GroundEncoder(detector.transformer.encoder).eval()
    spatial_shape = backbone_out["backbone_fpn"][-1].shape[-2:]
    decoder = _GroundDecoder(detector, spatial_shape).eval()
    segmentation = _GroundSegmentation(detector.segmentation_head).eval()
    out_rows = []
    memories = []
    positions = []
    for image_id, prompt, mask in zip(
        image_ids, prompts.split(1, dim=1), masks.split(1)
    ):
        fine, middle, coarse = (
            feature[image_id].unsqueeze(0) for feature in backbone_out["backbone_fpn"]
        )
        position = backbone_out["vision_pos_enc"][-1][image_id].unsqueeze(0)
        mask = mask.to(torch.int32)
        memory, position = runtime.run(
            "detector_ground_encoder",
            encoder,
            (coarse, position, prompt, mask),
        )
        *results, hidden = runtime.run(
            "detector_ground_decoder",
            decoder,
            (memory, position, prompt, mask),
        )
        pred_masks, semantic_seg = runtime.run(
            "detector_ground_segmentation",
            segmentation,
            (fine, middle, coarse, hidden, memory, prompt, mask),
        )
        out_rows.append(
            dict(
                zip(
                    (*_DECODE_KEYS, "pred_masks", "semantic_seg"),
                    (*results, pred_masks, semantic_seg),
                )
            )
        )
        memories.append(memory)
        positions.append(position)

    out = {
        key: torch.cat(
            [row[key] for row in out_rows], dim=1 if key == "presence_feats" else 0
        )
        for key in out_rows[0]
    }
    memory = torch.cat(memories, dim=1)
    out.update(
        presence_logit=None,
        encoder_hidden_states=memory,
        prev_encoder_out={
            "encoder_out": {
                "encoder_hidden_states": memory,
                "pos_embed": torch.cat(positions, dim=1),
                "padding_mask": None,
                "level_start_index": torch.zeros(
                    1, dtype=torch.long, device=memory.device
                ),
                "spatial_shapes": torch.tensor([spatial_shape], device=memory.device),
                "valid_ratios": memory.new_ones((len(out_rows), 1, 2)),
                "vis_feat_sizes": [spatial_shape],
                "prompt_before_enc": prompts,
                "prompt_after_enc": prompts,
                "prompt_mask": masks,
            },
            "backbone_out": backbone_out,
        },
    )
    return out
