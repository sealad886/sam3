# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import unittest

import torch
from sam3.coreml.tracker import install_tracker
from sam3.model.decoder import (
    DecoupledTransformerDecoderLayerv2,
    SimpleRoPEAttention,
    TransformerEncoderDecoupledCrossAttention,
)
from sam3.model.memory import SimpleFuser, SimpleMaskDownSampler, SimpleMaskEncoder
from sam3.model.model_misc import TransformerWrapper
from sam3.model.multiplex_utils import MultiplexController
from sam3.model.position_encoding import PositionEmbeddingSine
from sam3.model.video_tracking_multiplex import (
    project_tracker_features,
    VideoTrackingMultiplex,
)
from torch import nn


class TensorRunner:
    def __init__(self):
        self.calls = []
        self.shapes = []

    def run(self, name, module, inputs, *, dynamic_shapes=None):
        self.calls.append((name, tuple(x.shape for x in inputs)))
        if dynamic_shapes:
            self.shapes.append(dynamic_shapes)
        outputs = module(*inputs)
        return (outputs,) if isinstance(outputs, torch.Tensor) else outputs


def tracker_fixture():
    layer = DecoupledTransformerDecoderLayerv2(
        activation="gelu",
        d_model=32,
        num_heads=4,
        dim_feedforward=64,
        dropout=0,
        pos_enc_at_attn=False,
        pre_norm=True,
        pos_enc_at_cross_attn_keys=True,
        pos_enc_at_cross_attn_queries=False,
        self_attention_rope=SimpleRoPEAttention(32, 4, 0, feat_sizes=(2, 2)),
        cross_attention_rope=SimpleRoPEAttention(
            32, 4, 0, feat_sizes=(2, 2), rope_k_repeat=True
        ),
    )
    attention = TransformerEncoderDecoupledCrossAttention(
        d_model=32,
        frozen=False,
        pos_enc_at_input=True,
        layer=layer,
        num_layers=2,
        batch_first=True,
        use_image_in_output=False,
    )
    memory = SimpleMaskEncoder(
        out_dim=32,
        mask_downsampler=SimpleMaskDownSampler(
            embed_dim=32,
            kernel_size=2,
            stride=2,
            total_stride=4,
            padding=0,
            interpol_size=[8, 8],
            multiplex_count=2,
            input_channel_multiplier=2,
        ),
        fuser=SimpleFuser(nn.Identity(), 1),
        position_encoding=PositionEmbeddingSine(num_pos_feats=32, normalize=True),
        in_dim=32,
    )
    return VideoTrackingMultiplex(
        nn.Identity(),
        TransformerWrapper(encoder=attention, decoder=None, d_model=32),
        memory,
        MultiplexController(2),
        image_size=6,
        backbone_stride=3,
        num_maskmem=3,
        use_high_res_features_in_sam=True,
        use_obj_ptrs_in_encoder=True,
        proj_tpos_enc_in_obj_ptrs=True,
        pred_obj_scores=True,
        use_linear_no_obj_ptr=True,
        use_mlp_for_obj_ptr_proj=True,
        fixed_no_obj_ptr=True,
        no_obj_embed_spatial=True,
        multimask_output_in_sam=True,
        use_multimask_token_for_obj_ptr=True,
        save_image_features=True,
        condition_as_mask_input=True,
        add_output_suppression_embeddings=True,
        use_maskmem_tpos_v2=True,
        max_cond_frames_in_attn=4,
        only_obj_ptrs_in_the_past_for_eval=True,
        sam_mask_decoder_extra_args={"dynamic_multimask_via_stability": True},
    ).eval()


class TestCoreMLTracker(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.tracker = tracker_fixture()
        self.state = self.tracker.multiplex_controller.get_state(
            3,
            torch.device("cpu"),
            torch.float32,
            random=False,
        )
        self.runner = TensorRunner()

    @torch.inference_mode()
    def test_mask_head_routing_preserves_mux_and_clicks(self):
        tracker = self.tracker
        levels = (torch.randn(1, 32, 8, 8), torch.randn(1, 32, 4, 4))
        frame = torch.randn(1, 32, 2, 2)
        clicks = {
            "point_coords": torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]),
            "point_labels": torch.tensor([[1, 0]]),
        }
        mask = torch.randn(1, 1, 6, 6)

        def predict():
            interactive = project_tracker_features(
                tracker,
                tracker.interactive_sam_mask_decoder,
                *levels,
                interactive=True,
            )
            propagation = project_tracker_features(
                tracker,
                tracker.sam_mask_decoder,
                *levels,
                interactive=False,
            )
            click_result = tracker._forward_sam_heads(
                frame,
                point_inputs=clicks,
                interactive_high_res_features=interactive,
                objects_to_interact=[2],
                multiplex_state=self.state,
                multimask_output=True,
            )
            no_clicks = tracker._forward_sam_heads(
                frame,
                point_inputs={key: value[:, :0] for key, value in clicks.items()},
                interactive_high_res_features=interactive,
                objects_to_interact=[2],
                multiplex_state=self.state,
                multimask_output=False,
            )
            mask_result = tracker._use_mask_as_output(
                frame,
                interactive,
                mask > 0,
                self.state,
                objects_in_mask=[1],
            )
            propagation_result = tracker._forward_sam_heads(
                frame.expand(2, -1, -1, -1),
                propagation_high_res_features=propagation,
                multiplex_state=self.state,
                multimask_output=True,
            )
            return click_result, no_clicks, mask_result, propagation_result

        expected = predict()
        install_tracker(tracker, self.runner)
        actual = predict()
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual[-1]["low_res_masks"].shape[0], 3)
        self.assertCountEqual(
            [name for name, _ in self.runner.calls],
            [
                "tracker_interactive_fpn",
                "tracker_propagation_fpn",
                "tracker_interaction_points_multiple",
                "tracker_interaction_points_single",
                "tracker_interaction_mask_single",
                "tracker_propagation_multiple",
                "tracker_interactive_pointer",
                "tracker_interactive_pointer",
                "tracker_interactive_pointer",
                "tracker_propagation_pointer",
                "tracker_absent_pointer",
                "tracker_absent_pointer",
                "tracker_absent_pointer",
                "tracker_absent_pointer",
                "tracker_absent_pointer",
                "tracker_mask_seed",
            ],
        )

    @torch.inference_mode()
    def test_memory_attention_keeps_multiple_conditional_frames_and_direction(self):
        tracker = self.tracker
        image = torch.randn(4, 1, 32)
        pos = torch.randn_like(image)
        previous = {}
        for index in (0, 2, 4):
            previous[index] = {
                "image_features": torch.randn_like(image),
                "image_pos_enc": torch.randn_like(pos),
                "maskmem_features": torch.randn(2, 32, 2, 2),
                "maskmem_pos_enc": [torch.randn(2, 32, 2, 2)],
                "obj_ptr": torch.randn(2, 2, 32),
            }

        def attend(reverse, history):
            return tracker._prepare_memory_conditioned_features(
                frame_idx=3,
                is_init_cond_frame=False,
                current_vision_feats=[image],
                current_vision_masks=[None],
                current_vision_pos_embeds=[pos],
                feat_sizes=[(2, 2)],
                num_frames=6,
                track_in_reverse=reverse,
                output_dict={
                    "cond_frame_outputs": history,
                    "non_cond_frame_outputs": {},
                },
                multiplex_state=self.state,
            )

        no_pointers = {
            4: {
                name: feature
                for name, feature in previous[4].items()
                if name != "obj_ptr"
            }
        }
        cases = [(False, previous), (True, previous), (True, no_pointers)]
        expected = tuple(attend(reverse, history) for reverse, history in cases)
        install_tracker(tracker, self.runner)
        torch.testing.assert_close(
            tuple(attend(reverse, history) for reverse, history in cases),
            expected,
        )
        attention_shapes = [
            args
            for name, args in self.runner.calls
            if name == "tracker_memory_attention"
        ]
        self.assertEqual([args[2][0] for args in attention_shapes], [12, 12, 4])
        self.assertEqual([args[3][0] for args in attention_shapes], [16, 14, 4])
        forward, reverse, pointer_free = self.runner.shapes
        self.assertEqual(forward, reverse)
        self.assertNotEqual(forward, pointer_free)

    @torch.inference_mode()
    def test_memory_encoding_preserves_buckets_after_antialias_resize(self):
        tracker = self.tracker
        features = torch.randn(4, 1, 32)
        masks = torch.randn(3, 1, 6, 6)
        scores = torch.randn(3, 1)

        def encode():
            return tracker._encode_new_memory(
                None,
                [features],
                [(2, 2)],
                masks,
                scores,
                False,
                conditioning_objects=[2],
                multiplex_state=self.state,
            )

        expected = encode()
        install_tracker(tracker, self.runner)
        torch.testing.assert_close(encode(), expected)
        self.assertEqual(
            self.runner.calls,
            [("tracker_memory_encoder", ((1, 32, 2, 2), (2, 4, 8, 8)))],
        )
