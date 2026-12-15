from types import SimpleNamespace
from unittest import TestCase

import torch

from sam3.coreml.detector import encode_geometry, encode_text, encode_vision, ground
from sam3.model.data_misc import NestedTensor
from sam3.model.geometry_encoders import Prompt
from sam3.model.sam3_image import Sam3Image
from sam3.model.text_encoder_ve import VETextEncoder
from sam3.model_builder import (
    _create_dot_product_scoring,
    _create_geometry_encoder,
    _create_sam3_transformer,
    _create_segmentation_head,
)


class TensorRunner:
    def __init__(self):
        self.calls = []

    def run(self, name, module, inputs):
        self.calls.append(name)
        outputs = module(*inputs)
        return (outputs,) if isinstance(outputs, torch.Tensor) else outputs


class TestCoreMLDetector(TestCase):
    @torch.inference_mode()
    def test_coreml_detector_vision_restores_three_feature_pyramids(self):
        class Trunk(torch.nn.Module):
            full_attn_ids = (0, 1)

            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList(torch.nn.Identity() for _ in range(2))
                self.ln_post = torch.nn.Identity()

            def _embed(self, image):
                return image[:, :, ::252, ::252].permute(0, 2, 3, 1), 0

        neck = SimpleNamespace(
            trunk=Trunk(),
            position_encoding=torch.zeros_like,
            convs=torch.nn.ModuleList(torch.nn.Identity() for _ in range(3)),
            interactive_convs=torch.nn.ModuleList(
                torch.nn.AvgPool2d(2) for _ in range(3)
            ),
            propagation_convs=torch.nn.ModuleList(
                torch.nn.AvgPool2d(4) for _ in range(3)
            ),
        )
        backbone = SimpleNamespace(vision_backbone=neck, scalp=0)
        images = torch.ones(2, 3, 1008, 1008)
        images[1] *= 2
        runner = TensorRunner()
        output = encode_vision(backbone, runner, images, True, True, True)
        for size, stream in (
            (4, output),
            (2, output["interactive"]),
            (1, output["sam2_backbone_out"]),
        ):
            assert stream["vision_mask"] is None
            assert len(stream["backbone_fpn"]) == len(stream["vision_pos_enc"]) == 3
            assert all(level.mask is None for level in stream["backbone_fpn"])
            assert stream["vision_features"].shape == (2, 3, size, size)
            assert stream["vision_features"][1].mean().item() == 2
        assert (
            runner.calls[:4]
            == runner.calls[4:]
            == [
                "detector_vision_stem",
                "detector_vision_blocks_00_01",
                "detector_vision_blocks_01_02",
                "detector_vision_neck_sam3_interactive_sam2_backbone_out",
            ]
        )

    @torch.inference_mode()
    def test_coreml_detector_text_keeps_token_sequence_and_batch(self):
        encoder = VETextEncoder(
            d_model=16,
            tokenizer=None,
            width=32,
            heads=4,
            layers=1,
            context_length=4,
            vocab_size=16,
        ).eval()
        positions = encoder.encoder.positional_embedding
        positions.copy_(
            torch.linspace(-0.1, 0.1, positions.numel()).reshape_as(positions)
        )
        tokens = torch.tensor([[1, 2, 0, 0], [3, 4, 5, 0]])
        runner = TensorRunner()
        expected = encoder.encode_tokens(tokens)
        for actual, ref in zip(encode_text(encoder, runner, tokens), expected):
            torch.testing.assert_close(actual, ref)
        assert runner.calls == ["detector_text"] * 2

    @torch.inference_mode()
    def test_coreml_detector_geometry_keeps_adaptive_roi_and_compound_prompt(self):
        encoder = _create_geometry_encoder().eval()
        runner = TensorRunner()
        visual = torch.randn(24, 2, 256)
        positions = torch.randn_like(visual)
        prompt = Prompt(
            box_embeddings=torch.tensor([[[0.5, 0.5, 0.8, 0.7], [0.2, 0.2, 0.1, 0.1]]]),
            box_labels=torch.tensor([[1, 0]]),
            box_mask=torch.tensor([[False], [True]]),
            point_embeddings=torch.tensor([[[0.3, 0.4], [0.7, 0.8]]]),
            point_mask=torch.tensor([[False], [True]]),
        )
        reference, expected_mask = encoder(prompt, [visual], [(4, 6)], [positions])
        actual, mask = encode_geometry(
            encoder, runner, prompt, visual, positions, (4, 6)
        )
        torch.testing.assert_close(mask, expected_mask)
        torch.testing.assert_close(
            actual.transpose(0, 1)[~mask], reference.transpose(0, 1)[~mask]
        )
        assert runner.calls == [
            "detector_geometry_norm",
            "detector_geometry_points1_boxes1",
            "detector_geometry_points0_boxes0",
        ]

    @torch.inference_mode()
    def test_coreml_detector_ground_preserves_scores_boxes_masks_and_backbone(self):
        detector = Sam3Image(
            backbone=None,
            transformer=_create_sam3_transformer(),
            input_geometry_encoder=None,
            segmentation_head=_create_segmentation_head(),
            dot_prod_scoring=_create_dot_product_scoring(),
            supervise_joint_box_scores=True,
        ).eval()
        decoder = detector.transformer.decoder
        # Use a small FPN fixture with the real output contract.
        hw = (4, 4)
        decoder.compiled_coords_h, decoder.compiled_coords_w = decoder._get_coords(
            *hw, "cpu"
        )
        decoder.compilable_stored_size = hw
        fine, middle, coarse = (torch.randn(1, 256, s, s) for s in (16, 8, 4))
        position = torch.randn_like(coarse)
        backbone = {
            "backbone_fpn": [NestedTensor(x, None) for x in (fine, middle, coarse)],
            "vision_pos_enc": [position],
        }
        ids = torch.tensor([0])
        prompt = torch.randn(5, 1, 256)
        mask = torch.tensor([[False, False, True, False, True]])
        runner = TensorRunner()

        memory, encoder, _ = detector._run_encoder(
            backbone, SimpleNamespace(img_ids=ids), prompt, mask
        )
        ref, hidden = detector._run_decoder(
            encoder["pos_embed"],
            encoder["encoder_hidden_states"],
            encoder["padding_mask"],
            {},
            prompt,
            mask,
            encoder,
        )
        detector._run_segmentation_heads(
            ref,
            memory,
            ids,
            encoder["vis_feat_sizes"],
            encoder["encoder_hidden_states"],
            prompt,
            mask,
            hidden,
        )
        actual = ground(detector, runner, backbone, ids, prompt, mask)

        for key, value in ref.items():
            torch.testing.assert_close(actual[key], value)
        assert actual["prev_encoder_out"]["backbone_out"] is backbone
        assert runner.calls == [
            "detector_ground_encoder",
            "detector_ground_decoder",
            "detector_ground_segmentation",
        ]
