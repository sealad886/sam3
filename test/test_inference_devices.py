# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import shutil
import tempfile
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch
from sam3.model.decoder import SimpleRoPEAttention
from sam3.model.device import resolve_device
from sam3.model.edt import euclidean_distance_transform
from sam3.model.geometry_encoders import Prompt
from sam3.model.io_utils import load_video_frames
from sam3.model.position_encoding import PositionEmbeddingSine
from sam3.model.sam3_base_predictor import Sam3BasePredictor
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
from sam3.model.sam3_multiplex_tracking import Sam3MultiplexTracking
from sam3.model.sam3_multiplex_video_predictor import Sam3MultiplexVideoPredictor
from sam3.model.sam3_tracker_utils import fill_holes_in_mask_scores
from sam3.model_builder import _create_geometry_encoder

VIDEO_ASSETS = Path(__file__).resolve().parents[1] / "assets" / "videos"


class TestInferenceDevices(unittest.TestCase):
    @patch("torch.backends.mps.is_available", return_value=True)
    @patch("torch.cuda.is_available", return_value=True)
    def test_explicit_cpu_overrides_available_accelerators(self, cuda, mps):
        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))
        self.assertEqual(resolve_device(), torch.device("cuda"))
        cuda.return_value = False
        self.assertEqual(resolve_device(), torch.device("mps"))
        mps.return_value = False
        self.assertEqual(resolve_device(), torch.device("cpu"))

    @patch("torch.backends.mps.is_available", return_value=True)
    def test_image_processor_inherits_model_device(self, _mps):
        processor = Sam3Processor(torch.nn.Linear(2, 2, device="cpu"))
        self.assertEqual(processor.find_stage.img_ids.device.type, "cpu")
        self.assertEqual(processor.find_stage.text_ids.device.type, "cpu")

    def check_distance_transform(self, device):
        masks = torch.tensor(
            [
                [[False, True, True], [True, True, True]],
                [[True, False, False], [False, False, False]],
            ],
            device=device,
        )
        result = euclidean_distance_transform(masks)
        expected = torch.tensor(
            [[[0, 1, 2], [1, 2**0.5, 5**0.5]], [[1, 0, 0], [0, 0, 0]]],
            dtype=torch.float32,
        )
        self.assertEqual(result.device.type, device)
        torch.testing.assert_close(result.cpu(), expected)

    def test_distance_transform_cpu(self):
        self.check_distance_transform("cpu")

    def test_mask_postprocessing_fills_small_cpu_holes(self):
        scores = torch.ones(1, 1, 3, 3)
        scores[0, 0, 1, 1] = -1
        result = fill_holes_in_mask_scores(scores, max_area=1)
        self.assertTrue((result > 0).all())

    def test_batched_grounding_includes_last_requested_frame(self):
        def process_chunk(chunk_start, chunk_end, **kwargs):
            return list(range(chunk_start, chunk_end))

        detector = SimpleNamespace(
            _process_grounding_chunk_batched=process_chunk,
            _cleanup_previous_chunks_multigpu=lambda **kwargs: None,
            _slice_batched_output=lambda chunk, local_idx, _features: chunk[local_idx],
        )
        for reverse, start in ((False, 0), (True, 4)):
            with self.subTest(reverse=reverse):
                out, _ = Sam3MultiplexDetector.forward_video_grounding_batched_multigpu(
                    detector,
                    backbone_out={},
                    find_inputs=[],
                    geometric_prompt=None,
                    frame_idx=2,
                    num_frames=5,
                    grounding_cache={},
                    track_in_reverse=reverse,
                    max_frame_num_to_track=2,
                    propagate_in_video_start_frame_idx=start,
                    batch_size=2,
                )
                self.assertEqual(out, 2)

    def test_box_prompt_stays_on_its_frame_during_batching_and_prefetch(self):
        empty = Prompt(box_embeddings=torch.empty(0, 1, 4))
        box = Prompt(box_embeddings=torch.tensor([[[0.5, 0.5, 0.2, 0.3]]]))
        frame_prompts = [box, None]
        seen = []

        def forward_grounding(geometric_prompt, **options):
            seen.append(geometric_prompt)
            return {
                name: torch.zeros(1, 1, 1)
                for name in (
                    "pred_logits",
                    "pred_boxes",
                    "pred_boxes_xyxy",
                    "pred_masks",
                )
            }

        detector = SimpleNamespace(
            rank=0,
            world_size=1,
            gather_backbone_out=False,
            is_multiplex=True,
            _get_geo_prompt_from_find_input=lambda _: empty,
            _batch_find_inputs=lambda *args: None,
            _get_dummy_object_ids=lambda logits: logits,
            _gather_tensor=lambda tensor: ([tensor], None),
            forward_grounding=forward_grounding,
        )
        for method in (
            "_batch_geometric_prompts_from_list",
            "_build_multigpu_buffer_next_chunk",
        ):
            setattr(
                detector,
                method,
                MethodType(getattr(Sam3MultiplexDetector, method), detector),
            )

        Sam3MultiplexDetector.forward_video_grounding_multigpu(
            detector,
            backbone_out={},
            find_inputs=[None, None],
            geometric_prompt=box,
            frame_idx=0,
            num_frames=2,
            multigpu_buffer={},
            frame_geometric_prompts=frame_prompts,
        )
        self.assertEqual(seen, [box, empty])

        Sam3MultiplexDetector._process_grounding_chunk_batched(
            detector,
            backbone_out={},
            find_inputs=[None, None],
            chunk_start=0,
            chunk_end=2,
            run_nms=False,
            nms_prob_thresh=None,
            nms_iou_thresh=None,
            nms_use_iom=False,
            feature_cache=None,
            return_sam2_backbone_feats=False,
            frame_geometric_prompts=frame_prompts,
        )
        torch.testing.assert_close(seen[-1].box_embeddings[:, :1], box.box_embeddings)
        self.assertEqual(seen[-1].box_mask.tolist(), [[False], [True]])

    def test_rotary_attention_uses_torch_when_flash_attention_is_unavailable_on_cpu(
        self,
    ):
        attention = SimpleRoPEAttention(16, 2, 0, feat_sizes=(2, 2), use_fa3=True)
        qkv = torch.arange(4 * 16, dtype=torch.float32).reshape(1, 4, 16) / 64
        baseline = attention(qkv, qkv.clone(), qkv)
        attention.use_fa3 = False
        self.assertEqual(baseline.shape, qkv.shape)
        torch.testing.assert_close(baseline, attention(qkv, qkv.clone(), qkv))

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_distance_transform_returns_mps_tensor(self):
        self.check_distance_transform("mps")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_position_encoding_follows_device_after_cpu_precompute(self):
        encoder = PositionEmbeddingSine(8, precompute_resolution=64)
        inputs = torch.zeros((1, 1, 16, 16))
        cpu = encoder(inputs)
        mps = encoder(inputs.to("mps"))
        self.assertEqual(mps.device.type, "mps")
        torch.testing.assert_close(mps.cpu(), cpu)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_empty_geometry_prompts_keep_mps_device(self):
        encoder = _create_geometry_encoder().to("mps").eval()
        features = torch.zeros((1, 256, 2, 2), device="mps")
        mask = torch.empty((1, 0), dtype=torch.bool, device="mps")
        labels = torch.empty((0, 1), dtype=torch.long, device="mps")
        for encode, coordinates in (
            (encoder._encode_points, 2),
            (encoder._encode_boxes, 4),
        ):
            prompts = torch.empty((0, 1, coordinates), device="mps")
            embeddings, attention_mask = encode(prompts, mask, labels, features)
            self.assertEqual(embeddings.shape, (0, 1, 256))
            self.assertEqual(embeddings.device.type, "mps")
            self.assertEqual(attention_mask.shape, (1, 0))

    @patch(
        "torch.cuda.mem_get_info", side_effect=AssertionError("unexpected CUDA call")
    )
    def test_cpu_session_dispatch_and_idempotent_close(self, _cuda_memory):
        predictor = Sam3BasePredictor()
        state = {"frames": torch.zeros(1)}

        def legacy_init_state(resource_path, offload_video_to_cpu):
            self.assertEqual(resource_path, "video")
            self.assertTrue(offload_video_to_cpu)
            return state

        predictor.model = SimpleNamespace(init_state=legacy_init_state)
        session_id = predictor.handle_request(
            {
                "type": "start_session",
                "resource_path": "video",
                "offload_video_to_cpu": True,
            }
        )["session_id"]
        close = {"type": "close_session", "session_id": session_id}
        self.assertEqual(
            predictor.handle_request(close)["gpu_mem"]["active_session_count"], 0
        )
        self.assertEqual(state, {})
        self.assertTrue(predictor.handle_request(close)["is_success"])

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_close_releases_live_mps_session_tensor(self):
        def init_state(resource_path, offload_video_to_cpu, offload_state_to_cpu):
            self.assertTrue(offload_video_to_cpu)
            self.assertTrue(offload_state_to_cpu)
            return {"features": torch.zeros((1024, 1024), device="mps")}

        predictor = Sam3MultiplexVideoPredictor(
            SimpleNamespace(device=torch.device("mps"), init_state=init_state)
        )
        before = torch.mps.current_allocated_memory()
        session_id = predictor.handle_request(
            {
                "type": "start_session",
                "resource_path": "video",
                "offload_video_to_cpu": True,
                "offload_state_to_cpu": True,
            }
        )["session_id"]
        self.assertGreater(torch.mps.current_allocated_memory(), before)
        result = predictor.handle_request(
            {"type": "close_session", "session_id": session_id}
        )
        self.assertEqual(result["gpu_mem"]["active_session_count"], 0)
        self.assertEqual(result["gpu_mem"]["allocated_bytes"], before)

    def test_opencv_reads_mp4_on_explicit_cpu(self):
        frames, height, width = load_video_frames(
            str(VIDEO_ASSETS / "bedroom.mp4"),
            image_size=32,
            offload_video_to_cpu=False,
            device="cpu",
        )
        self.assertEqual((height, width), (540, 960))
        self.assertGreater(len(frames), 1)
        self.assertEqual(frames[0].shape, (3, 32, 32))
        self.assertEqual(frames[0].device.type, "cpu")
        self.assertGreaterEqual(frames.min().item(), -1)
        self.assertLessEqual(frames.max().item(), 1)

    def test_jpeg_eager_and_async_loaders_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            for frame in ("0.jpg", "1.jpg"):
                shutil.copy(VIDEO_ASSETS / "0001" / frame, directory)
            kwargs = dict(image_size=32, offload_video_to_cpu=False, device="cpu")
            eager, height, width = load_video_frames(directory, **kwargs)
            lazy, lazy_height, lazy_width = load_video_frames(
                directory, async_loading_frames=True, **kwargs
            )
            lazy.thread.join()
            self.assertEqual((height, width), (lazy_height, lazy_width))
            self.assertEqual(len(lazy), 2)
            torch.testing.assert_close(eager, torch.stack([lazy[0], lazy[1]]))

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_jpeg_loader_honors_mps_and_cpu_offload(self):
        with tempfile.TemporaryDirectory() as directory:
            shutil.copy(VIDEO_ASSETS / "0001" / "0.jpg", directory)
            for offload, device in ((False, "mps"), (True, "cpu")):
                frames, _, _ = load_video_frames(
                    directory,
                    image_size=32,
                    offload_video_to_cpu=offload,
                    device="mps",
                )
                self.assertEqual(frames.device.type, device)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_multiplex_stages_are_on_mps_when_frames_stay_on_cpu(self):
        frames = torch.zeros((3, 3, 16, 16))
        state = {"device": torch.device("mps"), "constants": {}}
        Sam3MultiplexTracking._construct_initial_input_batch(None, state, frames)
        batch = state["input_batch"]
        self.assertIs(batch.img_batch.tensors, frames)
        for frame, stage in enumerate(batch.find_inputs):
            self.assertEqual(stage.img_ids.device.type, "mps")
            self.assertEqual(stage.img_ids.item(), frame)
