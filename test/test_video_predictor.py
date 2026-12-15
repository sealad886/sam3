# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import unittest
from unittest.mock import MagicMock, patch

import torch
from sam3.model.sam3_base_predictor import Sam3BasePredictor
from sam3.model.sam3_video_predictor import Sam3VideoPredictor


class _StreamingModel:
    def propagate_in_video(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        del start_frame_idx, max_frame_num_to_track, reverse
        for frame_idx in range(2):
            inference_state["cached_frame_outputs"][frame_idx] = {
                7: torch.ones((1, 4, 4))
            }
            yield frame_idx, {"frame": frame_idx}


class TestVideoPredictorStreaming(unittest.TestCase):
    def _predictor(self):
        predictor = Sam3BasePredictor()
        predictor.model = _StreamingModel()
        state = {"cached_frame_outputs": {}}
        predictor._all_inference_states["test"] = {
            "state": state,
            "last_use_time": 0,
        }
        return predictor, state

    def test_streaming_eviction_releases_each_yielded_frame(self) -> None:
        predictor, state = self._predictor()
        responses = predictor.handle_stream_request(
            {
                "type": "propagate_in_video",
                "session_id": "test",
                "propagation_direction": "forward",
                "evict_cached_frame_outputs": True,
            }
        )

        self.assertEqual(0, next(responses)["frame_index"])
        self.assertNotIn(0, state["cached_frame_outputs"])
        self.assertEqual(1, next(responses)["frame_index"])
        self.assertNotIn(1, state["cached_frame_outputs"])

    def test_streaming_cache_is_retained_by_default(self) -> None:
        predictor, state = self._predictor()
        list(
            predictor.handle_stream_request(
                {
                    "type": "propagate_in_video",
                    "session_id": "test",
                    "propagation_direction": "forward",
                }
            )
        )

        self.assertEqual([0, 1], sorted(state["cached_frame_outputs"]))


class TestVideoPredictorShutdown(unittest.TestCase):
    @patch("sam3.model_builder.build_sam3_video_model")
    def test_construction_and_shutdown_preserve_caller_autocast(self, build_model):
        build_model.return_value.eval.return_value.device = torch.device("cpu")
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            predictor = Sam3VideoPredictor(device="cpu")
            predictor.shutdown()
            predictor.shutdown()
            self.assertTrue(torch.is_autocast_enabled("cpu"))

        self.assertFalse(torch.is_autocast_enabled("cpu"))
        self.assertFalse(torch.is_autocast_enabled("cuda"))


class TestRemoveObjectRequest(unittest.TestCase):
    def test_forwards_is_user_action(self) -> None:
        predictor = Sam3VideoPredictor.__new__(Sam3VideoPredictor)
        predictor.remove_object = MagicMock()
        request = {"type": "remove_object", "session_id": "s", "obj_id": 3}

        predictor.handle_request({**request, "is_user_action": False})
        predictor.handle_request(request)

        self.assertEqual(
            [
                c.kwargs["is_user_action"]
                for c in predictor.remove_object.call_args_list
            ],
            [False, True],
        )


if __name__ == "__main__":
    unittest.main()
