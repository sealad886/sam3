# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Checkpoint-free checks for the official Core ML qualification gates."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from qualify_coreml import (
    check_component_coverage,
    compare,
    GROUNDING_COMPONENTS,
    TRACKING_COMPONENTS,
    validate_artifact_paths,
    write_archive,
)
from sam3.model.sam3_multiplex_tracking import Sam3MultiplexTracking


class TestCoreMLQualification(unittest.TestCase):
    def test_report_cannot_alias_checkpoint_or_loaded_archive(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory)
            checkpoint = destination / "model.pt"
            checkpoint.write_bytes(b"checkpoint")
            loaded = destination / "reference.npz"
            loaded.write_bytes(b"reference")
            hardlink = destination / "hardlink"
            hardlink.hardlink_to(loaded)
            symlink = destination / "symlink"
            symlink.symlink_to(loaded)

            for option, report in (
                ("checkpoint", checkpoint),
                ("load_mps_baseline", hardlink),
                ("load_coreml_result", symlink),
            ):
                with self.subTest(option=option):
                    args = SimpleNamespace(
                        checkpoint=checkpoint,
                        report=report,
                        load_mps_baseline=(
                            loaded if option == "load_mps_baseline" else None
                        ),
                        load_coreml_result=(
                            loaded if option == "load_coreml_result" else None
                        ),
                        save_mps_baseline=None,
                        save_coreml_result=None,
                        coreml_cache_dir=None,
                    )
                    with self.assertRaisesRegex(
                        ValueError, f"--report.*--{option.replace('_', '-')}"
                    ):
                        validate_artifact_paths(args)

            self.assertEqual(checkpoint.read_bytes(), b"checkpoint")
            self.assertEqual(loaded.read_bytes(), b"reference")

    def test_archive_output_cannot_alias_checkpoint_or_report(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory)
            checkpoint = destination / "model.pt"
            checkpoint.write_bytes(b"checkpoint")
            hardlink = destination / "save"
            hardlink.hardlink_to(checkpoint)
            report = destination / "report"
            for option in ("save_mps_baseline", "save_coreml_result"):
                for save, conflicts_with in (
                    (hardlink, "checkpoint"),
                    (report, "report"),
                ):
                    with self.subTest(option=option, conflicts_with=conflicts_with):
                        args = SimpleNamespace(
                            checkpoint=checkpoint,
                            report=report,
                            load_mps_baseline=None,
                            load_coreml_result=None,
                            save_mps_baseline=(
                                save if option == "save_mps_baseline" else None
                            ),
                            save_coreml_result=(
                                save if option == "save_coreml_result" else None
                            ),
                            coreml_cache_dir=None,
                        )
                        with self.assertRaisesRegex(
                            ValueError,
                            f"--{option.replace('_', '-')}.*--{conflicts_with}",
                        ):
                            validate_artifact_paths(args)
            self.assertEqual(checkpoint.read_bytes(), b"checkpoint")
            self.assertFalse(report.exists())

    def test_archive_writer_preserves_exact_path_without_npz_suffix(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result"
            sibling = path.with_suffix(".npz")
            sibling.write_bytes(b"existing input archive")
            write_archive(path, "metadata", {"mask": np.array([True])})
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(archive["metadata"].item(), "metadata")
                self.assertEqual(archive["mask"].tolist(), [True])
            self.assertEqual(sibling.read_bytes(), b"existing input archive")

    def test_box_only_grounding_uses_visual_token_and_compound_uses_text(self):
        model = Mock(spec=Sam3MultiplexTracking)
        model.TEXT_ID_FOR_VISUAL = Sam3MultiplexTracking.TEXT_ID_FOR_VISUAL
        model.TEXT_ID_FOR_TEXT = Sam3MultiplexTracking.TEXT_ID_FOR_TEXT
        model._get_visual_prompt.side_effect = (
            Sam3MultiplexTracking._get_visual_prompt.__get__(model)
        )
        box = [[0.25, 0.25, 0.5, 0.5]]

        for text, expected in ((None, "visual"), ("person", "person")):
            with self.subTest(text=text):
                batch = SimpleNamespace(
                    find_text_batch=["<text placeholder>", "visual", "geometric"],
                    find_inputs=[
                        SimpleNamespace(text_ids=torch.zeros(1, dtype=torch.long))
                        for _ in range(2)
                    ],
                )
                state = {
                    "device": torch.device("cpu"),
                    "num_frames": 2,
                    "input_batch": batch,
                    "per_frame_raw_box_input": [None, None],
                    "per_frame_geometric_prompt": [None, None],
                }
                Sam3MultiplexTracking.add_prompt(
                    model,
                    state,
                    frame_idx=1,
                    text_str=text,
                    boxes_xywh=box,
                    box_labels=[1],
                )
                self.assertEqual(
                    [
                        batch.find_text_batch[stage.text_ids.item()]
                        for stage in batch.find_inputs
                    ],
                    [expected, expected],
                )
                self.assertIsNotNone(state["per_frame_geometric_prompt"][1])

    def test_forward_and_reverse_share_same_object_mapping(self):
        masks = np.array([[[True, False]], [[False, True]]])
        reference = {"forward_0": masks, "reverse_0": masks}
        target = {"forward_0": masks[::-1], "reverse_0": masks}
        reference_ids = {"forward_0": [1, 2], "reverse_0": [1, 2]}
        target_ids = {"forward_0": [12, 11], "reverse_0": [11, 12]}

        iou, mapping = compare(reference, target, reference_ids, target_ids)

        self.assertEqual(iou, {"forward_0": 1.0, "reverse_0": 1.0})
        self.assertEqual(mapping, {"box": {}, "text": {1: 11, 2: 12}})
        target_ids["reverse_0"] = [12, 11]
        with self.assertRaisesRegex(AssertionError, "Object identity changed"):
            compare(reference, target, reference_ids, target_ids)

    def test_box_seed_and_followup_share_ids_independently_of_text(self):
        masks = np.array([[[True, False]], [[False, True]]])
        reference = {
            stage: masks
            for stage in ("video_box", "box_forward_1", "box_forward_2", "forward_0")
        }
        reference_ids = {stage: [1, 2] for stage in reference}
        target_ids = dict.fromkeys(reference, [21, 22])
        target_ids["forward_0"] = [11, 12]

        _, mapping = compare(reference, reference, reference_ids, target_ids)

        self.assertEqual(mapping, {"box": {1: 21, 2: 22}, "text": {1: 11, 2: 12}})
        target_ids["box_forward_2"] = [22, 21]
        with self.assertRaisesRegex(
            AssertionError, "Object identity changed at box_forward_2"
        ):
            compare(reference, reference, reference_ids, target_ids)

    def test_cached_reverse_results_do_not_satisfy_coreml_coverage(self):
        text = GROUNDING_COMPONENTS | {"detector_geometry_points0_boxes0"}
        box = GROUNDING_COMPONENTS | {"detector_geometry_points0_boxes1"}
        seeded = text | {
            "tracker_mask_seed",
            "tracker_interactive_pointer",
            "tracker_interaction_mask_single",
        }
        tracker = TRACKING_COMPONENTS | {"tracker_propagation_single"}
        points = {
            "tracker_interactive_fpn",
            "tracker_memory_encoder",
            "tracker_interaction_points_single",
        }
        counts = {
            stage: dict.fromkeys(names, 1)
            for stage, names in (
                ("image_text", text),
                ("image_box", box),
                ("video_box", box),
                ("warm_image_text", text),
                ("video_grounding", seeded),
                ("forward_tracking", tracker),
                ("point_prompts", points),
                ("reverse_tracking", tracker),
            )
        }
        counts["box_tracking"] = dict.fromkeys(
            {"detector_geometry_points0_boxes0", "detector_geometry_points0_boxes1"}, 1
        )
        check_component_coverage(counts)
        counts["box_tracking"]["detector_geometry_points0_boxes1"] = 2
        with self.assertRaisesRegex(
            AssertionError, "Expected one Core ML box geometry prediction"
        ):
            check_component_coverage(counts)
        counts["box_tracking"]["detector_geometry_points0_boxes1"] = 1
        counts["reverse_tracking"] = {}
        with self.assertRaisesRegex(
            AssertionError, "No Core ML predictions in reverse_tracking"
        ):
            check_component_coverage(counts)


if __name__ == "__main__":
    unittest.main()
