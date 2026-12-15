# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Qualify SAM 3.1 Core ML against native PyTorch MPS with Meta's checkpoint."""

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np
import sam3
import torch
from qualify_inference import (
    ASSETS,
    checkpoint_identity,
    compare_masks,
    FRAME_COUNT,
    IOU_FLOOR,
    memory_snapshot,
    ROOT,
)
from sam3.model_builder import build_sam3_predictor

CHECKPOINT = {
    "repo": "facebook/sam3.1",
    "revision": "daa63191845a41281374e725f4c9e51c7a824460",
    "filename": "sam3.1_multiplex.pt",
    "sha256": "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6",
    "size_bytes": 3502755717,
}
IMAGE = ASSETS / "images" / "test_image.jpg"
FRAMES = [ASSETS / "videos" / "0001" / f"{idx}.jpg" for idx in range(FRAME_COUNT)]
NEW_OBJECT_ID = 1000
GROUNDING_COMPONENTS = {
    "detector_vision_stem",
    "detector_vision_blocks_00_08",
    "detector_vision_blocks_08_16",
    "detector_vision_blocks_16_24",
    "detector_vision_blocks_24_32",
    "detector_vision_neck_sam3_interactive_sam2_backbone_out",
    "detector_text",
    "detector_ground_encoder",
    "detector_ground_decoder",
    "detector_ground_segmentation",
}
TRACKING_COMPONENTS = {
    "tracker_memory_attention",
    "tracker_memory_encoder",
    "tracker_propagation_fpn",
    "tracker_propagation_pointer",
}


@contextmanager
def session(predictor, resource_path, offload=False):
    session_id = predictor.handle_request(
        {
            "type": "start_session",
            "resource_path": str(resource_path),
            "offload_video_to_cpu": offload,
            "offload_state_to_cpu": offload,
        }
    )["session_id"]
    try:
        yield session_id
    finally:
        closed = predictor.handle_request(
            {"type": "close_session", "session_id": session_id}
        )
        assert closed["is_success"]
        assert closed["gpu_mem"]["active_session_count"] == 0
        assert session_id not in predictor._all_inference_states


def request(predictor, session_id, request_type, **kwargs):
    return predictor.handle_request(
        {"type": request_type, "session_id": session_id, **kwargs}
    )


def stream(predictor, session_id, direction="forward", **kwargs):
    return predictor.handle_stream_request(
        {
            "type": "propagate_in_video",
            "session_id": session_id,
            "propagation_direction": direction,
            **kwargs,
        }
    )


def expect_no_prompt(predictor, session_id):
    try:
        next(stream(predictor, session_id))
    except RuntimeError as error:
        assert "No prompts are received" in str(error)
    else:
        raise AssertionError("Propagation accepted a session with no prompts")


def record(outputs, name, response, frame_index, only_id=None):
    assert response["frame_index"] == frame_index
    detections = response["outputs"]
    ids = detections["out_obj_ids"]
    masks = detections["out_binary_masks"]
    assert (
        len(ids) == len(masks) and len(ids) == len(set(ids)) > 0
    ), f"Expected unique nonempty detections at {name}, got IDs {ids} and masks {masks.shape}"
    assert (
        masks.dtype == np.bool_ and masks.ndim == 3
    ), f"Expected boolean (N, H, W) masks at {name}, got {masks.dtype} {masks.shape}"
    assert np.all(np.any(masks, axis=(1, 2))), f"Empty output masks at {name}"
    for field in ("out_probs", "out_boxes_xywh"):
        assert (
            len(detections[field]) == len(ids) and np.isfinite(detections[field]).all()
        ), f"Invalid {field} at {name}"
    if only_id is not None:
        assert only_id in ids, f"Missing object {only_id} at {name}"
        masks = masks[ids == only_id]
        ids = ids[ids == only_id]
    outputs[name] = ids.copy(), masks.copy()
    return outputs[name]


def get_offloaded_tracker_state(predictor, session_id):
    state = predictor._all_inference_states[session_id]["state"]
    tracker_states = state["sam2_inference_states"]
    assert state["offload_state_to_cpu"]
    assert state["input_batch"].img_batch.tensors[0].device.type == "cpu"
    assert tracker_states
    for tracker in tracker_states:
        assert tracker["storage_device"].type == "cpu"
        assert tracker["offload_state_to_cpu"]
        memory = [
            output["maskmem_features"]
            for outputs in tracker["output_dict"].values()
            for output in outputs.values()
            if output.get("maskmem_features") is not None
        ]
        assert memory and all(features.device.type == "cpu" for features in memory)
    return tracker_states


def component_counts(predictor):
    runtime = getattr(predictor, "coreml", None)
    return runtime.component_stats if runtime is not None else {}


def check_component_coverage(stage_counts):
    required = {
        "image_text": GROUNDING_COMPONENTS | {"detector_geometry_points0_boxes0"},
        "image_box": GROUNDING_COMPONENTS | {"detector_geometry_points0_boxes1"},
        "video_box": GROUNDING_COMPONENTS | {"detector_geometry_points0_boxes1"},
        "warm_image_text": GROUNDING_COMPONENTS,
        "video_grounding": GROUNDING_COMPONENTS
        | {
            "detector_geometry_points0_boxes0",
            "tracker_mask_seed",
            "tracker_interactive_pointer",
        },
        "forward_tracking": TRACKING_COMPONENTS,
        "point_prompts": {"tracker_interactive_fpn", "tracker_memory_encoder"},
        "reverse_tracking": {"tracker_memory_attention", "tracker_propagation_pointer"},
    }
    for stage, components in required.items():
        counts = stage_counts[stage]
        missing = sorted(name for name in components if counts.get(name, 0) <= 0)
        assert (
            not missing
        ), f"No Core ML predictions in {stage} for {', '.join(missing)}"
    assert (
        stage_counts["box_tracking"].get("detector_geometry_points0_boxes1") == 1
    ), "Expected one Core ML box geometry prediction for the prompted video frame"
    assert (
        stage_counts["box_tracking"].get("detector_geometry_points0_boxes0") == 1
    ), "Expected one Core ML no-box geometry prediction for the following video frame"
    assert any(
        count > 0 and name.startswith("tracker_interaction_points_")
        for name, count in stage_counts["point_prompts"].items()
    ), "No Core ML point-only tracker decoder prediction"
    assert any(
        count > 0 and name.startswith("tracker_interaction_mask_")
        for name, count in stage_counts["video_grounding"].items()
    ), "No Core ML tracker decoder prediction for a detector mask seed"
    for stage in ("forward_tracking", "reverse_tracking"):
        assert any(
            count > 0
            and name in {"tracker_propagation_single", "tracker_propagation_multiple"}
            for name, count in stage_counts[stage].items()
        ), f"No tracker propagation decoder ran in Core ML during {stage}"


def exercise(predictor, directory, report, save_report):
    outputs = {}
    timings = report["seconds"]
    stage_counts = report["component_predictions_by_stage"] = {}

    @contextmanager
    def timed(name):
        print(name, file=sys.stderr, flush=True)
        report["stage"] = name
        save_report()
        before = component_counts(predictor)
        started = time.monotonic()
        try:
            yield
        finally:
            timings[name] = round(time.monotonic() - started, 3)
            counts = component_counts(predictor)
            if counts:
                stage_counts[name] = {
                    key: value - before.get(key, 0)
                    for key, value in counts.items()
                    if value > before.get(key, 0)
                }
            save_report()

    with session(predictor, IMAGE) as image:
        expect_no_prompt(predictor, image)
        with timed("image_text"):
            text = request(predictor, image, "add_prompt", frame_index=0, text="shoe")
            record(outputs, "image_text", text, 0)
        assert request(predictor, image, "reset_session")["is_success"]
        expect_no_prompt(predictor, image)
        with timed("image_box"):
            # Use the person exemplar from the existing SAM 3 physical qualification.
            box = request(
                predictor,
                image,
                "add_prompt",
                frame_index=0,
                bounding_boxes=[[480 / 1280, 290 / 720, 110 / 1280, 360 / 720]],
                bounding_box_labels=[1],
            )
            record(outputs, "image_box", box, 0)

    with session(predictor, directory, offload=True) as video:
        expect_no_prompt(predictor, video)
        with timed("video_box"):
            box = request(
                predictor,
                video,
                "add_prompt",
                frame_index=1,
                bounding_boxes=[[615 / 1280, 270 / 720, 365 / 1280, 450 / 720]],
                bounding_box_labels=[1],
            )
            box_ids, _ = record(outputs, "video_box", box, 1)
        with timed("box_tracking"):
            boxed_frames = []
            persistent = set(box_ids)
            for result in stream(
                predictor, video, start_frame_index=1, max_frame_num_to_track=1
            ):
                idx = result["frame_index"]
                ids, _ = record(outputs, f"box_forward_{idx}", result, idx)
                boxed_frames.append(idx)
                persistent.intersection_update(ids)
            assert boxed_frames == [1, 2]
            assert persistent, "No box-seeded track reached the following frame"

    # Close the box session so Metal can release its accumulated buffers.
    with session(predictor, directory, offload=True) as video:
        expect_no_prompt(predictor, video)
        with timed("video_grounding"):
            text = request(predictor, video, "add_prompt", frame_index=0, text="person")
            record(outputs, "video_text", text, 0)

        with timed("forward_tracking"):
            forward = []
            for result in stream(predictor, video):
                idx = result["frame_index"]
                ids, masks = record(outputs, f"forward_{idx}", result, idx)
                forward.append((idx, ids, masks))
            assert [idx for idx, _, _ in forward] == list(range(FRAME_COUNT))
            assert len(set.intersection(*(set(ids) for _, ids, _ in forward))) >= 2
            get_offloaded_tracker_state(predictor, video)

        with timed("point_prompts"):
            _, ids, masks = forward[0]
            # Meta's documented point correction and front dancer selection.
            selected = np.flatnonzero(masks[:, 135, 800])
            assert selected.size == 1
            target = int(ids[selected[0]])
            correction = request(
                predictor,
                video,
                "add_prompt",
                frame_index=0,
                obj_id=target,
                points=[[800 / 1280, 135 / 720], [800 / 1280, 180 / 720]],
                point_labels=[1, 0],
            )
            _, corrected = record(
                outputs, "point_correction", correction, 0, only_id=target
            )
            assert not np.array_equal(corrected[0], masks[selected[0]])

            selected = np.flatnonzero(masks[:, 550, 760])
            assert selected.size == 1 and ids[selected[0]] != target
            removed = int(ids[selected[0]])
            request(predictor, video, "remove_object", frame_index=0, obj_id=removed)
            added = request(
                predictor,
                video,
                "add_prompt",
                frame_index=2,
                obj_id=NEW_OBJECT_ID,
                points=[[760 / 1280, 550 / 720]],
                point_labels=[1],
            )
            record(outputs, "point_add", added, 2, only_id=NEW_OBJECT_ID)
            assert removed not in added["outputs"]["out_obj_ids"]
            tracker_states = get_offloaded_tracker_state(predictor, video)
            buckets = sum(
                state["multiplex_state"].num_buckets for state in tracker_states
            )
            assert buckets >= 2, f"Only {buckets} active tracker buckets"
            conditioning_frames = sorted(
                {
                    frame
                    for state in tracker_states
                    for frame in state["output_dict"]["cond_frame_outputs"]
                }
            )
            assert {0, 2}.issubset(conditioning_frames), conditioning_frames
            report["active_tracker_buckets"] = buckets
            report["conditioning_frames"] = conditioning_frames
            del tracker_states

        with timed("reverse_tracking"):
            reverse = []
            for result in stream(predictor, video, "backward", start_frame_index=2):
                idx = result["frame_index"]
                ids, _ = record(outputs, f"reverse_{idx}", result, idx)
                reverse.append(idx)
                assert NEW_OBJECT_ID in ids and removed not in ids
            assert reverse == [1, 0]

        assert request(predictor, video, "reset_session")["is_success"]
        expect_no_prompt(predictor, video)

    runtime = getattr(predictor, "coreml", None)
    exports = runtime.component_exports if runtime is not None else None
    with timed("warm_image_text"), session(predictor, IMAGE) as image:
        text = request(predictor, image, "add_prompt", frame_index=0, text="shoe")
        record(outputs, "warm_image_text", text, 0)
    assert (
        compare_masks(outputs["image_text"][1], outputs["warm_image_text"][1])
        >= IOU_FLOOR
    )
    if runtime is not None:
        assert (
            runtime.component_exports == exports
        ), "Repeated image work exported another Core ML graph"

    report["checks"] = {
        "no_prompt_before_inference_and_after_reset": True,
        "frame_and_tracker_offload_to_cpu": True,
        "close_released_all_sessions": True,
    }
    report["corrected_object_id"] = target
    report["removed_object_id"] = removed
    report["outputs"] = {name: ids.tolist() for name, (ids, _) in outputs.items()}
    if runtime is not None:
        check_component_coverage(stage_counts)
    return outputs


def run_backend(backend, args, directory, report, save_report):
    report["seconds"] = {}
    report["stage"] = "build"
    save_report()
    started = time.monotonic()
    options = (
        {
            "backend": "coreml",
            "coreml_cache_dir": args.coreml_cache_dir,
            "coreml_compute_units": args.coreml_compute_units,
            "coreml_precision": args.coreml_precision,
        }
        if backend == "coreml"
        else {"device": "mps"}
    )
    predictor = build_sam3_predictor(
        version="sam3.1",
        checkpoint_path=str(args.checkpoint),
        async_loading_frames=False,
        **options,
    )
    report["seconds"]["build"] = round(time.monotonic() - started, 3)
    runtime = getattr(predictor, "coreml", None)
    try:
        if backend == "mps":
            assert predictor.device.type == "mps"
            report["memory_before_sessions"] = memory_snapshot("mps")
        else:
            assert (
                runtime is not None
            ), "The Core ML builder returned a predictor without the native runtime"
            assert predictor.device.type == "cpu"
            report["cache_namespace"] = runtime.cache_path.name
        outputs = exercise(predictor, directory, report, save_report)
        report["stage"] = "complete"
        return outputs
    finally:
        if runtime is not None:
            report["component_stats"] = runtime.component_stats
            report["component_exports"] = runtime.component_exports
        if backend == "mps":
            report["memory_after_sessions"] = memory_snapshot("mps")
        predictor.shutdown()


def compare(reference, target, reference_ids, target_ids):
    assert (
        reference.keys() == target.keys()
    ), "Different stages produced comparable masks"
    assert not (
        reference_ids.keys() ^ target_ids.keys()
    ), "Different stages reported IDs"
    # The box and text trials use separate sessions and can reuse object IDs.
    matches = {}
    box_ids, text_ids = {}, {}
    for name, masks in target.items():
        left_ids, right_ids = reference_ids[name], target_ids[name]
        id_map = None
        if name == "video_box" or name.startswith("box_forward_"):
            id_map = box_ids
        elif name == "video_text" or name.startswith(("forward_", "reverse_")):
            id_map = text_ids
        if id_map is not None:
            for left_id, left_mask in zip(left_ids, reference[name]):
                scores = [
                    np.count_nonzero(left_mask & right_mask)
                    / max(1, np.count_nonzero(left_mask | right_mask))
                    for right_mask in masks
                ]
                best = int(np.argmax(scores))
                right_id = right_ids[best]
                assert (
                    id_map.setdefault(left_id, right_id) == right_id
                ), f"Object identity changed at {name}"
                assert (
                    scores[best] >= IOU_FLOOR
                ), f"Mask IoU {scores[best]:.4f} below threshold at {name}"
        matches[name] = compare_masks(reference[name], masks)
        assert (
            matches[name] >= IOU_FLOOR
        ), f"Mask IoU {matches[name]:.4f} below threshold at {name}"
    assert all(
        len(set(mapping.values())) == len(mapping) for mapping in (box_ids, text_ids)
    )
    if "point_correction" in reference:
        (corrected_mps,) = reference_ids["point_correction"]
        (corrected_coreml,) = target_ids["point_correction"]
        assert (
            text_ids[corrected_mps] == corrected_coreml
        ), "Point correction selected different tracks"
    if "point_add" in reference:
        assert (
            text_ids[NEW_OBJECT_ID] == NEW_OBJECT_ID
        ), "Caller-supplied object ID changed"
    return matches, {"box": box_ids, "text": text_ids}


def source_identity():
    changes = subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=ROOT)
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=ROOT
    ).split(b"\0")
    for name in filter(None, untracked):
        path = ROOT / os.fsdecode(name)
        if path.is_file():
            changes += name + bytes.fromhex(checkpoint_identity(path)["sha256"])
    return {
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_tree": subprocess.check_output(
            ["git", "rev-parse", "HEAD^{tree}"], cwd=ROOT, text=True
        ).strip(),
        "git_dirty": bool(changes),
        "git_changes_sha256": hashlib.sha256(changes).hexdigest() if changes else None,
    }


def validate_artifact_paths(args):
    inputs = ("checkpoint", "load_mps_baseline", "load_coreml_result")
    outputs = ("report", "save_mps_baseline", "save_coreml_result", "coreml_cache_dir")
    paths = {}
    for name in inputs + outputs:
        path = getattr(args, name)
        if path is not None:
            paths[name] = path.expanduser().resolve()

    occupied = {name: paths[name] for name in inputs if name in paths}
    for name in outputs:
        if name not in paths:
            continue
        path = paths[name]
        option = f"--{name.replace('_', '-')}"
        if path.is_relative_to(ROOT):
            raise ValueError(f"{option} must point outside the checkout")
        for occupied_name, occupied_path in occupied.items():
            same_file = path == occupied_path
            try:
                same_file = same_file or path.samefile(occupied_path)
            except FileNotFoundError:
                pass
            if same_file:
                other = f"--{occupied_name.replace('_', '-')}"
                raise ValueError(f"{option} must use a different path from {other}")
        occupied[name] = path
    vars(args).update(paths)


def write_archive(path, metadata, masks):
    # Passing a stream keeps NumPy from appending .npz to the validated path.
    with path.open("wb") as archive:
        np.savez_compressed(archive, metadata=metadata, **masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--coreml-cache-dir", type=Path)
    parser.add_argument("--coreml-compute-units", default="ALL")
    parser.add_argument("--coreml-precision", default="float32")
    parser.add_argument("--report", type=Path, required=True)
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--save-mps-baseline", type=Path, metavar="NPZ")
    phases.add_argument("--load-mps-baseline", type=Path, metavar="NPZ")
    phases.add_argument("--save-coreml-result", type=Path, metavar="NPZ")
    phases.add_argument("--load-coreml-result", type=Path, metavar="NPZ")
    args = parser.parse_args()
    try:
        validate_artifact_paths(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if Path(sam3.__file__).resolve().parents[1] != ROOT:
        parser.error("install this checkout in editable mode before qualification")
    if not (platform.system() == "Darwin" and platform.machine() == "arm64"):
        parser.error("qualification requires physical Apple Silicon")
    fallback = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
    if not (args.load_mps_baseline or args.save_coreml_result) and (
        fallback not in (None, "0") or not torch.backends.mps.is_available()
    ):
        parser.error("native MPS with PYTORCH_ENABLE_MPS_FALLBACK=0 is required")
    if not args.checkpoint.is_file():
        parser.error("the local official checkpoint file is required")

    observed = checkpoint_identity(args.checkpoint)
    if any(observed[key] != CHECKPOINT[key] for key in ("sha256", "size_bytes")):
        parser.error(
            "the checkpoint does not match Meta's pinned SAM 3.1 multiplex checkpoint"
        )
    source = source_identity()
    identity = {
        **source,
        "checkpoint": CHECKPOINT,
        "fixture_files": [checkpoint_identity(path) for path in (IMAGE, *FRAMES)],
        "platform": platform.platform(),
        "python": platform.python_version(),
        "sam3": sam3.__version__,
        "torchvision": version("torchvision"),
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "torch": torch.__version__,
    }
    report = {
        "identity": identity,
        "results": {},
        "minimum_required_mask_iou": IOU_FLOOR,
        "status": "running",
    }

    def save_report():
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    def capture(backend, directory):
        if backend == "mps":
            details = {"pytorch_enable_mps_fallback": fallback}
        else:
            details = {
                "package_version": version("coremltools"),
                "compute_units": args.coreml_compute_units,
                "precision": args.coreml_precision,
            }
        report["results"][backend] = details
        captured = run_backend(backend, args, directory, details, save_report)
        return {name: masks for name, (_, masks) in captured.items()}

    def save_result(path, backend, masks):
        assert source_identity() == source, "Checkout changed during qualification"
        metadata = json.dumps(
            {"identity": identity, backend: report["results"][backend]}
        )
        write_archive(path, metadata, masks)

    def load_result(path, backend):
        with np.load(path, allow_pickle=False) as archive:
            stored = json.loads(archive["metadata"].item())
            assert (
                stored["identity"] == identity
            ), f"{backend} capture source, checkpoint, or platform mismatch"
            report["results"][backend] = stored[backend]
            return {name: archive[name] for name in stored[backend]["outputs"]}

    try:
        with tempfile.TemporaryDirectory() as directory:
            for frame in FRAMES:
                shutil.copy(frame, directory)
            if args.save_coreml_result:
                save_result(
                    args.save_coreml_result, "coreml", capture("coreml", directory)
                )
                report["status"] = "coreml_result_saved"
                return 0
            if args.load_mps_baseline:
                reference = load_result(args.load_mps_baseline, "mps")
            else:
                reference = capture("mps", directory)
                gc.collect()
                torch.mps.empty_cache()
                if args.save_mps_baseline:
                    save_result(args.save_mps_baseline, "mps", reference)
                    report["status"] = "baseline_saved"
                    return 0
            target = (
                load_result(args.load_coreml_result, "coreml")
                if args.load_coreml_result
                else capture("coreml", directory)
            )
            iou, ids = compare(
                reference,
                target,
                report["results"]["mps"]["outputs"],
                report["results"]["coreml"]["outputs"],
            )
            report["minimum_iou_vs_mps"] = iou
            report["video_obj_id_mapping_mps_to_coreml"] = ids
            assert source_identity() == source, "Checkout changed during qualification"
            report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
        return 1
    finally:
        save_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
