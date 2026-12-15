# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Run a short on-device qualification using Meta's local .pt checkpoints."""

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
from pathlib import Path

import numpy as np
import sam3
import torch
import torchvision
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import (
    build_sam3_image_model,
    build_sam3_multiplex_video_predictor,
)
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
FRAME_COUNT = 3
IOU_FLOOR = 0.8
LIVE_MEMORY_TOLERANCE = 16 * 1024**2


def checkpoint_identity(path):
    with path.open("rb") as checkpoint:
        sha256 = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    return {"filename": path.name, "size_bytes": path.stat().st_size, "sha256": sha256}


def capture_image(checkpoint, device):
    # Exercise automatic selection on the Mac, and explicit CPU when MPS is available.
    model = build_sam3_image_model(
        checkpoint_path=str(checkpoint), device=None if device == "mps" else device
    )
    assert {parameter.device.type for parameter in model.parameters()} == {device}
    processor = Sam3Processor(model)
    with Image.open(ASSETS / "images" / "test_image.jpg") as image:
        width, height = image.size
        state = processor.set_image(image)
    masks = {}
    for prompt in ("text", "box"):
        processor.reset_all_prompts(state)
        if prompt == "text":
            result = processor.set_text_prompt(prompt="shoe", state=state)
        else:
            result = processor.add_geometric_prompt(
                box=[535 / width, 470 / height, 110 / width, 360 / height],
                label=True,
                state=state,
            )
        assert result["masks"].device.type == device
        assert result["boxes"].isfinite().all() and result["scores"].isfinite().all()
        masks[f"image_{prompt}"] = result["masks"][:, 0].cpu().numpy()
        assert masks[f"image_{prompt}"].any(), f"No image masks from {prompt} prompt"
    return masks


def memory_snapshot(device):
    if device == "mps":
        torch.mps.synchronize()
        return {
            "live_tensor_bytes": torch.mps.current_allocated_memory(),
            "driver_bytes": torch.mps.driver_allocated_memory(),
        }
    if device == "cuda":
        torch.cuda.synchronize()
        return {
            "live_tensor_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
        }
    return None


def track_session(predictor, directory, check_correction):
    session = predictor.handle_request(
        {"type": "start_session", "resource_path": str(directory)}
    )["session_id"]
    masks = {}
    try:
        predictor.handle_request(
            {
                "type": "add_prompt",
                "session_id": session,
                "frame_index": 0,
                "text": "person",
            }
        )
        detections = {}
        for result in predictor.handle_stream_request(
            {
                "type": "propagate_in_video",
                "session_id": session,
                "propagation_direction": "forward",
            }
        ):
            outputs = result["outputs"]
            frame = result["frame_index"]
            masks[f"video_frame_{frame}"] = outputs["out_binary_masks"].copy()
            detections[frame] = outputs["out_obj_ids"].copy()
        assert sorted(detections) == list(range(FRAME_COUNT))
        common_ids = set.intersection(*(set(ids) for ids in detections.values()))
        assert len(common_ids) >= 2, f"Expected two persistent tracks, got {common_ids}"
        if check_correction:
            # Same positive and negative points as the SAM 3.1 example notebook.
            first_frame = masks["video_frame_0"]
            height, width = first_frame.shape[1:]
            selected = np.flatnonzero(first_frame[:, 135, 800])
            assert selected.size, "No tracked object at the notebook's positive click"
            object_id = int(detections[0][selected[0]])
            corrected = predictor.handle_request(
                {
                    "type": "add_prompt",
                    "session_id": session,
                    "frame_index": 0,
                    "obj_id": object_id,
                    "points": [
                        [800 / width, 135 / height],
                        [800 / width, 180 / height],
                    ],
                    "point_labels": [1, 0],
                }
            )["outputs"]
            masks["video_point_correction"] = corrected["out_binary_masks"][
                corrected["out_obj_ids"] == object_id
            ].copy()
            assert masks["video_point_correction"].any(), "Correction lost the target"
            assert not np.array_equal(
                masks["video_point_correction"][0], first_frame[selected[0]]
            ), "Point correction did not change the mask"
    finally:
        closed = predictor.handle_request(
            {"type": "close_session", "session_id": session}
        )
        assert closed["is_success"]
        assert closed["gpu_mem"]["active_session_count"] == 0
    return masks


def capture_video(checkpoint, device, directory):
    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=str(checkpoint),
        device=None if device == "mps" else device,
        **({"use_fa3": False} if device == "cuda" else {}),
    )
    assert {parameter.device.type for parameter in predictor.model.parameters()} == {
        device
    }
    memory = [memory_snapshot(device)]
    try:
        masks = track_session(predictor, directory, check_correction=True)
        memory.append(memory_snapshot(device))
        if device == "mps":
            for _ in range(2):
                track_session(predictor, directory, check_correction=True)
                memory.append(memory_snapshot(device))
            assert (
                max(snapshot["live_tensor_bytes"] for snapshot in memory[2:])
                <= memory[1]["live_tensor_bytes"] + LIVE_MEMORY_TOLERANCE
            ), f"Live tensor allocations grew after repeated close: {memory}"
    finally:
        predictor.shutdown()
    return masks, memory


def compare_masks(reference, target):
    assert (
        reference.shape == target.shape and len(reference) > 0
    ), f"Mask shapes differ or are empty: CPU {reference.shape}, accelerator {target.shape}"
    ious = np.array(
        [
            [
                np.count_nonzero(left & right) / max(1, np.count_nonzero(left | right))
                for right in target
            ]
            for left in reference
        ]
    )
    rows, columns = linear_sum_assignment(ious, maximize=True)
    return float(ious[rows, columns].min())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-checkpoint", type=Path, help="Meta's sam3.pt")
    parser.add_argument(
        "--video-checkpoint", type=Path, help="Meta's sam3.1_multiplex.pt"
    )
    parser.add_argument("--devices", choices=("mps", "cpu", "cuda"), nargs="+")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    checkpoints = {"image": args.image_checkpoint, "video": args.video_checkpoint}
    if not any(checkpoints.values()):
        parser.error("supply at least one local checkpoint")
    for path in checkpoints.values():
        if path and not path.is_file():
            parser.error(f"checkpoint not found: {path}")
    if Path(sam3.__file__).resolve().parents[1] != ROOT:
        parser.error("install this checkout in editable mode before qualification")

    available = {
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
        "cuda": torch.cuda.is_available(),
    }
    devices = args.devices or [device for device, ready in available.items() if ready]
    fallback = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
    if "mps" in devices and fallback not in (None, "0"):
        parser.error("unset PYTORCH_ENABLE_MPS_FALLBACK or set it to 0 before launch")
    report = {
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
        ),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "sam3": sam3.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "pytorch_enable_mps_fallback": fallback,
        "checkpoints": {
            name: checkpoint_identity(path)
            if path
            else {"skipped": "checkpoint unavailable"}
            for name, path in checkpoints.items()
        },
        "fixture": {
            "image": "test_image.jpg",
            "video": f"0001/0.jpg through 0001/{FRAME_COUNT - 1}.jpg",
        },
        "minimum_mask_iou": IOU_FLOOR,
        "mps_live_memory_tolerance_bytes": LIVE_MEMORY_TOLERANCE,
        "results": {},
        "skipped_devices": {
            device: "not requested" if ready else "hardware unavailable"
            for device, ready in available.items()
            if device not in devices
        },
    }
    if platform.system() == "Darwin":
        report["cpu"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    if available["cuda"]:
        report["cuda_device"] = torch.cuda.get_device_name()
        report["cuda_flash_attention"] = False
    outputs = {}
    try:
        with tempfile.TemporaryDirectory() as directory:
            for frame in range(FRAME_COUNT):
                shutil.copy(ASSETS / "videos" / "0001" / f"{frame}.jpg", directory)
            for device in devices:
                assert available[device], f"Requested device {device} is unavailable"
                results = report["results"][device] = {}
                captured = outputs[device] = {}
                started = time.monotonic()
                if args.image_checkpoint:
                    print(
                        f"{device}: SAM 3 image text and box prompts", file=sys.stderr
                    )
                    captured.update(capture_image(args.image_checkpoint, device))
                    results["image_seconds"] = round(time.monotonic() - started, 2)
                    gc.collect()
                    if device == "mps":
                        torch.mps.empty_cache()
                if args.video_checkpoint:
                    print(
                        f"{device}: SAM 3.1 video tracking and point correction",
                        file=sys.stderr,
                    )
                    started = time.monotonic()
                    masks, memory = capture_video(
                        args.video_checkpoint, device, directory
                    )
                    captured.update(masks)
                    results["video_seconds"] = round(time.monotonic() - started, 2)
                    results["video_memory_before_session_and_after_each_close"] = memory
                results["mask_counts"] = {
                    name: len(masks) for name, masks in captured.items()
                }

        report["minimum_iou_vs_cpu"] = {
            device: {
                name: compare_masks(outputs["cpu"][name], masks)
                for name, masks in outputs[device].items()
            }
            for device in ("mps", "cuda")
            if "cpu" in outputs and device in outputs
        }
        assert all(
            iou >= IOU_FLOOR
            for values in report["minimum_iou_vs_cpu"].values()
            for iou in values.values()
        ), "Mask IoU below the qualification threshold"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
        return 1
    finally:
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
