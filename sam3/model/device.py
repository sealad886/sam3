# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

from contextlib import nullcontext
from functools import wraps

import torch


def resolve_device(device=None) -> torch.device:
    """Resolve the inference device at model construction time."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def inference_autocast(device: torch.device):
    """Retain CUDA BF16 inference and use FP32 on other devices."""
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def use_inference_autocast(method):
    """Scope a module method's autocast to its current device."""

    @wraps(method)
    def run(self, *args, **kwargs):
        with inference_autocast(self.device):
            return method(self, *args, **kwargs)

    return run
