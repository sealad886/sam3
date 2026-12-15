# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import importlib.util
import platform
import tempfile
import unittest
from pathlib import Path

import torch
from sam3.coreml.runtime import CoreMLRuntime
from sam3.model_builder import build_sam3_predictor


class _Graph(torch.nn.Module):
    def forward(self, value, valid, offset):
        value = value.masked_fill(~valid, 0) + offset
        return value, value > 2, offset * 2


class _UnavailableGraph(torch.nn.Module):
    def forward(self, *inputs):
        raise AssertionError("PyTorch graph called")


class TestCoreMLBuilder(unittest.TestCase):
    def test_backend_errors_before_loading_weights(self):
        for options, message in (
            ({"version": "sam3"}, "version='sam3.1'"),
            ({"compile": True}, "disable compile"),
            ({"warm_up": True}, "disable compile"),
            ({"device": "mps"}, "coreml_compute_units"),
            ({"use_rope_real": False}, "use_rope_real"),
            ({"coreml_compute_units": "GPU_ONLY"}, "compute units"),
            ({"coreml_precision": "float64"}, "precision"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(
                ValueError, message
            ):
                build_sam3_predictor(backend="coreml", **options)

    @unittest.skipIf(
        platform.system() == "Darwin", "Tests the non-macOS platform guard"
    )
    def test_rejects_coreml_on_other_platforms(self):
        with self.assertRaisesRegex(RuntimeError, "Apple Silicon"):
            build_sam3_predictor(backend="coreml")


@unittest.skipUnless(
    platform.system() == "Darwin"
    and platform.machine() == "arm64"
    and importlib.util.find_spec("coremltools")
    and importlib.util.find_spec("CoreML"),
    "Native Core ML Tools for macOS arm64 required",
)
class TestCoreMLRuntime(unittest.TestCase):
    def test_native_prediction_reuses_package_for_flexible_shapes(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "checkpoint-identity.pt"
            checkpoint.write_bytes(b"test fixture")
            runtime = CoreMLRuntime(
                checkpoint, cache_dir=root, compute_units="CPU_ONLY"
            )
            graph = _Graph().eval()
            bounds = {0: {0: (1, 8)}, 1: {0: (1, 8)}}
            inputs = (
                torch.arange(1.0, 5),
                torch.tensor([1, 0, 1, 0]).bool(),
                torch.tensor(2),
            )
            for expected, actual in zip(
                graph(*inputs),
                runtime.run("toy.tensor-io", graph, inputs, dynamic_shapes=bounds),
            ):
                torch.testing.assert_close(actual, expected)
            self.assertEqual(runtime.component_stats, {"toy.tensor-io": 1})
            self.assertEqual(runtime.component_exports, {"toy.tensor-io": 1})

            # Exercise another cold conversion after native prediction. This
            # also checks that the bridge preserves a larger input and output.
            wide = torch.arange(32768.0)
            wide_inputs = (wide, wide.remainder(2).bool(), torch.tensor(2))
            for expected, actual in zip(
                graph(*wide_inputs),
                runtime.run("toy.after-predict", graph, wide_inputs),
            ):
                torch.testing.assert_close(actual, expected)
            self.assertEqual(
                runtime.component_exports, {"toy.tensor-io": 1, "toy.after-predict": 1}
            )
            runtime.release_models()

            restarted = CoreMLRuntime(
                checkpoint, cache_dir=root, compute_units="CPU_ONLY"
            )
            inputs = inputs[0][:2], inputs[1][:2], torch.tensor(3)
            cached = restarted.run(
                "toy.tensor-io", _UnavailableGraph(), inputs, dynamic_shapes=bounds
            )
            for expected, actual in zip(graph(*inputs), cached):
                torch.testing.assert_close(actual, expected)
            self.assertEqual(restarted.component_stats, {"toy.tensor-io": 1})
            self.assertEqual(restarted.component_exports, {})
            restarted.release_models()

    def test_export_failure_preserves_the_error(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "checkpoint-identity.pt"
            checkpoint.write_bytes(b"test fixture")
            runtime = CoreMLRuntime(
                checkpoint, cache_dir=root, compute_units="CPU_ONLY"
            )
            with self.assertRaisesRegex(
                RuntimeError, "Core ML export or load failed for toy.error"
            ) as caught:
                runtime.run("toy.error", _UnavailableGraph(), (torch.ones(1),))
            self.assertIsInstance(caught.exception.__cause__, AssertionError)
            self.assertEqual(runtime.component_stats, {})
