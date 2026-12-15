# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Export and run the tensor graphs used by the SAM 3.1 predictor."""

import errno
import hashlib
import importlib.util
import json
import platform
import re
import tempfile
import threading
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import torch
from sam3.coreml._native import NativeModel


_INTEGER_DTYPES = (torch.bool, torch.int32, torch.int64)
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_DTYPES = {str(dtype): dtype for dtype in _INTEGER_DTYPES + _FLOAT_DTYPES}
_COMPUTE_UNITS = ("ALL", "CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE")
_PRECISIONS = ("float32", "float16")
_MAX_LOADED_GRAPHS = 24


def check_coreml_options(compute_units, precision):
    if compute_units not in _COMPUTE_UNITS:
        raise ValueError(f"Core ML compute units must be one of {_COMPUTE_UNITS}")
    if precision not in _PRECISIONS:
        raise ValueError(f"Core ML precision must be one of {_PRECISIONS}")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("SAM 3.1 Core ML requires macOS on Apple Silicon (arm64)")
    if int(platform.mac_ver()[0].split(".")[0]) < 15:
        raise RuntimeError("SAM 3.1 Core ML requires macOS 15 or newer")
    if importlib.util.find_spec("CoreML") is None:
        raise ImportError("Install SAM3 with the [coreml] extra for Core ML")
    try:
        import coremltools as ct
    except ImportError as error:
        raise ImportError("Install SAM3 with the [coreml] extra for Core ML") from error
    return ct


def _file_hash(path):
    with open(path, "rb") as file:
        result = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _source_hash():
    # The exported weights and graph can depend on any of the model code.
    package = Path(__file__).resolve().parents[1]
    result = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        result.update(str(path.relative_to(package)).encode())
        result.update(_file_hash(path).encode())
    return result.hexdigest()


def _key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _boundary_tensor(tensor):
    if tensor.dtype in _INTEGER_DTYPES:
        dtype = torch.int32
    elif tensor.dtype in _FLOAT_DTYPES:
        dtype = torch.float32
    else:
        raise TypeError(f"Unsupported Core ML tensor dtype {tensor.dtype}")
    # MLMultiArray requires a positive rank for a scalar value.
    if tensor.ndim == 0:
        tensor = tensor.reshape(1)
    return tensor.to(dtype)


class _TensorBoundary(torch.nn.Module):
    def __init__(self, graph, inputs):
        super().__init__()
        self.graph = graph
        self.input_dtypes = tuple(tensor.dtype for tensor in inputs)
        self.input_scalars = tuple(tensor.ndim == 0 for tensor in inputs)
        self.output_types = None

    def forward(self, *inputs):
        args = []
        for tensor, dtype, scalar in zip(inputs, self.input_dtypes, self.input_scalars):
            args.append((tensor[0] if scalar else tensor).to(dtype))
        outputs = self.graph(*args)
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        if not outputs or not all(
            isinstance(tensor, torch.Tensor) for tensor in outputs
        ):
            raise TypeError("Core ML graph must return a tensor or a flat tensor tuple")
        self.output_types = [
            (str(tensor.dtype), tensor.ndim == 0) for tensor in outputs
        ]
        return tuple(_boundary_tensor(tensor) for tensor in outputs)


def _input_signature(inputs, dynamic_shapes):
    shapes = {index: dict(axes) for index, axes in (dynamic_shapes or {}).items()}
    if shapes.keys() - set(range(len(inputs))):
        raise ValueError("Core ML flexible shape refers to an unknown input")
    result = []
    for index, tensor in enumerate(inputs):
        if tensor.device.type != "cpu":
            raise ValueError("Core ML graph inputs must be CPU tensors")
        if tensor.numel() == 0:
            raise ValueError(
                "Optional empty tensors must be handled by the graph adapter"
            )
        axes = shapes.get(index, {})
        if axes.keys() - set(range(tensor.ndim)):
            raise ValueError("Core ML flexible shape refers to an unknown tensor axis")
        shape = list(tensor.shape)
        for axis, bounds in axes.items():
            lower, upper = bounds
            if not 1 <= lower <= shape[axis] <= upper:
                raise ValueError(
                    f"Core ML input {index} axis {axis} is outside {bounds}"
                )
            shape[axis] = (lower, upper)
        result.append((str(tensor.dtype), shape))
    return result


class CoreMLRuntime:
    """Use a local, checkpoint-specific cache of ML Programs. Fail on export or prediction errors."""

    def __init__(
        self,
        checkpoint_path,
        *,
        cache_dir=None,
        compute_units="ALL",
        precision="float32",
        model_options=None,
    ):
        self._ct = check_coreml_options(compute_units, precision)
        self._units = compute_units
        self._precision = self._ct.precision[precision.upper()]
        self.checkpoint_sha256 = _file_hash(checkpoint_path)
        namespace = _key(
            {
                "checkpoint": self.checkpoint_sha256,
                "source": _source_hash(),
                "torch": torch.__version__,
                "coremltools": self._ct.__version__,
                "precision": precision,
                "options": model_options,
            }
        )
        default_cache = Path.home() / "Library" / "Caches" / "sam3" / "coreml"
        self.cache_path = (
            Path(cache_dir or default_cache).expanduser().resolve() / namespace
        )
        self._models = OrderedDict()
        self._predictions = Counter()
        self._exports = Counter()
        self._lock = threading.RLock()

    @property
    def component_stats(self):
        """Successful native predictions per component for this predictor."""
        with self._lock:
            return dict(self._predictions)

    @property
    def component_exports(self):
        """Graph variants exported by this predictor, excluding cache hits."""
        with self._lock:
            return dict(self._exports)

    def release_models(self):
        """Release loaded Core ML models and keep their cached packages."""
        with self._lock:
            for model, _ in self._models.values():
                model.close()
            self._models.clear()

    def _get_model(self, name, signature, graph, inputs, boundary_inputs):
        key = _key(signature)
        model_key = (name, key)
        if model_key in self._models:
            self._models.move_to_end(model_key)
            return self._models[model_key]

        directory = self.cache_path / name / key
        package = directory / "model.mlpackage"
        if directory.exists():
            output_types = json.loads((directory / "outputs.json").read_text())
        else:
            output_types = self._export_model(
                directory, signature, graph, inputs, boundary_inputs
            )
            self._exports[name] += 1
        if len(self._models) == _MAX_LOADED_GRAPHS:
            _, (evicted_model, _) = self._models.popitem(last=False)
            evicted_model.close()
        model = NativeModel(package, self._units)
        self._models[model_key] = (model, output_types)
        return model, output_types

    def _export_model(self, directory, signature, graph, inputs, boundary_inputs):
        ct = self._ct
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as work:
            staged = Path(work) / "graph"
            staged.mkdir()
            package = staged / "model.mlpackage"
            boundary = _TensorBoundary(graph, inputs).eval()
            with torch.inference_mode(False), torch.no_grad():
                examples = tuple(tensor.clone() for tensor in boundary_inputs)
                traced = torch.jit.freeze(
                    torch.jit.trace(boundary, examples, check_trace=False)
                )
            features = []
            for index, ((_, shape), tensor) in enumerate(zip(signature, examples)):
                dimensions = [
                    ct.RangeDim(*size, default=tensor.shape[axis])
                    if isinstance(size, tuple)
                    else size
                    for axis, size in enumerate(shape or [1])
                ]
                dtype = np.int32 if tensor.dtype == torch.int32 else np.float32
                features.append(
                    ct.TensorType(f"input_{index}", dimensions, dtype=dtype)
                )
            outputs = [
                ct.TensorType(
                    f"output_{index}",
                    dtype=np.int32 if _DTYPES[dtype] in _INTEGER_DTYPES else np.float32,
                )
                for index, (dtype, _) in enumerate(boundary.output_types)
            ]
            ct.convert(
                traced,
                inputs=features,
                outputs=outputs,
                source="pytorch",
                convert_to="mlprogram",
                minimum_deployment_target=ct.target.macOS15,
                compute_precision=self._precision,
                skip_model_load=True,
                package_dir=str(package),
            )
            (staged / "outputs.json").write_text(json.dumps(boundary.output_types))
            # The native runtime can load weights relative to the model package path.
            try:
                staged.rename(directory)
            except OSError as error:
                if (
                    error.errno not in (errno.EEXIST, errno.ENOTEMPTY)
                    or not directory.is_dir()
                ):
                    raise
            return boundary.output_types

    def run(self, name, graph, inputs, *, dynamic_shapes=None):
        """Execute a flat tensor graph. Named variants must capture static Python branches."""
        if not re.fullmatch(r"[a-z][a-z0-9_.-]*", name):
            raise ValueError(f"Invalid Core ML component name {name!r}")
        signature = _input_signature(inputs, dynamic_shapes)
        boundary_inputs = tuple(_boundary_tensor(tensor) for tensor in inputs)
        stage = "export or load"
        try:
            with self._lock:
                model, output_types = self._get_model(
                    name, signature, graph, inputs, boundary_inputs
                )
                stage = "predict"
                prediction = model.predict(
                    {
                        f"input_{index}": tensor.detach().contiguous().numpy()
                        for index, tensor in enumerate(boundary_inputs)
                    },
                )
                outputs = []
                for index, (dtype, scalar) in enumerate(output_types):
                    result = torch.from_numpy(prediction[f"output_{index}"]).to(
                        _DTYPES[dtype]
                    )
                    outputs.append(result.reshape(()) if scalar else result)
                self._predictions[name] += 1
        except Exception as error:
            raise RuntimeError(f"Core ML {stage} failed for {name}: {error}") from error
        return tuple(outputs)
