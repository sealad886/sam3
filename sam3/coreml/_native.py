# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Run Core ML predictions in a process separate from TorchScript conversion."""

import json
import socket
import subprocess
import sys
import weakref
from collections import OrderedDict

import numpy as np


def _send(stream, fields, tensors):
    arrays = {name: np.ascontiguousarray(value) for name, value in tensors.items()}
    fields["tensors"] = [
        (name, array.dtype.str, array.shape) for name, array in arrays.items()
    ]
    stream.write(json.dumps(fields).encode() + b"\n")
    for array in arrays.values():
        if array.nbytes:
            stream.write(memoryview(array).cast("B"))
    stream.flush()


def _receive(stream):
    header = stream.readline()
    if not header:
        raise EOFError("Core ML worker connection closed")
    fields = json.loads(header)
    tensors = {}
    for name, dtype, shape in fields.pop("tensors"):
        array = np.empty(shape, dtype=dtype)
        if (
            array.nbytes
            and stream.readinto(memoryview(array).cast("B")) != array.nbytes
        ):
            raise EOFError("Incomplete Core ML tensor from worker")
        tensors[name] = array
    return fields, tensors


def _stop_worker(process, stream):
    try:
        stream.close()
    except OSError:
        pass
    finally:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class NativeWorker:
    def __init__(self, compute_units, max_loaded_graphs):
        parent, child = socket.socketpair()
        with parent, child:
            descriptor = child.fileno()
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "sam3.coreml._native",
                    str(descriptor),
                    compute_units,
                    str(max_loaded_graphs),
                ],
                pass_fds=(descriptor,),
            )
            self._stream = parent.makefile("rwb")
        self._cleanup = weakref.finalize(
            self, _stop_worker, self._process, self._stream
        )

    def close(self):
        self._cleanup()

    @property
    def closed(self):
        return not self._cleanup.alive

    def predict(self, package, inputs):
        try:
            _send(self._stream, {"model": str(package)}, inputs)
            fields, outputs = _receive(self._stream)
        except (EOFError, OSError) as error:
            self.close()
            raise RuntimeError(
                f"Core ML worker disconnected with exit status {self._process.returncode}"
            ) from error
        if "error" in fields:
            raise RuntimeError(fields["error"])
        return outputs


def _serve(stream, compute_units, capacity):
    import coremltools as ct

    compute_units = ct.ComputeUnit[compute_units]
    models = OrderedDict()
    while True:
        try:
            fields, inputs = _receive(stream)
        except EOFError:
            return

        model_path = fields["model"]
        try:
            if model_path not in models:
                if len(models) == capacity:
                    models.popitem(last=False)
                models[model_path] = ct.models.MLModel(
                    model_path, compute_units=compute_units
                )
            models.move_to_end(model_path)
            _send(stream, {}, models[model_path].predict(inputs))
        except Exception as error:
            _send(stream, {"error": f"{type(error).__name__}: {error}"}, {})


if __name__ == "__main__":
    fd, units, capacity = sys.argv[1:]
    with socket.socket(fileno=int(fd)) as connection, connection.makefile(
        "rwb"
    ) as stream:
        _serve(stream, units, int(capacity))
