# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Predict with Core ML-owned inputs and copy outputs into Python-owned arrays."""

import shutil
import tempfile
from pathlib import Path

import numpy as np


def _result(result_and_error):
    result, error = result_and_error
    if result is None:
        raise RuntimeError(
            str(error) if error is not None else "Core ML returned no result"
        )
    return result


def _view(multi_array, dtypes):
    dtype = dtypes[multi_array.dataType()]
    shape = tuple(multi_array.shape())
    strides = tuple(stride * dtype.itemsize for stride in multi_array.strides())
    span = dtype.itemsize + sum(
        (length - 1) * stride for length, stride in zip(shape, strides)
    )
    buffer = multi_array.dataPointer().as_buffer(span)
    return np.ndarray(shape, dtype=dtype, buffer=buffer, strides=strides)


class NativeModel:
    def __init__(self, package, compute_units):
        import CoreML as coreml
        import objc
        from Foundation import NSURL

        self._coreml = coreml
        self._objc = objc
        self._dtypes = {
            coreml.MLMultiArrayDataTypeFloat16: np.dtype("float16"),
            coreml.MLMultiArrayDataTypeFloat32: np.dtype("float32"),
            coreml.MLMultiArrayDataTypeInt32: np.dtype("int32"),
        }
        self._data_types = {dtype: value for value, dtype in self._dtypes.items()}
        self._compiled_cache = tempfile.TemporaryDirectory(
            prefix="sam3-coreml-compiled-"
        )
        try:
            with objc.autorelease_pool():
                options = coreml.MLModelConfiguration.alloc().init()
                options.setComputeUnits_(
                    {
                        "ALL": coreml.MLComputeUnitsAll,
                        "CPU_AND_GPU": coreml.MLComputeUnitsCPUAndGPU,
                        "CPU_AND_NE": coreml.MLComputeUnitsCPUAndNeuralEngine,
                        "CPU_ONLY": coreml.MLComputeUnitsCPUOnly,
                    }[compute_units]
                )
                compiled = _result(
                    coreml.MLModel.compileModelAtURL_error_(
                        NSURL.fileURLWithPath_(str(package)), None
                    )
                )
                local_path = Path(self._compiled_cache.name) / "model.mlmodelc"
                shutil.move(str(compiled.path()), local_path)
                self._model = _result(
                    coreml.MLModel.modelWithContentsOfURL_configuration_error_(
                        NSURL.fileURLWithPath_(str(local_path)), options, None
                    )
                )
        except BaseException:
            self._compiled_cache.cleanup()
            raise

    def predict(self, inputs):
        coreml = self._coreml
        with self._objc.autorelease_pool():
            features = {}
            for name, value in inputs.items():
                # Core ML releases inputs on its own queues, so the feature must
                # own its storage independently of the Python array.
                array = _result(
                    coreml.MLMultiArray.alloc().initWithShape_dataType_error_(
                        value.shape, self._data_types[value.dtype], None
                    )
                )
                np.copyto(_view(array, self._dtypes), value)
                features[name] = coreml.MLFeatureValue.featureValueWithMultiArray_(
                    array
                )
            provider = _result(
                coreml.MLDictionaryFeatureProvider.alloc().initWithDictionary_error_(
                    features, None
                )
            )
            prediction = _result(
                self._model.predictionFromFeatures_error_(provider, None)
            )

            outputs = {}
            for name in prediction.featureNames():
                array = prediction.featureValueForName_(name).multiArrayValue()
                outputs[str(name)] = _view(array, self._dtypes).copy(order="C")
            return outputs

    def close(self):
        self._model = None
        self._compiled_cache.cleanup()
