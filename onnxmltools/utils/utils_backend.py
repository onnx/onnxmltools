# SPDX-License-Identifier: Apache-2.0

"""
Helpers to test runtimes.
"""

from ._utils_backend_common import (
    ExpectedAssertionError,
    OnnxRuntimeAssertionError,
    compare_outputs,
    extract_options,
    load_data_and_model,
    search_converted_models,
)

__all__ = [
    "ExpectedAssertionError",
    "OnnxRuntimeAssertionError",
    "compare_backend",
    "compare_outputs",
    "extract_options",
    "is_backend_enabled",
    "load_data_and_model",
    "search_converted_models",
]


def is_backend_enabled(backend):
    """
    Tells if a backend is enabled.
    """
    if backend == "onnxruntime":
        try:
            pass

            return True
        except ImportError:
            return False
    else:
        raise NotImplementedError("Not implemented for backend '{0}'".format(backend))


def compare_backend(
    backend, test, decimal=5, options=None, verbose=False, context=None
):
    """
    The function compares the expected output (computed with
    the model before being converted to ONNX) and the ONNX output
    produced with module *onnxruntime*.

    :param backend: backend to use to run the comparison,
        only *onnxruntime* is currently supported
    :param test: dictionary with the following keys:
        - *onnx*: onnx model (filename or object)
        - *expected*: expected output (filename pkl or object)
        - *data*: input data (filename pkl or object)
    :param decimal: precision of the comparison
    :param options: comparison options
    :param context: specifies custom operators
    :param verbose: in case of error, the function may print
        more information on the standard output

    The function does not return anything but raises an error
    if the comparison failed.
    """
    if backend == "onnxruntime":
        from .utils_backend_onnxruntime import compare_runtime

        return compare_runtime(test, decimal, options, verbose)
    raise ValueError("Does not support backend '{0}'.".format(backend))
