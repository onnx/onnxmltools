# SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from unittest.mock import patch

from onnxmltools.utils.utils_backend import compare_backend, is_backend_enabled


class TestUtilsBackend(unittest.TestCase):
    def test_backend_enabled_when_onnxruntime_is_installed(self):
        self.assertTrue(is_backend_enabled("onnxruntime"))

    def test_backend_disabled_when_onnxruntime_is_missing(self):
        # A None entry in sys.modules makes the import raise ImportError.
        with patch.dict(sys.modules, {"onnxruntime": None}):
            self.assertFalse(is_backend_enabled("onnxruntime"))

    def test_unknown_backend_is_rejected(self):
        with self.assertRaises(NotImplementedError):
            is_backend_enabled("unknown")

    @patch("onnxmltools.utils.utils_backend_onnxruntime.compare_runtime")
    def test_compare_backend_forwards_all_arguments(self, compare_runtime):
        test = {"onnx": "model.onnx"}
        options = {"SkipDim1": True}
        context = {"CustomLayer": object}

        result = compare_backend(
            "onnxruntime",
            test,
            decimal=3,
            options=options,
            verbose=True,
            context=context,
        )

        self.assertIs(result, compare_runtime.return_value)
        compare_runtime.assert_called_once_with(
            test, decimal=3, options=options, verbose=True, context=context
        )


if __name__ == "__main__":
    unittest.main()
