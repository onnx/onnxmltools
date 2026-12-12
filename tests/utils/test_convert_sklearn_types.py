# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
from numpy.testing import assert_allclose
import onnxruntime as rt
from onnx.defs import onnx_opset_version
from skl2onnx.common import data_types as skl2onnx_types
from sklearn.preprocessing import StandardScaler

from onnxmltools.convert import convert_sklearn
from onnxmltools.convert.common.onnx_ex import DEFAULT_OPSET_NUMBER
from onnxmltools.convert.common import data_types as onnxmltools_types
from onnxmltools.convert.main import _to_skl2onnx_type

TARGET_OPSET = min(DEFAULT_OPSET_NUMBER, onnx_opset_version())


class TestConvertSklearnInitialTypes(unittest.TestCase):
    def test_convert_with_onnxmltools_tensor_type(self):
        x = np.arange(12, dtype=np.float32).reshape((4, 3))
        model = StandardScaler().fit(x)

        onx = convert_sklearn(
            model,
            initial_types=[("X", onnxmltools_types.FloatTensorType([None, 3]))],
            target_opset=TARGET_OPSET,
        )

        sess = rt.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, {"X": x})[0]
        assert_allclose(model.transform(x), got, rtol=1e-5, atol=1e-6)

    def test_tensor_type_keeps_attributes(self):
        kind = onnxmltools_types.Int64TensorType(
            [None, 2], doc_string="ids", denotation="TENSOR"
        )

        converted = _to_skl2onnx_type(kind)

        self.assertIsInstance(converted, skl2onnx_types.Int64TensorType)
        self.assertEqual(converted.shape, [None, 2])
        self.assertEqual(converted.doc_string, "ids")
        self.assertEqual(converted.denotation, "TENSOR")

    def test_nested_types(self):
        kind = onnxmltools_types.SequenceType(
            onnxmltools_types.DictionaryType(
                onnxmltools_types.StringTensorType([]),
                onnxmltools_types.FloatTensorType([]),
            )
        )

        converted = _to_skl2onnx_type(kind)

        self.assertIsInstance(converted, skl2onnx_types.SequenceType)
        self.assertIsInstance(converted.element_type, skl2onnx_types.DictionaryType)
        self.assertIsInstance(
            converted.element_type.key_type, skl2onnx_types.StringTensorType
        )
        self.assertIsInstance(
            converted.element_type.value_type, skl2onnx_types.FloatTensorType
        )

    def test_skl2onnx_type_unchanged(self):
        kind = skl2onnx_types.FloatTensorType([None, 3])
        self.assertIs(_to_skl2onnx_type(kind), kind)

    def test_base_data_type_rejected(self):
        with self.assertRaises(TypeError):
            _to_skl2onnx_type(onnxmltools_types.DataType())


if __name__ == "__main__":
    unittest.main()
