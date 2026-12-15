# SPDX-License-Identifier: Apache-2.0

import unittest
import warnings
import numpy as np
from numpy.testing import assert_almost_equal
from onnx.defs import onnx_opset_version
from onnxruntime import InferenceSession

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

from onnxmltools.convert import convert_xgboost
from onnxmltools.convert.common.data_types import DoubleTensorType, FloatTensorType
from onnxmltools.convert.common.onnx_ex import DEFAULT_OPSET_NUMBER

TARGET_OPSET = min(DEFAULT_OPSET_NUMBER, onnx_opset_version())


class TestXGBoostGBLinear(unittest.TestCase):
    def _check(self, model, X, Xt, decimal=4, tensor_type=FloatTensorType):
        onx = convert_xgboost(
            model,
            initial_types=[("X", tensor_type([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        sess = InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, {"X": Xt})[0]
        expected = model.predict(Xt)
        assert_almost_equal(expected.reshape(got.shape), got, decimal=decimal)

    @unittest.skipIf(XGBRegressor is None, "xgboost is not available")
    def test_xgbregressor_gblinear(self):
        rng = np.random.RandomState(0)
        X = rng.randn(200, 4).astype(np.float32)
        y = X @ np.array([1.0, 2.0, -1.0, 0.5]) + 3
        Xt = rng.randn(30, 4).astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for params in [
                {},
                {"base_score": 1.5},
                {"objective": "reg:squarederror", "reg_lambda": 0.1},
            ]:
                with self.subTest(params=params):
                    model = XGBRegressor(
                        booster="gblinear", n_estimators=20, **params
                    ).fit(X, y)
                    self._check(model, X, Xt)

    @unittest.skipIf(XGBRegressor is None, "xgboost is not available")
    def test_xgbregressor_gblinear_objectives(self):
        rng = np.random.RandomState(1)
        X = rng.randn(200, 4).astype(np.float32)
        z = X @ np.array([0.5, 0.2, -0.3, 0.1])
        Xt = rng.randn(30, 4).astype(np.float32)
        targets = {
            "reg:logistic": 1 / (1 + np.exp(-z)),
            "reg:gamma": np.exp(z) + 0.5,
            "count:poisson": rng.poisson(np.exp(z)),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for objective, y in targets.items():
                with self.subTest(objective=objective):
                    model = XGBRegressor(
                        booster="gblinear", objective=objective, n_estimators=20
                    ).fit(X, y)
                    self._check(model, X, Xt)

    @unittest.skipIf(XGBRegressor is None, "xgboost is not available")
    def test_xgbregressor_gblinear_missing_values(self):
        rng = np.random.RandomState(2)
        X = rng.randn(200, 3).astype(np.float32)
        y = X @ np.array([1.0, -2.0, 0.5]) + 1
        Xt = rng.randn(20, 3).astype(np.float32)
        Xt[::4, 1] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = XGBRegressor(booster="gblinear", n_estimators=20).fit(X, y)
            self._check(model, X, Xt)

    @unittest.skipIf(XGBRegressor is None, "xgboost is not available")
    def test_xgbregressor_gblinear_double_input(self):
        rng = np.random.RandomState(3)
        X = rng.randn(200, 3)
        y = X @ np.array([1.0, -2.0, 0.5]) + 1
        Xt = rng.randn(20, 3)
        Xt[::4, 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = XGBRegressor(booster="gblinear", n_estimators=20).fit(X, y)
            self._check(model, X, Xt, tensor_type=DoubleTensorType)

    @unittest.skipIf(XGBRegressor is None, "xgboost is not available")
    def test_xgbregressor_gblinear_unsupported(self):
        rng = np.random.RandomState(4)
        X = rng.randn(50, 3).astype(np.float32)
        y = np.exp(X[:, 0]) + 0.1
        initial_types = [("X", FloatTensorType([None, 3]))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cox = XGBRegressor(
                booster="gblinear", objective="survival:cox", n_estimators=5
            ).fit(X, y)
            model = XGBRegressor(booster="gblinear", n_estimators=5).fit(X, y)
        with self.assertRaises(NotImplementedError):
            convert_xgboost(cox, initial_types=initial_types, target_opset=TARGET_OPSET)
        # IsNaN and Where need opset 9
        with self.assertRaises(RuntimeError):
            convert_xgboost(model, initial_types=initial_types, target_opset=8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
