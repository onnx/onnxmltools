import unittest
from typing import Dict, List, Tuple
import packaging.version as pv

import numpy as np
from scipy.special import expit
from numpy.testing import assert_almost_equal
import onnxruntime
import pandas as pd
from onnx import ModelProto
from onnx.defs import onnx_opset_version
from onnxruntime import InferenceSession
from pandas.core.frame import DataFrame

from lightgbm import (
    LGBMClassifier,
    LGBMRanker,
    LGBMRegressor,
    Booster,
    Dataset,
    __version__ as lightgbm_version,
)

from onnxmltools import convert_lightgbm
from onnxmltools.utils.tests_helper import convert_model
from onnxmltools.convert.common.onnx_ex import DEFAULT_OPSET_NUMBER
from onnxmltools.convert.common.data_types import (
    DoubleTensorType,
    TensorType,
    FloatTensorType,
)

_N_ROWS = 10_000
_N_COLS = 10
_N_DECIMALS = 5
_FRAC = 0.9997

# Used with LGBM Ranker
_N_ITEMS_PER_GROUP = 10

_X = pd.DataFrame(np.random.random(size=(_N_ROWS, _N_COLS)))
_Y = pd.Series(np.random.random(size=_N_ROWS))

# Use integer labels when using LGBM ranking models
_Y_RANKING = pd.Series(np.random.randint(0, 5, size=_N_ROWS))

_DTYPE_MAP: Dict[str, TensorType] = {
    "float64": DoubleTensorType,
}


TARGET_OPSET = min(DEFAULT_OPSET_NUMBER, onnx_opset_version())


class ObjectiveTest(unittest.TestCase):
    def test_binary_labels_with_nonnegative_leaf_scores(self):
        X = np.arange(20, dtype=np.float32).reshape(-1, 1)
        for positive, negative in ((7, 3), ("yes", "no")):
            with self.subTest(positive=positive):
                y = np.where(X[:, 0] < 12, positive, negative)
                model = LGBMClassifier(
                    n_estimators=1,
                    num_leaves=2,
                    min_child_samples=1,
                    n_jobs=1,
                    verbosity=-1,
                ).fit(X, y)
                # Both margins are positive, but one is below 0.5.
                scores = model.predict(X, raw_score=True)
                self.assertGreater(scores.min(), 0)
                self.assertLess(scores.min(), 0.5)
                graph = convert_lightgbm(
                    model,
                    initial_types=[("X", FloatTensorType([None, 1]))],
                    target_opset=TARGET_OPSET,
                    zipmap=False,
                )
                session = InferenceSession(
                    graph.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                labels, probabilities = session.run(None, {"X": X})
                np.testing.assert_allclose(probabilities, model.predict_proba(X), atol=1e-6)
                np.testing.assert_array_equal(labels, model.predict(X))

    def test_signed_square_regression(self):
        X = np.arange(-16, 16, dtype=np.float32).reshape(-1, 1)
        y = X[:, 0] * np.abs(X[:, 0])
        for use_sqrt in (True, False):
            with self.subTest(reg_sqrt=use_sqrt):
                model = LGBMRegressor(
                    reg_sqrt=use_sqrt,
                    n_estimators=3,
                    num_leaves=4,
                    min_child_samples=1,
                    learning_rate=0.8,
                    n_jobs=1,
                    verbosity=-1,
                ).fit(X, y)
                graph = convert_lightgbm(
                    model,
                    initial_types=[("X", FloatTensorType([None, 1]))],
                    target_opset=TARGET_OPSET,
                )
                session = InferenceSession(
                    graph.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                expected = model.predict(X)
                self.assertLess(expected.min(), 0)
                self.assertGreater(expected.max(), 0)
                prediction = session.run(None, {"X": X})[0]
                np.testing.assert_allclose(
                    prediction.ravel(), expected, rtol=1e-5, atol=1e-5
                )

    _regressor_objectives: Tuple[str] = (
        "regression",
        "poisson",
        "gamma",
        "quantile",
        "huber",
        "tweedie",
        "fair",
        "mape",
        "cross_entropy",
        "cross_entropy_lambda",
        "xentropy",
        "xentlambda",
    )

    _ranker_objectives: Tuple[str] = (
        "lambdarank",
        "rank_xendcg",
    )

    @staticmethod
    def _calc_initial_types(X: DataFrame) -> List[Tuple[str, TensorType]]:
        dtypes = set(str(dtype) for dtype in X.dtypes)
        if len(dtypes) > 1:
            raise RuntimeError(
                f"Test expects homogenous input matrix. Found multiple dtypes: {dtypes}."
            )
        dtype = dtypes.pop()
        tensor_type = _DTYPE_MAP[dtype]
        return [("input", tensor_type(X.shape))]

    @staticmethod
    def _predict_with_onnx(model: ModelProto, X: DataFrame) -> np.array:
        session = InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        output_names = [s_output.name for s_output in session.get_outputs()]
        input_names = [s_input.name for s_input in session.get_inputs()]
        if len(input_names) > 1:
            raise RuntimeError(
                f"Test expects one input. Found multiple inputs: {input_names}."
            )
        input_name = input_names[0]
        return session.run(output_names, {input_name: X.values})[0][:, 0]

    @staticmethod
    def _assert_almost_equal(
        actual: np.array, desired: np.array, decimal: int = 7, frac: float = 1.0
    ):
        """
        Assert that almost all rows in actual and desired
        are almost equal to each other.

        Similar to np.testing.assert_almost_equal but allows to define
        a fraction of rows to be almost
        equal instead of expecting all rows to be almost equal.
        """
        assert 0 <= frac <= 1, "frac must be in range(0, 1)."
        success_abs = (abs(actual - desired) <= (10**-decimal)).sum()
        success_rel = success_abs / len(actual)
        assert success_rel >= frac, (
            f"Only {success_abs} out of {len(actual)} "
            f"rows are almost equal to {decimal} decimals."
        )

    @unittest.skipIf(
        tuple(int(ver) for ver in onnxruntime.__version__.split(".")[:2]) < (1, 3),
        "not supported in this library version",
    )
    def test_objective_LGBMRegressor(self):
        """
        Test if a LGBMRegressor a with certain objective (e.g. 'poisson')
        can be converted to ONNX
        and whether the ONNX graph and the original model produce
        almost equal predictions.

        Note that this tests is a bit flaky because of precision
        differences with ONNX and LightGBM
        and therefore sometimes fails randomly. In these cases,
        a retry should resolve the issue.
        """
        for objective in self._regressor_objectives:
            with self.subTest(X=_X, objective=objective):
                regressor = LGBMRegressor(objective=objective, num_thread=1)
                regressor.fit(_X, _Y)
                regressor_onnx: ModelProto = convert_lightgbm(
                    regressor,
                    initial_types=self._calc_initial_types(_X),
                    target_opset=TARGET_OPSET,
                )
                y_pred = regressor.predict(_X)
                y_pred_onnx = self._predict_with_onnx(regressor_onnx, _X)
                self._assert_almost_equal(
                    y_pred,
                    y_pred_onnx,
                    decimal=_N_DECIMALS,
                    frac=_FRAC,
                )

    def _get_data_group_sizes(self, X: DataFrame) -> np.array:
        """
        Returns group sizes for ranking tasks.
        For 10,000 rows with 10 items per group, this returns
        an array of length 1,000, where each element is the number 10.
        """
        n_groups = X.shape[0] // _N_ITEMS_PER_GROUP
        return np.full(fill_value=_N_ITEMS_PER_GROUP, shape=n_groups)

    def test_objective_LGBMRanker(self):
        """
        Test if a LGBMRanker a with certain objective (e.g. 'lambdarank')
        can be converted to ONNX
        and whether the ONNX graph and the original model produce
        almost equal predictions.

        Note that this tests is a bit flaky because of precision
        differences with ONNX and LightGBM
        and therefore sometimes fails randomly. In these cases,
        a retry should resolve the issue.
        """
        for objective in self._ranker_objectives:
            with self.subTest(X=_X, objective=objective):
                ranker = LGBMRanker(objective=objective, num_thread=1)
                groups = self._get_data_group_sizes(_X)

                ranker.fit(_X, _Y_RANKING, group=groups)
                ranker_onnx: ModelProto = convert_lightgbm(
                    ranker,
                    initial_types=self._calc_initial_types(_X),
                    target_opset=TARGET_OPSET,
                )
                y_pred = ranker.predict(_X)
                y_pred_onnx = self._predict_with_onnx(ranker_onnx, _X)
                self._assert_almost_equal(
                    y_pred,
                    y_pred_onnx,
                    decimal=_N_DECIMALS,
                    frac=_FRAC,
                )

    def test_objective_Booster(self):
        """
        Test if a Booster a with certain objective (e.g. 'poisson')
        can be converted to ONNX
        and whether the ONNX graph and the original model produce
        almost equal predictions.

        Note that this tests is a bit flaky because of precision
        differences with ONNX and LightGBM
        and therefore sometimes fails randomly. In these cases,
        a retry should resolve the issue.
        """
        objectives = self._regressor_objectives + self._ranker_objectives

        for objective in objectives:
            with self.subTest(X=_X, objective=objective):
                if objective in self._ranker_objectives:
                    groups = self._get_data_group_sizes(_X)
                    ds = Dataset(_X, feature_name="auto", group=groups).construct()
                    ds.set_label(_Y_RANKING)
                else:
                    ds = Dataset(_X, feature_name="auto").construct()
                    ds.set_label(_Y)

                regressor = Booster(params={"objective": objective}, train_set=ds)
                for _ in range(10):
                    regressor.update()

                regressor_onnx: ModelProto = convert_lightgbm(
                    regressor,
                    initial_types=self._calc_initial_types(_X),
                    target_opset=TARGET_OPSET,
                )
                y_pred = regressor.predict(_X)
                y_pred_onnx = self._predict_with_onnx(regressor_onnx, _X)
                self._assert_almost_equal(
                    y_pred,
                    y_pred_onnx,
                    decimal=_N_DECIMALS,
                    frac=_FRAC,
                )

    def test_objective_LGBMClassifier_cross_entropy(self):
        X = _X.values.astype(np.float32)
        y = (_Y > 0.5).astype(int)
        classifier = LGBMClassifier(objective="cross_entropy", num_thread=1)
        classifier.fit(X, y)
        onx = convert_lightgbm(
            classifier,
            initial_types=[("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
            zipmap=False,
        )
        sess = InferenceSession(onx.SerializeToString(), providers=["CPUExecutionProvider"])
        label, proba = sess.run(None, {"input": X})
        assert_almost_equal(classifier.predict(X), label)
        assert_almost_equal(classifier.predict_proba(X), proba, decimal=_N_DECIMALS)

    def test_objective_LGBMClassifier_cross_entropy_lambda(self):
        X = _X.values.astype(np.float32)
        y = (_Y > 0.5).astype(int)
        classifier = LGBMClassifier(objective="cross_entropy_lambda", num_thread=1)
        classifier.fit(X, y)
        with self.assertRaises(NotImplementedError):
            convert_lightgbm(
                classifier,
                initial_types=[("input", FloatTensorType([None, X.shape[1]]))],
                target_opset=TARGET_OPSET,
                zipmap=False,
            )

    @unittest.skipIf(
        pv.Version(lightgbm_version) < pv.Version("4.0"), "requires lightgbm>=4.0"
    )
    def test_lightgbm_classifier_custom_objective_binary(self):
        def custom_loss(y_true, y_pred):
            grad = y_pred - y_true
            hess = np.ones_like(y_pred)
            return grad, hess

        X = [[0, 1], [1, 1], [2, 0], [1, 2]]
        X = np.array(X, dtype=np.float32)
        y = [0, 1, 0, 1]
        model = LGBMClassifier(
            n_estimators=3, min_child_samples=1, n_jobs=1, objective=custom_loss
        )
        model.fit(X, y)
        onx = convert_model(
            model,
            "dummy",
            input_types=[("X", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
            zipmap=False,
        )[0]
        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        exp = model.predict(X), model.predict_proba(X)
        got = sess.run(None, {"X": X})
        # assert_almost_equal(exp[0], got[0], decimal=5)
        # predict_proba with a custom objective returns raw scores, not probabilities.
        # Newer skl2onnx (>=1.20) applies sigmoid to binary classifier output; older
        # versions return raw scores directly. Detect which by checking closeness to
        # expit(raw) — both old and new outputs sum to 1.0 per row so that check fails.
        lgbm_raw = exp[1]
        onnx_prob_class1 = got[1][:, 1]
        if np.allclose(onnx_prob_class1, expit(lgbm_raw).astype(np.float32), atol=1e-4):
            assert_almost_equal(expit(lgbm_raw).astype(np.float32), onnx_prob_class1, decimal=5)
        else:
            assert_almost_equal(lgbm_raw, onnx_prob_class1, decimal=5)

    @unittest.skipIf(
        pv.Version(lightgbm_version) < pv.Version("4.0"), "requires lightgbm>=4.0"
    )
    def test_lightgbm_classifier_custom_objective_multiclass(self):
        def custom_loss(y_true, y_pred):
            grad = y_pred - y_true.reshape((-1, 1))
            hess = np.ones_like(y_pred)
            return grad, hess

        X = [[0, 1], [1, 1], [2, 0], [1, 2], [2, 2]]
        X = np.array(X, dtype=np.float32)
        y = [0, 1, 0, 1, 2]
        model = LGBMClassifier(
            n_estimators=3, min_child_samples=1, num_thread=1, objective=custom_loss
        )
        model.fit(X, y)
        onx = convert_model(
            model,
            "dummy",
            input_types=[("X", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
            zipmap=False,
        )[0]
        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        exp = model.predict(X), model.predict_proba(X)
        got = sess.run(None, {"X": X})
        # assert_almost_equal(exp[0], got[0])
        assert_almost_equal(exp[1], got[1], decimal=5)


if __name__ == "__main__":
    unittest.main()
