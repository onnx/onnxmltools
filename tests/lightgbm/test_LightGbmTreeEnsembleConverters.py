# SPDX-License-Identifier: Apache-2.0

import unittest

import lightgbm
import numpy
from numpy.testing import assert_almost_equal
from onnx.defs import onnx_opset_version
from lightgbm import LGBMClassifier, LGBMRegressor
import onnxruntime
from onnxmltools.convert.common.data_types import FloatTensorType
from onnxmltools.convert.common.onnx_ex import DEFAULT_OPSET_NUMBER
from onnxmltools.convert import convert_lightgbm
from onnxmltools.utils import dump_data_and_model
from onnxmltools.utils import dump_binary_classification, dump_multiple_classification
from onnxmltools.utils import dump_single_regression
from onnxmltools.utils.tests_helper import convert_model

TARGET_OPSET = min(DEFAULT_OPSET_NUMBER, onnx_opset_version())


class TestLightGbmTreeEnsembleModels(unittest.TestCase):
    def test_lightgbm_classifier_binary(self):
        model = LGBMClassifier(n_estimators=3, min_child_samples=1, num_thread=1)
        dump_binary_classification(model)

    def test_lightgbm_classifier_multiple(self):
        model = LGBMClassifier(n_estimators=3, min_child_samples=1, num_thread=1)
        dump_multiple_classification(model)

    def test_lightgbm_classifier_zipmap(self):
        X = [[0, 1], [1, 1], [2, 0], [1, 2]]
        X = numpy.array(X, dtype=numpy.float32)
        y = [0, 1, 0, 1]
        model = LGBMClassifier(n_estimators=3, min_child_samples=1, num_thread=1)
        model.fit(X, y)
        onx = convert_model(
            model,
            "dummy",
            input_types=[("X", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )[0]
        assert "ZipMap" in [n.op_type for n in onx.graph.node]

    def test_lightgbm_classifier_unsigned_and_boolean_labels(self):
        X = numpy.arange(48, dtype=numpy.float32).reshape(-1, 1)
        for labels in (
            numpy.array([3, 7], dtype=numpy.uint8),
            numpy.array([False, True]),
        ):
            model = LGBMClassifier(
                n_estimators=3, min_child_samples=1, n_jobs=1, verbosity=-1
            ).fit(X, numpy.repeat(labels, 24))
            for zipmap in (True, False):
                with self.subTest(dtype=labels.dtype, zipmap=zipmap):
                    onx = convert_lightgbm(
                        model,
                        initial_types=[("X", FloatTensorType([None, 1]))],
                        target_opset=TARGET_OPSET,
                        zipmap=zipmap,
                    )
                    sess = onnxruntime.InferenceSession(
                        onx.SerializeToString(), providers=["CPUExecutionProvider"]
                    )
                    predicted, probabilities = sess.run(None, {"X": X})
                    numpy.testing.assert_array_equal(predicted, model.predict(X))
                    if zipmap:
                        probabilities = [
                            [row[int(label)] for label in labels] for row in probabilities
                        ]
                    assert_almost_equal(probabilities, model.predict_proba(X), decimal=6)

    def test_lightgbm_classifier_label_outside_int64(self):
        X = numpy.arange(48, dtype=numpy.float32).reshape(-1, 1)
        labels = numpy.array([0, 2**63], dtype=numpy.uint64)
        model = LGBMClassifier(n_estimators=1, n_jobs=1, verbosity=-1).fit(
            X, numpy.repeat(labels, 24)
        )
        with self.assertRaisesRegex(ValueError, "int64"):
            convert_lightgbm(model, initial_types=[("X", FloatTensorType([None, 1]))])

    def test_lightgbm_classifier_nozipmap(self):
        X = [[0, 1], [1, 1], [2, 0], [1, 2], [1, 5], [6, 2]]
        X = numpy.array(X, dtype=numpy.float32)
        y = [0, 1, 0, 1, 1, 0]
        model = LGBMClassifier(
            n_estimators=3, min_child_samples=1, max_depth=2, num_thread=1
        )
        model.fit(X, y)
        onx = convert_model(
            model,
            "dummy",
            input_types=[("X", FloatTensorType([None, X.shape[1]]))],
            zipmap=False,
            target_opset=TARGET_OPSET,
        )
        assert "zipmap" not in str(onx).lower()
        onxs = onx[0].SerializeToString()
        try:
            sess = onnxruntime.InferenceSession(
                onxs, providers=["CPUExecutionProvider"]
            )
        except Exception as e:
            raise AssertionError(
                "Model cannot be loaded by onnxruntime due to %r\n%s." % (e, onx[0])
            )
        exp = model.predict(X), model.predict_proba(X)
        got = sess.run(None, {"X": X})
        assert_almost_equal(exp[0], got[0])
        assert_almost_equal(exp[1], got[1])

    def test_lightgbm_classifier_nozipmap2(self):
        X = [[0, 1], [1, 1], [2, 0], [1, 2], [1, 5], [6, 2]]
        X = numpy.array(X, dtype=numpy.float32)
        y = [0, 1, 0, 1, 1, 0]
        model = LGBMClassifier(
            n_estimators=3, min_child_samples=1, max_depth=2, num_thread=1
        )
        model.fit(X, y)
        onx = convert_lightgbm(
            model,
            "dummy",
            initial_types=[("X", FloatTensorType([None, X.shape[1]]))],
            zipmap=False,
            target_opset=TARGET_OPSET,
        )
        assert "zipmap" not in str(onx).lower()
        onxs = onx.SerializeToString()
        try:
            sess = onnxruntime.InferenceSession(
                onxs, providers=["CPUExecutionProvider"]
            )
        except Exception as e:
            raise AssertionError(
                "Model cannot be loaded by onnxruntime due to %r\n%s." % (e, onx)
            )
        exp = model.predict(X), model.predict_proba(X)
        got = sess.run(None, {"X": X})
        assert_almost_equal(exp[0], got[0])
        assert_almost_equal(exp[1], got[1])

    def test_lightgbm_classifier_sigmoid(self):
        rng = numpy.random.RandomState(0)
        X = rng.randn(200, 4).astype(numpy.float32)
        y_bin = (X[:, 0] + X[:, 1] > 0).astype(int)
        y_multi = numpy.digitize(X[:, 0] + X[:, 2], [-1, 0, 1])
        params = dict(n_estimators=5, num_leaves=5, num_thread=1, verbose=-1)
        for model, y in [
            (LGBMClassifier(sigmoid=0.5, **params), y_bin),
            (LGBMClassifier(objective="multiclassova", **params), y_multi),
            (LGBMClassifier(objective="multiclassova", sigmoid=2.0, **params), y_multi),
        ]:
            with self.subTest(model=model):
                model.fit(X, y)
                onx = convert_lightgbm(
                    model,
                    initial_types=[("X", FloatTensorType([None, X.shape[1]]))],
                    zipmap=False,
                    target_opset=TARGET_OPSET,
                )
                sess = onnxruntime.InferenceSession(
                    onx.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                got = sess.run(None, {"X": X})
                assert_almost_equal(model.predict(X), got[0])
                assert_almost_equal(model.predict_proba(X), got[1], decimal=5)

    def test_lightgbm_regressor(self):
        model = LGBMRegressor(n_estimators=3, min_child_samples=1, num_thread=1)
        dump_single_regression(model)

    def test_lightgbm_regressor1(self):
        model = LGBMRegressor(n_estimators=1, min_child_samples=1, num_thread=1)
        dump_single_regression(model, suffix="1")

    def test_lightgbm_regressor2(self):
        model = LGBMRegressor(
            n_estimators=2, max_depth=1, min_child_samples=1, num_thread=1
        )
        dump_single_regression(model, suffix="2")

    def test_lightgbm_linear_tree_not_supported(self):
        rng = numpy.random.RandomState(0)
        X = rng.randn(100, 3).astype(numpy.float32)
        y = X[:, 0] * 2 + X[:, 1]
        model = LGBMRegressor(linear_tree=True, n_estimators=3, num_thread=1, verbose=-1)
        model.fit(X, y)
        with self.assertRaises(NotImplementedError):
            convert_lightgbm(
                model,
                initial_types=[("X", FloatTensorType([None, X.shape[1]]))],
                target_opset=TARGET_OPSET,
            )

    def test_lightgbm_booster_classifier(self):
        X = [[0, 1], [1, 1], [2, 0], [1, 2]]
        X = numpy.array(X, dtype=numpy.float32)
        y = [0, 1, 0, 1]
        data = lightgbm.Dataset(X, label=y)
        model = lightgbm.train(
            {
                "boosting_type": "gbdt",
                "objective": "binary",
                "n_estimators": 3,
                "min_child_samples": 1,
                "num_thread": 1,
            },
            data,
        )
        model_onnx, prefix = convert_model(
            model,
            "tree-based classifier",
            [("input", FloatTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        dump_data_and_model(
            X,
            model,
            model_onnx,
            basename=prefix + "BoosterBin" + model.__class__.__name__,
        )

    def test_lightgbm_booster_classifier_nozipmap(self):
        X = [[0, 1], [1, 1], [2, 0], [1, 2]]
        X = numpy.array(X, dtype=numpy.float32)
        y = [0, 1, 0, 1]
        data = lightgbm.Dataset(X, label=y)
        model = lightgbm.train(
            {
                "boosting_type": "gbdt",
                "objective": "binary",
                "n_estimators": 3,
                "min_child_samples": 1,
                "num_thread": 1,
            },
            data,
        )
        model_onnx, prefix = convert_model(
            model,
            "tree-based classifier",
            [("input", FloatTensorType([None, 2]))],
            zipmap=False,
            target_opset=TARGET_OPSET,
        )
        assert "zipmap" not in str(model_onnx).lower()
        dump_data_and_model(
            X,
            model,
            model_onnx,
            basename=prefix + "BoosterBin" + model.__class__.__name__,
        )

    def test_lightgbm_booster_classifier_zipmap(self):
        X = [[0, 1], [1, 1], [2, 0], [1, 2]]
        X = numpy.array(X, dtype=numpy.float32)
        y = [0, 1, 0, 1]
        data = lightgbm.Dataset(X, label=y)
        model = lightgbm.train(
            {
                "boosting_type": "gbdt",
                "objective": "binary",
                "n_estimators": 3,
                "min_child_samples": 1,
                "num_thread": 1,
            },
            data,
        )
        model_onnx, prefix = convert_model(
            model,
            "tree-based classifier",
            [("input", FloatTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        assert "zipmap" in str(model_onnx).lower()
        dump_data_and_model(
            X,
            model,
            model_onnx,
            basename=prefix + "BoosterBin" + model.__class__.__name__,
        )

    def test_lightgbm_booster_multi_classifier(self):
        X = [[0, 1], [1, 1], [2, 0], [1, 2], [-1, 2], [1, -2]]
        X = numpy.array(X, dtype=numpy.float32)
        y = [0, 1, 0, 1, 2, 2]
        data = lightgbm.Dataset(X, label=y)
        model = lightgbm.train(
            {
                "boosting_type": "gbdt",
                "objective": "multiclass",
                "n_estimators": 3,
                "min_child_samples": 1,
                "num_class": 3,
                "num_thread": 1,
            },
            data,
        )
        model_onnx, prefix = convert_model(
            model,
            "tree-based classifier",
            [("input", FloatTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        dump_data_and_model(
            X,
            model,
            model_onnx,
            basename=prefix + "BoosterBin" + model.__class__.__name__,
        )
        try:
            from onnxruntime import InferenceSession
        except ImportError:
            # onnxruntime not installed (python 2.7)
            return
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        out = sess.get_outputs()
        names = [o.name for o in out]
        assert names == ["label", "probabilities"]

    def test_lightgbm_booster_regressor(self):
        X = [[0, 1], [1, 1], [2, 0]]
        X = numpy.array(X, dtype=numpy.float32)
        y = [0, 1, 1.1]
        data = lightgbm.Dataset(X, label=y)
        model = lightgbm.train(
            {
                "boosting_type": "gbdt",
                "objective": "regression",
                "n_estimators": 3,
                "min_child_samples": 1,
                "max_depth": 1,
                "num_thread": 1,
            },
            data,
        )
        model_onnx, prefix = convert_model(
            model,
            "tree-based binary classifier",
            [("input", FloatTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        dump_data_and_model(
            X,
            model,
            model_onnx,
            basename=prefix + "BoosterBin" + model.__class__.__name__,
        )

    def test_lightgbm_random_forest(self):
        rng = numpy.random.RandomState(0)
        X = rng.randn(200, 4).astype(numpy.float32)
        y_reg = X[:, 0] * 2 + X[:, 1] + rng.randn(200) * 0.1
        y_bin = (X[:, 0] + X[:, 1] > 0).astype(int)
        y_multi = numpy.digitize(X[:, 0] + X[:, 2], [-1, 0, 1])
        params = dict(
            boosting_type="rf",
            bagging_freq=1,
            bagging_fraction=0.7,
            n_estimators=7,
            num_leaves=5,
            num_thread=1,
            verbose=-1,
        )
        for model, y in [
            (LGBMRegressor(**params), y_reg),
            (LGBMRegressor(objective="poisson", **params), numpy.exp(y_reg / 4)),
            (LGBMClassifier(**params), y_bin),
            (LGBMClassifier(**params), y_multi),
            (LGBMRegressor(**{**params, "boosting_type": "random_forest"}), y_reg),
        ]:
            with self.subTest(model=model, n_classes=len(numpy.unique(y))):
                model.fit(X, y)
                onx = convert_lightgbm(
                    model,
                    initial_types=[("X", FloatTensorType([None, X.shape[1]]))],
                    zipmap=False,
                    target_opset=TARGET_OPSET,
                )
                sess = onnxruntime.InferenceSession(
                    onx.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                got = sess.run(None, {"X": X})
                if isinstance(model, LGBMClassifier):
                    assert_almost_equal(model.predict(X), got[0])
                    assert_almost_equal(model.predict_proba(X), got[1], decimal=5)
                else:
                    assert_almost_equal(model.predict(X), got[0].ravel(), decimal=5)

        # a native Booster trained in random forest mode
        booster_params = {
            k: v for k, v in params.items() if k not in ("boosting_type", "n_estimators")
        }
        booster = lightgbm.train(
            {"boosting": "rf", "objective": "regression", **booster_params},
            lightgbm.Dataset(X, label=y_reg),
            num_boost_round=7,
        )
        onx = convert_lightgbm(
            booster,
            initial_types=[("X", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, {"X": X})
        assert_almost_equal(booster.predict(X), got[0].ravel(), decimal=5)


if __name__ == "__main__":
    unittest.main()
