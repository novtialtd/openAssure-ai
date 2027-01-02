"""Regression checks for classifiers that expose pairwise margins."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit, softmax
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import NuSVC, SVC

from openassureai import SklearnAdapter, explore


@pytest.mark.parametrize("kind", ["svc", "pipeline", "search"])
def test_multiclass_ovo_uses_class_scores_without_changing_fitted_model(kind):
    x, y = load_iris(return_X_y=True, as_frame=True)

    def fit(shape):
        if kind == "pipeline":
            model = make_pipeline(StandardScaler(), NuSVC(decision_function_shape=shape))
        else:
            model = SVC(decision_function_shape=shape)
            if kind == "search":
                model = GridSearchCV(model, {"C": [1.0]}, cv=2)
        return model.fit(x, y)

    model = fit("ovo")
    original = model.decision_function(x)
    expected = softmax(fit("ovr").decision_function(x), axis=1)
    scores = SklearnAdapter(model).predict_proba(x)
    np.testing.assert_allclose(scores, expected)
    if kind == "svc":
        np.testing.assert_array_equal(scores.argmax(axis=1), model.predict(x))
    assert explore(model, x, x.iloc[[0]], target=0).chance == pytest.approx(expected[0, 0])
    np.testing.assert_array_equal(model.decision_function(x), original)


def test_binary_ovo_keeps_single_margin():
    x, y = load_iris(return_X_y=True)
    model = SVC(decision_function_shape="ovo").fit(x[:100], y[:100])
    scores = SklearnAdapter(model).predict_proba(x)
    np.testing.assert_allclose(scores[:, 1], expit(model.decision_function(x)))


def test_unknown_pairwise_margins_require_class_scores_but_probabilities_take_priority():
    model = SimpleNamespace(classes_=[0, 1, 2], decision_function_shape="ovo",
                            decision_function=lambda x: [[1, 2, 3]])
    with pytest.raises(ValueError, match="Pairwise"):
        SklearnAdapter(model).predict_proba([[1]])
    model.predict_proba = lambda x: [[.1, .3, .6]]
    np.testing.assert_allclose(SklearnAdapter(model).predict_proba([[1]]), [[.1, .3, .6]])
