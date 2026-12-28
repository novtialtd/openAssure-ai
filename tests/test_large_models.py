"""Models with more columns than the exact method can handle."""
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression

from openassureai import (DomainConstraints, RegressionAdapter, SklearnAdapter, explain_regression, shap_explain,
                          shap_regression)
from openassureai.binding import TabularBinding

needs_shap = pytest.mark.skipif(importlib.util.find_spec("shap") is None, reason="needs SHAP")


def classifier(columns):
    x, y = make_classification(300, columns, n_informative=6, random_state=0)
    x = pd.DataFrame(x, columns=[f"f{i}" for i in range(columns)])
    return SklearnAdapter(HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(x, y)), x


def regression(columns):
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(200, columns)), columns=[f"f{i}" for i in range(columns)])
    weights = rng.normal(size=columns)
    return RegressionAdapter(LinearRegression().fit(x, x.to_numpy() @ weights)), x, weights


@needs_shap
@pytest.mark.parametrize("columns", [30, 100])
def test_shap_gives_the_same_answer_every_time(columns):
    adapter, x = classifier(columns)
    np.random.seed(5)
    before = np.random.get_state()[1].copy()
    batch = shap_explain(adapter, x.head(32), x.iloc[[200, 201]], 1)
    assert (np.random.get_state()[1] == before).all()
    np.random.seed(6)
    alone = shap_explain(adapter, x.head(32), x.iloc[[201]], 1)[0]
    assert alone.values == batch[1].values
    assert abs(alone.metadata["additivity_residual"]) < 1e-6
    assert alone.metadata["evaluations"] == max(500, 20 * (2 * columns + 1))


@needs_shap
def test_default_effort_agrees_with_a_much_longer_run():
    adapter, x = classifier(100)
    usual = shap_explain(adapter, x.head(32), x.iloc[[200]], 1)[0]
    longer = shap_explain(adapter, x.head(32), x.iloc[[200]], 1, max_evals=40000)[0]
    largest = max(map(abs, longer.values.values()))
    assert max(abs(usual.values[k] - longer.values[k]) for k in x) < .1 * largest
    assert usual.summary()[0]["feature"] == longer.summary()[0]["feature"]
    for bad in (200, 50001, 500.):
        with pytest.raises(ValueError, match="max_evals"):
            shap_explain(adapter, x.head(32), x.iloc[[200]], 1, max_evals=bad)


@needs_shap
def test_shap_regression_matches_known_and_exact_values():
    adapter, x, weights = regression(40)
    result = shap_regression(adapter, x.head(32), x.iloc[[100]])[0]
    expected = weights * (x.iloc[100] - x.head(32).mean()).to_numpy()
    np.testing.assert_allclose(list(result.values.values()), expected, atol=1e-6)
    assert abs(result.residual) < 1e-6
    adapter, x, _ = regression(6)
    exact = explain_regression(adapter, x.head(32), x.iloc[[100]])[0]
    assert shap_regression(adapter, x.head(32), x.iloc[[100]])[0].values == pytest.approx(exact.values)
    with pytest.raises(ValueError, match="budget"):
        shap_regression(adapter, pd.DataFrame(np.zeros((2, 101))).rename(columns=str),
                        pd.DataFrame(np.zeros((1, 101))).rename(columns=str))


@needs_shap
@pytest.mark.parametrize("columns", [30, 100])
def test_binding_chooses_shap_for_large_classifiers(columns):
    adapter, x = classifier(columns)
    model = TabularBinding("big", "v1", adapter, x.head(40), targets=[1],
                           constraints=DomainConstraints(bounds={f"f{i}": (-6, 6) for i in range(columns)}))
    assert model.methods == ("shap",)
    values = x.iloc[200].to_dict()
    first = model.explain(values, 1, "shap", audit=True, report_id="r")
    json.dumps(first, allow_nan=False)
    again = model.explain(values, 1, "shap", audit=True, report_id="r")
    assert {**again, "created_at": None} == {**first, "created_at": None}
    assert len(model.global_(x.head(5).to_dict("records"), 1)["importance"]) == columns
    assert model.counterfactual(values, 1, .5, "flip", max_attempts=50)["status"] in ("found", "not_found")


@needs_shap
def test_binding_explains_large_regressions():
    adapter, x, _ = regression(40)
    model = TabularBinding("price", "v1", adapter, x.head(32), targets=[0], task="regression")
    result = model.explain(x.iloc[100].to_dict(), 0, "shap", audit=True, report_id="r")
    json.dumps(result, allow_nan=False)
    assert len(result["attribution"]["values"]) == 40 and result["assurance"]


def test_binding_limits_and_defaults(monkeypatch):
    adapter, x = classifier(8)
    assert TabularBinding("m", "v1", adapter, x.head(5), targets=[1]).methods == ("exact",)
    adapter, x = classifier(9)
    with pytest.raises(ValueError, match="leave methods unset"):
        TabularBinding("m", "v1", adapter, x.head(5), targets=[1], methods=("exact",))
    with pytest.raises(ValueError, match="1–100"):
        TabularBinding("m", "v1", adapter, pd.DataFrame(np.zeros((1, 101))).rename(columns=str), targets=[1])
    monkeypatch.setitem(sys.modules, "shap", None)
    with pytest.raises(ValueError, match="needs SHAP"):
        TabularBinding("m", "v1", adapter, x.head(5), targets=[1])
