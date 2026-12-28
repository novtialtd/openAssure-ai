"""LightGBM models, through its scikit-learn style classes."""
import json

import numpy as np
import pandas as pd
import pytest

lightgbm = pytest.importorskip("lightgbm")
pytest.importorskip("shap")

from openassureai import (DomainConstraints, RegressionAdapter, SklearnAdapter, assess, explain_regression,
                          global_importance, lime_explain, optimize_counterfactuals, score, shap_explain,
                          shap_interactions, shap_regression)
from openassureai.binding import TabularBinding

SETTINGS = dict(n_estimators=60, max_depth=3, random_state=0, n_jobs=1, verbose=-1)


def table(columns=3, rows=600, words=False, missing=False):
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(rows, columns)), columns=[f"f{i}" for i in range(columns)])
    y = (x.f0 + .5 * x.f1 > 0).astype(int)
    if words:
        x["job"] = pd.Categorical(rng.choice(["driver", "nurse", "teacher"], rows))
        y = ((x.job == "nurse") & (x.f0 > -1)).astype(int)
    if missing:
        x.loc[::7, "f0"] = np.nan
    return x, y


def test_numeric_classifier_with_every_method():
    x, y = table()
    model = lightgbm.LGBMClassifier(**SETTINGS).fit(x, y)
    adapter, row = SklearnAdapter(model), x.iloc[[250]]
    np.testing.assert_allclose(score(adapter, row, 1), model.predict_proba(row)[:, 1])
    matrix, baseline = shap_interactions(adapter, x.head(32), row, 1)
    exact = dict(zip(x.columns, matrix.sum(axis=1)))
    sampled = shap_explain(adapter, x.head(32), row, 1)[0]
    assert sampled.baseline == pytest.approx(baseline, abs=1e-6)
    assert sampled.values == pytest.approx(exact, abs=5e-3)
    assert set(lime_explain(adapter, x, row, 1).values) == set(x.columns)
    assert next(iter(global_importance(adapter, x, target=1))) == "f0"
    report = assess(adapter, row, sampled, reference=x.iloc[[0]], perturbations=2,
                    explain=lambda r: shap_explain(adapter, x.head(32), r, 1)[0])
    assert report.metrics["reproducibility"].value == 0
    assert report.metrics["completeness"].details["within_tolerance"]


def test_classifier_with_words_and_missing_values():
    x, y = table(words=True, missing=True)
    adapter = SklearnAdapter(lightgbm.LGBMClassifier(**SETTINGS).fit(x, y))
    row = x[(x.job == "driver") & x.f0.isna()].head(1)
    matrix, baseline = shap_interactions(adapter, x.head(32), row, 1)
    result = shap_explain(adapter, x.head(32), row, 1)[0]
    assert result.summary()[0]["feature"] == "job" and result.values["job"] < 0
    assert matrix.sum() + baseline == pytest.approx(result.prediction, abs=1e-6)
    found = optimize_counterfactuals(adapter, row, 1, DomainConstraints(
        categorical={"job": ["driver", "nurse", "teacher"]}), max_attempts=30)
    assert found.alternatives[0].values["job"] == "nurse"
    model = TabularBinding("loans", "v1", adapter, x.head(20), targets=[1], methods=("exact", "shap"))
    for method in model.methods:
        values = {"f0": None, "f1": .2, "f2": 0, "job": "nurse"}
        json.dumps(model.explain(values, 1, method, audit=True, report_id="r"), allow_nan=False)


def test_three_classes():
    x, _ = table()
    y = np.digitize(x.f0, [-.5, .5])
    adapter = SklearnAdapter(lightgbm.LGBMClassifier(**SETTINGS).fit(x, y))
    results = [shap_explain(adapter, x.head(20), x.iloc[[250]], k)[0] for k in range(3)]
    assert sum(r.prediction for r in results) == pytest.approx(1, abs=1e-6)
    assert all(r.summary()[0]["feature"] == "f0" for r in results)


def test_regression_small_and_large():
    x, _ = table(columns=4)
    y = 100 * x.f0 + 20 * x.f1
    model = lightgbm.LGBMRegressor(**SETTINGS).fit(x, y)
    adapter = RegressionAdapter(model)
    error = model.predict(x) - y  # How far the model itself is from the formula.
    lowest = int(x.f0.argmin())
    for i in (*np.flatnonzero((x.f0.abs() < 1) & (x.f1.abs() < 1))[:5], lowest):
        moved = x.iloc[i] - x.head(32).mean()
        formula = {"f0": 100 * moved.f0, "f1": 20 * moved.f1, "f2": 0, "f3": 0}
        found = explain_regression(adapter, x.head(32), x.iloc[[i]])[0].values
        if i == lowest:
            # LightGBM averages at least 20 rows, so it flattens the extremes. The
            # explanation must follow the model, not the formula.
            assert abs(error[i]) > 20
            assert found["f0"] - formula["f0"] == pytest.approx(error[i] - error[:32].mean(), abs=5)
        else:
            assert found == pytest.approx(formula, abs=10)
    exact = explain_regression(adapter, x.head(32), x.iloc[[250]])[0]
    assert shap_regression(adapter, x.head(32), x.iloc[[250]])[0].values == pytest.approx(exact.values, abs=1)
    x, _ = table(columns=40)
    # Ask about a row where the formula itself makes f0 clearly the largest.
    at = int(((x.f0 - x.f0.head(32).mean()).abs() * 100 - (x.f1 - x.f1.head(32).mean()).abs() * 20).argmax())
    adapter = RegressionAdapter(lightgbm.LGBMRegressor(**SETTINGS).fit(x, 100 * x.f0 + 20 * x.f1))
    model = TabularBinding("price", "v1", adapter, x.head(32), targets=[0], task="regression")
    result = model.explain(x.iloc[at].to_dict(), 0, "shap", audit=True, report_id="r")
    assert result["attribution"]["summary"][0]["feature"] == "f0"


def test_native_booster_needs_the_scikit_learn_class():
    x, y = table()
    booster = lightgbm.LGBMClassifier(**SETTINGS).fit(x, y).booster_
    with pytest.raises(TypeError, match="predict_proba"):
        SklearnAdapter(booster).predict_proba(x)
