"""Word columns and missing values across every tabular explainer."""
import asyncio
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from openassureai import (DomainConstraints, RegressionAdapter, SklearnAdapter, TorchAdapter, assess,
                          audit_ranking, explain_regression, global_importance, lime_explain,
                          optimize_counterfactuals, pairwise_permutation_interactions, score,
                          search_counterfactual, shap_explain, shap_interactions, tabular_ranking_case)
from openassureai.binding import TabularBinding
from openassureai.tables import Codes, align

NAMES = ["income", "job", "age"]

needs_shap = pytest.mark.skipif(importlib.util.find_spec("shap") is None, reason="needs SHAP")


def data(kind="str", missing=True, rows=160):
    rng = np.random.default_rng(3)
    table = pd.DataFrame({"income": rng.normal(50, 12, rows).round(1),
                          "job": rng.choice(["nurse", "teacher", "driver"], rows),
                          "age": rng.integers(20, 70, rows)}, columns=NAMES)
    y = ((table.income > 50).astype(int) + (table.job == "nurse").astype(int) * 2 >= 2).astype(int)
    if kind == "object":
        table["job"] = table["job"].astype(object)
    if missing:
        table.loc[::9, "income"] = np.nan
        table.loc[4::11, "job"] = None if kind == "object" else np.nan
    if kind == "category":
        table["job"] = table["job"].astype("category")
    return table, y


def pipeline(final, marker=np.nan):
    return make_pipeline(ColumnTransformer([
        ("n", SimpleImputer(), ["income", "age"]),
        ("c", make_pipeline(SimpleImputer(missing_values=marker, strategy="constant", fill_value="none"),
                            OneHotEncoder(handle_unknown="ignore")), ["job"])]), final)


def classifier(kind="str"):
    x, y = data(kind)
    if kind == "category":
        return SklearnAdapter(HistGradientBoostingClassifier(max_iter=20, random_state=0,
                                                             categorical_features=["job"]).fit(x, y)), x
    return SklearnAdapter(pipeline(LogisticRegression(max_iter=2000), None if kind == "object" else np.nan).fit(x, y)), x


class Strict:
    """A model that fails unless it receives exactly the column types it was trained on."""
    classes_ = [0, 1]

    def __init__(self, inner, dtype):
        self.inner, self.dtype = inner, dtype

    def predict_proba(self, x):
        assert x["job"].dtype == self.dtype
        assert pd.api.types.is_numeric_dtype(x["income"].dtype) and pd.api.types.is_numeric_dtype(x["age"].dtype)
        return self.inner.predict_proba(x)


@needs_shap
@pytest.mark.parametrize("kind", ["str", "object", "category"])
def test_shap_matches_exact_values_and_keeps_column_types(kind):
    adapter, x = classifier(kind)
    adapter = SklearnAdapter(Strict(adapter.model, x["job"].dtype))
    bg = x.head(20)
    for i in (30, 9, 4):  # complete row, missing income, missing job
        row = x.iloc[[i]]
        matrix, baseline = shap_interactions(adapter, bg, row, 1)
        result = shap_explain(adapter, bg, row, 1)[0]
        assert result.baseline == pytest.approx(baseline)
        np.testing.assert_allclose([result.values[n] for n in NAMES], matrix.sum(axis=1), atol=1e-3)  # SHAP samples orderings
        assert result.prediction == pytest.approx(float(score(adapter, row, 1)[0]))


@needs_shap
def test_word_that_drives_the_model_ranks_first():
    x, _ = data(missing=False)
    y = (x.job == "nurse").astype(int)
    adapter = SklearnAdapter(pipeline(LogisticRegression(max_iter=2000)).fit(x, y))
    row = x[x.job == "nurse"].head(1)
    for result in (shap_explain(adapter, x.head(30), row, 1)[0], lime_explain(adapter, x, row, 1)):
        assert result.summary()[0]["feature"] == "job" and result.values["job"] > 0
    assert next(iter(global_importance(adapter, x, target=1))) == "job"
    conditions = lime_explain(adapter, x, row, 1).metadata["conditions"]
    assert any(text == "job=nurse" for text, _ in conditions)


def test_lime_accepts_missing_words_and_refuses_missing_numbers():
    x, y = data()
    x["income"] = x["income"].fillna(50.)
    adapter = SklearnAdapter(pipeline(LogisticRegression(max_iter=2000)).fit(x, y))
    result = lime_explain(adapter, x, x.iloc[[4]], 1)
    assert any(text == "job=missing" for text, _ in result.metadata["conditions"])
    x.loc[0, "income"] = np.nan
    with pytest.raises(ValueError, match="use SHAP or exact"):
        lime_explain(adapter, x, x.iloc[[4]], 1)


@needs_shap
@pytest.mark.parametrize("kind", ["str", "category"])
def test_quality_checks_leave_words_and_missing_values_alone(kind):
    adapter, x = classifier(kind)
    bg, row = x.head(20), x.iloc[[9]]

    def explain(r):
        assert r["job"].iloc[0] == row["job"].iloc[0] and np.isnan(r["income"].iloc[0])
        return shap_explain(adapter, bg, r, 1)[0]

    attribution = explain(row)
    report = assess(adapter, row, attribution, reference=x.iloc[[4]], explain=explain, perturbations=2)
    assert report.metrics["stability"].details["mutable"] == ["age"]
    assert report.metrics["deletion_faithfulness"].status == "measured"
    with pytest.raises(ValueError, match="numeric"):
        assess(adapter, row, attribution, explain=explain, mutable=["job"])
    case = tabular_ranking_case(attribution, adapter, row, x.iloc[[4]])
    assert case.score_removed(frozenset(NAMES)) == pytest.approx(float(score(adapter, x.iloc[[4]], 1)[0]))
    assert audit_ranking(case).to_dict()


@needs_shap
def test_stability_without_numeric_features_is_not_applicable():
    x = pd.DataFrame({"job": ["a", "b"] * 10, "town": ["p", "q", "q", "p"] * 5})
    adapter = SklearnAdapter(make_pipeline(OneHotEncoder(), LogisticRegression()).fit(x, [0, 1] * 10))

    def explain(r):
        return shap_explain(adapter, x, r, 1)[0]

    report = assess(adapter, x.iloc[[1]], explain(x.iloc[[1]]), explain=explain)
    assert report.metrics["stability"].status == "not_applicable"
    assert report.metrics["reproducibility"].value == 0


def test_regression_with_words_and_missing_values():
    x, _ = data()
    price = 10 * (x.job == "nurse") + x.age
    adapter = RegressionAdapter(pipeline(LinearRegression()).fit(x, price))
    result = explain_regression(adapter, x.head(16), x.iloc[[9]])[0]
    assert abs(result.residual) < 1e-6 and set(result.values) == set(NAMES)
    assert result.prediction == pytest.approx(float(adapter.predict_values(x.iloc[[9]])[0, 0]))


def test_pairwise_interactions_with_words():
    adapter, x = classifier("category")
    matrix = pairwise_permutation_interactions(adapter, x.head(20), x.iloc[[31]], 1)
    assert matrix.shape == (3, 3) and np.isfinite(matrix).all()


@pytest.mark.parametrize("search", [optimize_counterfactuals, search_counterfactual])
@pytest.mark.parametrize("kind", ["str", "category"])
def test_what_if_changes_words_and_keeps_missing_values(kind, search):
    adapter, x = classifier(kind)
    row = next(x.iloc[[i]] for i in range(0, len(x), 9)
               if x.job.iloc[i] in ("driver", "teacher") and score(adapter, x.iloc[[i]], 1)[0] < .5)
    limits = DomainConstraints(bounds={"income": (20, 90)}, immutable={"age"},
                               categorical={"job": ["nurse", "teacher", "driver"]})
    result = search(adapter, row, 1, limits, max_attempts=60, mutable=["job"])
    assert result.status == "found"
    found = result.alternatives[0].to_dict()["values"] if search is optimize_counterfactuals else result.alternative
    assert found["job"] == "nurse" and found["age"] == row.age.iloc[0]
    assert found["income"] is None or np.isnan(found["income"])
    if search is optimize_counterfactuals:
        json.dumps(result.to_dict(), allow_nan=False)


@needs_shap
def test_clear_errors_for_values_a_column_cannot_hold():
    adapter, x = classifier("category")
    row = x.iloc[[30]].copy()
    row["job"] = "astronaut"
    with pytest.raises(ValueError, match="Unknown category"):
        shap_explain(adapter, x.head(20), row, 1)
    row = x.iloc[[30]].astype({"age": object})
    row["age"] = "old"
    with pytest.raises(ValueError, match="'age' must contain numbers"):
        shap_explain(adapter, x.head(20), row, 1)
    with pytest.raises(ValueError, match="finite"):
        shap_explain(adapter, x.head(20), x.iloc[[30]].assign(income=np.inf), 1)
    with pytest.raises(ValueError, match="convert it"):
        shap_explain(adapter, x.head(20).assign(age=pd.Timestamp("2026-01-01")), x.iloc[[30]], 1)


def test_codes_round_trip():
    table = pd.DataFrame({"n": [1., np.nan], "k": [1, 2], "b": [True, False],
                          "w": pd.Series(["x", None], dtype=object), "c": pd.Categorical([3, 1], categories=[1, 2, 3])})
    codes = Codes(table)
    encoded = codes.encode(table)
    assert all(t == float for t in encoded.dtypes)
    pd.testing.assert_frame_equal(codes.decode(encoded.to_numpy()), table)
    aligned, = align(table, table.assign(w=[np.nan, "x"]))
    assert aligned["w"].iloc[0] is None


def test_torch_models_still_need_numbers():
    torch = pytest.importorskip("torch")
    x, _ = data(missing=False)
    with pytest.raises(ValueError):
        TorchAdapter(torch.nn.Linear(3, 2)).predict_proba(x)


def binding(kind="str", **kwargs):
    adapter, x = classifier(kind)
    options = dict(targets=[1], constraints=DomainConstraints(
        bounds={"income": (20, 90), "age": (18, 80)}, categorical={"job": ["nurse", "teacher", "driver"]}))
    return TabularBinding("loans", "v1", adapter, x.head(20), **{**options, **kwargs})


@needs_shap
@pytest.mark.parametrize("kind", ["str", "object", "category"])
def test_binding_explains_words_and_missing_values(kind):
    model = binding(kind, methods=("exact", "shap"))
    columns = {c["name"]: {k: v for k, v in c.items() if k != "example"} for c in model.describe()["columns"]}
    assert columns["job"] == {"name": "job", "kind": "category", "choices": ["driver", "nurse", "teacher"], "missing": True}
    assert columns["age"] == {"name": "age", "kind": "number", "choices": None, "missing": False}
    for method in ("exact", "shap"):
        for values in ({"income": 61.5, "job": "nurse", "age": 40}, {"income": None, "job": None, "age": 40}):
            result = model.explain(values, 1, method, audit=True, report_id="r")
            json.dumps(result, allow_nan=False)
    rows = [{"income": None, "job": "nurse", "age": 30}, {"income": 40, "job": "driver", "age": 50}] * 3
    assert set(model.global_(rows, 1)["importance"]) == set(NAMES)
    changed = model.counterfactual({"income": None, "job": "driver", "age": 40}, 1, .5, "increase", max_attempts=60)
    json.dumps(changed, allow_nan=False)
    assert changed["status"] == "found" and changed["original"]["income"] is None
    observed = model.observe({"income": None, "job": "nurse", "age": 30}, 1, "exact", observation_id="o1",
                             cohort="all", observed_at="2026-12-28T00:00:00Z")
    assert observed is not None


def test_example_inputs_are_realistic_and_accepted():
    table = pd.DataFrame({"loan": np.arange(1000., 3000, 100), "months": [12., 24., 36., 48.] * 5,
                          "rate": np.linspace(.01, .2, 20), "job": ["nurse"] * 12 + ["driver"] * 8,
                          "empty": [np.nan] * 20})
    outcome = [0, 1] * 10
    model = make_pipeline(ColumnTransformer([("n", SimpleImputer(keep_empty_features=True), ["loan", "months", "rate", "empty"]),
                                             ("w", OneHotEncoder(), ["job"])]), LogisticRegression()).fit(table, outcome)
    bound = TabularBinding("m", "v1", SklearnAdapter(model), table, targets=[1])
    described = bound.describe()
    json.dumps(described, allow_nan=False)
    example = {c["name"]: c["example"] for c in described["columns"]}
    assert example["loan"] == {"typical": 1950., "low": 1190., "high": 2710., "whole": True}
    assert example["months"] == {"typical": 24., "values": [12., 24., 36., 48.]}
    assert example["rate"]["whole"] is False and .01 < example["rate"]["low"] < example["rate"]["high"] < .2
    assert example["job"] == {"typical": "nurse"} and example["empty"] == {"typical": None}
    few = TabularBinding("m", "v1", bound.adapter, table.head(9), targets=[1], categories={"job": ["driver"]})
    assert all(c["example"] is None for c in few.describe()["columns"])
    assert np.isfinite(bound.explain({k: v["typical"] for k, v in example.items()}, 1, "exact", report_id="r")["model"]["prediction"])


@pytest.mark.parametrize("values", [
    {"income": 50, "job": "astronaut", "age": 40}, {"income": 50, "job": 3, "age": 40},
    {"income": 50, "job": "nurse", "age": None}, {"income": "50", "job": "nurse", "age": 40},
    {"income": float("inf"), "job": "nurse", "age": 40}, {"income": True, "job": "nurse", "age": 40}])
def test_binding_rejects_values_the_model_was_not_registered_for(values):
    with pytest.raises(ValueError):
        binding().explain(values, 1, "exact", report_id="r")


def test_binding_registration_options():
    extra = binding(categories={"job": ["pilot"]}, allow_missing=["age"])
    extra.explain({"income": 50, "job": "pilot", "age": None}, 1, "exact", report_id="r")
    assert extra.alignment_version != binding().alignment_version
    bad = DomainConstraints(categorical={"job": ["astronaut"]})
    for kwargs in ({"methods": ("lime",)}, {"categories": {"age": ["x"]}}, {"allow_missing": ["nope"]},
                   {"constraints": bad}, {"constraints": DomainConstraints(bounds={"job": (0, 1)})}):
        with pytest.raises(ValueError):
            binding(**kwargs)


def test_numeric_binding_identity_is_unchanged():
    """Evidence and monitoring history from earlier releases must still line up."""
    x = pd.DataFrame({"a": [0., 1., 2.], "b": [1, 0, 1]})
    model = TabularBinding("m", "v1", SklearnAdapter(LogisticRegression().fit(x, [0, 0, 1])), x, targets=[1])
    assert model.alignment_version == "577534ab9af14b567b4bfdfde7f5155e0de40a54efd93b7dcb91aaa16b707516"


def test_studio_api_accepts_words_and_missing_values():
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from openassureai.studio import create_studio
    app = create_studio([binding()], token="t" * 40)

    def call(method, path, **kwargs):
        async def go():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
                return await client.request(method, path, headers={"Authorization": "Bearer " + "t" * 40}, **kwargs)
        return asyncio.run(go())

    base = "/v1/models/loans/v1/"
    good = {"income": None, "job": "driver", "age": 40}
    assert call("GET", "/v1/control/overview").json()["models"][0]["columns"][1]["choices"] == ["driver", "nurse", "teacher"]
    assert call("POST", base + "explain", json={"values": good, "target": 1, "audit": True}).status_code == 200
    assert call("POST", base + "explain", json={"values": {**good, "job": "astronaut"}, "target": 1}).status_code == 422
    assert call("POST", base + "explain", json={"values": {**good, "job": "x" * 129}, "target": 1}).status_code == 422
    assert call("POST", base + "global", json={"rows": [good] * 3, "target": 1}).status_code == 200
    assert call("POST", base + "counterfactual", json={"values": good, "target": 1, "max_attempts": 60}).status_code == 200
    rows = [{"group": g, "outcome": i % 2, "values": good} for g in ("North", "South") for i in range(5)]
    assert call("POST", base + "cohorts", json={"rows": rows, "target": 1}).status_code == 200
