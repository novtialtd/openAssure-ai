"""Explanations compare a case with a fair sample of the past cases, and say how many were used."""
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

from openassureai import (RegressionAdapter, build_report, explain_regression, shap_explain, shap_interactions,
                          shap_regression)
from openassureai.binding import TabularBinding
from openassureai.tables import pick_background

WEIGHTS = np.array([.004, -.002, .001])


class Line:
    """A straight-line model, so the right answer is weight * (value - average of the past cases)."""
    classes = [0, 1]

    def predict_proba(self, x):
        p = .5 + np.asarray(x, dtype=float) @ WEIGHTS
        return np.column_stack((1 - p, p))

    def predict(self, x):
        return np.asarray(x, dtype=float) @ WEIGHTS


def past(rows):
    x = pd.DataFrame(np.random.default_rng(5).uniform(0, 100, (rows, 3)), columns=["a", "b", "c"])
    return x.sort_values("a", ignore_index=True)


def reasons(x, row, **options):
    adapter, regression = Line(), RegressionAdapter(Line())
    matrix, _ = shap_interactions(adapter, x, row, 1, **options)
    found = {"exact": matrix.sum(axis=1),
             "exact regression": list(explain_regression(regression, x, row, **options)[0].values.values())}
    if find_spec("shap"):
        found["shap"] = list(shap_explain(adapter, x, row, 1, **options)[0].values.values())
        found["shap regression"] = list(shap_regression(regression, x, row, **options)[0].values.values())
    return found


def test_sorted_past_cases_do_not_skew_the_reasons():
    x, row = past(2000), pd.DataFrame([[50., 50., 50.]], columns=["a", "b", "c"])
    fair = WEIGHTS * (50 - x.mean().to_numpy())
    first_rows = WEIGHTS * (50 - x.head(40).mean().to_numpy())
    for name, found in reasons(x, row).items():
        assert found == pytest.approx(fair, abs=.03), name
        assert abs(first_rows - found).max() > .15, name


def test_every_past_case_counts_up_to_the_limit():
    x, row = past(200), pd.DataFrame([[10., 20., 30.]], columns=["a", "b", "c"])
    for name, found in reasons(x, row).items():
        assert found == pytest.approx(WEIGHTS * (row.iloc[0] - x.mean()).to_numpy(), abs=1e-9), name


def test_the_pick_is_repeatable_and_leaves_small_tables_alone():
    x = past(500)
    picked = pick_background(x, 200)
    assert len(picked) == 200 and picked.index.is_unique and picked.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(picked, pick_background(x, 200))
    assert pick_background(x.head(200), 200).equals(x.head(200))
    row = x.iloc[[3]]
    first, again = (explain_regression(RegressionAdapter(Line()), x, row)[0] for _ in range(2))
    assert first.values == again.values


def test_results_say_how_many_past_cases_were_used():
    pytest.importorskip("shap")
    x = past(1000)
    result = shap_explain(Line(), x, x.iloc[[0]], 1)[0]
    assert (result.metadata["background_rows"], result.metadata["background_given"]) == (200, 1000)
    for call in (shap_regression, explain_regression):
        found = call(RegressionAdapter(Line()), x, x.iloc[[0]], max_background=50)[0].metadata
        assert (found["background_rows"], found["background_given"]) == (50, 1000)

    def page(attribution):
        return build_report(report_id="r", model_name="m", target=1, prediction=attribution.prediction,
                            attribution=attribution).to_html()
    assert "Compared with 200 past cases, picked at random from the 1,000 provided." in page(result)
    assert "Compared with 30 past cases.<" in page(shap_explain(Line(), x.head(30), x.iloc[[0]], 1)[0])
    assert "Compared with 1 past case.<" in page(shap_explain(Line(), x.head(1), x.iloc[[0]], 1)[0])


@pytest.mark.parametrize("limit", [0, 201])
def test_the_limit_is_checked(limit):
    x = past(300)
    with pytest.raises(ValueError, match="between 1 and 200"):
        shap_explain(Line(), x, x.iloc[[0]], 1, max_background=limit)


@pytest.mark.parametrize("method", ["exact", "shap"])
def test_a_registered_model_uses_all_its_past_cases(method):
    if method == "shap":
        pytest.importorskip("shap")
    x = past(200)
    model = TabularBinding("line", "v1", Line(), x, targets=[1], methods=(method,))
    found = model.explain({"a": 10., "b": 20., "c": 30.}, 1, method, report_id="r")["attribution"]
    assert list(found["values"].values()) == pytest.approx(WEIGHTS * ([10, 20, 30] - x.mean().to_numpy()), abs=1e-9)
    assert found["metadata"]["background_rows"] == 200


def test_too_many_past_cases_for_a_registered_model_explains_what_to_do():
    with pytest.raises(ValueError, match="sample"):
        TabularBinding("line", "v1", Line(), past(201), targets=[1])


@pytest.mark.parametrize("count", [201, 2000])
def test_validation_reference_includes_every_row(count):
    from tools.measure_say_it import reference_pushes

    x = past(count)
    row = x.iloc[[0]]
    values, used = reference_pushes(Line(), x, row, 1)
    assert used == count
    expected = WEIGHTS * (row.iloc[0] - x.mean())
    np.testing.assert_allclose(values, expected, atol=1e-12)
