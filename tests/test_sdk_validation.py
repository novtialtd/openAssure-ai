"""Validation of adapter outputs, search constraints and explanation inputs."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from openassureai import (
    SklearnAdapter,
    TorchRegressionAdapter,
    Attribution,
    DomainConstraints,
    search_counterfactual,
    optimize_counterfactuals,
    unique_pairs,
    stability,
    completeness,
    lime_explain,
    score,
)
from openassureai.reports import _plain
from openassureai.core import frame


class Model:
    classes = [0, 1]

    def predict_proba(self, x):
        p = np.asarray(x["x"], float)
        return np.column_stack([1 - p, p])


@pytest.mark.parametrize(
    "out",
    [
        [[0.2, 0.2]],
        [[0.5, float("nan")]],
        [[1.1, -0.1]],
        [[1, 0, 0]],
        [[1, 0], [1, 0]],
        [0.5],
        [[1]],
        [],
    ],
)
def test_invalid_sklearn_matrix(out):
    model = SimpleNamespace(classes_=[0, 1], predict_proba=lambda x: out)
    with pytest.raises(ValueError):
        SklearnAdapter(model).predict_proba([[1]])


@pytest.mark.parametrize(
    "out", [[np.inf], [-np.inf], [np.nan], [[0, 1, 2]], [[[0, 1]]]]
)
def test_invalid_decision_scores(out):
    model = SimpleNamespace(classes_=[0, 1], decision_function=lambda x: out)
    with pytest.raises(ValueError):
        SklearnAdapter(model).predict_proba([[1]])


def test_sparse_input():
    from scipy.sparse import csr_matrix

    x = csr_matrix([[1], [2]])
    m = SimpleNamespace(
        classes_=[0, 1], predict_proba=lambda a: np.tile([0.25, 0.75], (a.shape[0], 1))
    )
    assert score(SklearnAdapter(m), x, 1).tolist() == [0.75, 0.75]


@pytest.mark.parametrize("target", [True, np.bool_(True), 1.0, -1])
def test_invalid_unlabelled_target(target):
    model = Model()
    model.classes = []
    with pytest.raises(ValueError):
        score(model, pd.DataFrame({"x": [0.2]}), target)


@pytest.mark.parametrize("search", [search_counterfactual, optimize_counterfactuals])
@pytest.mark.parametrize("kind", ["category", "bigint", "validator", "mixed"])
def test_counterfactual_row_integrity(search, kind):
    class Checked(Model):
        def predict_proba(self, x):
            assert x["id"].iloc[0] == 2**60 + 7 and pd.api.types.is_integer_dtype(
                x["id"]
            )
            assert x["x"].dtype.kind == "f"
            if kind == "mixed":
                assert isinstance(x["cat"].iloc[0], (str, int, np.integer))
            return super().predict_proba(x)

    x = pd.DataFrame({"id": [2**60 + 7], "x": [0.0]})
    rules = DomainConstraints(immutable={"id"}, bounds={"x": (0.0, 1.0)})
    if kind in ("category", "mixed"):
        x["cat"] = "a"
        rules.categorical = {"cat": ["a", 3 if kind == "mixed" else "b"]}
    if kind == "validator":

        def change(candidate, original):
            candidate["id"] = 0
            original["id"] = 0
            return True

        rules.validators = (change,)
    result = search(Checked(), x, 1, rules, max_attempts=20)
    assert result.original["id"] == 2**60 + 7
    assert result.status == "found"


@pytest.mark.parametrize("search", [search_counterfactual, optimize_counterfactuals])
def test_immutable_derived_field(search):
    x = pd.DataFrame({"x": [0.0], "id": [3]})
    rules = DomainConstraints(
        immutable={"id"}, bounds={"x": (0.0, 1.0)}, derive=lambda row: {**row, "id": 4}
    )
    assert search(Model(), x, 1, rules, max_attempts=10).status == "not_found"


@pytest.mark.parametrize("scale", [1e300, 1e-300, 0.0])
def test_stability_scale(scale):
    a = Attribution("shap", 1, {"x": scale}, 0.3)
    result = stability(Model(), pd.DataFrame({"x": [0.3]}), a, lambda _: a, repeats=2)
    assert result.value == pytest.approx(1.0)


def test_integer_stability():
    a = Attribution("shap", 1, {"x": 1.0}, 0.0)

    class Static(Model):
        def predict_proba(self, x):
            return np.array([[1.0, 0.0]])

    assert stability(Static(), pd.DataFrame({"x": [0]}), a, lambda _: a).value == 1.0


def test_cancellation():
    a = Attribution("shap", 1, dict(enumerate([1e20, 0.25, -1e20])), 0.25, 0.0)
    assert completeness(a).value == 0


@pytest.mark.parametrize(
    "data", [{1: 0, "1": 1}, {"a": {None: 0, "None": 1}}, {False: 0.1, "False": 0.2}]
)
def test_report_key_collisions(data):
    with pytest.raises(ValueError):
        _plain(data)


@pytest.mark.parametrize("threshold", [-1.0, np.inf, np.nan, True])
def test_invalid_pair_cutoff(threshold):
    with pytest.raises(ValueError):
        unique_pairs(np.eye(2), ["a", "b"], threshold=threshold)


def test_duplicate_pair_names():
    with pytest.raises(ValueError):
        unique_pairs(np.eye(2), ["a", "a"])


@pytest.mark.parametrize("names", [["a", "a"], [], [""], ["x", 1]])
def test_torch_output_names(names):
    with pytest.raises(ValueError):
        TorchRegressionAdapter(None, names)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("side", ["background", "observation"])
def test_lime_nonfinite(bad, side):
    x = pd.DataFrame({"x": [0.5]})
    y = pd.DataFrame({"x": [bad]})
    with pytest.raises(ValueError):
        lime_explain(
            Model(),
            y if side == "background" else x,
            y if side == "observation" else x,
            1,
        )


@pytest.mark.parametrize(
    "invalid", [[0.4, 0.4], [-0.2, 1.2], [np.nan, 0.3], [0.1, 0.2, 0.7]]
)
def test_lime_neighbour_probabilities(invalid):
    class Inconsistent(Model):
        def predict_proba(self, x):
            return (
                np.tile(invalid, (len(x), 1))
                if len(x) > 1
                else super().predict_proba(x)
            )

    x = pd.DataFrame({"x": [0.5]})
    with pytest.raises(ValueError):
        lime_explain(Inconsistent(), x, x, 1, num_samples=100)


@pytest.mark.parametrize("bad", [0.5, -0.5, 1.25])
def test_lime_fractional_category(bad):
    x = pd.DataFrame({"x": [0.5], "group": [bad]})
    with pytest.raises(ValueError):
        lime_explain(Model(), x, x, 1, categorical_features=[1])


def test_lime_workload():
    x = pd.DataFrame(np.zeros((1, 101)))
    with pytest.raises(ValueError, match="budget"):
        lime_explain(Model(), x, x, 1, num_samples=20000)
