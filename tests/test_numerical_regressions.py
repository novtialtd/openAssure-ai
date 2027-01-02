"""Regression checks for interaction values, LIME inputs and adapter state."""

import numpy as np
import pandas as pd
import pytest
from openassureai import TorchAdapter, lime_explain, shap_interactions, score


class Product:
    classes = np.array(["no", "yes"])

    def predict_proba(self, x):
        p = np.asarray(x.a * x.b)
        return np.column_stack([1 - p, p])


@pytest.mark.parametrize("n", [0, 1, 2])
@pytest.mark.parametrize("target,sign", [("yes", 1), ("no", -1)])
def test_interactions(n, target, sign):
    x = pd.DataFrame([[1.0] * (2 + n)], columns=list("abcd")[: 2 + n])
    matrix, baseline = shap_interactions(Product(), x * 0, x, target)
    assert matrix[0, 1] == pytest.approx(sign / 2)
    assert np.allclose(matrix.diagonal(), 0)
    assert baseline + matrix.sum() == pytest.approx(float(sign > 0))


@pytest.mark.parametrize("indices", [[0, 0], [True], [1.2], [2], [-1]])
def test_bad_categories(indices):
    x = pd.DataFrame([[1.0, 1.0]], columns=["a", "b"])
    with pytest.raises(ValueError):
        lime_explain(Product(), x, x, "yes", categorical_features=indices)


@pytest.mark.parametrize("n", [99, 100.5, 20001, True])
def test_bad_sample_limit(n):
    x = pd.DataFrame([[1.0, 1.0]], columns=["a", "b"])
    with pytest.raises(ValueError):
        lime_explain(Product(), x, x, "yes", num_samples=n)


def test_constant_column():
    class Check(Product):
        def predict_proba(self, x):
            assert (x.b == 1).all()
            return super().predict_proba(x)

    x = pd.DataFrame({"a": np.linspace(0.1, 0.8, 30), "b": np.ones(30)})
    assert lime_explain(Check(), x, x.iloc[:1], "yes", num_samples=100).values[
        "b"
    ] == pytest.approx(0)


def test_duplicate_class():
    p = Product()
    p.classes = ["a", "a"]
    with pytest.raises(ValueError):
        score(p, [], "a")


def test_torch_state_preserved():
    torch = pytest.importorskip("torch")
    m = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Dropout(0.1))
    m.train()
    m[1].eval()
    a = TorchAdapter(m, classes=np.array([0, 1]))
    assert a.predict_proba([[1.0, 2.0]]).shape == (1, 2)
    assert m.training and not m[1].training
    with pytest.raises(ValueError):
        a.predict_proba([[np.nan, 0.0]])
    assert m.training and not m[1].training
