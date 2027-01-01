"""Integrated Gradients for PyTorch table models, worked out by Captum."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("captum")

from openassureai import TorchTableAdapter, exact_shapley, explore, integrated_gradients  # noqa: E402


def table(rows=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"pay": rng.uniform(0, 10, rows), "kind": rng.choice(["a", "b", "c"], rows), "spare": rng.uniform(0, 1, rows)})


def encode(t):
    return np.column_stack([t["pay"] / 10, *[(t["kind"] == k).astype(float) for k in "abc"]])


class Straight(torch.nn.Module):
    def forward(self, z):
        p = .2 + z @ torch.tensor([.3, .1, .2, .0])
        return torch.stack((1 - p, p), dim=1)


def network():
    torch.manual_seed(1)
    return torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Dropout(.5), torch.nn.Linear(16, 1))


def test_a_straight_line_gives_the_known_answer_and_words_become_one_reason():
    x, row = table(), pd.DataFrame([{"pay": 9., "kind": "b", "spare": .5}])
    adapter = TorchTableAdapter(Straight(), [0, 1], output="probabilities", encode=encode)
    found, exact = integrated_gradients(adapter, x, row, 1), exact_shapley(adapter, x, row, 1)
    for name in x:
        assert found.values[name] == pytest.approx(exact.values[name], abs=1e-5)
    assert found.values["spare"] == 0


def test_a_real_network_adds_up_and_keeps_its_training_modes():
    x, model = table(), network()
    model.train()
    model[2].eval()
    adapter = TorchTableAdapter(model, [0, 1], encode=encode)
    for target in (0, 1):
        found = integrated_gradients(adapter, x, x.iloc[[3]], target)
        assert abs(found.baseline + sum(found.values.values()) - found.prediction) <= .001
    assert model.training and model[0].training and not model[2].training
    assert all(p.grad is None for p in model.parameters())


def test_explore_takes_a_network_and_starts_with_integrated_gradients(tmp_path):
    x = table()
    case = explore(network(), x, x.iloc[[3]], target="late", encode=encode, limit=.5)
    assert case.method == "integrated_gradients"
    html = case.why()._repr_html_()
    assert "Integrated Gradients" in html and "Captum" in html and "Exact Shapley" in html
    assert case.shaky_reasons().data.shape[0] == 7
    assert "Integrated Gradients" in case.second_opinion()._repr_html_()
    assert "Integrated Gradients" in case.report(tmp_path / "r.html").read_text(encoding="utf-8")


def test_encoders_that_cannot_be_explained_are_refused():
    x = table()
    scaled = TorchTableAdapter(network(), [0, 1], encode=lambda t: encode(t) - encode(t).mean(axis=0))
    with pytest.raises(ValueError, match="on its own"):
        integrated_gradients(scaled, x, x.iloc[[0]], 1)
    mixed = TorchTableAdapter(network(), [0, 1], encode=lambda t: encode(t) * t[["spare"]].to_numpy())
    with pytest.raises(ValueError, match="one column only"):
        integrated_gradients(mixed, x, x.iloc[[0]], 1)
    with pytest.raises(ValueError, match="needs numbers"):
        TorchTableAdapter(network(), [0, 1]).inputs(x)


def test_a_table_model_is_required():
    class Plain:
        classes = [0, 1]

        def predict_proba(self, x):
            return np.full((len(x), 2), .5)
    x = table()
    with pytest.raises(TypeError):
        integrated_gradients(Plain(), x, x.iloc[[0]], 1)
    with pytest.raises(ValueError, match="needs a PyTorch network"):
        explore(Plain(), x, x.iloc[[0]], target=1).why(method="integrated_gradients")


def test_whole_number_columns_can_be_changed_a_little():
    x = table()
    x["pay"] = x["pay"].round().astype(int)
    case = explore(network(), x, x.iloc[[3]], target="late", encode=encode, limit=.5)
    assert case.shaky_reasons().data.shape[0] == 7
