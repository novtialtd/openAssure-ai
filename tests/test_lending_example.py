"""The lending walk-through in examples/lending.py."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap")
PATH = Path(__file__).resolve().parents[1] / "examples" / "lending.py"


@pytest.fixture(scope="module")
def lending():
    spec = importlib.util.spec_from_file_location("lending_example", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def trained(lending):
    return lending.train()


def test_walk_through_prints_every_step_and_writes_the_report(lending, tmp_path, capsys):
    lending.main(tmp_path)
    printed = capsys.readouterr().out
    assert all(f"\n{step}. " in "\n" + printed for step in range(1, 6))
    data = json.loads((tmp_path / "lending_report.json").read_text(encoding="utf-8"))
    assert data["model"]["prediction"] >= lending.LIMIT and data["context"]["data"] == "made up"
    page = (tmp_path / "lending_report.html").read_text(encoding="utf-8")
    assert "Made-up applicants" in page and data["domain_interpretation"]["feature_details"][0]["label"] in page
    metrics = data["assurance"]["metrics"]
    assert metrics["completeness"]["value"] < 1e-6 and metrics["reproducibility"]["value"] < 1e-9
    assert metrics["deletion_faithfulness"]["value"] > 0
    original, found = data["counterfactuals"]["original"], data["counterfactuals"]["alternatives"]
    assert found
    for option in found:
        assert option["target_score"] < lending.LIMIT
        changed = {k for k, v in option["values"].items() if v != original[k]}
        assert changed and changed <= {"loan_amount", "term_months", "debt_payments"}
        assert option["values"]["loan_amount"] <= original["loan_amount"]
        assert option["values"]["debt_payments"] <= original["debt_payments"]


def test_model_learned_the_rule_behind_the_data(lending, trained):
    adapter, _ = trained
    x, _ = lending.applicants(300, seed=9)
    column = adapter.classes.index(lending.TARGET)
    before = adapter.predict_proba(x)[:, column]
    assert adapter.predict_proba(x.assign(late_payments=4.))[:, column].mean() > before.mean() + .1
    assert adapter.predict_proba(x.assign(monthly_income=x.monthly_income * 2))[:, column].mean() < before.mean() - .05


def test_studio_model_accepts_words_and_gaps(lending, trained):
    adapter, history = trained
    model = lending.studio_model(adapter, history.sample(200, random_state=0))
    x, _ = lending.applicants(200, seed=9)
    row = x[x.savings.isna()].iloc[0]
    values = {k: None if pd.isna(v) else v if isinstance(v, str) else float(v) for k, v in row.items()}
    result = model.explain(values, lending.TARGET, "shap", report_id="r")
    json.dumps(result, allow_nan=False)
    expected = adapter.predict_proba(x[x.savings.isna()].iloc[[0]])[0, adapter.classes.index(lending.TARGET)]
    assert np.isclose(result["model"]["prediction"], expected)
