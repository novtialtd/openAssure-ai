import numpy as np
import pandas as pd
import pytest
from openassureai import DomainConstraints, optimize_counterfactuals

class DeterministicAdapter:
    classes = ["safe", "risk"]
    def predict_proba(self, x):
        p = np.clip(np.asarray(x["amount"], dtype=float) / 100, 0, 1)
        return np.column_stack([1-p, p])

@pytest.fixture
def setup():
    return (DeterministicAdapter(), pd.DataFrame([{"amount": 90., "history": 2, "channel": 0}]),
            DomainConstraints(bounds={"amount": (0, 100), "history": (0, 5)},
                              categorical={"channel": [0, 1]}, integer={"history"},
                              immutable={"history"}, costs={"amount": 2.0}))

def test_feasible_and_diverse(setup):
    a, x, c = setup
    result = optimize_counterfactuals(a, x, "risk", c, max_attempts=500, n_alternatives=4)
    assert result.status == "found" and len(result.alternatives) == 4
    for alt in result.alternatives:
        assert alt.target_score < .5
        assert alt.values["history"] == 2
        assert c.validate(alt.values, result.original)
        assert alt.edit_cost >= 0
    assert len({(round(z.values["amount"], 5), z.values["channel"]) for z in result.alternatives}) == 4

def test_seed_reproducibility(setup):
    a, x, c = setup
    f = lambda: optimize_counterfactuals(a, x, "risk", c, max_attempts=120, seed=22).to_dict()
    assert f() == f()

def test_direction_and_infeasibility(setup):
    a, x, c = setup
    with pytest.raises(ValueError, match="already satisfies"):
        optimize_counterfactuals(a, x, "risk", c, direction="increase")
    c.bounds["amount"] = (80, 100)
    r = optimize_counterfactuals(a, x, "risk", c, max_attempts=100)
    assert r.status == "not_found" and not r.alternatives

def test_rejects_invalid_configuration(setup):
    a, x, c = setup
    with pytest.raises(ValueError, match="mutable"):
        optimize_counterfactuals(a, x, "risk", c, mutable=["unknown"])
    with pytest.raises(ValueError, match="threshold"):
        optimize_counterfactuals(a, x, "risk", c, threshold=1)
    with pytest.raises(ValueError, match="max_attempts"):
        optimize_counterfactuals(a, x, "risk", c, max_attempts=0)

def test_no_mutable_fields(setup):
    a, x, c = setup
    r = optimize_counterfactuals(a, x, "risk", c, mutable=[])
    assert r.status == "not_found" and r.attempts == 0

def test_validator_enforced(setup):
    a, x, c = setup
    c.validators = (lambda candidate, original: candidate["amount"] >= 85,)
    r = optimize_counterfactuals(a, x, "risk", c, max_attempts=150)
    assert r.status == "not_found"
