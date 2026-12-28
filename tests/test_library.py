import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from openassureai import *

@pytest.fixture
def trained():
    rng = np.random.default_rng(7)
    x = pd.DataFrame({"income": rng.uniform(10, 100, 150), "claims": rng.integers(0, 6, 150)})
    y = ((x.claims * 18 - x.income) > 0).astype(int)
    return SklearnAdapter(LogisticRegression().fit(x, y)), x

def test_adapter_and_global(trained):
    a, x = trained
    assert np.allclose(a.predict_proba(x[:3]).sum(axis=1), 1)
    assert set(global_importance(a, x[:20], None, 1)) == set(x.columns)

def test_attribution_summary_zero():
    a = Attribution("test", "risk", {"x": 0., "y": 0.}, 0.4)
    assert all(r["magnitude_share_pct"] == 0 for r in a.summary())

def test_unique_pairs():
    pairs = unique_pairs([[1, .2], [.2, 1]], ["a", "b"])
    assert len(pairs) == 1 and pairs[0]["strength"] == pytest.approx(.4)
    g, communities = interaction_graph(pairs, ["a", "b"])
    assert g.number_of_edges() == 1 and len(communities) == 1

def test_counterfactual(trained):
    a, x = trained
    row = x.iloc[[0]]
    c = DomainConstraints(bounds={"income": (10, 100), "claims": (0, 5)}, immutable={"claims"})
    result = search_counterfactual(a, row, 1, c, max_attempts=250, seed=3)
    assert result.status in {"found", "not_found"}
    if result.alternative:
        assert result.alternative["claims"] == row.iloc[0]["claims"]
        assert (result.alternative_score >= .5) != (result.original_score >= .5)

def test_interactions(trained):
    a, x = trained
    m = pairwise_permutation_interactions(a, x, x.iloc[[1]], 1)
    assert m.shape == (2,2) and m[0,1] == pytest.approx(m[1,0])

def test_invalid_target(trained):
    a, x = trained
    with pytest.raises(ValueError):
        score(a, x[:1], "fraud")
