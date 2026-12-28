import numpy as np
import pandas as pd
import pytest
try:
    from hypothesis import given, strategies as st
except ImportError:
    def given(*args, **kwargs):
        return pytest.mark.skip(reason="Hypothesis not installed")
    class _Strategies:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    st = _Strategies()
from openassureai.core import Attribution, frame, score, SklearnAdapter, global_importance
from openassureai.counterfactual import DomainConstraints, search_counterfactual
from sklearn.linear_model import LogisticRegression

@pytest.fixture
def model():
    x = pd.DataFrame({'a':[-2,-1,0,1,2,3], 'b':[0,1,0,1,0,1]})
    return SklearnAdapter(LogisticRegression().fit(x,[0,0,0,1,1,1]))

@given(st.lists(st.floats(min_value=-100,max_value=100,allow_nan=False,allow_infinity=False),min_size=1,max_size=20))
def test_attribution_magnitude_conservation(values):
    a = Attribution('test', 1, dict(enumerate(values)), 0.5)
    shares = [r['magnitude_share_pct'] for r in a.summary()]
    assert sum(shares) == pytest.approx(100 if any(values) else 0)
    assert all(0 <= v <= 100 for v in shares)

def test_feature_count_mismatch():
    with pytest.raises(ValueError): frame([[1,2]], ['one'])

def test_prediction_row_validation():
    class Bad:
        classes=[0,1]
        def predict_proba(self,x): return np.array([[0.2,0.8]])
    with pytest.raises(ValueError, match='row count'):
        score(Bad(), pd.DataFrame({'a':[1,2]}), 1)

@pytest.mark.parametrize('bounds', [{'a':(3,2)}, {'a':(float('nan'),2)}])
def test_invalid_bounds(model,bounds):
    with pytest.raises(ValueError, match='bounds'):
        search_counterfactual(model, pd.DataFrame({'a':[1], 'b':[0]}), 1, DomainConstraints(bounds=bounds),max_attempts=2)

def test_invalid_integer_domain(model):
    with pytest.raises(ValueError, match='Integer bounds'):
        search_counterfactual(model, pd.DataFrame({'a':[1], 'b':[0]}), 1, DomainConstraints(bounds={'a':(0.1,0.9)},integer={'a'}),max_attempts=2)

def test_invalid_cost(model):
    with pytest.raises(ValueError, match='Edit costs'):
        search_counterfactual(model, pd.DataFrame({'a':[1], 'b':[0]}), 1, DomainConstraints(bounds={'a':(-3,3)},costs={'a':-1}),max_attempts=2)

def test_repeat_budget(model):
    with pytest.raises(ValueError): global_importance(model, pd.DataFrame({'a':[1], 'b':[0]}),target=1,n_repeats=101)

def test_search_reproducible(model):
    x=pd.DataFrame({'a':[1], 'b':[0]})
    c=DomainConstraints(bounds={'a':(-3,3)},immutable={'b'})
    first=search_counterfactual(model,x,1,c,max_attempts=100,seed=13)
    second=search_counterfactual(model,x,1,c,max_attempts=100,seed=13)
    assert first==second
    if first.alternative is not None:
        assert first.alternative['b']==0


def test_attribution_single_feature_precision_regression():
    shares = Attribution("test", 1, {"feature": 82.79638093175802}, 0.5).summary()
    assert shares[0]["magnitude_share_pct"] == 100.0

def test_attribution_large_finite_values():
    shares = Attribution("test", 1, {"a": 1e308, "b": -1e308}, 0.5).summary()
    assert sum(row["magnitude_share_pct"] for row in shares) == pytest.approx(100.0)
    assert all(0 <= row["magnitude_share_pct"] <= 100 for row in shares)

def test_attribution_nonfinite_rejected():
    with pytest.raises(ValueError, match="finite"):
        Attribution("test", 1, {"a": float("nan")}, 0.5).summary()
