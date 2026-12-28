import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from openassureai import (SklearnAdapter, TorchAdapter, DomainConstraints,
    search_counterfactual, shap_interactions, unique_pairs, shap_explain,
    global_importance)

@pytest.fixture
def fitted():
    rng = np.random.default_rng(4)
    x = pd.DataFrame({'a': rng.normal(size=80), 'b': rng.normal(size=80)})
    y = (x.a + 0.4*x.b > 0).astype(int)
    return SklearnAdapter(LogisticRegression().fit(x,y)), x

def test_exact_interactions_additivity(fitted):
    adapter,x = fitted
    m, base = shap_interactions(adapter,x.iloc[:10],x.iloc[[15]],1)
    p = adapter.predict_proba(x.iloc[[15]])[0,1]
    assert m.shape == (2,2)
    assert np.allclose(m,m.T)
    assert base + m.sum() == pytest.approx(p,abs=1e-9)
    assert unique_pairs(m,['a','b'])[0]['strength'] == pytest.approx(2*m[0,1]) if abs(m[0,1])>1e-12 else True

def test_interaction_budget(fitted):
    a,x=fitted
    with pytest.raises(ValueError):
        shap_interactions(a,x,x.iloc[[0]],1,max_features=1)

def test_integer_counterfactual(fitted):
    a,x=fitted
    row=x.iloc[[0]].copy()
    row['b']=0
    c=DomainConstraints(bounds={'a':(-3,3),'b':(-3,3)},integer={'b'},immutable={'a'})
    result=search_counterfactual(a,row,1,c,max_attempts=20)
    assert result.status in ('found','not_found')
    if result.alternative:
        assert isinstance(result.alternative['b'],int)

def test_invalid_search(fitted):
    a,x=fitted
    with pytest.raises(ValueError):
        search_counterfactual(a,x.iloc[[0]],1,DomainConstraints(),mutable=['unknown'])
    with pytest.raises(ValueError):
        search_counterfactual(a,x.iloc[[0]],1,DomainConstraints(),desired_above=1)

def test_global_repeat_validation(fitted):
    a,x=fitted
    with pytest.raises(ValueError):
        global_importance(a,x,target=1,n_repeats=0)

def test_shap_real(fitted):
    pytest.importorskip('shap')
    a,x=fitted
    result=shap_explain(a,x.iloc[:8],x.iloc[[12]],1)
    assert len(result)==1
    assert abs(result[0].metadata['additivity_residual'])<1e-4

def test_torch_real():
    torch=pytest.importorskip('torch')
    from torch import nn
    model=nn.Linear(2,2)
    adapter=TorchAdapter(model,classes=['no','yes'])
    assert np.allclose(adapter.predict_proba(np.array([[1.,2.],[2.,3.]])).sum(axis=1),1)

def test_lime_real(fitted):
    from openassureai import lime_explain
    a,x=fitted
    out=lime_explain(a,x.iloc[:40],x.iloc[[50]],1,num_samples=200)
    assert out.method=='lime'
    assert out.fidelity is not None
