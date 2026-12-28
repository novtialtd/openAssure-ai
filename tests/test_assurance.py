import numpy as np
import pandas as pd
import pytest
from openassureai import Attribution, assess, completeness, deletion_faithfulness, reproducibility, stability

class Adapter:
    classes = ["negative", "positive"]
    def predict_proba(self, x):
        a = np.asarray(x, dtype=float)
        p = np.clip(.3 + .1*a[:, 0] + .05*a[:, 1], 0, 1)
        return np.column_stack([1-p,p])

X = pd.DataFrame([[1.,2.]], columns=["a","b"])
REF = pd.DataFrame([[0.,0.]], columns=["a","b"])

def explain(x):
    a,b = x.iloc[0]
    return Attribution("shap", "positive", {"a": .1*float(a), "b": .05*float(b)}, float(Adapter().predict_proba(x)[0,1]), baseline=.3)

def test_full_assessment():
    report=assess(Adapter(), X, explain(X), reference=REF, explain=explain, perturbations=5, seed=2)
    assert set(report.metrics)=={"completeness","surrogate_fidelity","deletion_faithfulness","stability","reproducibility"}
    assert report.metrics["completeness"].value == pytest.approx(0)
    assert report.metrics["deletion_faithfulness"].value == pytest.approx(.15)
    assert report.metrics["reproducibility"].value == 0
    assert report.metrics["stability"].value > .99
    assert report.to_dict()["metrics"]["stability"]["status"]=="measured"

def test_missing_evidence_is_explicit():
    report=assess(Adapter(),X,explain(X))
    assert report.metrics["stability"].status=="unavailable"
    assert report.metrics["deletion_faithfulness"].value is None

def test_lime_completeness_not_applicable():
    a=Attribution("lime", "positive", {"a":.1}, .4, .3, .8)
    assert completeness(a).status=="not_applicable"

def test_invalid_prediction_rejected():
    a=explain(X); a.prediction=.9
    with pytest.raises(ValueError, match="does not match"):
        assess(Adapter(),X,a)

def test_schema_rejected():
    with pytest.raises(ValueError, match="feature order"):
        assess(Adapter(),X[["b","a"]],explain(X))

def test_seed_reproducibility():
    a=stability(Adapter(),X,explain(X),explain,seed=8)
    b=stability(Adapter(),X,explain(X),explain,seed=8)
    assert a==b

def test_reexplanation_mismatch_rejected():
    def bad(x): return Attribution("shap", "other", {"a":1.,"b":2.},.5)
    with pytest.raises(ValueError,match="mismatched"):
        reproducibility(X,explain(X),bad)

def test_bad_reference_rejected():
    with pytest.raises(ValueError,match="feature order"):
        deletion_faithfulness(Adapter(),X,explain(X),pd.DataFrame([[0.,0.]],columns=["b","a"]))
