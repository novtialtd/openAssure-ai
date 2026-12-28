"""Deterministic assurance demo; run with `python examples/assurance.py`."""
import json
import numpy as np
import pandas as pd
from openassureai import Attribution, assess

class SimpleModel:
    classes = ["standard", "review"]
    def predict_proba(self, x):
        x = np.asarray(x, dtype=float)
        p = np.clip(.25 + .08*x[:,0] + .04*x[:,1], 0, 1)
        return np.column_stack((1-p,p))

model=SimpleModel()
observation=pd.DataFrame([[2.,3.]],columns=["claims_count","annual_mileage_units"])
reference=pd.DataFrame([[0.,0.]],columns=observation.columns)
def explain(x):
    return Attribution("shap", "review", {"claims_count": float(.08*x.iloc[0,0]), "annual_mileage_units":float(.04*x.iloc[0,1])}, float(model.predict_proba(x)[0,1]), baseline=.25)
report=assess(model,observation,explain(observation),reference=reference,explain=explain,seed=42,mutable=["annual_mileage_units"])
print(json.dumps(report.to_dict(),indent=2))
