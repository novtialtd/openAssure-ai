"""Synthetic insurance-like scenario. Not actuarial or causal advice."""
import json
import numpy as np
import pandas as pd
from openassureai import DomainConstraints, optimize_counterfactuals

class ToyRiskModel:
    classes = ["low", "high"]
    def predict_proba(self, x):
        z = (np.asarray(x["annual_mileage"], dtype=float) - 10000) / 4000 + (2 - np.asarray(x["safety_score"], dtype=float)) / 3
        p = 1 / (1 + np.exp(-z))
        return np.column_stack((1-p, p))

original = pd.DataFrame([{"annual_mileage": 18000, "safety_score": 2, "prior_claims": 3}])
constraints = DomainConstraints(bounds={"annual_mileage": (2000, 25000), "safety_score": (0, 5)},
                                integer={"annual_mileage", "safety_score"},
                                immutable={"prior_claims"}, costs={"annual_mileage": 1.5, "safety_score": 1.0})
result = optimize_counterfactuals(ToyRiskModel(), original, "high", constraints,
                                  n_alternatives=4, max_attempts=1000, seed=13)
print(json.dumps(result.to_dict(), indent=2))
with open("optimization_demo_output.json", "w", encoding="utf-8") as f:
    json.dump(result.to_dict(), f, indent=2)
