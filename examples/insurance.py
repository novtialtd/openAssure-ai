"""Synthetic insurance claim risk; not a real underwriting decision."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from openassureai import *
rng = np.random.default_rng(13)
x = pd.DataFrame({"claim_amount": rng.uniform(100, 15000, 300), "prior_claims": rng.integers(0, 8, 300), "policy_years": rng.uniform(1, 15, 300)})
y = ((x.claim_amount / 3000 + x.prior_claims - x.policy_years / 2) > 2).astype(int)
a = SklearnAdapter(LogisticRegression(max_iter=1000).fit(x, y))
print("Insurance example global importance:", global_importance(a, x.iloc[:50], None, 1))
print("Local probability:", score(a, x.iloc[[0]], 1)[0])
c = DomainConstraints(bounds={"claim_amount": (100, 15000), "prior_claims": (0, 7), "policy_years": (1, 15)}, immutable={"prior_claims", "policy_years"})
print("Counterfactual:", search_counterfactual(a, x.iloc[[0]], 1, c, max_attempts=200))
