"""Synthetic fraud-style risk classification; no personal or real transaction data."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from openassureai import *
rng = np.random.default_rng(11)
x = pd.DataFrame({"amount": rng.uniform(10, 9000, 300), "balance": rng.uniform(50, 10000, 300), "velocity": rng.integers(0, 12, 300)})
y = ((x.amount > x.balance * .8) & (x.velocity > 4)).astype(int)
a = SklearnAdapter(RandomForestClassifier(n_estimators=30, random_state=11).fit(x,y))
print("Fraud example global importance:", global_importance(a, x.iloc[:50], None, 1))
print("Local target probability:", score(a, x.iloc[[0]], 1)[0])
c = DomainConstraints(bounds={"amount": (10, 9000), "balance": (50, 10000), "velocity": (0, 11)}, immutable={"velocity"}, validators=(lambda row, _: row["amount"] > 0 and row["balance"] >= 0,))
print("Counterfactual:", search_counterfactual(a, x.iloc[[0]], 1, c, max_attempts=200))
