# The example used across the site. The Quick Start page shows each part.
# %% data
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

def applicants(count, seed):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({
        "monthly_income": np.round(rng.lognormal(8, .45, count), -1),
        "loan_amount": rng.integers(10, 301, count) * 100.,
        "months_to_repay": rng.choice([12., 24., 36., 48., 60.], count),
        "other_debts": np.round(rng.gamma(2, 180, count), -1),
        "late_payments": rng.poisson(.6, count).astype(float),
        "years_in_job": np.round(rng.gamma(2, 2.5, count), 1),
    })
    cost = (x.loan_amount / x.months_to_repay + x.other_debts) / x.monthly_income
    risk = -3.2 + 4.5 * cost + .7 * x.late_payments - .05 * x.years_in_job
    return x, np.where(rng.random(count) < 1 / (1 + np.exp(-risk)), "missed", "repaid")

past, happened = applicants(4000, seed=7)
model = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=0).fit(past, happened)
# %% case
from openassureai import explore

new, new_happened = applicants(1000, seed=8)
case = explore(model, past, new.iloc[[22]], target="missed", limit=0.30,
               outcome="missed payments", noun="applicant", above="Declined", below="Approved")
