"""Explain, test and report one loan decision. Every applicant is made up.

python examples/lending.py            prints each step and writes a report
python examples/lending.py --studio   opens 1,000 new applicants in Studio
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from openassureai import (ConfigurableDomain, DomainConstraints, FeatureSemantics, SklearnAdapter, assess,
                          build_report, interpret, optimize_counterfactuals, shap_explain)

TARGET = "missed"  # The model estimates the chance that payments are missed.
LIMIT = 0.30  # This lender declines a loan at or above this chance.
WORDS = {
    "employment": ["contract", "retired", "salaried", "self-employed"],
    "purpose": ["business", "car", "debt consolidation", "home repair"],
    "home": ["family", "own", "rent"],
}
LABELS = {
    "loan_amount": "Loan amount", "term_months": "Months to repay", "monthly_income": "Monthly income",
    "debt_payments": "Monthly payments on other debts", "savings": "Savings",
    "years_in_job": "Years in current job", "years_with_bank": "Years with the bank",
    "late_payments": "Late payments in the last two years", "recent_applications": "Credit applications in six months",
    "employment": "Employment", "purpose": "Loan purpose", "home": "Home",
}


def applicants(count, seed):
    """Made-up applicants, and whether each one went on to miss payments."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({
        "loan_amount": rng.integers(10, 301, count) * 100.,
        "term_months": rng.choice([12., 24., 36., 48., 60.], count),
        "monthly_income": np.round(rng.lognormal(8, .45, count), -1),
        "debt_payments": np.round(rng.gamma(2, 180, count), -1),
        "savings": np.round(rng.gamma(1, 4000, count), -2),
        "years_in_job": np.round(rng.gamma(2, 2.5, count), 1),
        "years_with_bank": np.round(rng.gamma(2, 3, count), 1),
        "late_payments": rng.poisson(.6, count).astype(float),
        "recent_applications": rng.poisson(1, count).astype(float),
        "employment": rng.choice(WORDS["employment"], count, p=[.15, .1, .55, .2]),
        "purpose": rng.choice(WORDS["purpose"], count, p=[.15, .35, .25, .25]),
        "home": rng.choice(WORDS["home"], count, p=[.15, .4, .45]),
    })
    monthly_cost = x.loan_amount / x.term_months + x.debt_payments
    risk = (-3.2 + 4.5 * monthly_cost / x.monthly_income + .7 * x.late_payments + .25 * x.recent_applications
            - .06 * x.savings / 1000 - .05 * x.years_in_job + .5 * (x.employment == "contract")
            + .4 * (x.purpose == "business"))
    missed = np.where(rng.random(count) < 1 / (1 + np.exp(-risk)), "missed", "repaid")
    # Real applications have gaps.
    x.loc[x.employment == "retired", "years_in_job"] = np.nan
    x.loc[rng.random(count) < .08, "savings"] = np.nan
    return x, missed


def train():
    x, outcome = applicants(4000, seed=7)
    columns = ColumnTransformer([("words", OneHotEncoder(categories=list(WORDS.values()), sparse_output=False),
                                  list(WORDS))], remainder="passthrough")
    model = HistGradientBoostingClassifier(max_iter=80, max_depth=4, learning_rate=.08, random_state=0)
    return SklearnAdapter(Pipeline([("columns", columns), ("model", model)]).fit(x, outcome)), x


def whole_hundreds(applicant):
    applicant["loan_amount"] = round(applicant["loan_amount"], -2)
    applicant["debt_payments"] = round(applicant["debt_payments"], -1)
    return applicant


def allowed_changes(largest_loan=30000., largest_debt=5000.):
    """What an applicant could change. Everything else stays as it is."""
    changes = {"loan_amount", "term_months", "debt_payments"}
    return DomainConstraints(
        bounds={"loan_amount": (1000., largest_loan), "debt_payments": (0., largest_debt)},
        categorical={"term_months": [12., 24., 36., 48., 60.]},
        immutable=set(LABELS) - changes, derive=whole_hundreds)


def review(adapter, background, applicant):
    """Explain one decision, test the explanation and look for changes that would alter the decision."""
    def explain(row):
        return shap_explain(adapter, background, row, TARGET)[0]

    numbers = background.select_dtypes("number").median()
    typical = background.iloc[[0]].copy()
    for name in background:
        typical[name] = numbers[name] if name in numbers else background[name].mode()[0]
    explanation = explain(applicant)
    checks = assess(adapter, applicant, explanation, reference=typical, explain=explain, perturbations=3)
    row = applicant.iloc[0]
    changes = optimize_counterfactuals(
        adapter, applicant, TARGET, allowed_changes(float(row.loan_amount), float(row.debt_payments)),
        direction="decrease", threshold=LIMIT, n_alternatives=3, max_attempts=600)
    return explanation, checks, changes


def report(explanation, checks, changes):
    domain = ConfigurableDomain(
        "lending", {name: FeatureSemantics(label) for name, label in LABELS.items()}, {TARGET: "missed payments"},
        ("Made-up applicants. Do not use this model for real lending decisions.",))
    return build_report(
        report_id="lending-example", model_name="Example loan model", target=TARGET,
        prediction=explanation.prediction, attribution=explanation, assurance=checks, optimization=changes,
        interpretation=interpret(explanation, domain),
        context={"data": "made up", "model_version": "v1", "decline_at": LIMIT})


def studio_model(adapter, background):
    from openassureai.binding import TabularBinding
    return TabularBinding("example-loans", "v1", adapter, background, targets=[TARGET],
                          categories=WORDS, constraints=allowed_changes())


def decisions(adapter, history):
    """The new applicants, ready to list in Studio."""
    from openassureai import explore_all
    new, _ = applicants(1000, seed=8)
    return explore_all(adapter, history, new, target=TARGET, limit=LIMIT, labels=LABELS, outcome="missed payments", noun="applicant",
                       above="Declined", below="Approved", name="loan model")


def main(out):
    adapter, history = train()
    background = history.sample(200, random_state=0)
    new, outcome = applicants(1000, seed=8)
    chance = adapter.predict_proba(new)[:, adapter.classes.index(TARGET)]
    print(f"1. Trained on {len(history)} made-up applicants, then tried on {len(new)} new ones.")
    print(f"   Ranking accuracy (AUC): {roc_auc_score(outcome == TARGET, chance):.2f}. "
          f"Declined: {np.mean(chance >= LIMIT):.0%}.")

    # The first declined applicant whose chance is not far above the limit.
    applicant = new.iloc[[int(np.flatnonzero((chance >= .4) & (chance < .5))[0])]]
    explanation, checks, changes = review(adapter, background, applicant)
    row = applicant.iloc[0]
    print(f"\n2. Applicant {applicant.index[0]} is declined: {explanation.prediction:.1%} chance of missed payments, "
          f"limit {LIMIT:.0%}.\n   Average for the comparison group: {explanation.baseline:.1%}. Main reasons, in percentage points:")
    for item in explanation.summary()[:5]:
        value = row[item["feature"]]
        shown = "not known" if pd.isna(value) else value if isinstance(value, str) else f"{value:,g}"
        print(f"   {100 * item['contribution']:+6.1f}  {LABELS[item['feature']]}: {shown}")

    metrics = checks.metrics
    print("\n3. Does the explanation hold up?")
    print(f"   Reasons add up to the score, within: {metrics['completeness'].value:.6f}")
    print(f"   Largest difference when repeated: {metrics['reproducibility'].value:.6f}")
    print(f"   Similarity after tiny changes to the inputs (1 is identical): {metrics['stability'].value:.2f}")
    print(f"   Average drop in risk as the main reasons are made typical: "
          f"{100 * metrics['deletion_faithfulness'].value:.1f} percentage points")

    print("\n4. Changes that would bring this applicant under the limit:")
    for found in changes.alternatives:
        parts = [f"{LABELS[k]} {row[k]:,g} to {v:,g}" for k, v in found.values.items()
                 if k in ("loan_amount", "term_months", "debt_payments") and v != row[k]]
        print(f"   {found.target_score:.1%} chance: " + "; ".join(parts))

    result = report(explanation, checks, changes)
    print(f"\n5. Report: {result.export_html(out / 'lending_report.html')}")
    print(f"   Data:   {result.export_json(out / 'lending_report.json')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--studio", action="store_true", help="open the applicants in Studio")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="only print the link")
    args = parser.parse_args()
    if args.studio:
        from openassureai.studio import serve_studio
        adapter, history = train()
        serve_studio([studio_model(adapter, history.sample(200, random_state=0))], decisions=decisions(adapter, history),
                     change=("loan_amount", "debt_payments"), port=args.port,
                     open_browser=not args.no_browser)
    else:
        main(Path(__file__).resolve().parents[1] / "demo_reports")
