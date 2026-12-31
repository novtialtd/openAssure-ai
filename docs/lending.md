# A full lending example

[`examples/lending.py`](https://github.com/novtialtd/openAssure-ai/blob/main/examples/lending.py) follows one loan decision from model to
report. The applicants and the model are made up. It shows how the tool works; it is not a
credit policy, and its report is not a legal notice to an applicant.

From a copy of the project:

```bash
python -m pip install ".[shap]"
python examples/lending.py
```

To follow it cell by cell, open the [notebook](https://github.com/novtialtd/openAssure-ai/blob/main/notebooks/lending.ipynb) or [run it on Google Colab](https://colab.research.google.com/github/novtialtd/openAssure-ai/blob/main/notebooks/lending.ipynb).

| Step | What happens | Functions |
|---|---|---|
| 1 | Trains a model on 4,000 applicants with 12 details each, including words and gaps, and tries it on 1,000 new ones | `SklearnAdapter` |
| 2 | Explains one declined application | `shap_explain` |
| 3 | Tests whether that explanation holds up | `assess` |
| 4 | Looks for changes that would bring the applicant under the limit | `optimize_counterfactuals`, `DomainConstraints` |
| 5 | Writes an HTML and a JSON report to `demo_reports/` | `interpret`, `build_report` |

## What it prints

```text
1. Trained on 4000 made-up applicants, then tried on 1000 new ones.
   Ranking accuracy (AUC): 0.79. Declined: 29%.

2. Applicant 28 is declined: 48.4% chance of missed payments, limit 30%.
   Average for the comparison group: 26.1%. Main reasons, in percentage points:
    +18.3  Monthly income: 1,780
    +13.3  Loan amount: 27,000
    +12.7  Monthly payments on other debts: 700
    -12.0  Months to repay: 48
     -5.4  Years in current job: 8.9

3. Does the explanation hold up?
   Reasons add up to the score, within: 0.000000
   Largest difference when repeated: 0.000000
   Similarity after tiny changes to the inputs (1 is identical): 1.00
   Average drop in risk as the main reasons are made typical: 36.8 percentage points

4. Changes that would bring this applicant under the limit:
   28.5% chance: Loan amount 27,000 to 17,700
   29.7% chance: Monthly payments on other debts 700 to 430
   25.3% chance: Loan amount 27,000 to 21,900; Monthly payments on other debts 700 to 580

5. Report: demo_reports/lending_report.html
   Data:   demo_reports/lending_report.json
```

Exact numbers can differ slightly between versions of scikit-learn and SHAP.

## How to read it

- **Reasons** compare the applicant with 200 past applicants. A plus sign means the detail raised the chance of missed payments. The reasons add up to the gap between the group average and this applicant's score.
- **Average drop** replaces the main reasons, one after another, with typical values. If the risk falls, those details really do drive the model.
- **Changes** covers only the loan amount, months to repay and other debts. Details such as income or past late payments stay fixed. These are results from the model, not advice or a promise of approval.

## See it in Studio

```bash
python -m pip install ".[studio,shap]"
python examples/lending.py --studio
```

Open http://127.0.0.1:8000/studio and paste the access token printed in the terminal.

**Decisions** lists 200 of the 1,000 new applicants, picked at random. Applicant 28 from step 2 is not one of them, so press
**Check someone new**, enter these values and press **Explain**:

| Input | Value | Input | Value |
|---|---|---|---|
| Loan amount | 27000 | Years with the bank | 1.8 |
| Months to repay | 48 | Late payments in the last two years | 0 |
| Monthly income | 1780 | Credit applications in six months | 1 |
| Monthly payments on other debts | 700 | Employment | salaried |
| Savings | 900 | Loan purpose | debt consolidation |
| Years in current job | 8.9 | Home | own |

The verdict is **Say it with care**: name the loan amount as well as the monthly income. Studio compares with a
different 200 past applicants, so its numbers differ slightly from step 2. Under **What would flip the decision?** it changes only the
loan amount and the payments on other debts.

## Use your own model

Replace `train()` with your fitted model and past applications, then set `LIMIT`, `WORDS`,
`LABELS` and `allowed_changes()` to match your own rules.
