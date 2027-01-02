# Watch for changes over time

A new model version can be as accurate as the old one and still rely on different details. These functions record explanations on one computer and compare two periods.

## Record explanations

Start with the [first two Quick Start cells](quick_start.md#train-a-model). This example trains a second version of the loan model on the same applicants.

A contract says what is being compared, so that explanations made in different ways are never mixed.

```{run}
:quiet:
from openassureai import (MetricRule, MonitoringContract, MonitoringPolicy, MonitoringWindow, MonitorStore,
                          SklearnAdapter, capture_observation, shap_explain, tabular_ranking_case)

changed = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=0).fit(
    past.assign(other_debts=0.0), happened)      # a new version that no longer sees other debts
background = past.sample(50, random_state=0)
typical = background.median().to_frame().T

def ranking(version, row):
    adapter = SklearnAdapter(version)
    return tabular_ranking_case(shap_explain(adapter, background, row, "missed")[0], adapter, row, typical)

contract = MonitoringContract.from_case(ranking(model, new.iloc[[0]]), model_id="loan-model",
                                        explanation_version="shap-v1")
january = MonitoringWindow("v1", "all", "2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z")
february = MonitoringWindow("v2", "all", "2026-02-01T00:00:00Z", "2026-03-01T00:00:00Z")

store = MonitorStore("explanations.sqlite")
for window, version in [(january, model), (february, changed)]:
    for i in range(10):
        store.record(capture_observation(
            ranking(version, new.iloc[[i]]), contract, observation_id=f"{window.model_version}-{i}",
            model_version=window.model_version, cohort=window.cohort, observed_at=window.start))
```

Change `explanation_version` whenever you change how explanations are made.

## Compare two periods

```{run}
policy = MonitoringPolicy("loan-rules-v1", (MetricRule("distribution_jsd", "<=", 0.05),), min_samples=10)
review = store.review("february-check", contract, january, february, policy)
review.decision["status"]
```

The answer is `pass`, `fail`, or `blocked` when there is too little evidence. It is only a record. Nothing in your system changes.

```{run}
:quiet:
from openassureai import render_monitoring_html

page = render_monitoring_html([review])
```

| Measurement | Meaning |
|---|---|
| `distribution_jsd` | How much the shares of the details changed. 0 is no change and 1 is the most. |
| `distribution_tv` | The same, counted a simpler way. |
| `top_k_profile_overlap` | How often the same details came top. 1 is always. |
| `signed_profile_shift` | Like `distribution_tv`, but also notices a detail that now pushes the other way. |
| `prediction_ks` | How different the scores are, from 0 to 1. |
| `prediction_mean_shift` | The change in the average score. |

Choose limits from your own data. None are built in.

## Keep the records safe

- The file holds scores and reasons, not the inputs. They can still be sensitive, and the file is not encrypted.
- Do not put names or customer numbers in the IDs.
- Each record is linked to the one before. `store.verify_integrity()` checks that none was changed. To notice removed records too, keep a copy of `store.head()` somewhere else and pass it as `expected_head`.
- The links show changes. They do not stop someone with full access from rewriting the whole file.
- To copy a file in use, use SQLite's backup, not a plain copy.
- An ID cannot be used again for different content.

## Limits

- It runs on one computer, and does not send alerts or run on a schedule.
- Averages can hide a change that affects only a few people. Compare groups separately with `cohort`.
- A change in the reasons is not proof that the model got worse.
