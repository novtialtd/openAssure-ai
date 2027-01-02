# Audit and compare methods

An audit asks whether the details an explanation ranks first really matter more to the model than details picked at random. It works for tables, text, images and graphs.

## Audit one explanation

Run the [first two Quick Start cells](quick_start.md#train-a-model) to train the model and create the applicants for this audit.

```{run}
from openassureai import AuditConfig, SklearnAdapter, audit_ranking, shap_explain, tabular_ranking_case

adapter, row = SklearnAdapter(model), new.iloc[[22]]
background = past.sample(200, random_state=0)
typical = background.median().to_frame().T

reasons = shap_explain(adapter, background, row, "missed")[0]
ranking = tabular_ranking_case(reasons, adapter, row, typical)
report = audit_ranking(ranking, config=AuditConfig(random_trials=16, seed=42))
pd.DataFrame([{"measurement": name, "value": metric.value, "status": metric.status}
              for name, metric in report.metrics.items()]).round(4)
```

| Measurement | Meaning |
|---|---|
| `prediction_replay_error` | How far the model's score is from the one in the explanation. It should be close to 0. |
| `singleton_replay_error` | The same check for each part. Only for text, images and graphs. |
| `distinct_rank_levels` | How many different strengths there are. With 1, there is no real order. |
| `deletion_advantage` | How much more the score moves when the top details are taken away than when random ones are. Above 0 is better than random. |
| `insertion_advantage` | The same, when the top details are put back first. |

For text, images and graphs, prepare the audit with a function such as `text_ranking_case`. They are all listed in the [Python API](python_api.rst). Use the same model, target and preparation as in the explanation.

## Compare two methods

```{run}
from openassureai import compare_methods, lime_explain

other = tabular_ranking_case(lime_explain(adapter, background, row, "missed"), adapter, row, typical)
report = compare_methods(ranking, other, top_k=3)
pd.DataFrame([{"measurement": name, "value": metric.value}
              for name, metric in report.metrics.items()]).round(3)
```

| Measurement | Meaning |
|---|---|
| `spearman_agreement` | How alike the two orders are. 1 is the same order and −1 is the opposite. |
| `top_k_agreement` | The share of the top details that both methods name. |
| `prediction_difference` | How far apart the two scores are. It should be 0, because both explain the same case. |

- `compare_rankings` compares repeated or slightly changed runs of one method.
- `evaluate_support` compares with details you already know matter.

## Set your own rules

```{run}
from openassureai import MetricRule, evaluate_rules

evaluate_rules(audit_ranking(ranking), [MetricRule("prediction_replay_error", "<=", 1e-6),
                                        MetricRule("deletion_advantage", ">=", 0.0)])["status"]
```

The answer is `pass`, `fail`, or `blocked` when a measurement is missing. Choose limits that suit your own use. None are built in.

To save many audits together, use `BenchmarkEntry` with `render_benchmark_html` or `benchmark_report_json`.

## Limits

- Better than random does not mean correct. Details that depend on each other can make a good explanation score badly.
- Two methods that agree can still share the same mistake.
- An audit calls the model up to 512 times. `AuditConfig` changes this.
