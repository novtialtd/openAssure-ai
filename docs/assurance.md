# Measure an explanation

[Check a Reason](check_a_reason.md) gives an answer in words. `assess` gives the measurements, for one explanation.

Run the [first two Quick Start cells](quick_start.md#train-a-model) to set up this example for applicant 22.

```{run}
from openassureai import SklearnAdapter, assess, shap_explain

adapter, row = SklearnAdapter(model), new.iloc[[22]]
background = past.sample(200, random_state=0)
typical = background.median().to_frame().T

def explain(one):
    return shap_explain(adapter, background, one, "missed")[0]

report = assess(adapter, row, explain(row), reference=typical, explain=explain, perturbations=3)
pd.DataFrame([{"measurement": name, "value": metric.value, "status": metric.status}
              for name, metric in report.metrics.items()]).round(4)
```

| Measurement | Meaning | Better |
|---|---|---|
| Completeness | How far the reasons are from adding up to the score. Does not apply to LIME. | Lower |
| Surrogate fidelity | How well LIME's copy fits the model, as LIME reports it. | Higher |
| Deletion faithfulness | How much the chance falls as the main reasons are replaced by typical values. | Depends on the case |
| Stability | How alike the reasons are after tiny changes to the numbers. 1 is identical. | Higher |
| Reproducibility | The largest difference when the same question is repeated. | Lower |

- `reference` is one row of ordinary values. `explain` repeats your explanation. Without them, the measurements that need them are marked `unavailable`.
- All columns must be numbers.
- `mutable` names the columns that may be changed slightly. Without it, all are.

There is no overall score. A high value on one measurement does not make an explanation right.
