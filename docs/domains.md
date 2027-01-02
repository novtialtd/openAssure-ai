# Use your own wording

A domain describes your columns, so that a report uses names people know. It never changes the numbers.

Run the [first two Quick Start cells](quick_start.md#train-a-model) to create the model and applicants used below.

```{run}
:quiet:
from openassureai import (ConfigurableDomain, FeatureSemantics, SklearnAdapter, build_report, interpret,
                          shap_explain)

lending = ConfigurableDomain(
    "lending",
    {"other_debts": FeatureSemantics("Monthly payments on other debts", unit="USD"),
     "late_payments": FeatureSemantics("Late payments in the last two years")},
    target_labels={"missed": "missed payments"},
    cautions=("Made-up applicants.",),
)
reasons = shap_explain(SklearnAdapter(model), past, new.iloc[[22]], "missed")[0]
report = build_report(report_id="case-22", model_name="Loan model", target="missed",
                      prediction=reasons.prediction, attribution=reasons,
                      interpretation=interpret(reasons, lending))
report.export_html("report.html")
```

`fraud_domain()` and `insurance_domain()` are ready-made. The names must match your columns.

For the plots, you only need `labels`, as in `explore(..., labels={"other_debts": "Other debts"})`.
