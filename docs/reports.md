# Build your own report

`case.report` suits most needs. `build_report` puts together results you already have, such as [measurements](assurance.md) and [alternatives](optimization.md), and can also save them as data.

Run the [first two Quick Start cells](quick_start.md#train-a-model) to set up the loan model and sample data for this report.

```{run}
:quiet:
from openassureai import SklearnAdapter, build_report, narrative, shap_explain

reasons = shap_explain(SklearnAdapter(model), past, new.iloc[[22]], "missed")[0]
report = build_report(report_id="case-22", model_name="Loan model", target="missed",
                      prediction=reasons.prediction, attribution=reasons, narrative=narrative(reasons),
                      context={"model_version": "v1", "data": "made up"})
report.export_html("report.html")
report.export_json("report.json")
```

- It also takes `assurance`, `optimization`, `interactions`, `communities` and `interpretation`. It calculates nothing itself, and leaves out what you do not give.
- In a notebook, put `report` on the last line of a cell to see it.
- The page has no scripts and needs no internet connection. To get a PDF, print it from your browser.
- Both files can contain a person's details. Decide who may see them before you share them.
