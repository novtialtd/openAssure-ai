# Unified Explainability Reports — Milestone 3

`build_report` composes **previously calculated** attribution, assurance, interaction, community and counterfactual results into one validated immutable `ExplanationReport`. It does not rerun a model or silently synthesize missing explanations.

```python
from openassureai import build_report
report = build_report(report_id='case-1', model_name='risk-v4', target='high',
                      prediction=0.73, attribution=attribution,
                      assurance=assurance, optimization=optimization,
                      interactions=unique_pairs_matrix, communities=communities,
                      narrative='Model contribution summary',
                      context={'model_version':'4.2','data_version':'2026-12'})
report.export_json('report.json')
report.export_html('report.html')
```

In a Jupyter or Colab notebook, put `report` on the last line of a cell to see it on the page.

HTML exports are standalone, responsive, print-friendly and include no JavaScript or external resources. User-supplied strings are HTML-escaped. JSON exports use a versioned `schema_version`, explicit `null` for absent sections, and reject nonfinite numbers and unsupported objects. Both formats include limitations and preserve provenance supplied through `context`.

The report displays signed local attributions, assurance diagnostics, counterfactual alternatives, unique feature interactions and communities when provided. It **does not** establish causal validity or an overall trust score. Exports may contain sensitive feature values: apply appropriate access controls and redaction *before* writing or sharing them. HTML is a static report, not a live multi-user dashboard. A PDF can be produced by printing the HTML from a browser; no PDF renderer is bundled.

Run `python examples/unified_report.py` to generate `demo_reports/insurance_report.html` and `demo_reports/insurance_report.json` using synthetic inputs.
