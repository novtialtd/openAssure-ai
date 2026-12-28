# Domain interpretation plugins

Domain plugins annotate existing numerical explanations without changing attribution values or model predictions. Built-in examples are **fraud** and **insurance**, and developers may supply their own `ConfigurableDomain`. The registry is opt-in: there is no implicit plugin import or execution.

```python
from openassureai import Attribution, insurance_domain, interpret, build_report
a = Attribution('shap', 'high', {'mileage': .25, 'claims': .05}, .8, baseline=.5)
i = interpret(a, insurance_domain(), audience='analyst', model_version='v1')
report = build_report(report_id='sample', model_name='example', target='high', prediction=.8, attribution=a, interpretation=i)
report.export_html('report.html')
```

Audiences: `analyst`, `developer`, `customer`, `auditor`. These are labels for future presentation customization; the current version does not generate substantially different prose by audience. Plugin descriptions are user-provided context, not verified evidence. No LLM calls are made. Feature names must match actual attribution keys. Domain warnings do not replace human review or legal/compliance assessment.
