"""Create offline domain-aware fraud and insurance reports from controlled sample attributions."""
from pathlib import Path
from openassureai import Attribution, fraud_domain, insurance_domain, interpret, build_report
out = Path(__file__).resolve().parents[1] / 'demo_reports'
out.mkdir(exist_ok=True)
for name, target, values, pred, base, plugin in [
    ('fraud', 'fraud', {'amount': .21, 'transaction_count': .09}, .80, .50, fraud_domain()),
    ('insurance', 'high', {'mileage': .25, 'claims': .05}, .80, .50, insurance_domain()),
]:
    a = Attribution('synthetic_reference', target, values, pred, baseline=base)
    result = interpret(a, plugin, audience='analyst', model_version='synthetic-demo')
    report = build_report(report_id=f'{name}-domain-demo', model_name=f'Synthetic {name} demonstration',
                          target=target, prediction=pred, attribution=a, interpretation=result,
                          context={'data': 'synthetic', 'warning': 'Not trained model output'})
    report.export_html(out / f'{name}_domain_report.html')
    report.export_json(out / f'{name}_domain_report.json')
    print(name, result.statements[0])
