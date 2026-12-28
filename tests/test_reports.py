from html import unescape
import re
import json
import pytest
from openassureai import Attribution, Metric, AssuranceReport, build_report


def report(**kwargs):
    att = Attribution('shap', 'review', {'claims': .15, 'age': -.03}, .62, baseline=.5)
    assurance = AssuranceReport('review', 'shap', {'completeness': Metric('completeness', 0., 'measured')})
    return build_report(report_id='test-1', model_name='model', target='review', prediction=.62,
                        attribution=att, assurance=assurance, interactions=[{'left':'claims','right':'age','strength':-.02}],
                        communities=[['claims','age']], **kwargs)


def test_export(tmp_path):
    r=report(narrative='Explains model behaviour, not causality')
    js=r.export_json(tmp_path/'r.json'); html=r.export_html(tmp_path/'r.html')
    obj=json.loads(js.read_text())
    assert obj['schema_version']=='1.0' and obj['attribution']['summary'][0]['feature']=='claims'
    assert obj['assurance']['metrics']['completeness']['value']==0
    assert 'Feature interactions' in html.read_text() and '<script' not in html.read_text()


def test_missing_is_not_success():
    r=build_report(report_id='a',model_name='m',target='1',prediction=.2)
    assert r.to_dict()['assurance'] is None
    assert 'Not assessed' in r.to_html()


def test_escape_untrusted_text():
    r=report(narrative='<script>alert(1)</script>')
    html=r.to_html()
    assert '<script' not in html and '&lt;script&gt;' in html


def test_prediction_mismatch():
    with pytest.raises(ValueError,match='does not match'):
        build_report(report_id='a',model_name='m',target='review',prediction=.7,attribution=Attribution('shap','review',{'x':.1},.8))


def test_invalid_values():
    with pytest.raises(ValueError):
        build_report(report_id='a',model_name='m',target='1',prediction=float('nan'))
    with pytest.raises(ValueError,match='NaN'):
        build_report(report_id='a',model_name='m',target='1',prediction=.2,context={'bad':float('inf')})


def test_deterministic_serialization():
    r=report(created_at='2026-12-25T00:00:00+00:00')
    assert r.to_dict()==r.to_dict()
    assert r.to_html()==r.to_html()


def test_notebook_display_is_framed_and_escaped():
    r=report(narrative='</iframe><script>alert(1)</script>"')
    shown=r._repr_html_()
    assert shown.startswith('<iframe ') and shown.count('<')==2 and '<script' not in shown
    page=unescape(re.search('srcdoc="([^"]*)"',shown)[1])
    assert page==r.to_html()
