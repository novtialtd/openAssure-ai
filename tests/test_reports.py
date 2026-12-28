from html import unescape
import re
import json
import pytest
from openassureai import Alternative, Attribution, Metric, AssuranceReport, OptimizationResult, build_report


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


def alternatives(direction='decrease',found=True):
    before={'loan':27000.,'rate':.1,'job':'<b>nurse</b>','note':None}
    options=[Alternative({**before,'loan':17700.},.2849,.3,1,.3),
             Alternative({**before,'rate':.1+1e-9,'job':'driver','note':'x'},.25,.4,3,.4)] if found else []
    return OptimizationResult('found' if found else 'not_found',before,.62,options,600,517,{},direction,.3,42,'m')


def test_report_lists_only_what_changes():
    r=report(optimization=alternatives())
    card=r.to_html().split('Counterfactual alternatives</h2>')[1].split('</section>')[0]
    assert 'Score now: 62.0%. Looking for: below 30%.' in card
    first,second=card.split('<tbody>')[1].split('</tr>')[:2]
    assert '28.5%' in first and first.count('<div>')==1 and 'loan: 27,000 → <b>17,700</b>' in first
    assert second.count('<div>')==3 and 'rate: 0.1 → <b>0.100000001</b>' in second
    assert 'job: &lt;b&gt;nurse&lt;/b&gt; → <b>driver</b>' in second and 'note: Not known → <b>x</b>' in second
    assert r.to_dict()['counterfactuals']['alternatives'][0]['edit_cost']==.3


def test_report_without_alternatives_says_so():
    page=report(optimization=alternatives('increase',found=False)).to_html()
    assert 'at least 30%' in page and 'No verified alternatives found. Options tried: 517.' in page
