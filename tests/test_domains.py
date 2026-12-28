import pytest
from openassureai import (Attribution, FeatureSemantics, ConfigurableDomain, DomainRegistry,
                         fraud_domain, insurance_domain, interpret, build_report)

def test_registry_and_duplicate():
    r=DomainRegistry();r.register(fraud_domain());r.register(insurance_domain())
    assert r.available()==('fraud','insurance')
    with pytest.raises(ValueError):r.register(fraud_domain())
    with pytest.raises(KeyError):r.get('missing')

def test_custom_domain_and_numerical_integrity():
    p=ConfigurableDomain('energy',features={'load':FeatureSemantics('Energy demand','Grid load','MW')})
    a=Attribution('shap','peak',{'load':.2,'other':-.1},.7,baseline=.6)
    i=interpret(a,p)
    assert i.feature_details[0]['contribution']==.2
    assert i.feature_details[1]['contribution']==-.1
    assert 'Energy demand' in i.statements[1]
    assert a.values=={'load':.2,'other':-.1}

def test_fraud_and_insurance_cautions():
    a=Attribution('shap','high',{'claims':.2},.7,baseline=.5)
    i=interpret(a,insurance_domain())
    assert any('cannot be changed' in x for x in i.warnings)
    assert any('not causation' in x for x in i.warnings)
    f=interpret(Attribution('lime','fraud',{'amount':.1},.7),fraud_domain())
    assert any('surrogate' in x for x in f.warnings)

def test_report_export_escapes_plugin_text(tmp_path):
    p=ConfigurableDomain('test',features={'x':FeatureSemantics('<script>alert(1)</script>')})
    a=Attribution('shap','yes',{'x':.2},.7,baseline=.5)
    i=interpret(a,p)
    r=build_report(report_id='x',model_name='model',target='yes',prediction=.7,attribution=a,interpretation=i)
    html=r.export_html(tmp_path/'r.html').read_text()
    assert '<script>' not in html and '&lt;script&gt;' in html
    assert r.to_dict()['domain_interpretation']['domain']=='test'

@pytest.mark.parametrize('kwargs', [{'top_k':0},{'audience':'invalid'},{'top_k':True}])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):interpret(Attribution('shap','x',{'x':.1},.6),fraud_domain(),**kwargs)

def test_nonfinite_rejected():
    with pytest.raises(ValueError):interpret(Attribution('shap','x',{'x':float('nan')},.6),fraud_domain())
