import json
from dataclasses import replace
import math
import numpy as np
import pytest
from hypothesis import given, strategies as st
from openassureai import (RankingCase,AuditConfig,audit_ranking,compare_rankings,
                         evaluate_support,MetricRule,evaluate_rules,Metric,AssuranceReport,
                         BenchmarkEntry,summarize_benchmark,benchmark_report_json,render_benchmark_html)


def linear(weights=None,*,semantics="signed",prediction=9.,admissible=lambda _:True,record=None):
    true={"a":7.,"b":2.,"c":0.,"d":0.}
    def score(keys):
        if record is not None: record.append(keys)
        return 9.-sum(true[k] for k in keys)
    return RankingCase("text","oracle",0,"native",prediction,true if weights is None else weights,
                       score,{"kind":"zero"},admissible=admissible,semantics=semantics)


def test_ranked_random_and_insertion_known_trajectory():
    r=audit_ranking(linear(),config=AuditConfig(fractions=(.25,.5,1.),random_trials=16,seed=22))
    d=r.metrics["deletion_advantage"]
    i=r.metrics["insertion_advantage"]
    assert d.details["ranked"]==[7,9,9]
    assert i.details["ranked"]==[7,9,9]
    assert d.value>0 and i.value>0
    assert d.details["random_mean_curve"][-1]==9
    assert r.metrics["prediction_replay_error"].value==0
    assert r.metrics["singleton_replay_error"].status=="not_applicable"
    assert r.metadata["evaluations"]==2+2*3*17
    assert r.to_dict()==audit_ranking(linear(),config=AuditConfig(fractions=(.25,.5,1.),random_trials=16,seed=22)).to_dict()


def test_bad_ranking_underperforms_random_and_oracle():
    bad=linear({"a":0.,"b":0.,"c":3.,"d":2.})
    r=audit_ranking(bad,config=AuditConfig(fractions=(.25,.5),random_trials=32))
    assert r.metrics["deletion_advantage"].value<0
    assert r.metrics["insertion_advantage"].value<0
    assert evaluate_support(bad,["a","b"],top_k=2).metrics["precision_at_k"].value==0
    assert evaluate_support(linear(),["a","b"],top_k=2).metrics["recall_at_k"].value==1


def test_joint_nonlinearity_not_sum_of_singletons():
    case=RankingCase("graph","interaction",0,"native",1.,{"a":0.,"b":0.},
                    lambda keys:0. if len(keys)==2 else 1.,{},expected_singletons={"a":1.,"b":1.})
    report=audit_ranking(case)
    assert report.metrics["singleton_replay_error"].value==0
    assert report.metrics["deletion_advantage"].details["ranked"]==[0,1]
    assert report.metrics["distinct_rank_levels"].value==1
    assert any("tied" in w for w in report.warnings)


def test_positive_semantics_not_absolute_signed():
    case=RankingCase("image","cam",0,"logit",1.,{"a":1.,"b":0.},lambda keys:1.+(3 if "a" in keys else 0),{},
                     semantics="positive")
    report=audit_ranking(case,config=AuditConfig(fractions=(.5,),random_trials=4,insertion=False))
    assert report.metrics["deletion_advantage"].details["ranked"]==[-3]
    assert report.metrics["insertion_advantage"].status=="not_applicable"


def test_inadmissible_full_and_matched_checkpoints():
    calls=[]
    c=linear(admissible=lambda keys:len(keys)<4,record=calls)
    r=audit_ranking(c)
    assert all(len(k)<4 for k in calls)
    assert r.metrics["insertion_advantage"].status=="unavailable"
    assert r.metrics["deletion_advantage"].details["excluded_checkpoints"]==[4]
    assert r.metadata["evaluations"]==len(calls)


def test_invalid_specific_set_excludes_whole_checkpoint():
    calls=[]
    c=linear(admissible=lambda keys:len(keys)!=1,record=calls)
    r=audit_ranking(c,config=AuditConfig(fractions=(.25,.5),random_trials=3))
    assert r.metrics["deletion_advantage"].details["checkpoints"]==[2]
    assert all(len(k)!=1 for k in calls)


def test_budget_preflight_no_model_calls():
    calls=[]
    c=linear(record=calls)
    with pytest.raises(ValueError,match="evaluation budget"): audit_ranking(c,config=AuditConfig(max_evaluations=1))
    with pytest.raises(ValueError,match="component budget"): audit_ranking(c,config=AuditConfig(max_components=2))
    assert not calls


def test_stale_and_forged_replay_detected():
    c=replace(linear(prediction=10.),expected_singletons={"a":2.,"b":7.,"c":9.,"d":9.})
    r=audit_ranking(c)
    assert r.metrics["prediction_replay_error"].value==1
    assert not r.metrics["prediction_replay_error"].details["within_tolerance"]
    assert r.metrics["singleton_replay_error"].value==1
    assert not r.metrics["singleton_replay_error"].details["within_tolerance"]


def test_bad_singleton_delta_detected_with_matching_prediction():
    c=replace(linear(),weights={"a":10.,"b":2.,"c":0.,"d":0.},
              expected_singletons={"a":2.,"b":7.,"c":9.,"d":9.})
    r=audit_ranking(c)
    assert r.metrics["singleton_replay_error"].value==3
    assert not r.metrics["singleton_replay_error"].details["within_tolerance"]


def test_unavailable_partial_singleton_not_executed():
    calls=[]
    c=replace(linear(admissible=lambda keys:len(keys)!=1,record=calls),expected_singletons={"a":2.,"b":7.,"c":9.,"d":9.})
    report=audit_ranking(c)
    assert report.metrics["singleton_replay_error"].status=="unavailable"
    assert all(len(k)!=1 for k in calls)


@pytest.mark.parametrize("kwargs",[{"fractions":(.5,.5)},{"fractions":(1,.5)},{"fractions":(0,)},{"random_trials":0},
                                    {"seed":-1},{"max_evaluations":10001},{"atol":float("nan")},{"insertion":1}])
def test_config_validation(kwargs):
    with pytest.raises(ValueError): AuditConfig(**kwargs)


@pytest.mark.parametrize("kwargs",[{"weights":{}},{"weights":{"a":float("nan")}},{"weights":{"a":True}},
                                   {"weights":{"a":-1.},"semantics":"positive"},{"prediction":float("inf")},
                                   {"target":True},{"output_scale":"unknown"},{"reference":{"a":float("nan")}},
                                   {"expected_singletons":{"a":1}},{"score_removed":None}])
def test_case_validation(kwargs):
    with pytest.raises((ValueError,TypeError)): replace(linear(),**kwargs)


def test_output_validation_and_original_admissibility():
    with pytest.raises(ValueError,match="finite"): audit_ranking(replace(linear(),score_removed=lambda _:float("nan")))
    with pytest.raises(ValueError,match="Probability"): replace(linear(),output_scale="probability")
    c=replace(linear(prediction=.5),output_scale="probability",score_removed=lambda _:1.5)
    with pytest.raises(ValueError,match="probability"): audit_ranking(c)
    with pytest.raises(ValueError,match="Original"): audit_ranking(linear(admissible=lambda _:False))
    with pytest.raises(ValueError,match="boolean"): audit_ranking(linear(admissible=lambda _:1))


def test_weights_snapshot():
    weights={"a":7.,"b":2.,"c":0.,"d":0.}
    c=linear(weights)
    weights["a"]=0
    assert c.weights["a"]==7
    with pytest.raises(TypeError): c.weights["a"]=0


def test_conditional_stability_and_repeat_disagreement():
    original=linear()
    good=replace(original,weights={"a":7.,"b":2.,"c":0.,"d":0.},prediction=9.01)
    bad=replace(original,weights={"a":0.,"b":0.,"c":7.,"d":2.},prediction=20.)
    r=compare_rankings(original,[good,bad],top_k=2,max_prediction_shift=.02)
    assert r.metrics["eligible_fraction"].value==.5
    assert r.metrics["max_prediction_shift"].value==11
    assert r.metrics["spearman_stability"].value==pytest.approx(1)
    assert r.metrics["top_k_overlap_stability"].value==1
    repeat=compare_rankings(original,[good,bad],top_k=2,mode="repeat")
    assert repeat.metrics["eligible_fraction"].value==1
    assert repeat.metrics["top_k_overlap_stability"].value==.5
    assert not repeat.metrics["max_weight_change"].details["all_weights_within_tolerance"]
    assert not repeat.metrics["max_weight_change"].details["all_predictions_within_tolerance"]


def test_flat_vectors_and_excluded_comparison():
    flat=linear(dict.fromkeys("abcd",0.))
    r=compare_rankings(flat,[flat],top_k=2,mode="repeat")
    assert r.metrics["cosine_stability"].status=="unavailable"
    assert r.metrics["spearman_stability"].status=="unavailable"
    assert r.metrics["top_k_overlap_stability"].value==1
    r2=compare_rankings(flat,[replace(flat,prediction=10)],top_k=2,max_prediction_shift=0)
    assert r2.metrics["max_weight_change"].status=="unavailable"
    assert r2.metrics["eligible_fraction"].value==0


@pytest.mark.parametrize("kwargs",[{"target":1},{"context":{"other":True}},{"reference":{"kind":"other"}},
                                   {"weights":{"x":1.}},{"method":"different"},{"semantics":"positive"}])
def test_comparison_rejects_mismatched_contract(kwargs):
    a=linear()
    with pytest.raises(ValueError,match="aligned"): compare_rankings(a,[replace(a,**kwargs)],top_k=1)


def test_support_ties_are_fractional_and_order_independent():
    c=linear(dict.fromkeys("abcd",1.))
    r=evaluate_support(c,["a","b"],top_k=1)
    assert r.metrics["precision_at_k"].value==.5
    assert r.metrics["recall_at_k"].value==.25
    with pytest.raises(ValueError): evaluate_support(c,["absent"],top_k=1)


def test_policy_fail_closed_and_bound_to_report():
    r=audit_ranking(linear())
    p=evaluate_rules(r,[MetricRule("prediction_replay_error","<=",1e-6),MetricRule("singleton_replay_error","<=",1e-6)])
    assert p["status"]=="blocked"
    assert evaluate_rules(r,[MetricRule("deletion_advantage",">=",1e6)])["status"]=="fail"
    ok=evaluate_rules(r,[MetricRule("prediction_replay_error","<=",1e-6)])
    assert ok["status"]=="pass"
    BenchmarkEntry("oracle",r,policy=ok)
    with pytest.raises(ValueError,match="bound"): BenchmarkEntry("other",audit_ranking(linear(prediction=10)),policy=ok)
    with pytest.raises(ValueError): evaluate_rules(r,[])


def test_benchmark_comparability_and_missing_coverage():
    r=audit_ranking(linear())
    other=replace(r,metrics={k:v for k,v in r.metrics.items() if k!="deletion_advantage"})
    s=summarize_benchmark([r,other],metric_name="deletion_advantage")
    assert s["coverage"]==.5 and s["mean"]==r.metrics["deletion_advantage"].value
    with pytest.raises(ValueError,match="Incomparable"): summarize_benchmark([r, replace(r,target=1)],metric_name="deletion_advantage")
    different=audit_ranking(linear(),config=AuditConfig(fractions=(.5,1)))
    with pytest.raises(ValueError,match="settings"): summarize_benchmark([r,different],metric_name="deletion_advantage")
    assert summarize_benchmark([r],metric_name="absent")["mean"] is None


def test_json_html_and_escaping():
    r=audit_ranking(linear())
    entries=[BenchmarkEntry("<script>alert(1)</script>",r,"<unsafe>",evaluate_rules(r,[MetricRule("no_metric",">=",0)]))]
    d=json.loads(benchmark_report_json(entries,title="<unsafe>"))
    assert d["entries"][0]["policy"]["status"]=="blocked"
    h=render_benchmark_html(entries,title="<unsafe>")
    assert "<script>" not in h and "&lt;script&gt;" in h and "Deletion curve" in h and "BLOCKED" in h
    with pytest.raises(ValueError): benchmark_report_json(entries*2)
    with pytest.raises(ValueError): render_benchmark_html([])


@given(st.lists(st.integers(0,100),min_size=1,max_size=15))
def test_tie_aware_support_bounds(values):
    c=RankingCase("test","oracle",0,"native",0.,{str(i):v for i,v in enumerate(values)},lambda _:0.,{})
    r=evaluate_support(c,[str(i) for i in range(0,len(values),2)],top_k=max(1,len(values)//2))
    for m in r.metrics.values(): assert 0<=m.value<=1+1e-12


def test_cross_method_agreement_rank_only():
    from openassureai import compare_methods
    a=linear()
    b=replace(a,method="alternative",weights={"a":5e200,"b":2e200,"c":0.,"d":0.})
    r=compare_methods(a,b,top_k=2)
    assert r.metrics["spearman_agreement"].value==pytest.approx(1)
    assert r.metrics["top_k_agreement"].value==1
    assert "max_weight_change" not in r.metrics and "cosine_stability" not in r.metrics
    with pytest.raises(ValueError): compare_methods(a,a,top_k=2)
    with pytest.raises(ValueError): compare_methods(a,replace(b,target=1),top_k=2)
