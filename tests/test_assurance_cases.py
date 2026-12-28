from dataclasses import replace
import numpy as np
import pandas as pd
import networkx as nx
import pytest
from sklearn.linear_model import LinearRegression,LogisticRegression
from openassureai import (OutputSpec,ExplanationBudget,Attribution,RegressionAdapter,ForecastAdapter,
                         explain_regression,SklearnAdapter,AuditConfig,audit_ranking,compare_rankings,
                         explain_text,explain_image,explain_graph,text_ranking_case,image_ranking_case,
                         graph_ranking_case,gradcam_ranking_case,tabular_ranking_case,TorchVisionAdapter,grad_cam,GradCAMResult)

def ts(ids,mask): return (ids*mask).sum(1)[:,None]


def test_text_replay_and_protection_and_copy():
    ids=np.array([100,7,2,99,0]); mask=np.array([1,1,1,1,0])
    ids.flags.writeable=False; mask.flags.writeable=False
    e=explain_text(ts,ids,target=0,reference_token_id=0,attention_mask=mask,protected_positions=(0,3))
    case=text_ranking_case(e,ts,ids,attention_mask=mask)
    assert case.score_removed(frozenset(case.weights))==199
    r=audit_ranking(case)
    assert r.metrics["singleton_replay_error"].value==0
    assert r.metrics["prediction_replay_error"].value==0
    assert ids.tolist()==[100,7,2,99,0] and not ids.flags.writeable and not mask.flags.writeable


def test_text_joint_mask_attention_policy():
    ids=[1,7,2]
    e=explain_text(ts,ids,target=0,reference_token_id=0,mask_attention=True,spans=[(0,2),(2,3)])
    calls=[]
    def checked(ids,mask):
        assert mask.any(); calls.append(mask.copy())
        return ts(ids,mask)
    r=audit_ranking(text_ranking_case(e,checked,ids))
    assert r.metrics["singleton_replay_error"].value==0
    assert r.metrics["insertion_advantage"].status=="unavailable"
    assert r.metrics["deletion_advantage"].details["excluded_checkpoints"]==[2]
    assert len(calls)==r.metadata["evaluations"]


def test_text_tampered_coordinates_and_wrong_mask():
    e=explain_text(ts,[2,3,4],target=0,reference_token_id=0,protected_positions=(0,))
    bad=replace(e,components=(replace(e.components[0],coordinates=(0,1)),e.components[1]))
    with pytest.raises(ValueError,match="span"): text_ranking_case(bad,ts,[2,3,4])
    with pytest.raises(ValueError,match="mask"): text_ranking_case(e,ts,[2,3,4],attention_mask=[1,0,1])
    with pytest.raises(ValueError,match="scale"): text_ranking_case(e,ts,[2,3,4],outputs=OutputSpec("logit"))


def test_text_named_output_requires_matching_spec():
    def model(x,m):
        s=ts(x,m)
        return np.column_stack((s,-s))
    out=OutputSpec("logit",("review","accept"))
    e=explain_text(model,[3,4],target="accept",reference_token_id=0,outputs=out)
    r=audit_ranking(text_ranking_case(e,model,[3,4],outputs=out))
    assert r.metrics["singleton_replay_error"].value==0
    with pytest.raises(ValueError): audit_ranking(text_ranking_case(e,model,[3,4]))


def ims(x): return x.sum(axis=(1,2,3))[:,None]


@pytest.mark.parametrize("layout",["HWC","CHW"])
def test_image_patch_reference_replay(layout):
    x=np.arange(15,dtype=np.float32).reshape(3,5,1)
    ref=np.ones_like(x)
    if layout=="CHW": x=x.transpose(2,0,1);ref=ref.transpose(2,0,1)
    x.flags.writeable=False
    e=explain_image(ims,x,target=0,layout=layout,patch_size=(2,2),reference=ref)
    c=image_ranking_case(e,ims,x,reference=ref)
    assert c.score_removed(frozenset(c.weights))==15
    r=audit_ranking(c)
    assert r.metrics["singleton_replay_error"].value==0
    assert not x.flags.writeable
    with pytest.raises(ValueError,match="reference"): image_ranking_case(e,ims,x)
    with pytest.raises(ValueError,match="mismatch"): image_ranking_case(e,ims,x,reference=ref+1)


def test_image_invalid_geometry_and_input_budget():
    x=np.ones((3,3,1),dtype=np.float32)
    e=explain_image(ims,x,target=0,patch_size=(2,2))
    bad=replace(e,components=(replace(e.components[0],coordinates=(0,1,0,1)),*e.components[1:]))
    with pytest.raises(ValueError,match="geometry"): image_ranking_case(bad,ims,x)
    with pytest.raises(ValueError,match="budget"): image_ranking_case(e,ims,x,budget=ExplanationBudget(max_batch_bytes=1))


def graph_case_data(directed):
    g=nx.DiGraph() if directed else nx.Graph()
    g.add_node(1,x=np.array([4.,1.]));g.add_node("1",x=np.array([2.,3.]));g.add_node("other",x=np.array([1.,1.]))
    g.add_edge(1,"1",weight=2.);g.add_edge("other","1",weight=3.)
    def pred(graph,target):
        ns=graph.predecessors(target) if graph.is_directed() else graph.neighbors(target)
        return [[np.sum(graph.nodes[target]["x"])+sum(np.sum(graph.nodes[n]["x"])*graph[n][target]["weight"] for n in ns)]]
    return g,pred


@pytest.mark.parametrize("directed",[True,False])
def test_graph_replay_joint_node_and_edge_operations(directed):
    g,pred=graph_case_data(directed)
    e=explain_graph(pred,g,target=0,target_node="1",node_attribute="x",node_reference=[0.,0.])
    c=graph_ranking_case(e,pred,g)
    assert c.score_removed(frozenset(c.weights))==0
    r=audit_ranking(c)
    assert r.metrics["singleton_replay_error"].value==0
    assert g.number_of_edges()==2
    np.testing.assert_array_equal(g.nodes[1]["x"],[4,1])
    # A newly mutating callback cannot mutate the graph snapshot outside that invocation.
    def mutate(graph,target):
        p=pred(graph,target); graph.clear(); return p
    c2=graph_ranking_case(e,mutate,g)
    assert audit_ranking(c2).metrics["singleton_replay_error"].value==0
    assert len(g)==3


def test_graph_edge_only_and_tampering():
    g,pred=graph_case_data(True)
    e=explain_graph(pred,g,target=0,target_node="1")
    c=graph_ranking_case(e,pred,g)
    assert c.score_removed(frozenset(c.weights))==5
    invalid=replace(e,components=(replace(e.components[0],key='edge:["bad","1"]'),*e.components[1:]))
    with pytest.raises(ValueError,match="intervention"): graph_ranking_case(invalid,pred,g)
    with pytest.raises(ValueError,match="scope"): graph_ranking_case(e,pred,g.to_undirected())


def test_real_fitted_classification_tabular_and_integer_reference():
    x=pd.DataFrame({"a":[0,1,2,5,8,9],"b":[1,0,1,0,1,0]})
    model=LogisticRegression().fit(x,[0,0,0,1,1,1]); a=SklearnAdapter(model)
    row=x.iloc[[4]]; ref=pd.DataFrame({"a":[0.5],"b":[0.5]})
    e=Attribution("external_ranking",1,{"a":1.,"b":0.},float(a.predict_proba(row)[0,1]))
    case=tabular_ranking_case(e,a,row,ref)
    result=audit_ranking(case)
    assert result.metrics["prediction_replay_error"].value==0
    assert case.score_removed(frozenset({"a","b"}))==pytest.approx(a.predict_proba(ref)[0,1])
    assert result.metrics["singleton_replay_error"].status=="not_applicable"


@pytest.mark.parametrize("forecast",[False,True])
def test_regression_and_forecast_exact_fit(forecast):
    x=pd.DataFrame({"a":[0.,1.,2.,3.],"b":[1.,0.,1.,0.]})
    y=4*x.a-2*x.b
    model=LinearRegression().fit(x,y if not forecast else np.column_stack((y,2*y)))
    a=ForecastAdapter(model,[1,3]) if forecast else RegressionAdapter(model)
    target="t+3" if forecast else 0
    e=explain_regression(a,x.iloc[[0]],x.iloc[[3]],output=target)[0]
    c=tabular_ranking_case(e,a,x.iloc[[3]],x.iloc[[0]])
    result=audit_ranking(c)
    assert result.metrics["prediction_replay_error"].value==pytest.approx(0)
    assert c.modality==("forecast" if forecast else "regression")
    assert c.output_scale=="native"
    with pytest.raises(ValueError,match="schema"): tabular_ranking_case(e,a,x.iloc[[3]],x.iloc[[0]][["b","a"]])


def test_gradcam_projection_and_zero_cam_without_torch():
    e=GradCAMResult(0,"native",16.,"layer",((1.,0.),(0.,0.)),1.)
    x=np.ones((4,4,1),dtype=np.float32)
    case=gradcam_ranking_case(e,ims,x,patch_size=(2,2))
    assert dict(case.weights)=={"patch:0:0":1.,"patch:0:2":0.,"patch:2:0":0.,"patch:2:2":0.}
    result=audit_ranking(case)
    assert result.metrics["singleton_replay_error"].status=="not_applicable"
    assert case.semantics=="positive"
    with pytest.raises(ValueError,match="normalization"): gradcam_ranking_case(replace(e,raw_max=0),ims,x)


def test_real_gradcam_replay_with_torch():
    torch=pytest.importorskip("torch")
    from torch import nn
    class Model(nn.Module):
        def __init__(self):
            super().__init__();self.conv=nn.Conv2d(1,1,1,bias=False)
            with torch.no_grad(): self.conv.weight.fill_(1.)
        def forward(self,x): return self.conv(x).sum((2,3))
    adapter=TorchVisionAdapter(Model())
    x=np.zeros((4,4,1),np.float32);x[:2,:2]=1
    outputs=OutputSpec("logit")
    e=grad_cam(adapter,x,target=0,layer="conv",outputs=outputs)
    c=gradcam_ranking_case(e,adapter,x,patch_size=(2,2),outputs=outputs)
    r=audit_ranking(c)
    assert r.metrics["prediction_replay_error"].value==0
    assert r.metrics["deletion_advantage"].value>0
    c2=gradcam_ranking_case(grad_cam(adapter,x,target=0,layer="conv",outputs=outputs),adapter,x,patch_size=(2,2),outputs=outputs)
    assert compare_rankings(c,[c2],mode="repeat",top_k=1).metrics["max_weight_change"].value==0


def test_lime_rank_order_is_not_classifier_column_order():
    x=pd.DataFrame({"a":[0,1,2,5,8,9],"b":[1,0,1,0,1,0]})
    model=LogisticRegression().fit(x,[0,0,0,1,1,1]); adapter=SklearnAdapter(model)
    row=x.iloc[[4]]; ref=x.iloc[[0]]
    # LIME ranks dict entries, unlike the real model's feature order.
    e=Attribution("lime",1,{"b":.1,"a":2.},float(adapter.predict_proba(row)[0,1]))
    result=audit_ranking(tabular_ranking_case(e,adapter,row,ref))
    assert result.metrics["prediction_replay_error"].value==0
