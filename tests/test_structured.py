import json
import numpy as np
import networkx as nx
import pytest
from hypothesis import given, strategies as st
from openassureai import (OutputSpec, ExplanationBudget, explain_text, explain_image,
                         image_heatmap, explain_graph, aggregate_structured,
                         structured_report_json, render_structured_html)


def token_score(ids, mask):
    s = ((ids-2)*mask).sum(axis=1)
    return np.column_stack((s, -s))


def test_target_label_and_protection():
    ids = np.array([99,5,1,88,0]); ids.flags.writeable = False
    result = explain_text(token_score,ids,target="b",reference_token_id=2,
                          attention_mask=[1,1,1,1,0],protected_positions=[0,3],
                          labels=["CLS","urgent","normal","SEP","PAD"],
                          outputs=OutputSpec("logit",["a","b"]))
    assert result.prediction == -185
    assert [(c.key,c.delta) for c in result.components] == [("tokens:1:2",-3),("tokens:2:3",1)]
    assert result.to_dict()["additive"] is False
    assert "increased" in result.narrative()
    assert ids.tolist() == [99,5,1,88,0] and not ids.flags.writeable


def test_span_and_attention_mask():
    result = explain_text(token_score,[5,4,7],target=0,reference_token_id=0,
                          spans=[(0,2)],mask_attention=True)
    assert result.components[0].kind == "span"
    assert result.components[0].delta == 5
    assert result.components[0].coordinates == (0,2)


@pytest.mark.parametrize("kwargs",[
    {"spans":[(0,2),(1,3)]},
    {"spans":[(0,2)],"protected_positions":[1]},
    {"attention_mask":[1,0,1],"spans":[(1,2)]},
    {"mask_attention":True,"spans":[(0,3)]},
    {"attention_mask":[1,2,1]},
    {"protected_positions":[0,1,2]},
    {"labels":["a"]},
    {"reference_token_id":-1},
    {"budget":ExplanationBudget(max_components=2)},
])
def test_invalid_text(kwargs):
    kw = {"target":0,"reference_token_id":2}
    kw.update(kwargs)
    with pytest.raises(ValueError):
        explain_text(token_score,[1,2,3],**kw)


def test_no_model_call_before_budget():
    def rejected(*args):
        pytest.fail("Model called despite preflight failure")
    with pytest.raises(ValueError,match="budget"):
        explain_text(rejected,[1,2,3],target=0,reference_token_id=0,
                     budget=ExplanationBudget(max_components=1))
    with pytest.raises(ValueError,match="budget"):
        explain_image(rejected,np.ones((8,8,1)),target=0,patch_size=(1,1),
                      budget=ExplanationBudget(max_components=1))


def test_batches_bounded_and_identical():
    sizes = []
    def record(x,m):
        sizes.append(len(x))
        return token_score(x,m)
    ids = list(range(8))
    first = explain_text(record,ids,target=0,reference_token_id=2,
                         budget=ExplanationBudget(batch_size=3,max_batch_bytes=256))
    second = explain_text(token_score,ids,target=0,reference_token_id=2)
    assert first == second
    assert sizes == [1,2,2,2,2]


@pytest.mark.parametrize("bad", [np.array([1]), np.array([[float("nan")]]),
                                  np.array([["a"]]), np.array([[complex(1,2)]]),
                                  np.array([[1.1,-.1]]),np.array([[.3,.3]])])
def test_bad_probability_output(bad):
    with pytest.raises(ValueError):
        OutputSpec("probability").select(bad,1,0)


def test_probability_and_native_targets():
    def p(x):
        v = x.mean(axis=(1,2,3))
        return np.column_stack([1-v,v])
    r = explain_image(p,np.ones((2,2,1),dtype=np.float32)*.5,target="yes",
                      outputs=OutputSpec("probability",("no","yes")),patch_size=(1,1))
    assert r.prediction == .5
    assert r.components[0].delta == .125
    assert OutputSpec().select([[50,100]],1,1)[0] == 100
    with pytest.raises(ValueError): OutputSpec("native",("a","a"))
    with pytest.raises(ValueError): OutputSpec().select([[1]],1,True)


def test_width_change_rejected():
    def model(x,m):
        return np.ones((len(x),len(x)))
    with pytest.raises(ValueError,match="width"):
        explain_text(model,[1,2,3],target=0,reference_token_id=0)


def picture_score(batch):
    return batch.sum(axis=(1,2,3))[:,None]


@pytest.mark.parametrize("layout",["HWC","CHW"])
def test_image_edge_patches_and_signed_heatmap(layout):
    x = np.array([[1,2,-2],[3,4,-3],[5,6,-4]],dtype=np.float32)[:,:,None]
    if layout == "CHW": x = x.transpose(2,0,1)
    x.flags.writeable = False
    before = x.copy()
    r = explain_image(picture_score,x,target=0,patch_size=(2,2),layout=layout)
    assert [c.delta for c in r.components] == [10,-5,11,-4]
    assert r.prediction == 12
    np.testing.assert_array_equal(image_heatmap(r),[[10,10,-5],[10,10,-5],[11,11,-4]])
    np.testing.assert_array_equal(x,before)
    assert not x.flags.writeable
    with pytest.raises(ValueError): image_heatmap(r,max_pixels=8)


def test_image_reference_and_failure_validation():
    x = np.ones((2,2,1))
    reference = np.full_like(x,2.)
    r = explain_image(picture_score,x,target=0,patch_size=(1,1),reference=reference)
    assert r.reference["kind"] == "image"
    assert [c.delta for c in r.components] == [-1]*4
    with pytest.raises(ValueError): explain_image(picture_score,x,target=0,reference=[1,2])
    with pytest.raises(ValueError): explain_image(picture_score,np.ones((2,2,1))*1e300,target=0)
    with pytest.raises(ValueError): explain_image(picture_score,x,target=0,layout="XY")
    with pytest.raises(ValueError): explain_image(picture_score,x,target=0,patch_size=(0,1))


def test_nonadditive_interaction():
    def interaction(ids,mask):
        return (ids[:,0]*ids[:,1])[:,None]
    r = explain_text(interaction,[2,3],target=0,reference_token_id=0)
    assert r.prediction == 6
    assert sum(c.delta for c in r.components) == 12
    assert r.to_dict()["additive"] is False


def graph_fixture(directed=False):
    g = nx.DiGraph() if directed else nx.Graph()
    g.add_node("a",features=[2.])
    g.add_node("b",features=[3.])
    g.add_edge("a","b",weight=2)
    return g


def node_predict(g,node):
    others = g.predecessors(node) if g.is_directed() else g.neighbors(node)
    return np.array([[g.nodes[node]["features"][0] +
                      sum(g.nodes[n]["features"][0]*g[n][node]["weight"] for n in others)]])


def test_graph_directed_node_target():
    g = graph_fixture(True)
    r = explain_graph(node_predict,g,target=0,target_node="b",node_attribute="features")
    assert r.metadata["scope"] == "node" and r.prediction == 7
    assert [(c.kind,c.delta) for c in r.components] == [("node",4),("node",3),("edge",4)]
    assert g.nodes["a"]["features"] == [2.] and g.has_edge("a","b")
    r2 = explain_graph(node_predict,g,target=0,target_node="a",node_attribute="features")
    assert [c.delta for c in r2.components] == [2,0,0]


def test_graph_duplicate_undirected_and_identifier_types():
    g = graph_fixture()
    with pytest.raises(ValueError,match="Duplicate"):
        explain_graph(lambda a:[[1]],g,target=0,edges=[("a","b"),("b","a")])
    g = nx.Graph(); g.add_edge(1,"1")
    r = explain_graph(lambda a:[[a.number_of_edges()]],g,target=0)
    assert r.components[0].delta == 1 and r.components[0].key == 'edge:[1,"1"]'


@pytest.mark.parametrize("selection", [{"target_node":"missing"},{"nodes":["a"]},
        {"node_attribute":"missing"},{"edges":[("a","missing")]},{"explain_edges":False},
        {"node_attribute":"features","node_reference":[1,2]},
        {"budget":ExplanationBudget(max_components=1),"node_attribute":"features"}])
def test_graph_validation(selection):
    with pytest.raises(ValueError):
        explain_graph(lambda a:[[0]],graph_fixture(),target=0,**selection)


def test_graph_multigraph_rejected():
    with pytest.raises(ValueError):
        explain_graph(lambda a:[[0]],nx.MultiGraph([(1,2)]),target=0)


def test_mutating_callback_cannot_mutate_graph():
    g = graph_fixture()
    def mutate(a):
        a.nodes["a"]["features"][0] = 999
        a.clear()
        return [[1]]
    explain_graph(mutate,g,target=0)
    assert g.nodes["a"]["features"] == [2.] and g.number_of_edges() == 1


def test_cohort_coverage_and_equal_sample_weight():
    a = explain_text(token_score,[5,5,1],target=0, reference_token_id=2,labels=["x","x","y"])
    b = explain_text(token_score,[9],target=0,reference_token_id=2,labels=["x"])
    summary = aggregate_structured([a,b],group_by=lambda c:c.label)
    x,y = summary["groups"]
    assert x["mean_signed_delta"] == 5 and x["component_count"] == 3 and x["coverage"] == 1
    assert y["coverage"] == .5 and y["mean_absolute_delta"] == 1
    with pytest.raises(ValueError): aggregate_structured([],group_by=lambda c:c.label)
    with pytest.raises(ValueError): aggregate_structured([a,explain_text(token_score,[5],target=1,reference_token_id=2)],group_by=lambda c:c.label)


def test_reports_escape_and_serialization():
    r = explain_text(token_score,[5],target=0,reference_token_id=2,labels=["<script>alert(1)</script>"])
    picture = explain_image(picture_score,np.ones((2,2,1)),target=0,patch_size=(1,1))
    doc = render_structured_html([r,picture],title="<unsafe>")
    assert "<script>" not in doc and "&lt;script&gt;" in doc and "&lt;unsafe&gt;" in doc
    assert 'aria-label="Spatial heatmap"' in doc
    raw = json.loads(structured_report_json([r,picture]))
    assert len(raw["explanations"]) == 2
    assert raw["explanations"][0]["components"][0]["delta"] == 3


@given(st.lists(st.integers(min_value=0,max_value=100),min_size=1,max_size=20))
def test_text_additive_fixture_analytical_delta(ids):
    r = explain_text(token_score,ids,target=0,reference_token_id=2)
    assert [c.delta for c in r.components] == [i-2 for i in ids]
