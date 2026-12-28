import numpy as np
import networkx as nx
import pytest
from openassureai import (TorchTextAdapter,TorchVisionAdapter,TorchGraphAdapter,
                         OutputSpec,explain_text,explain_image,explain_graph,grad_cam,
                         structured_report_json,render_structured_html)

torch = pytest.importorskip("torch")
from torch import nn


class TinySequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(.5)
    def forward(self,input_ids,attention_mask):
        from types import SimpleNamespace
        x = self.dropout((input_ids*attention_mask).float()).sum(1)
        return SimpleNamespace(logits=torch.stack((x,-x),dim=1))


def test_torch_text_model_state_and_readonly():
    model = TinySequence()
    model.train(); model.dropout.eval()
    ids = np.array([1,2,3]); ids.flags.writeable=False
    r = explain_text(TorchTextAdapter(model),ids,target=1,reference_token_id=0,
                     outputs=OutputSpec("logit"))
    assert r.prediction == -6 and [c.delta for c in r.components] == [-1,-2,-3]
    assert model.training and not model.dropout.training
    assert ids.tolist()==[1,2,3]


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1,1,1,bias=False)
        with torch.no_grad(): self.conv.weight.fill_(1)
    def forward(self,x):
        z=self.conv(x).mean(dim=(2,3))
        return torch.cat((z,-z),dim=1)


def test_cnn_occlusion_and_cam_known_values():
    model=TinyCNN()
    x=np.array([[[0.],[1.]],[[2.],[4.]]],dtype=np.float32)
    x.flags.writeable=False
    adapter=TorchVisionAdapter(model)
    r=explain_image(adapter,x,target=0,patch_size=(1,1),outputs=OutputSpec("logit"))
    assert r.prediction==1.75
    assert [c.delta for c in r.components]==[0,.25,.5,1]
    model.conv.weight.grad=torch.ones_like(model.conv.weight)*7
    before=model.conv.weight.grad.clone()
    cam=grad_cam(adapter,x,target=0,layer="conv")
    np.testing.assert_allclose(cam.heatmap,[[0,.25],[.5,1]])
    assert cam.raw_max==1 and cam.prediction==1.75
    assert torch.equal(model.conv.weight.grad,before) and model.training
    assert not model.conv._forward_hooks and not x.flags.writeable
    assert grad_cam(adapter,x,target=1,layer="conv").raw_max==0
    assert '"method": "grad_cam"' in structured_report_json([cam])
    assert "Spatial heatmap" in render_structured_html([cam])


def test_gradcam_under_no_grad_and_inference_mode():
    a=TorchVisionAdapter(TinyCNN()); x=np.ones((2,2,1))
    with torch.no_grad():
        assert grad_cam(a,x,target=0,layer="conv").raw_max>0
    with torch.inference_mode():
        assert grad_cam(a,x,target=0,layer="conv").raw_max>0


def test_gradcam_error_cleanup_and_bad_layer():
    a=TorchVisionAdapter(TinyCNN()); x=np.ones((2,2,1))
    with pytest.raises(ValueError): grad_cam(a,x,target=3,layer="conv")
    assert not a.model.conv._forward_hooks and a.model.training
    with pytest.raises(ValueError): grad_cam(a,x,target=0,layer="missing")


def test_gradcam_reused_layer_and_state():
    class Twice(TinyCNN):
        def forward(self,x):
            return self.conv(self.conv(x)).mean((2,3))
    model=Twice()
    with pytest.raises(ValueError,match="once"):
        grad_cam(TorchVisionAdapter(model),np.ones((2,2,1)),target=0,layer="conv")
    assert not model.conv._forward_hooks and model.training


class MessagePassing(nn.Module):
    def __init__(self,scope):
        super().__init__()
        self.scope=scope
    def forward(self,x,edge_index):
        src,dst=edge_index
        out=x.clone()
        out.index_add_(0,dst,x[src])
        return out if self.scope=="node" else out.sum(0,keepdim=True)


@pytest.mark.parametrize("directed",[True,False])
def test_gnn_node_and_graph_scope(directed):
    g=nx.DiGraph() if directed else nx.Graph()
    g.add_node("a",features=[2.]);g.add_node("b",features=[3.]);g.add_edge("a","b")
    node=TorchGraphAdapter(MessagePassing("node"),scope="node")
    result=explain_graph(node,g,target=0,target_node="b",node_attribute="features")
    assert result.prediction==5 and [c.delta for c in result.components]==[2,3,2]
    graph=TorchGraphAdapter(MessagePassing("graph"))
    r=explain_graph(graph,g,target=0,node_attribute="features")
    assert r.prediction==(7 if directed else 10)
    assert r.components[-1].delta==(2 if directed else 5)
    assert graph.model.training


def test_graph_adapter_invalid_width_and_scope():
    g=nx.Graph();g.add_node("x",features=[1]);g.add_node("y",features=[1,2])
    with pytest.raises(ValueError): TorchGraphAdapter(MessagePassing("graph"))(g)
    with pytest.raises(ValueError): TorchGraphAdapter(MessagePassing("node"),scope="node")(g)
