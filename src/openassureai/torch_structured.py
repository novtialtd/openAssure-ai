"""Optional PyTorch bridges and gradient-based CNN localization.

PyTorch is imported only when these APIs are called. The caller owns model
placement and must serialize access to a shared model during explanations.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, asdict
import numpy as np
from .graph import _validate_graph, _node_array
from .structured import OutputSpec
from .vision import _image
from .text import _target


@contextmanager
def _evaluation(model):
    states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        # Restore mixed train/eval states without recursively overriding children.
        for module, state in states:
            module.training = state


def _tensor_result(value):
    import torch
    # Hugging Face sequence classifiers return an object with a logits tensor.
    if not isinstance(value, torch.Tensor):
        value = getattr(value, "logits", None)
    if not isinstance(value, torch.Tensor) or value.ndim != 2:
        raise ValueError("Model must yield a (batch, outputs) tensor or .logits tensor")
    return value


def _numpy(value):
    import torch
    return value.detach().cpu().to(dtype=torch.float64).numpy()


class TorchTextAdapter:
    """Wraps a PyTorch text classifier that takes ``input_ids`` and ``attention_mask``."""
    def __init__(self, model, *, device="cpu"):
        self.model, self.device = model, device

    def __call__(self, ids, attention_mask):
        import torch
        with _evaluation(self.model), torch.inference_mode():
            a = torch.tensor(ids, dtype=torch.long, device=self.device)
            m = torch.tensor(attention_mask, dtype=torch.long, device=self.device)
            return _numpy(_tensor_result(self.model(input_ids=a, attention_mask=m)))


class TorchVisionAdapter:
    """Wraps a PyTorch image classifier. ``layout`` says whether your images have channels last or first."""
    def __init__(self, model, *, layout="HWC", device="cpu", dtype=None):
        if layout not in ("HWC", "CHW"):
            raise ValueError("layout must be HWC or CHW")
        self.model, self.layout, self.device, self.dtype = model, layout, device, dtype

    def _tensor(self, images):
        import torch
        images = np.asarray(images)
        if images.ndim != 4:
            raise ValueError("Expected a batch of images")
        if self.layout == "HWC":
            images = images.transpose(0,3,1,2)
        return torch.tensor(np.array(images, copy=True, order="C"), device=self.device,
                            dtype=self.dtype if self.dtype is not None else torch.float32)

    def __call__(self, images):
        import torch
        with _evaluation(self.model), torch.inference_mode():
            return _numpy(_tensor_result(self.model(self._tensor(images))))


class TorchGraphAdapter:
    """Wraps a PyTorch graph model called as ``model(x, edge_index)``.

    Node mode expects (nodes, outputs), graph mode (1, outputs). Undirected
    edges are emitted in both directions, except self-loops. This adapter
    intentionally does not consume edge attributes or graph batch vectors.
    """
    def __init__(self, model, *, node_attribute="features", device="cpu", dtype=None, scope="graph"):
        if scope not in ("graph","node") or not isinstance(node_attribute,str) or not node_attribute:
            raise ValueError("Invalid graph adapter scope or node attribute")
        self.model, self.node_attribute, self.device, self.dtype, self.scope = model, node_attribute, device, dtype, scope

    def __call__(self, graph, target_node=None):
        import torch
        _validate_graph(graph)
        nodes = list(graph.nodes)
        if self.scope == "node" and target_node not in graph:
            raise ValueError("Node scope requires a valid target node")
        if self.scope == "graph" and target_node is not None:
            raise ValueError("Graph scope does not take a target node")
        positions = {node:i for i,node in enumerate(nodes)}
        features = []
        for node in nodes:
            if self.node_attribute not in graph.nodes[node]:
                raise ValueError("Missing graph node feature")
            features.append(_node_array(graph.nodes[node][self.node_attribute]).reshape(-1))
        if len({f.shape for f in features}) != 1:
            raise ValueError("Node feature widths differ")
        endpoints = []
        for u,v in graph.edges:
            endpoints.append((positions[u],positions[v]))
            if not graph.is_directed() and u != v:
                endpoints.append((positions[v],positions[u]))
        with _evaluation(self.model), torch.inference_mode():
            x = torch.tensor(np.stack(features), device=self.device,
                             dtype=self.dtype if self.dtype is not None else torch.float32)
            edge_index = torch.tensor(endpoints, dtype=torch.long, device=self.device).reshape(-1,2).T.contiguous()
            result = _tensor_result(self.model(x, edge_index))
            expected = len(nodes) if self.scope == "node" else 1
            if result.shape[0] != expected:
                raise ValueError("Unexpected graph model output row count")
            if self.scope == "node":
                i = positions[target_node]
                result = result[i:i+1]
            return _numpy(result)


@dataclass(frozen=True)
class GradCAMResult:
    """The heat map from :func:`grad_cam`. Values are relative, from 0 to 1."""

    target: str | int
    output_scale: str
    prediction: float
    layer: str
    heatmap: tuple[tuple[float, ...], ...]
    raw_max: float

    def to_dict(self):
        """The result as a dictionary."""
        return {"schema_version": "1.0", "modality": "image", "method": "grad_cam",
                **asdict(self), "additive": False,
                "effect_definition": "ReLU of channel-gradient-weighted activation, divided by positive maximum",
                "narrative": ("Grad-CAM highlights positive spatial evidence for the selected output at the "
                              "chosen convolutional layer. Values are relative intensities, not signed "
                              "score deltas, probabilities or causal evidence.")}


def grad_cam(adapter, image, *, target, layer, outputs=OutputSpec(scale="logit")):
    """Draw a heat map from inside one convolution layer of a PyTorch image model.

    layer is an exact name from model.named_modules(); it must produce one
    differentiable (1,C,H,W) tensor and execute once for the selected forward.
    """
    import torch
    if not isinstance(adapter, TorchVisionAdapter):
        raise TypeError("grad_cam requires TorchVisionAdapter")
    if not isinstance(layer, str) or not layer or layer not in dict(adapter.model.named_modules()):
        raise ValueError("Unknown named layer")
    module = dict(adapter.model.named_modules())[layer]
    x = _image(image, adapter.layout)
    activations = []
    def capture(_module, _args, output):
        activations.append(output)
    with _evaluation(adapter.model), torch.inference_mode(False), torch.enable_grad():
        handle = module.register_forward_hook(capture)
        try:
            inp = adapter._tensor(x[None]).requires_grad_(True)
            result = _tensor_result(adapter.model(inp))
            selected = float(outputs.select(_numpy(result),1,target)[0])
            idx = outputs.index(target,result.shape[1])
            if len(activations) != 1 or not isinstance(activations[0],torch.Tensor):
                raise ValueError("Layer must yield one tensor and execute exactly once")
            act = activations[0]
            if (act.ndim != 4 or act.shape[0] != 1 or not act.numel()
                    or act.numel() > 16*1024**2 or act.shape[2]*act.shape[3] > 262144
                    or not act.requires_grad or not result.requires_grad):
                raise ValueError("Expected bounded differentiable (1,C,H,W) activations")
            grad, = torch.autograd.grad(result[0,idx], act, allow_unused=True)
            if grad is None:
                raise ValueError("Selected layer is disconnected from target")
            # Float64 for stable reductions; do not modify parameter gradients.
            a, g = act.detach().double(), grad.detach().double()
            cam = (g.mean(dim=(2,3),keepdim=True)*a).sum(dim=1)[0].relu()
            if not torch.isfinite(cam).all():
                raise ValueError("Nonfinite Grad-CAM map")
            maximum = float(cam.max().item())
            normalized = _numpy(cam / maximum if maximum > 0 else cam)
        finally:
            handle.remove()
    return GradCAMResult(_target(target), outputs.scale, selected, layer,
                         tuple(tuple(map(float,row)) for row in normalized), maximum)
