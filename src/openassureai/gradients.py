"""Integrated Gradients for PyTorch table models, worked out by Captum."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import Attribution, TorchAdapter, frame, score, target_index
from .tables import MAX_BACKGROUND, align, pick_background


ADD_CAPTUM = 'Integrated Gradients can also explain this network. To add it: pip install "openassureai[captum]"'


class TorchTableAdapter(TorchAdapter):
    """A PyTorch classifier for tables, with the step that turns a table into its inputs.

    ``encode`` receives a DataFrame and returns numbers, one row for each row it is given.
    It must treat every row on its own. Leave it out when the columns are the inputs.
    """

    def __init__(self, model, classes=None, device="cpu", output="logits", encode=None):
        super().__init__(model, classes, device, output)
        self.encode = encode

    def inputs(self, table):
        """The network's inputs for a table."""
        table = frame(table)
        values = table if self.encode is None else self.encode(table)
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        try:
            values = np.asarray(values, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("The network needs numbers; pass encode= to turn the table into its inputs") from exc
        if values.ndim != 2 or len(values) != len(table) or not np.isfinite(values).all():
            raise ValueError("encode must return one row of finite numbers for each row of the table")
        return values

    def predict_proba(self, x):
        """The chance of each answer, one row per case."""
        return super().predict_proba(self.inputs(x))


def captum_available():
    from importlib.util import find_spec
    return find_spec("captum") is not None and find_spec("matplotlib") is not None


def _owners(adapter, bg, x):
    """The detail that each network input comes from, found by changing one detail at a time."""
    base = adapter.inputs(bg)
    if not np.allclose(adapter.inputs(bg.iloc[[0]])[0], base[0], atol=1e-5):
        raise ValueError("encode must treat every row on its own, not scale by the rows it receives")
    owner = np.full(base.shape[1], -1)
    for j, name in enumerate(bg.columns):
        moved = np.zeros(base.shape[1], dtype=bool)
        for values in (pd.concat([x[name]] * len(bg)), bg[name].iloc[::-1]):
            table = bg.copy()
            # A whole-number column must be able to take a fraction, as when Shaky Reasons changes numbers by 5%.
            kind = None if pd.api.types.is_numeric_dtype(bg[name].dtype) else bg[name].dtype
            table[name] = pd.Series(values.to_numpy(), index=bg.index, dtype=kind)
            moved |= (adapter.inputs(table) != base).any(axis=0)
        if (owner[moved] >= 0).any():
            raise ValueError("Integrated Gradients needs each network input to come from one column only")
        owner[moved] = j
    return owner


def integrated_gradients(adapter, background, observation, target, *, max_background=MAX_BACKGROUND):
    """Explain one case of a PyTorch network with Integrated Gradients. Needs the ``captum`` extra.

    The values add up to the score minus the average score of the past cases. The number
    of steps is doubled until they do so to within 0.001, or an error is raised.
    """
    if not isinstance(adapter, TorchTableAdapter):
        raise TypeError("Integrated Gradients needs a PyTorch table model (TorchTableAdapter)")
    try:
        import torch
        from captum.attr import IntegratedGradients
    except ImportError as exc:
        raise ImportError('Integrated Gradients needs Captum: pip install "openassureai[captum]"') from exc
    bg, x = frame(background), frame(observation)
    if len(x) != 1 or bg.empty or list(x.columns) != list(bg.columns):
        raise ValueError("One observation and matching nonempty background required")
    given = len(bg)
    bg = pick_background(bg, max_background)
    bg, x = align(bg, bg, x)
    owner, index = _owners(adapter, bg, x), target_index(adapter, target)
    prediction, baseline = float(score(adapter, x, target)[0]), float(score(adapter, bg, target).mean())
    start = torch.as_tensor(adapter.inputs(bg), device=adapter.device)
    end = torch.as_tensor(adapter.inputs(x), device=adapter.device).repeat(len(bg), 1)

    def chance(z):
        out = adapter.model(z)
        single = out.ndim == 1 or out.shape[1] == 1
        if single:
            p = out.reshape(-1)
            p = torch.sigmoid(p) if adapter.output == "logits" else p
            return p if index == 1 else 1 - p
        return (torch.softmax(out, dim=1) if adapter.output == "logits" else out)[:, index]

    modes = [(module, module.training) for module in adapter.model.modules()]
    try:
        adapter.model.eval()
        for steps in (64, 128, 256, 512):
            parts = IntegratedGradients(chance).attribute(end, baselines=start, n_steps=steps, internal_batch_size=8192)
            effect = parts.detach().cpu().numpy().astype(float).mean(axis=0)
            gap = prediction - baseline - float(effect.sum())
            if abs(gap) <= .001:
                break
        else:
            raise ValueError("Integrated Gradients did not add up to the score for this network; use SHAP instead")
    finally:
        for module, mode in modes:
            module.training = mode
    values = {name: float(effect[owner == j].sum()) for j, name in enumerate(bg.columns)}
    return Attribution("integrated_gradients", target, values, prediction, baseline,
                       metadata={"scale": "probability", "background_rows": len(bg), "background_given": given,
                                 "steps": steps, "additivity_residual": gap, "library": "captum"})
