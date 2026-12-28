"""Token and span occlusion for fixed-length sequence-level prediction."""
from __future__ import annotations
import numpy as np
from .structured import (OutputSpec, ExplanationBudget, ComponentEffect, StructuredExplanation,
                         _integer, _batches, _score_delta, _checked_scorer)


def _tokens(token_ids):
    ids = np.asarray(token_ids)
    if ids.ndim != 1 or not 0 < len(ids) <= 16384 or ids.dtype.kind not in "iu":
        raise ValueError("token_ids must be a nonempty integer vector of at most 16384 IDs")
    if np.any(ids < 0) or np.any(ids > np.iinfo(np.int64).max):
        raise ValueError("Token IDs must be nonnegative int64 values")
    return np.array(ids, dtype=np.int64, copy=True)


def explain_text(predict, token_ids, *, target, reference_token_id, attention_mask=None,
                 labels=None, protected_positions=(), spans=None, mask_attention=False,
                 outputs=OutputSpec(), budget=ExplanationBudget()):
    """Measure score deltas on replacing active tokens or non-overlapping spans.

    predict(ids, attention_mask) must return (batch, outputs). Keep special
    tokens in protected_positions; padding is excluded automatically. The
    reference ID must be valid for the caller's tokenizer/model.
    """
    if not callable(predict):
        raise TypeError("predict must be callable")
    ids = _tokens(token_ids)
    reference_token_id = _integer(reference_token_id, "reference_token_id", 0, np.iinfo(np.int64).max)
    if type(mask_attention) is not bool:
        raise ValueError("mask_attention must be boolean")
    mask = np.ones(len(ids), dtype=np.int64) if attention_mask is None else np.asarray(attention_mask)
    if mask.shape != ids.shape or mask.dtype.kind not in "biu" or not np.isin(mask, (0, 1)).all():
        raise ValueError("attention_mask must be a matching binary vector")
    mask = np.array(mask, dtype=np.int64, copy=True)
    labels = tuple(map(str, ids)) if labels is None else tuple(labels)
    if len(labels) != len(ids) or any(not isinstance(s, str) for s in labels):
        raise ValueError("Provide one string label per token")
    protected = {_integer(i, "protected position", 0, len(ids)-1) for i in protected_positions}
    eligible = set(np.flatnonzero(mask)) - protected
    if spans is None:
        groups = [(int(i), int(i)+1) for i in sorted(eligible)]
    else:
        groups, used = [], set()
        for start, stop in spans:
            start = _integer(start, "span start", 0, len(ids)-1)
            stop = _integer(stop, "span stop", start+1, len(ids))
            positions = set(range(start, stop))
            if not positions <= eligible or positions & used:
                raise ValueError("Spans cannot overlap or include padding/protected positions")
            used |= positions
            groups.append((start, stop))
            if len(groups) > budget.max_components:
                raise ValueError("Span count exceeds explanation budget")
    if mask_attention and any(not (mask.sum() - (stop-start)) for start, stop in groups):
        raise ValueError("Perturbation would mask every active token")
    size = budget.check(len(groups), ids.nbytes + mask.nbytes)
    select = _checked_scorer(outputs, target)
    original = float(select(predict(ids[None].copy(), mask[None].copy()), 1)[0])
    components = []
    for group in _batches(groups, size):
        batch_ids = np.tile(ids, (len(group), 1))
        batch_masks = np.tile(mask, (len(group), 1))
        for i, (start, stop) in enumerate(group):
            batch_ids[i, start:stop] = reference_token_id
            if mask_attention:
                batch_masks[i, start:stop] = 0
        scores = select(predict(batch_ids, batch_masks), len(group))
        for (start, stop), perturbed in zip(group, scores):
            components.append(ComponentEffect(f"tokens:{start}:{stop}", " ".join(labels[start:stop]),
                              "token" if stop-start == 1 else "span", float(perturbed),
                              _score_delta(original, perturbed), (start, stop)))
    return StructuredExplanation("text", "token_occlusion", _target(target), outputs.scale, original,
                                 tuple(components), {"token_id": reference_token_id, "mask_attention": mask_attention},
                                 {"sequence_length": len(ids), "active_tokens": int(mask.sum()),
                                  "protected_positions": sorted(protected), "model_rows": len(groups)+1})


def _target(value):
    return int(value) if isinstance(value, np.integer) else value
