"""Image patch occlusion with explicit spatial coordinates and reference pixels."""
from __future__ import annotations
import hashlib
import numpy as np
from .structured import (OutputSpec, ExplanationBudget, ComponentEffect, StructuredExplanation,
                         _integer, _batches, _score_delta, _checked_scorer)
from .text import _target


def _image(image, layout):
    x = np.asarray(image)
    if layout not in ("HWC", "CHW") or x.ndim != 3 or x.dtype.kind not in "fiu" or not all(x.shape):
        raise ValueError("Expected a nonempty numeric HWC or CHW image")
    if x.size > 16 * 1024**2:
        raise ValueError("Image exceeds element budget")
    with np.errstate(over="ignore", invalid="ignore"):
        x = np.array(x, dtype=np.float32, copy=True, order="C")
    if not np.isfinite(x).all():
        raise ValueError("Image must be finite in float32")
    return x


def explain_image(predict, image, *, target, patch_size=(16, 16), reference=0., layout="HWC",
                  outputs=OutputSpec(), budget=ExplanationBudget()):
    """Replace each disjoint rectangular patch, retaining the original shape.

    predict(images) receives a batched image array in the declared layout and
    returns (batch, outputs). Reference is scalar or exact image-shaped input.
    """
    if not callable(predict):
        raise TypeError("predict must be callable")
    x = _image(image, layout)
    height, width = x.shape[:2] if layout == "HWC" else x.shape[1:]
    ph, pw = patch_size
    ph = _integer(ph, "patch height", 1, max(height, 4096))
    pw = _integer(pw, "patch width", 1, max(width, 4096))
    count = ((height+ph-1)//ph)*((width+pw-1)//pw)
    size = budget.check(count, x.nbytes)
    ref = np.asarray(reference)
    if ref.dtype.kind not in "fiu" or ref.shape not in ((), x.shape):
        raise ValueError("Reference must be scalar or match image shape")
    with np.errstate(over="ignore", invalid="ignore"):
        ref = np.array(ref, dtype=np.float32, copy=True)
    if not np.isfinite(ref).all():
        raise ValueError("Reference must be finite")
    policy = ({"kind": "constant", "value": float(ref)} if ref.ndim == 0 else
              {"kind": "image", "sha256_float32_c_order": hashlib.sha256(ref.tobytes()).hexdigest(),
               "shape": list(ref.shape)})
    boxes = [(y, min(y+ph, height), z, min(z+pw, width))
             for y in range(0, height, ph) for z in range(0, width, pw)]
    select = _checked_scorer(outputs, target)
    original = float(select(predict(x[None].copy()), 1)[0])
    effects = []
    for group in _batches(boxes, size):
        batch = np.repeat(x[None], len(group), axis=0)
        for i, (y0,y1,x0,x1) in enumerate(group):
            idx = (slice(y0,y1), slice(x0,x1), slice(None)) if layout == "HWC" else (slice(None), slice(y0,y1), slice(x0,x1))
            batch[(i,)+idx] = ref if ref.ndim == 0 else ref[idx]
        scores = select(predict(batch), len(group))
        for (y0,y1,x0,x1), perturbed in zip(group, scores):
            effects.append(ComponentEffect(f"patch:{y0}:{x0}", f"patch ({y0}:{y1}, {x0}:{x1})",
                           "patch", float(perturbed), _score_delta(original, perturbed), (y0,y1,x0,x1)))
    return StructuredExplanation("image", "patch_occlusion", _target(target), outputs.scale, original,
                                 tuple(effects), policy, {"layout": layout, "image_shape": list(x.shape),
                                 "height": height, "width": width, "patch_size": [ph,pw], "model_rows": count+1})


def image_heatmap(explanation, *, max_pixels=4_194_304):
    """Expand patch deltas to a spatial map, without interpolation or rescaling."""
    if explanation.modality != "image" or explanation.method != "patch_occlusion":
        raise ValueError("Expected image patch explanation")
    max_pixels = _integer(max_pixels, "max_pixels", 1, 16*1024**2)
    h, w = explanation.metadata["height"], explanation.metadata["width"]
    if h*w > max_pixels:
        raise ValueError("Heatmap exceeds pixel budget")
    result = np.full((h,w), np.nan)
    for effect in explanation.components:
        y0,y1,x0,x1 = effect.coordinates
        if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w) or not np.isnan(result[y0:y1,x0:x1]).all():
            raise ValueError("Invalid or overlapping patch coordinates")
        result[y0:y1,x0:x1] = effect.delta
    if not np.isfinite(result).all():
        raise ValueError("Incomplete heatmap")
    return result
