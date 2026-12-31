"""Shared, non-additive sensitivity contracts for structured model inputs."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
from typing import Callable
import numpy as np


def _integer(value, name, minimum, maximum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return value


@dataclass(frozen=True)
class OutputSpec:
    """What a model's scores are: ``"probability"``, ``"logit"`` or ``"native"``. ``names`` labels them in order."""
    scale: str = "native"
    names: tuple[str | int, ...] | None = None

    def __post_init__(self):
        if self.scale not in ("native", "logit", "probability"):
            raise ValueError("scale must be native, logit or probability")
        if self.names is not None:
            if isinstance(self.names, (str, bytes)):
                raise ValueError("names must be a sequence of output labels")
            names = tuple(self.names)
            if not names or any(type(x) not in (str, int) for x in names) or len(set(names)) != len(names):
                raise ValueError("Output labels must be unique strings or integers")
            object.__setattr__(self, "names", names)

    def index(self, target, width):
        if isinstance(target, np.integer):
            target = int(target)
        if type(target) not in (int, str):
            raise ValueError("An explicit output name or index is required")
        if self.names is not None:
            if len(self.names) != width or target not in self.names:
                raise ValueError("Output label mismatch or unknown target")
            return self.names.index(target)
        if type(target) is not int or not 0 <= target < width:
            raise ValueError("Target index out of range")
        return target

    def select(self, result, rows, target):
        raw = np.asarray(result)
        if raw.dtype.kind not in "fiu":
            raise ValueError("Model outputs must be real numeric values")
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(raw, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != rows or not values.shape[1]:
            raise ValueError("Model must return (batch, outputs)")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite model output")
        if self.scale == "probability":
            if np.any(values < 0) or np.any(values > 1) or not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0):
                raise ValueError("Expected normalized probabilities")
        return values[:, self.index(target, values.shape[1])]

def _checked_scorer(outputs, target):
    width = None
    def select(result, rows):
        nonlocal width
        scores = outputs.select(result, rows, target)
        current_width = np.asarray(result).shape[1]
        if width is not None and current_width != width:
            raise ValueError("Model output width changed during explanation")
        width = current_width
        return scores
    return select


@dataclass(frozen=True)
class ExplanationBudget:
    """Limits on how many parts are changed, and how much is sent to the model at once."""
    max_components: int = 256
    batch_size: int = 16
    max_batch_bytes: int = 32 * 1024**2

    def __post_init__(self):
        _integer(self.max_components, "max_components", 1, 4096)
        _integer(self.batch_size, "batch_size", 1, 128)
        _integer(self.max_batch_bytes, "max_batch_bytes", 1, 256 * 1024**2)

    def check(self, count, sample_bytes=1):
        if not 0 < count <= self.max_components:
            raise ValueError("Component count outside explanation budget")
        if sample_bytes > self.max_batch_bytes:
            raise ValueError("One input exceeds byte budget")
        return min(self.batch_size, self.max_batch_bytes // max(1, sample_bytes))


@dataclass(frozen=True)
class ComponentEffect:
    """What happened to the score when one part of a text, image or graph was changed."""

    key: str
    label: str
    kind: str
    perturbed_score: float
    delta: float
    coordinates: tuple[int, ...] = ()

    def __post_init__(self):
        if not math.isfinite(self.delta) or not math.isfinite(self.perturbed_score):
            raise ValueError("Nonfinite perturbation effect")


@dataclass(frozen=True)
class StructuredExplanation:
    """The effect of each part of one text, image or graph. The effects need not add up to the score."""

    modality: str
    method: str
    target: str | int
    output_scale: str
    prediction: float
    components: tuple[ComponentEffect, ...]
    reference: dict
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not math.isfinite(self.prediction):
            raise ValueError("Nonfinite prediction")
        if not self.components or len({x.key for x in self.components}) != len(self.components):
            raise ValueError("Explanation requires unique components")

    def summary(self):
        """The parts, the strongest effect first."""
        return sorted(self.components, key=lambda c: -abs(c.delta))

    def narrative(self, top_k=3):
        """The strongest effects in words."""
        top_k = _integer(top_k, "top_k", 1, 4096)
        parts = []
        for c in self.summary()[:top_k]:
            effect = "decreased" if c.delta > 0 else "increased" if c.delta < 0 else "did not change"
            parts.append(f"Perturbing {c.label} {effect} the selected output (original minus perturbed: {c.delta:+.5g}).")
        return (f"Target {self.target!r}: {self.prediction:.6g} ({self.output_scale}). "
                + " ".join(parts)
                + " Effects depend on the chosen intervention. They are not additive contributions or causal effects.")

    def to_dict(self):
        """The explanation as a dictionary."""
        return {"schema_version": "1.0", **asdict(self), "components": [asdict(c) for c in self.components],
                "effect_definition": "original_score_minus_perturbed_score", "additive": False,
                "narrative": self.narrative()}


def _score_delta(original, perturbed):
    delta = float(original) - float(perturbed)
    if not math.isfinite(delta):
        raise ValueError("Perturbation delta exceeds finite numeric range")
    return delta


def _batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def aggregate_structured(explanations, *, group_by: Callable[[ComponentEffect], str]):
    """Average the effects over many texts, images or graphs, by a label you choose.

    Grouping must be supplied by the caller (e.g. a token type, spatial grid cell,
    or node role). Missing groups are excluded, not treated as zero.
    """
    if not callable(group_by):
        raise TypeError("group_by must be callable")
    exemplar = None
    totals = {}
    count = 0
    for explanation in explanations:
        if not isinstance(explanation, StructuredExplanation):
            raise TypeError("Expected StructuredExplanation objects")
        signature = (explanation.modality, explanation.method, explanation.target,
                     explanation.output_scale, explanation.reference)
        if exemplar is None:
            exemplar = signature
        if signature != exemplar:
            raise ValueError("Cohort must use the same method, target, scale and reference policy")
        count += 1
        if count > 10000:
            raise ValueError("Cohort budget exceeded")
        local = {}
        for c in explanation.components:
            key = group_by(c)
            if not isinstance(key, str) or not key:
                raise ValueError("Group key must be a nonempty string")
            local.setdefault(key, []).append(c.delta)
        for key, values in local.items():
            n = len(values)
            signed = math.fsum(v / n for v in values)
            absolute = math.fsum(abs(v) / n for v in values)
            totals.setdefault(key, []).append((signed, absolute, n))
    if not count:
        raise ValueError("Empty cohort")
    groups = []
    for key, values in totals.items():
        n = len(values)
        groups.append({"group": key, "samples_observed": n, "component_count": sum(v[2] for v in values),
                       "coverage": n / count, "mean_signed_delta": math.fsum(v[0] / n for v in values),
                       "mean_absolute_delta": math.fsum(v[1] / n for v in values)})
    groups.sort(key=lambda x: (-x["mean_absolute_delta"], x["group"]))
    return {"schema_version": "1.0", "modality": exemplar[0], "method": exemplar[1],
            "target": exemplar[2], "output_scale": exemplar[3], "reference": exemplar[4],
            "samples": count, "groups": groups, "additive": False,
            "aggregation": "mean within sample, then mean across observed samples"}
