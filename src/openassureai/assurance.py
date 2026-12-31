"""Evidence-oriented explanation assurance for tabular probabilistic classifiers.

Scores are diagnostic measurements, not probabilities that an explanation is correct.
No causal or universal reliability guarantees are implied.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any, Callable
import math
import numpy as np
import pandas as pd
from .core import Attribution, frame, score
from .tables import align, category_columns, check_numbers, is_missing, set_column


@dataclass(frozen=True)
class Metric:
    """One measurement. ``status`` is ``"measured"``, ``"unavailable"`` or ``"not_applicable"``."""

    name: str
    value: float | None
    status: str
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.status not in {"measured", "unavailable", "not_applicable"}:
            raise ValueError("Unknown metric status")
        if self.value is not None and not math.isfinite(float(self.value)):
            raise ValueError("Metric value must be finite")


@dataclass(frozen=True)
class AssuranceReport:
    """The measurements for one explanation, with any warnings. There is no overall score."""

    target: Any
    method: str
    metrics: dict[str, Metric]
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The report as a dictionary."""
        return asdict(self)


def _matched_observation(observation, names):
    x = frame(observation)
    if len(x) != 1 or list(x.columns) != list(names):
        raise ValueError("Expected exactly one observation with attribution feature order")
    check_numbers(x, category_columns(x))
    return x


def _validated_attribution(attribution: Attribution):
    if not attribution.values:
        raise ValueError("Attribution must contain at least one feature")
    vals = np.asarray(list(attribution.values.values()), dtype=float)
    if not np.isfinite(vals).all() or not np.isfinite(attribution.prediction):
        raise ValueError("Attribution contains nonfinite values")
    return vals


def completeness(attribution: Attribution, *, tolerance=1e-3) -> Metric:
    """How far the reasons are from adding up to the score. Does not apply to LIME.

    LIME's local surrogate weights are not assumed additive to the original model.
    """
    _validated_attribution(attribution)
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance must be nonnegative and finite")
    if attribution.method.lower() not in {"shap", "integrated_gradients", "exact_shapley"}:
        return Metric("completeness", None, "not_applicable", {"reason": "method has no declared additivity contract"})
    if attribution.baseline is None or not np.isfinite(attribution.baseline):
        return Metric("completeness", None, "unavailable", {"reason": "baseline unavailable"})
    reconstructed = math.fsum([attribution.baseline,*attribution.values.values()])
    residual = abs(float(attribution.prediction) - reconstructed)
    return Metric("completeness", residual, "measured", {"tolerance": tolerance, "within_tolerance": bool(residual <= tolerance), "reconstructed_output": reconstructed, "units": "target output"})


def surrogate_fidelity(attribution: Attribution) -> Metric:
    """How well LIME's copy fits the model, as LIME reports it."""
    _validated_attribution(attribution)
    if attribution.fidelity is None:
        return Metric("surrogate_fidelity", None, "not_applicable", {"reason": "no surrogate score provided"})
    if not math.isfinite(float(attribution.fidelity)):
        raise ValueError("Surrogate fidelity must be finite")
    return Metric("surrogate_fidelity", float(attribution.fidelity), "measured", {"meaning": "explainer-reported local surrogate fit; not model faithfulness"})


def deletion_faithfulness(adapter, observation, attribution: Attribution, reference, *, steps=None) -> Metric:
    """How much the chance falls, on average, as the strongest reasons are replaced by reference values.

    The reference is a single explicitly selected baseline. This is a diagnostic
    perturbation score, not causal faithfulness. Correlated/off-manifold changes
    can bias the result. Negative values mean output increased under deletion.
    """
    vals = _validated_attribution(attribution)
    names = list(attribution.values)
    x = _matched_observation(observation, names)
    ref, = align(x, _matched_observation(reference, names))
    n = len(names)
    if steps is None:
        steps = n
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= n:
        raise ValueError("steps must be an integer between 1 and feature count")
    base = float(score(adapter, x, attribution.target)[0])
    ranking = np.argsort(-np.abs(vals), kind="stable")
    modified = x.copy()
    deltas = []
    for idx in ranking[:steps]:
        name = names[int(idx)]
        set_column(modified, name, ref[name].iloc[0])
        deltas.append(base - float(score(adapter, modified, attribution.target)[0]))
    return Metric("deletion_faithfulness", float(np.mean(deltas)), "measured", {"steps": steps, "trajectory": [float(z) for z in deltas], "reference": "user-supplied observation", "units": "target probability", "higher_is_not_always_better": True})


def stability(adapter, observation, attribution: Attribution, explain: Callable[[pd.DataFrame], Attribution], *, repeats=5, relative_noise=0.01, seed=42, mutable=None) -> Metric:
    """How alike the reasons stay after small changes to the numbers. 1 means they point the same way.

    If the prediction changes materially, this is not a pure explanation-stability
    measure; prediction shifts are returned for inspection. Only mutable numeric
    features are perturbed; words and missing values stay as they are. A zero-vector comparison returns 1 only when both
    vectors are zero; otherwise 0.
    """
    original = _validated_attribution(attribution)
    names = list(attribution.values)
    x = _matched_observation(observation, names)
    if not isinstance(repeats, int) or isinstance(repeats, bool) or not 2 <= repeats <= 100:
        raise ValueError("repeats must be between 2 and 100")
    if not np.isfinite(relative_noise) or not 0 < relative_noise <= 0.5:
        raise ValueError("relative_noise must be in (0, 0.5]")
    selected = list(names if mutable is None else mutable)
    if len(set(selected)) != len(selected) or not selected or any(name not in names for name in selected):
        raise ValueError("mutable must contain unique existing features")
    words = category_columns(x)
    fixed = [name for name in names if name in words or is_missing(x[name].iloc[0])]
    if mutable is not None and any(name in fixed for name in selected):
        raise ValueError("Only numeric features that are present can be perturbed")
    selected = [name for name in selected if name not in fixed]
    if not selected:
        return Metric("stability", None, "not_applicable", {"reason": "no numeric feature to perturb"})
    rng = np.random.default_rng(seed)
    similarities, shifts = [], []
    orig_p = float(score(adapter, x, attribution.target)[0])
    for _ in range(repeats):
        perturbed = x.copy()
        for name in selected:
            value = float(x[name].iloc[0])
            perturbed[name] = value + rng.normal(0, relative_noise * max(abs(value), 1.0))
        result = explain(perturbed.copy())
        if result.target != attribution.target or list(result.values) != names:
            raise ValueError("Perturbation explainer returned mismatched target or feature schema")
        other = _validated_attribution(result)
        # Cosine similarity is scale invariant. Normalize before squaring.
        left=original/(np.max(np.abs(original)) or 1.)
        other=other/(np.max(np.abs(other)) or 1.)
        denom = float(np.linalg.norm(left) * np.linalg.norm(other))
        similarity = float(np.dot(left, other) / denom) if denom else (1.0 if np.linalg.norm(left) == np.linalg.norm(other) == 0 else 0.0)
        similarities.append(float(np.clip(similarity, -1.0, 1.0)))
        shifts.append(abs(float(score(adapter, perturbed, attribution.target)[0]) - orig_p))
    return Metric("stability", float(np.mean(similarities)), "measured", {"cosine_similarities": similarities, "mean_prediction_shift": float(np.mean(shifts)), "max_prediction_shift": float(max(shifts)), "repeats": repeats, "relative_noise": relative_noise, "mutable": selected, "seed": seed})


def reproducibility(observation, attribution: Attribution, explain: Callable[[pd.DataFrame], Attribution], *, repeats=3, atol=1e-6) -> Metric:
    """The largest difference in any reason when the same request is repeated."""
    original = _validated_attribution(attribution)
    x = _matched_observation(observation, list(attribution.values))
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 2 <= repeats <= 100:
        raise ValueError("repeats must be between 2 and 100")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    errors = []
    for _ in range(repeats):
        result = explain(x.copy())
        if result.target != attribution.target or list(result.values) != list(attribution.values):
            raise ValueError("Repetition returned mismatched target or feature schema")
        other = _validated_attribution(result)
        errors.append(float(np.max(np.abs(original - other))))
    maximum = max(errors)
    return Metric("reproducibility", maximum, "measured", {"within_tolerance": bool(maximum <= atol), "tolerance": atol, "repeats": repeats, "units": "attribution units"})


def assess(adapter, observation, attribution: Attribution, *, reference=None, explain=None, perturbations=5, seed=42, mutable=None) -> AssuranceReport:
    """Measure one explanation. What cannot be measured is marked, and there is no overall score.

    No arbitrary composite trust score is calculated. Callers should choose
    application-specific thresholds and review requirements.
    """
    names = list(attribution.values)
    x = _matched_observation(observation, names)
    _validated_attribution(attribution)
    prediction = float(score(adapter, x, attribution.target)[0])
    if abs(prediction - attribution.prediction) > 1e-5:
        raise ValueError("Attribution prediction does not match adapter output")
    metrics = {"completeness": completeness(attribution), "surrogate_fidelity": surrogate_fidelity(attribution)}
    metrics["deletion_faithfulness"] = (deletion_faithfulness(adapter, x, attribution, reference) if reference is not None else Metric("deletion_faithfulness", None, "unavailable", {"reason": "reference observation not supplied"}))
    metrics["stability"] = (stability(adapter, x, attribution, explain, repeats=perturbations, seed=seed, mutable=mutable) if explain is not None else Metric("stability", None, "unavailable", {"reason": "re-explanation callable not supplied"}))
    metrics["reproducibility"] = (reproducibility(x, attribution, explain) if explain is not None else Metric("reproducibility", None, "unavailable", {"reason": "re-explanation callable not supplied"}))
    warnings = ("Scores are diagnostics, not guarantees of correctness, causality or suitability for automated decisions.", "Deletion can create unrealistic feature combinations; perturbations may change the prediction.")
    return AssuranceReport(attribution.target, attribution.method, metrics, warnings, {"feature_names": names, "prediction": prediction, "seed": seed})
