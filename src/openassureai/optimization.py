"""Multi-objective, bounded counterfactual search for tabular classifiers.

All candidates are revalidated and rescored. No causal or global optimality claims.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import math
import numpy as np
import pandas as pd

from .core import frame, score
from .counterfactual import DomainConstraints
from .tables import align, is_missing, plain, same


@dataclass(frozen=True)
class Alternative:
    """One set of changed values, with its new chance and what the change costs."""

    values: dict[str, Any]
    target_score: float
    edit_cost: float
    changed_features: int
    distance: float
    diversity: float = 0.0

    def to_dict(self):
        """The alternative as a dictionary."""
        return {"values": {k: plain(v) for k, v in self.values.items()}, "target_score": self.target_score,
                "edit_cost": self.edit_cost, "changed_features": self.changed_features,
                "distance": self.distance, "diversity": self.diversity}


@dataclass
class OptimizationResult:
    """The result of :func:`optimize_counterfactuals`: the alternatives found, and how the search went."""

    status: str
    original: dict[str, Any]
    original_score: float
    alternatives: list[Alternative]
    attempts: int
    evaluated: int
    rejected: dict[str, int]
    target_direction: str
    threshold: float
    seed: int
    message: str

    def to_dict(self):
        """The result as a dictionary."""
        return {"status": self.status, "original": {k: plain(v) for k, v in self.original.items()},
                "original_score": self.original_score,
                "alternatives": [a.to_dict() for a in self.alternatives],
                "attempts": self.attempts, "evaluated": self.evaluated,
                "rejected": self.rejected, "target_direction": self.target_direction,
                "threshold": self.threshold, "seed": self.seed, "message": self.message}


def _equal(a, b):
    return same(a, b)


def _validate_configuration(original, constraints, fields, max_attempts, n_alternatives, threshold, direction, diversity_weight):
    if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or not 1 <= max_attempts <= 100000:
        raise ValueError("max_attempts must be an integer between 1 and 100000")
    if not isinstance(n_alternatives, int) or isinstance(n_alternatives, bool) or not 1 <= n_alternatives <= 100:
        raise ValueError("n_alternatives must be an integer between 1 and 100")
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1")
    if direction not in ("increase", "decrease", "flip"):
        raise ValueError("direction must be increase, decrease or flip")
    if not np.isfinite(diversity_weight) or not 0 <= diversity_weight <= 1:
        raise ValueError("diversity_weight must be between 0 and 1")
    if len(fields) != len(set(fields)) or any(k not in original for k in fields):
        raise ValueError("mutable features must be unique and present")
    declared = set(constraints.bounds) | set(constraints.categorical) | set(constraints.integer) | set(constraints.immutable) | set(constraints.costs)
    if not declared.issubset(original):
        raise ValueError("constraints refer to unknown features")
    if any(k not in constraints.bounds and k not in constraints.categorical for k in fields):
        raise ValueError("each mutable feature requires bounds or categorical choices")
    for key, bounds in constraints.bounds.items():
        if len(bounds) != 2 or not all(isinstance(v, (int, float, np.number)) and np.isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
            raise ValueError(f"invalid bounds for {key}")
        if key in constraints.integer and math.ceil(bounds[0]) > math.floor(bounds[1]):
            raise ValueError(f"empty integer domain for {key}")
    if any(not len(v) for v in constraints.categorical.values()):
        raise ValueError("categorical choices cannot be empty")
    if any(not isinstance(v, (int, float, np.number)) or not np.isfinite(v) or v <= 0 for v in constraints.costs.values()):
        raise ValueError("costs must be positive and finite")
    if not constraints.validate(original, original):
        raise ValueError("original observation violates domain constraints")


def _distance(a, b, fields, constraints):
    total = 0.0
    for key in fields:
        if key in constraints.categorical or is_missing(a[key]) or is_missing(b[key]):
            d = float(not _equal(a[key], b[key]))
        else:
            low, high = constraints.bounds[key]
            scale = max(float(high - low), 1e-12)
            d = abs(float(a[key]) - float(b[key])) / scale
        total += constraints.costs.get(key, 1.0) * d
    return float(total)


def _candidate(rng, original, fields, constraints, reference=None):
    item = dict(original if reference is None else reference)
    # Sparse edits increase the probability of actionable solutions.
    selected = rng.choice(len(fields), size=int(rng.integers(1, len(fields) + 1)), replace=False)
    for index in selected:
        key = fields[int(index)]
        if key in constraints.categorical:
            values = constraints.categorical[key]
            value = values[int(rng.integers(0, len(values)))]
            item[key] = value.item() if isinstance(value, np.generic) else value
        else:
            low, high = constraints.bounds[key]
            if key in constraints.integer:
                item[key] = int(rng.integers(math.ceil(low), math.floor(high) + 1))
            else:
                item[key] = float(rng.uniform(low, high))
    return item


def optimize_counterfactuals(adapter, observation, target, constraints: DomainConstraints, *,
                             direction="flip", threshold=0.5, n_alternatives=3,
                             max_attempts=2000, seed=42, mutable=None,
                             diversity_weight=0.35, refinement_fraction=0.3):
    """Search for several changes that would give another result, within your rules.

    ``increase`` means score >= threshold, ``decrease`` means score < threshold;
    ``flip`` selects the opposite side of the original prediction. The results
    are model-conditional hypotheses, not guaranteed optima or interventions.
    """
    x = frame(observation)
    if len(x) != 1 or not x.columns.is_unique:
        raise ValueError("exactly one observation with unique feature names required")
    original = x.to_dict(orient="records")[0]
    fields = list(mutable) if mutable is not None else sorted(set(constraints.bounds) | set(constraints.categorical))
    _validate_configuration(original, constraints, fields, max_attempts, n_alternatives, threshold, direction, diversity_weight)
    if not isinstance(refinement_fraction, (float, int)) or not np.isfinite(refinement_fraction) or not 0 <= refinement_fraction <= 1:
        raise ValueError("refinement_fraction must be between 0 and 1")
    fields = [f for f in fields if f not in constraints.immutable]
    base_score = float(score(adapter, x, target)[0])
    if not np.isfinite(base_score):
        raise ValueError("model produced a non-finite score")
    effective_direction = ("decrease" if base_score >= threshold else "increase") if direction == "flip" else direction
    if (effective_direction == "increase" and base_score >= threshold) or (effective_direction == "decrease" and base_score < threshold):
        raise ValueError("original observation already satisfies requested target direction")
    rng = np.random.default_rng(seed)
    seen = set()
    pool = []
    rejected = {"constraints": 0, "model": 0, "target": 0, "duplicate": 0}
    evaluated = 0
    for i in range(max_attempts):
        if not fields:
            break
        parent = None
        if pool and rng.random() < refinement_fraction:
            parent = pool[int(rng.integers(0, min(len(pool), 15)))][0]
        candidate = _candidate(rng, original, fields, constraints, parent)
        if constraints.derive is not None:
            candidate = constraints.derive(candidate.copy())
        if not isinstance(candidate, dict) or set(candidate) != set(original):
            rejected["constraints"] += 1
            continue
        try:
            valid = constraints.validate(candidate, original)
        except (TypeError, ValueError, KeyError, OverflowError):
            valid = False
        if not valid:
            rejected["constraints"] += 1
            continue
        key = tuple(repr(candidate[f]) for f in x.columns)
        if key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(key)
        try:
            value = float(score(adapter, *align(x, pd.DataFrame.from_records([candidate],columns=x.columns)), target)[0])
            if not np.isfinite(value):
                raise ValueError("non-finite prediction")
        except (ValueError, TypeError, OverflowError, KeyError):
            rejected["model"] += 1
            continue
        evaluated += 1
        meets = value >= threshold if effective_direction == "increase" else value < threshold
        if not meets:
            rejected["target"] += 1
            continue
        dist = _distance(candidate, original, fields, constraints)
        changed = sum(not _equal(candidate[k], original[k]) for k in original)
        pool.append((candidate, value, dist, changed))
        pool.sort(key=lambda z: (z[2], z[3], tuple(repr(z[0][k]) for k in x.columns)))
        if len(pool) > 300:
            pool = pool[:300]
    chosen = []
    remaining = list(pool)
    while remaining and len(chosen) < n_alternatives:
        # Greedy cost-diversity selection; normalise cost to comparable scale.
        max_cost = max(z[2] for z in remaining) or 1.0
        def rank(item, max_cost=max_cost):
            diversity = min((_distance(item[0], c[0], fields, constraints) for c in chosen), default=0.0)
            return ((1 - diversity_weight) * item[2] / max_cost - diversity_weight * diversity / max_cost,
                    item[2], item[3])
        selected = min(remaining, key=rank)
        remaining.remove(selected)
        chosen.append(selected)
    alternatives = []
    for idx, (candidate, value, dist, changed) in enumerate(chosen):
        diversity = min((_distance(candidate, prev[0], fields, constraints) for j, prev in enumerate(chosen) if j != idx), default=0.0)
        alternatives.append(Alternative(candidate, value, dist, changed, dist, diversity))
    return OptimizationResult("found" if alternatives else "not_found", original, base_score,
                              alternatives, max_attempts if fields else 0, evaluated, rejected,
                              effective_direction, threshold, seed,
                              "Verified model-conditional alternatives; no global optimality, causality or real-world actionability guarantee." if alternatives else
                              "No verified alternative found within the configured search budget.")
