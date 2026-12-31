"""Bounded, domain-constrained, verified counterfactual search."""
from dataclasses import dataclass, field
from typing import Callable
import numpy as np
import pandas as pd
from .core import frame, score
from .tables import align, is_missing, same


@dataclass
class DomainConstraints:
    """Rules for a counterfactual search: allowed ranges and choices, columns that must not change, and costs."""

    bounds: dict = field(default_factory=dict)
    immutable: set = field(default_factory=set)
    categorical: dict = field(default_factory=dict)
    validators: tuple = ()
    derive: Callable | None = None
    integer: set = field(default_factory=set)
    costs: dict = field(default_factory=dict)

    def validate(self, candidate, original):
        """Whether a changed row obeys these rules."""
        for key in self.immutable:
            if not same(candidate[key], original[key]):
                return False
        # A value that was missing to begin with may stay missing.
        kept = {key for key in candidate if is_missing(candidate[key]) and is_missing(original[key])}
        for key, (low, high) in self.bounds.items():
            if key in kept:
                continue
            if not low <= candidate[key] <= high:
                return False
        for key, choices in self.categorical.items():
            if key not in kept and candidate[key] not in choices:
                return False
        for key in self.integer:
            if key in candidate and key not in kept and (not isinstance(candidate[key], (int, float, np.number)) or not np.isfinite(candidate[key]) or candidate[key] != int(candidate[key])):
                return False
        return all(bool(fn(dict(candidate), dict(original))) for fn in self.validators)


def _shift(new, old):
    """Relative size of a numeric change; filling in a missing number costs one unit."""
    if is_missing(new) or is_missing(old):
        return float(not same(new, old))
    return abs(float(new)-float(old)) / max(1, abs(float(old)))


@dataclass
class CounterfactualResult:
    """The result of :func:`search_counterfactual`. ``alternative`` is ``None`` if nothing was found."""

    status: str
    original: dict
    alternative: dict | None
    original_score: float
    alternative_score: float | None
    attempts: int
    message: str


def search_counterfactual(adapter, observation, target, constraints, desired_above=0.5, max_attempts=2000, seed=42, mutable=None):
    """Search for one change that moves the chance to ``desired_above`` or more, within the rules in ``constraints``."""
    x = frame(observation)
    if not 0 < desired_above < 1:
        raise ValueError("desired_above must be in (0, 1)")
    if type(max_attempts) is not int or not 1 <= max_attempts <= 100000:
        raise ValueError("Search budget must be an integer in [1, 100000]")
    if len(x) != 1:
        raise ValueError("Exactly one observation required")
    if not x.columns.is_unique:
        raise ValueError("Feature names must be unique")
    declared = set(constraints.bounds) | set(constraints.categorical) | set(constraints.integer) | set(constraints.immutable) | set(constraints.costs)
    if not declared.issubset(x.columns):
        raise ValueError("Constraint references an unknown feature")
    for key, pair in constraints.bounds.items():
        if len(pair) != 2 or not all(np.isfinite(v) for v in pair) or pair[0] > pair[1]:
            raise ValueError(f"Invalid bounds for {key}")
        if key in constraints.integer and np.ceil(pair[0]) > np.floor(pair[1]):
            raise ValueError(f"Integer bounds have no feasible value for {key}")
    for key, choices in constraints.categorical.items():
        if not choices:
            raise ValueError(f"Empty categorical domain for {key}")
    if any(not np.isfinite(v) or v <= 0 for v in constraints.costs.values()):
        raise ValueError("Edit costs must be finite and positive")
    original = x.to_dict(orient="records")[0]
    if not constraints.validate(original, original):
        raise ValueError("Original observation violates domain constraints")
    original_score = float(score(adapter, x, target)[0])
    initial_side = original_score >= desired_above
    rng = np.random.default_rng(seed)
    fields = list(mutable) if mutable is not None else sorted(set(constraints.bounds) | set(constraints.categorical))
    if len(fields) != len(set(fields)) or any(k not in original for k in fields):
        raise ValueError("Mutable fields must be unique and present in the observation")
    if any(k not in constraints.bounds and k not in constraints.categorical for k in fields):
        raise ValueError("Each mutable field needs bounds or categorical choices")
    fields = [k for k in fields if k not in constraints.immutable]
    if not fields:
        return CounterfactualResult("not_found",original,None,original_score,None,0,"No mutable fields")
    best = None
    best_dist = float("inf")
    for attempt in range(1, max_attempts+1):
        candidate = dict(original)
        for key in fields:
            if key in constraints.categorical:
                choice = constraints.categorical[key][int(rng.integers(len(constraints.categorical[key])))]
                candidate[key] = choice.item() if isinstance(choice, np.generic) else choice
            elif key in constraints.bounds:
                low, high = constraints.bounds[key]
                candidate[key] = int(rng.integers(int(np.ceil(low)), int(np.floor(high)) + 1)) if key in constraints.integer else float(rng.uniform(low, high))
        if constraints.derive:
            candidate = constraints.derive(candidate.copy())
        if not isinstance(candidate,dict) or set(candidate) != set(original) or not constraints.validate(candidate, original):
            continue
        try:
            value = float(score(adapter, *align(x, pd.DataFrame.from_records([candidate],columns=x.columns)), target)[0])
        except (ValueError, TypeError, OverflowError):
            continue
        if (value >= desired_above) == initial_side:
            continue
        distance = sum(constraints.costs.get(k, 1.0) * _shift(candidate[k], original[k]) for k in fields if k in constraints.bounds)
        distance += sum(constraints.costs.get(k, 1.0) * (not same(candidate[k], original[k])) for k in fields if k in constraints.categorical)
        if distance < best_dist:
            best_dist = distance
            best = (candidate, value)
    return CounterfactualResult("found" if best else "not_found", original, best[0] if best else None, original_score, best[1] if best else None, max_attempts, "Verified prediction-side change; not a causal recommendation." if best else "No verified feasible alternative within search budget.")
