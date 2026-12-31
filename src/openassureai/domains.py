"""Opt-in, domain-aware interpretation with evidence-preserving language.

Plugins annotate mathematical explanations; they never change attribution values,
claim causality, or decide whether a prediction is correct.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Mapping, Protocol, Any
import math
from .core import Attribution


@dataclass(frozen=True)
class FeatureSemantics:
    """How to describe one column: its label, unit, and whether it can change."""

    label: str
    description: str = ""
    unit: str | None = None
    mutable: bool | None = None
    caution: str | None = None

    def __post_init__(self):
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Feature label must be nonempty")


@dataclass(frozen=True)
class Interpretation:
    """An explanation in the words of one domain, made by :func:`interpret`."""

    domain: str
    audience: str
    target: str
    method: str
    prediction: float
    statements: tuple[str, ...]
    warnings: tuple[str, ...]
    feature_details: tuple[dict[str, Any], ...]
    provenance: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The interpretation as a dictionary."""
        return {"domain": self.domain, "audience": self.audience, "target": self.target,
                "method": self.method, "prediction": self.prediction,
                "statements": list(self.statements), "warnings": list(self.warnings),
                "feature_details": [dict(x) for x in self.feature_details],
                "provenance": dict(self.provenance)}


class DomainPlugin(Protocol):
    """What a domain must provide: a name, column descriptions, target labels and cautions."""

    name: str
    features: Mapping[str, FeatureSemantics]
    target_labels: Mapping[str, str]
    cautions: tuple[str, ...]


@dataclass(frozen=True)
class ConfigurableDomain:
    """A domain you describe yourself, for use with :func:`interpret`."""

    name: str
    features: Mapping[str, FeatureSemantics] = field(default_factory=dict)
    target_labels: Mapping[str, str] = field(default_factory=dict)
    cautions: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Domain name must be nonempty")
        if any(not isinstance(v, FeatureSemantics) for v in self.features.values()):
            raise TypeError("features must map names to FeatureSemantics")


class DomainRegistry:
    """A list of domains you can look up by name. Nothing is added on its own."""
    def __init__(self):
        self._plugins: dict[str, DomainPlugin] = {}

    def register(self, plugin: DomainPlugin, *, replace: bool = False) -> None:
        """Add a domain. ``replace=True`` allows a name that is already used."""
        key = plugin.name.strip().lower()
        if not key:
            raise ValueError("Plugin name cannot be blank")
        if key in self._plugins and not replace:
            raise ValueError(f"Domain already registered: {key}")
        self._plugins[key] = plugin

    def get(self, name: str) -> DomainPlugin:
        """The domain with this name."""
        try:
            return self._plugins[name.strip().lower()]
        except KeyError as exc:
            raise KeyError(f"Unknown domain: {name}") from exc

    def available(self) -> tuple[str, ...]:
        """The names of all the domains, in order."""
        return tuple(sorted(self._plugins))


def fraud_domain() -> ConfigurableDomain:
    """The built-in wording for fraud models."""
    return ConfigurableDomain("fraud", features={
        "amount": FeatureSemantics("Transaction amount", "Observed transaction value", "currency", True),
        "balance_change": FeatureSemantics("Balance change", "Observed account balance difference", "currency", False),
        "transaction_count": FeatureSemantics("Transaction frequency", "Observed number of transactions", "count", False),
        "account_age": FeatureSemantics("Account age", "Elapsed time since account creation", "days", False),
    }, target_labels={"fraud": "suspected fraud", "1": "positive model class"},
    cautions=("A suspicious prediction does not establish that fraud occurred.",
              "Do not treat feature attributions as evidence of intent or wrongdoing."))


def insurance_domain() -> ConfigurableDomain:
    """The built-in wording for insurance models."""
    return ConfigurableDomain("insurance", features={
        "mileage": FeatureSemantics("Annual mileage", "Recorded or estimated annual driving distance", "miles/year", True),
        "safety": FeatureSemantics("Safety score", "Model input representing safety-related characteristics", None, True),
        "claims": FeatureSemantics("Previous claims", "Historical claims count", "count", False,
                                   "Past claims are historical facts and cannot be changed retroactively."),
        "vehicle_age": FeatureSemantics("Vehicle age", "Elapsed vehicle age", "years", False),
    }, target_labels={"high": "high-risk classification", "1": "positive model class"},
    cautions=("A model risk estimate is not a verified future outcome.",
              "Attributions are not causal evidence or underwriting justification by themselves."))


def interpret(attribution: Attribution, plugin: DomainPlugin, *, audience: str = "analyst",
              top_k: int = 5, model_version: str | None = None) -> Interpretation:
    """Describe an attribution in the words of a domain. The numbers are not changed."""
    if audience not in ("analyst", "developer", "customer", "auditor"):
        raise ValueError("Unsupported audience")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 100:
        raise ValueError("top_k must be an integer between 1 and 100")
    if not math.isfinite(float(attribution.prediction)) or not 0 <= float(attribution.prediction) <= 1:
        raise ValueError("Prediction must be a finite probability")
    if len(attribution.values) > 1000:
        raise ValueError("Too many attribution features")
    target = str(attribution.target)
    target_name = plugin.target_labels.get(target, target)
    warnings = list(plugin.cautions)
    details = []
    statements = [f"The model assigned {float(attribution.prediction):.1%} probability to '{target_name}'."]
    if any(not math.isfinite(float(v)) for v in attribution.values.values()):
        raise ValueError("Attributions must be finite")
    total = sum(abs(float(v)) for v in attribution.values.values())
    for key, raw in sorted(attribution.values.items(), key=lambda item: -abs(float(item[1])))[:top_k]:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("Attributions must be finite")
        name = str(key)
        semantics = plugin.features.get(name, FeatureSemantics(name))
        direction = "increased" if value > 0 else "decreased" if value < 0 else "did not change"
        share = 100 * abs(value) / total if total else 0.0
        details.append({"feature": name, "label": semantics.label, "contribution": value,
                        "magnitude_share_pct": share, "direction": direction,
                        "unit": semantics.unit, "mutable": semantics.mutable,
                        "description": semantics.description})
        statements.append(f"{semantics.label}: {direction} the explained model output "
                          f"(signed contribution {value:+.4f}; {share:.1f}% of total absolute attribution).")
        if semantics.caution:
            warnings.append(f"{semantics.label}: {semantics.caution}")
    if attribution.method == "lime":
        warnings.append("LIME weights describe a local surrogate; they are not necessarily additive model probability contributions.")
    if attribution.baseline is None:
        warnings.append("No reference baseline was supplied; contributions cannot be interpreted relative to a stated baseline.")
    else:
        statements.append(f"Reference baseline for this explanation: {float(attribution.baseline):.4f}.")
    warnings.append("Explanation describes model behaviour, not causation, factual truth, or a recommended intervention.")
    return Interpretation(plugin.name, audience, target, attribution.method, float(attribution.prediction),
                          tuple(statements), tuple(dict.fromkeys(warnings)), tuple(details),
                          {"method": attribution.method, "model_version": model_version or "not supplied"})
