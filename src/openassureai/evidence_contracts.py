"""Policy and report contracts shared by evidence producers and independent verifiers."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .assurance import AssuranceReport, Metric
from .monitor_store import IntegrityError
from .monitoring import MonitoringPolicy, _integer, _label
from .ranking_assurance import MetricRule, _finite


def identifier(value,name):
    if not isinstance(value,str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}",value):
        raise ValueError(f"Invalid {name} identity")
    return value


def policy_from_dict(raw):
    d = dict(raw)
    d["rules"] = tuple(MetricRule(**r) for r in d["rules"])
    return MonitoringPolicy(**d)


_TOP_DIFFERENCES = 10


def _unit(value, name: str, *, positive: bool = False) -> float:
    result = _finite(value, name)
    if not 0 <= result <= 1 or positive and result == 0:
        raise ValueError(f"{name} must be in {'(0, 1]' if positive else '[0, 1]'}")
    return result


@dataclass(frozen=True)
class SubgroupPolicy:
    """Immutable thresholds; a measured value satisfies inclusive limits.

    `min_samples` applies to total *and* nonzero-attribution sample counts,
    preventing a lone explanation from being exposed as a cohort profile.
    """
    policy_id: str
    max_jsd: float
    min_samples: int = 30
    min_attribution_coverage: float = .8
    min_top_k_overlap: float | None = None
    max_signed_shift: float | None = None
    max_prediction_ks: float | None = None

    def __post_init__(self):
        _label(self.policy_id, "subgroup policy ID", 128)
        _integer(self.min_samples, "min_samples", 2, 10000)
        object.__setattr__(self, "max_jsd", _unit(self.max_jsd, "max_jsd"))
        object.__setattr__(self, "min_attribution_coverage",
                           _unit(self.min_attribution_coverage, "min_attribution_coverage", positive=True))
        for name in ("min_top_k_overlap", "max_signed_shift", "max_prediction_ks"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _unit(value, name))


_METRICS = ("distribution_jsd", "distribution_tv", "top_k_profile_overlap",
            "signed_profile_shift", "prediction_ks")


def _checks(metrics, policy):
    rules = (
        ("distribution_jsd", "<=", policy.max_jsd),
        ("top_k_profile_overlap", ">=", policy.min_top_k_overlap),
        ("signed_profile_shift", "<=", policy.max_signed_shift),
        ("prediction_ks", "<=", policy.max_prediction_ks),
    )
    checks = []
    for metric, operator, threshold in rules:
        if threshold is None:
            continue
        value = metrics[metric]["value"]
        passed = value is not None and (value <= threshold if operator == "<=" else value >= threshold)
        status = "blocked" if value is None else ("pass" if passed else "fail")
        checks.append({"metric": metric, "operator": operator, "threshold": threshold,
                       "value": value, "status": status})
    return checks


def _report(payload):
    try:
        return AssuranceReport(payload["target"], payload["method"],
            {name: Metric(**m) for name, m in payload["metrics"].items()},
            tuple(payload["warnings"]), payload["metadata"])
    except (TypeError, KeyError, ValueError, AttributeError) as exc:
        raise IntegrityError("Invalid persisted assurance report") from exc

