"""Version-aware, model-conditional explanation monitoring (no universal trust score)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from collections.abc import Iterable
import hashlib
import json
import math
import numpy as np

from .assurance import AssuranceReport, Metric
from .ranking_assurance import (RankingCase, AuditConfig, MetricRule, audit_ranking,
                                evaluate_rules, _finite, _fractional_top)


def canonical(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _label(value, name, limit=256):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} must be a nonblank string of at most {limit} characters")
    return value


def _hash(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Expected lowercase SHA-256 digest")
    return value


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def utc(value):
    """Fixed-width UTC timestamps, suitable for lexicographic half-open SQL windows."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Timezone-aware datetime or ISO timestamp required")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


@dataclass(frozen=True)
class MonitoringContract:
    """What must stay the same for explanations to be compared over time.

    Reference and context are hashed, not copied into telemetry. Keys must encode
    stable semantic component identities, not merely equal vector lengths.
    """
    model_id: str
    explanation_version: str
    modality: str
    method: str
    target: str | int
    output_scale: str
    semantics: str
    keys: tuple[str, ...]
    reference_sha256: str
    context_sha256: str
    audit_config_sha256: str

    def __post_init__(self):
        for name in ("model_id", "explanation_version", "modality", "method"):
            _label(getattr(self, name), name)
        if type(self.target) not in (str, int):
            raise ValueError("Target must be a string or integer")
        if isinstance(self.target, str):
            _label(self.target, "target")
        if self.output_scale not in ("native", "logit", "probability") or self.semantics not in ("signed", "positive"):
            raise ValueError("Invalid output scale or weight semantics")
        if isinstance(self.keys, str):
            raise ValueError("Keys must be a sequence")
        keys = tuple(self.keys)
        if not 1 <= len(keys) <= 4096:
            raise ValueError("Expected 1 to 4096 component keys")
        for k in keys:
            _label(k, "component key", 512)
        if len(set(keys)) != len(keys) or tuple(sorted(keys)) != keys:
            raise ValueError("Component keys must be unique and sorted")
        object.__setattr__(self, "keys", keys)
        for name in ("reference_sha256", "context_sha256", "audit_config_sha256"):
            _hash(getattr(self, name))

    @classmethod
    def from_case(cls, case, *, model_id, explanation_version, config=AuditConfig()):
        """Make a contract from one ranking case and the settings of its audit."""
        if not isinstance(case, RankingCase) or not isinstance(config, AuditConfig):
            raise TypeError("Expected RankingCase and AuditConfig")
        return cls(model_id, explanation_version, case.modality, case.method,
                   case.target, case.output_scale, case.semantics, tuple(sorted(case.weights)),
                   digest(json.loads(case._reference_signature)),
                   digest(json.loads(case._context_signature)), digest(asdict(config)))

    @property
    def id(self):
        """A fingerprint of everything the contract fixes."""
        return digest({"schema_version": 1, **asdict(self)})


@dataclass(frozen=True)
class ObservedMetric:
    """One recorded measurement."""

    name: str
    value: float | None
    status: str

    def __post_init__(self):
        _label(self.name, "metric")
        if self.status not in ("measured", "unavailable", "not_applicable"):
            raise ValueError("Unknown evidence status")
        if self.status == "measured":
            object.__setattr__(self, "value", _finite(self.value, "metric"))
        elif self.value is not None:
            raise ValueError("Unavailable evidence must have a null value")


@dataclass(frozen=True)
class Observation:
    """One recorded explanation, without the input values."""

    observation_id: str
    contract: MonitoringContract
    model_version: str
    cohort: str
    observed_at: str
    prediction: float
    weights: tuple[float, ...]
    assurance: tuple[ObservedMetric, ...] = ()
    assurance_sha256: str | None = None

    def __post_init__(self):
        for name in ("observation_id", "model_version", "cohort"):
            _label(getattr(self, name), name)
        if not isinstance(self.contract, MonitoringContract):
            raise TypeError("Expected MonitoringContract")
        object.__setattr__(self, "observed_at", utc(self.observed_at))
        p = _finite(self.prediction, "prediction")
        w = tuple(_finite(v, "weight") for v in self.weights)
        if len(w) != len(self.contract.keys):
            raise ValueError("Weight/component alignment mismatch")
        if self.contract.output_scale == "probability" and not 0 <= p <= 1:
            raise ValueError("Probability out of range")
        if self.contract.semantics == "positive" and any(v < 0 for v in w):
            raise ValueError("Negative positive-evidence weight")
        metrics = tuple(self.assurance)
        if len(metrics) > 100 or any(not isinstance(m, ObservedMetric) for m in metrics):
            raise ValueError("Invalid assurance metrics")
        if len({m.name for m in metrics}) != len(metrics):
            raise ValueError("Duplicate assurance metric")
        if bool(metrics) != (self.assurance_sha256 is not None):
            raise ValueError("Assurance digest and metrics must accompany each other")
        if self.assurance_sha256 is not None:
            _hash(self.assurance_sha256)
        object.__setattr__(self, "prediction", p)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "assurance", tuple(sorted(metrics, key=lambda m: m.name)))

    def to_dict(self):
        """The observation as a dictionary."""
        return {"schema_version": 1, **asdict(self)}

    @classmethod
    def from_dict(cls, source):
        """Rebuild an observation from its dictionary."""
        d = dict(source)
        if d.pop("schema_version", None) != 1:
            raise ValueError("Unsupported observation schema")
        d["contract"] = MonitoringContract(**d["contract"])
        d["assurance"] = tuple(ObservedMetric(**m) for m in d["assurance"])
        return cls(**d)

    @property
    def sha256(self):
        """A fingerprint of the observation."""
        return digest(self.to_dict())


def capture_observation(case: RankingCase, contract: MonitoringContract, *,
                        observation_id: str, model_version: str, cohort: str,
                        observed_at, audit: bool = True, config=AuditConfig()) -> Observation:
    """Capture derived telemetry; if enabled, run the audit on this exact case.

    No model, input record, reference contents, or callbacks are persisted.
    Caller-supplied model/feature identities and intervention correctness remain
    trust boundaries. Disabling audit retains drift telemetry, not assurance.
    """
    if type(audit) is not bool:
        raise TypeError("audit must be boolean")
    if not isinstance(contract, MonitoringContract):
        raise TypeError("Expected MonitoringContract")
    expected = MonitoringContract.from_case(case, model_id=contract.model_id,
        explanation_version=contract.explanation_version, config=config)
    if expected != contract:
        raise ValueError("Case or audit configuration is incompatible with monitoring contract")
    # Validate record identity before potentially expensive model evaluations.
    basic = Observation(observation_id, contract, model_version, cohort, observed_at,
                        case.prediction, tuple(case.weights[k] for k in contract.keys))
    if not audit:
        return basic
    report = audit_ranking(case, config=config)
    metrics = tuple(ObservedMetric(k, m.value, m.status) for k, m in report.metrics.items())
    return Observation(basic.observation_id, contract, model_version, cohort, basic.observed_at,
                       basic.prediction, basic.weights, metrics, digest(report.to_dict()))


@dataclass(frozen=True)
class MonitoringWindow:
    """One model version, one group and one period to compare. The end time is not included."""

    model_version: str
    cohort: str
    start: str
    end: str

    def __post_init__(self):
        _label(self.model_version, "model_version")
        _label(self.cohort, "cohort")
        object.__setattr__(self, "start", utc(self.start))
        object.__setattr__(self, "end", utc(self.end))
        if self.start >= self.end:
            raise ValueError("Window must have positive duration")

    def contains(self, o: Observation):
        """Whether an observation belongs to this window."""
        return (o.model_version == self.model_version and o.cohort == self.cohort
                and self.start <= o.observed_at < self.end)


@dataclass(frozen=True)
class MonitoringPolicy:
    """Your rules for a comparison, and the least evidence it needs."""

    policy_id: str
    rules: tuple[MetricRule, ...]
    min_samples: int = 30
    min_attribution_coverage: float = .8
    min_assurance_coverage: float = .8

    def __post_init__(self):
        _label(self.policy_id, "policy_id")
        _integer(self.min_samples, "min_samples", 1, 100000)
        for name in ("min_attribution_coverage", "min_assurance_coverage"):
            f = _finite(getattr(self, name), name)
            if not 0 < f <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
            object.__setattr__(self, name, f)
        rules = tuple(self.rules)
        if not 1 <= len(rules) <= 40 or any(not isinstance(r, MetricRule) for r in rules):
            raise ValueError("Provide 1 to 40 explicit MetricRules")
        if len({(r.metric, r.operator) for r in rules}) != len(rules):
            raise ValueError("Duplicate monitoring rule")
        object.__setattr__(self, "rules", rules)


def _mean(values):
    scale = max(abs(float(v)) for v in values)
    if scale == 0:
        return 0.
    return scale * max(-1., min(1., math.fsum(float(v) / scale / len(values) for v in values)))


def _metric(name, value, **details):
    return Metric(name, float(value), "measured", details)


def _missing(name, reason):
    return Metric(name, None, "unavailable", {"reason": reason})


def _collect(rows, contract, window, limit):
    result = []
    ids = set()
    for row in rows:
        if len(result) >= limit:
            raise ValueError("Observation limit exceeded; narrow the window")
        if not isinstance(row, Observation) or row.contract != contract or not window.contains(row):
            raise ValueError("Observation is outside the selected contract or window")
        if row.observation_id in ids:
            raise ValueError("Duplicate observation identity within window")
        ids.add(row.observation_id)
        result.append(row)
    return sorted(result, key=lambda r: (r.observed_at, r.observation_id))


def _profiles(rows, keys, k):
    """Stable per-record normalization, avoiding underflow/overflow in L1 sums."""
    magnitudes, directions, top = [], [], []
    for row in rows:
        v = np.asarray(row.weights, dtype=np.float64)
        scale = max(abs(v))
        if scale == 0:
            continue
        scaled = v / scale
        shares = np.abs(scaled) / np.abs(scaled).sum()
        magnitudes.append(shares)
        directions.append(np.sign(v) * shares)
        membership = _fractional_top(dict(zip(keys, np.abs(v))), k)
        top.append([membership[key] for key in keys])
    if not magnitudes:
        return 0, None, None, None
    return (len(magnitudes), np.mean(magnitudes, axis=0),
            np.mean(directions, axis=0), np.mean(top, axis=0))


def _jsd(a, b):
    m = (a + b) / 2
    def kl(x):
        nonzero = x > 0
        # The midpoint can underflow only at the smallest subnormal;
        # take log2(x) - log2(m) when m is nonzero.
        mask = nonzero & (m > 0)
        return float(np.sum(x[mask] * (np.log2(x[mask]) - np.log2(m[mask]))))
    return min(1., max(0., (kl(a) + kl(b)) / 2))


def _ks(a, b):
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate((a, b))
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                               - np.searchsorted(b, grid, side="right") / len(b))))


def compare_windows(contract: MonitoringContract, baseline: MonitoringWindow,
                    current: MonitoringWindow, baseline_rows: Iterable[Observation],
                    current_rows: Iterable[Observation], *, top_k=3,
                    max_observations=10000) -> AssuranceReport:
    """Compare the explanations recorded in two periods.

    Every observation contributes equally, regardless of raw attribution scale.
    Zero-weight observations are counted, excluded from feature distributions.
    """
    if not isinstance(contract, MonitoringContract) or not all(isinstance(w, MonitoringWindow) for w in (baseline, current)):
        raise TypeError("Expected a monitoring contract and two windows")
    k = _integer(top_k, "top_k", 1, len(contract.keys))
    limit = _integer(max_observations, "max_observations", 1, 100000)
    if limit * len(contract.keys) > 10_000_000:
        raise ValueError("Window/component budget exceeds 10 million cells")
    if (baseline.model_version, baseline.cohort) == (current.model_version, current.cohort) and max(baseline.start, current.start) < min(baseline.end, current.end):
        raise ValueError("Overlapping windows for the same version/cohort")
    a = _collect(baseline_rows, contract, baseline, limit)
    b = _collect(current_rows, contract, current, limit)
    if {r.observation_id for r in a} & {r.observation_id for r in b}:
        raise ValueError("Baseline and current must have disjoint observation IDs")
    metrics = {}
    def put(name, value, **details):
        metrics[name] = _metric(name, value, **details)
    def missing(name, reason):
        metrics[name] = _missing(name, reason)
    na, pa, sa, ta = _profiles(a, contract.keys, k)
    nb, pb, sb, tb = _profiles(b, contract.keys, k)
    for label, rows, n in (("baseline", a, na), ("current", b, nb)):
        put(label + "_count", len(rows))
        if rows:
            put(label + "_attribution_coverage", n / len(rows))
            put(label + "_zero_rate", 1 - n / len(rows))
            put(label + "_audited_coverage", sum(r.assurance_sha256 is not None for r in rows) / len(rows))
        else:
            for suffix in ("attribution_coverage", "zero_rate", "audited_coverage"):
                missing(label + "_" + suffix, "Empty window")
    features = []
    if na and nb:
        put("distribution_jsd", _jsd(pa, pb), units="bits", range=[0, 1])
        put("distribution_tv", min(1., float(np.abs(pa - pb).sum() / 2)), range=[0, 1])
        put("top_k_profile_overlap", min(1., float(np.minimum(ta, tb).sum() / k)), top_k=k)
        put("signed_profile_shift", min(1., float(np.abs(sa - sb).sum() / 2)), range=[0, 1])
        for i, key in enumerate(contract.keys):
            features.append({"feature": key, "baseline_share": float(pa[i]), "current_share": float(pb[i]),
                             "share_delta": float(pb[i]-pa[i]), "baseline_signed_share": float(sa[i]),
                             "current_signed_share": float(sb[i]), "top_k_membership_delta": float(tb[i]-ta[i])})
        features.sort(key=lambda r: (-abs(r["share_delta"]), r["feature"]))
    else:
        for name in ("distribution_jsd", "distribution_tv", "top_k_profile_overlap", "signed_profile_shift"):
            missing(name, "Both windows need nonzero attribution observations")
    if a and b:
        x, y = [r.prediction for r in a], [r.prediction for r in b]
        put("prediction_ks", _ks(x, y), range=[0, 1], interpretation="empirical CDF distance; no p-value")
        delta = _mean(y) - _mean(x)
        if math.isfinite(delta):
            put("prediction_mean_shift", delta, units=contract.output_scale)
        else:
            missing("prediction_mean_shift", "Difference outside finite floating-point range")
    else:
        for name in ("prediction_ks", "prediction_mean_shift"):
            missing(name, "Both windows need predictions")
    names = sorted({m.name for row in a+b for m in row.assurance})
    if len(names) > 100:
        raise ValueError("Assurance metric schema exceeds 100 distinct keys")
    for name in names:
        for label, rows in (("baseline", a), ("current", b)):
            measured = [m.value for row in rows for m in row.assurance if m.name == name and m.status == "measured"]
            prefix = f"assurance_{label}."
            if rows:
                put(prefix + "coverage." + name, len(measured) / len(rows))
            else:
                missing(prefix + "coverage." + name, "Empty window")
            if measured:
                put(prefix + "mean." + name, _mean(measured), measured_count=len(measured))
            else:
                missing(prefix + "mean." + name, "No measured assurance evidence")
        left = metrics["assurance_baseline.mean." + name]
        right = metrics["assurance_current.mean." + name]
        if left.status == right.status == "measured" and math.isfinite(right.value - left.value):
            put("assurance_delta." + name, right.value - left.value)
        else:
            missing("assurance_delta." + name, "Both means must be measured with a finite difference")
    metadata = {"schema_version": "1.0", "kind": "monitoring_comparison",
        "contract": asdict(contract), "contract_id": contract.id, "baseline": asdict(baseline),
        "current": asdict(current), "top_k": k, "feature_profiles": features,
        "baseline_evidence_sha256": digest([r.sha256 for r in a]),
        "current_evidence_sha256": digest([r.sha256 for r in b])}
    return AssuranceReport(contract.target, contract.method, metrics, (
        "Observational drift is not causality, model performance, fairness or explanation correctness.",
        "Reference, component keys, explanation version and audit settings must be aligned; cohort labels are caller-defined.",
        "Zero-attribution records are excluded from profiles; coverage and sample counts must accompany interpretation.",
        "Jensen-Shannon divergence and empirical KS are descriptive, not statistical significance tests.",
    ), metadata)


def evaluate_monitoring_policy(report: AssuranceReport, policy: MonitoringPolicy) -> dict:
    """Check a comparison against your own limits. Too little evidence blocks approval."""
    if not isinstance(report, AssuranceReport) or report.metadata.get("kind") != "monitoring_comparison":
        raise TypeError("Expected a monitoring comparison")
    if not isinstance(policy, MonitoringPolicy):
        raise TypeError("Expected MonitoringPolicy")
    checks = []
    def gate(metric, threshold):
        m = report.metrics.get(metric)
        value = m.value if m and m.status == "measured" else None
        checks.append({"metric": metric, "minimum": threshold, "value": value,
                       "status": "pass" if value is not None and value >= threshold else "blocked"})
    for label in ("baseline", "current"):
        gate(label + "_count", policy.min_samples)
        gate(label + "_attribution_coverage", policy.min_attribution_coverage)
    needed = set()
    for rule in policy.rules:
        for label in ("baseline", "current"):
            prefix = f"assurance_{label}.mean."
            if rule.metric.startswith(prefix):
                needed.add((label, rule.metric[len(prefix):]))
        if rule.metric.startswith("assurance_delta."):
            needed.update((l, rule.metric[len("assurance_delta."):]) for l in ("baseline", "current"))
    for label, name in sorted(needed):
        gate(f"assurance_{label}.coverage.{name}", policy.min_assurance_coverage)
    result = evaluate_rules(report, policy.rules)
    # Inadequate evidence blocks the overall decision even if a threshold also fails;
    # individual violations remain visible. No gate silently approves missing data.
    status = "blocked" if any(g["status"] != "pass" for g in checks) else result["status"]
    return {**result, "status": status, "threshold_status": result["status"],
            "policy": asdict(policy), "policy_sha256": digest(asdict(policy)),
            "evidence_gates": checks,
            "interpretation": "Application-defined monitoring evidence decision; not certification or enforcement."}
