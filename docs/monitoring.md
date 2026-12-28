# Milestone 8 — Continuous explanation monitoring and evidence gates

## Purpose

A successful model release does not guarantee that explanations remain stable or
well supported. Monitor **what the model relies on**, not only prediction distributions.
Monitoring is independent of model serving; it can be called in batch jobs, model
validation or release review. It builds on RC7 ranking cases across tabular classification,
regression, fixed-horizon forecasting, text, image, Grad-CAM and graph explanations.
This release provides a local Python SDK and persistent SQLite ledger, not a hosted
real-time monitoring service.

| API | Function |
|---|---|
| `MonitoringContract.from_case` | Fingerprint model identity, explanation-version identifier, modality, method, typed target, scale, weight semantics, ordered component IDs, reference/context and audit configuration. |
| `capture_observation` | Capture exact ranked weights and prediction; optionally run RC7 model-backed interventions immediately and record metric values/statuses plus report digest. |
| `MonitoringWindow` | Select model version, cohort and half-open UTC time interval `[start, end)`. |
| `compare_windows` | Compare aligned samples from two explicit windows. |
| `MonitoringPolicy` / `evaluate_monitoring_policy` | Apply explicit application metric thresholds with minimum sample and per-metric coverage gates. |
| `MonitorStore.record/query/compare/review` | Persist telemetry, isolate slices, compare a consistent database snapshot and commit an atomic evidence decision. |
| `MonitorStore.verify_integrity` | Recompute all event hashes and links; optionally compare with an externally retained exact head. |
| `monitoring_report_json/render_monitoring_html` | Export recorded policy results, measurements, feature profiles, evidence gates and provenance. |

## Quick start

Use an RC7 ranking case from an existing explanation, e.g.
`tabular_ranking_case(attribution, adapter, row, reference)`.
The following self-contained example creates two model-conditional cases and a
local review. Run the fitted-model demonstrations for more realistic cases.

```python
from openassureai import (
    RankingCase, AuditConfig, MonitoringContract, MonitoringWindow,
    MonitoringPolicy, MetricRule, MonitorStore, capture_observation,
    render_monitoring_html,
)
from pathlib import Path

def make_case(weights):
    return RankingCase(
        "tabular", "linear_contribution", "risk", "native",
        sum(weights.values()), weights,
        lambda removed: sum(v for k, v in weights.items() if k not in removed),
        {"reference": "zero"}, context={"feature_schema": "risk-v1"},
    )

old = make_case({"amount": 2.0, "velocity": 0.5, "device": 0.1})
new = make_case({"amount": 0.1, "velocity": 0.5, "device": 2.0})
cfg = AuditConfig(random_trials=3)
contract = MonitoringContract.from_case(
    old, model_id="risk-model", explanation_version="linear-contribution-v1", config=cfg
)
store = MonitorStore("monitoring-example.sqlite")
baseline = MonitoringWindow("model-v1", "retail", "2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z")
current = MonitoringWindow("model-v2", "retail", "2026-02-01T00:00:00Z", "2026-03-01T00:00:00Z")
for window, case in [(baseline, old), (current, new)]:
    # Distinct IDs below represent repeated synthetic replay; not independent samples.
    for i in range(5):
        store.record(capture_observation(
            case, contract, observation_id=f"{window.model_version}-{i}",
            model_version=window.model_version, cohort=window.cohort,
            observed_at=window.start, config=cfg
        ))
policy = MonitoringPolicy("example-release-policy-v1", (
    MetricRule("distribution_jsd", "<=", 0.10),
    MetricRule("assurance_current.mean.prediction_replay_error", "<=", 1e-6),
), min_samples=5, min_assurance_coverage=1.0)
review = store.review("release-1", contract, baseline, current, policy, top_k=1)
print(review.decision["status"])
assert store.verify_integrity(expected_head=review.event_head) == review.event_head
Path("monitoring-example.html").write_text(render_monitoring_html([review]), encoding="utf-8")
```

Use new event IDs and a new review ID for new evidence. Retrying the same
observation ID with the same content returns its original ledger position.
Conflicting contents are rejected; retrying an identical review request returns
the original persisted review, even after new observations. Do not reuse IDs across
different model releases or kinds of event. On a retry, an explicitly supplied
`expected_head` still means **the current exact ledger head**, not the historical head.

## Measuring drift

For each nonzero attribution vector \(w_i\), magnitude shares are
\(p_{ij}=|w_{ij}|/\sum_k|w_{ik}|\); signed shares retain the original sign.
Mean profiles weight observations equally, not by attribution magnitude.
Zero vectors are excluded from attribution profiles but counted in coverage.
Rank membership uses fractional ties at the top-k boundary. The overlap is
between mean top-k membership profiles, not a paired per-sample ranking score.

| Metric | Range / unit | Interpretation |
|---|---|---|
| `distribution_jsd` | 0–1 bits | Jensen–Shannon divergence between mean magnitude distributions. Zero means identical mean shares. |
| `distribution_tv` | 0–1 | Half the L1 distance between mean magnitude profiles. |
| `top_k_profile_overlap` | 0–1 | Overlap of fractional top-k membership frequencies divided by k. |
| `signed_profile_shift` | 0–1 | Half the L1 distance between mean signed shares; detects direction reversals invisible to magnitude-only monitoring. |
| `prediction_ks` | 0–1 | Maximum empirical CDF difference, no p-value or independence assumption. |
| `prediction_mean_shift` | Native output scale | Current minus baseline mean score; not comparable across targets or units. |
| `{baseline,current}_count` | records | Number of observations in selected window. |
| `{baseline,current}_zero_rate` | 0–1 | Share of all records with all-zero weights. |
| `{baseline,current}_attribution_coverage` | 0–1 | Nonzero attribution share; empty is unavailable. |
| `{baseline,current}_audited_coverage` | 0–1 | Share with an RC7 audit digest. Does not establish that all metrics were measured. |
| `assurance_{baseline,current}.coverage.<metric>` | 0–1 | Measured metric records divided by all records, including missing/not-applicable. |
| `assurance_{baseline,current}.mean.<metric>` | Metric-specific | Mean of measured records only; inspect coverage. |
| `assurance_delta.<metric>` | Metric-specific | Current minus baseline mean, only where both are available. |

Feature rows expose baseline/current shares, signed shares, magnitude change and top-k membership
change. They help investigate which components contribute to an alarm.
Means can cancel heterogeneous or rare effects. Cohort definitions, distributional
subgroups and drift thresholds should be determined through domain validation,
not by default universal constants. This is descriptive monitoring, not a
hypothesis test, model performance test, causal inference, calibrated uncertainty
or fairness certification. There is no overall explanation trust score.

## Alignment and assurance contract

The contract includes a caller-owned **explanation_version**. Make this identifier
change with explainer code, preprocessing, background distribution, settings,
tokenization or feature semantics even if the RC7 case's explicit context and
reference fields do not capture each of those aspects. The model version likewise
must identify the actual deployed artifact; labels are not automatic model fingerprints.
Reference/context are hashed from RC7's canonical snapshot. Different contract
IDs cannot be pooled. For variable-length modality data, use fixed stable semantic
components with an aligned intervention policy or separate contracts. Equal lengths
or token indices alone do not establish semantic identity.

`capture_observation` runs `audit_ranking` on the supplied case when audit is enabled.
The observation records the audit's measured/unavailable/not-applicable statuses
and a SHA-256 of the full original report, not the full intervention curves or
raw reference contents. To independently replay the audit or verify its full digest,
retain the report and underlying model/input in a separately governed environment.
The SDK does not attest that externally constructed Observation instances, model
identifiers or callback implementations are truthful. Treat those inputs as trusted
application telemetry, not remotely authenticated ingestion.

## Explicit policies

Specify thresholds with `MetricRule(name, ">=" or "<=", threshold)`.
The policy always requires minimum sample counts and nonzero attribution coverage for
both windows. Rules on mean assurance metrics also require each referenced metric's
own minimum coverage; rules on assurance deltas require coverage in both windows.
Missing or insufficient evidence is **blocked**, even if another threshold failed;
individual failures remain visible in `threshold_status` and rules. Evidence
gates met + one or more failed thresholds = **fail**. Evidence gates met + all
required thresholds pass = **pass**. No automatic permission, deployment or action
is performed. A caller can use these decisions as an input to its own release gates.

## SQLite operating model

The local SQLite database uses transactions, WAL, FULL synchronous mode, unique
global event IDs, indexed time windows, and append-only update/delete triggers.
The observation event and review event are chained with sequence, timestamp,
payload, index keys and previous SHA-256. A review locks a consistent write
transaction, verifies the chain, selects both windows, evaluates policy, then
appends the decision with exact evidence snapshot and report/policy hashes.
The default query bound is 10,000 observations per window with a 10-million
component-cell ceiling. Excess is rejected, never silently truncated. For a
4096-component contract specify a smaller maximum. Event JSON is limited to 16 MiB.

For regular reads `query` and `compare` recheck the selected event digests and index
bindings; they do **not** scan the entire chain. `verify_integrity` and every new or
retried review scan the retained chain in sequence. `head()` only reads the
current stored head. Use a trusted external copy of the head to detect truncation
or rewritten history relative to that anchor. Hash chains are not digital signatures,
immutable storage, protection against a privileged database administrator, or
proof that telemetry was truthful. This design is single-host/local SQLite, not a
distributed message bus. Review verification is O(number of retained events);
benchmark and partition workloads independently before high-volume deployment.

Do not store personal IDs or raw observations in component names, cohorts or event
IDs. Derived scores/attributions can still be sensitive and must not be treated
as anonymized. The reference/context hashes may permit guessing low-entropy
values. Use restricted file permissions, encryption at rest and a dedicated
retention/rotation strategy; the library does not implement auth, encryption,
privacy-preserving deletion, replication, monitoring scheduler, alert delivery,
or automated deployment control. Copy live SQLite databases using the SQLite
backup API; do not copy only the main file while WAL writes may be pending.

## Reproduce demonstration

```bash
python -W error examples/explanation_monitoring.py
# optionally retain a new demo ledger
python -W error examples/explanation_monitoring.py --ledger my-demo.sqlite
```

The report uses fictional, fitted fraud and insurance models. Stable replay
uses the same held-out samples intentionally, changed fraud release uses the
same inputs with a different fitted model, pilot has only two records, and the
insurance comparison changes synthetic input distribution at a fixed version.
Thresholds are example settings only. Inspect the JSON and HTML for actual values.
