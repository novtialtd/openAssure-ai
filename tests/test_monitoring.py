"""Monitoring numerical invariants, fail-closed gates and ledger durability."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import json
from contextlib import closing
import sqlite3

import numpy as np
import pytest
from hypothesis import given, strategies as st
from openassureai import (
    RankingCase, AuditConfig, MetricRule, MonitoringContract, MonitoringWindow,
    MonitoringPolicy, Observation, ObservedMetric, capture_observation,
    compare_windows, evaluate_monitoring_policy, MonitorStore, IntegrityError,
    LedgerHead,
)

CFG = AuditConfig(random_trials=2)
A = MonitoringWindow("v1", "cohort", "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z")
B = MonitoringWindow("v2", "cohort", "2026-01-02T00:00:00Z", "2026-01-03T00:00:00Z")


def case(weights=(1., 2., 3.), *, ref=None, ctx=None, method="test", target=1):
    w = dict(zip(("a", "b", "c"), weights))
    return RankingCase("tabular", method, target, "native", float(sum(weights)), w,
                       lambda removed: float(sum(v for k, v in w.items() if k not in removed)),
                       ref or {"private_reference": "discard-me"}, context=ctx or {"private_context": "discard-me"})


def contract(c=None):
    return MonitoringContract.from_case(c or case(), model_id="model", explanation_version="e1", config=CFG)


def obs(c, i, window=A, *, audit=False, ctr=None):
    return capture_observation(c, ctr or contract(c), observation_id=i, model_version=window.model_version,
                               cohort=window.cohort, observed_at=window.start, config=CFG, audit=audit)


def rows(weights, window, n=3, audit=False, ctr=None):
    return [obs(case(weights), f"{window.model_version}-{i}", window, audit=audit, ctr=ctr) for i in range(n)]


def compare(a, b, **kwargs):
    return compare_windows(contract(), A, B, a, b, top_k=2, **kwargs)


def policy(*rules, **kwargs):
    return MonitoringPolicy("example", rules or (MetricRule("distribution_jsd", "<=", .2),), min_samples=2, **kwargs)


def test_observation_audit_is_model_backed_and_minimal():
    c = case()
    o = obs(c, "1", audit=True)
    assert o.assurance_sha256 and next(m for m in o.assurance if m.name == "prediction_replay_error").value == 0
    assert "discard-me" not in json.dumps(o.to_dict())
    assert Observation.from_dict(json.loads(json.dumps(o.to_dict()))) == o
    assert o.sha256 == Observation.from_dict(o.to_dict()).sha256


@pytest.mark.parametrize("change", [
    {"ref": {"other": 1}}, {"ctx": {"new": 1}}, {"method": "other"}, {"target": "1"}
])
def test_alignment_changes_refused(change):
    with pytest.raises(ValueError, match="incompatible"):
        obs(case(**change), "1", ctr=contract())


def test_config_change_refused_even_without_audit():
    with pytest.raises(ValueError, match="configuration"):
        capture_observation(case(), contract(), observation_id="1", model_version="v1",
                            cohort="cohort", observed_at=A.start, audit=False,
                            config=AuditConfig(random_trials=3))


@pytest.mark.parametrize("timestamp", ["2026-01-01", datetime(2026, 1, 1), "not-a-time"])
def test_naive_timestamp_rejected(timestamp):
    with pytest.raises(ValueError):
        replace(A, start=timestamp)


def test_timezone_and_half_open_bounds():
    a = replace(A, start="2025-12-31T19:00:00-05:00")
    assert a == A
    assert a.contains(obs(case(), "1"))
    assert not a.contains(replace(obs(case(), "1"), observed_at=a.end))


def test_identical_distribution_is_zero():
    report = compare(rows((1,2,3), A), rows((1,2,3), B))
    for name in ("distribution_jsd", "distribution_tv", "signed_profile_shift", "prediction_ks"):
        assert report.metrics[name].value == pytest.approx(0)
    assert report.metrics["top_k_profile_overlap"].value == 1
    assert evaluate_monitoring_policy(report, policy())["status"] == "pass"


def test_disjoint_distributions_and_policy_failure():
    report = compare(rows((1,0,0), A), rows((0,0,1), B))
    assert report.metrics["distribution_jsd"].value == pytest.approx(1)
    assert report.metrics["distribution_tv"].value == pytest.approx(1)
    assert report.metrics["signed_profile_shift"].value == pytest.approx(1)
    assert report.metrics["top_k_profile_overlap"].value == pytest.approx(.75)  # fractional ties
    assert evaluate_monitoring_policy(report, policy())["status"] == "fail"


def test_sign_flip_is_detected_despite_equal_magnitudes():
    report = compare(rows((1,2,3), A), rows((-1,-2,-3), B))
    assert report.metrics["distribution_jsd"].value == pytest.approx(0)
    assert report.metrics["signed_profile_shift"].value == pytest.approx(1)
    assert report.metrics["prediction_ks"].value == 1


def test_equal_weight_scaling_and_ties():
    report = compare(rows((1,1,1), A), rows((100,100,100), B))
    assert report.metrics["distribution_jsd"].value == pytest.approx(0)
    assert report.metrics["top_k_profile_overlap"].value == pytest.approx(1)
    assert report.metrics["prediction_mean_shift"].value == 297


def test_zeros_and_empty_windows_block():
    report = compare(rows((0,0,0), A), rows((1,2,3), B))
    assert report.metrics["baseline_zero_rate"].value == 1
    assert report.metrics["distribution_jsd"].status == "unavailable"
    assert evaluate_monitoring_policy(report, policy())["status"] == "blocked"
    empty = compare([], [])
    assert empty.metrics["prediction_ks"].status == "unavailable"
    assert evaluate_monitoring_policy(empty, policy())["status"] == "blocked"


def test_small_sample_blocks_even_if_threshold_fails():
    r = compare(rows((1,0,0), A, n=1), rows((0,0,1), B, n=1))
    decision = evaluate_monitoring_policy(r, policy())
    assert decision["status"] == "blocked"
    assert decision["threshold_status"] == "fail"


def test_missing_assurance_blocks():
    r = compare(rows((1,2,3), A), rows((1,2,3), B))
    assert evaluate_monitoring_policy(r, policy(MetricRule("assurance_current.mean.deletion_advantage", ">=", 0)))["status"] == "blocked"


def test_coverage_not_confused_with_measured_average():
    a = rows((1,2,3), A, audit=True)
    b = rows((1,2,3), B)
    b[0] = obs(case(), b[0].observation_id, B, audit=True)
    r = compare(a, b)
    assert r.metrics["assurance_current.coverage.prediction_replay_error"].value == pytest.approx(1/3)
    assert r.metrics["assurance_current.mean.prediction_replay_error"].value == 0
    decision = evaluate_monitoring_policy(r, policy(MetricRule("assurance_current.mean.prediction_replay_error", "<=", 0)))
    assert decision["threshold_status"] == "pass" and decision["status"] == "blocked"


def test_measured_delta_and_not_applicable_separate():
    r = compare(rows((1,2,3), A, audit=True), rows((1,2,3), B, audit=True))
    assert r.metrics["assurance_delta.prediction_replay_error"].value == 0
    assert r.metrics["assurance_current.mean.singleton_replay_error"].status == "unavailable"
    assert evaluate_monitoring_policy(r, policy(MetricRule("assurance_delta.prediction_replay_error", "<=", 0)))["status"] == "pass"


@pytest.mark.parametrize("kw", [{"top_k":0}, {"top_k":4}, {"max_observations":0}])
def test_invalid_limits(kw):
    with pytest.raises(ValueError):
        compare_windows(contract(), A, B, [], [], **kw)


def test_duplicate_wrong_window_and_overlap():
    item = obs(case(), "x")
    with pytest.raises(ValueError, match="Duplicate"):
        compare([item,item], [])
    with pytest.raises(ValueError, match="outside"):
        compare([], [item])
    with pytest.raises(ValueError, match="Overlapping"):
        compare_windows(contract(), A, A, [], [], top_k=1)
    with pytest.raises(ValueError, match="limit"):
        compare(rows((1,2,3), A), [], max_observations=1)


@given(st.lists(st.floats(min_value=-1e100,max_value=1e100,allow_nan=False,allow_infinity=False), min_size=3,max_size=3),
       st.lists(st.floats(min_value=-1e100,max_value=1e100,allow_nan=False,allow_infinity=False), min_size=3,max_size=3))
def test_numerical_drift_bounds(a,b):
    report = compare(rows(a,A,n=1), rows(b,B,n=1))
    for name in ("distribution_jsd","distribution_tv","signed_profile_shift","top_k_profile_overlap","prediction_ks"):
        m = report.metrics[name]
        if m.status == "measured":
            assert 0 <= m.value <= 1


def test_policy_requires_explicit_rules():
    with pytest.raises(ValueError):
        MonitoringPolicy("none", ())
    with pytest.raises(ValueError):
        policy(min_assurance_coverage=0)


def test_ledger_round_trip_idempotency_and_review(tmp_path):
    path = tmp_path/"ledger.db"
    store = MonitorStore(path)
    all_rows = rows((1,2,3), A, audit=True) + rows((0,0,1), B, audit=True)
    for row in all_rows:
        h = store.record(row)
        assert store.record(row) == h
    assert store.head().sequence == 6
    with pytest.raises(ValueError, match="Conflicting"):
        store.record(replace(all_rows[0], prediction=999))
    before = store.head()
    review = store.review("review-1", contract(), A, B, policy(), top_k=2, expected_head=before)
    assert review.evidence_head == before
    assert review.event_head.sequence == 7
    assert MonitorStore(path).verify_integrity(expected_head=review.event_head) == review.event_head
    assert MonitorStore(path).query(contract(), A) == all_rows[:3]
    more = replace(all_rows[0], observation_id="extra")
    store.record(more)
    assert store.review("review-1", contract(), A, B, policy(), top_k=2) == review
    with pytest.raises(ValueError, match="Conflicting"):
        store.review("review-1", contract(), A, B, policy(MetricRule("prediction_ks","<=",0.5)),top_k=2)
    with pytest.raises(IntegrityError, match="anchor"):
        store.verify_integrity(expected_head=before)


def test_concurrent_writers_and_duplicate_retries(tmp_path):
    store = MonitorStore(tmp_path/"ledger.db")
    data = [obs(case(), str(i)) for i in range(20)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        heads = list(pool.map(store.record, data + data))
    assert heads[:20] == heads[20:]
    assert store.verify_integrity().sequence == 20


def test_tampering_and_append_only_guard(tmp_path):
    path = tmp_path/"ledger.db"
    store = MonitorStore(path)
    store.record(obs(case(), "1"))
    with closing(sqlite3.connect(path)) as db, db:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("UPDATE events SET payload='{}'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("DELETE FROM events")
        db.execute("DROP TRIGGER events_no_update")
        db.execute("UPDATE events SET payload='{}'")
    with pytest.raises(IntegrityError):
        store.verify_integrity()
    with pytest.raises(IntegrityError):
        store.query(contract(), A)


def test_review_and_query_fail_closed_on_limits(tmp_path):
    store = MonitorStore(tmp_path/"ledger.db")
    for r in rows((1,2,3), A):
        store.record(r)
    with pytest.raises(ValueError, match="limit"):
        store.review("review",contract(),A,B,policy(),top_k=2,max_observations=2)
    assert store.head().sequence == 3
    with pytest.raises(ValueError, match="limit"):
        store.query(contract(),A,max_observations=2)


def test_append_removal_detected_by_external_anchor(tmp_path):
    path = tmp_path/"ledger.db"
    store = MonitorStore(path)
    store.record(obs(case(), "1"))
    h = store.record(obs(case(),"2"))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TRIGGER events_no_delete")
        db.execute("DELETE FROM events WHERE seq=2")
    assert store.verify_integrity().sequence == 1
    with pytest.raises(IntegrityError, match="anchor"):
        store.verify_integrity(expected_head=h)


def test_unknown_db_schema(tmp_path):
    path = tmp_path/"unknown.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA user_version=44")
    with pytest.raises(IntegrityError, match="schema"):
        MonitorStore(path)


def test_policy_does_not_mix_cohorts(tmp_path):
    store = MonitorStore(tmp_path/"cohort.db")
    store.record(obs(case(), "1"))
    store.record(replace(obs(case(), "2"), cohort="different"))
    assert [x.observation_id for x in store.query(contract(), A)] == ["1"]


def test_review_export_is_escaped_and_serializable(tmp_path):
    from openassureai import monitoring_report_json, render_monitoring_html
    store = MonitorStore(tmp_path/"ledger.db")
    for o in rows((1,2,3),A)+rows((1,2,3),B):
        store.record(o)
    reviewed = store.review("<script>alert(1)</script>",contract(),A,B,policy(),top_k=2)
    html = render_monitoring_html([reviewed], title="<script>title</script>")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    j = json.loads(monitoring_report_json([reviewed]))
    assert j["reviews"][0]["decision"]["status"] == "pass"
    assert j["reviews"][0]["event_head"]["sha256"] == reviewed.event_head.sha256


def test_review_hash_binds_original_report(tmp_path):
    from openassureai.monitoring import digest
    store = MonitorStore(tmp_path/"ledger.db")
    for o in rows((1,2,3),A)+rows((1,2,3),B):
        store.record(o)
    reviewed = store.review("bound",contract(),A,B,policy(),top_k=2)
    assert reviewed.decision["report_sha256"] == digest(reviewed.report)
    assert reviewed.decision["policy_sha256"] == digest(reviewed.decision["policy"])


def test_cross_cohort_and_version_windows_can_be_contemporaneous():
    other = replace(A, model_version="v2", cohort="pilot")
    r = compare_windows(contract(), A, other,
        [obs(case(),"a")], [obs(case(),"b",other)],top_k=2)
    assert r.metrics["distribution_jsd"].value == pytest.approx(0)
    assert r.metadata["current"]["cohort"] == "pilot"


def test_mixed_contract_cannot_be_inserted_into_comparison():
    c = case(ref={"other": "reference"})
    with pytest.raises(ValueError, match="outside"):
        compare([obs(c,"other")], [])


def test_unsupported_observation_schema_and_invalid_weights():
    o = obs(case(),"a")
    with pytest.raises(ValueError, match="schema"):
        Observation.from_dict({**o.to_dict(),"schema_version":9})
    with pytest.raises(ValueError):
        replace(o,weights=(1,2,float("nan")))
    with pytest.raises(ValueError):
        replace(o,weights=(1,2))


def test_signed_profiles_extreme_finite_weights():
    c = RankingCase("tabular","test",1,"native",0.,{"a":1e308,"b":1e308,"c":-1e308},
                    lambda _: 0., {"private_reference":"discard-me"}, context={"private_context":"discard-me"})
    report = compare([obs(c,"a")],[obs(c,"b",B)])
    assert report.metrics["distribution_jsd"].value == 0
    assert report.metrics["signed_profile_shift"].value == 0
