"""Independent verification of signed release-assurance evidence.

Signing belongs to the commercial package. Anyone can verify with this module.

An evidence bundle is a point-in-time attestation by the holder of a
deployment-controlled Ed25519 signing key, not an independent certification
or a live authorization permit.  The verifier needs an out-of-band trust
store and, for interoperability receipts, the complete expected release scope.
"""
from __future__ import annotations

import base64
import binascii
from datetime import datetime, timedelta, timezone
import json
import math
from typing import Mapping

from .monitoring import MonitoringContract, canonical, digest, utc, _label, _hash, _integer
from .monitor_store import LedgerHead
from .evidence_contracts import (identifier, policy_from_dict, _report, SubgroupPolicy,
    _checks, _METRICS, _unit, _TOP_DIFFERENCES)

_SCHEMA = "openassure.release-evidence"
_VERSION = 1
_MAX_BYTES = 8 * 1024 * 1024
_MAX_AGE = 3600
_MAX_GATE_AGE = 60
_SECTIONS = ("case", "policy", "monitoring_reviews", "subgroup_assurance", "release_gate")
# The existing monitoring reports contain aggregate feature profiles and metric
# details, not individual input rows. Reject common raw-row keys anywhere, in
# addition to the structural checks. This is not automatic PII detection.
_PRIVATE_FIELDS = frozenset({
    "raw_data", "raw_observations", "observations", "observation_id",
    "observation_ids", "input_rows", "raw_inputs", "feature_values",
    "weights", "attribution_vectors", "sample_ids", "customer_ids", "customers",
    "private_key", "token", "authorization", "password", "secret",
})
_CASE_STATES = frozenset({"pending", "approved", "rejected", "revoked",
                          "blocked", "failed", "expired", "superseded"})


class EvidenceBundleError(ValueError):
    """Malformed, expired, untrusted or inconsistent evidence bundle."""


def _crypto():
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey, Ed25519PublicKey,
        )
        from cryptography.exceptions import InvalidSignature
    except ImportError as exc:
        raise RuntimeError(
            "Install openassureai[evidence] (cryptography) for signed evidence"
        ) from exc
    return serialization, Ed25519PrivateKey, Ed25519PublicKey, InvalidSignature


def _strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise EvidenceBundleError("Duplicate JSON member")
            result[key] = value
        return result

    def invalid(_):
        raise EvidenceBundleError("Nonfinite JSON number")

    if isinstance(raw, str):
        try:
            raw = raw.encode("utf-8")
        except UnicodeError as exc:
            raise EvidenceBundleError("Malformed JSON") from exc
    if not isinstance(raw, bytes) or len(raw) > _MAX_BYTES:
        raise EvidenceBundleError("Expected bounded JSON bytes")
    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
    except (UnicodeError, ValueError, RecursionError, OverflowError) as exc:
        raise EvidenceBundleError("Malformed or oversized JSON") from exc


def _json_value(value):
    """Bound work before serialization; reject extensions and sensitive keys."""
    # Bounded traversal also rejects cycles via the depth and node limits,
    # and bounds aggregate string volume before canonical encoding.
    todo = [(value, 0)]
    nodes = chars = 0
    while todo:
        value, depth = todo.pop()
        nodes += 1
        if nodes > 200000 or depth > 30:
            raise EvidenceBundleError("Evidence structure exceeds budget")
        t = type(value)
        if t is dict:
            if len(value) > 10000:
                raise EvidenceBundleError("Too many JSON members")
            for k, v in value.items():
                if type(k) is not str or not k or len(k) > 512:
                    raise EvidenceBundleError("Invalid evidence key")
                if k.lower() in _PRIVATE_FIELDS:
                    raise EvidenceBundleError("Raw observation or credential data is not exportable")
                chars += len(k)
                todo.append((v, depth + 1))
        elif t in (list, tuple):
            if len(value) > 20000:
                raise EvidenceBundleError("Evidence list exceeds budget")
            todo.extend((item, depth + 1) for item in value)
        elif t is str:
            if len(value) > 32768:
                raise EvidenceBundleError("Evidence string exceeds budget")
            chars += len(value)
        elif t is float:
            if not math.isfinite(value):
                raise EvidenceBundleError("Nonfinite evidence number")
        elif t is int:
            if abs(value) > 2**63 - 1:
                raise EvidenceBundleError("Integer exceeds evidence number budget")
        elif value is not None and t is not bool:
            raise EvidenceBundleError("Evidence must use JSON types")
        if chars > _MAX_BYTES:
            raise EvidenceBundleError("Evidence exceeds size budget")


def _normalize(value):
    _json_value(value)
    try:
        raw = canonical(value).encode("utf-8")
        if len(raw) > _MAX_BYTES:
            raise EvidenceBundleError("Evidence exceeds byte budget")
        return json.loads(raw)
    except (TypeError, ValueError, OverflowError, UnicodeError, RecursionError) as exc:
        raise EvidenceBundleError("Invalid canonical evidence") from exc


def _object(value, required, *, exact=False):
    if not isinstance(value, dict) or not set(required) <= set(value):
        raise EvidenceBundleError("Missing evidence object members")
    if exact and set(value) != set(required):
        raise EvidenceBundleError("Unexpected evidence object members")


def _timestamp(value):
    try:
        return datetime.fromisoformat(utc(value))
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise EvidenceBundleError("Expected a timezone-aware timestamp") from exc


def _instant(now):
    return _timestamp(now) if now is not None else datetime.now(timezone.utc)


def _head(value):
    _object(value, ("sequence", "sha256"), exact=True)
    return LedgerHead(**value)


def _scope(case):
    _object(case, ("case_id", "policy_id", "model_id", "model_version",
                   "contract_id", "artifact_sha256", "policy_sha256", "status",
                   "evidence_status", "review_ids", "evidence",
                   "governance_head", "monitoring_head", "expires_at"))
    for field in ("case_id", "policy_id"):
        identifier(case[field], field)
    for field in ("model_id", "model_version"):
        _label(case[field], field)
    for field in ("contract_id", "artifact_sha256", "policy_sha256"):
        _hash(case[field])
    if case["status"] not in _CASE_STATES or case["evidence_status"] not in ("pass", "blocked", "fail"):
        raise EvidenceBundleError("Invalid case status")
    _head(case["governance_head"])
    _head(case["monitoring_head"])
    if case["expires_at"] is not None:
        _timestamp(case["expires_at"])
    return {field: case[field] for field in
            ("case_id", "policy_id", "model_id", "model_version", "artifact_sha256")}


def _review_evidence(case, policy, reviews, allowed):
    release_policy = {k: policy[k] for k in ("policy_id", "rules", "min_samples",
                      "min_attribution_coverage", "min_assurance_coverage")}
    expected_release_policy_hash = digest(release_policy)
    ids = case["review_ids"]
    if not isinstance(ids, list) or not 1 <= len(ids) <= 100 or any(not isinstance(x, str) for x in ids):
        raise EvidenceBundleError("Invalid case review identities")
    for review_id in ids:
        identifier(review_id, "review")
    if len(ids) != len(set(ids)):
        raise EvidenceBundleError("Duplicate case review identity")
    if not isinstance(reviews, list) or len(reviews) > len(ids):
        raise EvidenceBundleError("Invalid monitoring review collection")
    seen = set()
    if not isinstance(case["evidence"], list):
        raise EvidenceBundleError("Invalid case review references")
    summaries = {}
    for summary in case["evidence"]:
        _object(summary, ())
        # Workflow snapshots use review_id or job_id, never an observation ID.
        key = summary.get("review_id", summary.get("job_id"))
        if not isinstance(key, str) or key not in ids or key in summaries:
            raise EvidenceBundleError("Invalid case review summary identity")
        summaries[key] = summary
    for review in reviews:
        _object(review, ("event_id", "report", "decision", "evidence_head", "event_head"), exact=True)
        event = review["event_id"]
        if not isinstance(event, str) or not event.startswith("review:"):
            raise EvidenceBundleError("Not a monitoring review event")
        job = event[7:]
        if job in seen or job not in summaries:
            raise EvidenceBundleError("Unbound or duplicate monitoring review")
        seen.add(job)
        report, decision = review["report"], review["decision"]
        _object(report, ("metadata", "metrics"))
        meta = report["metadata"]
        _object(meta, ("kind", "contract", "contract_id", "current", "evidence_head"))
        if meta["kind"] != "monitoring_comparison" or meta["contract_id"] != case["contract_id"]:
            raise EvidenceBundleError("Review contract mismatch")
        if (MonitoringContract(**meta["contract"]).id != case["contract_id"]
                or meta["contract"].get("model_id") != case["model_id"]
                or meta["current"].get("model_version") != case["model_version"]):
            raise EvidenceBundleError("Review model version mismatch")
        _object(decision, ("status", "report_sha256", "policy", "policy_sha256"))
        if decision["status"] not in ("pass", "fail", "blocked"):
            raise EvidenceBundleError("Invalid review policy result")
        if digest(report) != decision["report_sha256"] or digest(decision["policy"]) != decision["policy_sha256"]:
            raise EvidenceBundleError("Monitoring review digests do not match")
        evidence_head, event_head = _head(review["evidence_head"]), _head(review["event_head"])
        if event_head.sequence != evidence_head.sequence + 1 or meta["evidence_head"] != review["evidence_head"]:
            raise EvidenceBundleError("Monitoring review head mismatch")
        s = summaries[job]
        for field, expected in (("report_sha256", decision["report_sha256"]),
                                ("event_head", review["event_head"]),
                                ("evidence_head", review["evidence_head"])):
            if field not in s or s[field] != expected:
                raise EvidenceBundleError("Monitoring review is not bound to the case")
        case_head = _head(case["monitoring_head"])
        if event_head.sequence > case_head.sequence or (event_head.sequence == case_head.sequence and event_head != case_head):
            raise EvidenceBundleError("Review is newer than or conflicts with case monitoring head")
        if s.get("review_status") != decision["status"]:
            raise EvidenceBundleError("Case review status mismatch")
        if s.get("baseline") != meta.get("baseline") or s.get("current") != meta.get("current"):
            raise EvidenceBundleError("Case review window mismatch")
        if s.get("cohort") != meta["current"].get("cohort"):
            raise EvidenceBundleError("Case review cohort mismatch")
        release_decision = s.get("release_decision")
        _object(release_decision, ("status", "report_sha256", "policy", "policy_sha256"))
        if (release_decision["report_sha256"] != decision["report_sha256"]
                or digest(release_decision["policy"]) != expected_release_policy_hash
                or release_decision["policy_sha256"] != expected_release_policy_hash):
            raise EvidenceBundleError("Release policy result is not bound to review and policy")
        from .monitoring import evaluate_monitoring_policy
        for recorded, spec in ((decision, decision["policy"]), (release_decision, release_policy)):
            actual=evaluate_monitoring_policy(_report(report),policy_from_dict(spec))
            if canonical(actual)!=canonical(recorded):
                raise EvidenceBundleError("Review decision disagrees with recorded metrics")
        if allowed and s.get("late_evidence", False) is not False:
            raise EvidenceBundleError("Eligible gate lacks unchanged evidence")
        if (any(r.get("metric") == "top_k_profile_overlap" for r in policy["rules"])
                and policy.get("review_top_k") is None):
            raise EvidenceBundleError("Release policy does not pin review top_k")
        if policy.get("review_top_k") is not None and meta.get("top_k") != policy["review_top_k"]:
            raise EvidenceBundleError("Review top_k does not match release policy")
        if meta["baseline"].get("model_version") != policy["baseline_version"]:
            raise EvidenceBundleError("Review baseline does not match release policy")
        if allowed and (decision["status"] != "pass" or release_decision["status"] != "pass"):
            raise EvidenceBundleError("Eligible gate contains non-passing review")
    if set(summaries) != seen:
        raise EvidenceBundleError("Missing case-bound monitoring reviews")
    if allowed and set(ids) != seen:
        raise EvidenceBundleError("Eligible gate lacks complete monitoring reviews")
    if allowed and (len(summaries) != len(policy["required_cohorts"])
                    or {x["cohort"] for x in summaries.values()} != set(policy["required_cohorts"])):
        raise EvidenceBundleError("Eligible gate lacks exact required cohort evidence")


def _check_subgroup_aggregates(report,policy):
    """Replay the policy on the disclosed aggregates, independent of the content hash."""
    from itertools import combinations
    labels=sorted(policy["required_cohorts"])
    groups=report["groups"]
    pairs=report["comparisons"]
    if not isinstance(groups,list) or not isinstance(pairs,list) or [g["cohort"] for g in groups]!=labels:
        raise EvidenceBundleError("Inconsistent subgroup membership")
    limit=_integer(report["max_observations"],"limit",1,10000)
    keys=set(report["contract"]["keys"])
    k=_integer(report["top_k"],"top_k",1,min(len(keys),50))
    # RC11's single-cohort snapshots had no pair metrics or comparison policy.
    if len(labels)==1 and set(report["policy"])=={"min_samples"}:
        minimum=_integer(report["policy"]["min_samples"],"minimum",2,limit)
        _integer(groups[0]["sample_count"],"samples",minimum,limit)
        if pairs: raise EvidenceBundleError("Unexpected single-cohort comparison")
        return
    if len(labels)<2: raise EvidenceBundleError("Comparison requires two distinct groups")
    spec=SubgroupPolicy(**report["policy"])
    eligible=set()
    for g in groups:
        count=_integer(g["sample_count"],"count",0,limit)
        nz=_integer(g["nonzero_count"],"nonzero",0,count)
        coverage=nz/count if count else None
        blockers=[]
        if count<spec.min_samples: blockers.append("insufficient_observations")
        if nz<spec.min_samples: blockers.append("insufficient_nonzero_attributions")
        if coverage is None or coverage<spec.min_attribution_coverage: blockers.append("insufficient_attribution_coverage")
        if canonical(g["attribution_coverage"])!=canonical(coverage) or g["blockers"]!=blockers or g["status"]!=("blocked" if blockers else "eligible"):
            raise EvidenceBundleError("Inconsistent subgroup eligibility")
        if blockers:
            if g["top_features"]!=[] or g["evidence_sha256"] is not None:
                raise EvidenceBundleError("Blocked cohort must suppress features")
            continue
        eligible.add(g["cohort"])
        _hash(g["evidence_sha256"])
        features=g["top_features"]
        names={f["feature"] for f in features}
        if len(features)!=k or len(names)!=k or not names<=keys:
            raise EvidenceBundleError("Invalid subgroup feature identity")
        for f in features:
            magnitude=_unit(f["magnitude_share"],"magnitude")
            _unit(f["top_k_membership"],"membership")
            if type(f["signed_share"]) not in (float,int) or abs(f["signed_share"])>magnitude+1e-12:
                raise EvidenceBundleError("Invalid signed share")
        if math.fsum(f["magnitude_share"] for f in features)>1+1e-12:
            raise EvidenceBundleError("Out-of-range aggregate shares")
    expected=list(combinations(labels,2))
    if [(p["left_cohort"],p["right_cohort"]) for p in pairs]!=expected:
        raise EvidenceBundleError("Missing, duplicate or misordered subgroup comparisons")
    def aggregate(statuses):
        return "blocked" if "blocked" in statuses else "fail" if "fail" in statuses else "pass"
    for p in pairs:
        measured={p["left_cohort"],p["right_cohort"]}<=eligible
        metrics=p["metrics"]
        if set(metrics)!=set(_METRICS): raise EvidenceBundleError("Missing comparison metric")
        for m in metrics.values():
            if measured:
                _unit(m["value"],"metric")
                if m["status"]!="measured": raise EvidenceBundleError("Metric status mismatch")
            elif m!={"status":"unavailable","value":None}:
                raise EvidenceBundleError("Blocked pair exposed measurements")
        checks=_checks(metrics,spec)
        if canonical(p["checks"])!=canonical(checks) or p["status"]!=aggregate({c["status"] for c in checks}):
            raise EvidenceBundleError("Subgroup decision mismatch")
        diffs=p["top_feature_differences"]
        names={f["feature"] for f in diffs}
        if len(diffs)!=(min(_TOP_DIFFERENCES,len(keys)) if measured else 0) or len(names)!=len(diffs) or not names<=keys:
            raise EvidenceBundleError("Invalid comparison features")
        for f in diffs:
            for side in ("left","right"):
                share=_unit(f[side+"_share"],"feature share")
                if abs(f[side+"_signed_share"])>share+1e-12:
                    raise EvidenceBundleError("Invalid signed comparison")
            if not math.isclose(f["right_share"]-f["left_share"],f["share_delta"],abs_tol=1e-12):
                raise EvidenceBundleError("Invalid subgroup delta")
    if aggregate({p["status"] for p in pairs})!=report["status"]:
        raise EvidenceBundleError("Subgroup status mismatch")


def _subgroup_evidence(case, policy, subgroups, allowed):
    if not isinstance(subgroups, list) or len(subgroups) > 20:
        raise EvidenceBundleError("Invalid subgroup evidence collection")
    snapshot = case.get("subgroup")
    # The governance snapshot may include no subgroup policy, a single report
    # or a list of reports. Do not silently drop case-bound subgroup evidence.
    expected = [] if snapshot is None else snapshot if isinstance(snapshot, list) else [snapshot]
    if canonical(expected) != canonical(subgroups):
        raise EvidenceBundleError("Subgroup evidence does not match the governance case")
    if len(subgroups)>1:
        raise EvidenceBundleError("Expected one subgroup snapshot")
    for report in subgroups:
        if report == {"status": "blocked", "reason": "incomplete_or_stale_evidence"}:
            if allowed or case["evidence_status"] != "blocked" or policy.get("subgroup") is None:
                raise EvidenceBundleError("Subgroup unavailable marker inconsistent with the release case")
            continue  # Explicitly unavailable, never treated as a report/measurement.
        _object(report, ("schema_version", "kind", "status", "contract_id", "contract",
                         "model_version", "start", "end", "policy", "groups",
                         "comparisons", "evidence_head", "report_sha256", "top_k", "max_observations"))
        if (report["kind"] != "subgroup_explanation_assurance"
                or type(report["schema_version"]) is not int or report["schema_version"] != 1
                or report["contract_id"] != case["contract_id"]
                or MonitoringContract(**report["contract"]).id != case["contract_id"]
                or report["model_version"] != case["model_version"]
                or report["contract"].get("model_id") != case["model_id"]):
            raise EvidenceBundleError("Subgroup contract or release scope mismatch")
        if report["status"] not in ("pass", "fail", "blocked"):
            raise EvidenceBundleError("Invalid subgroup policy result")
        if digest({k: v for k, v in report.items() if k != "report_sha256"}) != report["report_sha256"]:
            raise EvidenceBundleError("Subgroup report digest mismatch")
        if _head(report["evidence_head"]) != _head(case["monitoring_head"]):
            raise EvidenceBundleError("Subgroup report does not match case monitoring anchor")
        spec = policy.get("subgroup")
        if (spec is None or report["policy"] != spec["policy"]
                or report["max_observations"] != spec["max_observations"]
                or report["top_k"] != (spec["top_k"] if spec["top_k"] is not None
                                       else min(3, len(report["contract"]["keys"])))):
            raise EvidenceBundleError("Subgroup policy does not match release case")
        if any(utc(summary["current"]["start"]) != utc(report["start"])
               or utc(summary["current"]["end"]) != utc(report["end"]) for summary in case["evidence"]):
            raise EvidenceBundleError("Subgroup report window differs from current review windows")
        _check_subgroup_aggregates(report,policy)
        if allowed:
            if report["status"] != "pass":
                raise EvidenceBundleError("Eligible gate contains non-passing subgroup assurance")
            if {g["cohort"] for g in report["groups"]} != set(policy["required_cohorts"]):
                raise EvidenceBundleError("Subgroup report lacks required cohorts")


def _validate_sections(sections, issued_at, expires_at):
    _object(sections, _SECTIONS, exact=True)
    case, policy, gate = sections["case"], sections["policy"], sections["release_gate"]
    scope = _scope(case)
    _object(policy, ("policy_id", "model_id", "contract_id", "baseline_version",
                     "required_cohorts", "rules", "min_samples", "min_attribution_coverage",
                     "min_assurance_coverage"))
    if (policy["policy_id"] != case["policy_id"] or policy["model_id"] != case["model_id"]
            or policy["contract_id"] != case["contract_id"] or digest(policy) != case["policy_sha256"]):
        raise EvidenceBundleError("Policy does not match release case")
    cohorts = policy["required_cohorts"]
    if (not isinstance(cohorts, list) or not 1 <= len(cohorts) <= 32
            or any(not isinstance(c, str) for c in cohorts) or len(cohorts) != len(set(cohorts))):
        raise EvidenceBundleError("Invalid release policy cohorts")
    _object(gate, (*scope, "allowed", "reason", "checked_at", "case_status",
                   "expires_at", "governance_head", "monitoring_head", "verified_monitoring_head"))
    for field, expected in scope.items():
        if gate[field] != expected:
            raise EvidenceBundleError("Release gate scope mismatch")
    if type(gate["allowed"]) is not bool or gate["case_status"] != case["status"]:
        raise EvidenceBundleError("Gate status does not match case")
    _label(gate["reason"], "reason", 1024)
    for field in ("governance_head", "monitoring_head", "expires_at"):
        if gate[field] != case[field]:
            raise EvidenceBundleError("Stale or incompatible release gate snapshot")
    monitoring = _head(gate["monitoring_head"])
    verified_monitoring = _head(gate["verified_monitoring_head"])
    if (verified_monitoring.sequence < monitoring.sequence
            or (verified_monitoring.sequence == monitoring.sequence and verified_monitoring != monitoring)):
        raise EvidenceBundleError("Verified monitoring anchor cannot precede or conflict with case anchor")
    checked_at = _timestamp(gate["checked_at"])
    if not issued_at - timedelta(seconds=_MAX_GATE_AGE) <= checked_at <= issued_at:
        raise EvidenceBundleError("Release gate must have been checked immediately before issuance")
    if gate["allowed"]:
        if case["status"] != "approved" or case["evidence_status"] != "pass" or case["expires_at"] is None:
            raise EvidenceBundleError("Release case is not eligible")
        approvals = case.get("approvals")
        _integer(policy["approval_quorum"], "approval_quorum", 1, 10)
        if not isinstance(approvals, list) or len(approvals) < policy["approval_quorum"]:
            raise EvidenceBundleError("Release approval quorum not satisfied")
        principals = []
        for approval in approvals:
            _object(approval, ("principal", "decision"))
            _label(approval["principal"], "approver", 128)
            if approval["decision"] != "approve" or approval["principal"] == case["submitted_by"]:
                raise EvidenceBundleError("Invalid release approver")
            principals.append(approval["principal"])
        if len(set(principals)) != len(principals):
            raise EvidenceBundleError("Duplicate release approver")
        if expires_at > _timestamp(case["expires_at"]):
            raise EvidenceBundleError("Bundle cannot outlive release approval")
    _review_evidence(case, policy, sections["monitoring_reviews"], gate["allowed"])
    if gate["allowed"] and policy.get("subgroup") is not None and not sections["subgroup_assurance"]:
        raise EvidenceBundleError("Eligible gate lacks required subgroup evidence")
    _subgroup_evidence(case, policy, sections["subgroup_assurance"], gate["allowed"])
    return scope


def _signed_bytes(bundle):
    header = {k: v for k, v in bundle.items() if k != "signature"}
    header["signature"] = {"algorithm": bundle["signature"]["algorithm"],
                           "key_id": bundle["signature"]["key_id"]}
    return canonical(header).encode("utf-8")


def verify_bundle(bundle, *, trusted_keys: Mapping, expected_tenant=None,
                  expected_case_id=None, expected_model_id=None, expected_model_version=None,
                  expected_artifact_sha256=None, expected_policy_id=None, expected_policy_sha256=None, now=None):
    """Verify a signed bounded envelope against an external key trust store.

    This checks its signature, semantics, evidence digests, optional expected
    scope and validity interval. It does not query the issuer for revocation
    nor prove that the monitoring ledger has not advanced.
    """
    serialization, _, public_type, invalid_signature = _crypto()
    if isinstance(bundle, (str, bytes)):
        bundle = _strict_json(bundle)
    bundle = _normalize(bundle)
    try:
        _object(bundle, ("schema", "schema_version", "manifest", "evidence", "signature"), exact=True)
        if bundle["schema"] != _SCHEMA or type(bundle["schema_version"]) is not int or bundle["schema_version"] != _VERSION:
            raise EvidenceBundleError("Unsupported bundle schema")
        sig = bundle["signature"]
        _object(sig, ("algorithm", "key_id", "value"), exact=True)
        if sig["algorithm"] != "Ed25519":
            raise EvidenceBundleError("Unsupported signature scheme")
        kid = identifier(sig["key_id"], "signer key")
        if not isinstance(trusted_keys, Mapping) or kid not in trusted_keys:
            raise EvidenceBundleError("Untrusted signer")
        key = trusted_keys[kid]
        if isinstance(key, bytes):
            if len(key) > 16384:
                raise EvidenceBundleError("Public key too large")
            key = serialization.load_pem_public_key(key)
        if not isinstance(key, public_type):
            raise EvidenceBundleError("Expected trusted Ed25519 public key")
        value = sig["value"]
        if not isinstance(value, str) or len(value) != 86:
            raise EvidenceBundleError("Malformed signature")
        decoded = base64.b64decode(value + "==", altchars=b"-_", validate=True)
        if len(decoded) != 64 or base64.urlsafe_b64encode(decoded).decode("ascii").rstrip("=") != value:
            raise EvidenceBundleError("Noncanonical signature")
        try:
            key.verify(decoded, _signed_bytes(bundle))
        except invalid_signature as exc:
            raise EvidenceBundleError("Evidence signature verification failed") from exc
        manifest = bundle["manifest"]
        _object(manifest, ("tenant", "case_id", "policy_id", "model_id", "model_version",
                           "artifact_sha256", "case_status", "gate_allowed", "issued_at",
                           "expires_at", "section_sha256"), exact=True)
        _label(manifest["tenant"], "tenant", 128)
        issued, expiry = _timestamp(manifest["issued_at"]), _timestamp(manifest["expires_at"])
        at = _instant(now)
        if not issued <= at < expiry or not timedelta(0) < expiry - issued <= timedelta(seconds=_MAX_AGE):
            raise EvidenceBundleError("Evidence bundle not currently valid")
        scope = _validate_sections(bundle["evidence"], issued, expiry)
        if any(manifest[k] != v for k, v in scope.items()):
            raise EvidenceBundleError("Manifest release scope mismatch")
        if (manifest["case_status"] != bundle["evidence"]["case"]["status"]
                or type(manifest["gate_allowed"]) is not bool
                or manifest["gate_allowed"] != bundle["evidence"]["release_gate"]["allowed"]):
            raise EvidenceBundleError("Manifest status mismatch")
        expected_digests = {k: digest(v) for k, v in bundle["evidence"].items()}
        if manifest["section_sha256"] != expected_digests:
            raise EvidenceBundleError("Evidence section digest mismatch")
        for k, expected in (("tenant", expected_tenant), ("case_id", expected_case_id),
                            ("model_id", expected_model_id), ("model_version", expected_model_version),
                            ("artifact_sha256", expected_artifact_sha256), ("policy_id", expected_policy_id)):
            if expected is not None and manifest[k] != expected:
                raise EvidenceBundleError("Unexpected evidence release scope")
        if expected_policy_sha256 is not None:
            _hash(expected_policy_sha256)
            if bundle["evidence"]["case"]["policy_sha256"] != expected_policy_sha256:
                raise EvidenceBundleError("Unexpected release policy digest")
        return bundle
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, binascii.Error) as exc:
        if isinstance(exc, EvidenceBundleError):
            raise
        raise EvidenceBundleError("Invalid release evidence") from exc


def verify_release_receipt(bundle, *, trusted_keys, expected_tenant,
                           expected_case_id, expected_model_id, expected_model_version,
                           expected_artifact_sha256, expected_policy_id=None, expected_policy_sha256=None, now=None):
    """Prepare an external-governor receipt from a verified eligible snapshot.

    Every scope field must be pinned by the caller. This is not a bearer
    authorization or anti-replay permit; the receiving governor must check
    current status, revocation, policy/version, and its own authorization.
    """
    for value in (expected_tenant, expected_case_id, expected_model_id, expected_model_version):
        _label(value, "expected release scope")
    _hash(expected_artifact_sha256)
    verified = verify_bundle(
        bundle, trusted_keys=trusted_keys, expected_tenant=expected_tenant,
        expected_case_id=expected_case_id, expected_model_id=expected_model_id,
        expected_model_version=expected_model_version,
        expected_artifact_sha256=expected_artifact_sha256, expected_policy_id=expected_policy_id,
        expected_policy_sha256=expected_policy_sha256, now=now,
    )
    m = verified["manifest"]
    if not m["gate_allowed"] or m["case_status"] != "approved":
        raise EvidenceBundleError("Signed snapshot is not release-eligible")
    gate = verified["evidence"]["release_gate"]
    return {"schema": "openassure.release-assurance-receipt", "schema_version": 1,
            **{k: m[k] for k in ("tenant", "case_id", "policy_id", "model_id",
                                 "model_version", "artifact_sha256", "issued_at", "expires_at")},
            "policy_sha256": verified["evidence"]["case"]["policy_sha256"],
            "bundle_sha256": digest(verified), "signer_key_id": verified["signature"]["key_id"],
            "governance_head": gate["governance_head"], "monitoring_head": gate["monitoring_head"],
            "verified_monitoring_head": gate["verified_monitoring_head"],
            "release_eligible_at_issuance": True, "live_authorization": False,
            "requires_live_gate_and_revocation_check": True}
