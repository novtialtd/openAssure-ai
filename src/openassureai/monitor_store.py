"""Local SQLite event ledger for monitoring, with transactional, hash-bound reviews."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path

from .monitoring import (MonitoringContract, MonitoringWindow, MonitoringPolicy, Observation,
                         canonical, digest, utc, compare_windows, evaluate_monitoring_policy,
                         _integer, _label, _hash)

_GENESIS = "0" * 64
_MAX_EVENT_BYTES = 16 * 1024 * 1024
_SCHEMA = (
    """CREATE TABLE events (
        seq INTEGER PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN ('observation','review')),
        event_id TEXT NOT NULL UNIQUE, recorded_at TEXT NOT NULL,
        contract_id TEXT NOT NULL, model_version TEXT, cohort TEXT, observed_at TEXT,
        payload TEXT NOT NULL, previous_sha256 TEXT NOT NULL, event_sha256 TEXT NOT NULL UNIQUE
    )""",
    """CREATE INDEX observation_window ON events
        (contract_id, kind, model_version, cohort, observed_at, seq)""",
    """CREATE TRIGGER events_no_update BEFORE UPDATE ON events BEGIN
        SELECT RAISE(ABORT, 'monitoring events are append-only'); END""",
    """CREATE TRIGGER events_no_delete BEFORE DELETE ON events BEGIN
        SELECT RAISE(ABORT, 'monitoring events are append-only'); END""",
)


class IntegrityError(RuntimeError):
    """Raised when the records were changed or do not match the head you kept."""


@dataclass(frozen=True)
class LedgerHead:
    """The position and fingerprint of the newest record. Keep a copy elsewhere to detect changes later."""

    sequence: int
    sha256: str

    def __post_init__(self):
        _integer(self.sequence, "sequence", 0, 2**63-1)
        _hash(self.sha256)
        if self.sequence == 0 and self.sha256 != _GENESIS:
            raise ValueError("Invalid genesis anchor")


@dataclass(frozen=True)
class ReviewResult:
    """A recorded comparison, with the decision and the evidence it used."""

    event_id: str
    report: dict
    decision: dict
    evidence_head: LedgerHead
    event_head: LedgerHead

    def to_dict(self):
        """The review as a dictionary."""
        return asdict(self)


def _event_hash(seq, kind, event_id, recorded_at, contract_id, model_version, cohort,
                observed_at, payload, previous_sha256):
    return digest({"schema_version": 1, "sequence": seq, "kind": kind, "event_id": event_id,
                   "recorded_at": recorded_at, "contract_id": contract_id, "model_version": model_version,
                   "cohort": cohort, "observed_at": observed_at, "payload": payload,
                   "previous_sha256": previous_sha256})


def _clock():
    return utc(datetime.now(timezone.utc))


class MonitorStore:
    """Keeps recorded explanations and reviews in one SQLite file on this computer.

    Checksums detect edits relative to a trusted external head, but are not
    signatures or protection from an administrator who can rewrite the file.
    Authentication, encryption, retention and multi-host replication are external.
    """
    def __init__(self, path, *, timeout=15.0):
        if not isinstance(path, (str, Path)) or str(path) in ("", ":memory:"):
            raise ValueError("A persistent SQLite file path is required")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 120:
            raise ValueError("Timeout must be in (0, 120]")
        self.path = Path(path).expanduser().resolve()
        self.timeout = float(timeout)
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if db.execute("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchone():
                    raise IntegrityError("Refusing to initialize an unknown nonempty database")
                for sql in _SCHEMA:
                    db.execute(sql)
                db.execute("PRAGMA user_version=1")
            elif version != 1:
                raise IntegrityError("Unsupported monitoring database schema")
            db.commit()

    @contextmanager
    def _connection(self):
        db = sqlite3.connect(str(self.path), timeout=self.timeout, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA synchronous=FULL")
            yield db
        finally:
            db.close()

    @staticmethod
    def _head(db):
        row = db.execute("SELECT seq,event_sha256 FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        return LedgerHead(row[0], row[1]) if row else LedgerHead(0, _GENESIS)

    def head(self):
        """The newest record's position and fingerprint."""
        with self._connection() as db:
            return self._head(db)

    @staticmethod
    def _decode(row):
        try:
            if len(row["payload"].encode("utf-8")) > _MAX_EVENT_BYTES:
                raise ValueError("Event too large")
            payload = json.loads(row["payload"])
            if canonical(payload) != row["payload"]:
                raise ValueError("Noncanonical payload")
            if _event_hash(row["seq"], row["kind"], row["event_id"], row["recorded_at"],
                row["contract_id"], row["model_version"], row["cohort"], row["observed_at"],
                payload, row["previous_sha256"]) != row["event_sha256"]:
                raise ValueError("Event digest mismatch")
            if row["kind"] == "observation":
                obs = Observation.from_dict(payload)
                if (obs.observation_id, obs.contract.id, obs.model_version, obs.cohort, obs.observed_at) != (
                    row["event_id"], row["contract_id"], row["model_version"], row["cohort"], row["observed_at"]):
                    raise ValueError("Observation index/payload mismatch")
            elif row["kind"] == "review":
                if row["model_version"] is not None or row["cohort"] is not None or row["observed_at"] is not None:
                    raise ValueError("Unexpected review index")
                if (payload["report"]["metadata"]["contract_id"] != row["contract_id"]
                        or payload["decision"]["report_sha256"] != digest(payload["report"])
                        or payload["decision"]["policy_sha256"] != digest(payload["decision"]["policy"])
                        or payload["evidence_head"] != {"sequence": row["seq"] - 1, "sha256": row["previous_sha256"]}):
                    raise ValueError("Review binding mismatch")
            else:
                raise ValueError("Unknown event type")
            return payload
        except (ValueError, TypeError, KeyError, OverflowError, AttributeError) as exc:
            raise IntegrityError(f"Invalid monitoring event at sequence {row['seq']}") from exc

    @classmethod
    def _verify(cls, db, expected_head=None):
        previous = LedgerHead(0, _GENESIS)
        for row in db.execute("SELECT * FROM events ORDER BY seq"):
            if row["seq"] != previous.sequence + 1 or row["previous_sha256"] != previous.sha256:
                raise IntegrityError(f"Broken monitoring chain at sequence {row['seq']}")
            cls._decode(row)
            previous = LedgerHead(row["seq"], row["event_sha256"])
        if expected_head is not None and previous != expected_head:
            raise IntegrityError("Ledger head does not match the external anchor")
        return previous

    def verify_integrity(self, *, expected_head=None):
        """Check that no record was changed. ``expected_head`` is a copy of :meth:`head` you kept elsewhere."""
        if expected_head is not None and not isinstance(expected_head, LedgerHead):
            raise TypeError("Expected LedgerHead anchor")
        with self._connection() as db:
            db.execute("BEGIN")
            result = self._verify(db, expected_head)
            db.commit()
            return result

    @classmethod
    def _append(cls, db, *, kind, event_id, contract_id, payload,
                model_version=None, cohort=None, observed_at=None):
        raw = canonical(payload)
        if len(raw.encode("utf-8")) > _MAX_EVENT_BYTES:
            raise ValueError("Monitoring event exceeds size limit")
        existing = db.execute("SELECT * FROM events WHERE event_id=?", (event_id,)).fetchone()
        if existing:
            cls._decode(existing)
            if (existing["kind"], existing["contract_id"], existing["payload"]) != (kind, contract_id, raw):
                raise ValueError("Conflicting duplicate event identity")
            return LedgerHead(existing["seq"], existing["event_sha256"])
        head = cls._head(db)
        seq, recorded = head.sequence + 1, _clock()
        event_hash = _event_hash(seq, kind, event_id, recorded, contract_id, model_version,
                                  cohort, observed_at, payload, head.sha256)
        db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   (seq, kind, event_id, recorded, contract_id, model_version, cohort, observed_at,
                    raw, head.sha256, event_hash))
        return LedgerHead(seq, event_hash)

    def record(self, observation: Observation):
        """Save one observation. Saving the same one again changes nothing."""
        if not isinstance(observation, Observation):
            raise TypeError("Expected Observation")
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            result = self._append(db, kind="observation", event_id=observation.observation_id,
                contract_id=observation.contract.id, payload=observation.to_dict(),
                model_version=observation.model_version, cohort=observation.cohort,
                observed_at=observation.observed_at)
            db.commit()
            return result

    @classmethod
    def _query(cls, db, contract, window, limit):
        if not isinstance(contract, MonitoringContract) or not isinstance(window, MonitoringWindow):
            raise TypeError("Expected MonitoringContract and MonitoringWindow")
        _integer(limit, "max_observations", 1, 100000)
        if limit * len(contract.keys) > 10_000_000:
            raise ValueError("Window/component budget exceeds 10 million cells")
        rows = db.execute("""SELECT * FROM events WHERE contract_id=? AND kind='observation'
              AND model_version=? AND cohort=? AND observed_at>=? AND observed_at<?
              ORDER BY observed_at,event_id LIMIT ?""",
            (contract.id, window.model_version, window.cohort, window.start, window.end, limit+1))
        result = []
        for row in rows:
            if len(result) == limit:
                raise ValueError("Observation limit exceeded; narrow the window")
            result.append(Observation.from_dict(cls._decode(row)))
        return result

    def query(self, contract, window, *, max_observations=10000):
        """The observations in one window."""
        with self._connection() as db:
            db.execute("BEGIN")
            result = self._query(db, contract, window, max_observations)
            db.commit()
            return result

    def compare(self, contract, baseline, current, *, top_k=3, max_observations=10000):
        """Compare two windows without recording a decision."""
        with self._connection() as db:
            db.execute("BEGIN")
            a = self._query(db, contract, baseline, max_observations)
            b = self._query(db, contract, current, max_observations)
            report = compare_windows(contract, baseline, current, a, b,
                top_k=top_k, max_observations=max_observations)
            report.metadata["evidence_head"] = asdict(self._head(db))
            db.commit()
            return report

    def review(self, review_id, contract, baseline, current, policy: MonitoringPolicy, *,
               top_k=3, max_observations=10000, expected_head=None):
        """Compare two windows, apply the policy and record the decision.

        Retrying the same review ID and request returns the original review,
        not a recomputation using later records. Use a new ID for updated evidence.
        """
        _label(review_id, "review_id")
        if not isinstance(policy, MonitoringPolicy):
            raise TypeError("Expected MonitoringPolicy")
        if not isinstance(contract, MonitoringContract) or not all(isinstance(w, MonitoringWindow) for w in (baseline,current)):
            raise TypeError("Expected a monitoring contract and windows")
        _integer(top_k, "top_k", 1, len(contract.keys))
        _integer(max_observations, "max_observations", 1, 100000)
        if expected_head is not None and not isinstance(expected_head, LedgerHead):
            raise TypeError("Expected LedgerHead anchor")
        request = {"contract_id": contract.id, "baseline": asdict(baseline),
                   "current": asdict(current), "policy": asdict(policy),
                   "top_k": top_k, "max_observations": max_observations}
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            head = self._verify(db, expected_head)
            existing = db.execute("SELECT * FROM events WHERE event_id=?", (review_id,)).fetchone()
            if existing:
                payload = self._decode(existing)
                if existing["kind"] != "review" or canonical(payload["request"]) != canonical(request):
                    raise ValueError("Conflicting duplicate event identity")
                event_head = LedgerHead(existing["seq"], existing["event_sha256"])
            else:
                a = self._query(db, contract, baseline, max_observations)
                b = self._query(db, contract, current, max_observations)
                report = compare_windows(contract, baseline, current, a, b,
                    top_k=top_k, max_observations=max_observations)
                report.metadata["evidence_head"] = asdict(head)
                decision = evaluate_monitoring_policy(report, policy)
                payload = {"schema_version": 1, "request": request, "report": report.to_dict(),
                           "decision": decision, "evidence_head": asdict(head)}
                event_head = self._append(db, kind="review", event_id=review_id,
                    contract_id=contract.id, payload=payload)
            db.commit()
            payload = json.loads(canonical(payload))
            return ReviewResult(review_id, payload["report"], payload["decision"],
                                LedgerHead(**payload["evidence_head"]), event_head)
