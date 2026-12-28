"""Opt-in private notebooks and bounded classifier diagnostics for Studio."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time
from typing import Annotated
import uuid

from fastapi import HTTPException, Request
from pydantic import Field, StrictInt

from ..core import score
from .web import Cell, Explain, Global, Wire, Target

Title = Annotated[str, Field(min_length=1, max_length=96)]


class Named(Wire):
    title: Title
    note: str = Field(default="", max_length=1200)
    model_id: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=128)


class Dataset(Named):
    data: Global


class Snapshot(Named):
    data: Explain


class CohortRow(Wire):
    group: str = Field(min_length=1, max_length=64)
    outcome: StrictInt = Field(ge=0, le=1)
    values: dict[str, Cell]


class CohortRequest(Wire):
    rows: list[CohortRow] = Field(min_length=10, max_length=200)
    threshold: float = Field(default=0.5, gt=0, lt=1)
    target: Target


def cohort_metrics(binding, body):
    import pandas as pd

    if binding.task != "classification":
        raise ValueError("Only classifiers")
    binding._target(body.target)
    groups = {}
    for idx, row in enumerate(body.rows):
        label = row.group.strip()
        if not label or label != row.group or not label.isprintable():
            raise ValueError("Invalid group")
        groups.setdefault(label, []).append(idx)
    if not 2 <= len(groups) <= 10 or min(map(len, groups.values())) < 5:
        raise ValueError("Require 2–10 groups of at least five rows")
    frame = pd.concat(
        [binding._frame(row.values) for row in body.rows], ignore_index=True
    )
    with binding.lock:
        scores = score(binding.adapter, frame, body.target)
    stats = []
    for name, indices in groups.items():
        n = len(indices)
        positives = sum(body.rows[i].outcome for i in indices)
        chosen = [i for i in indices if scores[i] >= body.threshold]
        tp = sum(body.rows[i].outcome for i in chosen)
        fp = len(chosen) - tp
        stats.append(
            dict(
                group=name,
                count=n,
                selected=len(chosen),
                observed_positive=positives,
                selection_rate=len(chosen) / n,
                true_positive_rate=tp / positives if positives else None,
                false_positive_rate=fp / (n - positives) if n > positives else None,
                false_negatives=positives - tp,
                false_positives=fp,
                small_sample=n < 30,
            )
        )
    gaps = {}
    for key in ("selection_rate", "true_positive_rate", "false_positive_rate"):
        rates = [s[key] for s in stats]
        gaps[key] = None if None in rates else max(rates) - min(rates)
    return dict(
        groups=stats,
        gaps=gaps,
        target=body.target,
        threshold=body.threshold,
        limitations=[
            "Descriptive rates on supplied rows. No causal, fairness or compliance verdict."
        ],
    )


class Shelf:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(self.connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS items(
                tenant TEXT NOT NULL, owner TEXT NOT NULL, id TEXT NOT NULL,
                kind TEXT NOT NULL, title TEXT NOT NULL, model_id TEXT NOT NULL,
                version TEXT NOT NULL, created REAL NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(tenant,owner,id))""")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def put(self, p, kind, body, result):
        if not body.title.strip() or not body.title.isprintable():
            raise ValueError("Enter a title")
        payload = json.dumps(
            dict(note=body.note, data=body.data.model_dump(), result=result),
            allow_nan=False,
        )
        if len(payload) > 524288:
            raise HTTPException(413, "item_too_large")
        key = uuid.uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if (
                db.execute(
                    "SELECT count(*) FROM items WHERE tenant=? AND owner=?",
                    (p.tenant, p.principal),
                ).fetchone()[0]
                >= 100
            ):
                raise HTTPException(409, "library_full")
            db.execute(
                "INSERT INTO items VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    p.tenant,
                    p.principal,
                    key,
                    kind,
                    body.title.strip(),
                    body.model_id,
                    body.version,
                    time.time(),
                    payload,
                ),
            )
        return {"id": key}

    def entries(self, p):
        with closing(self.connect()) as db:
            return [
                dict(row)
                for row in db.execute(
                    """SELECT id,kind,title,model_id,version,created FROM items
                WHERE tenant=? AND owner=? ORDER BY created DESC""",
                    (p.tenant, p.principal),
                )
            ]

    def item(self, p, key, remove=False):
        args = (p.tenant, p.principal, key)
        with closing(self.connect()) as db, db:
            if remove:
                db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                """SELECT id,kind,title,model_id,version,created,payload FROM items
                WHERE tenant=? AND owner=? AND id=?""",
                args,
            ).fetchone()
            if row is None:
                raise HTTPException(404, "unknown_item")
            if remove:
                db.execute(
                    "DELETE FROM items WHERE tenant=? AND owner=? AND id=?", args
                )
                return {"deleted": key}
            data = dict(row)
            return {**json.loads(data.pop("payload")), **data}


def install_workspace(app, binding, log, path, read, explain, ingest):
    shelf = Shelf(path) if path is not None else None

    def library():
        if shelf is None:
            raise HTTPException(403, "storage_disabled")
        return shelf

    def audit(p, operation, subject):
        # Titles and notes are private. Record opaque identifiers only.
        log(p, operation, subject)

    @app.post("/v1/models/{model_id}/{version}/cohorts")
    def compare_groups(
        model_id: str, version: str, body: CohortRequest, request: Request, p=explain
    ):
        result = cohort_metrics(binding(p.tenant, model_id, version), body)
        audit(p, "cohorts.computed", request.state.request_id)
        return result

    @app.get("/v1/studio/items")
    def list_items(p=read, permission=explain):
        return {
            "enabled": shelf is not None,
            "items": shelf.entries(p) if shelf else [],
        }

    @app.post("/v1/studio/datasets", status_code=201)
    def save_data(body: Dataset, p=read, permission=explain, writer=ingest):
        storage = library()
        model = binding(p.tenant, body.model_id, body.version)
        model._target(body.data.target)
        for row in body.data.rows:
            model._frame(row)
        saved = storage.put(p, "dataset", body, None)
        audit(p, "dataset.saved", saved["id"])
        return saved

    @app.post("/v1/studio/cases", status_code=201)
    def save_case(body: Snapshot, request: Request, p=read, permission=explain):
        storage = library()
        model = binding(p.tenant, body.model_id, body.version)
        result = model.explain(
            **body.data.model_dump(), report_id=request.state.request_id
        )
        audit(p, "explanation.computed", request.state.request_id)
        saved = storage.put(p, "case", body, result)
        audit(p, "case.saved", saved["id"])
        return saved

    @app.get("/v1/studio/items/{key}")
    def load(key: str, p=read, permission=explain):
        return library().item(p, key)

    @app.delete("/v1/studio/items/{key}")
    def remove(key: str, p=read, permission=explain):
        removed = library().item(p, key, True)
        audit(p, "item.deleted", key)
        return removed
