"""The list of decisions in Studio, and the page for each one."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from html import escape
import logging
import re
import threading
import time
from typing import Literal

import numpy as np
from fastapi import HTTPException
from fastapi.responses import HTMLResponse
from pydantic import Field, StrictInt, StrictStr

from .. import views
from ..binding import TabularBinding
from ..case import Case
from ..monitoring import canonical
from ..overview import Overview
from ..overview_views import _and, _bars, _spread, many
from ..tables import is_missing, plain
from .web import Cell, Wire

LOG = logging.getLogger("openassure.studio")
QUESTIONS = {"moved": "What moved the score?", "flip": "What would flip the decision?",
             "checks": "How was the reason checked?", "second": "Does another method agree?"}
_KEPT = 20
_FOUND = 8
_PAUSE = 1.


class One(Wire):
    """One case: its place in the list, its row in the whole table, or the values of someone new."""
    place: StrictInt | None = Field(default=None, ge=0)
    row: StrictInt | None = Field(default=None, ge=0)
    values: dict[StrictStr, Cell] | None = None


class Find(Wire):
    text: StrictStr = Field(max_length=128)


class Ask(One):
    part: Literal["claim", "moved", "flip", "checks", "second"]


def _model_id(name):
    return re.sub(r"[^A-Za-z0-9_.:-]+", "-", name).strip("-_.:")[:128] or "model"


class Decisions:
    """An overview's cases, with a verdict on each one that is worked out in the background."""

    def __init__(self, overview, models=(), change=()):
        if not isinstance(overview, Overview):
            raise TypeError("decisions must come from explore_all")
        if overview.limit is None:
            raise ValueError("Studio needs the limit to list decisions: explore_all(..., limit=0.30)")
        change = (change,) if isinstance(change, str) else tuple(change)
        words = [f for f in change if f in overview.words]
        if not set(change) <= set(overview.features) or len(set(change)) != len(change) or words:
            raise ValueError("change must name columns that hold numbers, once each")
        self.overview, self.change = overview, change
        same = [m for m in models if m.adapter is overview.adapter]
        self.covered = [[m.model_id, m.version] for m in same]
        # The form for someone new accepts what this binding accepts.
        self.form = next((m for m in same if set(m.features) == set(overview.features)
                          and any(type(t) is type(overview.target) and t == overview.target for t in m.targets)), None) or self._binding()
        self.lock = self.form.lock
        self.cases = overview._made or [overview._case(i) for i in range(len(overview.used))]
        self.everyone = [str(plain(name)) for name in overview.index]
        self.names = [self.everyone[i] for i in overview.used.index]
        self.places = {int(i): place for place, i in enumerate(overview.used.index)}
        self.claims, self.new = {}, OrderedDict()
        self._starting, self._thread = threading.Lock(), None
        self._asking, self._asked = 0, float("-inf")

    def _binding(self):
        o = self.overview
        used = o._first.used
        words = {f: sorted({plain(v) for v in o.cases[f] if not is_missing(v)}, key=str) for f in o.words}
        target = plain(o.target)
        if isinstance(target, (bool, float)) and target == int(target):
            target = int(target)  # Equal to the model's own True, False or 1.0.
        return TabularBinding(_model_id(o.name), "v1", o.adapter, used, targets=[target], categories=words,
                              allow_missing=[f for f in o.features if any(map(is_missing, o.cases[f])) or any(map(is_missing, used[f]))])

    # Verdicts

    def start(self):
        """Check every case in the background, those nearest the limit first."""
        with self._starting:
            if self._thread is None:
                self._thread = threading.Thread(target=self._check_all, name="openassure-decisions", daemon=True)
                self._thread.start()

    def wait(self, timeout=None):
        """Wait for the checks to finish. Returns whether they did."""
        self.start()
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _check_all(self):
        limit, chances = self.overview.limit, self.overview.chances
        for place in sorted(range(len(self.cases)), key=lambda i: abs(chances[i] - limit)):
            try:
                self._claim(place)
            except Exception:
                # One case that cannot be checked must not stop the others.
                LOG.warning("A case could not be checked")
                self.claims[place] = None
            # Someone who has opened a case comes first. Its page asks for one part after another.
            time.sleep(.02)
            while self._asking or time.monotonic() - self._asked < _PAUSE:
                time.sleep(.05)
        if None not in self.claims.values():
            self.overview._made = self.cases

    def _claim(self, place):
        with self.lock:
            if self.claims.get(place) is None:
                self.claims[place] = self._brief(self.cases[place])
            return self.claims[place]

    def _brief(self, case):
        view = case.check_claim()
        tries = view.data
        return {"verdict": view.verdict, "main": view.reason, "text": self._line(case, view),
                "said": view._said.rstrip("."), "says": views.VERDICTS[view.verdict], "lead": view._lead,
                "checks": view._proof, "same": int(tries.same_decision.sum()), "tries": len(tries),
                "first": None if view.reason is None else int((tries.first_reason == view.reason).sum())}

    def _line(self, case, view):
        """What the list says about one case."""
        over = case.chance >= case.limit
        if view.verdict == "too_close":
            other = case.below if over else case.above
            return f"{other} in {int((~view.data.same_decision).sum())} of {len(view.data)} tries"
        if not view.checks["points_this_way"]:
            return "Lower than average, but over the limit" if over else "Higher than average, but under the limit"
        if view.reason is None:
            return f"Tied: {views._leading_names(case, case.explanation())}"
        name = case.labels[view.reason]
        return f"{name} and {view._also}" if view.verdict == "care" else f"{name} does not hold up" if view.verdict == "do_not_say" else name

    # What the page needs

    def describe(self):
        o = self.overview
        columns = {c["name"]: c for c in self.form.describe()["columns"]}
        name = o.name[:1].upper() + o.name[1:]
        return {"name": name, "noun": o.noun, "nouns": many(o.noun), "limit": o.limit, "above": o.above, "below": o.below,
                "outcome": o.outcome, "total": len(o.cases), "models": self.covered,
                "columns": [{**columns[f], "label": o.labels[f]} for f in o.features]}

    def rows(self):
        self.start()
        return {"rows": [self._row(place) for place in range(len(self.cases))], "checked": len(self.claims)}

    def _row(self, place):
        chance, claim, checked = float(self.overview.chances[place]), self.claims.get(place), place in self.claims
        return {"place": place, "name": self.names[place], "chance": chance, "over": chance >= self.overview.limit,
                "verdict": claim["verdict"] if claim else "failed" if checked else None,
                "text": claim["text"] if claim else "This one could not be checked" if checked else ""}

    def search(self, text):
        """The cases whose name holds the text, closest first. It looks through the whole table, not only the list."""
        text, noun = " ".join(text.split()).casefold(), self.overview.noun.casefold() + " "
        text = text.removeprefix(noun)
        if not text:
            return {"found": [], "total": 0}
        hits = [(name != text, not name.startswith(text), len(name), i)
                for i, name in enumerate(map(str.casefold, self.everyone)) if text in name]
        found = [self._row(self.places[i]) if i in self.places else {"row": i, "name": self.everyone[i]}
                 for *_, i in sorted(hits)[:_FOUND]]
        return {"found": found, "total": len(hits)}

    def plots(self, over):
        """Two plots of every case with one decision, once all of them are checked."""
        if len(self.claims) < len(self.cases):
            raise HTTPException(409, "still_checking")
        o, counts = self.overview, {}
        for place, claim in self.claims.items():
            if claim and claim["main"] is not None and bool(o.chances[place] >= o.limit) == over:
                counts[claim["main"]] = counts.get(claim["main"], 0) + 1
        found = []
        if counts:
            top = sorted(counts, key=lambda f: (-counts[f], o.features.index(f)))[:6]
            found.append({"name": "Main reasons", "text": f"How many {many(o.noun)} had each main reason.",
                          "html": _bars([(o.labels[f], counts[f], str(counts[f]),
                                         f"The main reason for {counts[f]} of {sum(counts.values())} {many(o.noun)} with one.") for f in top])})
        done = [self.cases[i] for i, claim in self.claims.items() if claim]
        if done:
            moves = {f: [c.explanation().values[f] for c in done] for f in o.features}
            size = {f: 100 * float(np.mean(np.abs(moves[f]))) for f in o.features}
            top = sorted(size, key=lambda f: -size[f])[:6]
            found.append({"name": "What the model relies on",
                          "text": f"How far each detail moves the chance, on average, for all {len(done)} {many(o.noun)}.",
                          "html": _bars([(o.labels[f], size[f], f"{size[f]:.0f} points", _spread(o, moves[f])) for f in top])})
        return {"plots": found}

    # One case

    def find(self, one):
        """The case that was asked for, its place in the list if it has one, and what to call it."""
        if [one.place, one.row, one.values].count(None) != 2:
            raise ValueError("Give a place, a row or values")
        noun = self.overview.noun
        if one.place is not None:
            if one.place >= len(self.cases):
                raise HTTPException(404, "not_found")
            return self.cases[one.place], one.place, f"{noun[:1].upper()}{noun[1:]} {self.names[one.place]}"
        if one.row is not None:
            if one.row >= len(self.everyone):
                raise HTTPException(404, "not_found")
            if one.row in self.places:
                return self.find(One(place=self.places[one.row]))
            row, title = self.overview.cases.iloc[[one.row]].reset_index(drop=True), f"{noun[:1].upper()}{noun[1:]} {self.everyone[one.row]}"
            key = one.row
        else:
            row, title = self.form._frame(one.values), f"New {noun}"
            key = canonical({f: plain(row[f].iloc[0]) for f in row})
        with self.lock:
            if key not in self.new:
                f = self.overview._first
                self.new[key] = Case(f.adapter, f.background, row, target=f.target, limit=f.limit, labels=f.labels, outcome=f.outcome,
                                     noun=f.noun, above=f.above if f.named_decision else None, below=f.below)
                while len(self.new) > _KEPT:
                    self.new.popitem(last=False)
            self.new.move_to_end(key)
            return self.new[key], None, title

    def claim(self, case, place):
        if place is not None:
            return self._claim(place)
        if not hasattr(case, "_studio"):
            case._studio = self._brief(case)
        return case._studio

    @contextmanager
    def _first(self):
        """Hold the background checks back while a page is being made."""
        with self._starting:
            self._asking += 1
        try:
            with self.lock:
                yield
        finally:
            with self._starting:
                self._asking -= 1
                self._asked = time.monotonic()

    def answer(self, one, part):
        """One part of the page, as a short answer and the plots behind it."""
        case, place, title = self.find(one)
        with self._first():
            if part == "claim":
                claim = self.claim(case, place)
                return {"title": title, "decision": case.decision, "facts": self._facts(case), "said": claim["said"], "says": claim["says"],
                        "lead": claim["lead"], "moved": self._most(case)}
            return getattr(self, "_" + part)(case, place)

    @staticmethod
    def _facts(case):
        return f"{100 * case.chance:.0f}% chance of {case.outcome}. The limit is {views._limit(case)}."

    @staticmethod
    def _most(case):
        """The detail that moved the score most. This says nothing about whether it can be given as the reason."""
        values = case.explanation().values
        top = case._top_features({f: abs(v) for f, v in values.items()})
        if not abs(values[top[0]]) > 1e-12:
            return "No detail moved the chance."
        if len(top) > 1:
            return f"{_and([case.labels[f] for f in top])} moved the chance equally."
        size = 100 * values[top[0]]
        return f"{case.labels[top[0]]} {'raised' if size > 0 else 'lowered'} the chance most, by {views._signed(size)[1:]} points."

    def _moved(self, case, place):
        methods = case._available()
        return {"summary": self._most(case), "html": views.why(case, methods, None, list(case._skipped.values()))._body(False)}

    def _flip(self, case, place):
        numbers = [f for f in case.features if f not in case.words and not is_missing(case.row[f].iloc[0]) and case.background[f].nunique() > 1]
        change = [f for f in self.change if f in numbers]
        if not (change if self.change else numbers):
            return {"summary": f"This {case.noun} has no number here that can be changed.", "html": ""}
        view = case.tipping_points(*change)
        return {"summary": view.summary, "html": view._body(False)}

    def _checks(self, case, place):
        claim = self.claim(case, place)
        tries, first = claim["tries"], claim["first"]
        text = f"We asked {tries} times. Same decision in {claim['same']} of {tries}"
        if claim["same"] == tries and first is not None:
            text += f", same first reason in {first} of {tries}"
        return {"summary": text + ".", "html": f"<div class='cl'>{claim['checks']()}</div>"}

    def _second(self, case, place):
        others = [m for m in case._available() if m != case.method]
        if not others:
            return {"summary": f"No second method suits this {case.noun}.", "html": ""}
        view = case.second_opinion(case.method, "lime" if "lime" in others else others[0])
        return {"summary": view.summary, "html": view._body(False)}

    def report(self, one):
        """The page for one case, as one file that opens without Studio."""
        case, place, title = self.find(one)
        claim = self.answer(one, "claim")
        parts = "".join(f"<section><h2>{QUESTIONS[part]}</h2>{answer['html'] or '<p>' + escape(answer['summary']) + '</p>'}</section>"
                        for part in QUESTIONS for answer in [self.answer(one, part)])
        rows = [[escape(case.labels[f]), escape(views.show(case.row[f].iloc[0]))] for f in case.features]
        about = (f"<section><h2>About this report</h2><p>It describes how the model behaves. It does not prove what causes {escape(case.outcome)}. "
                 f"{escape(views._compared(case))}</p><details><summary>The details of this {escape(case.noun)}</summary>{views._table(['Detail', 'Value'], rows)}"
                 "</details><p class='note'>Made with OpenAssure AI</p></section>")
        head = (f"<p class='q'>{escape(self.describe()['name'])}</p><h1>{escape(title)}</h1><p class='lead'><b>{escape(case.decision)}.</b> {escape(claim['facts'])}</p>"
                f"<div class='cl'><div class='claim'><p>Can you say “{escape(claim['said'])}”?</p><p class='verd'>{claim['says']}</p><p>{escape(claim['lead'])}</p></div></div>")
        return views._page(f"{title}: {case.decision}", head + parts + about)


def install_decisions(app, decisions, access):
    """Add the pages of the list and of each decision."""
    @app.get("/v1/decisions")
    def rows(p=access):
        return decisions.rows()

    @app.get("/v1/decisions/plots/{side}")
    def plots(side: Literal["above", "below"], p=access):
        return decisions.plots(side == "above")

    @app.post("/v1/decisions/find")
    def find(body: Find, p=access):
        return decisions.search(body.text)

    @app.post("/v1/decisions/answer")
    def answer(body: Ask, p=access):
        return decisions.answer(body, body.part)

    @app.post("/v1/decisions/report")
    def report(body: One, p=access):
        return HTMLResponse(decisions.report(body))
