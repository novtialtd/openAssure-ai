"""Explain many cases, then show what the model relies on and what its decisions came down to."""
from __future__ import annotations

from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import overview_views as pages
from .case import Case, _adapter
from .core import frame, score
from .tables import align, category_columns, check_numbers, pick_background

MIN_CASES, MAX_CASES = 20, 500
_SHUFFLES, _RESAMPLES, _MOST_SHUFFLED = 20, 100, 2000


def explore_all(model, background, cases, *, target, limit=None, actual=None, max_cases=200, encode=None, output="logits",
                classes=None, labels=None, outcome=None, noun="case", above=None, below=None, name=None):
    """Set up many cases to explain together.

    Args:
        model: A fitted classifier, a PyTorch network or an adapter.
        background: Past cases to compare with. Up to 200 are picked at random.
        cases: The cases to explain, at least 20.
        target: The answer whose chance is explained.
        limit: The chance at which the decision changes. Main reasons need it.
        actual: What really happened to each case, in the same order. Permutation importance needs it, and uses up to 2,000 cases.
        max_cases: The most cases to explain. They are picked at random.
        encode: For a network, a function that turns a table into its inputs.
        output: For a network, whether it returns ``"logits"`` or ``"probabilities"``.
        classes: For a network, the names of its answers, in order.
        labels: Names to show for the columns.
        outcome: What the chance is of, such as ``"missed payments"``.
        noun: What a case is, such as ``"applicant"``.
        above: The decision at or above the limit, such as ``"Declined"``.
        below: The decision below the limit, such as ``"Approved"``.
        name: What the model is, such as ``"loan model"``.

    Returns:
        An :class:`Overview`.
    """
    return Overview(_adapter(model, frame(background), target, encode, output, classes), background, cases, target=target,
                    limit=limit, actual=actual, max_cases=max_cases, labels=labels, outcome=outcome, noun=noun,
                    above=above, below=below, name=name)


def _auc(happened, scores):
    """Ranking accuracy for each row of ``scores``, counting ties as half."""
    yes = int(happened.sum())
    ranks = rankdata(scores, axis=1)[:, happened].sum(axis=1)
    return (ranks - yes * (yes + 1) / 2) / (yes * (len(happened) - yes))


class Overview:
    """Many cases and their explanations. Each result is worked out once and then reused."""

    def __init__(self, adapter, background, cases, *, target, limit=None, actual=None, max_cases=200, labels=None,
                 outcome=None, noun="case", above=None, below=None, name=None):
        background, cases = frame(background), frame(cases)
        if background.empty or set(cases.columns) != set(background.columns):
            raise ValueError("cases must have the same columns as the background")
        if len(cases) < MIN_CASES:
            raise ValueError(f"An overview needs at least {MIN_CASES} cases; use explore for one case")
        if type(max_cases) is not int or not MIN_CASES <= max_cases <= MAX_CASES:
            raise ValueError(f"max_cases must be between {MIN_CASES} and {MAX_CASES}")
        self.index = cases.index
        background, table = (t.reset_index(drop=True) for t in align(background, background, cases[list(background.columns)]))
        words = set(category_columns(background, table))
        check_numbers(table, words)
        self._first = Case(adapter, background, table.iloc[[0]], target=target, limit=limit, labels=labels, outcome=outcome,
                           noun=noun, above=above, below=below)
        self._first.words = words
        self.cases, self.name = table, str(name or "model")
        self.happened = None if actual is None else self._check(actual, target)
        self.used = pick_background(table, max_cases)
        self.chances = np.asarray(score(adapter, self.used, target), dtype=float)
        self._made, self._answers, self._shuffled = None, {}, None

    def _check(self, actual, target):
        actual = pd.Series(np.asarray(actual, dtype=object).ravel())
        if len(actual) != len(self.cases) or actual.isna().any():
            raise ValueError("actual must give what happened to every case, in the same order")
        happened = np.array([value == target for value in actual], dtype=bool)
        if min(happened.sum(), (~happened).sum()) < 10:
            raise ValueError(f"actual needs at least 10 cases that were {target!r} and 10 that were not")
        return happened

    def __getattr__(self, name):
        # The wording and settings are the same for every case.
        if name in ("adapter", "target", "limit", "features", "labels", "outcome", "noun", "above", "below",
                    "named_decision", "words", "method", "background"):
            return getattr(self._first, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _case(self, place):
        one = copy(self._first)
        one.row = self.used.iloc[[place]].reset_index(drop=True)
        one.chance = float(self.chances[place])
        one._found, one._skipped, one._repeats, one._swapped = {}, {}, {}, None
        return one

    def _each(self, items, work, doing):
        """Run ``work`` on each item. Say how long it will take when that is more than a little while."""
        start, results = perf_counter(), []
        for item in items:
            results.append(work(item))
            if len(results) == 3:
                left = (perf_counter() - start) / 3 * (len(items) - 3)
                if left > 20:
                    print(f"{doing}: {f'about {left / 60:.0f} minutes' if left > 90 else f'about {left:.0f} seconds'}.", flush=True)
        return results

    def _explained(self):
        if self._made is None:
            made = [self._case(i) for i in range(len(self.used))]
            self._each(made, lambda c: c.explanation(), f"Explaining {len(made)} {pages.many(self.noun)}")
            self._made = made
        return self._made

    def _contributions(self):
        return pd.DataFrame([c.explanation().values for c in self._explained()], columns=self.features)

    def _permutation(self):
        """How much worse the model ranks the cases when one detail is shuffled between them."""
        if self._shuffled is None:
            table = pick_background(self.cases, _MOST_SHUFFLED)
            rng, y = np.random.default_rng(0), self.happened[table.index]
            table = table.reset_index(drop=True)
            auc = float(_auc(y, score(self.adapter, table, self.target)[None])[0])
            after = {}
            for f in self.features:
                tries = []
                for _ in range(_SHUFFLES):
                    changed = table.copy()
                    changed[f] = table[f].iloc[rng.permutation(len(table))].reset_index(drop=True)
                    tries.append(score(self.adapter, changed, self.target))
                after[f] = np.array(tries)
            drop = {f: auc - float(_auc(y, after[f]).mean()) for f in self.features}
            # Ask the same question of resampled cases, to see which places in the order can be trusted.
            yes, no, again = np.flatnonzero(y), np.flatnonzero(~y), {f: [] for f in self.features}
            for _ in range(_RESAMPLES):
                rows = np.concatenate([rng.choice(yes, len(yes)), rng.choice(no, len(no))])
                for f in self.features:
                    again[f].append(-_auc(y[rows], after[f][:, rows]).mean())
            self._shuffled = auc, drop, {f: np.array(v) for f, v in again.items()}, len(table)
        return self._shuffled

    def relies_on(self, plot=None, method=None):
        """Which details matter most.

        Args:
            plot: ``"bars"`` or ``"every_case"``. Name one to see only that plot.
            method: The method the overview uses, or ``"permutation"``, which needs ``explore_all(..., actual=...)``.

        Returns:
            A :class:`View`.
        """
        if method not in (None, self.method, "permutation"):
            raise ValueError(f'method must be "{self.method}" or "permutation" for this overview')
        if method == "permutation" and self.happened is None:
            raise ValueError("Permutation importance needs what really happened: explore_all(..., actual=outcomes)")
        if plot not in (None, "bars", "every_case") or (plot == "every_case" and method == "permutation"):
            raise ValueError("Permutation importance has one plot: bars" if method == "permutation" else "plot must be one of bars, every_case")
        methods = [method] if method else [self.method] + (["permutation"] if self.happened is not None and not plot else [])
        return pages.relies_on(self, methods, plot)

    def main_reasons(self, decision="above"):
        """The main reason for each case with one decision, and whether it holds up when asked again.

        Args:
            decision: ``"above"`` for cases at or above the limit, or ``"below"``.

        Returns:
            A :class:`View`.
        """
        if self.limit is None:
            raise ValueError("Main reasons need the limit: explore_all(..., limit=0.30)")
        if decision not in ("above", "below"):
            raise ValueError('decision must be "above" or "below"')
        if decision not in self._answers:
            made = self._explained()
            chosen = [i for i, chance in enumerate(self.chances) if (chance >= self.limit) == (decision == "above")]

            def ask(i):
                _, mains, _, result = made[i]._holds_up(self.method)
                same = mains.count(mains[0]) if mains[0] is not None else 0
                return {"case": self.index[self.used.index[i]], "chance": self.chances[i], "main_reason": mains[0],
                        "steady": result == "steady", "result": result, "same_in": f"{same} of {len(mains)}"}

            rows = self._each(chosen, ask, f"Checking {len(chosen)} main reasons")
            self._answers[decision] = pd.DataFrame(rows, columns=["case", "chance", "main_reason", "steady", "result", "same_in"])
        return pages.main_reasons(self, decision, self._answers[decision])

    def report(self, path, *, decision="above", title=None):
        """Write a page that needs no code to read."""
        reasons = None if self.limit is None else self.main_reasons(decision)
        return pages.write_report(self, Path(path), self.relies_on(), reasons, title)

    def _repr_html_(self):
        return pages.card(self)

    def __repr__(self):
        return f"<Overview: {len(self.used)} of {len(self.cases)} {pages.many(self.noun)}>"
