"""Explain one case once, then look at it from different angles."""
from __future__ import annotations

from importlib.util import find_spec
from math import floor, isclose, log10

import numpy as np
import pandas as pd

from . import views
from .core import SklearnAdapter, frame, lime_explain, score, shap_explain
from .gradients import ADD_CAPTUM, TorchTableAdapter, captum_available, integrated_gradients
from .shapley import MAX_EXACT_FEATURES, TooSlow, exact_shapley
from .tables import MAX_BACKGROUND, align, category_columns, check_numbers, is_missing, pick_background

METHODS = {"shap": "SHAP", "exact": "Exact Shapley", "lime": "LIME", "integrated_gradients": "Integrated Gradients"}
VIEWS = ("check_claim", "why", "shaky_reasons", "second_opinion", "tipping_points")
_SECONDS_FOR_EXACT = 20


def explore(model, background, case, *, target, limit=None, encode=None, output="logits", classes=None, labels=None,
            outcome=None, noun="case", above=None, below=None, name=None):
    """Set up one decision to explain.

    Args:
        model: A fitted classifier, a PyTorch network or an adapter.
        background: Past cases to compare with. Up to 200 are picked at random.
        case: The one row to explain.
        target: The answer whose chance is explained.
        limit: The chance at which the decision changes.
        encode: For a network, a function that turns a table into its inputs.
        output: For a network, whether it returns ``"logits"`` or ``"probabilities"``.
        classes: For a network, the names of its answers, in order.
        labels: Names to show for the columns, such as ``{"debt": "Other debts"}``.
        outcome: What the chance is of, such as ``"missed payments"``.
        noun: What a case is, such as ``"applicant"``.
        above: The decision at or above the limit, such as ``"Declined"``.
        below: The decision below the limit, such as ``"Approved"``.
        name: A name for this case, shown on the report.

    Returns:
        A :class:`Case`.
    """
    return Case(_adapter(model, frame(background), target, encode, output, classes), background, case, target=target,
                limit=limit, labels=labels, outcome=outcome, noun=noun, above=above, below=below, name=name)


def _adapter(model, background, target, encode, output, classes):
    if not callable(getattr(model, "parameters", None)):
        if encode is not None or classes is not None:
            raise ValueError("encode and classes are for PyTorch networks")
        if hasattr(model, "classes") and hasattr(model, "predict_proba"):
            return model
        if not (hasattr(model, "predict_proba") or hasattr(model, "decision_function")):
            raise TypeError("explore needs a classifier that gives probabilities")
        return SklearnAdapter(model)
    adapter = TorchTableAdapter(model, classes, output=output, encode=encode)
    if classes is None and isinstance(target, str):
        if adapter.predict_proba(background.iloc[:1]).shape[1] != 2:
            raise ValueError("Pass classes= to name the network's outputs in order")
        adapter.classes = [f"not {target}", target]
    return adapter


def _nice(size):
    """The next 1, 2 or 5 times a power of ten."""
    power = 10. ** floor(log10(size))
    return next(m * power for m in (1, 2, 5, 10) if m * power >= size * (1 - 1e-9))


class Case:
    """One case and its explanations. Each result is worked out once and then reused."""
    # From this share of a reason's effect, it must be named with the detail it needs. See tools/measure_say_it.py.
    SHARED = .4

    def __init__(self, adapter, background, case, *, target, limit=None, labels=None, outcome=None, noun="case",
                 above=None, below=None, name=None):
        if isinstance(case, pd.Series):
            case = case.to_dict()
        if isinstance(case, dict):
            case = pd.DataFrame([case])
        background, case = frame(background), frame(case)
        if len(case) != 1 or background.empty or set(case.columns) != set(background.columns):
            raise ValueError("case must be one row with the same columns as the background")
        if limit is not None and (isinstance(limit, bool) or not 0 < limit < 1):
            raise ValueError("limit must be between 0 and 1")
        unknown = set(labels or {}) - set(background.columns)
        if unknown:
            raise ValueError(f"labels names columns that are not in the data: {sorted(map(str, unknown))}")
        self.background, self.row = (t.reset_index(drop=True) for t in
                                     align(background, background, case[list(background.columns)]))
        self.words = set(category_columns(self.background, self.row))
        for table in (self.background, self.row):
            check_numbers(table, self.words)
        self.adapter, self.target, self.limit = adapter, target, limit
        self.features = list(self.background.columns)
        self.labels = {f: str((labels or {}).get(f) or views.pretty(f)) for f in self.features}
        self.outcome, self.noun, self.name = str(outcome or target), str(noun), None if name is None else str(name)
        self.above, self.below = str(above or "At or above the limit"), str(below or "Below the limit")
        self.named_decision = above is not None
        self.used = pick_background(self.background, MAX_BACKGROUND)
        self.chance = float(score(adapter, self.row, target)[0])
        self._found, self._skipped, self._repeats, self._swapped = {}, {}, {}, None

    # Methods

    @property
    def is_network(self):
        """Whether the model is a PyTorch network."""
        return isinstance(self.adapter, TorchTableAdapter)

    @property
    def method(self):
        """The method used when none is named."""
        if self.is_network and captum_available():
            return "integrated_gradients"
        if find_spec("shap"):
            return "shap"
        if len(self.features) <= MAX_EXACT_FEATURES:
            return "exact"
        raise ImportError('Explaining this many columns needs SHAP: pip install "openassureai[shap]"')

    def _why_not(self, method):
        if method not in METHODS:
            raise ValueError(f"method must be one of {', '.join(METHODS)}")
        if method == "integrated_gradients":
            if not self.is_network:
                return "Integrated Gradients needs a PyTorch network."
            if not captum_available():
                return 'Integrated Gradients needs Captum: pip install "openassureai[captum]"'
        if method == "shap" and not find_spec("shap"):
            return 'SHAP is not installed: pip install "openassureai[shap]"'
        if method == "exact" and len(self.features) > MAX_EXACT_FEATURES:
            return f"Exact Shapley takes up to {MAX_EXACT_FEATURES} details."
        if method == "lime":
            numbers = [f for f in self.features if f not in self.words]
            if any(is_missing(self.row[f].iloc[0]) for f in numbers):
                return f"LIME cannot explain a {self.noun} with missing numbers."
            if len(self.used.dropna(subset=numbers)) < 10:
                return "LIME needs at least 10 past cases with no missing numbers."
        return None

    def explanation(self, method=None, *, max_seconds=None):
        """The :class:`Attribution` from one method."""
        method = method or self.method
        reason = self._why_not(method)
        if reason:
            raise ValueError(reason)
        if method not in self._found:
            self._found[method] = self._explain(method, self.used, self.row, max_seconds)
        return self._found[method]

    def _explain(self, method, background, row, max_seconds=None):
        if method == "shap":
            result = shap_explain(self.adapter, background, row, self.target)[0]
        elif method == "exact":
            result = exact_shapley(self.adapter, background, row, self.target, max_seconds=max_seconds)
        elif method == "integrated_gradients":
            result = integrated_gradients(self.adapter, background, row, self.target)
        else:
            whole = background.dropna(subset=[f for f in self.features if f not in self.words])
            result = lime_explain(self.adapter, whole, row, self.target, num_samples=5000)
            # LIME names columns by their text; use the real column names again.
            result.values = {f: result.values.get(str(f), 0.) for f in self.features}
            result.metadata["background_rows"] = len(whole)
        return result

    def _available(self):
        """Every method that suits this model, the usual one first."""
        found = []
        for method in dict.fromkeys((self.method, "shap", "exact", "lime")):
            if self._why_not(method) is None and method not in self._skipped:
                try:
                    self.explanation(method, max_seconds=_SECONDS_FOR_EXACT)
                except TooSlow:
                    self._skipped[method] = "Exact Shapley was left out because it is slow for this model."
                    continue
                found.append(method)
        return found

    # Decisions and reasons

    def _side(self, chance, average):
        return 1 if chance >= (average if self.limit is None else self.limit) else -1

    @staticmethod
    def _top_features(values):
        """Compare with the maximum, never with the preceding column or a rounded label."""
        best = max(values.values())
        return tuple(sorted((f for f, value in values.items()
                             if isclose(value, best, rel_tol=1e-9, abs_tol=1e-12)), key=str))

    def _leaders(self, result):
        side = self._side(result.prediction, result.baseline)
        return self._top_features({f: side * result.values[f] for f in self.features})

    def _main(self, result):
        leaders = self._leaders(result)
        return leaders[0] if len(leaders) == 1 else None

    @property
    def decision(self):
        """The decision for this case, or ``None`` without a limit."""
        if self.limit is None:
            return None
        return self.above if self.chance >= self.limit else self.below

    @property
    def main_reason(self):
        """The strongest detail in the decision's direction, or None for a tie."""
        return self._main(self.explanation())

    def _ask_again(self, method):
        """Try nearby observed values three times, then three other background samples."""
        if method not in self._repeats:
            results = [self.explanation(method)]
            # Assign the same random change to each named feature after a column reorder.
            # Include the input itself so an unusual value cannot be forced far
            # away by a sparse background. Never invent fractional counts or terms.
            choices = {}
            for f in sorted(self.features, key=str):
                value = self.row[f].iloc[0]
                if f not in self.words and not is_missing(value):
                    past = self.background[f].dropna().to_numpy()
                    choices[f] = np.append(past, value)
            for k in range(3):
                rng, row = np.random.default_rng(1000 + k), self.row.copy()
                for f, values in choices.items():
                    target = float(row[f].iloc[0]) * (1 + rng.normal(0, .05))
                    row[f] = values[np.argmin(np.abs(values - target))]
                results.append(self._explain(method, self.used, row))
            rng, size = np.random.default_rng(2000), len(self.used)
            others = np.setdiff1d(np.arange(len(self.background)), self.used.index)
            self.separate_groups = len(others) >= 3 * size
            order = rng.permutation(others) if self.separate_groups else None
            for k in range(3):
                rows = order[k * size:(k + 1) * size] if self.separate_groups else rng.integers(0, len(self.background), size)
                group = self.background.iloc[np.sort(rows)].reset_index(drop=True)
                results.append(self._explain(method, group, self.row))
            self._repeats[method] = results
        return self._repeats[method]

    def _holds_up(self, method):
        """The tries, the main reason in each, how many landed on the other side, and what that means.

        A try on the other side of the limit gives a reason for the opposite decision. That is not a
        second reason for this one, so such a case is too close to call rather than shaky.
        """
        results = self._ask_again(method)
        mains = [self._main(r) for r in results]
        sides = [self._side(r.prediction, r.baseline) for r in results]
        flips = sum(side != sides[0] for side in sides)
        steady = mains[0] is not None and len(set(mains)) == 1
        return results, mains, flips, "too_close" if flips else "steady" if steady else "shaky"

    # Views

    def why(self, plot=None, method=None):
        """What moved the score.

        Args:
            plot: ``"steps"``, ``"bars"`` or ``"tug"``. Name one to see only that plot.
            method: ``"shap"``, ``"exact"``, ``"lime"`` or ``"integrated_gradients"``.

        Returns:
            A :class:`View`.
        """
        methods = [method] if method else [self.method] if plot else self._available()
        for m in methods:
            self.explanation(m)
        notes = [] if method or plot else [f'{text} To wait for it, use method="{m}".' for m, text in self._skipped.items()]
        if not (method or plot) and self.is_network and not captum_available():
            notes.append(ADD_CAPTUM)
        return views.why(self, methods, plot, notes)

    def shaky_reasons(self, plot=None, method=None):
        """Whether the main reason stays the same when asked again.

        Args:
            plot: ``"steps"``, ``"dots"`` or ``"ranges"``. Name one to see only that plot.
            method: ``"shap"``, ``"exact"``, ``"lime"`` or ``"integrated_gradients"``.

        Returns:
            A :class:`View`. Its ``result`` is ``"steady"``, ``"shaky"`` or ``"too_close"``.
        """
        method = method or self.method
        return views.shaky(self, method, *self._holds_up(method), plot)

    def _second(self, first):
        order = ("shap", "exact", "lime") if first == "integrated_gradients" else ("lime", "shap", "exact")
        return next((m for m in order if m != first and self._why_not(m) is None), None)

    def second_opinion(self, first=None, second=None, plot=None):
        """Whether another method gives the same reasons.

        Args:
            first: The first method. The names are the same as in :meth:`why`.
            second: The method to compare it with.
            plot: ``"sides"`` or ``"agreement"``. Name one to see only that plot.

        Returns:
            A :class:`View`. Its ``agree`` is how many reasons, from the top, are in the same order.
        """
        first = first or self.method
        if second is None:
            second = self._second(first)
            if second is None:
                raise ValueError("No second method suits this case")
        if first == second:
            raise ValueError("Choose two different methods")
        return views.second(self, first, self.explanation(first), second, self.explanation(second), plot)

    def _tipping_features(self):
        return [f for f in self.features if f not in self.words and not is_missing(self.row[f].iloc[0])
                and self.background[f].nunique() > 1]

    def tipping_points(self, *details, plot=None):
        """Counterfactuals: which changes would flip the decision.

        Args:
            *details: The columns that can really change. The first two are drawn on the map.
            plot: ``"map"``, ``"line"``, ``"before_after"`` or ``"combined"``. Name one to see only that plot.

        Returns:
            A :class:`View`.
        """
        if self.limit is None:
            raise ValueError("Tipping Points needs the limit: explore(..., limit=0.30)")
        chosen = bool(details)
        numbers = self._tipping_features()
        for f in details:
            if f not in self.features:
                raise ValueError(f"Unknown detail {f!r}")
            if f not in numbers:
                raise ValueError(f"Tipping Points needs numbers that vary; {f!r} cannot be used")
        if len(set(details)) != len(details):
            raise ValueError("Name each detail once")
        if not details:
            values = self.explanation().values
            details = sorted(numbers, key=lambda f: -abs(values[f]))[:3]
            if not details:
                raise ValueError("Tipping Points needs at least one number that varies")
        found = {f: self._flip(f) for f in details}
        grid = self._grid(*details[:2], found) if len(details) > 1 else None
        both = self._together(*details[:2], found) if len(details) > 1 else None
        return views.tipping(self, list(details), found, self._line(details[0], found), grid, both, plot, chosen)

    def _score(self, changes):
        """Scores for copies of the case with some columns replaced."""
        count = len(next(iter(changes.values())))
        table = self.row.iloc[np.zeros(count, dtype=int)].reset_index(drop=True)
        for name, values in changes.items():
            whole = self.row[name].dtype.kind in "iu" and (np.asarray(values) == np.rint(values)).all()
            table[name] = np.asarray(values, dtype=self.row[name].dtype if whole else float)
        return score(self.adapter, table, self.target)

    def _span(self, name):
        """Current value, the range seen in past cases, and a step that reads well."""
        now = float(self.row[name].iloc[0])
        seen = self.background[name].dropna().to_numpy(dtype=float)
        low, high = min(now, seen.min()), max(now, seen.max())
        step = _nice((high - low) / 300)
        whole = (seen == np.rint(seen)).all() and now == round(now)
        return now, low, high, max(1., step) if whole else step

    def _flip(self, name):
        """The nearest value, within the range seen, at which the decision changes."""
        now, low, high, step = self._span(name)
        start, best = self.chance >= self.limit, None
        for sign, end in ((1, high), (-1, low)):
            count = int((abs(end - now) + 1e-9 * step) // step)
            if not count:
                continue
            values = np.round(now + sign * step * np.arange(1, count + 1), 10)
            flipped = (self._score({name: values}) >= self.limit) != start
            if flipped.any():
                first = int(flipped.argmax())
                if best is None or abs(values[first] - now) < abs(best["value"] - now):
                    best = {"value": float(values[first]), "stays": bool(flipped[first:].all())}
        if best is not None:
            # Steps can jump past the exact point, so look again more closely between the last two.
            seen = self.background[name].dropna().to_numpy(dtype=float)
            grain = next((g for g in (1000., 100., 10., 1.) if (np.append(seen, now) % g == 0).all()), 0.)
            fine = max(step / 10, grain)
            if fine < step:
                side = np.sign(best["value"] - now)
                values = np.round(best["value"] - side * fine * np.arange(int(round(step / fine)) - 1, 0, -1), 10)
                flipped = (self._score({name: values}) >= self.limit) != start
                if flipped.any():
                    first = int(flipped.argmax())
                    best = {"value": float(values[first]), "stays": best["stays"] and bool(flipped[first:].all())}
            best["chance"] = float(self._score({name: [best["value"]]})[0])
        return best

    def _axis(self, name, found, points):
        now = float(self.row[name].iloc[0])
        seen = self.background[name].dropna().to_numpy(dtype=float)
        marks = [now] + ([found[name]["value"]] if found[name] else [])
        return np.linspace(min(np.quantile(seen, .01), *marks), max(np.quantile(seen, .99), *marks), points)

    def _line(self, name, found):
        x = np.unique(np.append(self._axis(name, found, 240), float(self.row[name].iloc[0])))
        return x, self._score({name: x})

    def _grid(self, across, up, found):
        x, y = self._axis(across, found, 56), self._axis(up, found, 44)
        a, b = np.meshgrid(x, y)
        return x, y, self._score({across: a.ravel(), up: b.ravel()}).reshape(a.shape)

    def _together(self, first, second, found):
        """The smallest shared change to two details, as a part of what each would need alone."""
        if found[first] is None or found[second] is None:
            return None
        parts, moved = np.arange(1, 20) / 20, []
        for name in (first, second):
            now, _, _, step = self._span(name)
            full = found[name]["value"] - now
            values = now + np.sign(full) * np.round(np.abs(parts * full) / step) * step
            values = np.unique(np.round(values, 10))
            part = (values - now) / full
            keep = (part > 0) & (part < 1)
            moved.append((values[keep], part[keep]))
        if not len(moved[0][0]) or not len(moved[1][0]):
            return None
        a, b = np.meshgrid(moved[0][0], moved[1][0])
        u, v = np.meshgrid(moved[0][1], moved[1][1])
        chance = self._score({first: a.ravel(), second: b.ravel()})
        good = np.flatnonzero((chance >= self.limit) != (self.chance >= self.limit))
        if not len(good):
            return None
        best = min(good, key=lambda i: (max(u.flat[i], v.flat[i]), u.flat[i] + v.flat[i]))
        return {first: float(a.flat[best]), second: float(b.flat[best]), "chance": float(chance[best])}

    def check_claim(self, reason=None):
        """Whether you can say the decision was mainly because of one detail, and stand behind it.

        Args:
            reason: The column to check. Without it, the main reason is checked. If several tie for first, there is none.

        Returns:
            A :class:`View`. Its ``verdict`` is ``"say"``, ``"care"``, ``"do_not_say"`` or ``"too_close"``.
        """
        if self.limit is None:
            raise ValueError("Checking a claim needs the limit: explore(..., limit=0.30)")
        if reason is not None and reason not in self.features:
            raise ValueError(f"Unknown detail {reason!r}")
        results, mains, _, _ = self._holds_up(self.method)
        reason = mains[0] if reason is None else reason
        return views.claim(self, reason, results, mains, self._without(), lambda: self._shared(reason))

    def _without(self):
        """The average chance when one detail is swapped for its value in each past case, for every detail."""
        if self._swapped is None:
            used, found = self.used.reset_index(drop=True), {}
            for f in self.features:
                table = self.row.iloc[np.zeros(len(used), dtype=int)].reset_index(drop=True)
                table[f] = used[f]
                found[f] = float(np.mean(score(self.adapter, table, self.target)))
            self._swapped = found
        return self._swapped

    def _shared(self, reason):
        """How much of a reason's effect was only there because of each other detail, and the chance without both.

        Take both details away. If they added up, the loss is the sum of the two single losses. If each needed
        the other, it is smaller, and the difference is the part they share. Details can add up in the chance or in
        its log-odds, so a part counts as shared only if it is there on both scales: the smaller one is used.
        """
        used, others = self.used.reset_index(drop=True), [f for f in self.features if f != reason]
        if not others:
            return {}
        sets = [(f,) for f in self.features] + [(reason, f) for f in others]
        tables = []
        for names in sets:
            table = self.row.iloc[np.zeros(len(used), dtype=int)].reset_index(drop=True)
            for f in names:
                table[f] = used[f]
            tables.append(table)
        chances = np.concatenate([score(self.adapter, t, self.target) for t in tables]).reshape(len(sets), -1)
        side, shares = 1 if self.chance >= self.limit else -1, dict.fromkeys(others, 1.)
        for scale in (lambda p: p, lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))):
            lost = dict(zip(sets, side * (scale(np.array(self.chance)) - scale(chances).mean(axis=1))))
            own = lost[(reason,)]
            for f in others:
                part = (own + lost[(f,)] - lost[(reason, f)]) / own if own > 1e-12 and lost[(f,)] > 0 else 0.
                shares[f] = min(shares[f], part)
        both = chances[len(self.features):].mean(axis=1)
        return {f: (float(shares[f]), float(c)) for f, c in zip(others, both)}

    # Results to reuse or share

    def data(self):
        """The reasons as a table: value, contribution, and how often each was the main reason."""
        result, repeats = self.explanation(), self._ask_again(self.method)
        mains = [self._main(r) for r in repeats]
        order = sorted(self.features, key=lambda f: -abs(result.values[f]))
        return pd.DataFrame({"detail": order, "value": [self.row[f].iloc[0] for f in order],
                             "contribution": [result.values[f] for f in order],
                             "main_reason_in": [f"{mains.count(f)} of {len(mains)}" for f in order]})

    def report(self, path, views=None, *, title=None, change=()):
        """Write a page that needs no code to read.

        With a limit, the opening always gives the verdict from :meth:`check_claim`.
        Including ``"check_claim"`` in the views adds the evidence for that verdict.

        Args:
            path: Where to save the page.
            views: Which views to include, such as ``["why", "shaky_reasons"]``. Defaults to all applicable views.
            title: The title of the page.
            change: The columns that can really change, for Tipping Points.

        Returns:
            The path of the page.
        """
        if views is None:
            change = tuple(change)
            fits = {"check_claim": self.limit is not None, "second_opinion": self._second(self.method) is not None,
                    "tipping_points": bool(change) or (self.limit is not None and bool(self._tipping_features()))}
            wanted = [v for v in VIEWS if fits.get(v, True)]
        else:
            wanted = list(views)
        if not wanted or not set(wanted) <= set(VIEWS) or len(set(wanted)) != len(wanted):
            raise ValueError(f"views must be chosen from {', '.join(VIEWS)}")
        from . import views as pages
        # Shaky Reasons has the same steps, so Why leaves them out when both are on the page.
        steps = "shaky_reasons" not in wanted
        made = {v: self.tipping_points(*change) if v == "tipping_points" else
                (pages.why(self, [self.method], None, [], steps) if v == "why" else getattr(self, v)()) for v in wanted}
        return pages.write_report(self, path, made, title)

    def _repr_html_(self):
        return views.card(self)

    def __repr__(self):
        limit = "" if self.limit is None else f", limit {self.limit:.0%}: {self.decision}"
        return f"<Case: {self.chance:.1%} chance of {self.outcome}{limit}>"
