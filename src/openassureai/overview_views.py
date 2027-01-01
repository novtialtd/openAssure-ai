"""Pages for an overview of many cases."""
from __future__ import annotations

from html import escape
from math import ceil, floor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .views import _POINT, CSS, NAMES, View, _amount, _bar, _choose, _did, _label, _limit, _page, _plots, _signed, _table, _tipped, show

SHOWN = 6
_LOW, _HIGH = np.array([150, 190, 235]), np.array([12, 40, 84])
_WIDTH, _DOT, _TALL = 490, 7, 76


def many(noun):
    if noun.lower().endswith("person"):
        return noun[:-6] + ("People" if noun[-6] == "P" else "people")
    if noun[-1:] == "y" and noun[-2:-1] not in "aeiou":
        return noun[:-1] + "ies"
    return noun + ("es" if noun.endswith(("s", "x", "ch", "sh")) else "s")


def _count(n, noun):
    return f"{n:,} {noun if n == 1 else many(noun)}"


def _and(names):
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _order(size):
    return sorted(size, key=lambda f: -size[f])


def _bars(rows):
    """``rows`` holds (name, size, size in words, explanation)."""
    most = max(r[1] for r in rows) or 1
    return "<div class='why flat'>" + "".join(
        _line(name, _bar("ink", 0, max(0, size) / most * 100), escape(text), more) for name, size, text, more in rows) + "</div>"


def _line(name, track, out, text):
    """A row that explains itself when someone points at it, tabs to it or taps it."""
    said, tip = _tipped(f"{name}. {text}")[0], _tipped(text)[1]
    return f"<div class='st h' {said}>{_label(name)}{track}<span class='v'>{out}</span>{tip}</div>"


def _spread(overview, sizes):
    """In how many cases one detail raised and lowered the chance, and its largest move."""
    sizes = 100 * np.asarray(sizes)
    up, down = (int((side * sizes >= .05).sum()) for side in (1, -1))
    most = sizes[np.abs(sizes).argmax()]
    text = f"Raised the chance for {up:,} of {_count(len(sizes), overview.noun)} and lowered it for {down:,}."
    return text + (f" The largest move for one {overview.noun} was {_amount(most)}." if _signed(most) != "0" else "")


def _same(contributions):
    """How many places from the top are the same in both halves of the cases, split at random."""
    rows = np.random.default_rng(0).permutation(len(contributions))
    halves = [_order(contributions.iloc[part].abs().mean().to_dict()) for part in np.array_split(rows, 2)]
    return next((i for i, (a, b) in enumerate(zip(*halves)) if a != b), len(contributions.columns))


# Which details matter most

def _points(size):
    return "under 1 point" if size < .5 else "1 point" if size < 1.5 else f"{size:.0f} points"


def _ranked(overview, size, contributions):
    order = _order(size)
    shown = order if len(order) <= SHOWN + 1 else order[:SHOWN]
    rows = [(overview.labels[f], size[f], _points(size[f]), _spread(overview, contributions[f])) for f in shown]
    rest = [size[f] for f in order[len(shown):]]
    if rest:
        rows.append((f"The other {len(rest)} details", sum(rest), f"{_points(sum(rest))} together",
                     f"{_and([overview.labels[f] for f in order[len(shown):]])}."))
    return _bars(rows)


def _places(values):
    """Each value's place among the others, from 0 to 1. A missing value has none."""
    values = pd.to_numeric(pd.Series(values), errors="coerce").astype(float)
    return values.rank(method="average", pct=True).to_numpy()


def _swarm(overview, contributions, order):
    """One dot for each case. Dots that share a place are spread evenly up and down."""
    sizes = 100 * contributions[order].to_numpy()
    low, high = min(0., sizes.min()), max(0., sizes.max())
    step = max(1., 5. * ceil((high - low) / 60))
    low, high = floor(low / step) * step, ceil(high / step) * step or step
    place = lambda v: (v - low) / (high - low) * 100
    rows, blank, words = "", False, False
    for j, f in enumerate(order):
        word = f in overview.words
        missing = overview.used[f].isna().to_numpy()
        rank = np.full(len(missing), .5) if word else _places(overview.used[f].to_numpy())
        blank, words = blank or missing.any(), words or word
        strips = {}
        for i in np.argsort(sizes[:, j], kind="stable"):
            strips.setdefault(int(place(sizes[i, j]) / 100 * _WIDTH // _DOT), []).append(i)
        dots = ""
        for members in strips.values():    # A dot's own words come right after it.
            members = members[::2] + members[1::2][::-1]
            gap = min(_DOT, _TALL / max(len(members) - 1, 1))
            for n, i in enumerate(members):
                if missing[i]:
                    kind, colour = " class='no'", ""
                else:
                    kind = " class='wd'" if word else ""
                    colour = "" if word else f";background:rgb({','.join(str(int(c)) for c in _LOW + (_HIGH - _LOW) * rank[i])})"
                dots += f"<em{kind} style='left:{place(sizes[i, j]):.2f}%;top:calc(50% + {(n - (len(members) - 1) / 2) * gap:.1f}px){colour}'></em>"
                value = "left blank" if missing[i] else show(overview.used[f].iloc[i])
                size = "hardly moved the chance" if _signed(sizes[i, j]) == "0" else f"{_did(sizes[i, j])} by {_amount(sizes[i, j])[1:]}"
                dots += f"<span class='tip'>{escape(f'{overview.labels[f]}, {value}: {size} for this {overview.noun}.')}</span>"
        text = _spread(overview, contributions[f])
        said, tip = _tipped(f"{overview.labels[f]}. {text}")[0], _tipped(text)[1]
        rows += f"<div class='st'><b class='h' {said}>{escape(overview.labels[f])}{tip}</b><span class='tr'><s style='left:{place(0):.2f}%'></s>{dots}</span></div>"
    zero = f"<span class='zero' style='left:{place(0):.2f}%'>0</span>" if 30 < place(0) < 70 else ""
    ends = ("0" if low == 0 else f"Lowered by {show(-low)}", "0" if high == 0 else f"Raised by {show(high)}")
    key = "<span>Low value <i></i> High value</span>" + ("<span><u></u>Left blank</span>" if blank else "") + (
        "<span><u class='wd'></u>Words, which have no low or high</span>" if words else "")
    return (f"<div class='why flat sw' role='group' aria-label='How each detail moved the chance for {escape(_count(len(sizes), overview.noun))}'>{rows}"
            f"<div class='st ax'><b></b><span class='tr'><span>{ends[0]}</span>{zero}<span>{ends[1]}</span></span></div></div>"
            f"<p class='key ks ramp'>{key}</p>" + _reading(overview, contributions, order[0]))


def _reading(overview, contributions, first):
    """How to read the first row, only when low and high values clearly pull in opposite directions."""
    if first in overview.words:
        return ""
    values = pd.to_numeric(overview.used[first], errors="coerce").to_numpy(dtype=float)
    known = ~np.isnan(values)
    if len(np.unique(values[known])) < 2 or contributions[first][known].nunique() < 2:
        return ""
    link = spearmanr(values[known], contributions[first].to_numpy()[known])[0]
    if abs(link) < .5:
        return ""
    low, high = ("raise", "lower") if link < 0 else ("lower", "raise")
    return f"<p class='note'>Read the first row like this: low values, the pale dots, mostly {low} the chance, and high values mostly {high} it.</p>"


def _shaps(overview, method, contributions, plot, code):
    size = (100 * contributions.abs().mean()).to_dict()
    order = _order(size)
    every = f"Every {overview.noun}"
    plots = [("Ranked bars", "bars", f"How far each detail moves the chance of {overview.outcome}, up or down, for the average {overview.noun}. {_POINT.format('bar')}",
              _ranked(overview, size, contributions)),
             (every, "every_case", f"Each dot is one {overview.noun}. Dots on the right had a higher chance of {overview.outcome} because of "
              f"that detail. Darker dots have a higher value. {_POINT.format('dot or a name')}", _swarm(overview, contributions, order[:SHOWN]))]
    used, given, same = len(overview.used), len(overview.cases), _same(contributions)
    picked = f", picked at random from {given:,}" if given > used else ""
    check = "Split at random into two halves, "
    check += (f"the {'whole order' if same == len(order) else f'top {same}'} {'is' if same == len(order) else 'come in'} the same{'' if same == len(order) else ' order'} in both."
              if same > 1 else "both put the same detail first, but not the same one second." if same else
              "they do not agree on the first detail, so treat the order as rough.")
    note = (f"<p class='note'><b>{NAMES[method]}</b> worked out the reasons for {escape(_count(used, overview.noun))}{picked}, "
            f"compared with {len(overview._first.used):,} past cases. {check}</p>")
    return _plots("relies_on", plots, plot, code, subject="overview") + note


def _unsure(order, tries):
    """Groups of neighbours in the order that swap places in more than 1 in 20 resamples."""
    groups, group = [], [order[0]]
    for a, b in zip(order, order[1:]):
        if (tries[a] <= tries[b]).mean() > .05:
            group.append(b)
        else:
            groups.append(group)
            group = [b]
    return [g for g in [*groups, group] if len(g) > 1]


def _permuted(overview, code):
    auc, drop, tries, asked = overview._permutation()
    order = _order(drop)
    shown = order if len(order) <= SHOWN + 1 else order[:SHOWN]
    text = lambda v: f"{v:.3f} lower" if v >= .0005 else "no lower"
    more = lambda v: (f"With this detail shuffled, the score falls from {auc:.3f} to {auc - v:.3f}." if v >= .0005 else
                      "With this detail shuffled, the score does not fall. The model can do without it here.")
    html = _bars([(overview.labels[f], drop[f], text(drop[f]), more(drop[f])) for f in shown])
    score = f"The score is AUC: {auc:.2f} now, and 0.5 would be guessing."
    if auc < .55:
        score += " This model hardly beats guessing here, so these results say little."
    rest = [abs(drop[f]) for f in order[len(shown):]]
    if rest:
        score += f" The other {len(rest)} details each change it by {ceil(max(rest) * 1000 - 1e-9) / 1000:.3f} or less."
    close = [_and([overview.labels[f] for f in g]) for g in _unsure(shown, tries)]
    unsure = f" Too close to put in order: {'; '.join(close)}." if close else ""
    command = "<p class='cmd'>In code: <code>overview.relies_on(method=\"permutation\")</code></p>" if code else ""
    return (f"<p class='cap'>How much worse the model ranks {escape(many(overview.noun))} when one detail is shuffled between them. {_POINT.format('bar')}</p>{html}"
            f"<p class='note'>{score}</p>{command}<p class='note'><b>Permutation importance</b> asks a different question: what the model needs to be right. "
            f"It uses what really happened to {_count(asked, escape(overview.noun))}.{escape(unsure)}</p>")


def relies_on(overview, methods, plot):
    usual = methods[0] != "permutation"
    contributions = overview._contributions() if usual else None
    size = contributions.abs().mean().to_dict() if usual else overview._permutation()[1]
    top = [overview.labels[f] for f in _order(size)[:2]]

    def body(code):
        parts = [(NAMES[m], _shaps(overview, m, contributions, plot, code)) if m != "permutation" else
                 ("Permutation importance", _permuted(overview, code)) for m in methods]
        return _choose("Method", parts)

    data = pd.DataFrame({"detail": _order(size), "average_move" if usual else "auc_drop": [size[f] for f in _order(size)]})
    if usual and "permutation" in methods:
        data["auc_drop"] = [overview._permutation()[1][f] for f in data["detail"]]
    view = View("relies_on", "Which details matter most?", f"Mostly {_and(top)}.", body, data)
    view.top = top
    return view


# What decisions came down to

def _close(counts):
    """Reasons so near the most common one that another group of cases could put them first."""
    top = counts.iloc[0]
    return [f for f in counts.index[1:] if counts[f] < top and top - counts[f] < 1.645 * (top + counts[f]) ** .5]


def main_reasons(overview, decision, answers):
    word = overview.above if decision == "above" else overview.below
    title = f"What were {many(overview.noun)} {word.lower()} for?" if overview.named_decision and word.lower().endswith("ed") else f"Main reasons: {word}"
    total = len(answers)
    steady, shaky, near = (int((answers["result"] == r).sum()) for r in ("steady", "shaky", "too_close"))
    counts = answers["main_reason"].value_counts()
    counts = counts.loc[sorted(counts.index, key=lambda f: (-counts[f], overview.features.index(f)))]
    tied = int(answers["main_reason"].isna().sum())
    used = len(overview.used)
    if not total:
        summary, rest = f"None of the {_count(used, overview.noun)} had this decision.", ""
    elif counts.empty:
        summary = f"No single main reason stood out in any of the {total} cases."
    else:
        first = [overview.labels[f] for f in counts.index if counts[f] == counts.iloc[0]]
        summary = (f"{first[0]} is the most common main reason: {counts.iloc[0]} of {total}." if len(first) == 1 else
                   f"{_and(first)} are the most common main reasons: {counts.iloc[0]} each, of {total}.")
        close = [overview.labels[f] for f in _close(counts)] if len(first) == 1 else []
        if close:
            summary += f" {_and(close)} {'is' if len(close) == 1 else 'are'} close enough that another group could put {'it' if len(close) == 1 else 'one of them'} first."
    if total:
        rest = "Every main reason is steady." if steady == total else f"{steady} of the {total} cases have a steady main reason."
        if tied:
            rest += f" There was a tie for first in {tied} of {total}."
        if shaky:
            rest += f" {shaky} {'is' if shaky == 1 else 'are'} shaky: give more than one reason."
        if near:
            rest += (f" {near} {'is' if near == 1 else 'are'} too close to call: small changes flip the decision, "
                     f"so a person should review {'it' if near == 1 else 'them'}.")

    def body(code):
        if not total:
            return f"<p>{escape(summary)}</p>"
        shown = list(counts.index[:8]) + ([None] if tied else [])
        most, rows = max(tied, counts.iloc[0] if len(counts) else 0), ""
        for f in shown:
            mask = answers["main_reason"].isna() if f is None else answers["main_reason"] == f
            parts = answers.loc[mask, "result"].value_counts()
            label = "Tied for first" if f is None else overview.labels[f]
            bars, left = "", 0.
            for result, look in (("steady", "ink"), ("shaky", "sh"), ("too_close", "mute")):
                wide = parts.get(result, 0) / most * 100
                if wide:
                    bars += f"<i class='{look}{' all' if look == 'sh' and not left else ''}' style='left:{left:.2f}%;width:{wide:.2f}%'></i>"
                    left += wide
            kinds = [f"{parts[k]} {name}" for k, name in (("steady", "steady"), ("shaky", "shaky"), ("too_close", "too close to call")) if parts.get(k, 0)]
            text = f"{'No single reason led' if f is None else 'The main reason'} for {_count(int(mask.sum()), overview.noun)}: {_and(kinds)}."
            rows += _line(label, f"<span class='tr'>{bars}</span>", _count(int(mask.sum()), escape(overview.noun)), text)
        others = counts.iloc[8:]
        more = f"<p class='note'>{len(others)} other details were the main reason for {_count(int(others.sum()), escape(overview.noun))}.</p>" if len(others) else ""
        given = "" if decision == "above" else 'decision="below"'
        command = f"<p class='cmd'>In code: <code>overview.main_reasons({given})</code></p>" if code else ""
        return (f"<p><b>{escape(summary)}</b> {rest}</p><p class='cap'>The main reason for each {escape(overview.noun)}, checked with Shaky Reasons. {_POINT.format('bar')}</p>"
                f"<div class='why flat'>{rows}</div><p class='key ks'><span><i class='ink'></i>Steady: the same main reason every time</span>"
                f"<span><i class='sh all'></i>Shaky: the leader changed or tied</span>"
                f"<span><i class='mute'></i>Too close to call: the decision itself changed</span></p>{more}{command}")

    view = View("main_reasons", title, f"{summary} {rest}".strip(), body, answers)
    view.total, view.steady, view.shaky, view.too_close, view.word = total, steady, shaky, near, word
    return view


# The overview itself, and the report

def card(overview):
    rows = [["Which details matter most", "<code>overview.relies_on()</code>"]]
    if overview.limit is not None:
        rows.append(["What decisions came down to", "<code>overview.main_reasons()</code>"])
    rows.append(["A page to share", "<code>overview.report(\"overview.html\")</code>"])
    return (f"<div class='oa'><style>{CSS}</style><p>Ready to explain {_count(len(overview.used), escape(overview.noun))}. "
            f"This can take a few minutes the first time.</p><div class='menu'>{_table(['To see', 'Run'], rows)}</div></div>")


def write_report(overview, path, relies, reasons, title):
    title = title or f"What this {overview.name} relies on"
    lead = f"Mostly {_and([f'<b>{escape(t)}</b>' for t in relies.top])}."
    if reasons is not None:
        total = reasons.total
        side = escape(reasons.word.lower()) if overview.named_decision else f"{'at or above' if reasons.word == overview.above else 'below'} the limit"
        lead += f" Of {_count(len(overview.used), escape(overview.noun))}, {total} {'was' if total == 1 else 'were'} {side}"
        lead += f" (the limit is {_limit(overview)})." if overview.named_decision else f" of {_limit(overview)}."
        if reasons.shaky:
            lead += f" For {reasons.shaky} of those, the leading reason changes or ties."
        if reasons.too_close:
            lead += f" For {reasons.too_close}, the decision itself changes, so a person should review {'it' if reasons.too_close == 1 else 'them'}."
    parts = "".join(f"<section><h2>{escape(v.title)}</h2>{v._body(False)}</section>" for v in (relies, reasons) if v is not None)
    about = ("<section><p class='note'>An overview describes the model, not the world. A detail that matters here is not proven to cause "
             f"{escape(overview.outcome)}.</p><p class='note'>Made with OpenAssure AI</p></section>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_page(title, f"<h1>{escape(title)}</h1><p class='lead'>{lead}</p>{parts}{about}"), encoding="utf-8")
    return path
