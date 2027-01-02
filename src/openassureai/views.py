"""Pages for the views of one case. No scripts: the plot buttons are plain form controls."""
from __future__ import annotations

from html import escape
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from .tables import is_missing

NAMES = {"shap": "SHAP", "exact": "Exact Shapley", "lime": "LIME", "integrated_gradients": "Integrated Gradients"}
SHOWN = 5


class SavedPage(type(Path())):
    """The path of a saved page. As the last line of a notebook cell, it shows the page."""

    def _repr_html_(self):
        if not self.is_file():
            return None
        page = escape(self.read_text(encoding="utf-8"))
        return (f"<p>Saved as <b>{escape(self.name)}</b></p><iframe title='Saved page' sandbox srcdoc='{page}' "
                "style='width:100%;height:600px;border:1px solid #dce4ed;background:#fff'></iframe>")


def write_page(path, page):
    path = SavedPage(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


def pretty(name):
    text = str(name).replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def show(value):
    """A value as people write it."""
    if is_missing(value):
        return "not known"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if not isinstance(value, (int, float, np.number)):
        return str(value)
    value = float(value)
    if value == round(value) and abs(value) < 1e15:
        return f"{value:,.0f}"
    if abs(value) >= 1000:
        return f"{value:,.1f}"
    return f"{value:.4g}"


def _points(size):
    return "under 1" if abs(size) < .5 else f"{abs(size):.0f}"


def _limit(case):
    return f"{100 * case.limit:g}%"


def _moved(size, unit="it by "):
    return f"{'raised' if size > 0 else 'lowered'} {unit}{_points(size)}"


def _order(values):
    return sorted(values, key=lambda f: -abs(values[f]))


class View:
    """One view of a case. It shows itself in a notebook; ``data`` holds the numbers behind it."""

    def __init__(self, name, title, summary, body, data):
        self.name, self.title, self.summary, self.data = name, title, summary, data
        self._body = body

    def _repr_html_(self):
        return f"<div class='oa'><style>{CSS}</style>{self._body(True)}</div>"

    def export_html(self, path):
        """Save this view as a page of its own."""
        return write_page(path, _page(self.title, f"<h1>{escape(self.title)}</h1>{self._body(False)}"))

    def __repr__(self):
        return f"{self.title}: {self.summary}"


def _choose(label, options):
    """Buttons that switch between panels. ``options`` holds (name, html)."""
    if len(options) == 1:
        return options[0][1]
    group = "oa" + uuid4().hex[:10]
    inputs = "".join(f"<input type='radio' class='i{i}' name='{group}' id='{group}{i}'{'' if i else ' checked'}>"
                     for i in range(len(options)))
    buttons = "".join(f"<label class='l{i}' for='{group}{i}'>{escape(name)}</label>" for i, (name, _) in enumerate(options))
    panels = "".join(f"<div class='p p{i}'>{html}</div>" for i, (_, html) in enumerate(options))
    return f"<div class='pick' role='group' aria-label='{label}'>{inputs}<div class='tabs'><span>{label}</span>{buttons}</div>{panels}</div>"


def _plots(call, plots, plot, code, given="", subject="case"):
    """Plots of one result. ``plots`` holds (name, argument, caption, html).

    Naming a plot shows only that one. Otherwise there are buttons for all of them.
    """
    known = [p[1] for p in plots]
    if plot is not None and plot not in known:
        raise ValueError(f"plot must be one of {', '.join(known)}")
    options = []
    for name, argument, caption, html in plots:
        if plot not in (None, argument):
            continue
        said = ", ".join(x for x in (given, f'plot="{argument}"') if x)
        note = f"<p class='cmd'>In code: <code>{subject}.{call}({escape(said, quote=False)})</code></p>" if code else ""
        options.append((name, f"<p class='cap'>{escape(caption)}</p>{html}{note}"))
    return _choose("Plot", options)


def _table(head, rows):
    return ("<table><thead><tr>" + "".join(f"<th>{escape(h)}</th>" for h in head) + "</tr></thead><tbody>" +
            "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")


def _label(name, value=""):
    return f"<b>{escape(name)}{f'<small>{escape(value)}</small>' if value else ''}</b>"


def _bar(kind, left, width):
    return f"<span class='tr'><i class='{kind}' style='left:{left:.2f}%;width:{width:.2f}%'></i></span>"


# Why

def _groups(case, values):
    """The five strongest details, then the rest as one."""
    order = _order(values)
    shown = order if len(order) <= SHOWN + 1 else order[:SHOWN]
    rows = [(case.labels[f], show(case.row[f].iloc[0]), 100 * values[f]) for f in shown]
    rest = order[len(shown):]
    if rest:
        rows.append((f"The other {len(rest)} details", "", 100 * sum(values[f] for f in rest)))
    return rows


def _limit_line(case, low, wide):
    if case.limit is None:
        return ""
    text = f"{case.above} from {_limit(case)}" if case.named_decision else f"Limit {_limit(case)}"
    at = (100 * case.limit - low) / wide
    side = " class='before'" if at > .6 else ""
    return f"<div class='lim' style='--x:{at:.4f}'><span{side}>{escape(text)}</span></div>"


def _signed(size):
    """A move in points with its sign, such as +15."""
    number = f"{abs(size):.0f}" if abs(size) >= .95 else f"{abs(size):.1f}"
    return "0" if number == "0.0" else ("+" if size > 0 else "\u2212") + number


_POINT = "Point at a {}, or tap it, to see what it means."


def _amount(size):
    """A signed move in words, such as +15 points."""
    text = _signed(size)
    return f"{text} point{'' if text[1:] == '1' else 's'}"


def _did(size, what="the chance"):
    return f"{'raised' if size > 0 else 'lowered'} {what}"


def _because(case, f, size):
    """What one detail did, in a sentence."""
    if _signed(size) == "0":
        return "Hardly moved the chance."
    value = case.row[f].iloc[0]
    number = isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)) and not is_missing(value)
    return f"{'At' if number else 'With the answer'} {show(value)}, it {_did(size)} by {_amount(size)[1:]}."


def _tipped(text):
    """What makes a mark explain itself when someone points at it, tabs to it or taps it."""
    return f"tabindex='0' role='img' aria-label='{escape(text)}'", f"<span class='tip'>{escape(text)}</span>"


def _row(name, value, track, text, out=None):
    """A row of a plot. The whole row is read out as one sentence. Pointing at it shows the same words."""
    said, _ = _tipped(f"{name}. {text}")
    return (f"<div class='st h' {said}>{_label(name, value)}<span class='tr'>{track}</span>" +
            ("" if out is None else f"<span class='v'>{out}</span>") + f"<span class='tip'>{escape(text)}</span></div>")


_COLOURS = "<p class='key'><i class='up'></i>+ raised the chance <i class='dn'></i>\u2212 lowered the chance</p>"


def _value_bars(rows):
    """Ranked bars with the value on each. ``rows`` holds (name, value, points, explanation)."""
    most = max(abs(r[2]) for r in rows) or 1
    html = ""
    for name, value, size, text in rows:
        kind, wide = "mute" if _signed(size) == "0" else "up" if size > 0 else "dn", abs(size) / most * 100
        number = (f"<em class='n in' style='left:{wide / 2:.2f}%'>{_signed(size)}</em>" if wide >= 13 else
                  f"<em class='n r {kind}t' style='left:{wide:.2f}%'>{_signed(size)}</em>")
        html += _row(name, value, f"<i class='{kind}' style='left:0;width:{wide:.2f}%'></i>{number}", text)
    return f"<div class='why flat wf vb'>{html}</div>{_COLOURS}"


def _bars(case, result):
    rows = _groups(case, result.values)
    texts = [_because(case, f, 100 * result.values[f]) for f in _order(result.values)[:len(rows)]]
    if len(rows) < len(result.values):
        size = rows[-1][2]
        texts[-1] = "Hardly moved the chance." if _signed(size) == "0" else f"Together, they {_did(size)} by {_amount(size)[1:]}."
    return _value_bars([(n, v, d, t) for (n, v, d), t in zip(rows, texts)])


def _tug(case, result):
    up = [(f, 100 * result.values[f]) for f in _order(result.values) if result.values[f] > 0]
    down = [(f, -100 * result.values[f]) for f in _order(result.values) if result.values[f] < 0]
    most = max([d for _, d in up[:1] + down[:1]] or [1])

    def side(title, items, kind):
        total = sum(d for _, d in items)
        way = 1 if kind == "up" else -1
        big = [(case.labels[f], d, _because(case, f, way * d)) for f, d in items if d >= 1][:SHOWN]
        rest = len(items) - len(big)
        if rest:
            left = total - sum(d for _, d, _ in big)
            big.append((f"{rest} smaller detail{'s' if rest > 1 else ''}", left, f"{'Together, they' if rest > 1 else 'It'} {_did(way)} by {_amount(left)[1:]}."))

        def pull(name, size, text):
            wide, number = min(100, size / most * 100), _signed(way * size)
            said, tip = _tipped(f"{name}. {text}")[0], f"<span class='tip'>{escape(text)}</span>"
            inside, beside = (number, "") if wide >= 25 else ("", f"<em>{number}</em>")
            return f"<p class='h' {said}><b>{escape(name)}</b><u><i style='width:{wide:.1f}%'>{inside}</i>{beside}</u>{tip}</p>"

        return (f"<div class='side {kind}'><h4>{escape(title)}<span>{total:.0f} points</span></h4>" +
                "".join(pull(*item) for item in big) + "</div>")

    left, right = ("Lowered the chance", "Raised the chance")
    return f"<div class='tug'>{side(left, down, 'dn')}{side(right, up, 'up')}</div>"


def _fit(result):
    return result.fidelity if result.method == "lime" else None


def _leading_names(case, result):
    return ", ".join(case.labels[f] for f in case._leaders(result))


def why(case, methods, plot, skipped, steps=True):
    result = case.explanation(methods[0])
    main = case._main(result)
    captions = {"steps": f"Read down from the average. {_POINT.format('step')}",
                "bars": f"The longer the bar, the more that detail moved the chance. {_POINT.format('bar')}",
                "tug": f"What pulled the chance down, against what pushed it up. {_POINT.format('bar')}"}

    def notes(method, found):
        used = f"Compared with {found.metadata['background_rows']:,} past cases."
        if method == "shap":
            return f"<b>SHAP</b> estimates each reason by trying many orders of the details. {used}"
        if method == "exact":
            return f"<b>Exact Shapley</b> tries every combination of details, so nothing is estimated. {used}"
        if method == "integrated_gradients":
            return ("<b>Integrated Gradients</b> traces how the network's answer builds up from past cases to this one. "
                    f"The reasons add up to the score. Worked out by Captum. {used}")
        left = len(case.used) - found.metadata["background_rows"]
        gone = f" {left} more were left out, because LIME cannot use missing numbers." if left else ""
        return f"There is no Steps plot, because LIME's reasons do not add up to the score. {used}{gone}"

    def body(code):
        pages = []
        for method in methods:
            found = case.explanation(method)
            plots = [("Steps", "steps", captions["steps"], _steps_that_hold(case, [found], []))] if steps and method != "lime" else []
            plots += [("Ranked bars", "bars", captions["bars"], _bars(case, found)), ("Tug of war", "tug", captions["tug"], _tug(case, found))]
            html = _plots("why", plots, plot, code, "" if method == case.method else f'method="{method}"')
            if method == "lime":
                html = _lime_warning(case, found) + html
            pages.append((NAMES[method], f"{html}<p class='note'>{notes(method, found)}</p>"))
        return _choose("Method", pages) + "".join(f"<p class='note'>{escape(s)}</p>" for s in skipped)

    if plot not in (None, "steps", "bars", "tug"):
        raise ValueError("plot must be one of steps, bars, tug")
    if plot == "steps" and methods == ["lime"]:
        raise ValueError("LIME's reasons do not add up to the score, so there is no Steps plot; use bars or tug")
    data = pd.DataFrame([{"method": m, "detail": f, "value": case.row[f].iloc[0], "contribution": case.explanation(m).values[f]}
                         for m in methods for f in _order(case.explanation(m).values)])
    summary = (f"{case.labels[main]} was the main reason." if main is not None else
               f"No single reason stands out. Tied for first: {_leading_names(case, result)}.")
    return View("why", "Why", summary, body, data)


def _lime_warning(case, found):
    fit = found.fidelity
    text = (f"<b>Weak fit: {fit:.2f} out of 1.</b> LIME explains a simpler copy of the model. Here the copy follows the real "
            "model only loosely, so treat these reasons as rough.") if fit < .7 else (
            f"<b>Fit: {fit:.2f} out of 1.</b> LIME explains a simpler copy of the model. This is how closely the copy follows it.")
    return f"<p class='{'warn' if fit < .7 else 'note'}'>{text}</p>"


# Shaky Reasons

def _dots(mains, texts):
    """One dot for each try, filled when it matched the first. ``texts`` says what each try gave."""
    html = ""
    for main, text in sorted(zip(mains, texts), key=lambda t: t[0] != mains[0]):
        said, tip = _tipped(text)
        html += f"<span class='h' {said}><i{'' if main == mains[0] else ' class=no'}></i>{tip}</span>"
    return f"<p class='dots' role='group' aria-label='{mains.count(mains[0])} of {len(mains)}'>{html}</p>"


def _ranges(rows, side=1, what="the chance"):
    """How far each reason moved across the tries. ``rows`` holds (name, sizes in points towards ``side``)."""
    def said(sizes):
        real = [side * v for v in sizes]
        text = f"{_amount(real[0])} as it is. " if _signed(real[0]) != "0" else "Hardly moved it as it is. "
        least, most = sorted(real, key=lambda v: side * v)[::len(real) - 1] if len(real) > 1 else (real[0], real[0])
        if _signed(least) == _signed(most):
            text += f"It was {_signed(least)} in every try."
        else:
            text += f"Across the tries it went from {_signed(least)} to {_signed(most)}."
        return text + ("" if _held(sizes) else " It changed direction, so do not rely on it.")

    low = min(0, *(min(p) for _, p in rows)) * 1.2
    high = max(max(p) for _, p in rows) * 1.2 or 1
    place = lambda v: (v - low) / (high - low) * 100
    return "<div class='why flat rg'>" + "".join(
        _row(name, "", f"<u style='left:{place(min(p)):.2f}%;width:{place(max(p)) - place(min(p)):.2f}%'></u>" +
             "".join(f"<em style='left:{place(v):.2f}%'></em>" for v in p), said(p), f"{min(p):.0f} to {max(p):.0f} points")
        for name, p in rows) + (f"<div class='st ax'><b></b><span class='tr'><span>{low:.0f}</span><span>{high:.0f} points</span></span>"
                                "<span class='v'></span></div></div>") + (
        "<p class='note'>Below 0 means it pushed the other way in that try.</p>" if low <= -.5 else "")


def _held(sizes):
    """How much of the first size was there in every try. Nothing, if a try pushed the other way."""
    return min(abs(s) for s in sizes) if min(sizes) > 0 or max(sizes) < 0 else 0.


def _steps_that_hold(case, results, mains):
    """Connected steps from the average to this case. With several tries, the solid part of each was there in every one."""
    order, tries = _order(results[0].values), len(results)
    shown = order if len(order) <= 7 else [f for i, f in enumerate(order) if i < 6 or f in mains]
    rest = [f for f in order if f not in shown]
    rows = [(case.labels[f], show(case.row[f].iloc[0]), [100 * r.values[f] for r in results]) for f in shown]
    if rest:
        rows.append((f"The other {len(rest)} details", "", [100 * sum(r.values[f] for f in rest) for r in results]))
    at = [100 * results[0].baseline]
    for _, _, sizes in rows:
        at.append(at[-1] + sizes[0])
    end = 100 * results[0].prediction
    ends = [*at, end] + ([] if case.limit is None else [100 * case.limit])
    low, high = min(ends) - 2, max(ends) + 2
    place = lambda value: (value - low) / (high - low) * 100

    dot = lambda value: f"<q style='left:{place(value):.2f}%'></q>"
    line = lambda value: f"<s style='left:{place(value):.2f}%'></s>"
    html = _row(f"The average {case.noun}", "", dot(at[0]) + line(at[0]),
                f"The average chance of {case.outcome} among the past cases.", f"{at[0]:.0f}%")
    for (name, value, sizes), a, b in zip(rows, at, at[1:]):
        size, up, held = abs(sizes[0]), sizes[0] > 0, _held(sizes)
        kind, moved, solid = "up" if up else "dn", "raised" if up else "lowered", held / size if size else tries == 1
        signed = _signed(sizes[0])
        wide = abs(place(b) - place(a))
        # The number sits on the solid part when it fits there, otherwise beside the step.
        if wide * solid >= 13:
            label = f"<em class='n in' style='left:{place(a) + (1 if up else -1) * wide * solid / 2:.2f}%'>{signed}</em>"
        elif place(max(a, b)) < 87 if up else place(min(a, b)) < 13:
            label = f"<em class='n r {kind}t' style='left:{place(max(a, b)):.2f}%'>{signed}</em>"
        else:
            label = f"<em class='n l {kind}t' style='left:{place(min(a, b)):.2f}%'>{signed}</em>"
        # The name is beside the step and the note says what the tries were, so neither is repeated here.
        text = "Hardly moved the chance." if signed == "0" else (
            f"{_amount(sizes[0])}: it {moved} the chance from {a:.0f}% to {b:.0f}%.")
        least, most = sorted((_signed(min(sizes)), _signed(max(sizes))), key=lambda s: float(s.replace("\u2212", "-")), reverse=not up)
        if tries > 1:
            text += f" In the {tries} tries: " + (f"always {least}." if least == most else f"{least} to {most}.")
        if tries > 1 and not held:
            text += " It changed direction, so do not rely on it."
        html += _row(name, value, f"<i class='{kind} step' style='left:{place(min(a, b)):.2f}%;width:{wide:.2f}%;--s:{100 * solid:.1f}%'></i>"
                     f"{label}{line(b)}", text, "")
    html += _row(f"This {case.noun}", "", dot(end), f"The chance of {case.outcome}, after every step above.", f"{end:.0f}%")
    html = f"<div class='why wf'>{_limit_line(case, low, high - low)}{html}</div>"
    if tries == 1:
        return html + _COLOURS
    return (f"{html}<p class='key ks'><span><i class='gr'></i>Solid: held up in all "
            f"{tries} tries</span><span><i class='gr fade'></i>Faded: did not always hold</span></p>")


def shaky(case, method, results, mains, flips, result, plot):
    first, tries = mains[0], len(mains)
    counts = pd.Series(mains).value_counts()
    name, side = case.labels.get(first), case._side(results[0].prediction, results[0].baseline)
    ways = [_TRIES[i] if tries == len(_TRIES) else f"Try {i + 1}" for i in range(tries)]
    strongest = [f"{way}: {case.labels[m]} ranked first, {_amount(100 * r.values[m])}." if m is not None
                 else f"{way}: tied for first: {_leading_names(case, r)}." for way, m, r in zip(ways, mains, results)]
    advice, dots = "", _dots(mains, strongest)
    meaning = f"A filled dot means {name} ranked first." if first is not None else "A filled dot means a tie for first."
    if result == "too_close":
        if case.limit is None:
            stayed = f"{'above' if side > 0 else 'below'} the average"
            changed = f"The chance is {100 * case.chance:.0f}%, close to the average, and it changed sides"
            advice = f"Do not give a main reason for this score. It is not clearly {stayed}."
        else:
            stayed = case.decision
            changed = f"The chance is {100 * case.chance:.0f}%, the limit is {_limit(case)}, and the decision changed"
            advice = f"Do not give a main reason yet. A person should review this {case.noun} first."
        summary = f"Too close to call. {changed} {flips} of the {tries - 1} times we asked again."
        dots = _dots([case._side(r.prediction, r.baseline) for r in results],
                     [f"{way}: the chance was {100 * r.prediction:.1f}%" + (
                         f", and the {'limit' if case.limit is not None else 'average'} is {_limit(case) if case.limit is not None else f'{100 * r.baseline:.1f}%'}.")
                      for way, r in zip(ways, results)])
        meaning = f"A filled dot means the result was the same: {stayed}."
    elif result == "steady":
        summary = f"Steady. {name} ranked first all {tries} times."
    elif None in mains:
        summary = f"Shaky. There was a tie for first in {mains.count(None)} of {tries} tries."
        advice = "Do not name a single main reason."
    else:
        others = [f for f in counts.index if f != first]
        summary = (f"Shaky. {name} ranked first {counts[first]} of {tries} times. " +
                   ", ".join(f"{case.labels[f]} {counts[f]}" for f in others) + ".")
        advice = "Do not rely on one main reason here."
    leaders = list(dict.fromkeys(f for r in results for f in case._leaders(r)))
    rivals = list(dict.fromkeys([*leaders, *sorted(case.features, key=lambda f: -side * results[0].values[f])]))[:max(3, len(leaders))]
    points = {f: [100 * side * r.values[f] for r in results] for f in rivals}
    verb = "raised" if side > 0 else "lowered"
    ranges = _ranges([(case.labels[f], p) for f, p in points.items()], side)
    how = (f"The {tries} tries: once as it is, 3 times with nearby observed numbers, and 3 times with other past cases. "
           "A number can stay the same when there is no nearby alternative. "
           "Even a steady reason does not mean the decision is fair or correct.")
    if not case.separate_groups:
        how += " There were too few past cases for separate groups, so the groups share some."

    def body(code):
        head, rest = summary.split(". ", 1)
        plots = [("Dots", "dots", f"Each dot is one try. {meaning} {_POINT.format('dot')}", dots),
                 ("Ranges", "ranges", f"Each dot is one try. It shows how much that detail {verb} the chance. {_POINT.format('row')}", ranges)]
        if method != "lime":
            plots.insert(0, ("Steps", "steps", "Read down from the average. Point at a step, or tap it, to see what it means.",
                             _steps_that_hold(case, results, leaders)))
        given = "" if method == case.method else f'method="{method}"'
        return f"<p><b>{escape(head)}.</b> {escape(rest)}</p>{f'<p>{escape(advice)}</p>' if advice else ''}{_plots('shaky_reasons', plots, plot, code, given)}<p class='note'>{how}</p>"

    if plot not in (None, "steps", "dots", "ranges"):
        raise ValueError("plot must be one of steps, dots, ranges")
    if plot == "steps" and method == "lime":
        raise ValueError("LIME's reasons do not add up to the score, so there is no Steps plot; use dots or ranges")
    data = pd.DataFrame([{"try": i, "main_reason": m, "chance": r.prediction, **{f: r.values[f] for f in case.features}}
                         for i, (m, r) in enumerate(zip(mains, results), 1)])
    view = View("shaky_reasons", "Shaky Reasons", summary, body, data)
    view.steady, view.result = result == "steady", result
    return view


# Check the claim

VERDICTS = {"say": "Say it", "care": "Say it with care", "do_not_say": "Do not say it", "too_close": "Too close to call"}
_TRIES = ["As it is"] + ["Numbers changed"] * 3 + ["Other past cases"] * 3


def _check(name, passed, picture, text):
    said = "Held up" if passed else "Did not hold up"
    return (f"<div class='ck h' tabindex='0' role='img' aria-label='{escape(f'{name} {said}. {text}')}'><b>{escape(name)}</b><div class='pic'>{picture}</div>"
            f"<strong{'' if passed else ' class=bad'}>{said}</strong><span class='tip'>{escape(text)}</span></div>")


def _count_dots(yes):
    return ("<span class='seven'>" + "".join(f"<i{'' if y else ' class=no'}></i>" for y in sorted(yes, reverse=True)) +
            f"<span>{sum(yes)} of {len(yes)}</span></span>")


def claim(case, reason, results, mains, without, shared=dict):
    """A claim about one reason, a verdict on it, and the checks behind the verdict."""
    side, name, tries = 1 if case.chance >= case.limit else -1, case.labels.get(reason), len(results)
    chances = [r.prediction for r in results]
    same = [(c >= case.limit) == (side > 0) for c in chances]
    first = [reason is not None and m == reason for m in mains]
    # How far the score moves away from the decision when a detail is taken away.
    lost = {f: side * (case.chance - without[f]) for f in case.features}
    drivers = case._top_features(lost)
    rivals = {f: value for f, value in lost.items() if f != reason}
    rival = case._top_features(rivals)[0] if rivals else None
    tied_impact = reason in drivers and len(drivers) > 1
    checks = {"same_decision": all(same), "comes_first": all(first),
              "drives_score": drivers == (reason,) and lost[reason] > 0}
    # A case can stay under the limit and still be worse than average. Then nothing in it explains the decision.
    average = results[0].baseline
    checks["points_this_way"] = side * (case.chance - average) > 0
    passed = checks["comes_first"] + checks["drives_score"]
    verdict = "too_close" if not all(same) else "do_not_say" if not checks["points_this_way"] else ("do_not_say", "care", "say")[passed]
    # A reason that holds up can still need a second one: then neither is the reason on its own.
    parts = shared() if verdict in ("say", "care") and lost[reason] > 0 else {}
    partner = max(parts, key=lambda f: parts[f][0], default=None)
    if partner is not None and parts[partner][0] < case.SHARED:
        partner = None
    checks["counts_alone"] = partner is None
    if partner is not None:
        verdict = "care"
    others = [f for f in pd.Series(mains).value_counts().index if f != reason]
    also = case.labels[partner if partner is not None else others[0] if others else rival] if verdict == "care" and reason is not None else None
    if verdict == "too_close":
        lead = f"Do not give a reason yet. The decision itself changed when we asked again, so a person should review this {case.noun}."
    elif reason is None:
        lead = f"No single reason stands out. Tied for first: {_leading_names(case, results[0])}."
    elif not checks["points_this_way"]:
        lead = (f"Do not give a main reason. Taken together, the details pushed the other way: the chance is {100 * case.chance:.0f}%, "
                f"and the average is {100 * average:.0f}%. The decision comes from where the limit is set: {_limit(case)}.")
    elif verdict == "say":
        lead = f"You can give {name} as the main reason."
    elif partner is not None:
        lead = f"Do not give {name} as the only reason. Much of its effect needed {also} as well, so name both."
    elif verdict == "care":
        lead = f"Do not give {name} as the only reason. Name {also} as well."
    elif tied_impact:
        lead = f"Do not give {name} as the main reason. Several details had the same effect on the score."
    else:
        lead = f"Do not give {name} as the main reason. "
        lead += ("It pushed towards the opposite decision." if side * results[0].values[reason] < 0 else f"{case.labels[rival]} matters more.")
    said = f"{case.decision} mainly because of {name}." if reason is not None else f"{case.decision} for one main reason."

    def proof(command=""):
        low, high = 100 * min(chances), 100 * max(chances)
        rows = _check("Is the decision the same?", all(same), _count_dots(same),
                      f"A filled dot is a try that also gave: {case.decision}. The chance ranged from {low:.0f}% to {high:.0f}%, and the limit is {_limit(case)}.")
        if all(same) and checks["points_this_way"] and reason is not None:
            rows += _check("Does this reason come first?", all(first), _count_dots(first),
                           f"A filled dot means {name} was the only strongest reason. Ties do not count." +
                           (f" Other leaders: {', '.join(case.labels[f] for f in others)}." if others else ""))
            bar = lambda label, value, kind: (f"<p><span>{escape(label)}</span><u><i class='{kind}' style='width:{100 * value:.1f}%'></i>"
                                              f"<s style='left:{100 * case.limit:.1f}%'></s></u><em>{100 * value:.0f}%</em></p>")
            bars = bar("As it is", case.chance, "gr") + bar(f"Without {name}", without[reason], "up" if side > 0 else "dn")
            text = f"We swapped {name} for its value in each of {len(case.used):,} past cases and averaged the scores. The dashed line is the limit."
            if rival is not None:
                bars += bar(f"Without {case.labels[rival]}", without[rival], "mute")
                text += (" No other detail mattered more." if checks["drives_score"] else
                         " Several details had the same effect." if tied_impact else
                         " It did not help this decision." if lost[reason] <= 0 else f" {case.labels[rival]} mattered more.")
            rows += _check("Does it really drive the score?", checks["drives_score"], f"<div class='aw'>{bars}</div>", text)
            if partner is not None:
                rows += _check("Does it count on its own?", False, "<div class='aw'>" +
                               ("" if partner == rival else bar(f"Without {also}", without[partner], "mute")) + bar("Without both", parts[partner][1], "up" if side > 0 else "dn") + "</div>",
                               f"{100 * min(parts[partner][0], 1):.0f}% of the effect of {name} was there only because of {also}.")
        headings = ["Try", "Chance", "First reason"]
        if reason is not None:
            headings.append(f"{escape(name)}, points")
        table = _table(headings, [
            [t, f"{100 * c:.1f}%", escape(_leading_names(case, r)) if s else "The decision changed"] +
            ([f"{100 * r.values[reason]:.1f}"] if reason is not None else [])
            for t, c, s, r in zip(_TRIES, chances, same, results)])
        return (f"{rows}<details><summary>See all {tries} tries</summary>{table}"
                f"<p class='note'>Reasons: {NAMES[case.method]}, compared with {len(case.used):,} past cases. "
                f"Numeric trials use nearby observed values, which can include the original value.</p></details>{command}"
                "<p class='note'>A verdict describes the model, not whether the decision is fair or correct. “Say it” can be wrong.</p>")

    def body(code):
        given = "" if reason == mains[0] else repr(reason)
        command = f"<p class='cmd'>In code: <code>case.check_claim({escape(given, quote=False)})</code></p>" if code else ""
        return (f"<div class='cl'><div class='claim'><p>“{escape(said)}”</p><p class='verd'>{VERDICTS[verdict]}</p><p>{escape(lead)}</p></div>"
                f"<h3>The reasons</h3><p class='note'>Point at a step, or tap it, to see what it means.</p>{_steps_that_hold(case, results, [*mains, reason])}"
                f"<h3>The checks</h3>{proof(command)}</div>")

    data = pd.DataFrame([{"try": i, "what_changed": t, "chance": c, "same_decision": s, "first_reason": m, "contribution": r.values.get(reason)}
                         for i, (t, c, s, m, r) in enumerate(zip(_TRIES, chances, same, mains, results), 1)])
    view = View("check_claim", "Can you say this, and stand behind it?", f"“{said}” {VERDICTS[verdict]}. {lead}", body, data)
    view.verdict, view.reason, view.checks, view.without = verdict, reason, checks, dict(without)
    view.together = {f: part for f, (part, _) in parts.items()}
    # Studio shows these parts in different places.
    view._said, view._lead, view._also, view._proof = said, lead, also, proof
    return view


# Second Opinion

def _agreement(names, orders, label, did):
    """Two lists, strongest first, joined by lines. ``did`` says what one method found for one item."""
    n = min(7, len(orders[0]))
    y = lambda i: (i + .5) / n * 100
    here, there = orders
    lines = "".join(f"<line x1='0' y1='{y(i):.2f}' x2='100' y2='{y(there.index(f)):.2f}'{'' if there.index(f) == i else ' class=x'} ></line>"
                    for i, f in enumerate(here[:n]) if there.index(f) < n)

    def column(name, order):
        rows = ""
        for f in order[:n]:
            text = " ".join(f"{m} puts it at number {o.index(f) + 1}: {did(m, f)}" for m, o in zip(names, orders))
            said, tip = _tipped(f"{label(f)}. {text}")[0], _tipped(text)[1]
            rows += f"<li class='h' {said}>{escape(label(f))}{tip}</li>"
        return f"<div class='col'><h4>{escape(name)}</h4><ol>{rows}</ol></div>"
    return (f"<div class='slope'>{column(names[0], here)}<svg viewBox='0 0 100 100' preserveAspectRatio='none' aria-hidden='true' style='height:{48 * n}px'>"
            f"{lines}</svg>{column(names[1], there)}</div>")


def second(case, first, a, other, b, plot):
    va, vb = a.values, b.values
    oa, ob = _order(va), _order(vb)
    same = next((i for i, (x, y) in enumerate(zip(oa, ob)) if x != y), len(oa))
    against = [f for f in oa[:SHOWN] if va[f] * vb[f] < 0]
    na, nb = NAMES[first], NAMES[other]
    if same > 1:
        summary = f"They agree on the {'whole order' if same == len(oa) else f'top {same} reasons, in the same order'}."
    elif same == 1:
        summary = "They agree on the strongest reason, but not on the order after it."
    else:
        summary = f"They disagree on the strongest reason. {na} says {case.labels[oa[0]]}. {nb} says {case.labels[ob[0]]}."
    notes = [f"They also disagree on the direction of: {', '.join(case.labels[f] for f in against)}."] if against else []
    for name, fit in ((na, _fit(a)), (nb, _fit(b))):
        if fit is not None:
            notes.append(f"{name}'s fit is {fit:.2f} out of 1, so treat this as light support, not proof." if fit < .7 else f"{name}'s fit is {fit:.2f} out of 1.")

    def sides():
        def bar(name, value, most):
            said, tip = _tipped(f"{name}: {moved(value)}")
            return (f"<p class='h' {said}><span>{escape(name)}</span><i class='{'up' if value > 0 else 'dn'}' style='--w:{abs(value) / most if most else 0:.4f}'></i>"
                    f"<em>{_signed(100 * value)}</em>{tip}</p>")
        ma, mb = abs(va[oa[0]]), abs(vb[ob[0]])
        return ("<div class='duo two'>" + "".join(f"<div>{_label(case.labels[f])}<div>{bar(na, va[f], ma)}{bar(nb, vb[f], mb)}</div></div>" for f in oa[:6]) +
                "</div>" + _COLOURS)

    def moved(value):
        return "it hardly moved the chance." if _signed(100 * value) == "0" else f"it {_did(value)} by {_amount(100 * value)[1:]}."

    def agreement():
        found = {na: va, nb: vb}
        return _agreement((na, nb), (oa, ob), case.labels.get, lambda m, f: moved(found[m][f]))

    def body(code):
        plots = [("Side by side", "sides", "Each method's longest bar is its strongest reason. Compare the order and the colours, not the exact lengths. " +
                  _POINT.format("bar"), sides()),
                 ("Agreement", "agreement", "The strongest reason is at the top of each list. A flat line means both methods put it in the same place. " +
                  _POINT.format("name"), agreement())]
        head = summary if same else summary.split(". ", 1)[0] + "."
        rest = "" if same else summary.split(". ", 1)[1]
        return (f"<p><b>{escape(head)}</b> {escape(' '.join(([rest] if rest else []) + notes))}</p>" +
                _plots("second_opinion", plots, plot, code, f'"{first}", "{other}"'))

    if plot not in (None, "sides", "agreement"):
        raise ValueError("plot must be one of sides, agreement")
    data = pd.DataFrame({"detail": oa, first: [va[f] for f in oa], other: [vb[f] for f in oa],
                         f"{first}_place": range(1, len(oa) + 1), f"{other}_place": [ob.index(f) + 1 for f in oa]})
    view = View("second_opinion", "Second Opinion", " ".join([summary, *notes]), body, data)
    view.agree = same
    return view


# Tipping Points

def _dot(kind, x, y, text):
    """A mark on a map or line. Its explanation opens in the half of the picture away from it."""
    said, tip = _tipped(text)
    return f"<i class='{kind} pt' style='left:{x:.2f}%;top:{y:.2f}%' {said}></i>{tip.replace('tip', 'tip hi' if y > 50 else 'tip lo', 1)}"


def _flip_text(case, f, found):
    """What one change on its own does."""
    return (f"{case.labels[f]} of {show(found[f]['value'])} instead of {show(case.row[f].iloc[0])} flips the decision. "
            f"The chance becomes {100 * found[f]['chance']:.1f}%, and the limit is {_limit(case)}.")


def _end(values, i):
    """An end of an axis, rounded to suit its length."""
    wide = float(values[-1] - values[0]) or 1
    return show(round(float(values[i]), 2 - int(np.floor(np.log10(wide)))))


def _tag(text, x, y, under=False, away=False, beside=False):
    if beside:
        return f"<span class='at {'west' if x > 50 else 'east'}' style='left:{x:.2f}%;top:{y:.2f}%'>{escape(text)}</span>"
    under = y < 14 or (under and y <= 86)
    kind = "at" + (" bl" if under else "") + (" end" if (x > 80 if not away else x > 50) else " start" if (x < 20 or away) else "")
    return f"<span class='{kind}' style='left:{x:.2f}%;top:{y:.2f}%'>{escape(text)}</span>"


def _zone(text, spot):
    return f"<b class='zone {spot}'>{escape(text)}</b>"


def _map(case, a, b, found, grid):
    xs, ys, chance = grid
    nx, ny, over = len(xs), len(ys), chance >= case.limit
    cells = ""
    for j in range(ny):
        i = 0
        while i < nx:
            k = i
            while k < nx and over[j, k] == over[j, i]:
                k += 1
            if over[j, i]:
                cells += f"<rect x='{i}' y='{ny - 1 - j}' width='{k - i}' height='1.05'></rect>"
            i = k
    fx = lambda v: 100 * ((v - xs[0]) / (xs[1] - xs[0]) + .5) / nx
    fy = lambda v: 100 - 100 * ((v - ys[0]) / (ys[1] - ys[0]) + .5) / ny
    x, y = fx(float(case.row[a].iloc[0])), fy(float(case.row[b].iloc[0]))
    lines = marks = ""
    if found[a]:
        t = fx(found[a]["value"])
        lines += f"<line x1='{x:.2f}' y1='{y:.2f}' x2='{t:.2f}' y2='{y:.2f}'></line>"
        marks += _dot("tp " + ("l" if t < x else "r"), t, y, _flip_text(case, a, found)) + _tag(show(found[a]["value"]), t, y)
    if found[b]:
        t = fy(found[b]["value"])
        lines += f"<line x1='{x:.2f}' y1='{y:.2f}' x2='{x:.2f}' y2='{t:.2f}'></line>"
        marks += _dot("tp " + ("d" if t > y else "u"), x, t, _flip_text(case, b, found)) + _tag(show(found[b]["value"]), x, t, under=t > y, beside=t < 14 if t < y else t > 86)
    me = (f"This {case.noun} now: {case.labels[a]} {show(case.row[a].iloc[0])}, {case.labels[b]} {show(case.row[b].iloc[0])}. "
          f"The chance is {100 * case.chance:.1f}%, and the limit is {_limit(case)}.")
    # Each name goes in the corner that has the most of its own colour, away from the marks.
    corners = {"tl": over[ny // 2:, :nx // 2][::-1], "tr": over[ny // 2:, nx // 2:], "bl": over[:ny // 2, :nx // 2], "br": over[:ny // 2, nx // 2:]}
    here = ("t" if y < 50 else "b") + ("l" if x < 50 else "r")
    names = ""
    for state, text in ((True, case.above), (False, case.below)):
        share = {c: float((part == state).mean()) - (.2 if c == here else 0) for c, part in corners.items()}
        spot = max(share, key=share.get)
        if share[spot] > .5:
            names += _zone(text, spot)
            corners.pop(spot)
    return (f"<div class='plot'><span class='yl'>{escape(case.labels[b])}, from {_end(ys, 0)} up to {_end(ys, -1)}</span>"
            f"<div class='map'><svg viewBox='0 0 {nx} {ny}' preserveAspectRatio='none' aria-hidden='true'>{cells}</svg>"
            f"<svg class='arrows' viewBox='0 0 100 100' preserveAspectRatio='none' aria-hidden='true'>{lines}</svg>{names}{marks}{_dot('me', x, y, me)}</div>"
            f"<div class='xl'><span>{_end(xs, 0)}</span><span>{escape(case.labels[a])}</span><span>{_end(xs, -1)}</span></div></div>")


def _line(case, a, found, line):
    xs, chance = line
    top = min(100, 10 * np.ceil(max(100 * chance.max(), 100 * case.limit) * 1.1 / 10))
    fx = lambda v: 100 * (v - xs[0]) / (xs[-1] - xs[0])
    fy = lambda v: 100 - 100 * v / top
    now = float(case.row[a].iloc[0])
    points = " ".join(f"{fx(v):.2f},{fy(100 * c):.2f}" for v, c in zip(xs, chance))
    # Points to read along the line, clear of the two marks.
    taken = [fx(now)] + ([fx(found[a]["value"])] if found[a] else [])
    marks = "".join(_dot("rd", fx(xs[i]), fy(100 * chance[i]), f"At about {_end(xs, i)}, the chance is {100 * chance[i]:.1f}%.")
                    for i in np.unique(np.linspace(0, len(xs) - 1, 9).round().astype(int)) if min(abs(fx(xs[i]) - t) for t in taken) > 6)
    marks += _dot("me", fx(now), fy(100 * case.chance), f"{case.labels[a]} is {show(now)} now. The chance is {100 * case.chance:.1f}%, and the limit is {_limit(case)}.") + _tag(f"Now: {show(now)}", fx(now), fy(100 * case.chance), under=case.chance < case.limit, away=True)
    if found[a]:
        t = found[a]
        marks += _dot("me ring", fx(t["value"]), fy(100 * t["chance"]), _flip_text(case, a, found)) + _tag(
            f"Flips: {show(t['value'])}", fx(t["value"]), fy(100 * t["chance"]), under=case.chance >= case.limit, away=True)
    left = fx(now) > 50
    return (f"<div class='plot'><span class='yl'>Chance of {escape(case.outcome)}, up to {top:.0f}%</span><div class='map ln'>"
            f"<i class='over' style='height:{fy(100 * case.limit):.1f}%'></i><svg class='arrows' viewBox='0 0 100 100' preserveAspectRatio='none' aria-hidden='true'>"
            f"<polyline points='{points}'></polyline></svg>{_zone(case.above, 'tl' if left else 'tr')}{_zone(case.below, 'br' if left else 'bl')}{marks}</div>"
            f"<div class='xl'><span>{_end(xs, 0)}</span><span>{escape(case.labels[a])}</span><span>{_end(xs, -1)}</span></div></div>")


def tipping(case, details, found, line, grid, both, plot, chosen):
    flips = [f for f in details if found[f]]
    now = {f: float(case.row[f].iloc[0]) for f in details}
    other = case.below if case.chance >= case.limit else case.above
    if flips:
        nearest = flips[0]
        summary = f"{case.labels[nearest]} of {show(found[nearest]['value'])} instead of {show(now[nearest])} would flip the decision."
    else:
        summary = "No single change to these details flips the decision, within the values seen in past cases."
    table = _table(["Change only this", "Now", "Flips at"],
                   [[escape(case.labels[f]), escape(show(now[f])), f"<b>{escape(show(found[f]['value']))}</b>" if found[f] else "Does not flip"] for f in details])
    wide = max(100 * case.chance, 100 * case.limit, *(100 * found[f]["chance"] for f in flips)) * 1.15
    rows = [("As it is now", "", case.chance, f"The chance is {100 * case.chance:.1f}%, and the limit is {_limit(case)}.")] + [
        (case.labels[f], f"{show(now[f])} to {show(found[f]['value'])}", found[f]["chance"], _flip_text(case, f, found)) for f in flips]
    before = f"<div class='why'>{_limit_line(case, 0, wide)}" + "".join(
        _row(n, v, f"<i class='{'up' if c >= case.limit else 'dn'}' style='left:0;width:{100 * c / wide * 100:.2f}%'></i>", text,
             f"{100 * c:.1f}%{' ' + escape((case.above if c >= case.limit else case.below).lower()) if case.named_decision else ''}")
        for n, v, c, text in rows) + "</div>"
    plots = []
    if grid is not None:
        plots.append(("Map", "map", f"The dot is this {case.noun}. " + ("Each arrow stops where the decision flips." if any(found[f] for f in details[:2]) else
                      "No change to one of these alone flips the decision.") + f" {_POINT.format('mark')}", _map(case, *details[:2], found, grid) + table))
    towards = "" if not found[details[0]] else (" Follow it to the " + ("left" if found[details[0]]["value"] < now[details[0]] else "right") + " until the decision flips.")
    plots.append(("Line", "line", f"How the chance changes as only {case.labels[details[0]]} changes.{towards} {_POINT.format('dot')}", _line(case, details[0], found, line) + table))
    if flips:
        plots.append(("Before and after", "before_after", f"Each row changes only that one detail, just enough to flip the decision. {_POINT.format('bar')}", before))
    if both:
        a, b = details[:2]

        def cut(f):
            alone, shared = found[f]["value"] - now[f], both[f] - now[f]
            word = "less" if alone < 0 else "more"

            def row(name, kind, size, to, how):
                said, tip = _tipped(f"{name}: {case.labels[f]} goes from {show(now[f])} to {show(to)}{how}.")
                return (f"<p class='h' {said}><span>{name}</span><i class='{kind}' style='--w:{size / alone * .95:.4f}'></i>"
                        f"<em>{escape(show(round(abs(size), 10)))} {word}</em>{tip}</p>")
            other_one = case.labels[b if f == a else a]
            rows = (row("Alone", "mute", alone, found[f]["value"], ", and nothing else changes") +
                    row("Together", "dn", shared, both[f], f", and {other_one} changes too"))
            return f"<div>{_label(case.labels[f])}<div>{rows}</div></div>"
        plots.append(("Combined changes", "combined", f"Sharing the change between two details means a smaller change to each one. {_POINT.format('bar')}",
                      f"<div class='duo cut'>{cut(a)}{cut(b)}</div><p class='res'>{escape(case.labels[a])} {escape(show(both[a]))} and {escape(case.labels[b])} "
                      f"{escape(show(both[b]))} together: <b>{100 * both['chance']:.1f}%{', ' + escape(other.lower()) if case.named_decision else ''}</b></p>"))
    known = [p[1] for p in plots]
    if plot is not None and plot not in known:
        reasons = {"map": "Map needs two details", "before_after": "No single change flips the decision", "combined": "No shared change was found for these two details"}
        raise ValueError(reasons.get(plot, "plot must be one of map, line, before_after, combined"))
    notes = ["These are answers from the model, not a promise of a different result."]
    if not chosen:
        notes.insert(0, "You did not say which details can really change, so these are the numbers that mattered most.")
    back = [case.labels[f] for f in flips if not found[f]["stays"]]
    if back:
        notes.insert(0, f"Going further can flip it back for: {', '.join(back)}.")

    def body(code):
        given = ", ".join(f'"{f}"' for f in details)
        return f"<p>{escape(summary)}</p>{_plots('tipping_points', plots, plot, code, given)}<p class='note'>{escape(' '.join(notes))}</p>"

    data = pd.DataFrame([{"detail": f, "now": now[f], "flips_at": found[f]["value"] if found[f] else np.nan,
                          "chance_there": found[f]["chance"] if found[f] else np.nan} for f in details])
    view = View("tipping_points", "Tipping Points", summary, body, data)
    view.together = both
    return view


# The case itself, and the report

def _facts(case):
    lead = f"The chance of {escape(case.outcome)} is {100 * case.chance:.1f}%"
    if case.limit is not None:
        lead = f"<b>{escape(case.decision)}.</b> {lead}, and the limit is {_limit(case)}"
    return f"{lead}."


def _compared(case):
    used, given = len(case.used), len(case.background)
    return f"Compared with {used:,} past cases" + (f", picked at random from {given:,}." if given > used else ".")


def card(case):
    rows = [["Why the model gave this score", "<code>case.why()</code>"], ["Whether the main reason holds up", "<code>case.shaky_reasons()</code>"],
            ["Whether another method agrees", "<code>case.second_opinion()</code>"]]
    if case.limit is not None:
        rows += [["What would flip the decision", "<code>case.tipping_points()</code>"],
                 ["Whether you can give a reason and stand behind it", "<code>case.check_claim()</code>"]]
    rows.append(["A page to share", "<code>case.report(\"report.html\")</code>"])
    return f"<div class='oa'><style>{CSS}</style><p>{_facts(case)}<br>{_compared(case)}</p><div class='menu'>{_table(['To see', 'Run'], rows)}</div></div>"


def _score_reason(case):
    """Without a decision limit, describe only stability relative to the average."""
    results, _, _, result = case._holds_up(case.method)
    if result == "too_close":
        return "That is too close to the average to give a main reason."
    leaders = dict.fromkeys(f for r in results for f in case._leaders(r))
    named = [f"<b>{escape(case.labels[f])}: {escape(show(case.row[f].iloc[0]))}</b>" for f in leaders]
    if result == "steady":
        return f"The main reason was {named[0]}."
    return f"No single reason stands out. The strongest were {', '.join(named[:-1])} and {named[-1]}."


def _decision_reason(case, checked):
    verdict = f"<b>{VERDICTS[checked.verdict]}.</b>"
    if checked.verdict == "say":
        feature = checked.reason
        value = show(case.row[feature].iloc[0])
        return f"{verdict} The main reason was <b>{escape(case.labels[feature])}: {escape(value)}</b>."
    return f"{verdict} {escape(checked._lead)}"


def write_report(case, path, made, title):
    result = case.explanation()
    if title is None:
        what = f"Why this {case.noun} was {case.decision.lower()}" if case.named_decision and case.decision else f"Why this {case.noun} scored {100 * case.chance:.0f}%"
        title = what
    lead = f"The model put the chance of {escape(case.outcome)} at <b>{100 * case.chance:.0f}%</b>. "
    if case.limit is not None:
        checked = made.get("check_claim") or case.check_claim()
        lead += f"The limit is {_limit(case)}. " + _decision_reason(case, checked)
    else:
        lead += _score_reason(case)
    heads = {"check_claim": "Can you rely on the main reason?", "why": "What moved the score",
             "shaky_reasons": "Does the same detail rank first?", "second_opinion": "Does a second method agree?",
             "tipping_points": "What would change the decision?"}
    parts = ""
    for name, view in made.items():
        # The verdict is already in the opening and the plots have their own sections.
        body = f"<div class='cl'>{view._proof()}</div>" if name == "check_claim" else view._body(False)
        parts += f"<section><h2>{heads[name]}</h2>{body}</section>"
    details = _table(["Detail", "Value"], [["Method", NAMES[case.method]], ["Details used by the model", str(len(case.features))],
                                           ["Average for the past cases", f"{100 * result.baseline:.1f}%"], ["Exact score", f"{100 * case.chance:.1f}%"]])
    about = (f"<section><h2>About this report</h2><p>It describes how the model behaves. It does not prove what causes {escape(case.outcome)}. "
             f"{_compared(case)}</p><details><summary>Technical details</summary>{details}</details><p class='note'>Made with OpenAssure AI</p></section>")
    name = f"<p class='q'>{escape(case.name)}</p>" if case.name else ""
    return write_page(path, _page(title, f"{name}<h1>{escape(title)}</h1><p class='lead'>{lead}</p>{parts}{about}"))


def _page(title, body):
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{escape(title)}</title><style>body{{margin:0;background:#fff}}{CSS}</style></head><body><main class='oa page'>{body}</main></body></html>")


_SWITCH = "".join(f".oa .pick>.i{i}:checked~.p{i}{{display:block}}.oa .pick>.i{i}:checked~.tabs .l{i}{{color:#17253b;font-weight:600;border-color:#17253b}}"
                  f".oa .pick>.i{i}:focus-visible~.tabs .l{i}{{outline:2px solid #1f5f8b;outline-offset:2px}}" for i in range(4))
CSS = (".oa{--o:#d0582b;--b:#2a6fc4;--k:#17253b;--m:#526477;--l:#dce4ed;color-scheme:light;background:#fff;color:var(--k);font:16px/1.6 'Segoe UI',system-ui,sans-serif;"
       "padding:12px 16px;max-width:860px;box-sizing:border-box;container-type:inline-size}.oa *{box-sizing:border-box;min-width:0}.oa p{margin:0 0 12px}.oa.page{font-size:17px;max-width:868px;margin:auto;padding:52px 24px 80px}"
       ".oa h1{font-size:40px;line-height:1.1;margin:0 0 14px}.oa h2{font-size:25px;line-height:1.25;margin:0 0 8px}.oa section{margin-top:64px}.oa .q,.oa .note,.oa .cap,.oa .cmd{color:var(--m)}.oa .q{margin:0 0 4px}"
       ".oa .lead{font-size:20px}.oa .note{margin:16px 0 0;font-size:15px}.oa .cap{margin:18px 0 0}.oa .cmd{margin:16px 0 0;font-size:14px}.oa code{font:14px Consolas,Menlo,monospace;background:none;color:inherit}.oa .warn{background:#fff3d6;border-radius:8px;padding:12px 16px;margin:14px 0 4px}"
       ".oa .pick{position:relative;margin-top:12px}.oa .pick .pick{margin-top:0}.oa .pick>input{position:absolute;opacity:0;width:1px;height:1px;margin:0}.oa .tabs{display:flex;flex-wrap:wrap;gap:0 22px;border-bottom:1px solid var(--l)}"
       ".oa .tabs span{color:var(--m);font-size:15px;padding:11px 0;min-width:56px}.oa .tabs label{font-size:16px;padding:10px 0;min-height:44px;margin:0 0 -1px;color:#1f5f8b;cursor:pointer;border-bottom:3px solid transparent;font-weight:400}.oa .p{display:none}" + _SWITCH +
       ".oa .why{position:relative;margin:28px 0 0;padding-top:34px;--a:210px;--c:140px}.oa .st{display:grid;grid-template-columns:var(--a) 1fr var(--c);align-items:center;min-height:50px}.oa .st b,.oa .duo b{font-weight:600;line-height:1.3;padding-right:12px;overflow-wrap:anywhere}"
       ".oa .st small{display:block;font-size:14px;font-weight:400;color:var(--m)}.oa .tr{position:relative;height:24px}.oa .tr i{position:absolute;top:0;bottom:0;border-radius:3px;min-width:2px}.oa .v{padding-left:14px;font-size:15px}"
       ".oa .up{background:var(--o)}.oa .dn{background:var(--b)}.oa .ink{background:var(--k)}.oa .mute{background:#a9b6c4}.oa .lim{position:absolute;top:0;bottom:0;left:calc(var(--a) + (100% - var(--a) - var(--c))*var(--x));border-left:2px dashed #7b8a9b}"
       ".oa .lim span{position:absolute;left:8px;top:-4px;white-space:nowrap;font-size:14px;color:var(--m)}.oa .lim .before{left:auto;right:8px}.oa .flat{padding-top:0;margin-top:20px}"
       ".oa .tug{display:grid;grid-template-columns:1fr 1fr;margin-top:24px}.oa .side.dn{background:none;padding-right:18px;border-right:2px solid var(--k);text-align:right}.oa .side.up{background:none;padding-left:18px}.oa h4{font-size:17px;margin:0 0 18px;line-height:1.3}"
       ".oa .side h4 span{display:block;font-size:25px}.oa .side p{margin:0 0 14px;line-height:1.3}.oa .side b{font-weight:600}.oa .side p span{margin-left:6px;color:var(--m);white-space:nowrap}.oa .side i{display:block;height:20px;border-radius:3px;margin-top:5px;min-width:3px}.oa .side.dn i{background:var(--b);margin-left:auto}.oa .side.up i{background:var(--o)}"
       ".oa .dots{display:flex;gap:10px;margin:18px 0}.oa .dots i{display:block;width:28px;height:28px;border-radius:50%;background:var(--k);border:3px solid var(--k)}.oa .dots .no{background:#fff}"
       ".oa .rg .st{min-height:58px}.oa .rg .tr{border-bottom:1px solid var(--l)}.oa .tr u{position:absolute;top:2px;height:20px;border-radius:10px;background:#dbe1e8}.oa .tr em{position:absolute;top:5px;width:14px;height:14px;margin-left:-7px;border-radius:50%;background:var(--k);opacity:.75}.oa .rg .ax{min-height:28px}.oa .ax .tr{border:0;display:flex;justify-content:space-between;color:var(--m);font-size:14px}"
       ".oa .duo{margin:22px 0 0;display:grid;gap:18px}.oa .duo>div{display:grid;grid-template-columns:210px 1fr;align-items:center}.oa .duo p{display:flex;align-items:center;gap:12px;margin:3px 0;font-size:15px}.oa .duo p span{flex:0 0 var(--n,90px);color:var(--m);line-height:1.2}.oa .duo p i{flex:none;height:18px;border-radius:3px;min-width:2px;width:calc(var(--w)*(100% - 102px))}"
       ".oa .cut p i{width:calc(var(--w)*(100% - 230px))}.oa .duo em{font-style:normal;white-space:nowrap}.oa .res{margin:24px 0 0;font-size:17px}.oa .key{margin:20px 0 0;color:var(--m);font-size:14px}.oa .key i{display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:6px;vertical-align:-2px}.oa .key .dn{margin-left:18px}"
       ".oa .slope{display:grid;grid-template-columns:minmax(0,210px) minmax(44px,1fr) minmax(0,210px);gap:0 14px;margin-top:22px;align-items:end}.oa .slope h4{margin:0 0 6px}.oa .slope ol{list-style:none;margin:0;padding:0}.oa .slope li{height:48px;margin:0;display:flex;align-items:center;line-height:1.25;overflow-wrap:anywhere}.oa .slope .col:first-child li{justify-content:flex-end}.oa .slope .col:first-child{text-align:right}"
       ".oa .slope svg{width:100%}.oa .slope line{stroke:#7b8a9b;stroke-width:3;vector-effect:non-scaling-stroke}.oa .slope line.x{stroke:var(--o)}"
       ".oa .plot{margin:22px 0}.oa .map{position:relative;height:380px;background:#e2edf9}.oa .map svg{position:absolute;inset:0;width:100%;height:100%;fill:#fbe8df}.oa .arrows line,.oa .arrows polyline{stroke:var(--k);stroke-width:2;fill:none;vector-effect:non-scaling-stroke}.oa .arrows polyline{stroke-width:3}.oa .over{position:absolute;left:0;right:0;top:0;background:#fbe8df;border-bottom:2px dashed #7b8a9b}"
       ".oa .zone,.oa .at,.oa .tp,.oa .me{position:absolute}.oa .zone{font-size:18px;max-width:46%}.oa .zone.tl,.oa .zone.tr{top:6%}.oa .zone.bl,.oa .zone.br{bottom:6%}.oa .zone.tl,.oa .zone.bl{left:4%}.oa .zone.tr,.oa .zone.br{right:4%;text-align:right}.oa .yl,.oa .xl{color:var(--m);font-size:14px}.oa .yl{display:block;margin-bottom:6px}.oa .xl{display:flex;justify-content:space-between;gap:12px;margin-top:6px}"
       ".oa .me{width:18px;height:18px;border-radius:50%;background:var(--k);margin:-9px}.oa .ring{background:#fff;border:4px solid var(--k)}.oa .tp{width:0;height:0;border:8px solid transparent}.oa .tp.l{border-right:12px solid var(--k);border-left:0;margin:-8px 0 0 -2px}.oa .tp.r{border-left:12px solid var(--k);border-right:0;margin:-8px 0 0 -10px}.oa .tp.d{border-top:12px solid var(--k);border-bottom:0;margin:-10px 0 0 -8px}.oa .tp.u{border-bottom:12px solid var(--k);border-top:0;margin:-2px 0 0 -8px}"
       ".oa .at{font-weight:600;text-shadow:0 0 3px #fff,0 0 3px #fff,0 0 5px #fff,0 0 5px #fff;white-space:nowrap;transform:translate(-50%,-36px)}.oa .at.bl{transform:translate(-50%,10px)}.oa .at.end{transform:translate(calc(-100% + 12px),-38px)}.oa .at.end.bl{transform:translate(calc(-100% + 12px),10px)}.oa .at.start{transform:translate(-8px,-38px)}.oa .at.start.bl{transform:translate(-8px,10px)}.oa .at.west{transform:translate(calc(-100% - 14px),-50%)}.oa .at.east{transform:translate(14px,-50%)}"
       ".oa .say{font-size:25px;line-height:1.9;margin:16px 0 8px;white-space:pre-wrap;overflow-wrap:anywhere}.oa .say span,.oa .say del{padding:4px 5px;border-radius:5px;box-decoration-break:clone;-webkit-box-decoration-break:clone}.oa .say del{text-decoration-thickness:3px;color:var(--m);background:#edf0f4}.oa .by{font-size:15px;font-weight:400;color:var(--m);margin:16px 0 -12px}.oa .big{font-size:26px;line-height:1.3;font-weight:600;margin:0 0 14px;white-space:pre-wrap;overflow-wrap:anywhere}"
       ".oa .sh{background:#fff;border:2px solid var(--k)}.oa .tr .sh{border-left:0}.oa .tr .all{border-left:2px solid var(--k)}.oa .ks span{display:inline-block;margin-right:18px}.oa .ks u{display:inline-block;width:8px;height:8px;border-radius:50%;box-shadow:inset 0 0 0 1.5px #8a5a00;margin-right:6px}.oa .ks .wd{background:#7b8a9b;box-shadow:none}.oa .ramp i{width:120px;margin:0 8px;background:linear-gradient(90deg,rgb(150,190,235),rgb(12,40,84))}.oa .sw{--c:0px}.oa .sw .st{min-height:90px;grid-template-columns:var(--a) 1fr}.oa .sw .tr{height:86px;border-bottom:1px solid #eef2f6}.oa .sw em{top:50%;width:6px;height:6px;margin:-3px;opacity:.85}.oa .sw em.no{background:#fff;box-shadow:inset 0 0 0 1.5px #8a5a00}.oa .sw em.wd{background:#7b8a9b}.oa .sw s{position:absolute;top:0;bottom:0;border-left:1px solid #7b8a9b}.oa .sw .ax{min-height:28px}.oa .sw .ax .tr{height:24px;border:0}.oa .zero{position:absolute;transform:translateX(-50%)}"
       ".oa .wf{--a:165px;--c:46px;margin-top:14px;padding-top:26px}.oa .wf .st{min-height:36px}.oa .wf .st b{font-size:14px;line-height:1.25}.oa .wf .st small{font-size:13px}.oa .wf .tr{height:20px;z-index:0}.oa .wf .v{font-size:14px;font-weight:600;padding-left:8px;white-space:nowrap}.oa .wf .lim span{font-size:13px}"
       ".oa .wf .step{--c1:var(--o);--c2:#f0c5b6;min-width:7px;border-radius:0;background:linear-gradient(90deg,var(--c1) var(--s),var(--c2) var(--s));clip-path:polygon(0 0,calc(100% - 7px) 0,100% 50%,calc(100% - 7px) 100%,0 100%)}.oa .wf .dn.step{--c1:var(--b);--c2:#b9d1ee;background:linear-gradient(270deg,var(--c1) var(--s),var(--c2) var(--s));clip-path:polygon(7px 0,100% 0,100% 100%,7px 100%,0 50%)}"
       ".oa .wf .n{top:0;width:auto;height:20px;margin:0;border-radius:0;background:none;opacity:1;font-style:normal;font-weight:600;font-size:13px;line-height:20px;white-space:nowrap;z-index:1}.oa .wf .in{color:#fff;transform:translateX(-50%)}.oa .wf .r,.oa .wf .l{height:16px;line-height:16px;top:2px;padding:0 3px;background:#fff}.oa .wf .r{margin-left:4px}.oa .wf .l{transform:translateX(calc(-100% - 4px))}.oa .wf .upt{color:#a63d14}.oa .wf .dnt{color:#1f5a9e}"
       ".oa .wf s{position:absolute;top:10px;height:42px;border-left:1px solid #a9b6c4;z-index:-1}.oa .wf q{position:absolute;quotes:none;width:12px;height:12px;border-radius:50%;background:var(--k);top:4px;margin-left:-6px}.oa .gr{background:#526477}.oa .fade{opacity:.32}"
       ".oa .h{position:relative;outline:0}.oa .h:hover b,.oa .h:focus b{color:#1f5f8b}.oa .h:focus-visible{box-shadow:0 0 0 2px #1f5f8b}.oa .tip{display:none;position:absolute;z-index:9;left:60px;right:0;top:calc(100% - 2px);background:#fff;color:#3d4c60;border:1px solid #d3dbe4;border-radius:8px;padding:8px 12px;font-size:14px;line-height:1.5;box-shadow:0 3px 12px rgba(23,37,59,.1);pointer-events:none}.oa .h:hover>.tip,.oa .h:focus>.tip{display:block}.oa:has(.h:hover) .h:focus:not(:hover)>.tip{display:none}"
       ".oa .cl{font-size:15px}.oa .cl h3{font-size:16px;line-height:1.3;margin:28px 0 2px}.oa .cl .note{margin-top:4px;font-size:14px}.oa .cl>.note{margin-top:14px}.oa .claim{margin-top:14px;padding:16px 20px;background:#f4f6f9;border-radius:10px}.oa .claim p{margin:0}.oa .claim .verd{font-size:25px;font-weight:700;line-height:1.2;margin:8px 0 4px}"
       ".oa .vb{--c:0px;padding-top:0}.oa .side p u{display:flex;align-items:center;gap:6px;text-decoration:none;margin-top:4px}.oa .side.dn p u{flex-direction:row-reverse}.oa .side.dn p u i{margin:0}.oa .side p u i{flex:none;margin:0;color:#fff;font:600 13px/20px 'Segoe UI',system-ui,sans-serif;text-align:center}.oa .side em{font-style:normal;font-weight:600;font-size:13px}.oa .side.up em{color:#a63d14}.oa .side.dn em{color:#1f5a9e}.oa .side p .tip{margin:0;left:0;white-space:normal;text-align:left;line-height:1.5;color:#3d4c60}"
       ".oa .side .tip,.oa .dots .tip,.oa .map .tip,.oa .duo .tip{font-weight:400;font-size:14px}.oa .side p:not(:hover):not(:focus) .tip{display:none}.oa .side p:hover .tip,.oa .side p:focus .tip{display:block}.oa .dots{position:relative}.oa .dots .h{position:static;line-height:0;border-radius:50%;cursor:default}.oa .dots .tip{left:0;right:auto;top:calc(100% + 6px);line-height:1.5}"
       ".oa .duo .two em,.oa .two em{font-weight:600}.oa .two p i{width:calc(var(--w)*(100% - 150px))}.oa .duo p .tip{color:#3d4c60;line-height:1.5}.oa .pt{outline:0}.oa .pt:focus-visible{box-shadow:0 0 0 3px #7fb0e0}.oa .map .tip{left:10px;right:10px;width:fit-content;max-width:calc(100% - 20px)}.oa .map .hi{top:10px}.oa .map .lo{top:auto;bottom:10px}.oa .pt:hover+.tip,.oa .pt:focus+.tip{display:block}.oa .map:has(.pt:hover) .pt:focus:not(:hover)+.tip{display:none}"
       ".oa .slope .tip{left:0;right:auto;top:calc(100% - 8px);width:min(330px,74cqw);text-align:left}.oa .slope .col:last-child .tip{left:auto;right:0}.oa .slope .h:hover,.oa .slope .h:focus{color:#1f5f8b}"
       ".oa .say{position:relative}.oa .say .h{position:static;cursor:default}.oa .say .h:hover,.oa .say .h:focus{box-shadow:0 0 0 2px #1f5f8b}.oa .say .tip{left:0;right:auto;max-width:100%;padding:8px 12px;border-radius:8px;white-space:normal;margin-top:4px;font-weight:400;text-decoration:none}"
       ".oa .sw b.h{justify-self:stretch;outline:0;cursor:default}.oa .sw .tip{left:0;right:auto;font-weight:400}.oa .sw b .tip{width:min(330px,74cqw);top:100%}.oa .sw .tr .tip{width:max-content;max-width:100%;top:calc(100% - 6px)}.oa .sw em:hover{opacity:1;box-shadow:0 0 0 3px #1f5f8b}.oa .sw em:hover+.tip{display:block}.oa .sw em::after{content:'';position:absolute;inset:-1px}"
       ".oa .rd{position:absolute;width:9px;height:9px;margin:-4.5px;border-radius:50%;background:var(--k)}.oa .rd::after{content:'';position:absolute;inset:-9px}"
       ".oa .ck{display:grid;grid-template-columns:1fr 290px 112px;gap:16px;align-items:center;padding:11px 0;border-bottom:1px solid var(--l)}.oa .ck>b{font-weight:600;font-size:15px}.oa .ck strong{font-size:14px}.oa .ck .bad{color:#a63d14}.oa .seven{display:flex;gap:6px;align-items:center;font-size:14px;color:var(--m)}.oa .seven i{width:15px;height:15px;border-radius:50%;background:var(--k);border:2px solid var(--k)}.oa .seven .no{background:#fff}.oa .seven span{margin-left:6px}"
       ".oa .aw p{display:grid;grid-template-columns:1fr 100px 38px;gap:8px;align-items:center;font-size:14px;line-height:1.25;margin:3px 0}.oa .aw u{position:relative;height:12px;display:block;text-decoration:none}.oa .aw u i{display:block;height:12px;border-radius:3px}.oa .aw s{position:absolute;top:-3px;bottom:-3px;border-left:2px dashed var(--k)}.oa .aw em{font-style:normal}.oa .cl details{margin-top:10px;overflow-x:auto}.oa .cl table{font-size:14px}.oa .cl th,.oa .cl td{padding:6px 14px 6px 0}.oa.page:has(.cl) h1{font-size:26px}"
       ".oa table{border-collapse:collapse;width:100%;font-size:15px;margin:8px 0 0}.oa th,.oa td{text-align:left!important;vertical-align:top;padding:10px 14px 10px 0;border:0;border-bottom:1px solid #e6ebf1;background:none}.oa th{color:var(--m);font-weight:600}.oa .menu table{width:auto}.oa .menu td{padding-right:40px}.oa summary{cursor:pointer;color:#1f5f8b;padding:10px 0;width:fit-content}"
       "@container (min-width:601px){.oa .vb .st{grid-template-columns:var(--a) 1fr}}@container (max-width:600px){.oa .vb .st b{grid-column:1/3}.oa .say{font-size:21px}.oa .big{font-size:22px}.oa h1{font-size:33px}.oa .lead{font-size:18px}.oa section{margin-top:52px}.oa .map{height:290px}.oa .tabs{gap:0 16px}.oa .tabs span{width:100%;padding:8px 0 0}.oa .why{--a:0px;--c:0px}.oa .tip{left:0}.oa .wf .st{padding:6px 0}.oa .wf .st b{padding:0 6px 2px 0}.oa .wf s{height:56px}.oa .ck{grid-template-columns:1fr auto;gap:6px 12px}.oa .ck .pic{grid-area:2/1/3/3}.oa .claim{padding:14px 16px}.oa .st{grid-template-columns:1fr auto;padding:9px 0}.oa .st b,.oa .v{position:relative;z-index:1}.oa .st b{grid-area:1/1;justify-self:start;background:#fff;padding-right:6px}"
       ".oa .st small{display:inline;margin-left:8px}.oa .v{grid-area:1/2;padding-left:8px}.oa .tr{grid-area:2/1/3/3;margin-top:5px}.oa .side.dn{padding-right:10px}.oa .side.up{padding-left:10px}.oa .side h4{font-size:15px}.oa .duo>div{grid-template-columns:1fr;gap:4px}.oa .slope{grid-template-columns:1fr 44px 1fr;gap:0 8px}.oa .slope li{font-size:15px}.oa .zone{font-size:15px}.oa .menu td{padding-right:16px}.oa .dots i{width:25px;height:25px}.oa .sw .st{grid-template-columns:1fr}.oa .sw .tr{grid-area:2/1;margin-top:0}}")
