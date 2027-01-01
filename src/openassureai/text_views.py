"""Pages for the views of one text."""
from __future__ import annotations

from html import escape

import pandas as pd

from .views import CSS, NAMES, View, _agreement, _amount, _bar, _choose, _did, _dots, _label, _order, _page, _plots, _POINT, _ranges, _signed, _table, _tipped, _value_bars

SHOWN = 6


def _q(word):
    return f"“{word}”"


def _said(words):
    words = [_q(w) for w in dict.fromkeys(words)]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " or " + words[-1]


def _percent(chance):
    return "under 1%" if 0 < chance < .005 else "over 99%" if .995 <= chance < 1 else f"{100 * chance:.0f}%"


def _marked(case, mark):
    """The text as written, with each word passed through ``mark(position, word)``."""
    html, at = "", 0
    for i, (a, b) in enumerate(case.spans):
        html += escape(case.text[at:a]) + mark(i, escape(case.text[a:b]))
        at = b
    return html + escape(case.text[at:])


def _pushed(case, value):
    what = f"the chance of {_q(case.target)}"
    return f"Hardly moved {what}." if _signed(100 * value) == "0" else f"{_did(value, what).capitalize()} by {_amount(100 * value)[1:]}."


def _coloured(case, values, name=""):
    most = max(map(abs, values.values())) or 1

    def mark(i, word):
        part = abs(values[i]) / most
        moved = _pushed(case, values[i])
        text = f"{_q(case.words[i])} {moved[0].lower()}{moved[1:]}"    # It opens below the text, so it names the word.
        if part < .06:    # Words without a colour are not tab stops: a long text can have many.
            return f"<span class='h'>{word}<span class='tip'>{escape(text)}</span></span>"
        said, tip = _tipped(text)
        colour = "208,88,43" if values[i] > 0 else "42,111,196"
        return f"<span class='h {'more' if values[i] > 0 else 'less'}' {said} style='background:rgba({colour},{.12 + .5 * part:.2f})'>{word}{tip}</span>"
    return f"{f'<h4 class=by>{escape(name)}</h4>' if name else ''}<p class='say'>{_marked(case, mark)}</p>"


def _key(case):
    others = [c for c in case.classes if c != case.target]
    down = f"Pushed towards {others[0]}" if len(others) == 1 else f"Pushed away from {case.target}"
    return (f"<p class='key'><i class='up'></i>Pushed towards {escape(str(case.target))} <i class='dn'></i>{escape(down)}</p>"
            "<p class='note'>The stronger the colour, the harder the word pushed. No colour means almost no effect.</p>")


def _bars(case, values):
    order = _order(values)
    shown = order if len(order) <= SHOWN + 1 else order[:SHOWN]
    rows = [(case.words[i], 100 * values[i]) for i in shown]
    rest = order[len(shown):]
    if rest:
        rows.append((f"The other {len(rest)} words", 100 * sum(values[i] for i in rest)))
    what = f"the chance of {_q(case.target)}"
    return _value_bars([(n, "", v, f"Hardly moved {what}." if _signed(v) == "0" else f"{_amount(v)}: it {_did(v, what)}.") for n, v in rows])


def why(case, methods, plot, skipped):
    if plot not in (None, "words", "bars"):
        raise ValueError("plot must be one of words, bars")
    about = {"exact": "<b>Exact Shapley</b> hides every combination of words and sees how the answer changes, so nothing is estimated.",
             "shap": "<b>SHAP</b> estimates what each word did by hiding many combinations of words.",
             "integrated_gradients": "<b>Integrated Gradients</b> traces how the answer builds up inside the network, from all words hidden "
                                     "to the full text. Worked out by Captum."}
    target = escape(str(case.target))

    def body(code):
        pages = []
        for method in methods:
            values = case.explanation(method).values
            plots = [("Highlighted words", "words", f"What each word did to the chance of {_q(case.target)}. {_POINT.format('word')}", _coloured(case, values) + _key(case)),
                     ("Ranked bars", "bars", f"The longer the bar, the more that word moved the chance of {_q(case.target)}. {_POINT.format('bar')}", _bars(case, values))]
            pages.append((NAMES[method], _plots("why", plots, plot, code, "" if method == case.method else f'method="{method}"') +
                          f"<p class='note'>{about[method]}</p>"))
        return (_choose("Method", pages) + f"<p class='note'>With every word hidden, the model gives {_q(target)} a chance of "
                f"{_percent(case.blank_chance)}. The words move it from there to {_percent(case.chance)}. {case._reader.hidden}</p>" +
                "".join(f"<p class='note'>{escape(s)}</p>" for s in skipped))

    values = case.explanation(methods[0]).values
    data = pd.DataFrame([{"method": m, "position": i, "word": case.words[i], "contribution": case.explanation(m).values[i]}
                         for m in methods for i in _order(case.explanation(m).values)])
    return View("why", "Why", f"{_q(case.words[_order(values)[0]])} moved the answer most.", body, data)


def _name(case, i):
    """The word, with its place in the text when it appears more than once."""
    same = [w.lower() for w in case.words].count(case.words[i].lower())
    return _q(case.words[i]) + (f" (word {i + 1})" if same > 1 else "")


def shaky(case, results, mains, clear, side, plot):
    if plot not in (None, "dots", "ranges"):
        raise ValueError("plot must be one of dots, ranges")
    first, tries, ways = mains[0], len(mains), case._other_ways
    counts = pd.Series(mains).value_counts()
    ranked = sorted(results[0], key=lambda i: -side * results[0][i])
    same = len(counts) == 1
    steady = same and clear
    name = _name(case, first)
    if steady:
        rest, advice = f"{name} was the main reason all {tries} times, with a clear lead over the next word.", ""
    elif same:
        rest = f"{name} was the main reason all {tries} times, but {_name(case, ranked[1])} pushed almost as hard."
        advice = "Do not rely on one word here. Name them together."
    else:
        others = ", ".join(f"{_name(case, i)} {counts[i]}" for i in counts.index if i != first)
        rest, advice = f"{name} was the main reason {counts[first]} of {tries} times. {others}.", "Do not rely on one word here. Name them together."
    head = "Steady." if steady else "Shaky."
    rivals = list(dict.fromkeys([first, *counts.index, *ranked]))[:max(3, len(counts))]
    ranges = _ranges([(_name(case, i).replace("“", "").replace("”", ""),
                       [100 * side * r[i] for r in results if i in r]) for i in rivals], side)
    towards = f"towards {_q(case.target)}" if side > 0 else f"away from {_q(case.target)}"
    how = (f"We asked {tries} times: once as it is, {f'{ways} times with other ways of hiding words, and ' if ways else 'and '}"
           f"{tries - 1 - ways} times with one other word taken out. Steady means the same word came first "
           "every time, and the next word pushed at least 15% less. It does not mean the answer is right.")

    asked = ["As it is"] + ["Words hidden another way"] * ways + ["One other word taken out"] * (tries - 1 - ways)

    def body(code):
        plots = [("Dots", "dots", f"Each dot is one try. A filled dot means {name} was the main reason. {_POINT.format('dot')}",
                  _dots(mains, [f"{way}: {_name(case, m)} was the main reason, {_amount(100 * r[m])}." for way, m, r in zip(asked, mains, results)])),
                 ("Ranges", "ranges", f"Each dot is one try. It shows how hard that word pushed {towards}. {_POINT.format('row')}", ranges)]
        return (f"<p><b>{head}</b> {escape(rest)}</p>{f'<p>{advice}</p>' if advice else ''}{_plots('shaky_reasons', plots, plot, code)}"
                f"<p class='note'>{how}</p>")

    data = pd.DataFrame([{"try": k, "main_reason": case.words[m], "position": m} for k, m in enumerate(mains, 1)])
    view = View("shaky_reasons", "Shaky Reasons", f"{head} {rest}", body, data)
    view.steady = steady
    return view


def second(case, first, a, other, b, plot):
    if plot not in (None, "sides", "agreement"):
        raise ValueError("plot must be one of sides, agreement")
    oa, ob = _order(a.values), _order(b.values)
    na, nb = NAMES[first], NAMES[other]
    agree = oa[0] == ob[0] and a.values[oa[0]] * b.values[oa[0]] > 0
    if agree:
        head, rest = f"They agree on the strongest word: {_q(case.words[oa[0]])}.", ""
    elif oa[0] == ob[0]:
        head = f"They disagree on what {_q(case.words[oa[0]])} did."
        rest = "Both call it the strongest word, but in opposite directions. Do not name it as the reason."
    else:
        head = "They disagree on the strongest word."
        rest = f"{na} says {_q(case.words[oa[0]])}. {nb} says {_q(case.words[ob[0]])}. Do not name one word as the reason."
    found = {na: a.values, nb: b.values}
    slope = _agreement((na, nb), (oa, ob), lambda i: _name(case, i).replace("“", "").replace("”", ""),
                       lambda m, i: f"it {_pushed(case, found[m][i])[0].lower()}{_pushed(case, found[m][i])[1:]}")

    def body(code):
        plots = [("Side by side", "sides", f"The same text, coloured by each method. {_POINT.format('word')}", _coloured(case, a.values, na) + _coloured(case, b.values, nb) + _key(case)),
                 ("Agreement", "agreement", "The strongest word is at the top of each list. A flat line means both methods put it in the same place. " +
                  _POINT.format("word"), slope)]
        return f"<p><b>{escape(head)}</b> {escape(rest)}</p>" + _plots("second_opinion", plots, plot, code, f'"{first}", "{other}"')

    data = pd.DataFrame({"position": oa, "word": [case.words[i] for i in oa], first: [a.values[i] for i in oa], other: [b.values[i] for i in oa],
                         f"{first}_place": range(1, len(oa) + 1), f"{other}_place": [ob.index(i) + 1 for i in oa]})
    view = View("second_opinion", "Second Opinion", f"{head} {rest}".strip(), body, data)
    view.agree = agree
    return view


def tipping(case, now, ones, is_target, fewest, proven, there, plot):
    if plot not in (None, "one_word", "fewest"):
        raise ValueError("plot must be one of one_word, fewest")
    flips = [i for i in range(len(ones)) if bool(is_target[i]) != now]
    order = sorted(range(len(ones)), key=lambda i: (i not in flips, ones[i] if now else -ones[i]))
    if flips:
        names = list(dict.fromkeys(case.words[i] for i in order if i in flips))
        summary = f"Hiding {_said(names)} is enough to flip the answer." if len(names) <= 3 else \
            f"Hiding any one of {len(flips)} words is enough to flip the answer."
    elif fewest is None:
        summary = "Hiding words does not flip the answer." if proven else "No set of words that we tried flips the answer."
    elif proven:
        summary = f"No single word flips the answer. It takes at least {len(fewest)}."
    else:
        summary = f"No single word flips the answer. Hiding {len(fewest)} words does."
    if fewest is None and plot == "fewest":
        raise ValueError("No set of hidden words flips the answer")
    target = escape(str(case.target))
    # Two answers change at 50%. With more, there is no one chance at which the answer changes.
    limit = case.limit if case.limit is not None else .5 if len(case.classes) == 2 else None
    line = ""
    if limit is not None:
        at = " class='before'" if limit > .6 else ""
        line = f"<div class='lim' style='--x:{limit:.4f}'><span{at}>{escape(str(case.target))} from {100 * limit:g}%</span></div>"

    def without(i):
        change = 100 * (float(ones[i]) - case.chance)
        moved = f"hardly changes the chance of {_q(case.target)}" if _signed(change) == "0" else \
            f"{'raises' if change > 0 else 'lowers'} the chance of {_q(case.target)} by {_amount(change)[1:]}"
        return f"Hiding only this word {moved}. {'That flips the answer.' if i in flips else 'The answer stays the same.'}"

    def row(name, chance, yes, text):
        said, tip = _tipped(f"{name}. {text}")[0], _tipped(text)[1]
        return (f"<div class='st h' {said}>{_label(name)}{_bar('up' if yes else 'dn', 0, 100 * chance)}"
                f"<span class='v'>{_percent(chance)} {target}</span>{tip}</div>")

    one = (f"<div class='why{'' if line else ' flat'}'>{line}{row('As written', case.chance, now, 'The whole text, with no word hidden.')}" +
           "".join(row(f"Without {_q(case.words[i])}", float(ones[i]), bool(is_target[i]), without(i)) for i in order[:SHOWN]) + "</div>")
    if len(order) > SHOWN:
        one += f"<p class='note'>The {SHOWN} words that come closest to flipping the answer, or flip it, are shown.</p>"
    plots = [("One word at a time", "one_word", f"Each row hides one word and asks the model again. {_POINT.format('bar')}", one)]
    if fewest is not None:
        text = _marked(case, lambda i, word: f"<del class='h' {_tipped(f'{case.words[i]}. {without(i)}')[0]}>{word}{_tipped(without(i))[1]}</del>" if i in fewest else f"<span>{word}</span>")
        what = "this word" if len(fewest) == 1 else f"these {len(fewest)} words"
        chance = float(there[case._index])
        after = case.classes[int(there.argmax())]
        turned = f", and the answer becomes {_q(after)}" if case.limit is None and after != case.target else ""
        caption = "The fewest words that flip the answer." if proven else "A small set of words that flips the answer. There may be a smaller one."
        plots.append(("Fewest words", "fewest", f"{caption} Crossed-out words are hidden. {_POINT.format('crossed-out word')}",
                      f"<p class='say'>{text}</p><p class='res'>Chance of {target}: {_percent(case.chance)} as written, "
                      f"<b>{_percent(chance)} with {what} hidden</b>{escape(turned)}</p>"))

    def body(code):
        return (f"<p><b>{escape(summary)}</b></p>{_plots('tipping_points', plots, plot, code)}<p class='note'>These are answers from the model. "
                "Hiding a word can leave a sentence nobody would write.</p>")

    data = pd.DataFrame([{"position": i, "word": case.words[i], "chance_without": float(ones[i]), "flips": i in flips} for i in order])
    view = View("tipping_points", "Tipping Points", summary, body, data)
    view.fewest = None if fewest is None else [case.words[i] for i in fewest]
    return view


def _facts(case):
    lead = f"The model's answer is <b>{escape(str(case.answer))}</b>."
    return f"{lead} The chance of {escape(str(case.target))} is {_percent(case.chance)}."


def card(case):
    rows = [["Which words moved the answer", "<code>case.why()</code>"]]
    if case._why_not_shaky() is None:
        rows.append(["Whether the main word holds up", "<code>case.shaky_reasons()</code>"])
    if case._reader.network:
        rows.append(["Whether another method agrees", "<code>case.second_opinion()</code>"])
    rows += [["What would flip the answer", "<code>case.tipping_points()</code>"], ["A page to share", "<code>case.report(\"report.html\")</code>"]]
    return (f"<div class='oa'><style>{CSS}</style><p class='big'>{escape(case.text)}</p><p>{_facts(case)}</p>"
            f"<div class='menu'>{_table(['To see', 'Run'], rows)}</div></div>")


def write_report(case, path, made, title):
    title = title or f"Why the model says {_q(case.answer)}"
    heads = {"why": "Which words did it?", "shaky_reasons": "Can you rely on the main word?", "second_opinion": "Does a second method agree?", "tipping_points": "What would flip the answer?"}
    parts = "".join(f"<section><h2>{heads[name]}</h2>{view._body(False)}</section>" for name, view in made.items())
    details = _table(["Detail", "Value"], [["Method", NAMES[case.method]], ["Words", str(len(case.words))],
                                           ["Chance with every word hidden", f"{100 * case.blank_chance:.1f}%"], ["Exact score", f"{100 * case.chance:.1f}%"]])
    about = ("<section><h2>About this report</h2><p>It describes how the model reacts to the words. It does not show that the answer is right.</p>"
             f"<details><summary>Technical details</summary>{details}</details><p class='note'>Made with OpenAssure AI</p></section>")
    name = f"<p class='q'>{escape(case.name)}</p>" if case.name else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_page(title, f"{name}<h1>{escape(title)}</h1><p class='big'>{escape(case.text)}</p><p class='lead'>{_facts(case)}</p>{parts}{about}"),
                    encoding="utf-8")
    return path
