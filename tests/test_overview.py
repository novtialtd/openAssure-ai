"""Many cases explained together: the numbers match one-by-one answers, and the pages say what they say."""
import re

import numpy as np
import pandas as pd
import pytest

from openassureai import explore, explore_all
from openassureai.overview_views import _close, _unsure, many

WEIGHTS = {"income": -.006, "loan": .003, "debts": .002, "spare": 0.}


class Line:
    """A straight-line model, so every right answer is known."""
    classes = ["paid", "missed"]

    def predict_proba(self, x):
        p = .4 + sum(w * np.asarray(x[c], dtype=float) for c, w in WEIGHTS.items())
        return np.column_stack((1 - p, p))


class Words:
    classes = [0, 1]

    def predict_proba(self, x):
        p = .3 + .3 * (x["kind"] == "b") + .004 * x["size"].astype(float).fillna(50)
        return np.column_stack((1 - p, p))


def table(rows, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({c: rng.integers(0, 60, rows).astype(float) for c in WEIGHTS})


PAST, NEW = table(800, 3), table(300, 4).set_axis(range(1000, 1300))
ACTUAL = np.where(np.random.default_rng(5).random(300) < Line().predict_proba(NEW)[:, 1], "missed", "paid")
WORDING = {"target": "missed", "limit": .45, "outcome": "missed payments", "noun": "applicant", "above": "Declined", "below": "Approved"}


@pytest.fixture(scope="module")
def overview():
    return explore_all(Line(), PAST, NEW, actual=ACTUAL, max_cases=24, name="loan model", **WORDING)


def page(view):
    return view._body(True)


def test_the_average_moves_are_the_known_ones(overview):
    data = overview.relies_on().data.set_index("detail")
    used = overview._first.used
    for c, w in WEIGHTS.items():
        right = (w * (overview.used[c] - used[c].mean())).abs().mean()
        assert data.loc[c, "average_move"] == pytest.approx(right, abs=1e-6)
    assert list(data.index)[0] == "income" and list(data.index)[-1] == "spare"


def test_each_case_gets_the_answer_it_gets_on_its_own(overview):
    data = pd.concat([overview.main_reasons().data.head(2), overview.main_reasons("below").data.head(2)])
    for one in data.itertuples():
        alone = explore(Line(), PAST, NEW.loc[[one.case]], **WORDING)
        view = alone.shaky_reasons()
        assert one.chance == pytest.approx(alone.chance)
        assert (one.main_reason, bool(one.steady)) == (alone.main_reason, view.steady)
        assert one.result == view.result
        assert one.same_in == f"{list(view.data['main_reason']).count(alone.main_reason)} of 7"


def test_every_case_is_counted_once(overview):
    above, below = overview.main_reasons(), overview.main_reasons("below")
    chance = Line().predict_proba(NEW)[:, 1]
    assert (above.data["chance"] >= .45).all() and (below.data["chance"] < .45).all()
    assert len(above.data) + len(below.data) == 24 and above.data["case"].isin(NEW.index[chance >= .45]).all()
    assert above.title == "What were applicants declined for?" and below.title == "What were applicants approved for?"
    people = [int(n) for n in re.findall(r"class='v'>(\d+) applicants?<", page(above))]
    assert sum(people) == above.total and f"{above.steady} of the {above.total}" in str(above) or above.steady == above.total


def test_flipped_decisions_are_counted_apart_from_shaky_reasons(tmp_path):
    chance = pd.Series(Line().predict_proba(NEW)[:, 1], NEW.index)
    near = NEW.loc[(chance - .45).abs().sort_values().index[:30]]
    close = explore_all(Line(), PAST, near, max_cases=30, **WORDING)
    view = close.main_reasons()
    html = page(view)
    assert view.too_close and view.steady + view.shaky + view.too_close == view.total
    assert (view.data["result"] == "too_close").sum() == view.too_close and not view.data.loc[view.data["result"] == "too_close", "steady"].any()
    assert f"{view.too_close} {'is' if view.too_close == 1 else 'are'} too close to call" in view.summary
    assert ("give more than one reason" in view.summary) == bool(view.shaky)
    widths = sum(float(w) for w in re.findall(r"<i class='(?:ink|sh|sh all|mute)' style='left:[\d.]+%;width:([\d.]+)%", html))
    assert widths / 100 * view.data["main_reason"].value_counts().iloc[0] == pytest.approx(view.total, abs=.05)
    assert f"For {view.too_close}, the decision itself changes" in close.report(tmp_path / "o.html").read_text(encoding="utf-8")


def test_permutation_importance_uses_what_happened(overview):
    view = overview.relies_on(method="permutation")
    data = view.data.set_index("detail")["auc_drop"]
    assert data["spare"] == pytest.approx(0, abs=1e-12) and data.idxmax() == "income" and data["income"] > .05
    assert "300 applicants" in page(view) and "Permutation importance" in page(overview.relies_on())
    assert "auc_drop" in overview.relies_on().data


def test_ranking_accuracy_matches_scikit_learn():
    from sklearn.metrics import roc_auc_score
    from openassureai.overview import _auc
    rng = np.random.default_rng(0)
    y, scores = rng.random(90) < .3, rng.integers(0, 9, (4, 90)) / 9
    assert _auc(y, scores) == pytest.approx([roc_auc_score(y, s) for s in scores])


def test_details_that_swap_places_are_not_put_in_order():
    sure = {"a": -np.ones(100), "b": np.zeros(100), "c": np.where(np.arange(100) < 10, -1., .5)}
    assert _unsure(["b", "a"], sure) == [] and _unsure(["c", "b"], sure) == [["c", "b"]]


def test_a_narrow_lead_is_not_called_the_answer():
    assert _close(pd.Series({"a": 20, "b": 14, "c": 8})) == ["b"] and _close(pd.Series({"a": 40, "b": 14})) == []


def test_plots_can_be_chosen(overview):
    assert "class='pick'" not in page(overview.relies_on(plot="every_case")) and "class='pick'" in page(overview.relies_on())
    html = page(overview.relies_on(plot="every_case", method=overview.method))
    assert html.count("<em") == 24 * 4 and "Each dot is one applicant" in html and "Every applicant" not in html
    assert "low values, the pale dots, mostly raise the chance, and high values mostly lower it" in html
    assert 'overview.relies_on(plot="every_case")' in html


def test_words_and_blanks_are_marked():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"kind": rng.choice(["a", "b"], 200), "size": rng.integers(0, 100, 200).astype(float)})
    x.loc[::9, "size"] = np.nan
    view = explore_all(Words(), x, x.head(30), target=1, limit=.5, noun="<b>firm</b>").relies_on(plot="every_case")
    html = page(view)
    assert html.count("<em class='no'") == 4 and html.count("<em class='wd'") == 30
    assert "Left blank" in html and "Words, which have no low or high" in html and "<b>firm" not in html


def test_report_needs_no_code_and_no_scripts(overview, tmp_path):
    html = overview.report(tmp_path / "new" / "overview.html").read_text(encoding="utf-8")
    assert "What this loan model relies on" in html and "What were applicants declined for?" in html
    assert "In code" not in html and "<script" not in html and "http" not in html
    data = overview.main_reasons()
    assert f"Of 24 applicants, {data.total} were declined (the limit is 45%)." in html
    assert "not proven to cause missed payments" in html


def test_without_a_limit_or_outcomes(tmp_path):
    plain = explore_all(Line(), PAST, NEW.head(20), target="missed")
    assert "Permutation" not in page(plain.relies_on()) and "main_reasons" not in plain._repr_html_()
    assert "Main reasons" not in plain.report(tmp_path / "o.html").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="need the limit"):
        plain.main_reasons()
    with pytest.raises(ValueError, match="actual=outcomes"):
        plain.relies_on(method="permutation")


def test_no_case_with_that_decision(tmp_path):
    none = explore_all(Line(), PAST, NEW.head(20), target="missed", limit=.99)
    assert none.main_reasons().total == 0 and "None of the 20 cases" in str(none.main_reasons())
    assert "0 were at or above the limit of 99%" in none.report(tmp_path / "o.html").read_text(encoding="utf-8")


def test_says_how_long_a_slow_model_takes(overview, monkeypatch, capsys):
    ticks = iter([0., 30.])
    monkeypatch.setattr("openassureai.overview.perf_counter", lambda: next(ticks))
    assert overview._each(list(range(33)), lambda i: i, "Explaining") == list(range(33))
    assert capsys.readouterr().out == "Explaining: about 5 minutes.\n"


@pytest.mark.parametrize("change, message", [
    ({"cases": NEW.head(5)}, "at least 20"), ({"cases": NEW[["income"]]}, "same columns"), ({"max_cases": 5}, "max_cases"),
    ({"actual": ACTUAL[:9]}, "every case"), ({"actual": ["paid"] * 300}, "at least 10"), ({"limit": 2}, "between 0 and 1")])
def test_bad_inputs_are_explained(change, message):
    given = {"cases": NEW, "target": "missed", **change}
    with pytest.raises(ValueError, match=message):
        explore_all(Line(), PAST, **given)


def test_wrong_choices_are_explained(overview):
    for call in (lambda: overview.relies_on(plot="pie"), lambda: overview.relies_on(method="lime"), lambda: overview.main_reasons("up"),
                 lambda: overview.relies_on(plot="every_case", method="permutation")):
        with pytest.raises(ValueError):
            call()


def test_plurals():
    assert [many(n) for n in ("applicant", "company", "person", "case", "box", "day")] == ["applicants", "companies", "people", "cases", "boxes", "days"]


def test_networks_work_without_captum_and_say_how_to_add_it(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr("openassureai.case.captum_available", lambda: False)
    torch.manual_seed(0)
    case = explore(torch.nn.Linear(4, 2), PAST, NEW.iloc[[0]], target="missed")
    assert case.method in ("shap", "exact") and "openassureai[captum]" in page(case.why())
    assert "openassureai[captum]" not in page(case.why(method=case.method))
    with pytest.raises(ValueError, match=r"openassureai\[captum\]"):
        case.why(method="integrated_gradients")


def test_every_mark_explains_itself(overview):
    def tips(view):
        html = page(view)
        assert "Point at a" in html
        return re.findall(r"<span class='tip'>(.*?)</span>", html)

    moves = overview._contributions()
    bars = dict(zip(overview.relies_on(plot="bars").data["detail"], tips(overview.relies_on(plot="bars"))))
    for name, text in bars.items():
        up, down = (moves[name] >= .0005).sum(), (moves[name] <= -.0005).sum()
        assert text.startswith(f"Raised the chance for {up} of 24 applicants and lowered it for {down}.")
    every = tips(overview.relies_on(plot="every_case"))
    assert len(every) == (24 + 1) * len(WEIGHTS) and sum("for this applicant." in t for t in every) == 24 * len(WEIGHTS)
    assert all("the score" in t for t in tips(overview.relies_on(method="permutation")))
    reasons = overview.main_reasons()
    assert sum(int(re.search(r"for (\d+) applicant", t)[1]) for t in tips(reasons)) == reasons.total
