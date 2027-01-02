"""One case seen from four sides: the numbers are right, and the pages say what the numbers say."""
from importlib.util import find_spec
import re

import numpy as np
import pandas as pd
import pytest

from openassureai import explore, exact_shapley, shap_interactions
from openassureai.shapley import TooSlow

WEIGHTS = {"income": -.004, "loan": .003, "debts": .002, "age": .0005}
PLOTS = {"why": ("steps", "bars", "tug"), "shaky_reasons": ("steps", "dots", "ranges"),
         "second_opinion": ("sides", "agreement"), "tipping_points": ("map", "line", "before_after", "combined")}


class Line:
    """A straight-line model, so every right answer is known."""
    classes = ["paid", "missed"]

    def predict_proba(self, x):
        p = np.clip(.4 + sum(w * np.asarray(x[c], dtype=float) for c, w in WEIGHTS.items()), 0, 1)
        return np.column_stack((1 - p, p))


class Words:
    """Needs a word and copes with a missing number."""
    classes = [0, 1]

    def predict_proba(self, x):
        known = x["size"].astype(float)
        p = .3 + .2 * (x["kind"] == "b") + .1 * known.isna() + .05 * known.fillna(0) * (x["kind"] == "a")
        return np.column_stack((1 - p, p))


class Only:
    """One detail."""
    classes = [0, 1]

    def predict_proba(self, x):
        p = .1 + .2 * x["size"].to_numpy(dtype=float)
        return np.column_stack((1 - p, p))


def past(rows=900):
    rng = np.random.default_rng(3)
    return pd.DataFrame({c: rng.integers(0, 60, rows).astype(float) for c in WEIGHTS})


ROW = pd.DataFrame([{"income": 10., "loan": 50., "debts": 40., "age": 20.}])


def lending(**options):
    options = {"limit": .45, "outcome": "missed payments", "noun": "applicant", "above": "Declined", "below": "Approved", **options}
    return explore(Line(), past(), ROW, target="missed", **options)


def lending_row(**values):
    return explore(Line(), past(), ROW.assign(**values), target="missed", limit=.45, noun="applicant", above="Declined", below="Approved")


@pytest.fixture(scope="module")
def case():
    return lending()


def test_exact_shapley_gives_the_known_answer():
    x = past(150)
    found = exact_shapley(Line(), x, ROW, "missed")
    for c, w in WEIGHTS.items():
        assert found.values[c] == pytest.approx(w * (ROW[c][0] - x[c].mean()), abs=1e-9)
    assert found.baseline + sum(found.values.values()) == pytest.approx(found.prediction, abs=1e-9)


def test_exact_shapley_matches_the_older_exact_method_with_words_and_missing_numbers():
    x = pd.DataFrame({"kind": ["a", "b", "c", "a"] * 10, "size": [1., np.nan, 3., 2.] * 10, "spare": np.arange(40.)})
    row = pd.DataFrame([{"kind": "b", "size": np.nan, "spare": 3.}])
    found, (matrix, _) = exact_shapley(Words(), x, row, 1), shap_interactions(Words(), x, row, 1)
    assert list(found.values.values()) == pytest.approx(list(matrix.sum(axis=1)), abs=1e-9)
    assert found.values["spare"] == pytest.approx(0, abs=1e-9)


def test_exact_shapley_stops_when_it_would_be_too_slow():
    x, row = past(), ROW.copy()
    for i in range(6):
        x[f"spare {i}"], row[f"spare {i}"] = 0., 1.
    with pytest.raises(TooSlow):
        exact_shapley(Line(), x, row, "missed", max_seconds=0)
    wide = pd.DataFrame(np.zeros((3, 13)), columns=[f"c{i}" for i in range(13)])
    with pytest.raises(ValueError):
        exact_shapley(Line(), wide, wide.iloc[[0]], "missed")


def test_every_plot_is_offered_and_can_be_named():
    case = lending(limit=.52)
    for name, plots in PLOTS.items():
        given = ("loan", "income") if name == "tipping_points" else ()
        for plot in plots:
            view = getattr(case, name)(*given, plot=plot)
            html = view._repr_html_()
            assert "<script" not in html and "nan" not in re.sub(r"<style>.*?</style>", "", html, flags=re.S)
            assert not view.data.empty
            assert "class='pick'" not in html and html.count("In code:") == 1 and f'plot="{plot}"' in html  # Only the one asked for.
        assert "class='pick'" in getattr(case, name)(*given)._repr_html_()
        with pytest.raises(ValueError):
            getattr(case, name)(*given, plot="pie")


def test_buttons_of_two_copies_never_share_a_name(case):
    names = [set(re.findall(r" name='([^']+)'", case.why()._repr_html_())) for _ in range(2)]
    assert names[0] and not names[0] & names[1]


def test_why_uses_the_real_method_names_and_lime_has_no_steps(case):
    view = case.why()
    html = view._repr_html_()
    assert "Exact Shapley" in html and "LIME" in html
    assert set(view.data.method) >= {"exact", "lime"} and ("shap" in set(view.data.method)) == bool(find_spec("shap"))
    assert "There is no Steps plot" in case.why(method="lime")._repr_html_()
    with pytest.raises(ValueError, match="do not add up"):
        case.why(method="lime", plot="steps")


def test_a_clear_reason_is_steady_and_a_close_one_is_shaky():
    clear = explore(Line(), past(), ROW.assign(income=0., loan=30., debts=30.), target="missed", limit=.4).shaky_reasons()
    assert clear.steady and clear.summary.startswith("Steady") and len(clear.data) == 7
    x = past()
    level = x[["loan", "debts"]].mean()
    close = pd.DataFrame([{"income": 60., "loan": level.loan + 20, "debts": level.debts + 30, "age": 0.}])
    shaky = explore(Line(), x, close, target="missed", limit=.05).shaky_reasons()
    assert not shaky.steady and shaky.result == "shaky" and shaky.data.main_reason.nunique() > 1
    assert "Do not rely on one main reason" in shaky._repr_html_()


def test_a_decision_that_flips_is_too_close_to_call_not_shaky():
    # The chance is .4 - .04 + .15 + .08 + .01 = .60, so a limit just under it flips with 5% changes.
    chance = float(Line().predict_proba(ROW)[0, 1])
    view = lending(limit=chance - .0005).shaky_reasons()
    html = view._repr_html_()
    flips = int((view.data.chance < chance - .0005).sum())
    assert flips and view.result == "too_close" and not view.steady
    assert view.summary.startswith("Too close to call") and f"the decision changed {flips} of the 6 times" in view.summary
    assert "A person should review this applicant" in html and "Name them together" not in html
    assert f"aria-label='{7 - flips} of 7'" in html and "the result was the same: Declined" in html


def test_a_score_near_the_average_is_too_close_without_a_limit():
    x = past()
    near = pd.DataFrame([x.mean()]) + .3
    view = explore(Line(), x, near, target="missed").shaky_reasons()
    assert view.result == "too_close" and "close to the average" in view.summary
    assert "review" not in view._repr_html_() and "limit" not in view.summary
    assert explore(Line(), x, ROW, target="missed").shaky_reasons().result != "too_close"


def test_steps_are_solid_only_where_every_try_agreed():
    case = lending()
    view = case.shaky_reasons(plot="steps")
    html = view._repr_html_()
    solid = [float(s) for s in re.findall(r"--s:([\d.]+)%", html)]
    order = sorted(WEIGHTS, key=lambda f: -abs(case.explanation().values[f]))
    for f, share in zip(order, solid, strict=True):
        sizes = view.data[f]
        same = (sizes > 0).all() or (sizes < 0).all()
        assert share == pytest.approx(100 * sizes.abs().min() / abs(sizes[0]) if same else 0, abs=.06)
    first = 100 * case.explanation().values[order[0]]
    assert f"+{first:.0f} points: it raised the chance from " in html and html.count("class='tip'") == 6
    # What the page already says is not said again for each step.
    tips = re.findall(r"class='tip'>(.*?)</span>", html)
    assert not any(label in tip for tip in tips for label in case.labels.values()) and html.count("3 times with other past cases") == 1


def test_every_mark_shows_its_value_and_explains_itself(case):
    values = {f: 100 * v for f, v in case.explanation().values.items()}
    first = max(values, key=lambda f: abs(values[f]))
    for plot in ("steps", "bars", "tug"):
        html = case.why(plot=plot)._repr_html_()
        assert f">+{values[first]:.0f}<" in html and html.count("class='tip'") == html.count("tabindex='0'") >= len(values)
    assert f"it raised the chance by {values[first]:.0f} points." in html and "In the 1 tries" not in case.why(plot="steps")._repr_html_()
    views = [case.shaky_reasons(plot=p) for p in ("dots", "ranges")] + [case.second_opinion(plot="sides")]
    views += [case.tipping_points("loan", "income", plot=p) for p in ("map", "line", "before_after")]
    views.append(lending(limit=.52).tipping_points("loan", "income", plot="combined"))
    for html in (v._repr_html_() for v in views):
        assert html.count("class='tip") == html.count("tabindex='0'") >= 2


def test_a_step_that_changes_direction_is_not_solid():
    from openassureai.views import _held
    assert _held([3., 2., 5.]) == 2 and _held([-3., -4.]) == 3 and _held([3., -1.]) == 0 and _held([0., 1.]) == 0


def test_steps_always_show_a_detail_that_came_first_in_some_try():
    from types import SimpleNamespace as Made
    from openassureai.views import _steps_that_hold
    names = list("abcdefghij")
    x = pd.DataFrame(np.ones((1, 10)), columns=names)
    case = Made(labels={f: f"Detail {f}" for f in names}, row=x, limit=None, noun="<i>case", outcome="x")
    tries = [Made(values={f: (10 - i) / 100 for i, f in enumerate(names)}, baseline=.1, prediction=.65)] * 2
    html = _steps_that_hold(case, tries, ["a", "j"])
    assert "<b>Detail j" in html and "<b>Detail g" not in html and "The other 3 details" in html
    assert "always +10." in html and "limit" not in html and "<i>case" not in html


def test_lime_has_no_steps_that_hold():
    with pytest.raises(ValueError, match="do not add up"):
        lending().shaky_reasons(method="lime", plot="steps")
    assert "Steps" not in lending().shaky_reasons(method="lime")._repr_html_()


def test_groups_that_share_past_cases_say_so():
    few = explore(Line(), past(120), ROW, target="missed", limit=.45).shaky_reasons()
    assert "the groups share some" in few._repr_html_()
    assert "the groups share some" not in lending().shaky_reasons()._repr_html_()


def test_second_opinion_reports_a_disagreement():
    case = lending()
    case.explanation("exact"), case.explanation("lime")
    values = case._found["lime"].values
    case._found["lime"].values = {**values, "age": 9., "income": -values["income"] or -.1}
    view = case.second_opinion("exact", "lime")
    assert view.agree == 0 and "They disagree on the strongest reason" in view.summary and "direction" in view.summary
    with pytest.raises(ValueError):
        case.second_opinion("exact", "exact")


def test_tipping_points_are_the_nearest_whole_numbers_that_flip(case):
    # Chance now: .4 - .04 + .15 + .08 + .01 = .60. The limit is .45.
    view = case.tipping_points("loan", "income", "debts")
    flips = view.data.set_index("detail").flips_at
    assert np.isnan(flips["debts"])                    # 40 fewer lowers it by only .08
    assert flips["income"] in (47, 48)                  # 37.5 more
    assert np.isnan(flips["loan"]) or flips["loan"] <= 0
    assert case._score({"income": [flips["income"] - 1]})[0] >= .45 > case._score({"income": [flips["income"]]})[0]
    assert "Does not flip" in view._repr_html_()
    pair = lending(limit=.52).tipping_points("loan", "income")
    assert pair.together["chance"] < .52
    alone = pair.data.set_index("detail").flips_at
    assert abs(pair.together["loan"] - 50) < abs(alone["loan"] - 50) and abs(pair.together["income"] - 10) < abs(alone["income"] - 10)


def test_a_flip_between_two_steps_is_found_exactly():
    class Cliff:
        classes = [0, 1]

        def predict_proba(self, x):
            p = np.where(x["pay"].astype(float) >= 2160, .1, .6)
            return np.column_stack((1 - p, p))
    x = pd.DataFrame({"pay": np.arange(0., 30000., 10), "other": np.arange(3000.) % 7})
    view = explore(Cliff(), x, pd.DataFrame([{"pay": 1780., "other": 1.}]), target=1, limit=.3).tipping_points("pay")
    assert view.data.flips_at[0] == 2160


def test_nothing_flips_is_said_plainly():
    view = lending(limit=.05).tipping_points("age", "debts")
    assert "No single change" in view.summary and "Map" in view._repr_html_()
    with pytest.raises(ValueError, match="No single change"):
        lending(limit=.05).tipping_points("age", "debts", plot="before_after")


def test_details_not_named_are_pointed_out(case):
    assert "You did not say which details can really change" in case.tipping_points()._repr_html_()
    assert "You did not say" not in case.tipping_points("loan", "debts")._repr_html_()


def test_words_and_missing_numbers():
    x = pd.DataFrame({"kind": ["a", "b", "c", "a"] * 60, "size": ([1., np.nan, 3., 2.] * 60), "spare": np.arange(240.)})
    case = explore(Words(), x, {"kind": "b", "size": np.nan, "spare": 3.}, target=1, limit=.4)
    html = case.why()._repr_html_()
    assert "not known" in html and case.main_reason == "kind"
    with pytest.raises(ValueError, match="missing numbers"):
        case.why(method="lime")
    with pytest.raises(ValueError, match="numbers that vary"):
        case.tipping_points("kind")
    assert "Steady" in case.shaky_reasons(method="exact").summary


def test_report_is_one_page_without_code_and_keeps_text_as_text(tmp_path):
    case = lending(labels={"loan": "<img src=x onerror=alert(1)>"}, name="<script>x</script>", noun="appli<b>cant")
    text = case.report(tmp_path / "new" / "report.html", change=("loan", "income")).read_text(encoding="utf-8")
    body = text.split("</style>", 1)[1]
    assert "<script" not in text and "<img" not in body and "appli<b>" not in body
    assert "In code:" not in body and "case.why" not in body and "http" not in body
    for heading in ("What moved the score", "Can you rely on the main reason?", "Does a second method agree?", "What would change the decision?"):
        assert heading in body
    ids = re.findall(r" id='([^']+)'", body)
    assert len(ids) == len(set(ids)) and set(re.findall(r" for='([^']+)'", body)) == set(ids)


def test_report_opens_with_no_more_than_the_check_supports(tmp_path):
    def lead(case):
        text = case.report(tmp_path / "lead.html", ["why"]).read_text(encoding="utf-8")
        return re.search(r"<p class='lead'>(.*?)</p>", text)[1]

    x = past()
    clear = explore(Line(), x, ROW.assign(income=0., loan=30., debts=30.), target="missed", limit=.4)
    assert "The main reason was <b>Income: 0</b>." in lead(clear)
    level = x[["loan", "debts"]].mean()
    close = pd.DataFrame([{"income": 60., "loan": level.loan + 20, "debts": level.debts + 30, "age": 0.}])
    shaky = lead(explore(Line(), x, close, target="missed", limit=.05))
    assert "Do not say it" in shaky and "the details pushed the other way" in shaky
    near = lead(lending(limit=float(Line().predict_proba(ROW)[0, 1]) - .0005))
    assert "Too close to call" in near and "a person should review this applicant" in near and "main reason" not in near
    average = lead(explore(Line(), x, pd.DataFrame([x.mean()]) + .3, target="missed"))
    assert "too close to the average" in average and "main reason was" not in average


def test_report_does_not_endorse_a_steady_reason_in_the_wrong_direction(tmp_path):
    case = lending(limit=.9)
    assert case.shaky_reasons().steady
    checked = case.check_claim()
    assert checked.verdict == "do_not_say"
    page = case.report(tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Do not say it" in page and checked._lead in page
    assert "The main reason was" not in page and "was the main reason all" not in page


def test_report_with_only_words_skips_tipping_points(tmp_path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    past = pd.DataFrame({"colour": ["green", "red"] * 50})
    model = make_pipeline(OneHotEncoder(), LogisticRegression()).fit(past, [0, 1] * 50)
    case = explore(model, past, {"colour": "red"}, target=1, limit=.5)
    path = tmp_path / "report.html"
    page = case.report(path).read_text(encoding="utf-8")
    assert "Say it" in page and "Does it really drive the score?" in page
    assert "What would change the decision?" not in page
    with pytest.raises(ValueError, match="one number that varies"):
        case.report(path, ["tipping_points"])
    with pytest.raises(ValueError, match="cannot be used"):
        case.report(path, change=("colour",))


def test_report_with_constant_input_includes_only_available_views(tmp_path, monkeypatch):
    monkeypatch.setattr("openassureai.case.find_spec", lambda name: None)
    case = explore(Only(), pd.DataFrame({"size": [1.] * 4}), {"size": 2.}, target=1, limit=.4)
    page = case.report(tmp_path / "report.html").read_text(encoding="utf-8")
    assert "What moved the score" in page
    assert "What would change the decision?" not in page and "Does a second method agree?" not in page
    with pytest.raises(ValueError, match="No second method"):
        case.report(tmp_path / "second.html", ["second_opinion"])


def test_report_draws_the_steps_once(tmp_path):
    case = lending()
    both = case.report(tmp_path / "a.html").read_text(encoding="utf-8").split("</style>", 1)[1]
    why = both.split("What moved the score")[1].split("</section>")[0]
    assert ">Ranked bars<" in why and ">Steps<" not in why and both.count("class='why wf'") == 1
    alone = case.report(tmp_path / "b.html", ["why"]).read_text(encoding="utf-8").split("</style>", 1)[1]
    assert re.search(r"class='i0' name='\w+' id='\w+' checked", alone)


def test_a_claim_that_holds_can_be_said():
    case = explore(Line(), past(), ROW.assign(income=0., loan=30., debts=30.), target="missed", limit=.4, above="Declined")
    view = case.check_claim()
    assert view.verdict == "say" and view.reason == "income" and all(view.checks.values())
    for f, w in WEIGHTS.items():  # In a straight line, the average without a detail is known.
        assert view.without[f] == pytest.approx(case.chance - w * (case.row[f][0] - case.used[f].mean()), abs=1e-9)
    html = view._repr_html_()
    assert "“Declined mainly because of Income.”" in html and "You can give Income as the main reason" in html
    assert "“Say it” can be wrong" in html and "<script" not in html and len(view.data) == 7


def test_a_wrong_claim_is_not_backed():
    case = explore(Line(), past(), ROW.assign(income=0., loan=30., debts=30.), target="missed", limit=.4)
    weak = case.check_claim("age")
    assert weak.verdict == "do_not_say" and not weak.checks["comes_first"] and not weak.checks["drives_score"]
    assert 'case.check_claim(\'age\')' in weak._repr_html_()
    x = past()
    other_way = explore(Line(), x, ROW.assign(income=60., loan=60., debts=60.), target="missed", limit=.2).check_claim("income")
    assert other_way.verdict == "do_not_say" and "pushed towards the opposite decision" in other_way.summary


def test_a_shaky_reason_is_said_with_care():
    x = past()
    level = x[["loan", "debts"]].mean()
    close = pd.DataFrame([{"income": 30., "loan": level.loan + 20, "debts": level.debts + 30, "age": 0.}])
    case = explore(Line(), x, close, target="missed", limit=.4)
    view = case.check_claim()
    assert view.verdict == "care" and view.checks["drives_score"] and not view.checks["comes_first"]
    other = {"loan": "Debts", "debts": "Loan"}[view.reason]
    assert f"Name {other} as well" in view.summary


def test_no_reason_is_checked_when_the_decision_flips():
    view = lending(limit=float(Line().predict_proba(ROW)[0, 1]) - .0005).check_claim()
    html = view._repr_html_()
    assert view.verdict == "too_close" and "a person should review this applicant" in html
    assert "Does this reason come first?" not in html and "The decision changed" in html


def test_claims_work_for_the_other_decision_and_odd_tables(tmp_path):
    good = lending_row(income=60., loan=10., debts=10.).check_claim()
    assert good.verdict == "say" and good.summary.startswith("“Approved mainly because of Income.”")
    x = pd.DataFrame({"kind": ["a", "b", "c", "a"] * 60, "size": [1., np.nan, 3., 2.] * 60})
    row = pd.DataFrame([{"kind": "b", "size": np.nan}])
    odd = explore(Words(), x, row, target=1, limit=.4, labels={"kind": "<b>Kind"})
    view = odd.check_claim("kind")
    assert view.without["kind"] == pytest.approx(.4 + .2 * (odd.used["kind"] == "b").mean(), abs=1e-9)  # The size stays blank.
    assert "<b>Kind" not in view.export_html(tmp_path / "claim.html").read_text(encoding="utf-8")
    one = explore(Only(), x[["size"]].fillna(0), pd.DataFrame([{"size": 3.}]), target=1, limit=.35).check_claim()
    assert one.verdict in ("say", "too_close") and one._repr_html_()


def test_no_reason_is_given_when_the_details_point_the_other_way():
    # 60% is worse than the average of about 45%, and approved only because the limit is 90%.
    view = lending(limit=.9).check_claim()
    assert view.verdict == "do_not_say" and not view.checks["points_this_way"]
    assert "Taken together, the details pushed the other way" in view.summary
    assert "Does this reason come first?" not in view._repr_html_()


def test_claims_need_a_limit_and_a_known_detail(case):
    with pytest.raises(ValueError, match="limit"):
        lending(limit=None, above=None, below=None).check_claim()
    with pytest.raises(ValueError, match="Unknown detail"):
        case.check_claim("height")


def test_without_a_limit_there_are_no_tipping_points(tmp_path):
    case = lending(limit=None, above=None, below=None)
    with pytest.raises(ValueError, match="limit"):
        case.tipping_points("loan")
    assert "What would change" not in case.report(tmp_path / "r.html").read_text(encoding="utf-8")
    assert "tipping_points" not in case._repr_html_()


def test_the_table_has_the_numbers(case):
    data = case.data()
    assert set(data.detail) == set(WEIGHTS) and data.main_reason_in.str.endswith("of 7").all()


@pytest.mark.parametrize("change", [{"limit": 1.5}, {"labels": {"nobody": "x"}}, {"encode": len}])
def test_wrong_settings_are_refused(change):
    with pytest.raises(ValueError):
        lending(**change)


def test_a_model_without_probabilities_is_refused():
    with pytest.raises(TypeError, match="probabilities"):
        explore(object(), past(), ROW, target="missed")


def test_agreement_says_what_each_method_found(case):
    view = case.second_opinion("exact", "lime", plot="agreement")
    html = view._body(True)
    tips = re.findall(r"<span class='tip'>(.*?)</span>", html)
    assert "Point at a name" in html and len(tips) == html.count("tabindex='0'") == 2 * len(WEIGHTS)
    first = view.data.iloc[0]
    assert tips[0].startswith(f"Exact Shapley puts it at number 1: it raised the chance by {100 * first['exact']:.0f} points. "
                              f"LIME puts it at number {first['lime_place']}: it ")


def test_a_saved_page_shows_itself_in_a_notebook(tmp_path):
    from html import unescape

    from openassureai.views import write_page

    path = write_page(tmp_path / "new" / "it's.html", "<p title='a'>A & B</p>")
    shown = path._repr_html_()
    assert "Saved as <b>it&#x27;s.html</b>" in shown
    assert unescape(shown.split("srcdoc='")[1].split("'")[0]) == path.read_text(encoding="utf-8") == "<p title='a'>A & B</p>"
    path.unlink()
    assert path._repr_html_() is None and path.parent._repr_html_() is None
