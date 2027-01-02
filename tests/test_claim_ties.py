"""A feature must win on evidence, never because its column appeared first."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from openassureai import Case, explore, explore_all


class Flags:
    classes = [0, 1]

    def __init__(self, device=.375, location=.375):
        self.device, self.location = device, location

    def predict_proba(self, frame):
        p = .125 + self.device * (frame["device"] == "yes") + self.location * (frame["location"] == "yes")
        return np.column_stack((1 - p, p))


PAST = pd.DataFrame({f: ["no", "no", "no", "yes"] * 200 for f in ("device", "location")})
BOTH = {"device": "yes", "location": "yes"}


def flags(model=None, row=BOTH, past=PAST, **options):
    return explore(model or Flags(), past, row, target=1, limit=.65, **options)


@pytest.mark.parametrize("value", ["yes", "no"])
def test_no_unique_reason_on_either_side_of_the_limit(value):
    for past in (PAST, PAST.iloc[:, ::-1]):
        case = flags(row=dict.fromkeys(PAST, value), past=past)
        assert case.main_reason is None
        assert case.shaky_reasons().result == "shaky"
        assert set(case.data().main_reason_in) == {"0 of 7"}
        for requested in (None, "device", "location"):
            claim = case.check_claim(requested)
            assert claim.reason == requested and claim.verdict == "do_not_say"
            assert claim.checks["same_decision"] and claim.checks["points_this_way"]
            assert not claim.checks["comes_first"] and not claim.checks["drives_score"]
            assert claim.data.first_reason.isna().all()
            assert "mattered more" not in claim._repr_html_()


def test_unique_leader_survives_reordering_and_only_roundoff_is_a_tie():
    for past in (PAST, PAST.iloc[:, ::-1]):
        assert flags(Flags(.375, .375 + 1e-13), past=past).main_reason is None
        case = flags(Flags(.375, .375 + .0001), past=past)
        assert case.main_reason == "location"
        assert case.check_claim().verdict == "say"
        assert case.check_claim("device").verdict == "do_not_say"


def test_one_tied_repeat_prevents_a_single_definitive_reason(monkeypatch):
    case = flags(Flags(.5, .25))
    results = list(case._ask_again(case.method))
    results[3] = replace(results[3], values={"device": .2, "location": .2})
    monkeypatch.setattr(case, "_ask_again", lambda method: results)
    assert case.shaky_reasons().result == "shaky"
    assert case.check_claim().verdict == "care"
    assert not case.check_claim().checks["comes_first"]


def test_equal_swap_effects_do_not_confirm_a_unique_attribution(monkeypatch):
    case = flags(Flags(.5, .25))
    monkeypatch.setattr(case, "_without", lambda: {"location": .4, "device": .4})
    claim = case.check_claim()
    assert claim.checks["comes_first"] and not claim.checks["drives_score"]
    assert claim.verdict == "care"
    assert "mattered more" not in claim._repr_html_()


def test_changed_decision_still_takes_priority_over_a_tie(monkeypatch):
    case = flags()
    results = list(case._ask_again(case.method))
    results[-1] = replace(results[-1], prediction=.6)
    monkeypatch.setattr(case, "_ask_again", lambda method: results)
    assert case.shaky_reasons().result == "too_close"
    assert case.check_claim().verdict == "too_close"
    assert "The decision changed" in case.check_claim()._repr_html_()


def test_tied_report_does_not_name_one_reason(tmp_path):
    case = flags(labels={"device": "<b>Device", "location": "Location"})
    assert "Tied for first" in case.why(method="exact").summary
    for view in (case.shaky_reasons(), case.check_claim()):
        assert "&lt;b&gt;Device" in view._repr_html_()
        assert "<b>Device" not in view._repr_html_()
    html = case.report(tmp_path / "case.html", ["why", "shaky_reasons"]).read_text(encoding="utf-8")
    assert "No single reason stands out" in html and "The main reason was" not in html


def test_numeric_changes_follow_the_feature_after_reordering():
    class Numeric:
        classes = [0, 1]

        def predict_proba(self, x):
            p = .1 + .3 * x["a"] + .3 * x["b"]
            return np.column_stack((1 - p, p))

    # Both columns offer nearby alternatives, with equal contributions at the input.
    past = pd.DataFrame({f: np.linspace(.8, 1.2, 21) for f in ("a", "b")})
    cases = [explore(Numeric(), x, {"a": 1., "b": 1.}, target=1, limit=.5)
             for x in (past, past.iloc[:, ::-1])]
    a, b = [case.shaky_reasons(method="exact").data for case in cases]
    pd.testing.assert_frame_equal(a, b[a.columns])
    assert a.main_reason.isna().iloc[0] and a.main_reason.notna().any()


def test_numeric_trials_respect_known_terms_counts_and_flags():
    class Loan:
        classes = [0, 1]

        def predict_proba(self, frame):
            assert frame.term.isin([12., 24., 36., 48., 60.]).all()
            assert frame.late.isin([0, 1, 2, 3]).all()
            assert frame.flag.isin([0, 1]).all()
            p = frame.term / 100 + frame.late / 100 + frame.flag / 10
            return np.column_stack([1 - p, p])

    past = pd.DataFrame({"term": [12., 24., 36., 60.], "late": [0, 1, 2, 3], "flag": [0, 1, 0, 1]})
    case = explore(Loan(), past, {"term": 48., "late": 3, "flag": 1}, target=1, limit=.6)
    rows = case.shaky_reasons(method="exact").data
    np.testing.assert_allclose(rows.chance, .61)


@pytest.mark.parametrize("tied", [10, 20])
def test_overview_counts_every_tied_row_without_assigning_it_to_a_feature(tied, monkeypatch):
    # Keep this multi-row check inexpensive even when SHAP is installed.
    monkeypatch.setattr(Case, "method", property(lambda self: "exact"))
    rows = pd.DataFrame([BOTH] * tied + [dict(BOTH, location="no")] * (20 - tied))
    view = explore_all(Flags(), PAST, rows, target=1, limit=.45).main_reasons()
    assert view.total == 20 and view.shaky == tied
    assert view.data.main_reason.isna().sum() == tied
    assert set(view.data.loc[view.data.main_reason.isna(), "same_in"]) == {"0 of 7"}
    assert "Tied for first" in view._repr_html_() and f"{tied} cases" in view._repr_html_()


class Together:
    """Flags only when both are bad. ``common`` is bad for nearly everyone."""
    classes = [0, 1]

    def __init__(self, first, second):
        self.names = first, second

    def predict_proba(self, frame):
        a, b = ((frame[n] >= 7).to_numpy() for n in self.names)
        p = np.where(a & b, .8, .1)
        return np.column_stack((1 - p, p))


def test_two_details_that_need_each_other_are_named_together(tmp_path):
    rng = np.random.default_rng(0)
    past = pd.DataFrame({"debt": rng.integers(0, 9, 600), "late": rng.integers(0, 12, 600), "common": rng.integers(6, 30, 600)})
    row = {"debt": 9, "late": 9, "common": 20}
    case = explore(Together("debt", "late"), past, row, target=1, limit=.5)
    both = case.check_claim()
    assert both.checks["comes_first"] and both.checks["drives_score"] and not both.checks["counts_alone"]
    assert both.verdict == "care" and both._lead.count("Debt") == both._lead.count("Late") == 1
    assert "Does it count on its own?" in both._repr_html_() and "Without both" in both._repr_html_()
    for views in (None, ["why"], ["check_claim"]):
        page = case.report(tmp_path / "joint.html", views).read_text(encoding="utf-8")
        assert "Say it with care" in page and both._lead in page
        assert "The main reason was" not in page
        assert ("Without both" in page) == (views != ["why"])
    # Nearly everyone has the second detail, so the first really is what sets this case apart.
    one = explore(Together("debt", "common"), past, row, target=1, limit=.5).check_claim()
    assert one.verdict == "say" and one.checks["counts_alone"] and "Without both" not in one._repr_html_()


@pytest.mark.parametrize("link", [lambda z: z / 10, lambda z: 1 / (1 + np.exp(4 - z))])
def test_details_that_add_up_share_nothing_on_either_scale(link):
    class Adds:
        classes = [0, 1]

        def predict_proba(self, frame):
            p = link(.6 * frame["a"].to_numpy() + .3 * frame["b"].to_numpy())
            return np.column_stack((1 - p, p))

    rng = np.random.default_rng(1)
    past = pd.DataFrame({"a": rng.uniform(0, 10, 600), "b": rng.uniform(0, 10, 600)})
    view = explore(Adds(), past, {"a": 9.5, "b": 9.}, target=1, limit=.55).check_claim()
    assert view.verdict == "say" and view.together["b"] < 1e-9
