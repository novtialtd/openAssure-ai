"""One text explained by hiding its words, with a model that takes plain texts."""
from importlib.util import find_spec
import re

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from openassureai import explore_text

POINTS = {"awful": .3, "dirty": .1, "lovely": -.25}


class Adds:
    """Adds a known amount for each word, so the right answers are known."""
    classes_ = np.array(["good", "bad"])
    seen = 0

    def predict_proba(self, texts):
        Adds.seen += len(texts)
        p = np.array([.4 + sum(POINTS.get(w.strip(".,!").lower(), 0) for w in t.split()) for t in texts])
        return np.column_stack((1 - p, p))


def test_each_word_gets_the_known_answer_and_the_model_is_asked_once_per_wording():
    Adds.seen = 0
    case = explore_text(Adds(), "Awful room, but lovely staff.", target="bad")
    found = case.explanation()
    assert case.words == ["Awful", "room", "but", "lovely", "staff"] and case.method == "exact"
    assert list(found.values.values()) == pytest.approx([.3, 0, 0, -.25, 0], abs=1e-9)
    assert found.baseline == pytest.approx(.4) and found.prediction == pytest.approx(.45)
    case.why(), case.tipping_points(), case.data()
    assert Adds.seen <= 2 ** 5 + 1  # One extra call reads the number of answers.


def test_one_word_flips():
    view = explore_text(Adds(), "Awful room, but dirty staff.", target="bad").tipping_points()
    assert view.fewest == ["Awful"] and view.summary == "Hiding “Awful” is enough to flip the answer."
    assert view.data.set_index("word").chance_without["dirty"] == pytest.approx(.7)


def test_the_fewest_words_are_the_fewest():
    view = explore_text(Adds(), "awful room, awful staff", target="bad", limit=.65).tipping_points()
    assert view.fewest == ["awful", "awful"] and "at least 2" in view.summary  # From 1 to .7 with one of them, to .4 with both.
    assert "The fewest words that flip the answer." in view._repr_html_()


def test_nothing_flips_is_said_plainly():
    case = explore_text(Adds(), "a lovely room", target="bad", limit=.9)
    view = case.tipping_points()
    assert view.fewest is None and view.summary == "Hiding words does not flip the answer."
    assert "Fewest words" not in view._repr_html_()
    with pytest.raises(ValueError, match="No set"):
        case.tipping_points(plot="fewest")


def test_the_models_own_answer_is_used_when_no_target_is_given():
    case = explore_text(Adds(), "a lovely room")
    assert case.target == case.answer == "good" and case.chance == pytest.approx(.85)


@pytest.mark.skipif(find_spec("shap") is None, reason="needs SHAP")
def test_longer_texts_use_shap_and_do_not_claim_the_fewest():
    text = "awful staff awful " + "plain " * 20 + "words."
    case = explore_text(Adds(), text, target="bad", limit=.65)
    assert case.method == "shap"
    found = list(case.explanation().values.values())
    assert found[:3] == pytest.approx([.3, 0, .3], abs=1e-6) and found[3:] == pytest.approx([0] * 21, abs=1e-6)
    view = case.tipping_points()
    assert len(view.fewest) == 2 and "There may be a smaller one" not in view._repr_html_()  # No single word does it, so two is the fewest.
    three = explore_text(Adds(), "dirty staff dirty dirty " + "plain " * 20, target="bad", limit=.45).tipping_points()
    assert three.fewest == ["dirty"] * 3 and "There may be a smaller one" in three._repr_html_()


def test_a_real_scikit_learn_pipeline():
    good, bad = ["lovely clean room", "great friendly staff", "clean and quiet"], ["awful dirty room", "rude staff", "dirty and noisy"]
    model = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(good * 5 + bad * 5, [1] * 15 + [0] * 15)
    case = explore_text(model, "The room was dirty.", target=0)
    assert max(case.explanation().values, key=case.explanation().values.get) == 3
    named = explore_text(model, "The room was dirty.", target="complaint", classes=["complaint", "praise"])
    assert named.chance == case.chance and named.answer == "complaint"


def test_pages_have_no_code_and_keep_text_as_text(tmp_path):
    case = explore_text(Adds(), "<script>alert(1)</script> awful\n\n<b>room</b>", target="bad", name="<i>7</i>")
    html = case.why()._repr_html_() + case.tipping_points()._repr_html_() + case._repr_html_()
    page = case.report(tmp_path / "new" / "text.html").read_text(encoding="utf-8")
    for text in (html, page.split("</style>", 1)[1]):
        assert "<script" not in text and "<b>room" not in text and "<i>7" not in text and "&lt;script&gt;" in text
    assert "In code:" in html and "In code:" not in page
    assert "Which words did it?" in page and "What would flip the answer?" in page and "second method" not in page
    ids = re.findall(r" id='([^']+)'", page)
    assert len(ids) == len(set(ids))


def test_a_word_with_a_clear_lead_is_steady(tmp_path):
    case = explore_text(Adds(), "The room was awful and quite dirty.", target="bad")
    view = case.shaky_reasons()
    assert view.steady and view.summary.startswith("Steady. “awful” was the main reason all 7 times")
    assert len(view.data) == 7 and set(view.data.position) == {3}
    assert "Can you rely on the main word?" in case.report(tmp_path / "r.html").read_text(encoding="utf-8")
    for plot in ("dots", "ranges"):
        html = case.shaky_reasons(plot=plot)._repr_html_()
        assert "<script" not in html and "class='pick'" not in html


def test_a_near_tie_is_shaky_even_when_the_same_word_wins_every_time():
    view = explore_text(Adds(), "An awful room and awful staff too.", target="bad").shaky_reasons()
    assert not view.steady and "Name them together" in view._repr_html_()
    assert "“awful” (word 2)" in view.summary and "“awful” (word 5)" in view.summary


def test_a_main_word_that_changes_is_shaky():
    class Pair:
        """“not” and “kind” matter only together."""
        classes_ = np.array(["good", "bad"])

        def predict_proba(self, texts):
            p = np.array([.3 + .15 * ("grim" in t) + .4 * ("not" in t and "kind" in t) for t in texts])
            return np.column_stack((1 - p, p))
    view = explore_text(Pair(), "they were not kind and grim", target="bad").shaky_reasons()
    assert not view.steady and view.data.position.nunique() > 1 and " of 6 times" in view.summary


def test_the_main_word_is_the_one_behind_the_answer_given():
    view = explore_text(Adds(), "dirty room but lovely staff here", target="bad").shaky_reasons()
    assert set(view.data.main_reason) == {"lovely"}  # The answer is “good”, so “dirty” is not its reason.


def test_three_answers_have_no_single_line():
    class Three:
        def predict_proba(self, texts):
            hot = np.array([[.3 + .3 * ("sun" in t), .35, .35 - .3 * ("sun" in t)] for t in texts])
            return hot
    view = explore_text(Three(), "the sun came out", classes=["hot", "mild", "cold"]).tipping_points()
    html = view._repr_html_()
    assert view.fewest == ["sun"] and "class='lim'" not in html and "the answer becomes “mild”" in html


@pytest.mark.parametrize("text, change, message", [
    ("word", {}, "at least two words"), ("two words", {"target": "ugly"}, "target must be"),
    ("two words", {"limit": 1}, "limit"), ("two words", {"classes": ["one"]}, "different names")])
def test_wrong_settings_are_refused(text, change, message):
    with pytest.raises(ValueError, match=message):
        explore_text(Adds(), text, **change)


def test_wrong_requests_are_refused():
    case = explore_text(Adds(), "awful room", target="bad")
    for ask in (lambda: case.why(plot="pie"), lambda: case.tipping_points(plot="pie"), lambda: case.why(method="lime"),
                lambda: case.why(method="integrated_gradients"), lambda: case.second_opinion(),
                lambda: case.shaky_reasons(), lambda: case.report("x.html", ["shaky_reasons"])):
        with pytest.raises(ValueError):
            ask()
    with pytest.raises(TypeError):
        explore_text(object(), "two words")
    with pytest.raises(TypeError):
        explore_text(Adds(), None)


def test_every_word_and_row_explains_itself():
    case = explore_text(Adds(), "Awful room, but lovely staff.", target="bad")
    tips = re.findall(r"<span class='tip'>(.*?)</span>", case.why(plot="words")._body(True))
    assert len(tips) == len(case.words)
    assert tips[0] == "“Awful” raised the chance of “bad” by 30 points." and tips[1] == "“room” hardly moved the chance of “bad”."
    rows = re.findall(r"<span class='tip'>(.*?)</span>", case.tipping_points(plot="one_word")._body(True))
    assert len(rows) == 6 and any("by 25 points. That flips the answer." in r for r in rows)
