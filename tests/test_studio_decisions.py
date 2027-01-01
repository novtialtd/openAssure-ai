"""The list of decisions in Studio, and the page for each one."""
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from sklearn.linear_model import LogisticRegression

from openassureai import SklearnAdapter, explore_all
from openassureai.binding import TabularBinding
from openassureai.studio import create_studio
from openassureai.studio.decisions import Decisions, One
from test_studio_local import TOKEN, call

PARTS = ("claim", "moved", "flip", "checks", "second")


@pytest.fixture(scope="module")
def data():
    x = pd.DataFrame(np.random.default_rng(3).normal(size=(120, 3)), columns=["debt", "income", "age"])
    adapter = SklearnAdapter(LogisticRegression().fit(x, np.where(x.debt - .8 * x.income > .3, "missed", "repaid")))
    return adapter, x


def overview(data, **more):
    adapter, x = data
    options = dict(target="missed", limit=.4, labels={"debt": "Other <b>debts"}, outcome="missed payments", noun="applicant",
                   above="Declined", below="Approved", name="loan model", max_cases=20)
    return explore_all(adapter, x.head(30), x.tail(30), **{**options, **more})


@pytest.fixture(scope="module")
def app(data):
    return create_studio(token=TOKEN, decisions=overview(data), change=["debt"])


@pytest.fixture(scope="module")
def listed(app):
    for _ in range(600):
        found = call(app, "GET", "/v1/decisions").json()
        if found["checked"] == len(found["rows"]):
            return found["rows"]
        time.sleep(.1)
    raise AssertionError("The checks did not finish")


def test_every_route_needs_the_token(app):
    for method, path, body in (("GET", "", None), ("GET", "/plots/above", None), ("POST", "/answer", {"place": 0, "part": "claim"}),
                               ("POST", "/report", {"place": 0})):
        assert call(app, method, "/v1/decisions" + path, token=None, **({"json": body} if body else {})).status_code == 401


def test_search_covers_everyone(app, listed):
    def find(text):
        return call(app, "POST", "/v1/decisions/find", json={"text": text}).json()
    inside = listed[0]
    assert find(f" Applicant  {inside['name']} ")["found"][0] == inside
    outside = next(str(n) for n in range(90, 120) if str(n) not in {r["name"] for r in listed})
    hit = find(outside)["found"][0]
    assert hit == {"row": int(outside) - 90, "name": outside}
    answer = call(app, "POST", "/v1/decisions/answer", json={"row": hit["row"], "part": "claim"}).json()
    assert answer["title"] == f"Applicant {outside}"
    many = find("1")
    assert len(many["found"]) == 8 < many["total"]
    assert find("nobody") == find("  ") == {"found": [], "total": 0}
    assert call(app, "POST", "/v1/decisions/find", token=None, json={"text": "1"}).status_code == 401
    assert call(app, "POST", "/v1/decisions/answer", json={"row": 30, "part": "claim"}).status_code == 404
    assert call(app, "POST", "/v1/decisions/answer", json={"row": 1, "place": 1, "part": "claim"}).status_code == 422


def test_a_row_in_the_list_is_the_same_case(app, listed):
    ask = lambda one: call(app, "POST", "/v1/decisions/answer", json={**one, "part": "claim"}).json()
    assert ask({"row": int(listed[3]["name"]) - 90}) == ask({"place": 3})


def test_the_model_is_registered_for_the_other_tools(app):
    data = call(app, "GET", "/v1/control/overview").json()
    assert [m["model_id"] for m in data["models"]] == ["loan-model"]
    info = data["decisions"]
    assert info["models"] == [["loan-model", "v1"]] and info["nouns"] == "applicants" and info["total"] == 30
    assert [c["label"] for c in info["columns"]] == ["Other <b>debts", "Income", "Age"]


def test_list_matches_the_library(data, listed):
    o = overview(data)
    assert [r["name"] for r in listed] == [str(o.index[i]) for i in o.used.index]
    assert [r["chance"] for r in listed] == pytest.approx(list(o.chances))
    for place in range(0, 20, 4):
        row, case = listed[place], o._case(place)
        view = case.check_claim()
        assert row["chance"] == pytest.approx(case.chance) and row["over"] == (case.chance >= .4)
        assert row["verdict"] == view.verdict and row["text"]


def test_one_case_gives_the_same_answers_as_the_library(app, data, listed):
    case = overview(data)._case(4)
    got = {part: call(app, "POST", "/v1/decisions/answer", json={"place": 4, "part": part}).json() for part in PARTS}
    claim = case.check_claim()
    assert claim.summary == f"“{got['claim']['said']}.” {got['claim']['says']}. {got['claim']['lead']}"
    assert got["claim"]["title"] == f"Applicant {listed[4]['name']}" and got["claim"]["decision"] == case.decision
    assert got["flip"]["summary"] == case.tipping_points("debt").summary
    same = int(claim.data.same_decision.sum())
    assert f"Same decision in {same} of 7" in got["checks"]["summary"]
    values = case.explanation().values
    most = max(values, key=lambda f: abs(values[f]))
    assert got["claim"]["moved"] == got["moved"]["summary"] and got["moved"]["summary"].startswith(case.labels[most])
    # Only the verdict may say what the main reason is, and nobody here is asked to write code.
    for part in PARTS[1:]:
        assert "main reason" not in got[part]["summary"] and "method=" not in got[part]["html"] and "<code>" not in got[part]["html"]
        assert "Other <b>debts" not in got[part]["html"]


def test_someone_new_gets_the_same_page(app, data):
    row = overview(data).used.iloc[4]
    values = {k: float(v) for k, v in row.items()}
    known, new = ({part: call(app, "POST", "/v1/decisions/answer", json={**one, "part": part}).json() for part in PARTS}
                  for one in ({"place": 4}, {"values": values}))
    assert new["claim"].pop("title") == "New applicant" and known["claim"].pop("title") != "New applicant"
    assert new["claim"] == known["claim"]
    assert all(new[p]["summary"] == known[p]["summary"] for p in PARTS[1:])


@pytest.mark.parametrize("body,code", [({}, 422), ({"place": 0, "values": {}}, 422), ({"place": 99}, 404), ({"place": -1}, 422),
                                       ({"values": {"debt": 1.}}, 422), ({"values": {"debt": 1., "income": "x", "age": 0.}}, 422),
                                       ({"values": {"debt": None, "income": 1., "age": 0.}}, 422)])
def test_bad_requests_are_refused(app, body, code):
    assert call(app, "POST", "/v1/decisions/answer", json={**body, "part": "claim"}).status_code == code
    assert call(app, "POST", "/v1/decisions/report", json=body).status_code == code


def test_report_holds_the_whole_page(app, listed):
    page = call(app, "POST", "/v1/decisions/report", json={"place": 0})
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    for text in ("Can you say", "What moved the score?", "What would flip the decision?", "How was the reason checked?",
                 "Does another method agree?", "The details of this applicant", "Other &lt;b&gt;debts"):
        assert text in page.text
    assert "Other <b>debts" not in page.text and "<script" not in page.text and "http" not in page.text


def test_plots_count_every_case(app, listed):
    for side, over in (("above", True), ("below", False)):
        found = call(app, "GET", f"/v1/decisions/plots/{side}").json()["plots"]
        assert [p["name"] for p in found][-1] == "What the model relies on"
        assert all(p["html"].count("class='tip'") == p["html"].count("class='st h'") > 0 for p in found)
        assert any(r["over"] == over for r in listed)
    assert call(app, "GET", "/v1/decisions/plots/other").status_code == 422


def test_plots_wait_for_the_checks(data):
    waiting = create_studio(token=TOKEN, decisions=overview(data))
    assert call(waiting, "GET", "/v1/decisions/plots/above").status_code == 409


def test_one_failure_does_not_stop_the_others(data, monkeypatch):
    found = Decisions(overview(data))
    bad, done = found.cases[3], {"verdict": "say", "text": "Debt"}
    monkeypatch.setattr(found, "_brief", lambda case: 1 / 0 if case is bad else done)
    assert found.wait(60)
    rows = found.rows()
    assert rows["checked"] == 20 and [r["place"] for r in rows["rows"] if r["verdict"] == "failed"] == [3]


def test_words_and_gaps(data):
    _, x = data
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder
    x = x.assign(job=np.where(x.age > 0, "nurse", "driver"))
    x.loc[x.index[::7], "income"] = np.nan
    model = make_pipeline(ColumnTransformer([("n", SimpleImputer(), ["debt", "income", "age"]), ("w", OneHotEncoder(), ["job"])]),
                          LogisticRegression()).fit(x, x.debt > .3)
    found = Decisions(explore_all(model, x, x.tail(30), target=True, limit=.5), change="income")
    columns = {c["name"]: c for c in found.describe()["columns"]}
    assert columns["job"]["choices"] == ["driver", "nurse"] and columns["income"]["missing"] and not columns["age"]["missing"]
    one = One(values={"debt": .5, "income": None, "age": .1, "job": "nurse"})
    answers = {part: found.answer(one, part) for part in PARTS}
    assert answers["flip"] == {"summary": "This case has no number here that can be changed.", "html": ""}
    assert "Exact Shapley" in answers["second"]["html"] or "SHAP" in answers["second"]["html"] or not answers["second"]["html"]
    assert "New case" in found.report(one)
    # The other tools use the same model, whose answers are True and False.
    values = {"debt": .5, "income": 1., "age": .1, "job": "nurse"}
    chance = found.answer(One(values=values), "claim")["facts"]
    assert found.form.targets == (1,)
    assert f"{100 * found.form.explain(values, 1, 'exact', report_id='r')['model']['prediction']:.0f}%" in chance


def test_a_registered_model_is_used_for_the_form(data):
    adapter, x = data
    mine = TabularBinding("mine", "v2", adapter, x.head(50), targets=["missed"])
    app = create_studio([mine], token=TOKEN, decisions=overview(data))
    info = call(app, "GET", "/v1/control/overview").json()
    assert info["decisions"]["models"] == [["mine", "v2"]] and len(info["models"]) == 1


def test_invalid_setup(data):
    with pytest.raises(TypeError, match="explore_all"):
        Decisions(object())
    with pytest.raises(ValueError, match="limit"):
        Decisions(overview(data, limit=None))
    for change in (["wrong"], ["debt", "debt"]):
        with pytest.raises(ValueError, match="change"):
            Decisions(overview(data), change=change)
    with pytest.raises(ValueError, match="needs decisions"):
        create_studio(token=TOKEN, change=["debt"])


def test_without_decisions_there_is_no_list(data):
    adapter, x = data
    app = create_studio([TabularBinding("mine", "v1", adapter, x.head(50), targets=["missed"])], token=TOKEN)
    assert "decisions" not in call(app, "GET", "/v1/control/overview").json()
    assert call(app, "GET", "/v1/decisions").status_code == 404


def test_assets(app):
    for name in ("decisions.js", "main.js", "main.css", "plots.css"):
        found = call(app, "GET", "/studio/" + name, token=None)
        assert found.status_code == 200 and "unsafe-inline" not in found.headers["content-security-policy"]
