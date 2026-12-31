"""The free Studio: one local user, no enterprise features, private storage."""
import asyncio

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from sklearn.linear_model import LogisticRegression

from openassureai import DomainConstraints, SklearnAdapter
from openassureai.binding import TabularBinding
from openassureai.studio import create_studio

TOKEN = "t" * 40
ROUTE = "/v1/models/fraud/v1/"


def binding(version="v1"):
    x = pd.DataFrame(np.random.default_rng(3).normal(size=(80, 2)), columns=["x", "y"])
    model = SklearnAdapter(LogisticRegression().fit(x, (x.x > 0).astype(int)))
    return TabularBinding("fraud", version, model, pd.DataFrame([[0., 0.]], columns=["x", "y"]), targets=[1],
                          constraints=DomainConstraints(bounds={"x": (-4, 4), "y": (-4, 4)}))


def call(app, method, path, token=TOKEN, **kwargs):
    async def go():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://local") as client:
            headers = {"Authorization": "Bearer " + token} if token else {}
            return await client.request(method, path, headers=headers, **kwargs)
    return asyncio.run(go())


@pytest.fixture
def app(tmp_path):
    return create_studio([binding()], token=TOKEN, studio_path=tmp_path / "studio.sqlite")


@pytest.mark.parametrize("token", [None, "wrong" * 8])
def test_token_required(app, token):
    for method, path in (("GET", "/v1/control/overview"), ("GET", "/v1/studio/items"),
                         ("POST", ROUTE + "explain"), ("POST", ROUTE + "cohorts")):
        body = {"json": {"values": {"x": 1, "y": 0}, "target": 1}} if method == "POST" else {}
        assert call(app, method, path, token=token, **body).status_code == 401


def test_overview_is_community(app):
    data = call(app, "GET", "/v1/control/overview").json()
    assert data["edition"] == "community"
    assert "queues" not in data and "recent_reviews" not in data
    assert data["models"][0]["model_id"] == "fraud"


@pytest.mark.parametrize("path", ["/control", "/v1/governance/cases", "/v1/reviews", "/v1/schedules", "/v1/audit"])
def test_enterprise_routes_absent(app, path):
    assert call(app, "GET", path).status_code == 404


@pytest.mark.parametrize("action,body,key", [
    ("explain", {"values": {"x": 1, "y": 0}}, "attribution"),
    ("global", {"rows": [{"x": 1, "y": 0}, {"x": -1, "y": 0}]}, "importance"),
    ("counterfactual", {"values": {"x": 1, "y": 0}}, "alternatives"),
])
def test_analysis(app, action, body, key):
    response = call(app, "POST", ROUTE + action, json=dict(body, target=1))
    assert response.status_code == 200 and response.json()[key]
    assert call(app, "POST", ROUTE + action, json=dict(body, target=9)).status_code == 422
    assert call(app, "POST", ROUTE.replace("v1/models/fraud/v1", "v1/models/fraud/v9") + action,
                json=dict(body, target=1)).status_code == 404


def test_library_round_trip(app):
    case = {"title": "Case", "note": "private", "model_id": "fraud", "version": "v1",
            "data": {"target": 1, "values": {"x": 1, "y": 0}}}
    saved = call(app, "POST", "/v1/studio/cases", json=case)
    assert saved.status_code == 201
    route = "/v1/studio/items/" + saved.json()["id"]
    assert call(app, "GET", route).json()["note"] == "private"
    assert call(app, "DELETE", route).status_code == 200
    assert call(app, "GET", route).status_code == 404


def test_invalid_setup():
    with pytest.raises(ValueError):
        create_studio([binding()], token="short")
    with pytest.raises(ValueError):
        create_studio([binding(), binding()], token=TOKEN)
    with pytest.raises(TypeError):
        create_studio([object()], token=TOKEN)


def test_studio_opens_from_its_link(app, monkeypatch, capsys):
    page = call(app, "GET", "/studio", token=None).text
    assert 'name="openassure-local"' in page and '<section hidden id="login"' in page
    from openassureai.studio import app as module
    import uvicorn
    opened = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    monkeypatch.setattr(module, "_open_when_ready", lambda port, link: opened.append(link))
    module.serve_studio([binding()], token=TOKEN)
    link = f"http://127.0.0.1:8000/studio#{TOKEN}"
    assert link in capsys.readouterr().out and opened == [link]
    module.serve_studio([binding()], token=TOKEN, open_browser=False)
    assert opened == [link]


def test_assets_have_policy(app):
    page = call(app, "GET", "/studio", token=None)
    assert page.status_code == 200 and "OpenAssure AI" in page.text
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
