"""Smoke test of the installed package. Run outside the source folder with python -I -W error verify_package.py VERSION."""

import asyncio
from importlib import metadata
from pathlib import Path
import sys

import httpx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import openassureai
from openassureai import SklearnAdapter, explore, explore_all, shap_explain
from openassureai.binding import TabularBinding
from openassureai.studio import create_studio


async def check_studio(model):
    token = "t" * 40
    app = create_studio([model], token=token)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
        page = await client.get("/studio")
        assert page.status_code == 200 and "OpenAssure AI" in page.text
        for asset in ("/studio/main.js", "/studio/decisions.js", "/studio/main.css", "/studio/plots.css"):
            response = await client.get(asset)
            assert response.status_code == 200, asset
        answer = await client.post(
            "/v1/models/demo/v1/explain",
            headers={"Authorization": f"Bearer {token}"},
            json={"values": {"a": 1, "b": 0, "c": 0}, "target": 1, "method": "exact"},
        )
        assert answer.status_code == 200 and answer.json()["attribution"], answer.text


def main(version):
    assert "site-packages" in Path(openassureai.__file__).parts, "Testing the source folder, not the package"
    assert metadata.version("openassureai") == version, metadata.version("openassureai")
    x = pd.DataFrame(np.random.default_rng(0).normal(size=(100, 3)), columns=["a", "b", "c"])
    adapter = SklearnAdapter(LogisticRegression().fit(x, x.a > 0))
    assert shap_explain(adapter, x.head(20), x.iloc[[50]], True)[0].summary()[0]["feature"] == "a"
    case = explore(adapter, x, x.iloc[[50]], target=True, limit=.5)
    assert case.main_reason == "a" and case.shaky_reasons(plot="steps").result in ("steady", "shaky", "too_close")
    assert case.check_claim("b").verdict != "say"
    page = case.why(plot="bars")._repr_html_()
    assert "class='pick'" not in page and "class='tip'" in page
    assert explore_all(adapter, x, x.head(20), target=True).relies_on().data["detail"][0] == "a"
    model = TabularBinding("demo", "v1", SklearnAdapter(LogisticRegression().fit(x, (x.a > 0).astype(int))),
                           x.head(20), targets=[1])
    asyncio.run(check_studio(model))
    print(f"PASS openassureai {version}")


if __name__ == "__main__":
    main(sys.argv[1])
