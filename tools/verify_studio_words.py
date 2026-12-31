"""Browser check of Studio's drop-downs, missing values and CSV rules, with a synthetic model."""

import json
import os
from pathlib import Path
import tempfile
import threading
import time

import numpy as np
import pandas as pd
import uvicorn
from playwright.sync_api import sync_playwright, expect
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from openassureai import SklearnAdapter, DomainConstraints
from openassureai.binding import TabularBinding
from openassureai.studio import create_studio

def go(page, name):
    """Open one of the pages under More tools."""
    page.click('[data-page="tools"]')
    page.click(f'[data-tool="{name}"]')


r = np.random.default_rng(1)
n = 300
J = ["driver", "nurse", 'sales, "retail"']
x = pd.DataFrame(
    {
        "income": r.normal(3000, 800, n).round(),
        "job": r.choice(J, n),
        "age": r.integers(20, 65, n),
    }
)
y = (
    (x.income - 3000) / 800 + (x.job == "nurse") * 1.2 + r.normal(0, 0.4, n) > 0.4
).astype(int)
x.loc[::9, "income"] = np.nan
x.loc[::10, "job"] = np.nan
m = make_pipeline(
    ColumnTransformer(
        [
            ("n", SimpleImputer(), ["income", "age"]),
            ("c", OneHotEncoder(handle_unknown="ignore"), ["job"]),
        ]
    ),
    LogisticRegression(max_iter=3000),
).fit(x, y)
b = TabularBinding(
    "synthetic-loans",
    "v1",
    SklearnAdapter(m),
    x.head(40),
    targets=[1],
    constraints=DomainConstraints(
        bounds={"income": (1000, 6000)}, categorical={"job": J}, immutable={"age"}
    ),
)
few = TabularBinding("synthetic-tiny", "v1", SklearnAdapter(m), x.head(5), targets=[1])
t = "t" * 40
d = tempfile.mkdtemp()
s = uvicorn.Server(
    uvicorn.Config(
        create_studio([b, few], token=t, studio_path=Path(d) / "s.sqlite"),
        port=8791,
        log_level="error",
    )
)
server = threading.Thread(target=s.run, daemon=True)
server.start()
while not s.started:
    assert server.is_alive(), "Studio did not start"
    time.sleep(0.1)
with sync_playwright() as p:
    br = p.chromium.launch(executable_path=os.getenv("STUDIO_CHROMIUM"))
    pg = br.new_page(viewport={"width": 1440, "height": 960})
    pg.set_default_timeout(9000)
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    sent = []
    pg.on(
        "request",
        lambda q: sent.append(json.loads(q.post_data)) if q.method == "POST" else None,
    )
    R = pg.locator("#result")
    pg.goto("http://127.0.0.1:8791/studio")
    pg.fill("#secret", t)
    pg.click("#auth button")
    go(pg, "case")
    job = pg.locator("#fields select")
    age = pg.locator("#fields input").nth(1)
    assert job.locator("option").all_text_contents() == ["", *J, "Not known"]
    assert pg.locator("#fields input").nth(0).get_attribute(
        "placeholder"
    ) == "Not known" and not age.get_attribute("placeholder")
    age.fill("41")
    k = len(sent)
    pg.click("#run")
    assert len(sent) == k, "blank word must block the run"
    job.select_option(label="nurse")
    pg.click("#run")
    expect(R).to_contain_text("Prediction breakdown")
    assert sent[-1]["values"] == {"income": None, "job": "nurse", "age": 41}, sent[-1]
    job.select_option(label="Not known")
    pg.click("#run")
    expect(R).to_contain_text("Prediction breakdown")
    assert sent[-1]["values"]["job"] is None
    go(pg, "what")
    job.select_option(label="driver")
    pg.click("#run")
    expect(R).to_contain_text("Option 1")
    txt = R.inner_text()
    assert "Unavailable" not in txt and "driver → " in txt, txt
    go(pg, "global")
    for bad, msg in (
        (',"nurse",\n1,nurse,3', "Row 2: age is empty"),
        (',"nurse",4\n1,pilot,3', "Row 3: job does not accept"),
        ("x,nurse,4\n1,nurse,3", "Row 2: income needs a number"),
        (',"nur"se,4\n1,nurse,3', "Row 2: Check the quotes"),
        ("1,2\n1,nurse,3", "Row 2: expected 3 columns"),
    ):
        pg.fill("#csv", "income,job,age\n" + bad)
        assert msg in pg.inner_text("#preview"), (pg.inner_text("#preview"), msg)
    pg.fill("#csv", 'income,job,age\n,nurse,30\n2500,"sales, ""retail""",40\n900,,50')
    assert "3 valid rows" in pg.inner_text("#preview")
    pg.click("#run")
    expect(R).to_contain_text("Permutation sensitivity")
    assert sent[-1]["rows"] == [
        {"income": None, "job": "nurse", "age": 30},
        {"income": 2500, "job": J[2], "age": 40},
        {"income": 900, "job": None, "age": 50},
    ], sent[-1]
    pg.fill("#itemTitle", "words")
    pg.click("#archive")
    expect(R).to_contain_text("Saved to My library")
    go(pg, "library")
    pg.click("#overview .tile")
    pg.click("#reuse")
    assert pg.input_value("#csv").split("\n")[1:] == [
        ",nurse,30",
        '2500,"sales, ""retail""",40',
        "900,,50",
    ], pg.input_value("#csv")
    for page in ("global", "bench", "cohorts"):
        go(pg, page)
        expect(pg.locator("#sample")).to_have_text("Fill with made-up rows")
        pg.click("#sample")
        made = [line.split(",") for line in pg.input_value("#csv").split("\n")[1:]]
        assert len({tuple(row) for row in made}) > 3
        for row in made:
            assert 1000 < float(row[0]) < 5000 and 20 <= int(row[-1 if page != "cohorts" else -3]) < 65, row
        pg.click("#run")
        expect(pg.locator("#export")).to_be_visible(timeout=30000)
    go(pg, "case")
    expect(pg.locator("#sample")).to_have_text("Fill with typical values")
    pg.click("#sample")
    assert job.input_value() != ""
    assert float(pg.locator("#fields input").nth(0).input_value()) == float(f"{x.head(40).income.median():.6g}")
    pg.click("#run")
    expect(R).to_contain_text("Prediction breakdown")
    pg.select_option("#model", "1")
    expect(pg.locator("#result")).not_to_contain_text("typical values")
    expect(pg.locator("#sample")).to_be_hidden()
    pg.select_option("#model", "0")
    expect(pg.locator("#sample")).to_be_visible()
    pg.set_viewport_size({"width": 390, "height": 900})
    assert pg.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errs, errs
    br.close()
    print("Passed words and missing values")
s.should_exit = True
