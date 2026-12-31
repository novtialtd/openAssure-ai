"""Browser check of the one path in Studio: the list, one decision, someone new and the report.

Name one or more widths to check only those.
"""

import os
from pathlib import Path
import secrets
import sys
import threading
import time

import numpy as np
import pandas as pd
import uvicorn
from playwright.sync_api import sync_playwright, expect
from sklearn.linear_model import LogisticRegression

from openassureai import SklearnAdapter, explore_all
from openassureai.studio import create_studio

PORT = 8000
QUESTIONS = ("moved", "flip", "checks", "second")
HOSTILE = "Debt <img src=x onerror=alert(1)>"


def studio(token):
    rng = np.random.default_rng(5)
    x = pd.DataFrame({"debt": rng.normal(500, 200, 200).round(), "income": rng.normal(3000, 800, 200).round(), "years": rng.integers(0, 20, 200)})
    risk = (x.debt - 500) / 200 - (x.income - 3000) / 800 + rng.normal(0, .5, 200)
    adapter = SklearnAdapter(LogisticRegression(max_iter=5000).fit(x, np.where(risk > .4, "missed", "repaid")))
    cases = explore_all(adapter, x.head(20), x.tail(60), target="missed", limit=.4, max_cases=20, labels={"debt": HOSTILE},
                        outcome="missed payments", noun="applicant", above="Declined", below="Approved", name="loan model")
    return create_studio(token=token, decisions=cases, change=("debt", "income"))


def check(browser, token, width, port):
    page = browser.new_page(viewport={"width": width, "height": 900})
    page.set_default_timeout(30000)
    expect.set_options(timeout=30000)
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("console", lambda m: problems.append(m.text) if "Security Policy" in m.text else None)
    page.on("dialog", lambda d: problems.append("A label ran as code"))

    def fits(name):
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{name} is too wide at {width}px"
        if os.getenv("STUDIO_SCREENSHOTS"):
            folder = Path(os.environ["STUDIO_SCREENSHOTS"])
            folder.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=folder / f"path-{name}-{width}.png", full_page=True)

    def opened():
        """Every question shows a short answer first, and its plot only when it is opened."""
        expect(page.locator(".claim .verd")).to_have_count(1)
        expect(page.locator(".q.ready")).to_have_count(4)
        assert page.locator(".oa:visible").count() == 0
        for part in QUESTIONS:
            question = page.locator(f'.q[data-part="{part}"]')
            assert question.locator("summary span").first.inner_text().strip()
            question.locator("summary").first.click(position={"x": 20, "y": 12})
            expect(question.locator(".oa")).to_be_visible()
            fits(part)
            if part == "moved":
                bar = question.locator(".step").first
                assert bar.evaluate("el => el.getBoundingClientRect().width") > 8, "Plot sizes were not applied"
                step = question.locator(".h:visible").nth(1)
                step.hover()
                expect(step.locator(".tip")).to_be_visible()
            question.locator("summary").first.click(position={"x": 20, "y": 12})

    page.goto(f"http://127.0.0.1:{port}/studio")
    expect(page.locator("#closed")).to_be_visible()  # The address alone does not open it.
    page.goto(f"http://127.0.0.1:{port}/studio#{token}")
    expect(page.locator(".list h2")).to_be_visible()
    assert token not in page.url
    for gone in ("#login", "#account", "#closed"):
        expect(page.locator(gone)).to_be_hidden()
    expect(page.locator("#path .under")).not_to_contain_text("so far", timeout=120000)
    expect(page.locator("[data-fold=waiting]")).to_have_count(0)
    expect(page.locator(".list h2")).to_contain_text("a person to look")
    fits("list")
    counts = [int(b.split("(")[1][:-1]) for b in page.locator('.choices[aria-label="Decision"] button').all_text_contents()]
    assert sum(counts) == 20
    first = page.locator(".rw:visible").count()
    page.click("[data-fold=fine] summary")
    expect(page.locator(".rw:visible")).to_have_count(counts[0])
    assert first < counts[0]
    fits("all")
    page.click("[data-fold=plots] summary")
    expect(page.locator("[data-fold=plots] .oa")).to_be_visible()
    fits("plot")

    # Someone in the list, then someone who is not, then nobody.
    page.fill("#who", page.locator(".rw b").first.inner_text())
    expect(page.locator(".choices[aria-label=Decision]")).to_have_count(0)
    expect(page.locator(".rw .sc")).to_have_count(1)
    listed = page.evaluate("""t => fetch('/v1/decisions', {headers: {Authorization: 'Bearer ' + t}})
        .then(r => r.json()).then(d => d.rows.map(r => r.name))""", token)
    outside = next(n for n in range(140, 200) if str(n) not in listed)
    page.fill("#who", str(outside))
    expect(page.locator(".rw .tx")).to_have_text("Not checked yet")
    fits("find")
    page.press("#who", "Enter")
    expect(page.locator("#path h1")).to_have_text(f"Applicant {outside}")
    expect(page.locator(".claim .verd")).to_have_count(1)
    page.click(".back")
    page.fill("#who", "nobody")
    expect(page.locator(".list")).to_contain_text("No applicant has")
    page.fill("#who", "")
    expect(page.locator(".choices[aria-label=Decision]")).to_have_count(1)
    expect(page.locator("[data-fold=fine]")).to_have_attribute("open", "")

    name = page.locator(".rw b").first.inner_text()
    page.locator(".rw").first.click()
    expect(page.locator("#path h1")).to_have_text(name)
    opened()
    with page.expect_download() as download:
        page.click("#saveReport")
    assert download.value.suggested_filename == name.lower().replace(" ", "-") + ".html"
    report = download.value.path().read_text(encoding="utf-8")
    assert name in report and "Can you say" in report and "<img" not in report and token not in report
    expect(page.locator(".act [role=status]")).to_contain_text("Saved as")

    page.click(".back")
    expect(page.locator(".rw").first).to_be_visible()
    page.click("#new")
    page.click(".go")
    expect(page.locator(".claim")).to_have_count(0)  # An empty form must not run.
    fits("form")
    page.click("#typical")
    page.locator(".form input").first.fill("900")
    page.click(".go")
    expect(page.locator("#path h1")).to_have_text("New applicant")
    opened()
    page.click(".back")
    assert page.locator(".form input").first.input_value() == "900"

    page.click('[data-page="tools"]')
    fits("tools")
    names = page.locator(".tool b").all_text_contents()
    assert names == ["Compare versions", "Global importance", "Quality benchmark", "Group outcomes", "My library", "Model inventory"], names
    page.click('[data-tool="models"]')
    expect(page.locator("#overview")).to_contain_text("loan-model")
    page.click("#decisionsLink")
    expect(page.locator(".rw").first).to_be_visible()
    page.reload()
    expect(page.locator(".list h2")).to_be_visible()  # The browser remembers the link.
    assert "analyst" not in page.locator("body").inner_text().lower()
    assert not problems, problems
    page.close()
    print(f"Passed at {width}px")


def main():
    widths = [int(w) for w in sys.argv[1:]] or [1440, 820, 390]
    port = PORT + widths[0]
    token = secrets.token_urlsafe(32)
    server = uvicorn.Server(uvicorn.Config(studio(token), port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        assert thread.is_alive(), "Studio did not start"
        time.sleep(0.1)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("STUDIO_CHROMIUM"))
        for width in widths:
            check(browser, token, width, port)
        browser.close()
    server.should_exit = True


if __name__ == "__main__":
    main()
