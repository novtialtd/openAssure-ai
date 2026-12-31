"""Browser check of Studio with a 30-column model: finding inputs and long feature lists."""

import os
import secrets
import threading
import time

import numpy as np
import pandas as pd
import uvicorn
from playwright.sync_api import expect, sync_playwright
from sklearn.linear_model import LogisticRegression

from openassureai import SklearnAdapter
from openassureai.binding import TabularBinding
from openassureai.studio import create_studio

PORT = 8792


def model(columns):
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(300, columns)), columns=[f"feature_{i + 1}" for i in range(columns)])
    y = (x.to_numpy() @ np.linspace(3, 0, columns) > 0).astype(int)
    adapter = SklearnAdapter(LogisticRegression(max_iter=1000).fit(x, y))
    return TabularBinding(f"synthetic-{columns}-columns", "v1", adapter, x.head(20), targets=[1])


def go(page, name):
    """Open one of the pages under More tools."""
    page.click('[data-page="tools"]')
    page.click(f'[data-tool="{name}"]')


def check(page, token):
    errors, sent = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda r: sent.append(r) if r.method == "POST" else None)
    page.set_default_timeout(9000)
    result, find = page.locator("#result"), page.locator("#find")
    labels = page.locator("#fields label:visible")
    rows = page.locator("#result .bar:visible")
    more = page.get_by_role("button", name="Show all 30 features")
    page.goto(f"http://127.0.0.1:{PORT}/studio")
    page.fill("#secret", token)
    page.click("#auth button")
    go(page, "case")
    expect(find).to_be_hidden()  # Ten inputs or fewer: nothing changes.
    page.select_option("#model", label="synthetic-30-columns · v1")
    expect(find).to_be_visible()
    page.click("#sample")
    page.click("#run")
    expect(result).to_contain_text("Prediction breakdown", timeout=60000)
    if os.getenv("STUDIO_SCREENSHOTS"):
        page.evaluate("scrollTo(0,0)")
        page.screenshot(path=os.path.join(os.environ["STUDIO_SCREENSHOTS"], "large.png"), full_page=True)
    assert page.locator("#run").bounding_box()["y"] < 1200, "Run button is out of reach"
    find.fill("FEATURE_2")
    expect(labels).to_have_count(11)
    expect(result).to_contain_text("Prediction breakdown")  # Searching keeps the result.
    count = len(sent)
    find.press("Enter")
    assert len(sent) == count, "Enter in the search box must not run the analysis"
    expect(rows).to_have_count(10)
    page.emulate_media(media="print")
    expect(rows).to_have_count(30)
    expect(more).to_be_hidden()
    page.emulate_media(media="screen")
    more.click()
    expect(rows).to_have_count(30)
    expect(more).to_have_count(0)
    # A hidden empty box comes back into view instead of blocking the run silently.
    find.fill("")
    page.locator("#fields input").nth(6).fill("")
    find.fill("feature_30")
    page.click("#run")
    expect(labels).to_have_count(30)
    assert page.evaluate("document.activeElement === document.querySelectorAll('#fields input')[6]")
    assert len(sent) == count
    go(page, "global")
    expect(find).to_be_hidden()
    page.click("#sample")
    page.click("#run")
    expect(result).to_contain_text("Permutation sensitivity", timeout=30000)
    expect(rows).to_have_count(10)
    go(page, "case")
    page.select_option("#model", label="synthetic-10-columns · v1")
    expect(find).to_be_hidden()
    page.click("#sample")
    page.click("#run")
    expect(rows).to_have_count(10)
    expect(page.locator("#result .showAll")).to_have_count(0)
    page.select_option("#model", label="synthetic-30-columns · v1")
    page.set_viewport_size({"width": 390, "height": 900})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors


def main():
    token = secrets.token_urlsafe(32)
    app = create_studio([model(10), model(30)], token=token)
    server = uvicorn.Server(uvicorn.Config(app, port=PORT, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        assert thread.is_alive(), "Studio did not start"
        time.sleep(0.1)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("STUDIO_CHROMIUM"))
        check(browser.new_page(viewport={"width": 1440, "height": 960}), token)
        browser.close()
    server.should_exit = True
    print("Passed large models")


if __name__ == "__main__":
    main()
