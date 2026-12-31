"""Run with the browser-test and service extras, using only a loopback synthetic service."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from playwright.sync_api import sync_playwright, expect


def go(page, name):
    """Open one of the pages under More tools."""
    page.click('[data-page="tools"]')
    page.click(f'[data-tool="{name}"]')


def check(browser, url, token, width, dest):
    page = browser.new_page(viewport={"width": width, "height": 960})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(7000)
    page.goto(url + "/studio")
    expect(page.locator("#closed")).to_be_visible()  # The address alone does not open it.
    page.goto(url + "/studio#invalid")
    expect(page.locator("#closed")).to_be_visible()
    page.goto(f"{url}/studio#{token}")
    expect(page.locator("aside .brand")).to_be_visible()
    assert page.evaluate(
        """() => {
            const brand = document.querySelector("aside .brand");
            const range = document.createRange();
            range.selectNodeContents(brand);
            const box = range.getBoundingClientRect();
            return brand.scrollWidth <= brand.clientWidth && box.height < 40;
        }"""
    ), "Sidebar brand wraps or overflows"
    expect(page.locator("#decisionsLink")).to_be_hidden()
    go(page, "case")
    page.click("#sample")
    page.click("#run")
    expect(page.locator("#result")).to_contain_text("Ranking diagnostics")
    expect(page.locator("#result")).to_contain_text("Pair interactions")
    assert page.locator("figure svg circle").count() == 3
    assert page.locator("figure svg line").count() == 3
    # The browser keeps the secret of the link and nothing about the cases.
    assert page.evaluate("[Object.entries(localStorage), sessionStorage.length]") == [[["openassure-studio", token]], 0]
    if dest:
        page.screenshot(path=dest / f"case-{width}.png", full_page=True)
    with page.expect_download() as download:
        page.click("#save")
    report = json.loads(download.value.path().read_text())
    assert report["model"] == "synthetic-fraud" and token not in json.dumps(report)
    assert 0 < report["result"]["model"]["prediction"] < 1
    go(page, "bench")
    page.click("#sample")
    page.click("#run")
    expect(page.locator("#result")).to_contain_text("Ranking benchmark",timeout=30000)
    expect(page.locator("#result")).to_contain_text("6/6")
    go(page, "cohorts")
    page.click("#sample")
    page.click("#run")
    expect(page.locator("#result")).to_contain_text("Selection gap")
    expect(page.locator("#result")).to_contain_text("North")
    go(page, "case")
    page.click("#sample")
    page.click("#run")
    page.click("#pairs")
    expect(page.locator("figure")).to_be_visible()
    page.click("#quality")
    expect(page.locator("#result h3:visible")).to_contain_text("Ranking diagnostics")
    page.click("#print")
    page.fill("#notes", "Reviewed")
    page.click("#dismiss")
    for mode in ("case", "global"):
        if mode == "global":
            go(page, "global")
            page.click("#sample")
            page.click("#run")
        else:
            page.click("#keep")
        page.fill("#itemTitle", "Reviewed " + mode)
        page.fill("#itemNote", "<img> private text")
        page.click("#archive")
        expect(page.locator("#result")).to_contain_text("Saved to My library")
        go(page, "library")
        page.click("#overview .tile")
        expect(page.locator("#overview")).to_contain_text("<img> private text")
        page.click("#reuse")
        page.click("#run")
        expect(page.locator("#export")).to_be_visible()
        go(page, "library")
        page.click("#overview .tile")
        page.once("dialog", lambda prompt: prompt.accept())
        page.click("#remove")
        expect(page.locator("#overview")).to_contain_text("Saved work · 0")
    go(page, "case")
    page.click("#sample")
    for name, heading in [
        ("compare", "Version comparison"),
        ("what", "Option 1"),
        ("global", "Permutation sensitivity"),
    ]:
        go(page, name)
        if name == "global":
            page.fill("#csv", "amount_z,velocity_z,device_risk_z\n1,,2\n1,2,3")
            page.click("#run")
            expect(page.locator("#error")).to_contain_text("Row 2")
            page.click("#sample")
        page.click("#run")
        expect(page.locator("#result")).to_contain_text(heading)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if dest and width == 1440:
            page.screenshot(path=dest / f"{name}.png", full_page=True)
    page.select_option("#model", "2")
    expect(page.locator("#run")).to_be_disabled()
    expect(page.locator("#export")).to_be_hidden()
    go(page, "case")
    page.click("#sample")
    page.click("#run")
    expect(page.locator("#result")).to_contain_text("native")
    page.fill("#fields input:first-of-type >> nth=0", "0.25")
    expect(page.locator("#export")).to_be_hidden()
    go(page, "models")
    expect(page.locator("#overview")).to_contain_text("synthetic-insurance")
    expect(page.locator("#monitorLink")).to_be_hidden()
    expect(page.locator("#controlLink")).to_be_hidden()
    expect(page.locator("#exit")).to_be_hidden()  # Nobody signs in, so nobody signs out.
    page.evaluate("token = 'old'; connect()")  # As after Studio starts again.
    expect(page.locator("#closed")).to_be_visible()
    assert "synthetic-fraud" not in page.locator("body").text_content()
    assert not errors, errors
    page.close()
    print(f"Passed at {width}px")


def stop(process):
    """Stop the service. A Windows venv python.exe is a launcher with a child."""
    if os.name == "nt" and process.poll() is None:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            check=False,
        )
    if process.poll() is None:
        process.terminate()


def release(path):
    """Wait for Windows to close the stopped service's log handle."""
    for _ in range(150):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            time.sleep(0.1)
    raise TimeoutError("Demo still holds its log after stopping")


def main():
    root = Path(__file__).resolve().parents[1]
    port = 8351
    dest = (
        Path(os.environ["STUDIO_SCREENSHOTS"])
        if os.getenv("STUDIO_SCREENSHOTS")
        else None
    )
    if dest:
        dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ)
        env.pop("OPENASSURE_DEMO_TOKEN", None)
        with open(Path(tmp) / "service.log", "w+", encoding="utf8") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(root / "examples/studio.py"),
                    "--port",
                    str(port),
                    "--studio-db",
                    str(Path(tmp) / "studio.sqlite"),
                    "--no-browser",
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                for _ in range(1200):
                    text = (Path(tmp) / "service.log").read_text(encoding="utf8")
                    if process.poll() is not None:
                        raise RuntimeError("Demo exited before ready")
                    if "Uvicorn running" in text:
                        break
                    time.sleep(0.1)
                else:
                    raise TimeoutError("Demo did not start")
                token = text.split("/studio#")[1].splitlines()[0]
                with sync_playwright() as p:
                    browser = p.chromium.launch(
                        executable_path=os.getenv("STUDIO_CHROMIUM")
                    )
                    for width in (1440, 820, 390):
                        check(browser, f"http://127.0.0.1:{port}", token, width, dest)
                    browser.close()
            finally:
                stop(process)
                process.wait(timeout=15)
        release(Path(tmp) / "service.log")


if __name__ == "__main__":
    main()
