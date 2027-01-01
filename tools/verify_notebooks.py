"""Run every notebook from top to bottom, without its install cell, and check what it shows.

The notebooks download public data, so this needs the internet.

python tools/verify_notebooks.py [folder for the finished notebooks] [notebook names]
"""
from html import unescape
from pathlib import Path
import re
import sys
import tempfile
import time

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
# The results that each notebook's own words rely on, in order.
EXPECTED = {
    "quickstart": ["Likely to leave mainly because of Complaint", "Say it"],
    "lending": ["mainly because of Months behind now", "Say it", "mainly because of Share of limit used", "Do not say it",
                "flagged customers had no bill in 6 months", "mainly because of Payments in the 5 months before", "Say it",
                "Months behind now of 1 instead of 2 would flip the decision"],
    "whole_model": ["Rule: 2 or more hospital stays last year", "Hospital stays last year is the most common main reason"],
    "text": ["Real messages blocked by mistake", "ringtone", "was the main reason all 7 times", "is enough to flip the answer"],
    "views": ["Integrated Gradients", "would flip the decision"],
}
EXTRAS = {"views": "shap,captum"}  # It also explains a PyTorch network, which needs Captum.


def run(path):
    """Run a notebook, and once more if a download failed."""
    for last in (False, True):
        notebook = nbformat.read(path, as_version=4)
        notebook.cells = [c for c in notebook.cells if not c.source.startswith("%pip")]
        try:
            with tempfile.TemporaryDirectory() as folder:
                NotebookClient(notebook, timeout=400, resources={"metadata": {"path": folder}}).execute()
            return notebook
        except CellExecutionError as error:
            if last or not re.search("URLError|HTTPError|TimeoutError|ConnectionResetError|IncompleteRead", str(error)):
                raise
            time.sleep(20)


def check(path, out):
    name = path.stem
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    code = [c for c in notebook.cells if c.cell_type == "code"]
    assert not any(c.outputs for c in code), f"{name}: clear the outputs before committing"
    assert code[0].source == f'%pip install -q "openassureai[{EXTRAS.get(name, "shap")}]"', f"{name}: the install cell changed"
    assert f"/blob/main/notebooks/{path.name})" in notebook.cells[0].source, f"{name}: wrong Colab link"
    started = time.monotonic()
    notebook = run(path)
    nbformat.write(notebook, out / path.name)
    shown = []
    for cell in (c for c in notebook.cells if c.cell_type == "code"):
        for output in cell.outputs:
            assert output.get("name") != "stderr", f"{name}: {output.text}"
            page = output.get("data", {}).get("text/html", "")
            if "plot=" in cell.source and page:
                assert "class='oa'" in page or "<table" in page, f"{name}: a plot is not shown"
                assert "class='pick'" not in page, f"{name}: a named plot has buttons for others"
            shown.append(unescape(re.sub("<[^>]+>", " ", page)) or output.get("text", ""))
    text, place = re.sub(r"\s+", " ", " ".join(shown)), 0
    for words in EXPECTED[name]:
        place = text.find(words, place)
        assert place >= 0, f"{name}: “{words}” is not shown"
        place += len(words)
    print(f"PASS {name}: {time.monotonic() - started:.0f} seconds", flush=True)


def main(out, names=()):
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert {p.stem for p in paths} == set(EXPECTED), "The notebooks changed: update EXPECTED"
    for path in paths:
        if not names or path.stem in names:
            check(path, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "demo_reports" / "notebooks", sys.argv[2:])
