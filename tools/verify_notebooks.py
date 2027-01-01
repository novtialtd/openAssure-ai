"""Run every notebook from top to bottom, without its install cell, and check that the report is shown.

python tools/verify_notebooks.py [folder for the finished notebooks]
"""
from pathlib import Path
import sys
import tempfile

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
# methods_and_plots also explains a PyTorch network, which needs Captum.
EXTRAS = {"methods_and_plots.ipynb": "shap,captum"}


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert paths, "No notebooks found"
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        code = [c for c in notebook.cells if c.cell_type == "code"]
        assert not any(c.outputs for c in code), f"{path.name}: clear the outputs before committing"
        assert code[0].source == f'%pip install -q "openassureai[{EXTRAS.get(path.name, "shap")}]"', f"{path.name}: the install cell changed"
        assert f"/blob/main/notebooks/{path.name})" in notebook.cells[0].source, f"{path.name}: wrong Colab link"
        notebook.cells.remove(code[0])
        with tempfile.TemporaryDirectory() as folder:
            NotebookClient(notebook, timeout=300, resources={"metadata": {"path": folder}}).execute()
        nbformat.write(notebook, out / path.name)
        outputs = [o for c in code[1:] for o in c.outputs]
        problems = [o.text for o in outputs if o.output_type == "stream" and o.name == "stderr"]
        assert not problems, f"{path.name}: {problems}"
        pages = [o.data["text/html"] for o in outputs if "text/html" in o.get("data", {})]
        if path.name == "views.ipynb":
            assert sum("class='oa'" in page for page in pages) == 5, f"{path.name}: a view is not shown"
        elif path.name == "methods_and_plots.ipynb":
            shown = [o for c in code[1:] if "plot=" in c.source for o in c.outputs if "class='oa'" in o.get("data", {}).get("text/html", "")]
            named = sum("plot=" in c.source for c in code[1:-1])
            assert len(shown) == named, f"{path.name}: {len(shown)} of {named} plots are shown"
            assert not any("class='pick'" in o.data["text/html"] for o in shown), f"{path.name}: a named plot has buttons for others"
            assert sum("class='oa'" in page for page in pages) == named + 4, f"{path.name}: a view is not shown"
        else:
            assert sum("OpenAssure AI Report" in page for page in pages) == 1, f"{path.name}: the report is not shown"
        print(f"PASS {path.name}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "demo_reports" / "notebooks")
