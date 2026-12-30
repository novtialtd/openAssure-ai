"""An explicit full-suite gate. Core users may still run optional tests as skips."""
import importlib
import importlib.util
import pytest

# LightGBM is tested in its own CI job. Every release up to 4.7.0 has an unfixed
# vulnerability (CVE-2026-92786), so it is not in this package's extras.
collect_ignore = [] if importlib.util.find_spec("lightgbm") else ["test_lightgbm.py"]
# Captum has its own CI job too: it brings Pillow, which has an unfixed vulnerability (CVE-2026-137940).
if not importlib.util.find_spec("captum"):
    collect_ignore += ["test_explore_torch.py", "test_explore_text_torch.py"]


def pytest_addoption(parser):
    parser.addoption("--verify-inventory",action="store_true",help="Compare selected IDs and database classification to the reviewed inventory")
    parser.addoption("--without-postgres",action="store_true",help="Deselect live PostgreSQL tests")
    parser.addoption("--require-full", action="store_true", default=False,
                     help="require SHAP, LIME, torch, XGBoost, transformers and service dependencies; fail if any test is skipped")


def pytest_configure(config):
    if config.getoption("--require-full"):
        for module in ("shap","openassureai._lime.lime_tabular","torch","fastapi","httpx","uvicorn","cryptography","xgboost","transformers"):
            try:
                importlib.import_module(module)
            except Exception as exc:
                raise pytest.UsageError(f"--require-full requires importable {module}: {exc}") from exc


def pytest_sessionfinish(session,exitstatus):
    if session.config.getoption("--require-full"):
        reporter=session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None and reporter.stats.get("skipped") and exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_collection_modifyitems(config, items):
    if config.getoption("--without-postgres"):
        excluded=[item for item in items if "postgres_dsn" in item.fixturenames]
        config.hook.pytest_deselected(items=excluded)
        items[:]=[item for item in items if "postgres_dsn" not in item.fixturenames]


def pytest_collection_finish(session):
    """Require exact release inventory after normal selection and fixture exclusions."""
    if not session.config.getoption("--verify-inventory"):
        return
    import json
    from pathlib import Path
    path = Path(__file__).with_name("release_inventory.json")
    expected = json.loads(path.read_text(encoding="utf-8"))
    if session.config.getoption("--without-postgres"):
        expected = {k: v for k,v in expected.items() if v != "postgres"}
    observed = {item.nodeid: "postgres" if "postgres_dsn" in item.fixturenames else "standard"
                for item in session.items}
    if observed != expected or len(session.items)!=len(expected):
        missing = sorted(expected.keys() - observed.keys())
        added = sorted(observed.keys() - expected.keys())
        moved = sorted(k for k in expected.keys() & observed.keys() if expected[k]!=observed[k])
        raise pytest.UsageError(f"Release test inventory mismatch. Missing {missing}, unexpected {added}, changed database selection {moved}")
