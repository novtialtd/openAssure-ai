"""Run core tests with optional skips or verify the complete release inventory."""
import argparse
import importlib
import importlib.util
import json
from pathlib import Path

import pytest

# LightGBM is tested in its own CI job. Every release up to 4.7.0 has an unfixed
# vulnerability (CVE-2026-92786), so it is not in this package's extras.
collect_ignore = [] if importlib.util.find_spec("lightgbm") else ["test_lightgbm.py"]
# Captum has its own CI job too: it brings Pillow, which has an unfixed vulnerability (CVE-2026-137940).
if not importlib.util.find_spec("captum"):
    collect_ignore += ["test_explore_torch.py", "test_explore_text_torch.py"]


def pytest_addoption(parser):
    parser.addoption("--verify-inventory", action="store_true", help="Compare test IDs with the release inventory")
    parser.addoption("--require-full", action="store_true", help="Require all release dependencies and fail on skips")
    # Older scripts pass this flag. The public suite runs entirely without a database.
    parser.addoption("--without-postgres", action="store_true", help=argparse.SUPPRESS)


def pytest_configure(config):
    if config.getoption("--require-full"):
        for module in ("shap", "openassureai._lime.lime_tabular", "torch", "fastapi", "httpx",
                       "uvicorn", "cryptography", "xgboost", "transformers"):
            try:
                importlib.import_module(module)
            except Exception as exc:
                raise pytest.UsageError(f"--require-full requires importable {module}: {exc}") from exc


def pytest_sessionfinish(session, exitstatus):
    if session.config.getoption("--require-full"):
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None and reporter.stats.get("skipped") and exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_collection_finish(session):
    """Detect missing, extra or duplicate test IDs after normal selection."""
    if not session.config.getoption("--verify-inventory"):
        return
    path = Path(__file__).with_name("release_inventory.json")
    expected = json.loads(path.read_text(encoding="utf-8"))
    observed = {item.nodeid: "standard" for item in session.items}
    if observed != expected or len(session.items) != len(expected):
        missing = sorted(expected.keys() - observed.keys())
        added = sorted(observed.keys() - expected.keys())
        raise pytest.UsageError(f"Release inventory expected {len(expected)} tests, collected {len(session.items)}. "
                                f"Missing {missing}, unexpected {added}")
