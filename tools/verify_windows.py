"""Run from Windows PowerShell with py -3.12 tools/verify_windows.py."""

from pathlib import Path
import os
import subprocess
import sys
import tempfile
import venv


def main():
    if sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise SystemExit("Run with 64-bit Python 3.12")
    root = Path(__file__).resolve().parents[1]
    out = root / "verification-output"
    out.mkdir(exist_ok=True)
    report = out / "torch-install.json"
    audit = out / "audit.json"
    for old in (audit, report, out / "tests.xml"):
        old.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="openassure-") as tmp:
        venv.create(tmp, with_pip=True)
        python = Path(tmp) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1")
        env.pop("PYTHONPATH", None)

        def run(*args):
            subprocess.run([str(python), *args], check=True, env=env, cwd=root)

        run("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
        run(
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--report",
            str(report),
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
            "torch",
        )
        run("-m", "pip", "install", ".[all,dev,integrations]")
        run("tools/verify_dependencies.py", str(report), str(audit))
        run(
            "-m",
            "pytest",
            "-q",
            "-W",
            "error",
            "--require-full",
            "--verify-inventory",
            "--junitxml=" + str(out / "tests.xml"),
        )
        for example in (
            "fraud",
            "insurance",
            "unified_report",
            "explanation_monitoring",
            "lending",
        ):
            run("-W", "error", f"examples/{example}.py")
        run("-m", "build")
    print("PASS. See verification-output.")


if __name__ == "__main__":
    main()
