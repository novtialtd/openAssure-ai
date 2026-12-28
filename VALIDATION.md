# Validation

Results for `openassureai` 2.0.0rc15, measured on 27 December 2026 on Windows 11
x64 with Python 3.12.10 and CPU PyTorch 2.16.0. They cover this source tree only.

| Check | Result |
| --- | --- |
| Test suite, warnings as errors, inventory verified | 304 passed, none skipped |
| Studio in Chromium at 1440, 820 and 390 px | Passed |
| Examples: fraud, insurance, unified report, explanation monitoring | Ran without warnings |
| Lint (`ruff`, CI rules) and security scan (`bandit`) on `src` | Clean |
| Known vulnerabilities in 72 installed third-party packages | None found |
| Wheel and source archive | Built |

The dependency lookup covered one environment holding this package, the
enterprise package and the test tools. It reflects the advisories known that day.

## Repeat the checks

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[all,dev]"
python -m pytest -q -W error --require-full --verify-inventory
python -m build
```

On Windows, `py -3.12 tools/verify_windows.py` does this in a fresh environment.
`tools/verify_studio.py` runs the browser check and needs Playwright. Set
`STUDIO_CHROMIUM` to use an installed Chromium.

## Not yet checked

- GitHub Actions, Linux and macOS have not been run for this version.
- Python versions other than 3.12 have not been run.
- `tools/verify_windows.py` has not been run since the split. Its steps were run
  separately in one shared environment.
- The examples use synthetic data. They do not show accuracy on real cases.
