# Validation

Results for `openassureai` 2.0.0rc16, measured on 27 and 28 December 2026.

## On GitHub Actions

| Check | Result |
| --- | --- |
| Ubuntu, Python 3.11 and 3.12, all optional packages | 354 passed on each |
| Windows, Python 3.12, all optional packages | 354 passed |
| Ubuntu, Python 3.12, required packages only | 285 passed, 32 skipped |
| Ubuntu, Python 3.12, LightGBM 4.7.0 | 5 passed |
| Trained Hugging Face sentiment model, Transformers 5.27.1 | The expected word ranked first in all 4 sentences |
| Studio in Chromium at 1440, 820 and 390 px | Passed |
| Known vulnerabilities in installed packages | None found, except LightGBM (CVE-2026-92786, no fix released), which is installed only in its own job |
| Lint and security scan on `src` | Clean |
| Built package installed on its own in a fresh environment | Passed |

## On Windows 11 x64, Python 3.12.10, CPU PyTorch 2.16.0

Run before the LightGBM, Hugging Face and lending example tests were added. Eleven examples,
including the lending one, were run again afterwards without warnings.

| Check | Result |
| --- | --- |
| Test suite, warnings as errors, inventory verified | 346 passed, none skipped |
| Studio in Chromium at 1440, 820 and 390 px | Passed |
| All ten example scripts except Studio, which has its own browser check | Ran without warnings |
| Lint (`ruff`, CI rules) and security scan (`bandit`) on `src` | Clean |
| Known vulnerabilities in 72 installed third-party packages | None found |
| Wheel and source archive | Built |

The dependency lookup covered one environment holding this package, the
enterprise package and the test tools. It reflects the advisories known that day.

## Repeat the checks

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[all,dev,integrations]"
python -m pytest -q -W error --require-full --verify-inventory
python -m build
```

On Windows, `py -3.12 tools/verify_windows.py` does this in a fresh environment.
`tools/verify_studio.py` runs the browser check and needs Playwright. Set
`STUDIO_CHROMIUM` to use an installed Chromium.

## Not yet checked

- macOS has not been run.
- Python 3.13 and later have not been run.
- `tools/verify_windows.py` has not been run for this version. Its steps were
  run separately.
- The examples use synthetic data. They do not show accuracy on real cases.
