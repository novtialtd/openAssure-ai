# Validation

Results for `openassureai` 2.0.0rc22, measured on 31 December 2026.

## On GitHub Actions

| Check | Result |
| --- | --- |
| Ubuntu, Python 3.11, 3.12 and 3.13, the `all` packages | 479 passed on each |
| Windows, Python 3.12, the `all` packages | 479 passed |
| Ubuntu, Python 3.12, required packages only | 382 passed, 37 skipped |
| Google Colab's versions, Python 3.13 | All 5 notebooks ran on real public data; 407 tests passed, 14 skipped |
| Ubuntu, Python 3.12, LightGBM 4.7.0 | 5 passed |
| Ubuntu, Python 3.12, Captum 0.9.0 | 11 passed |
| Trained Hugging Face sentiment model, Transformers 5.27.1 | The expected word ranked first in all 4 sentences |
| Studio in Chromium at 1440, 820 and 390 px: the list, one decision, the report and the other tools | Passed |
| Known vulnerabilities in installed packages | None found in the `all` packages. LightGBM (CVE-2026-92786) and Pillow (CVE-2026-137940), which Captum installs, have problems with no fix released. Each is installed only in its own job |
| Lint and security scan on `src` | Clean |
| Built package installed on its own in a fresh environment | Passed |

## On Windows 11 x64, Python 3.12.10

| Check | Result |
| --- | --- |
| Full suite, run in parts | 479 passed |
| Captum tests | 11 passed |
| Studio in Microsoft Edge: three widths, words and missing values, and large models | Passed |

`tools/verify_huggingface.py`, which downloads a trained model, was run on GitHub only.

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
- Python 3.14 and later have not been run.
- The notebooks were run with Colab's versions, not on Colab itself.
- `tools/verify_windows.py` has not been run for this version. Its steps were
  run separately.
- How often a "Say it" verdict from `check_claim` is right has not been measured.
- The examples use synthetic data. They do not show accuracy on real cases.
