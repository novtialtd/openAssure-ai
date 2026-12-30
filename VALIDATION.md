# Validation

Results for `openassureai` 2.0.0rc18, measured on 29 and 30 December 2026.

## On GitHub Actions

| Check | Result |
| --- | --- |
| Ubuntu, Python 3.11, 3.12 and 3.13, all optional packages | 367 passed on each |
| Windows, Python 3.12, all optional packages | 367 passed |
| Ubuntu, Python 3.12, required packages only | 296 passed, 34 skipped |
| Google Colab's versions, Python 3.13 | Both notebooks ran; 320 tests passed, 12 skipped |
| Ubuntu, Python 3.12, LightGBM 4.7.0 | 5 passed |
| Trained Hugging Face sentiment model, Transformers 5.27.1 | The expected word ranked first in all 4 sentences |
| Studio in Chromium at 1440, 820 and 390 px | Passed |
| Known vulnerabilities in installed packages | None found, except LightGBM (CVE-2026-92786, no fix released), which is installed only in its own job |
| Lint and security scan on `src` | Clean |
| Built package installed on its own in a fresh environment | Passed |

## On Windows 11 x64, Python 3.12.10

| Check | Result |
| --- | --- |
| Full suite | 362 passed, 2 skipped |
| Studio in Microsoft Edge: three widths, words and missing values, and large models | Passed |

The Hugging Face and LightGBM test files were skipped on this computer. They ran on GitHub.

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
- The examples use synthetic data. They do not show accuracy on real cases.
