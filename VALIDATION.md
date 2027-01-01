# Validation

Results for `openassureai` 2.0.0, measured on 1 January 2027.

## On GitHub Actions

| Check | Result |
| --- | --- |
| Ubuntu, Python 3.11, 3.12, 3.13 and 3.14, the `all` packages | 483 passed on each |
| Windows, Python 3.12 and 3.14, the `all` packages | 483 passed on each |
| macOS, Python 3.12 and 3.14, the `all` packages | 482 passed on each, on 2.0.0rc23 |
| Ubuntu, Python 3.12, required packages only | 386 passed, 37 skipped |
| Google Colab's versions, Python 3.13 | All 5 notebooks ran on real public data; 411 tests passed, 14 skipped |
| Ubuntu, Python 3.12, LightGBM 4.7.0 | 5 passed |
| Ubuntu, Python 3.12, Captum 0.9.0 | 11 passed |
| Trained Hugging Face sentiment model, Transformers 5.27.1 | The expected word ranked first in all 4 sentences |
| Studio in Chromium at 1440, 820 and 390 px: the list, one decision, the report and the other tools | Passed |
| Known vulnerabilities in installed packages | None found in the `all` packages. LightGBM (CVE-2026-92786) and Pillow (CVE-2026-137940), which Captum installs, have problems with no fix released. Each is installed only in its own job |
| Lint and security scan on `src` | Clean |
| Built package installed on its own in a fresh environment | Passed |

## How often “Say it” is right

Real credit card (UCI 350) and phone (UCI 563) customers that the models had not learned from. The plan and the
pass marks were committed before the test was run. They are at the top of `tools/measure_say_it.py`.

| Measure | Needed | True reason known | Boosted models, against 10 times the past cases |
| --- | --- | --- | --- |
| “Say it” was right | 95% | 97.3% (398 of 409) | 99.4% (170 of 171) |
| Lowest end of the 95% interval | 92% | 95.2% | 96.8% |
| Worst single model | 90% | 94.4% | 98.6% |
| Top SHAP reason with no check | Below “Say it” | 94.7% | 95.5% |
| “Say it” was given | 25% of cases | 64% of 641 | 76% of 224 |

With models that flag only when two details are both bad, “Say it” named one of the two in 88 of 120 cases. This had
no pass mark, and it is a known limit.

## On Windows 11 x64, Python 3.12.10

These were run on 2.0.0rc23. The only later change to the library shows a saved page in a notebook.

| Check | Result |
| --- | --- |
| Full suite, run in parts | 482 passed |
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

- Python 3.15 and later have not been run.
- The notebooks were run with Colab's versions, not on Colab itself.
- `tools/verify_windows.py` has not been run for this version. Its steps were
  run separately.
- “Say it” was not measured for words, for networks, or for models with many more details than 7.
