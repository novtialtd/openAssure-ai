# Validation

## Checks for 2.0.3

The [release workflow](https://github.com/novtialtd/openAssure-ai/actions/workflows/release.yml) builds the source distribution and wheel, installs the wheel in a fresh environment and exercises Studio with warnings treated as errors. The [macOS workflow](https://github.com/novtialtd/openAssure-ai/actions/workflows/macos.yml) runs separately on `main`.

The explanation algorithms and benchmark protocol are unchanged from 2.0.2. The measurement tables below describe the original runs and their limitations. They are not a new sample for 2.0.3.

## Checks for 2.0.2

The checks below cover the [implementation merged for 2.0.2](https://github.com/novtialtd/openAssure-ai/commit/c320ad9507bba1049991ad055e1b08378903c0bd). The [Release workflow](https://github.com/novtialtd/openAssure-ai/actions/workflows/release.yml) repeats the CI checks on the tagged package before publishing to PyPI.

The local run used Windows 11 x64 and Python 3.12.10. The release inventory passed all 497 tests with warnings treated as errors. The separate Captum and LightGBM suites passed 12 and 5 tests respectively. The total is 514.

The [GitHub test matrix](https://github.com/novtialtd/openAssure-ai/actions/runs/53308265029) passed on Python 3.11–3.14 on Linux and 3.12 and 3.14 on Windows. The [macOS jobs](https://github.com/novtialtd/openAssure-ai/actions/runs/53308265031) passed on Python 3.12 and 3.14. The required-packages job passed 400 tests and skipped 37 optional tests. The Colab dependency job passed 425, skipped 14 and ran all five notebooks. It used Colab's package versions on GitHub. The built wheel passed a fresh-install check outside the repository.

The documentation built with warnings treated as errors. It now checks the expected verdict for each worked example. The Studio browser checks passed in headless Edge at 1440, 820 and 390 pixels, including the decisions list, saved report, words, missing values and large models. The tutorial report also fit 900 and 390 pixels.

The PyTorch assurance benchmark produced 21 evidence sections. Its deliberately wrong rankings failed their example rules as expected. Individual deletion advantages were negative for one of the three Iris rows and for the synthetic regression and forecast examples.

## Explanation benchmarks

### What changed

The [2.0.1 measurement script](https://github.com/novtialtd/openAssure-ai/blob/43711a9e449b3c5cb6512aa1cf58726d12179d4e/tools/measure_say_it.py#L271-L278) passed 2,000 rows to an explainer capped at 200. We withdraw the earlier tenfold-reference interpretation for the boosted and ordinary network results. The known-answer tests calculate each feature's effect directly and use a different reference.

The benchmark now combines exact Shapley contributions from batches of at most 200 rows, weighted by each batch's actual size. This works because the contribution is a weighted sum of differences between mean scores. The script checks the total and records the two row counts in each relevant CSV record. The stability trials also changed. They now select the closest observed value to each numeric perturbation.

The development half was used to select the 40% shared-effect threshold. The rerun uses the second half again. This is a repeat on existing data. It cannot establish performance on a new population.

### How to read the results

The [plan](tools/measure_say_it.py) sets targets of 95% correct or agreeing verdicts, a 95% Wilson lower bound of at least 92%, at least 90% for the weakest model, better performance than always taking the leading reason and coverage of at least 25%. Coverage is the fraction of cases that received “Say it” or, for text, “Steady”. The unchecked rate uses all eligible cases. The intervals are descriptive because cases share fitted models and reference data.

Known-answer models add feature effects on the log-odds scale. Ordinary boosted models and networks are compared with exact Shapley on 2,000 past cases. That comparison measures agreement. Text uses the leading word from a word-count model, with short English inputs only.

### Full run on 2 January 2027

The [eight-part run](https://github.com/novtialtd/openAssure-ai/actions/runs/53306453482/job/165088939183) used the [original setting of 120 cases per side](https://github.com/novtialtd/openAssure-ai/blob/a01328a720e8b6acf4affedc0d489f4aef53968f/tools/measure.sh). It ran on Ubuntu with Python 3.12.16, NumPy 2.6.0, pandas 3.1.2, scikit-learn 1.10.0, SHAP 0.55.0, PyTorch 2.16.0+cpu and Captum 0.9.0. Every prespecified target passed on this run.

| Model and check | Verdicts / evaluated | Matched / verdicts | Matched | 95% interval | Weakest model | Unchecked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tables, known reason | 922 / 1,156 | 898 / 922 | 97.4% | 96.2–98.2% | 93.5% | 93.7% |
| Boosted, reference agreement | 295 / 399 | 295 / 295 | 100% | 98.7–100% | 100% | 97.5% |
| Networks, known reason, SHAP | 321 / 394 | 311 / 321 | 96.9% | 94.4–98.3% | 96.8% | 94.2% |
| Networks, reference agreement, SHAP | 270 / 398 | 269 / 270 | 99.6% | 97.9–99.9% | 98.7% | 96.2% |
| Networks, known reason, Integrated Gradients | 319 / 394 | 306 / 319 | 95.9% | 93.2–97.6% | 92.9% | 92.1% |
| Networks, reference agreement, Integrated Gradients | 257 / 398 | 254 / 257 | 98.8% | 96.6–99.6% | 98.4% | 93.2% |
| Text, steady word | 638 / 960 | 637 / 638 | 99.8% | 99.1–100% | 98.3% | 92.9% |

Every one of the 1,195 comparisons against exact Shapley used 200 explanation rows and 2,000 reference rows. The two network methods evaluated the same customers.

Six more models required two details together. Across 494 flagged cases, zero received “Say it” for a single detail (target at most 10%). All 450 “Say it with care” verdicts named both details (target at least 90%). The remaining 44 cases received “Too close to call”.

### Local cross-check

Before the full run, we used the script's default of 60 cases per side per model on Windows. This overlapping sample is a check on reproducibility. Its results are kept separate from the eight-part run.

| Model and check | Verdicts / evaluated | Matched / verdicts | Matched | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Tables, known reason | 488 / 616 | 475 / 488 | 97.3% | 95.5–98.4% |
| Boosted, reference agreement | 157 / 219 | 157 / 157 | 100% | 97.6–100% |
| Networks, known reason, SHAP | 174 / 214 | 168 / 174 | 96.6% | 92.7–98.4% |
| Networks, reference agreement, SHAP | 142 / 218 | 142 / 142 | 100% | 97.4–100% |
| Networks, known reason, Integrated Gradients | 171 / 214 | 164 / 171 | 95.9% | **91.8**–98.0% |
| Networks, reference agreement, Integrated Gradients | 137 / 218 | 136 / 137 | 99.3% | 96.0–99.9% |
| Text, steady word | 320 / 480 | 319 / 320 | 99.7% | 98.3–99.9% |

The known-answer Integrated Gradients lower bound missed 92%. The other local targets passed. Of 280 two-detail cases, none received “Say it” and all 252 “Say it with care” verdicts named both details. All 655 comparisons that used an exact reference recorded 200 explanation rows and 2,000 reference rows.

To repeat the local check, substitute `--cases 60` in both measurement commands below. We used NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, SHAP 0.54.1, PyTorch 2.16.0+cpu and Captum 0.9.0.

### Repeat the measurements

The [Explanation benchmarks workflow](.github/workflows/measure.yml) runs the second half in eight parts and combines every part before reporting. Its summary uses `--require-pass` to fail the job if a target is missed. Use **Run workflow** on GitHub, or run the commands below from a clean Python 3.12 environment with the repository checked out. The data folder caches public UCI datasets 350, 563, 228 and 331.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[shap]"
python tools/measure_say_it.py --data verification-output/data --half second --cases 120 --tests 123456 --out verification-output/shap.csv
python tools/measure_say_it.py --require-pass --summary verification-output/shap.csv
python -m pip install -e ".[captum]"
python tools/measure_say_it.py --data verification-output/data --half second --cases 120 --tests 45 --out verification-output/ig.csv
python tools/measure_say_it.py --require-pass --summary verification-output/ig.csv
```

Run the SHAP measurements before adding Captum, which changes the default network method. The scripts use fixed seeds. Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1 to match the workflow. Each arm requests up to the given number of cases per side and model. The two-detail models use flagged cases only. For text, each model gets up to twice the requested number.

## Repeat the software checks

Use a fresh environment for the release inventory. See [Contributing](CONTRIBUTING.md) for platform setup and the separate optional test jobs.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[all,dev,integrations,docs]"
python -m pytest -q -W error --require-full --verify-inventory
python -W error examples/assurance_benchmark.py --torch
python -m sphinx -W --keep-going -b html docs site
python -m build
```

## Historical release checks

The [2.0.1 test record](https://github.com/novtialtd/openAssure-ai/blob/43711a9e449b3c5cb6512aa1cf58726d12179d4e/VALIDATION.md) describes the earlier platform matrix, notebooks, dependencies and known limits. Its macOS Python 3.14 result came from 2.0.0rc23.
