# Validation

## Checks on this revision

The local run used Windows 11 x64 and Python 3.12.10. The release inventory passed all 497 tests with warnings treated as errors. The separate Captum and LightGBM suites passed 12 and 5 tests respectively. The total is 514.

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

### Repeat the measurements

The [Explanation benchmarks workflow](.github/workflows/measure.yml) runs the second half in eight parts and combines every part before reporting. Use **Run workflow** on GitHub, or run the commands below from a clean Python 3.12 environment with the repository checked out. The data folder caches public UCI datasets 350, 563, 228 and 331.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[shap]"
python tools/measure_say_it.py --data verification-output/data --half second --cases 120 --tests 123456 --out verification-output/shap.csv
python tools/measure_say_it.py --summary verification-output/shap.csv
python -m pip install -e ".[captum]"
python tools/measure_say_it.py --data verification-output/data --half second --cases 120 --tests 45 --out verification-output/ig.csv
python tools/measure_say_it.py --summary verification-output/ig.csv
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

The [2.0.1 test record](https://github.com/novtialtd/openAssure-ai/blob/43711a9e449b3c5cb6512aa1cf58726d12179d4e/VALIDATION.md) describes the earlier platform matrix, notebooks, dependencies and known limits. Its macOS Python 3.14 result came from 2.0.0rc23. The macOS workflow now requests both 3.12 and 3.14.
