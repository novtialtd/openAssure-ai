# OpenAssure AI

Open-source assurance for AI models. See why a model made a decision, test whether
the explanation holds up, and watch for changes over time.

This is a release candidate (2.0.0rc21). It gives evidence about model behaviour. It does
not prove cause and effect, certify fairness or guarantee legal compliance.

![Studio explaining one prediction from a synthetic fraud model](https://raw.githubusercontent.com/novtialtd/openAssure-ai/main/docs/images/studio.png)

## Try it in your browser

These notebooks run on Google Colab, so there is nothing to install on your computer. You need a Google account.

| Notebook | What it shows |
|---|---|
| [Quick start](https://colab.research.google.com/github/novtialtd/openAssure-ai/blob/main/notebooks/quickstart.ipynb) | Train a small model, explain one prediction, test the explanation and see the report |
| [Lending decision](https://colab.research.google.com/github/novtialtd/openAssure-ai/blob/main/notebooks/lending.ipynb) | Why a loan was declined, whether the explanation holds up, and what would change the result |
| [Four views of one decision](https://colab.research.google.com/github/novtialtd/openAssure-ai/blob/main/notebooks/views.ipynb) | Choose a question, a method (SHAP, exact Shapley or LIME) and a plot, then share a page that needs no code to read |

The files are in [`notebooks/`](https://github.com/novtialtd/openAssure-ai/tree/main/notebooks) if you use Jupyter.

## Try Studio

Studio is a browser workspace that runs on your own computer, for one person. You need
Python 3.11 or later and Git.

```bash
git clone https://github.com/novtialtd/openAssure-ai.git
cd openAssure-ai
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or
`source .venv/bin/activate` on Linux and macOS. Then:

```bash
python -m pip install ".[studio]"
python examples/studio.py
```

Open http://127.0.0.1:8000/studio and paste the access token printed in the terminal.
The models and data are synthetic. See the [Studio guide](https://github.com/novtialtd/openAssure-ai/blob/main/docs/studio.md) to use your own models.

## Use the library

```bash
python -m pip install "openassureai[shap]"
```

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from openassureai import SklearnAdapter, narrative, shap_explain

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X = X.iloc[:, :6]
model = RandomForestClassifier(random_state=0).fit(X, y)

explanation = shap_explain(SklearnAdapter(model), X, X.iloc[[100]], target=1)[0]
print(narrative(explanation))
```

To see one decision from four sides, with plots to choose from, use `explore`:

```python
from openassureai import explore

case = explore(model, X, X.iloc[[100]], target=1, limit=0.5)
case.why()              # What moved the score: SHAP, exact Shapley or LIME
case.shaky_reasons()    # Does the main reason hold up when asked again?
case.second_opinion()   # Does another method agree?
case.tipping_points()   # What would flip the decision?
case.check_claim()      # Can you give this reason, and stand behind it?
case.report("report.html")
```

To see what the model relies on across many cases, use `explore_all`. See [the guide](https://github.com/novtialtd/openAssure-ai/blob/main/docs/views.md#the-whole-model).

For text, use `explore_text`. It highlights the words that moved the answer and finds the ones that flip it.

In a notebook, each view appears when it is the last line of a cell. See
[Four views of one decision](https://github.com/novtialtd/openAssure-ai/blob/main/docs/views.md).

For a full walk-through, from training a loan model to a finished report, see the
[lending example](https://github.com/novtialtd/openAssure-ai/blob/main/docs/lending.md).

Other extras are `torch`, `studio`, `evidence` and `all`, plus `captum`, which `all` leaves out.

## What is included

| Area | What it does | Guide |
|---|---|---|
| Explain | Shapley, SHAP, LIME, interactions and global sensitivity | [Architecture](https://github.com/novtialtd/openAssure-ai/blob/main/docs/architecture.md) |
| Four views | Why, Shaky Reasons, Second Opinion and Tipping Points for one decision, each with a choice of plots. `check_claim` says whether you can give a reason | [Four views](https://github.com/novtialtd/openAssure-ai/blob/main/docs/views.md) |
| What-if | Alternative inputs that change the result, within limits you set | [Counterfactuals](https://github.com/novtialtd/openAssure-ai/blob/main/docs/optimization.md) |
| More model types | Regression, forecasting, text, images and graphs | [Regression](https://github.com/novtialtd/openAssure-ai/blob/main/docs/regression_forecasting.md), [structured data](https://github.com/novtialtd/openAssure-ai/blob/main/docs/structured_modalities.md) |
| Test | Faithfulness, stability, reproducibility and method benchmarks | [Assurance](https://github.com/novtialtd/openAssure-ai/blob/main/docs/assurance.md), [benchmarks](https://github.com/novtialtd/openAssure-ai/blob/main/docs/assurance_benchmarking.md) |
| Monitor | Compare explanations across versions and time on one machine | [Monitoring](https://github.com/novtialtd/openAssure-ai/blob/main/docs/monitoring.md) |
| Report | HTML and JSON reports, with fraud and insurance wording | [Reports](https://github.com/novtialtd/openAssure-ai/blob/main/docs/reports.md), [domains](https://github.com/novtialtd/openAssure-ai/blob/main/docs/domains.md) |
| Check evidence | Verify release evidence signed by OpenAssure Enterprise | [Evidence](https://github.com/novtialtd/openAssure-ai/blob/main/docs/evidence.md) |

## Models it works with

| Your model | Wrap it with | Python | Studio |
|---|---|---|---|
| Table classifier, scikit-learn style (`predict_proba` or `decision_function`) | `SklearnAdapter` | Yes | Yes |
| XGBoost, through `XGBClassifier` or `XGBRegressor` | `SklearnAdapter`, `RegressionAdapter` | Yes | Yes |
| LightGBM, through `LGBMClassifier` or `LGBMRegressor` (see known limits below) | `SklearnAdapter`, `RegressionAdapter` | Yes | Yes |
| Table classifier in PyTorch | `TorchAdapter`; `explore`, with Integrated Gradients through the `captum` extra | Yes | Yes |
| Table regression, scikit-learn style or PyTorch | `RegressionAdapter`, `TorchRegressionAdapter` | Yes | Yes |
| Forecast built on past values | `ForecastAdapter` | Yes | No |
| Text classifier | `explore_text`, `explain_text`, `TorchTextAdapter` | Yes | No |
| Image classifier | `explain_image`, `grad_cam`, `TorchVisionAdapter` | Yes | No |
| Hugging Face text classifier (tested: BERT, DistilBERT, RoBERTa) | `explore_text`, `explain_text`, `TorchTextAdapter` | Yes | No |
| Hugging Face image classifier (tested: ViT, ResNet) | `explain_image`, `TorchVisionAdapter`; `grad_cam` for ResNet | Yes | No |
| Graph model | `explain_graph`, `TorchGraphAdapter` | Yes | No |

Tables can hold numbers, words and missing values, if your model accepts them. PyTorch
table models take numbers only, unless you give `explore` or `TorchTableAdapter` an `encode` step.

## Known limits

- LIME does not accept missing numbers. Use SHAP or the exact method.
- Models can have up to 100 columns. The exact method handles up to 8 in Studio and 12 in Python. Larger models use SHAP, which samples and so gives close estimates.
- Pair interactions need the exact method.
- XGBoost's and LightGBM's lower-level `Booster` objects are not supported. Use their scikit-learn style classes.
- LightGBM up to 4.7.0, the latest at the time of writing, has a vulnerability with no fix yet ([CVE-2026-92786](https://nvd.nist.gov/vuln/detail/CVE-2026-92786)): a crafted model file can corrupt memory. Only load LightGBM model files you trust. This package does not install LightGBM.
- Other Hugging Face model types have not been tested. You load the model and tokenizer yourself; this package downloads nothing.
- CatBoost has not been tested.
- It does not explain answers from chat models such as GPT or Claude.
- Date columns must be turned into numbers or words first.
- It is a release candidate and has not been tested on macOS or Python 3.14 and later.

## OpenAssure Enterprise

A separate commercial package, not yet released, adds accounts and roles, independent
approvals, release gates, signed evidence, scheduled reviews, alerts and PostgreSQL.
This package works on its own and never requires it.

## Origin and licence

The library draws on ideas from FraudSenseXAI and is a separate implementation. It was
previously developed as OpenXAI Kit and is not related to the OpenXAI research project.

Copyright NOVTIA LTD. [MIT](https://github.com/novtialtd/openAssure-ai/blob/main/LICENSE), with a bundled part of LIME under [BSD-2-Clause](https://github.com/novtialtd/openAssure-ai/blob/main/LICENSE-LIME.txt).
See [validation](https://github.com/novtialtd/openAssure-ai/blob/main/VALIDATION.md), [contributing](https://github.com/novtialtd/openAssure-ai/blob/main/CONTRIBUTING.md) and [security](https://github.com/novtialtd/openAssure-ai/blob/main/SECURITY.md).
