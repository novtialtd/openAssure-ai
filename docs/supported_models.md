# Supported Models

| Your model | Start with | Studio |
|---|---|---|
| [scikit-learn classifier](#scikit-learn) | `explore` | Yes |
| [XGBoost classifier](#xgboost) | `explore` | Yes |
| [LightGBM classifier](#lightgbm) | `explore` | Yes |
| [PyTorch classifier for tables](#pytorch) | `explore` | Yes |
| [Model that predicts a number](#regression) | `RegressionAdapter` | Yes |
| [Forecast from past values](#forecasts) | `ForecastAdapter` | No |
| [Text classifier](#text) | `explore_text` | No |
| [Image classifier](#images) | `explain_image` | No |
| [Graph model](#graphs) | `explain_graph` | No |

Tables can have up to 100 columns, with numbers, words and missing values, if your model accepts them. Turn dates into numbers or words first.

Not tested: CatBoost, and other Hugging Face model types than those named below. Chat models such as ChatGPT or Claude are not supported.

The examples below use the applicants from the [Quick Start](quick_start.md).

## scikit-learn

Use a fitted classifier or pipeline with `predict_proba`, as in the [Quick Start](quick_start.md). If the decision threshold represents a probability, use a model whose probabilities you have checked or calibrated.

When only `decision_function` is available, OpenAssure applies a sigmoid to a binary score or softmax to one score per class. The resulting scores are uncalibrated. For multiclass `SVC` and `NuSVC`, OpenAssure requests one-vs-rest scores even when the model is configured for one-vs-one comparisons. Other classifiers that return pairwise margins need an adapter that provides class probabilities.

## XGBoost

Use `XGBClassifier`. The lower-level `Booster` is not supported. XGBoost needs its answers as 0 and 1.

```{run}
:needs: xgboost
from xgboost import XGBClassifier

boosted = XGBClassifier(n_estimators=80, max_depth=4).fit(past, happened == "missed")
case = explore(boosted, past, new.iloc[[22]], target=1, limit=0.30, outcome="missed payments")
case.why(plot="bars")
```

## LightGBM

Use `LGBMClassifier`. The lower-level `Booster` is not supported.

```{warning}
LightGBM up to 4.7.0 has a security problem with no fix yet ([CVE-2026-92786](https://nvd.nist.gov/vuln/detail/CVE-2026-92786)): a crafted model file can corrupt memory. Only load LightGBM model files you trust. OpenAssure does not install LightGBM.
```

```{run}
:needs: lightgbm
from lightgbm import LGBMClassifier

light = LGBMClassifier(n_estimators=80, max_depth=4, verbose=-1).fit(past, happened)
case = explore(light, past, new.iloc[[22]], target="missed", limit=0.30, outcome="missed payments")
case.why(plot="bars")
```

## PyTorch

`encode` turns a table into the network's inputs, such as scaled numbers. It must treat each row on its own, using averages saved from training.

```{run}
:needs: torch
import torch

average, spread = past.mean(), past.std()

def encode(table):
    return ((table - average) / spread).to_numpy("float32")

torch.manual_seed(0)
network = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.ReLU(), torch.nn.Linear(16, 2))
inputs, answers = torch.tensor(encode(past)), torch.tensor(happened == "missed").long()
optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
for _ in range(200):
    optimizer.zero_grad()
    torch.nn.functional.cross_entropy(network(inputs), answers).backward()
    optimizer.step()

case = explore(network, past, new.iloc[[22]], target="missed", limit=0.30, encode=encode,
               classes=["repaid", "missed"], outcome="missed payments")
case.why(plot="bars")
```

- `classes` names the network's answers, in order.
- Use `output="probabilities"` if the network already returns probabilities. Otherwise they are worked out from its raw scores.
- Leave out `encode` if the columns are the inputs.

The `captum` extra adds [Integrated Gradients](methods.md#integrated-gradients). Without it, networks are explained with SHAP.

## Regression

For a model that predicts a number. The reasons are in the same unit as the prediction. The views in [Plots](plots.md) are for classifiers only.

```{run}
from sklearn.ensemble import HistGradientBoostingRegressor
from openassureai import RegressionAdapter, shap_regression

details = past.drop(columns="loan_amount")
loan_size = HistGradientBoostingRegressor(random_state=0).fit(details, past.loan_amount)
result = shap_regression(RegressionAdapter(loan_size), details, new[details.columns].iloc[[22]])[0]
moved = pd.DataFrame(result.values.items(), columns=["detail", "moved the loan amount by"])
moved.sort_values("moved the loan amount by", key=abs, ascending=False).round()
```

For up to 10 columns, `explain_regression` gives exact values instead of estimates. More in [Regression and forecasts](regression_forecasting.md).

## Forecasts

`ForecastAdapter` explains a model that predicts one or more steps ahead from past values. See [Regression and forecasts](regression_forecasting.md).

## Text

See [Explain a Text](explain_text.md). It takes scikit-learn pipelines and Hugging Face classifiers.

## Images

`explain_image` covers one patch at a time and measures how the score changes. For PyTorch models with convolution layers, `grad_cam` draws a heat map. Tested with the Hugging Face models ViT and ResNet. See [Text, images and graphs](structured_modalities.md).

## Graphs

`explain_graph` hides one node's values or removes one link at a time. See [Text, images and graphs](structured_modalities.md).
