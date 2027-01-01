# OpenAssure AI

An open-source Python library that shows why a model made a decision, and whether you can stand behind that reason.

SHAP and LIME give you reasons. OpenAssure uses them too, then checks whether the main reason holds up before you give it to anyone.

![Studio showing why a made-up applicant was declined, and that income must not be given as the only reason](https://raw.githubusercontent.com/novtialtd/openAssure-ai/main/docs/images/studio.png)

## Install

You need Python 3.11 or later.

```bash
pip install "openassureai[shap]"
```

## Use it

Give it your fitted classifier, a table of past cases, and one row to explain:

```python
from openassureai import explore

case = explore(model, past_cases, applicant, target="missed", limit=0.30,
               outcome="missed payments", noun="applicant", above="Declined", below="Approved")

case.why(plot="bars")            # What moved the score?
case.check_claim()               # Can you give this reason, and stand behind it?
case.report("report.html")       # A page that needs no code to read
```

`limit` is the chance at which the decision changes. The [Quick Start](https://openassure-ai.readthedocs.io/en/latest/quick_start.html) has a full example you can copy.

## What you can ask

| Question | In code | Plots |
|---|---|---|
| What moved the score? | `case.why()` | `steps` `bars` `tug` |
| Does the main reason hold up when we ask again? | `case.shaky_reasons()` | `steps` `dots` `ranges` |
| Does another method agree? | `case.second_opinion()` | `sides` `agreement` |
| What would flip the decision? | `case.tipping_points()` | `map` `line` `before_after` `combined` |
| Can I give this reason? | `case.check_claim()` | |

- **Name a plot and you see only that plot.** Each mark shows its value and explains itself when you point at it.
- **Choose the method:** SHAP, Exact Shapley, LIME, or Integrated Gradients for PyTorch.
- **Explain a text** with `explore_text`, or **a whole model** with `explore_all`.
- **Use Studio**, shown above, to see which decisions need a person to look. It opens in your browser and runs on your own computer.

## Try it online

These notebooks use real public data and run on Google Colab. You need a Google account.

- [Start here](https://colab.research.google.com/github/novtialtd/openAssure-ai/blob/main/notebooks/quickstart.ipynb): why is this phone customer likely to leave?
- [Explain a credit decision](https://colab.research.google.com/github/novtialtd/openAssure-ai/blob/main/notebooks/lending.ipynb): test a reason before you give it to a customer
- [Check a whole model](https://colab.research.google.com/github/novtialtd/openAssure-ai/blob/main/notebooks/whole_model.ipynb): who is likely to be back in hospital, and why
- [Explain a text](https://colab.research.google.com/github/novtialtd/openAssure-ai/blob/main/notebooks/text.ipynb): why was this message blocked as spam?
- [Methods and plots](https://colab.research.google.com/github/novtialtd/openAssure-ai/blob/main/notebooks/views.ipynb): each one, to look up

## Documentation

Read it at [openassure-ai.readthedocs.io](https://openassure-ai.readthedocs.io).

| Page | What it covers |
|---|---|
| [Installation Guide](https://openassure-ai.readthedocs.io/en/latest/installation.html) | Extras for PyTorch, Studio and more |
| [Methods](https://openassure-ai.readthedocs.io/en/latest/methods.html) and [Plots](https://openassure-ai.readthedocs.io/en/latest/plots.html) | Each one, and how to choose it |
| [Check a Reason](https://openassure-ai.readthedocs.io/en/latest/check_a_reason.html) | The four answers, and what our tests found |
| [Supported Models](https://openassure-ai.readthedocs.io/en/latest/supported_models.html) | scikit-learn, XGBoost, LightGBM, PyTorch, Hugging Face, regression, forecasts, images and graphs |
| [Reports and Studio](https://openassure-ai.readthedocs.io/en/latest/reports_and_studio.html) | Share a result, or work without code |
| [Advanced Topics](https://openassure-ai.readthedocs.io/en/latest/advanced.html) | Alternatives within your rules, measurements, audits and changes over time |

## What it does not do

- It describes how the model behaves. It does not prove what causes something in the real world, that a decision is fair, or that it is legal.
- “Say it” is not always right. On real customers and models whose true main reason was known, it was right 97% of the time. [See the results](https://openassure-ai.readthedocs.io/en/latest/check_a_reason.html#what-our-tests-found).
- It can name one main reason when a decision needed two details together.
- It does not explain chat models such as ChatGPT or Claude.
- CatBoost has not been tested.
- LightGBM up to 4.7.0 has a security problem with no fix yet ([CVE-2026-92786](https://nvd.nist.gov/vuln/detail/CVE-2026-92786)). Only load LightGBM model files you trust. OpenAssure does not install LightGBM.

## About

OpenAssure Enterprise, a separate commercial package that is not yet released, adds accounts, approvals and signed evidence for teams. This library works on its own and never needs it.

It was previously developed as OpenXAI Kit and draws on ideas from FraudSenseXAI. It is not related to the OpenXAI research project.

Copyright NOVTIA LTD. [MIT licence](https://github.com/novtialtd/openAssure-ai/blob/main/LICENSE), with a bundled part of LIME under [BSD-2-Clause](https://github.com/novtialtd/openAssure-ai/blob/main/LICENSE-LIME.txt). See [what was tested](https://github.com/novtialtd/openAssure-ai/blob/main/VALIDATION.md), [how to contribute](https://github.com/novtialtd/openAssure-ai/blob/main/CONTRIBUTING.md) and [how to report a security problem](https://github.com/novtialtd/openAssure-ai/blob/main/SECURITY.md).
