# OpenAssure AI

OpenAssure AI is an open-source Python library for explaining model decisions. It checks whether the main reason stays the same across repeated explanations, how much it moves the score, and whether it depends on another feature.

[Quick Start](https://openassure-ai.readthedocs.io/en/latest/quick_start.html) · [Documentation](https://openassure-ai.readthedocs.io/) · [Validation](https://github.com/novtialtd/openAssure-ai/blob/main/VALIDATION.md) · [Contributing](https://github.com/novtialtd/openAssure-ai/blob/main/CONTRIBUTING.md) · [Roadmap](https://github.com/novtialtd/openAssure-ai/blob/main/ROADMAP.md)

![Studio showing why a made-up applicant was declined, and that income must not be given as the only reason](https://raw.githubusercontent.com/novtialtd/openAssure-ai/main/docs/images/studio.png)

## Install

You need Python 3.11 or later.

```bash
python -m pip install "openassureai[shap]"
```

The [installation guide](https://openassure-ai.readthedocs.io/en/latest/installation.html) covers upgrades, optional features and installing from source.

## Use it

Give it your fitted classifier, a table of past cases, and one row to explain.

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
- A “Say it” verdict can still be wrong. Some tests use a known answer. Others measure agreement with a second calculation. [See what each test measures](https://openassure-ai.readthedocs.io/en/latest/check_a_reason.html#what-our-tests-found).
- It does not explain chat models such as ChatGPT or Claude.
- CatBoost has not been tested.
- LightGBM up to 4.7.0 has a security problem with no fix yet ([CVE-2026-92786](https://nvd.nist.gov/vuln/detail/CVE-2026-92786)). Only load LightGBM model files you trust. OpenAssure does not install LightGBM.

## Contributing

New here? [Choose a first issue](https://github.com/novtialtd/openAssure-ai/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22)
or try the Quick Start and tell us where you got stuck. The [contributor guide](https://github.com/novtialtd/openAssure-ai/blob/main/CONTRIBUTING.md)
walks you through setup, your first test and a pull request. Please follow the
[code of conduct](https://github.com/novtialtd/openAssure-ai/blob/main/CODE_OF_CONDUCT.md).

Use made-up data to [report a bug](https://github.com/novtialtd/openAssure-ai/issues/new?template=bug_report.md)
or [suggest a feature](https://github.com/novtialtd/openAssure-ai/issues/new?template=feature_request.md).
For suspected vulnerabilities, follow the [private reporting instructions](https://github.com/novtialtd/openAssure-ai/blob/main/SECURITY.md).

## About

OpenAssure AI is maintained by NOVTIA LTD. The Python library and local, single-user Studio are open source.
You can use both on your own computer without an OpenAssure account.

OpenAssure Enterprise is a separate commercial package for teams. It has not yet been released.
The open-source library and Studio work independently of it.

OpenAssure AI was previously developed as OpenXAI Kit and draws on ideas from FraudSenseXAI. It is not related to the OpenXAI research project.

Copyright NOVTIA LTD. [MIT licence](https://github.com/novtialtd/openAssure-ai/blob/main/LICENSE), with a bundled part of LIME under [BSD-2-Clause](https://github.com/novtialtd/openAssure-ai/blob/main/LICENSE-LIME.txt).
