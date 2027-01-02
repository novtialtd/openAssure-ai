# Welcome to OpenAssure AI’s documentation

**OpenAssure AI** is a Python library that shows why a model made a decision and whether you can stand behind that reason. With it you can:

- See what moved a score, with SHAP, Exact Shapley, LIME or Integrated Gradients.
- Check whether the main reason stays the same when you ask again.
- Compare two methods.
- Find what would flip the decision.
- Get a plain answer to “Can I give this reason?”
- Share the result as a page that needs no code to read.

It describes how the model behaves. It does not prove what causes something in the real world, that a decision is fair, or that it is legal.

OpenAssure AI and Studio are open source under the MIT licence. Both run locally and require no commercial subscription or account.

Start with the [installation guide](installation.md) and the [Quick Start](quick_start.md).
These pages cover OpenAssure AI {{ version }}. See the [changelog](https://github.com/novtialtd/openAssure-ai/blob/main/CHANGELOG.md) for what's changed.

Want to help? [Find a first issue](https://github.com/novtialtd/openAssure-ai/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22)
or explore the [roadmap](https://github.com/novtialtd/openAssure-ai/blob/main/ROADMAP.md).
The [contributor guide](contributing.md) takes you from setup to your first pull request.

```{toctree}
:maxdepth: 1
:caption: Contents

Installation Guide <installation>
Quick Start <quick_start>
Methods <methods>
Plots <plots>
Check a Reason <check_a_reason>
Supported Models <supported_models>
Explain a Text <explain_text>
Explain the Whole Model <whole_model>
Reports and Studio <reports_and_studio>
Python API <python_api>
Advanced Topics <advanced>
FAQ <faq>
Contributing <contributing>
```
