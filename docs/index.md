# Welcome to OpenAssure AI’s documentation

**OpenAssure AI** is an open-source Python library that shows why a model made a decision, and whether you can stand behind that reason. With it you can:

- See what moved a score, with SHAP, Exact Shapley, LIME or Integrated Gradients.
- Check whether the main reason stays the same when you ask again.
- Compare two methods.
- Find what would flip the decision.
- Get a plain answer to “Can I give this reason?”
- Share the result as a page that needs no code to read.

It describes how the model behaves. It does not prove what causes something in the real world, that a decision is fair, or that it is legal.

Start with the [installation guide](installation.md) and the [Quick Start](quick_start.md).
These pages cover OpenAssure AI {{ version }}. See the [changelog](https://github.com/novtialtd/openAssure-ai/blob/main/CHANGELOG.md) for what's changed.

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
