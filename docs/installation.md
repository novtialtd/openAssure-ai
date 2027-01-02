# Installation Guide

## Install with pip

You need Python 3.11 or later.

```bash
pip install "openassureai[shap]"
```

To check that it worked, run this in Python:

```{run}
:quiet:
import openassureai
```

The latest documentation follows the repository's `main` branch. PyPI release 2.0.1 predates the report, stability and classifier fixes described in the [changelog](https://github.com/novtialtd/openAssure-ai/blob/main/CHANGELOG.md). To try the current source, use Git and a fresh Python environment.

```bash
python -m pip install "openassureai[shap] @ git+https://github.com/novtialtd/openAssure-ai.git@main"
```

## Extras

The part in square brackets adds what one feature needs. Add more than one with commas, as in `openassureai[shap,studio]`.

| Extra | What it adds |
|---|---|
| `shap` | SHAP explanations. The usual choice. |
| `torch` | PyTorch models. |
| `captum` | Integrated Gradients for PyTorch models. It installs Pillow, which has a security problem with no fix yet (CVE-2026-137940), so `all` leaves it out. OpenAssure does not open images with Pillow. |
| `studio` | Studio, a workspace in your browser. |
| `evidence` | Checks of signed release evidence. |
| `all` | Everything above except `captum`. |

LIME and Exact Shapley need no extra.

## Google Colab

Run this in the first cell:

```text
%pip install -q "openassureai[shap]"
```

## Tested systems

The full test suite runs on Python 3.11 to 3.14 on Linux and 3.12 and 3.14 on Windows and macOS.
The macOS Python 3.14 check was restored after 2.0.1. Its earlier result came from 2.0.0rc23.
See the [validation record](https://github.com/novtialtd/openAssure-ai/blob/main/VALIDATION.md) for the latest checks.
