# Installation Guide

## Install with pip

You need Python 3.11 or later.

```bash
python -m pip install "openassureai[shap]"
```

Check the installed version with `python -m pip show openassureai`. Then try importing the package in Python.

```{run}
:quiet:
import openassureai
```

The [Quick Start](quick_start.md) shows how to explain a decision and save a report.

## Upgrade to 2.0.3

Version 2.0.3 updates the [guides, notebooks and package checks](https://github.com/novtialtd/openAssure-ai/blob/main/CHANGELOG.md#203).
It keeps the same public API as 2.0.2. To install 2.0.3 with SHAP, run the following command.

```bash
python -m pip install --upgrade "openassureai[shap]==2.0.3"
```

Restart any running notebook kernel to use the new version.

## Install from source

To try the development version on `main`, use Git and a fresh Python environment.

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
See the [validation record](https://github.com/novtialtd/openAssure-ai/blob/main/VALIDATION.md) for the latest checks.
