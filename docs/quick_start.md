# Quick Start

This page trains a small loan model on made-up applicants and explains one decision. Follow the [installation guide](installation.md) for the SHAP extra, then run each part in the same notebook.

The first two code blocks set up the loan examples used throughout the guides.
You can also copy both blocks from [loan.py](https://github.com/novtialtd/openAssure-ai/blob/main/docs/_examples/loan.py).

## Train a model

```{run}
:part: data
```

## Choose a decision to explain

Give the model, the past cases to compare with, and one row to explain. This applicant was declined.

```{run}
:part: case
```

- `target` is the answer whose chance you want to explain.
- `limit` is the chance at which the decision changes.
- The last line only changes the wording.

## See the reasons

```{run}
case.why(plot="bars")
```

Point at a bar, or tap it, and it explains itself. For the other plots, see [Plots](plots.md).

## Check the reason before you give it

```{run}
:verdict: too_close
case.check_claim()
```

This case gives **Too close to call**. One of the trials crosses the decision threshold. A person should review the case before giving a reason. [Check a Reason](check_a_reason.md) shows all four possible verdicts.

## Share it

This writes one page that needs no code to read.

```{run}
:quiet:
case.report("report.html")
```

To review several decisions in a browser, [launch Studio from a terminal](reports_and_studio.md#open-studio).
