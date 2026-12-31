# Quick Start

This page trains a small loan model on made-up applicants and explains one decision. You can copy each part into a notebook.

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
case.check_claim()
```

The answer is one of four: **Say it**, **Say it with care**, **Do not say it** or **Too close to call**. [Check a Reason](check_a_reason.md) shows an example of each.

## Share it

This writes one page that needs no code to read.

```{run}
:quiet:
case.report("report.html")
```
