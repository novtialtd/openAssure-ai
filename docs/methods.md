# Methods

A method works out how much each detail moved the score. To create `case`, run the first two Quick Start cells
to [train the model](quick_start.md#train-a-model) and [choose a decision](quick_start.md#choose-a-decision-to-explain).
Then choose a method with `method`.

```{run}
case.why(method="lime", plot="bars")
```

The default for a PyTorch network with Captum installed is Integrated Gradients. Otherwise, the default is SHAP when available. Without SHAP, Exact Shapley handles up to 12 columns.

## SHAP

`method="shap"`. The usual choice for tables. It estimates each reason by trying many orders of the details. Takes up to 100 columns. Needs the `shap` extra.

## Exact Shapley

`method="exact"`. Tries every combination of up to 12 details. The result is exact for the selected background. When more than 200 past cases are available, the library draws a repeatable sample of 200.

If you name no method, it is left out when it would take more than about 20 seconds. Naming it waits for it.

## LIME

`method="lime"`. Explains a simpler copy of the model. Its fit is always shown, because the copy can be rough. It cannot use missing numbers.

## Integrated Gradients

`method="integrated_gradients"`. For PyTorch networks. Worked out by Captum. Needs the `captum` extra.

Each of the network's inputs must come from one column. If the reasons cannot add up to the score, it says so instead of giving an answer.

## Which plots work with each method

| Method | Why | Shaky Reasons |
|---|---|---|
| SHAP | `steps` `bars` `tug` | `steps` `dots` `ranges` |
| Exact Shapley | `steps` `bars` `tug` | `steps` `dots` `ranges` |
| LIME | `bars` `tug` | `dots` `ranges` |
| Integrated Gradients | `steps` `bars` `tug` | `steps` `dots` `ranges` |

LIME has no `steps` plot, because its reasons do not add up to the score.
