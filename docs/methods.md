# Methods

A method works out how much each detail moved the score. Name it with `method`:

```{run}
case.why(method="lime", plot="bars")
```

If you name none, you get Integrated Gradients for a PyTorch network when Captum is installed, and SHAP for everything else.

## SHAP

`method="shap"`. The usual choice for tables. It estimates each reason by trying many orders of the details. Takes up to 100 columns. Needs the `shap` extra.

## Exact Shapley

`method="exact"`. Tries every combination of details, so nothing is estimated. For models with up to 12 columns.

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
