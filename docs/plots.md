# Plots

Name the plot you want with `plot`, and you see only that one. The examples use the applicant from the [Quick Start](quick_start.md). Point at any mark, or tap it, to read what it means.

To run them yourself, open the [notebook on Google Colab](https://colab.research.google.com/github/novtialtd/openAssure-ai/blob/main/notebooks/methods_and_plots.ipynb).

On these plots, `+27` means the detail raised the chance by 27 percentage points, and `−8` means it lowered it by 8.

## Why this decision?

What moved the score. To use another method, add its name, as in `method="lime"`.

### Steps

Shows the whole story, from the average to this case.

```{run}
case.why(plot="steps")
```

### Ranked bars

Shows the strongest reasons at a glance.

```{run}
:brief:
case.why(plot="bars")
```

### Tug of war

Shows what raised the chance against what lowered it.

```{run}
:brief:
case.why(plot="tug")
```

## Does the reason hold up?

Asks 7 times whether the main reason stays the same. This view is called Shaky Reasons.

### Steps that hold up

Shows how much of each reason held up in every try.

```{run}
case.shaky_reasons(plot="steps")
```

### Dots

Answers yes or no: did the same reason win every time?

```{run}
:brief:
case.shaky_reasons(plot="dots")
```

### Ranges

Shows how far each reason moved between tries.

```{run}
:brief:
case.shaky_reasons(plot="ranges")
```

## Does another method agree?

Compares two methods. Name any two you like. If they agree, that is support, not proof: the same model could mislead both.

### Side by side

Compares them reason by reason.

```{run}
case.second_opinion("shap", "lime", plot="sides")
```

### Agreement

Compares the order they put the reasons in.

```{run}
:brief:
case.second_opinion("shap", "lime", plot="agreement")
```

## What would flip it?

These are counterfactuals: the changes that would give the other decision. Name the details that can really change. They must be numbers. This view is called Tipping Points.

### Map

Shows where the decision flips when two details change.

```{run}
case.tipping_points("loan_amount", "other_debts", plot="map")
```

### Line

Follows the chance as one detail changes.

```{run}
:brief:
case.tipping_points("loan_amount", "other_debts", plot="line")
```

### Before and after

Shows the smallest single change that flips it.

```{run}
:brief:
case.tipping_points("loan_amount", "other_debts", plot="before_after")
```

### Combined changes

Shares the change between two details.

```{run}
:brief:
case.tipping_points("loan_amount", "other_debts", plot="combined")
```

To set rules for what may change, see [Search for alternatives](optimization.md).

## Get the numbers behind a plot

```{run}
view = case.why(plot="bars")
view.data.round(3)
```

To save the plot as a page:

```{run}
:quiet:
view.export_html("why.html")
```
