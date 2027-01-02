# Explain the Whole Model

`explore_all` explains many cases and shows what the model relies on.

## Set it up

Start with the first two Quick Start cells in the same notebook.
[Train a model](quick_start.md#train-a-model) to get `model` and the past applicants in `past`.
Then [choose a decision](quick_start.md#choose-a-decision-to-explain) to generate the new applicants
in `new` and their outcomes in `new_happened`.

Give `explore_all` at least 20 cases to explain. `actual` is what really happened to each one. It is only needed for [permutation importance](#permutation-importance).

```{run}
:quiet:
from openassureai import explore_all

overview = explore_all(model, past, new, target="missed", limit=0.30, actual=new_happened, max_cases=40,
                       outcome="missed payments", noun="applicant", above="Declined", below="Approved")
```

`max_cases` cases are picked at random and explained. The usual number is 200, which can take several minutes. It prints how long to expect. The smallest is 20.

## Which details matter most?

```{run}
overview.relies_on(plot="bars")
```

To see every case as a dot:

```{run}
:brief:
overview.relies_on(plot="every_case")
```

## What were people declined for?

```{run}
overview.main_reasons()
```

Each main reason is asked for 7 times, as in [Check a Reason](check_a_reason.md#steady-and-shaky-reasons). For the approved cases, use `overview.main_reasons(decision="below")`.

## Permutation importance

This asks what the model needs to be right, so its order can differ from SHAP's.

```{run}
overview.relies_on(method="permutation")
```

Details that go together, such as income and savings, can hide each other's importance.

## Share it

```{run}
:quiet:
overview.report("overview.html")
```

An overview describes the model, not the world. A detail that matters here is not proven to cause anything.
