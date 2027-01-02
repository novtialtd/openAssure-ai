# Search for alternatives

`case.tipping_points()` changes one or two numbers. `optimize_counterfactuals` searches across many details at once, within rules you set.

## Set the rules

Run the [first two Quick Start cells](quick_start.md#train-a-model) to train the loan model and create the applicants.

```{run}
from openassureai import DomainConstraints, SklearnAdapter, optimize_counterfactuals

rules = DomainConstraints(
    bounds={"loan_amount": (1000, 30000), "other_debts": (0, 5000)},
    categorical={"months_to_repay": [12, 24, 36, 48, 60]},
    immutable={"monthly_income", "late_payments", "years_in_job"},
    costs={"other_debts": 2},
)
```

- `bounds` sets the lowest and highest value.
- `categorical` lists the values allowed.
- `immutable` names what must not change.
- `costs` makes a change count for more, so the search avoids it. It is your preference, not money.
- `integer`, `derive` and `validators` cover whole numbers, columns worked out from others, and rules across columns.

## Search

```{run}
found = optimize_counterfactuals(SklearnAdapter(model), new.iloc[[22]], "missed", rules,
                                 direction="decrease", threshold=0.30, seed=42)
pd.DataFrame([{**option.values, "chance": option.target_score} for option in found.alternatives]).round(2)
```

`direction` can be `"flip"`, `"increase"` or `"decrease"`. Every alternative obeys the rules and was scored by the model.

## Limits

- It tries changes at random, so it may miss the best one. The same `seed` gives the same result.
- It is for classifiers with tables.
- An alternative is a result from the model, not advice or a promise of approval.
