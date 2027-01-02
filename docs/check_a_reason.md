# Check a Reason

`check_claim` tests a statement about one decision, such as “Declined mainly because of Other debts”. A detail can rank first even when another detail is essential to its effect.

## What it checks

1. **Does the reason come first, on its own, every time?** It checks the original case, three trials with nearby numeric values and three trials with different samples of past cases.
2. **Does the score move most when that detail is taken away?** The detail's value is swapped for the one in each of up to 200 past cases, and the scores are averaged.
3. **Does it count on its own?** Both that detail and each other one are taken away together. If 40% or more of the reason's effect was there only because of one other detail, the two are named together.

Set `limit` to the threshold used for the decision. If a trial changes the decision, the answer is “Too close to call”. If the score moved away from the decision compared with the average, the answer is “Do not say it”.

For each numeric trial the library draws a relative change with a standard deviation of 5% and uses the nearest value seen in that column or the original case. A term of 48 months can stay at 48. Words and missing values stay fixed. Trials can repeat, and a combination of individually valid values can still be unrealistic. With 800 or more past cases, the four groups of 200 past cases are disjoint. Smaller backgrounds can produce overlapping groups.

## The four answers

| Answer | In code | When |
|---|---|---|
| Say it | `say` | All three are true, with no ties. |
| Say it with care | `care` | Only one of the first two is true, or the reason does not count on its own. Give another reason as well. |
| Do not say it | `do_not_say` | Neither of the first two is true, or the details taken together pushed the other way. |
| Too close to call | `too_close` | The decision itself changed in at least one try. |

### Say it

These examples use the model from the [Quick Start](quick_start.md).

```{run}
:verdict: say
def applicant(row):
    return explore(model, past, new.iloc[[row]], target="missed", limit=0.30,
                   outcome="missed payments", noun="applicant", above="Declined", below="Approved")

view = applicant(5).check_claim()
view
```

The answer is also in `view.verdict`:

```{run}
view.verdict
```

### Say it with care

Another applicant:

```{run}
:verdict: care
applicant(131).check_claim()
```

### Do not say it

For the same applicant, check whether the loan amount is the main reason. The model gives other details more weight.

```{run}
:verdict: do_not_say
applicant(131).check_claim("loan_amount")
```

### Too close to call

This applicant is just over the limit. A person should review the case before anyone gives a reason.

```{run}
:verdict: too_close
applicant(974).check_claim()
```

## When reasons tie

If two details matter equally, neither is the main reason. The page then names them together, and `view.reason` is `None`. You can still check each one by name.

## Steady and shaky reasons

`case.shaky_reasons()` shows the first check on its own, with [three plots](plots.md#does-the-reason-hold-up). Its answer is in `view.result`:

| Answer | In code | Meaning |
|---|---|---|
| Steady | `steady` | The same reason came first in all 7 tries. |
| Shaky | `shaky` | Another reason came first, or tied for first, at least once. Give more than one reason. |
| Too close to call | `too_close` | The decision itself changed in at least one try. |

## What our tests found

### How often “Say it” is right

The tests use credit card and phone customers held out from training. For models that add up the effects of individual details, we know which detail contributed most. For ordinary boosted models and neural networks, the test measures agreement with a larger calculation.

The usual explanation uses 200 past cases. The reference now uses all 2,000 past cases in ten batches. The earlier benchmark passed in 2,000 but the explainer sampled only 200. Its agreement percentages cannot establish agreement with a tenfold reference.

See the [validation record](https://github.com/novtialtd/openAssure-ai/blob/main/VALIDATION.md) for the test plan, results and limitations.

### Text classifiers

The text check asks whether the same word stays in first place. Its outcome is **Steady** or **Shaky**. The benchmark uses word-count models and texts of 5 to 20 words. It does not measure the full decision check or language models.

### Two details that only count together

Some models flag a customer only when two details are both bad. In that case, the test checks how often “Say it” names a detail alone and whether “Say it with care” names both.

## What it cannot tell you

- **Whether the model is right.** A model that has learned the wrong thing can give a steady wrong reason.
- **Whether the decision is fair, correct or legal.**
- **What to do about details that go together**, such as income and savings. Some of the swaps in the second check are then unlikely in real life.
