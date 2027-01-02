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

The benchmark used credit card and phone customers held out from training. “Say it” is given only in some cases. For example, the first row shows that the check endorsed a single reason in 922 of 1,156 cases. Of those 922 reasons, 898 matched the known answer.

| Model and method | “Say it” given | Matched | Rate |
|---|---:|---:|---:|
| Tables, known reason | 922 of 1,156 | 898 of 922 | 97.4% |
| Networks, known reason, SHAP | 321 of 394 | 311 of 321 | 96.9% |
| Networks, known reason, Integrated Gradients | 319 of 394 | 306 of 319 | 95.9% |

For ordinary models the true reason is unknown. Here the test asks whether a larger calculation gives the same answer.

| Model and method | “Say it” given | Agreed with reference | Rate |
|---|---:|---:|---:|
| Boosted tables | 295 of 399 | 295 of 295 | 100% |
| Networks, SHAP | 270 of 398 | 269 of 270 | 99.6% |
| Networks, Integrated Gradients | 257 of 398 | 254 of 257 | 98.8% |

The usual explanation uses 200 past cases. The reference now includes all 2,000 past cases in ten batches. The earlier benchmark supplied 2,000 rows but the explainer used only 200. The table above replaces those earlier agreement figures.

The full run met the planned targets. For networks with known reasons, the Integrated Gradients result had a 95% interval of 93.2% to 97.6%. A smaller local run had the same rounded match rate but a lower bound of 91.8%, below the 92% target. The [validation record](https://github.com/novtialtd/openAssure-ai/blob/main/VALIDATION.md) gives the sample sizes, intervals, unchecked rates and commands for both runs.

### Text classifiers

The text API checks whether the leading word is **Steady**. The word stayed in first place in 638 of 960 evaluations and matched the known leading word in 637 of those 638 (99.8%). This test used word-count models and English texts of 5 to 20 words. Language models and the tabular “Say it” verdict are outside this test.

### Two details that only count together

Six models flagged a customer only when two details were both bad. Across 494 cases, the answer was “Say it with care” in 450 and “Too close to call” in 44. Every “Say it with care” answer named both details. None gave “Say it” for one alone.

## What it cannot tell you

- **Whether the model is right.** A model that has learned the wrong thing can give a steady wrong reason.
- **Whether the decision is fair, correct or legal.**
- **What to do about details that go together**, such as income and savings. Some of the swaps in the second check are then unlikely in real life.
