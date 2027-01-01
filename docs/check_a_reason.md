# Check a Reason

A method always gives a main reason, even when that reason would change if you asked again. `check_claim` tests one sentence, such as “Declined mainly because of Other debts”, before you give it to anyone.

## What it checks

1. **Does the reason come first, on its own, every time?** It asks 7 times: once as it is, 3 times with the numbers changed by about 5%, and 3 times with other past cases.
2. **Does the score move most when that detail is taken away?** The detail's value is swapped for the one in each of up to 200 past cases, and the scores are averaged.

It needs the `limit`, because a reason only makes sense for a decision.

## The four answers

| Answer | In code | When |
|---|---|---|
| Say it | `say` | Both are true, with no ties. |
| Say it with care | `care` | Only one is true. Give another reason as well. |
| Do not say it | `do_not_say` | Neither is true, or the details taken together pushed the other way. |
| Too close to call | `too_close` | The decision itself changed in at least one try. |

### Say it

These examples use the model from the [Quick Start](quick_start.md).

```{run}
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
applicant(131).check_claim()
```

### Do not say it

Name a detail to check a reason that someone else gave. This is the applicant from the Quick Start:

```{run}
case.check_claim("loan_amount")
```

### Too close to call

This applicant is just over the limit. A person should review the case before anyone gives a reason.

```{run}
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

- In 1,440 made-up cases where the true main reason was known, steady reasons matched it 87% of the time, and shaky ones 64%.
- On public datasets, steady reasons almost always stayed the same when checked further. Those tests used at least 800 past cases. With fewer, the check is weaker.

### How often “Say it” is right

We set the pass marks before we ran this test. It used real credit card and phone customers that the models had not learned from.

| Test | Cases | “Say it” given | “Say it” was right | Top SHAP reason, with no check |
|---|---|---|---|---|
| The true main reason is known | 641 | 409 (64%) | **97.3%** | 94.7% |
| Ordinary boosted models, compared with a calculation on 10 times as many past cases | 224 | 171 (76%) | **99.4%** | 95.5% |

- In the first test, the real rate is likely to be between 95.2% and 98.5%. In the second, between 96.8% and 99.9%.
- All 12 mistakes were on customers below the limit, who were not flagged. All 267 “Say it” answers for flagged customers were right.
- In the first test, each model added up separate effects, so that the true main reason could be worked out. The second test shows that the reason stays the same with far more data. It does not prove that the reason is true.

To repeat it, run `tools/measure_say_it.py`.

**A known limit: two details that only count together.** We also built models that flag a customer only when two details are both bad. In 88 of 120 such cases, the answer was “Say it” for one of the two. The other 32 were “Too close to call”. If your model may work this way, look at the [Map](plots.md#map) of both details before you give one reason.

## What it cannot tell you

- **Whether the model is right.** A model that has learned the wrong thing can give a steady wrong reason.
- **Whether the decision is fair, correct or legal.**
- **What to do about details that go together**, such as income and savings. Some of the swaps in the second check are then unlikely in real life.
