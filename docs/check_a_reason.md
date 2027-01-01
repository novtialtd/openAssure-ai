# Check a Reason

A method always gives a main reason, even when that reason would change if you asked again. `check_claim` tests one sentence, such as “Declined mainly because of Other debts”, before you give it to anyone.

## What it checks

1. **Does the reason come first, on its own, every time?** It asks 7 times: once as it is, 3 times with the numbers changed by about 5%, and 3 times with other past cases.
2. **Does the score move most when that detail is taken away?** The detail's value is swapped for the one in each of up to 200 past cases, and the scores are averaged.

3. **Does it count on its own?** Both that detail and each other one are taken away together. If 40% or more of the reason's effect was there only because of one other detail, the two are named together.

It needs the `limit`, because a reason only makes sense for a decision.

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

We set the pass marks before each test. The tests used real credit card and phone customers, text messages and reviews that the models had not learned from.

| Test | “Say it” given | “Say it” was right | Top reason, with no check |
|---|---|---|---|
| Tables, the true main reason is known | 378 of 579 | **96.8%** | 93.6% |
| Tables, ordinary boosted models | 149 of 200 | **100%** | 94.5% |
| PyTorch networks, the true main reason is known | 154 of 196 | **96.1%** | 95.4% |
| PyTorch networks, ordinary | 142 of 199 | **97.9%** | 95.0% |
| Texts, the true main word is known | 313 of 480 | **100%** | 92.5% |

- **Two marks were missed, by a little.** The first test included six models, and on one of them “Say it” was right 88.2% of the time, where we wanted 90%. For networks with a known reason, the lowest likely rate was 91.8%, where we wanted 92%.
- **Every mistake was on a customer below the limit**, who was not flagged. All 324 “Say it” answers for flagged customers were right. Below the limit, 478 of 499 were.
- For ordinary models there is no exact truth. They were compared with a calculation on 10 times as many past cases, which shows that the reason stays the same. It does not prove that the reason is true.
- The networks were explained with SHAP. With Integrated Gradients, “Say it” was right 96.4% and 100% of the time.
- Text has no “Say it”. We measured how often a **Steady** main word was the true one, with word-count models and texts of 5 to 20 words. Language models were not part of this test.

An earlier test on other customers gave similar results for tables: 97.3% and 99.4%. To repeat them, run `tools/measure_say_it.py`.

### Two details that only count together

Some models flag a customer only when two details are both bad. Then neither is the reason on its own. We built six such models. In 165 cases the answer was “Say it with care” and named both. In the other 82 it was “Too close to call”. It was never “Say it”.

## What it cannot tell you

- **Whether the model is right.** A model that has learned the wrong thing can give a steady wrong reason.
- **Whether the decision is fair, correct or legal.**
- **What to do about details that go together**, such as income and savings. Some of the swaps in the second check are then unlikely in real life.
