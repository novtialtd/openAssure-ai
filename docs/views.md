# Four views of one decision

`explore` sets up one case. You then choose what to ask about it, which method works out the
answer, and which plot shows it. To try it, run the
[notebook on Google Colab](https://colab.research.google.com/github/novtialtd/openAssure-ai/blob/main/notebooks/views.ipynb).

```python
from openassureai import explore

case = explore(model, past_cases, applicant, target="missed", limit=0.30,
               outcome="missed payments", noun="applicant", above="Declined", below="Approved")
case.why()
```

`model` is a fitted classifier, `past_cases` a table to compare with, and `applicant` one row.
`limit` is the chance at which the decision changes. The settings on the second line only change
the wording.

![The four views of one made-up loan application, in a report](images/views.png)

## Choose a view, a method and a plot

| View | Question | Plots |
|---|---|---|
| `case.why()` | What moved the score? | `steps`, `bars`, `tug` |
| `case.shaky_reasons()` | Does the main reason stay the same when we ask again? | `steps`, `dots`, `ranges` |
| `case.second_opinion()` | Does another method give the same reasons? | `sides`, `agreement` |
| `case.tipping_points()` | What would flip the decision? (counterfactuals) | `map`, `line`, `before_after`, `combined` |

Name the plot you want and you see only that one: `case.why(method="lime", plot="bars")`. If you name no plot,
each view has buttons for its plots, and `why` also has buttons for its methods. The numbers behind any view are in `.data`, and
`.export_html("view.html")` saves it.

| Method | Name in code | Works with |
|---|---|---|
| SHAP | `shap` | Any table classifier. The usual choice. Needs the `shap` extra. |
| Exact Shapley | `exact` | Up to 12 columns. Tries every combination, so nothing is estimated. |
| LIME | `lime` | Cases with no missing numbers. Its fit is always shown, because its reasons can be rough. |
| Integrated Gradients | `integrated_gradients` | PyTorch networks. Worked out by Captum. Needs the `captum` extra. |

## Read the results

Plots of one decision or one text show the value on each mark: `+27` raised the chance by 27 percentage points, and
`−8` lowered it by 8. Point at a mark, tap it, or move to it with the Tab key, and it says what it means in words.

**Why** starts from the average of the past cases and ends at this case. Each detail raises or lowers
the chance by some percentage points. LIME's reasons do not add up to the score, so it has no `steps` plot.

**Shaky Reasons** asks seven times: once as it is, three times with the numbers changed by about 5%, and
three times with other past cases. It says *Steady* only if the main reason is the same every time. In
our tests on public datasets, steady main reasons almost always stayed the same in further checks. Those
tests used at least 800 past cases; with fewer, the groups of past cases overlap and the check is weaker.
Steady is about the model, not the world. In 1,440 made-up cases where the true main reason was known, steady
reasons matched it 87% of the time and shaky ones 64%. A model that has learned the wrong thing can give a steady wrong reason.
Steady does not mean the decision is fair or correct.

The `steps` plot goes from the average to this case, one detail at a time. The solid part of each step was there in all
seven tries. The faded part was not. A step with no solid part pushed the other way in at least one try. LIME has no `steps` plot, as in Why.

If the decision itself changes in any of the tries, the answer is *Too close to call*. That is not a shaky reason: the
case sits so near the limit that a person should review it before anyone gives a reason. `view.result` is `"steady"`,
`"shaky"` or `"too_close"`. Without a limit, the same check is made against the average.

**Second Opinion** compares two methods. Agreement is support, not proof: both could be misled by the same model.

**Tipping Points** changes one number at a time, within the range seen in past cases. Name the details
that can really change: `case.tipping_points("loan_amount", "debt_payments")`. It does not check whether a
change is realistic. For rules about what may change, use
[`optimize_counterfactuals`](optimization.md).

## Check a reason before you give it

```python
case.check_claim()                  # the main reason
case.check_claim("loan_amount")     # a reason someone else gave
```

This checks one sentence, such as "Declined mainly because of Monthly income", and gives a verdict in `view.verdict`:

| Verdict | In code | When |
|---|---|---|
| Say it | `say` | The reason came first on its own in all seven tries, and swapping it out moved the score away from the decision more than any other swap. |
| Say it with care | `care` | Only one of those two is true. Give another reason as well. |
| Do not say it | `do_not_say` | Neither is true, or the details taken together pushed the other way. |
| Too close to call | `too_close` | The decision itself changed in at least one try. |

For tabular cases, a tie for first leaves `case.main_reason` and the default
`case.check_claim().reason` as `None`. The report names the tied details together.
You can still check each one by name. A tie in any try prevents a steady result.
If the decision changes, *Too close to call* takes priority. The overview counts
initial ties separately, with zero wins credited to any one detail.

Both the attribution check and the swap check compare each value with the maximum
using relative tolerance `1e-9` and absolute tolerance `1e-12` before display rounding.

To take a detail away, its value is swapped for the one in each of up to 200 past cases, and the scores are averaged.
When details go together, such as income and savings, some of those swaps are unlikely in real life.

**How often "Say it" is right has not been tested yet**, and the page says so. A verdict describes the model, not whether
the decision is fair or correct. It needs a `limit`. `.export_html("claim.html")` saves the page.

## Share it

```python
case.report("report.html", change=("loan_amount", "debt_payments"))
```

This writes one page with no code on it. It needs no internet connection, and the plot buttons work in any
current browser. It contains this case's values, so treat it like the data it came from.

## PyTorch networks

```bash
python -m pip install "openassureai[captum,shap]"
```

The `captum` extra adds Integrated Gradients. Without it, networks are explained with SHAP. It is separate
because Captum also installs Pillow, which has a security problem with no fix yet (CVE-2026-137940): a crafted
image can crash a program. OpenAssure does not open images with Pillow.

```python
case = explore(network, past_cases, applicant, target="missed", limit=0.30, encode=encode)
```

`encode` turns a table into the network's inputs, such as scaled numbers and a 0 or 1 for each word. It
must treat each row on its own, using averages saved from training. Leave it out if the columns are the
inputs. Use `output="probabilities"` if the network already returns probabilities; otherwise
they are worked out from its raw scores. For more than two results, name them in order with `classes=`.

Integrated Gradients needs each input to come from one column. If it cannot add up to the score, it
says so instead of giving an answer.

## Text

`explore_text` explains one text by hiding its words.

```python
from openassureai import explore_text

case = explore_text(model, "It is hard to find anything bad about this hotel.", tokenizer=tokenizer,
                    classes=["negative", "positive"], target="negative")
case.why()
```

![A report on one made-up review that a real model misreads](images/text.png)

`model` is a Hugging Face classifier with its fast tokenizer. A scikit-learn pipeline whose
`predict_proba` takes a list of texts works too, without `tokenizer`. `classes` names the answers in
the model's order. Leave `target` out to explain the model's own answer.

| View | Question | Plots |
|---|---|---|
| `case.why()` | Which words moved the answer? | `words`, `bars` |
| `case.shaky_reasons()` | Can you name one word as the main reason? | `dots`, `ranges` |
| `case.second_opinion()` | Does another method point to the same words? | `sides`, `agreement` |
| `case.tipping_points()` | Which words, when hidden, flip the answer? | `one_word`, `fewest` |

- **Methods:** exact Shapley for up to 10 words and SHAP for up to 100. Networks also get Integrated Gradients through the `captum` extra, which gives the second opinion.
- **Hidden words** are replaced by the network's own blank, or left out for other models. This can leave a sentence nobody would write.
- **Fewest words** is certain for up to 10 words. For longer texts, the page says when there may be a smaller set.
- **Time:** a longer text can take about a minute without a graphics card.
- Words must be separated by spaces, so Chinese and Japanese texts need their words split first.
- A report shows the whole text. Check that you may share it.

### Can you trust one word?

Shaky Reasons asks seven times: once as it is, then with other words taken out and, for networks, with other
ways of hiding words. It says *Steady* only if the same word comes first every time and the next word pushes at
least 15% less.

We fixed that rule, then tested it on 800 texts from four public datasets it had not seen, using simple models whose
true main word can be worked out. Steady words were right 98.4% of the time (439 of 446), against 82.4% if you always
trust the first word. It called 56% of texts steady.

On one network, DistilBERT, with 75 short reviews, all 47 steady words matched a fuller calculation. So for networks it is
offered for texts of 5 to 10 words only. For other models it needs at least 5 words, and was tested up to 40. All the texts were in English.

## The whole model

`explore_all` explains many cases and shows what the model relies on.

```python
from openassureai import explore_all

overview = explore_all(model, past_cases, applicants, target="missed", limit=0.30, actual=what_happened,
                       outcome="missed payments", noun="applicant", above="Declined", below="Approved")
overview.relies_on()
overview.main_reasons()
overview.report("overview.html")
```

| View | Question | Plots |
|---|---|---|
| `overview.relies_on()` | Which details matter most? | `bars`, `every_case` |
| `overview.main_reasons()` | What were people declined for, and which of those reasons hold up? | one |

- **Main reasons** shows the main reason for each case at or above the limit. Each one goes through Shaky Reasons,
  and gets the same answer as `explore` gives for that case alone. Shaky reasons and decisions that are too close to
  call are counted apart, because they need different things: more than one reason, or a person's review. Use `decision="below"` for the other cases.
  If another reason is close behind the most common one, the page says so.
- **The order** is checked by splitting the cases at random into two halves. The page says how many places match.
- **Permutation importance** appears when you pass `actual`, what really happened to each case. It asks what the
  model needs to be right, so its order can differ from SHAP's. Details too close to put in order are named.
  Details that go together, such as income and savings, can hide each other's importance.
- **Time:** up to 200 cases are explained, picked at random. That can take several minutes, and it says so first.
  A lower `max_cases` is faster; 20 is the smallest.

An overview describes the model, not the world. A detail that matters here is not proven to cause anything.

## Limits

- Tables and texts, for models that pick one answer: not regression or images yet.
- Exact Shapley is left out when it would take more than about 20 seconds. `method="exact"` waits for it.
- Tipping Points changes numbers, not words.
