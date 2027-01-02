# Reports and Studio

## Write a report

Run the [first two Quick Start cells](quick_start.md#train-a-model) to create `case`. Then
`case.report` writes one page that needs no code to read. It works without an internet connection. In a notebook, the page also opens below the cell.

```{run}
:quiet:
case.report("report.html", change=("loan_amount", "other_debts"))
```

With a decision limit, the opening gives the same verdict and advice as `case.check_claim()`.
The default report also shows the checks behind that verdict. A reason can rank first
every time and still need a second reason alongside it.

`change` names the details that can really change. By default the report skips Tipping Points
when there is no varying numeric input, and skips the second opinion when only one method
is available. Asking for an unavailable view explicitly raises an error.

Choose the sections by name. This shorter report keeps the verdict in the opening.

```{run}
:quiet:
case.report("short.html", ["why", "shaky_reasons"], title="Why this loan was declined")
```

Add `"check_claim"` to that list to include the evidence behind the verdict.

The report includes plots like these.

![The report on one made-up loan application](images/report.png)

The page contains this case's values, so treat it like the data it came from.

A [text](explain_text.md) and an [overview of a whole model](whole_model.md) have a `report` too.

## Open Studio

Studio is a workspace in your browser. It runs on your own computer, for one person.
Launch it from a local terminal. A Jupyter notebook already runs an event loop, which
can prevent `serve_studio` from starting.

### Try the lending demo

From the root of a [repository checkout](https://github.com/novtialtd/openAssure-ai), run the
[lending example](lending.md#see-it-in-studio) with its own made-up applicants.

```bash
python -m pip install -e ".[studio,shap]"
python examples/lending.py --studio
```

Leave the terminal open while you use Studio. Press **Ctrl+C** there to stop it before starting another session.

### Use the Quick Start applicants

If you installed from PyPI, add Studio with `python -m pip install "openassureai[studio,shap]"`.
Copy the first two code blocks from the [Quick Start](quick_start.md#train-a-model) into
a file named `review_loans.py`. They define `model`, `past` and `new`. Add this code at the end of the same file.

```python
from openassureai import explore_all
from openassureai.studio import serve_studio

decisions = explore_all(model, past, new, target="missed", limit=0.30, outcome="missed payments",
                        noun="applicant", above="Declined", below="Approved", name="loan model")
serve_studio(decisions=decisions, change=("loan_amount", "other_debts"))
```

Run `python review_loans.py` in the terminal from the folder where you saved the file.
`change` names the details that can really change, for the part on what would flip the decision.

Studio opens in your browser. If it does not, open the link printed in the terminal.

![The list of decisions in Studio, for made-up applicants](images/studio-list.png)

1. **Decisions** shows first the cases that need a person to look, because the decision or its main reason does not hold up. The others are folded below. You can open any case without waiting for the checks.
2. **Find an applicant** looks through everyone in `new`, not only the cases in the list.
3. **Open** one to see the decision and whether you can give the reason. Four questions below it open the plots.

   ![One decision in Studio](images/studio.png)

4. **Check someone new** asks for the details of a person who is not in the list, then shows the same page.
5. **Save a report** saves the page as one file. It holds that person's details, so treat it like the data it came from.

**More tools** holds the pages for looking at the whole model. [Set up Studio](studio.md) covers them, with words, missing values, saved work and safety.
