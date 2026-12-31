# Reports and Studio

## Write a report

`case.report` writes one page that needs no code to read. It works without an internet connection.

```{run}
:quiet:
case.report("report.html", change=("loan_amount", "other_debts"))
```

`change` names the details that can really change, for the part on what would flip the decision. To choose what goes in, name the views:

```{run}
:quiet:
case.report("short.html", ["why", "shaky_reasons"], title="Why this loan was declined")
```

It starts like this:

![The report on one made-up loan application](images/views.png)

The page contains this case's values, so treat it like the data it came from.

A [text](explain_text.md) and an [overview of a whole model](whole_model.md) have a `report` too.

## Open Studio

Studio is a workspace in your browser. It runs on your own computer, for one person.

```bash
pip install "openassureai[studio,shap]"
```

Give it the cases to list. This uses the model and the new applicants from the [Quick Start](quick_start.md):

```python
from openassureai import explore_all
from openassureai.studio import serve_studio

decisions = explore_all(model, past, new, target="missed", limit=0.30, outcome="missed payments",
                        noun="applicant", above="Declined", below="Approved", name="loan model")
serve_studio(decisions=decisions, change=("loan_amount", "other_debts"))
```

`change` names the details that can really change, for the part on what would flip the decision.

Open http://127.0.0.1:8000/studio and paste the access token printed in the terminal.

1. **Decisions** lists the cases, grouped by whether you can give the main reason. Those nearest the limit are checked first, and you can open any of them without waiting.
2. **Open** one to see the decision and whether you can give the reason. Four questions below it open the plots.
3. **Check someone new** asks for the details of a person who is not in the list, then shows the same page.
4. **Save a report** saves the page as one file. It holds that person's details, so treat it like the data it came from.

**More tools** holds the pages for looking at the whole model. [Set up Studio](studio.md) covers them, with words, missing values, saved work and safety.
