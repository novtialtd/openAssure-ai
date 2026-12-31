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

Register your fitted model, then start it. This uses the model from the [Quick Start](quick_start.md):

```python
from openassureai import SklearnAdapter
from openassureai.binding import TabularBinding
from openassureai.studio import serve_studio

binding = TabularBinding("loan-model", "v1", SklearnAdapter(model),
                         past.sample(200, random_state=0), targets=["missed"])
serve_studio([binding])
```

Open http://127.0.0.1:8000/studio and paste the access token printed in the terminal.

![Studio explaining one prediction from a made-up fraud model](images/studio.png)

In Studio you can explain cases, compare versions, look for changes that give another result, rank the details and compare groups. [Set up Studio](studio.md) covers words, missing values, saved work and safety.
