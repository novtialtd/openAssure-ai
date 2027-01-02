# Set up Studio

Studio runs on your computer for one user. [Open Studio](reports_and_studio.md#open-studio)
shows how to launch it from a local terminal and review a list of decisions. This page covers the settings.

## The list of decisions

`serve_studio(decisions=...)` takes the result of `explore_all`, which needs a `limit`. It lists up to 200 cases, or
as many as `max_cases` says, up to 500. Checking each one can take a few seconds, so the
verdicts fill in while you work. The checks start again each time Studio starts.

Without `decisions`, Studio opens on **More tools**.

## More tools

These pages compare versions, rank details over many cases, measure how well an explanation follows the model and
compare groups. With `decisions` alone, they use the same model. You can also register models with your own settings.

In [review_loans.py](reports_and_studio.md#use-the-quick-start-applicants), keep the line that creates
`decisions` and replace the final `serve_studio(...)` call with the following code. This registers
the loan model for **More tools** and saves work in a local file.

```python
from openassureai.binding import TabularBinding

background_rows = past.sample(200, random_state=0)
registered = TabularBinding(
    "credit-risk", "v1", decisions.adapter, background_rows, targets=["missed"],
)
serve_studio([registered], decisions=decisions, change=("loan_amount", "other_debts"),
             studio_path="studio.sqlite")
```

Run `python review_loans.py` again from the terminal. `background_rows` is a DataFrame of
1 to 200 past cases, and all of them are used. Pick them at random from a larger table
because the first rows of a sorted table would skew every explanation. Models with up to 8
columns use the exact method. Larger ones, up to 100 columns, use SHAP, which needs
the `shap` extra. To choose yourself, pass `methods`, for example
`methods=("shap", "lime")`. LIME is for classifiers only. Pass `constraints` to enable
**What if?**, which is listed when a model is not the one in the list of decisions. Studio never loads uploaded model files.

## Words and missing values

This applies to registered models. Columns can hold words, such as a job title. The model then accepts the words found in
`background_rows`. Add others with `categories={"job": ["pilot"]}`. A pandas `category`
column brings its own full list. A word that is not registered is refused.

A column accepts a missing value if `background_rows` has one there, or if you name it in
`allow_missing=["income"]`. Do this only if your model handles missing values. In the API,
send `null`.

In the form, a word column is a drop-down and an empty number box means "Not known". In the
CSV box, leave a cell empty for a missing value and put quotes around a word that contains
a comma.

## Example inputs

**Fill with typical values** enters the middle number, or the most common word, from
`background_rows`. On pages that take a table, **Fill with made-up rows** makes up numbers in
the usual range of each column. A number column with up to 10 different values uses only those.
No background row is copied, but anyone who can open Studio can see these summaries, and one
may equal a real person's value. The button is hidden when `background_rows` has fewer than 10 rows.

## Saved work

Without `studio_path`, the library is switched off. With it, saved cases and datasets go into
that SQLite file, including input values and notes. The file is not encrypted. Keep it in a
private folder. It holds up to 100 records of up to 512 KiB each.

## Safety

`serve_studio` listens on 127.0.0.1 only and creates a new token at each start by default.
There is one token and no accounts. Keep the link private and do not expose Studio to a network.
OpenAssure Enterprise, a separate package for teams, has not yet been released.

Group comparisons are descriptive and are not a fairness verdict.
