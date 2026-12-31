# Set up Studio

Studio runs on your computer for one user. [Reports and Studio](reports_and_studio.md) shows its main path: a list
of decisions, a page for each one and a report. This page covers the settings.

## The list of decisions

`serve_studio(decisions=...)` takes the result of `explore_all`, which needs a `limit`. It lists up to 200 cases, or
as many as `max_cases` says, up to 500. Checking each one can take a few seconds, so the
verdicts fill in while you work. The checks start again each time Studio starts.

Without `decisions`, Studio opens on **More tools**.

## More tools

These pages compare versions, rank details over many cases, measure how well an explanation follows the model and
compare groups. With `decisions` alone, they use the same model. To add others, or to choose the settings, register the models:

```python
from openassureai import SklearnAdapter
from openassureai.binding import TabularBinding
from openassureai.studio import serve_studio

model = TabularBinding(
    "credit-risk", "v1", SklearnAdapter(fitted_classifier), background_rows,
    targets=[1],
)
serve_studio([model], decisions=decisions, studio_path="studio.sqlite")
```

`background_rows` is a DataFrame of 1 to 200 past cases, and all of them are used. From a larger
table, pick them at random with `table.sample(200, random_state=0)`, because the first rows of a
sorted table would skew every explanation. Models with up to 8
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

`serve_studio` listens on 127.0.0.1 only and creates a new token at each start. There is one
token and no accounts, so do not expose it to a network. Use OpenAssure Enterprise for
several users. Group comparisons are descriptive and are not a fairness verdict.
