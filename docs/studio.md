# Studio

Studio runs on your computer for one user. It explains cases, compares versions, searches
for alternatives, ranks features, benchmarks explanations and compares groups.

## Use your own models

Register fitted models in Python, then start Studio.

```python
from openassureai import SklearnAdapter
from openassureai.binding import TabularBinding
from openassureai.studio import serve_studio

model = TabularBinding(
    "credit-risk", "v1", SklearnAdapter(fitted_classifier), background_rows,
    targets=[1],
)
serve_studio([model], studio_path="studio.sqlite")
```

`background_rows` is a DataFrame of 1 to 200 past cases, and all of them are used. From a larger
table, pick them at random with `table.sample(200, random_state=0)`, because the first rows of a
sorted table would skew every explanation. Models with up to 8
columns use the exact method. Larger ones, up to 100 columns, use SHAP, which needs
`python -m pip install ".[studio,shap]"`. To choose yourself, pass `methods`, for example
`methods=("shap", "lime")`. LIME is for classifiers only. Pass `constraints` to enable the
what-if simulator. Studio never loads uploaded model files.

## Words and missing values

Columns can hold words, such as a job title. The model then accepts the words found in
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
