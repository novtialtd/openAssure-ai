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
    targets=[1], methods=("exact",),
)
serve_studio([model], studio_path="studio.sqlite")
```

`background_rows` is a DataFrame of 1 to 200 numeric rows. Exact explanations support up to
8 features. Add `"shap"` or `"lime"` to `methods` for up to 32. Pass `constraints` to enable
the what-if simulator. Studio never loads uploaded model files.

## Saved work

Without `studio_path`, the library is switched off. With it, saved cases and datasets go into
that SQLite file, including input values and notes. The file is not encrypted. Keep it in a
private folder. It holds up to 100 records of up to 512 KiB each.

## Safety

`serve_studio` listens on 127.0.0.1 only and creates a new token at each start. There is one
token and no accounts, so do not expose it to a network. Use OpenAssure Enterprise for
several users. Group comparisons are descriptive and are not a fairness verdict.
