# Contributing

Use Python 3.11 or later. From a copy of this repository:

```bash
python -m pip install -e '.[all,dev,integrations]'
python -m pytest -q -W error --require-full --verify-inventory
```

Add a test for each change in behaviour and update `tests/release_inventory.json`. This package
must never import `openassureai_enterprise`. Do not commit real data, models, tokens or keys.
Contributions are accepted under the MIT licence.
