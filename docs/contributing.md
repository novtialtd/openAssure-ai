# Contributing

## Report a problem

[Open an issue on GitHub](https://github.com/novtialtd/openAssure-ai/issues). Say which version you use, what you did, what you expected and what happened. A short example with made-up data helps most. Never post real data, models or keys.

## Report a security problem

Do not describe it in a public issue. On GitHub, use **Security > Report a vulnerability**. If that is not available, open an issue that asks for a private contact and gives no details.

## Change the code

You need Python 3.11 or later and Git.

```bash
git clone https://github.com/novtialtd/openAssure-ai.git
cd openAssure-ai
python -m pip install -e ".[all,dev,integrations]"
python -m pytest -q -W error --require-full --verify-inventory
```

- Add a test for each change in behaviour, and add its name to `tests/release_inventory.json`.
- Contributions are accepted under the MIT licence.

## Change the documentation

The pages are in the `docs` folder. Every example marked `{run}` runs when the site is built, so the results you see are real.

```bash
python -m pip install -e ".[shap,studio,evidence,docs]"
python -m sphinx -W -b html docs site
```

Then open `site/index.html`.
