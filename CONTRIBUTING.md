# Contributing

You can contribute a bug report, an example, a documentation improvement or a code change.
For a first change, try running a guide and improving a step that was hard to follow.

## Report a problem

Search [existing issues](https://github.com/novtialtd/openAssure-ai/issues) first.
If you open a new issue, include the OpenAssure AI and Python versions, a short example with
made-up data, what you expected and what happened. Keep customer data, saved models, tokens
and keys out of issues, reports and commits.

Use the [security policy](https://github.com/novtialtd/openAssure-ai/blob/main/SECURITY.md)
to report a suspected vulnerability privately.

## Find your way around

| If you want to work on… | Start here |
| --- | --- |
| A decision or its report | `src/openassureai/case.py` and `src/openassureai/views.py` |
| Explanations across a model or a text | `src/openassureai/overview.py` and `src/openassureai/text_case.py` |
| Studio | `src/openassureai/studio/` and its `ui/` folder |
| Worked examples | `examples/` for scripts and `notebooks/` for Colab |
| Documentation | `docs/index.md` for navigation and `docs/_examples/loan.py` for the shared tutorial model |
| Tests and validation | `tests/` for pytest, `tools/` for verification scripts and [VALIDATION.md](https://github.com/novtialtd/openAssure-ai/blob/main/VALIDATION.md) for the results |

## Run your first test

Use Git and Python 3.11 or later. Fork the repository if you need a place to push changes.
Clone your fork using its URL, or use the public checkout below.

```bash
git clone https://github.com/novtialtd/openAssure-ai.git
cd openAssure-ai
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or
`.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Run the remaining commands from the repository root.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_explore.py::test_exact_shapley_gives_the_known_answer
```

The editable install picks up your source changes. Run `python -m pytest -q -W error` for the
core suite. Tests that need optional packages may skip. Add the extras for the feature you
are changing, for example `python -m pip install -e ".[shap,studio,dev]"` for Studio.

## Build the documentation

```bash
python -m pip install -e ".[shap,studio,evidence,docs]"
python -m sphinx -W --keep-going -b html docs site
```

Open `site/index.html` and check the page you changed. The build executes examples marked
`{run}` when their dependencies are available. Check the output against the accompanying
text. A successful run alone cannot tell you whether the example shows the intended verdict.
For a notebook change, clear its outputs before committing.

## Check a code change

Add a regression test for each change in behaviour. Keep the library independent of
`openassureai_enterprise`. To reproduce the full test job, use a fresh environment.
On Linux or Windows you can install the CPU build of PyTorch first with
`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

```bash
python -m pip install -e ".[all,dev,integrations]"
python -m pytest -q -W error --require-full --verify-inventory
```

The full job checks for skipped tests and compares collected test names with
`tests/release_inventory.json`. If you add, rename or remove a test in this job, run
`python -m pytest --collect-only -q` and update the corresponding entries in the inventory.
Use the complete test ID, including any parameter values, and the value `"standard"`.
Captum and LightGBM have their own jobs outside this inventory.
See [the CI workflow](https://github.com/novtialtd/openAssure-ai/blob/main/.github/workflows/ci.yml)
for the exact commands.

## Open a pull request

Create a branch for your change and open a pull request against `main`. Describe the problem,
the change a user will see and the checks you ran. Link the related issue if there is one.
Contributions are accepted under the MIT licence.
