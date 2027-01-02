# Contributing

Pick a [good first issue](https://github.com/novtialtd/openAssure-ai/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22)
or try a guide and improve a step that was hard to follow. Check the
[roadmap](https://github.com/novtialtd/openAssure-ai/blob/main/ROADMAP.md) for larger ideas.
If someone is already working on an issue, ask how you can help. Please follow our
[code of conduct](https://github.com/novtialtd/openAssure-ai/blob/main/CODE_OF_CONDUCT.md).

## Report a problem

Search [existing issues](https://github.com/novtialtd/openAssure-ai/issues) first.
If you open a new issue, include the OpenAssure AI and Python versions, a short example with
made-up data, what you expected and what happened. Keep customer data, saved models, tokens
and keys out of issues, reports and commits.

Use the [security policy](https://github.com/novtialtd/openAssure-ai/blob/main/SECURITY.md)
to report a suspected vulnerability privately.

For a larger change, [propose a feature](https://github.com/novtialtd/openAssure-ai/issues/new?template=feature_request.md)
before starting work. Tell us who would use it and how we could check that it helps.

## Find your way around

| If you want to work on… | Start here |
| --- | --- |
| A decision or its report | `src/openassureai/case.py` and `src/openassureai/views.py` |
| Explanations across a model or a text | `src/openassureai/overview.py` and `src/openassureai/text_case.py` |
| Studio | `src/openassureai/studio/` and its `ui/` folder |
| Worked examples | `examples/` for scripts and `notebooks/` for Colab |
| Documentation | `docs/index.md` for navigation and `docs/_examples/loan.py` for the shared tutorial model |
| Tests and validation | `tests/` for pytest, `tools/` for verification scripts and [VALIDATION.md](https://github.com/novtialtd/openAssure-ai/blob/main/VALIDATION.md) for the results |

## Set up your fork

You'll need Git and Python 3.11 or later. [Fork the repository](https://github.com/novtialtd/openAssure-ai/fork)
on GitHub, then replace `YOUR-USERNAME` with your GitHub username in the clone command.

```bash
git clone https://github.com/YOUR-USERNAME/openAssure-ai.git
cd openAssure-ai
git remote add upstream https://github.com/novtialtd/openAssure-ai.git
```

`origin` points to your fork and `upstream` to the main project. For each change, fetch
the latest project code and start a new branch. Use a descriptive name such as `improve-guide`.

```bash
git fetch upstream
git switch --no-track -c improve-guide upstream/main
```

## Run your first test

You can also try the tests without a fork. In that case, run
`git clone https://github.com/novtialtd/openAssure-ai.git` and `cd openAssure-ai`.
Run the remaining commands from the repository root.

| Platform | Create a virtual environment | Activate it in each new terminal |
| --- | --- | --- |
| Linux or macOS | `python3 -m venv .venv` | `source .venv/bin/activate` |
| Windows PowerShell | `py -3 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |

Check that `python --version` shows 3.11 or later, then install the development tools and run one test.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_explore.py::test_exact_shapley_gives_the_known_answer
```

Look for `1 passed`. The editable install picks up your source changes. Run `python -m pytest -q -W error` for the
core suite. Tests that need optional packages may skip. Add the extras for the feature you
are changing, for example `python -m pip install -e ".[shap,studio,dev]"` for Studio.

## Build the documentation

```bash
python -m pip install -e ".[shap,studio,evidence,docs]"
python -m sphinx -W --keep-going -b html docs site
```

Open `site/index.html` and check the page you changed. To update this guide, edit
`CONTRIBUTING.md` at the repository root. Read the Docs includes it directly.

The build executes `{run}` examples when their dependencies are available. For a worked
claim, end the example with `case.check_claim()` and set the expected verdict, as in
[Quick Start](https://github.com/novtialtd/openAssure-ai/blob/main/docs/quick_start.md).
The option `:verdict: too_close` makes the build fail if that example gives a different verdict.
Check that the surrounding text still matches the result.

## Check a notebook

Keep the Colab link to the notebook on `main` in its first cell. The first code cell
must match the install command in [the notebook verifier](https://github.com/novtialtd/openAssure-ai/blob/main/tools/verify_notebooks.py),
usually `%pip install -q "openassureai[shap]"`. Clear all outputs before committing.
For a new notebook, add its filename without `.ipynb` and the key phrases readers should
see, in order, to `EXPECTED` in the verifier. Set `EXTRAS` if the install command needs different extras.

To check the Quick Start notebook, use a fresh Python 3.13 environment with internet access.
The verifier skips the install cell, runs the notebook against your checkout and writes a
copy with outputs to `finished/`.

```bash
python -m pip install -e ".[shap,dev]" ipykernel ipython ipywidgets nbclient nbformat -c tools/colab-versions.txt
python tools/verify_notebooks.py finished quickstart
```

Replace `quickstart` with the notebook name. The full set includes `views`, which also
needs PyTorch and Captum. See the `colab` job in the
[CI workflow](https://github.com/novtialtd/openAssure-ai/blob/main/.github/workflows/ci.yml)
for those dependencies and the command to run all notebooks.

## Check a code change

Add a regression test for each change in behaviour. Keep the library usable with its
declared dependencies alone. To reproduce the full test job, use a fresh environment.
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

Review the diff, stage only the files you intended to change and push to your fork.
For example, if you edited the Quick Start on `improve-guide`, run the following commands.

```bash
git status --short
git diff
git add docs/quick_start.md
git commit -m "Clarify the Quick Start example"
git push -u origin improve-guide
```

On GitHub, open a pull request from your fork's branch to `novtialtd/openAssure-ai` on
`main`. Describe what changes for users, link the related issue and list the checks you ran.
Contributions are accepted under the MIT licence.

## What happens next

Maintainers check new issues for duplicates and may ask for a small example or label a task
for first-time contributors. For pull requests, they review the scope, tests and documentation.
They may ask for a smaller change, a regression test or clarification. Push follow-up commits
to the same branch to update the pull request. Once review is complete and checks pass,
a maintainer can merge it.
Review times vary. If you need an update, leave a comment on the issue or pull request.
