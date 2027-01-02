# Releasing

For maintainers. Pushing a version tag runs every check, builds the package, and publishes the
same files that were checked to [PyPI](https://pypi.org/project/openassureai/).

## Set up once

1. On GitHub, create an environment named `pypi` in the repository settings and add a required
   reviewer. Each release then waits for that person's approval.
2. On PyPI, add a trusted publisher for the project `openassureai` with owner `novtialtd`,
   repository `openAssure-ai`, workflow `release.yml` and environment `pypi`.

## Each release

1. Update `pyproject.toml`, `VALIDATION.md`, `CHANGELOG.md` and the upgrade instructions in `docs/installation.md`.
2. Merge to `main`, wait for the checks to pass and check out the tested commit.
3. Tag that commit with the package version prefixed by `v`. For example, for 2.0.3 run
   `git tag v2.0.3` followed by `git push origin v2.0.3`.
4. Approve the `pypi` deployment on the Release workflow's page if GitHub requests it.
5. In a fresh virtual environment outside the checkout, install the exact version from PyPI.
   Run `python -m pip check` and the [Quick Start](quick_start.md). For the full package check,
   install the `studio` and `shap` extras and `httpx>=0.27,<1`, then run
   `python -I -W error /path/to/tools/verify_package.py 2.0.3` with the release version.
   This runs the check in isolation and treats warnings as errors, just as CI does.
6. Create a GitHub release from the existing tag and link to the PyPI package and validation record.

PyPI never accepts the same version twice, even after it is deleted. To withdraw a bad release,
yank it on PyPI and publish a new version.
