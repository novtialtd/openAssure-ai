# Releasing

For maintainers. Pushing a version tag runs every check, builds the package, and publishes the
same files that were checked to [PyPI](https://pypi.org/project/openassureai/).

## Set up once

1. On GitHub, create an environment named `pypi` in the repository settings and add a required
   reviewer. Each release then waits for that person's approval.
2. On PyPI, add a trusted publisher for the project `openassureai` with owner `novtialtd`,
   repository `openAssure-ai`, workflow `release.yml` and environment `pypi`.

Until the first release, the publisher is "pending" and the name is not reserved.

## Each release

1. Update the version in `pyproject.toml`, `README.md`, `VALIDATION.md` and `CHANGELOG.md`.
2. Merge to `main` and wait for the checks to pass.
3. Push the tag: `git tag v2.0.0rc16 && git push origin v2.0.0rc16`.
4. Approve the `pypi` deployment on the workflow's page on GitHub.

PyPI never accepts the same version twice, even after it is deleted. To withdraw a bad release,
yank it on PyPI and publish a new version.
