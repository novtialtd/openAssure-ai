# Security policy

OpenAssure AI is a library with an optional local, single-user Studio.
Studio listens on your own computer only. Do not expose it to a network. Load only
models you trust, and keep saved Studio files private because they are not encrypted.

## Report a vulnerability

[Send a private vulnerability report on GitHub](https://github.com/novtialtd/openAssure-ai/security/advisories/new).
Sign in to GitHub and include the affected version, the impact and a minimal example with
made-up data. Include a suggested fix if you have one. Use the private report for follow-up.

If you cannot use the form, open a blank issue asking for a private contact without
describing the problem. Keep vulnerability details, credentials and customer records out
of public issues, commits and pull requests.

## Release controls

Run the verifier against a fresh installation. The supported reference profile
excludes Pillow, so it leaves out the optional `captum` extra, which installs Pillow
through Matplotlib. Pillow 13.0.0 has an unfixed vulnerability (CVE-2026-137940) that
lets a crafted image crash a program. OpenAssure does not open images with Pillow.
CPU PyTorch uses a public-version advisory lookup plus
independent matching of the pip installation report to the public wheel index
and installed RECORD checks. These checks cannot detect every native library
issue, compromised index, or coordinated RECORD and file modification.
Results apply to the audited versions only. Repeat the checks before release.

Use trusted model and policy manifests, independently retained ledger heads
and trusted signing keys. Signed reports record an earlier decision. Require a
fresh live gate before deployment. Never use credentials from a demo in production.
