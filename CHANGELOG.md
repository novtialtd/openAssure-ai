# Changelog

## 2.0.0rc15

- Renamed from OpenXAI Kit to OpenAssure AI. Import `openassureai` instead of `openxai_kit`.
- Split the project. The enterprise service moved to the separate `openassureai-enterprise` package.
- Added a free, single-user Studio: `openassureai.studio`.
- Moved `TabularBinding` to `openassureai.binding` and evidence checking to `openassureai.evidence`.
- Evidence schema names changed. Evidence signed before the rename must be issued again.
- Studio can use a server's sign-in page and session cookie. Local Studio still uses its token.
- Screens and reports show the full product name, OpenAssure AI.
- Fixed the Studio name wrapping in the sidebar. The browser check now covers it.
