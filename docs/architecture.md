# Architecture and extension guide

## Boundaries

Model -> adapter -> probability target -> attribution / interaction / counterfactual -> narrative or structured result. All explanations require explicit target labels or class indices. Domain rules are provided externally, never hard-coded into the core.

## FraudSense migration

- Historical `SHAPVisualizer` / `LIMEModelInterpreter` -> `shap_explain` / `lime_explain`.
- Historical attribution summaries -> `Attribution.summary` and `narrative`.
- Historical `ModelExplainer` unique interactions -> `unique_pairs`, `interaction_graph`.
- Historical transaction-only constrained search -> `DomainConstraints` and `search_counterfactual`.
- The original model, training and transaction feature pipeline remain in FraudSense.

## Custom domain constraints

Use `immutable` for non-actionable attributes, `bounds` for continuous ranges, `categorical` for allowed discrete choices, `derive` for rebuilding engineered features, and `validators` for cross-feature invariants. For financial decisions, validate changes against domain policy outside this library before acting.

## Testing

Run `python -m pytest -q` after `pip install -e '.[dev]'`. Tabular LIME is bundled. SHAP and PyTorch installations are separate to keep core deployment lean.

## Future roadmap

Real SHAP pair interaction provider; regression adapters; multioutput support; categorical encoding pipeline; robust explanation stability diagnostics; typed JSON schema; domain-specific compliance packs; calibrated model audit reporting; CI matrix across Python versions.

## Milestone 8: monitoring and operational evidence

```text
RC7 RankingCase + AuditConfig
          |
          v
MonitoringContract ---- capture_observation
          |                  |
          |                  v
          |             Observation (derived telemetry)
          |                  |
          v                  v
MonitoringWindow ---> MonitorStore (SQLite event ledger)
                            |
                    compare_windows
                            |
                    AssuranceReport
                            |
                    MonitoringPolicy
                            |
                    ReviewResult (report/policy/evidence binding)
                            |
                    JSON / offline HTML
```

The contract isolates compatible explainer semantics and model identity; versions
and cohorts are selected explicitly. RC8 uses the existing RC7 intervention audit,
not a replacement. The ledger is independent of model serving and uses no new
runtime dependency. See [monitoring.md](monitoring.md) for coverage, operational
limits and trust boundaries.
