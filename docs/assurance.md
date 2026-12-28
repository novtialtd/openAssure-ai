# Explanation assurance — milestone 1

This release adds `assess`, `completeness`, `surrogate_fidelity`, `deletion_faithfulness`, `stability`, and `reproducibility` to the existing API.

## Contracts

- **Completeness**: absolute additivity residual on the *target output scale* for additive attribution methods. LIME is explicitly not applicable. Lower is better.
- **Surrogate fidelity**: a score reported by the underlying explainer. It is **not** an independently measured faithfulness score.
- **Deletion faithfulness**: average probability reduction after replacing features, in descending absolute-attribution order, with user-supplied reference values. The score can be negative; correlated features may produce off-manifold inputs. Higher is not universally better.
- **Stability**: mean cosine similarity of attribution vectors after seeded numerical perturbations. The report includes the associated prediction changes, which are essential for interpretation. Similarity near 1 indicates alignment of directions, not accuracy.
- **Reproducibility**: maximum absolute attribution deviation across repeated identical calls. Lower is better.

No universal composite trust score is produced. Missing inputs yield explicit `unavailable` states; inapplicable metrics yield `not_applicable`. Any metric can be misleading without appropriate dataset and application-specific validation.

## Quickstart

```python
from openassureai import assess
report = assess(adapter, observation, attribution,
                reference=reference_observation,
                explain=lambda x: your_explainer(x),
                mutable=["feature_allowed_to_change"],
                perturbations=5, seed=42)
print(report.to_dict())
```

`explain` must return a single `Attribution` with the same target and ordered feature schema. Both `observation` and `reference` must be one-row numeric DataFrames with the same ordered columns as the attribution. The caller must ensure perturbations and reference substitutions are semantically valid for the domain.

## Limitations and next milestones

This is a **first assurance milestone**, not a certification of model or explanation quality. It does not include domain-aware perturbation sampling, correlated-feature conditional baselines, adversarial robustness attacks, explanation drift monitoring, uncertainty intervals, causal assessment, multi-objective counterfactual optimisation, dashboards or service authentication. A full CI matrix and dependency audit must pass before a production release claim.
