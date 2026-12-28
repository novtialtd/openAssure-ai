# Multi-objective counterfactual search (Milestone 2)

`optimize_counterfactuals` is an optional advanced API. Existing `search_counterfactual` remains unchanged.

```python
from openassureai import DomainConstraints, optimize_counterfactuals
constraints = DomainConstraints(bounds={"amount": (0, 100)}, costs={"amount": 2})
result = optimize_counterfactuals(adapter, observation, target="risk", constraints=constraints,
                                  direction="flip", threshold=0.5, n_alternatives=3,
                                  max_attempts=2000, seed=42)
print(result.to_dict())
```

- `direction="flip"` targets the opposite side of the original score relative to the threshold; `increase` and `decrease` are explicit alternatives.
- Hard constraints: numeric ranges, integer fields, categorical domains, immutable fields, user validators, derived-feature recomputation.
- Search: seeded, bounded random sparse edits plus local refinement around successful candidates.
- Selection: weighted normalized edit cost, with greedy diversity preference; multiple valid alternatives are returned.
- Verification: every accepted alternative passes domain validation and independent model scoring; invalid candidates are rejected.
- Output: model scores, change counts, edit costs, diversity distances, rejected candidate counts and the random seed.

## Limits and interpretation

This is **not** a globally optimal solver. Greedy diversity selection is a heuristic and may return similar alternatives. Cost weights express user preferences, not measured monetary cost. The output is a model-conditional hypothetical, not a causal claim, recourse guarantee, or recommendation to alter historical records. The optimizer assumes numeric or categorical tabular inputs and classification probabilities. It is not designed for unrestricted or untrusted model execution. Provide externally enforced timeouts and worker isolation when serving arbitrary models. Protect sensitive records and avoid logging raw observations by default.

Run: `python examples/optimization.py` from the project root.
