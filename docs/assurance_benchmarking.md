# Milestone 7: cross-modality explanation assurance and benchmarking

Milestone 7 extends, rather than replaces, the RC6 APIs and Milestone 1
`assess` / `AssuranceReport` / `Metric` contracts. It evaluates ranks from
classification, regression, fixed-horizon forecasting, text, image,
Grad-CAM and homogeneous graph explanations. It has no universal trust score.

## Use the model-backed audit

```python
import numpy as np
from openassureai import (
    explain_text, text_ranking_case, AuditConfig, audit_ranking,
    evaluate_support, compare_rankings, MetricRule, evaluate_rules,
)

def model(ids, attention_mask):
    return (ids * attention_mask).sum(axis=1)[:, None]

ids = np.array([10, 3, 0, 0])
explanation = explain_text(model, ids, target=0, reference_token_id=0)
case = text_ranking_case(explanation, model, ids)
report = audit_ranking(case, config=AuditConfig(random_trials=16, seed=42))
print(report.to_dict())

# Example thresholds are for this controlled fixture only.
decision = evaluate_rules(report, [
    MetricRule("prediction_replay_error", "<=", 1e-6),
    MetricRule("singleton_replay_error", "<=", 1e-6),
    MetricRule("deletion_advantage", ">=", 0.0),
])
print(decision)
```

Factories capture trusted inputs and references; they do not call the model
until the evaluator requests a score. Use the same model, target, preprocessing,
layout and reference as the original explanation. The caller remains
responsible for versioning/identifying the model and data; a score match is
not cryptographic provenance.

| Case factory | Prior explanation | Intervention |
| --- | --- | --- |
| `tabular_ranking_case(e, adapter, row, reference)` | classifier Attribution, RegressionAttribution, ForecastAdapter result | replace selected columns with explicit single reference row |
| `text_ranking_case(e, predict, token_ids, attention_mask=..., outputs=...)` | token/span occlusion | replace whole spans; optionally mask attention; protect special/padded positions |
| `image_ranking_case(e, predict, image, reference=..., outputs=...)` | patch occlusion | replace disjoint recorded spatial patches, verify array-reference hash if needed |
| `gradcam_ranking_case(cam, predict, image, patch_size=(...), reference=..., layout=..., outputs=...)` | GradCAMResult | independently mask input patches ranked by projected positive map intensity |
| `graph_ranking_case(e, predict, graph, outputs=...)` | graph occlusion | mask selected node attributes and remove selected edges; target node preserved |

The tabular bridge accepts numeric DataFrames with string feature keys
and preserves actual model column order even when a LIME result stores
features by ranked importance. Arrays use attribution order, so prefer
DataFrames for LIME. Classification uses adapter class probabilities
and explicit target; native regression/forecast scores retain their units.
The single intervention reference is not automatically the SHAP background;
LIME and Shapley weights do not claim single-component deletion effects.

Text input alignment includes exact span coordinates, protected positions and
attention-mask shape; if removing all explained spans would leave no active
tokens, the full reference is inadmissible, so insertion is unavailable.
The audit never evaluates that invalid input. Graph operations use canonical
typed node/edge identities, direction and scope; originals and nested
attributes are copied. Homogeneous simple graphs only. Image validation checks
shape, disjoint patch geometry and reference hash. CAM projection uses
pixel-center nearest activation cell, then average within patch, not a
receptive-field or segmentation claim. The declared CAM layer must align
spatially with the input for the projection to be meaningful.

For another explainer, construct `RankingCase` explicitly: supply nonempty
unique string component keys and weights, modality/method/target/units,
claimed prediction, JSON reference/context, and a deterministic
`score_removed(frozenset_of_keys)` callback. The callback applies all
requested interventions jointly to a fresh original (empty set is original).
Supply `admissible(keys)` for invalid combinations; it must return a stable
boolean without model inference or other side effects. Set `semantics="positive"`
for nonnegative positive-specific evidence (e.g. CAM); otherwise signed
weights rank by magnitude. A user-supplied callback must be trusted, bounded,
and correct. Callable errors and nonfinite output are raised, not changed
into passing or zero-valued evidence.

## Metric definitions

Let f(S) denote the selected model score after jointly removing components
S, and f0=f(empty). Audit samples the top-k prefixes at component counts
ceil(n*fraction), removing duplicate checkpoints. Ranked ties break by
lexicographic key, and all evaluated orders have identical checkpoints.
Seeded random permutations use independent draws; the report includes
actual random trial means and range. Counts are not equal token lengths,
pixel areas or graph edit costs; comparisons require comparable granularity.

| Metric | Meaning |
| --- | --- |
| prediction_replay_error | absolute discrepancy between claimed and current original model score |
| singleton_replay_error | maximum error across independent singleton model scores, deltas and internal score/delta consistency; only for methods that claim such deltas |
| distinct_rank_levels | count of unique absolute signed ranks (or positive evidence levels); flat ranks are explicitly warned |
| deletion_advantage | mean ranked deletion response minus mean response across seeded random permutations at matched admissible checkpoints |
| insertion_advantage | mean ranked improvement toward original score, from all-components-masked reference, minus mean improvement for random restoration |
| precision_at_k / recall_at_k / f1_at_k | fractional top-k recovery against a caller-supplied known relevant support set |
| random_precision_expectation | support prevalence, expected precision of uniform random selection |
| cosine_stability / spearman_stability / top_k_overlap_stability | signed directional consistency / tie-aware magnitude-rank correlation / fractional top-k overlap under caller-generated reruns/variants |
| eligible_fraction / max_prediction_shift / max_weight_change | comparison coverage, actual score movement and largest eligible raw-weight change |
| spearman_agreement / top_k_agreement / prediction_difference | rank-only method agreement for aligned explanations, plus score discrepancy |

Deletion response is **absolute change** |f0-f(S)| for signed magnitude
ranks; for positive evidence it is **signed drop** f0-f(S). A negative value
in a signed trajectory means removing the component(s) increased output.
Insertion response is |f0-f(all)| - |f0-f(all minus restored components)|.
It may be negative, e.g. restoration moves farther from original. These
are discrete checkpoint means, not claims of continuous AUC. Advantage >0
means better than sampled controls under that metric, not statistical
significance, superiority in all settings, or correctness. Nonlinear
interactions, cancellation between positive and negative contributions,
and off-manifold references can make a correctly computed attribution
underperform random rankings. All output-scale units are retained.

The evaluator preflights component and model-call budgets (defaults 256
components, 512 target-score calls; configurable hard maxima 4096 and
10000). Admissibility is checked across every order at each checkpoint; a
checkpoint is used only if every compared intervention is valid. Invalid
full reference blocks insertion. The report records excluded checkpoints,
actual calls, and the deterministic seed. It does not impose a wall-clock
timeout on arbitrary Python/model callbacks; the calling service must
enforce runtime, memory, rate limits, concurrency and permissions.

## Stability and method agreement

```python
rerun = text_ranking_case(
    explain_text(model, ids, target=0, reference_token_id=0),
    model, ids,
)
repeat_report = compare_rankings(case, [rerun], mode="repeat", top_k=2)

# A caller-defined, semantically aligned score-preserving variant.
variant = np.array([9, 4, 0, 0])
other = text_ranking_case(
    explain_text(model, variant, target=0, reference_token_id=0),
    model, variant,
)
stability_report = compare_rankings(
    case, [other], mode="perturbation", top_k=2, max_prediction_shift=0.01,
)
support_report = evaluate_support(case, ["tokens:0:1", "tokens:1:2"], top_k=2)
```

The library does **not** invent semantically valid text substitutions,
physical image edits, graph transformations, or data augmentations. Supply
actual new explanation cases. Same-modality comparison requires identical
keys/method/target/scale/ranking semantics/reference/context. Matching keys
are insufficient to establish semantic alignment (e.g., token positions
may have changed meaning). Use explicit application validation. In
perturbation mode compare only variants within declared prediction shift;
report all shifts, excluded cases and eligible coverage. In repeat mode
all reruns are compared, and tolerances for weights and scores are explicit.
Zero-vector cosine and constant-rank Spearman are unavailable, not 1.
Top-k uses fractional membership at ties, so flat rankings do not appear
to perfectly recover arbitrary known support. Do not interpret overlap
alone as a discriminative ranking.

`compare_methods(left_case, right_case, top_k=...)` requires different
methods with the same alignment and perturbation contract. It reports
Spearman and fractional top-k agreement and prediction discrepancy, not
raw magnitude differences across methods. Even agreement across explainers
can reflect shared failure modes.

## Explicit policies, reports and benchmark cohorts

`evaluate_rules(report, [MetricRule("...", ">=", threshold), ...])` accepts
application-chosen numeric thresholds only. Any measured violation yields
`fail`; otherwise missing/unavailable/not-applicable required evidence yields
`blocked`; all measured satisfied rules yield `pass`. The policy binds
to a deterministic SHA-256 of the report content to avoid accidental reuse
on another report—not a signature or provenance proof. Example thresholds
are deliberately scoped to oracles. Human review, calibration and deployment
requirements remain separate.

`BenchmarkEntry(name, report, description, policy)`, `benchmark_report_json`
and `render_benchmark_html` generate strict JSON and escaped offline HTML.
`summarize_benchmark` reports descriptive mean/minimum/maximum and measured
coverage across explicitly comparable report signatures and metric settings;
it refuses to average across incompatible modality, method, target, scale,
reference, context or curve checkpoints. Reports may reveal component IDs,
model behavior and reference hashes. Review/redact before sharing.

## Reproduce the included experiment

```bash
python -m pip install -e ".[all,dev,integrations]"
python -m pytest -q -W error --require-full --without-postgres
python examples/assurance_benchmark.py --torch
```

The demo tests actual fitted scikit-learn models on bundled Iris and Digits
held-out data (first three fixed-selection observations, not a population-level
explanation benchmark). It uses synthetic fitted text, regression and
chronologically separated forecast models, controlled text/support oracle and
deliberately wrong-ranking negative control, explicit reruns/variants,
actual CPU PyTorch CNN Grad-CAM and GNN forward passes. LIME is required for
the benchmark; the new assurance APIs themselves add no dependency.
Random seed and thread limits are set; exact numbers may change with model
or library versions. Reported predictive test metrics are distinct from
explanation quality. No external model weights or datasets downloaded.
The JSON contains full metric trajectories and cohort metadata, not only
successful cases. This is a scoped RC, not clinical/financial certification,
universal model support, or population-level explanation validation.
