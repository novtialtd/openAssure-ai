# Milestone 6: structured model explainability

The standard tabular classification, regression and forecast, assurance,
counterfactual, interaction and domain-plugin APIs remain independent and
unchanged. Milestone 6 adds fixed-input text, image and simple graph prediction
explanations. These are **model-conditional interventions**, not new SHAP/LIME
implementations, and not causal effects.

## API contracts and method selection

All structured predictors receive a numeric input in the documented layout and
return a real finite two-dimensional matrix `(batch, outputs)`. In graph
explanations the batch consists of one graph or one target node. Use
`OutputSpec("native")` for native scalar/multioutput regression or arbitrary model
scores, `OutputSpec("logit", ("routine", "review"))` for raw classifier logits,
or `OutputSpec("probability", ("routine", "review"))` for true normalized
class probabilities. The library validates normalization, does not silently
softmax logits, and never treats class 1 as a universal positive class. Targets
are required; with names configured, target values match the labels (integer
labels are allowed). Without names they select a zero-based output index.

Use `ExplanationBudget(max_components=256, batch_size=16,
max_batch_bytes=32*1024**2)` to constrain input perturbation and batch allocation.
The original prediction is evaluated once, followed by one intervention per
component. Byte budgets estimate text/image batch inputs (not model
activations or all intermediate memory). Graph evaluations are serial, capped
at 10,000 nodes, 50,000 edges and the component budget; they deep-copy each
graph. Callers must enforce end-to-end time, memory, and access limits, and use
trusted models and bounded graph attributes.

### Text: token and phrase sensitivity

`explain_text(predict, token_ids, target=..., reference_token_id=...,
attention_mask=..., labels=..., protected_positions=..., spans=...,
mask_attention=False, outputs=..., budget=...)`.

* A perturbation replaces one eligible token (or one specified half-open span)
  with a real token ID valid for the model vocabulary.
* Padding is excluded via attention mask; callers explicitly protect special
  tokens, and can group subwords into non-overlapping spans.
* `mask_attention=True` also sets the corresponding attention mask positions
  to zero; a span cannot cover all active tokens in this mode. With the default,
  sequence length and mask remain unchanged. Both choices can generate
  out-of-distribution inputs. Choose a model-appropriate reference.
* `TorchTextAdapter(model, device="cpu")` accepts models using
  `model(input_ids=..., attention_mask=...)` returning a matrix tensor or an
  object with a `.logits` matrix (e.g. a compatible Hugging Face sequence
  classification model). Tokenizer and model must be supplied by the caller;
  no model weights or tokenizer downloads. Models requiring additional kwargs
  should be wrapped by a caller-controlled callable.

```python
from openassureai import explain_text, OutputSpec, TorchTextAdapter
# model and tokenizer already loaded by caller
encoding = tokenizer("duplicate invoice verified", return_special_tokens_mask=True)
result = explain_text(
    TorchTextAdapter(model), encoding["input_ids"],
    attention_mask=encoding["attention_mask"],
    protected_positions=[i for i, special in enumerate(encoding["special_tokens_mask"]) if special],
    labels=tokenizer.convert_ids_to_tokens(encoding["input_ids"]),
    reference_token_id=tokenizer.mask_token_id, target="review",
    outputs=OutputSpec("logit", ("routine", "review")),
)
```

This example presumes a model/tokenizer with a valid mask token and matching
label order. If a mask token is absent, choose an appropriate explicit reference
policy or do not use token occlusion. It does not cover token classification,
generation, attention rollout, or transformer embedding integrated gradients.

### Image: patch occlusion and Grad-CAM

`explain_image(predict, image, target=..., patch_size=(16,16), reference=0.,
layout="HWC", outputs=..., budget=...)` accepts finite float32-convertible
HWC or CHW arrays. The reference is a scalar or an image-shaped array in the
same preprocessed units. Every disjoint patch is replaced (partial boundary
patches included); each result includes (y_start, y_stop, x_start, x_stop).
`image_heatmap` expands patch score changes to the pixel grid. No resizing,
image normalization or preprocessing is performed automatically.

`TorchVisionAdapter(model, layout="HWC", device="cpu", dtype=None)` converts
batches to NCHW and wraps matrix-output CNN/vision predictors. Its layout must
match the explain call. `grad_cam(adapter, image, target=..., layer="...",
outputs=...)` computes standard Grad-CAM: spatially mean the gradient of
selected output with respect to each feature map channel, sum the
activation-weighted gradients across channels, apply ReLU, then divide by the
positive maximum (zero map remains zero). It returns the native spatial
activation-resolution map, raw maximum, output, and layer. Intensities are
relative positive localization only, not probabilities or signed deltas.
Select a named differentiable convolutional layer executed once without
subsequent in-place mutation of its activation. Parameter gradients are not
cleared or populated. Hooks are removed even on errors.

```python
from openassureai import TorchVisionAdapter, grad_cam, OutputSpec
adapter = TorchVisionAdapter(cnn, layout="HWC")
cam = grad_cam(adapter, preprocessed_image, target=0, layer="features.6",
               outputs=OutputSpec("logit"))
```

This example presumes a model with that exact layer name and output index.
Object detection, segmentation, video, non-convolutional transformer CAM,
and concept segmentation are not supported by these APIs.

### Graphs: feature masking and topology interventions

`explain_graph(predict, graph, target=..., target_node=None, node_attribute=None,
node_reference=0., nodes=None, edges=None, explain_edges=True, outputs=...,
budget=...)` accepts homogeneous simple NetworkX Graph or DiGraph, with
string/integer node IDs. Use graph-level `predict(graph)`, or node-level
`predict(graph, target_node)`. Both return a (1, outputs) matrix.
Node masking replaces one selected numeric scalar or 1D node attribute with
a constant or matching vector; replacement is float/NumPy array. It does not
delete the node, so the target identity and node count remain fixed.
Each edge intervention removes one edge (direction respected); a repeated
undirected reversed pair is rejected. Node and edge changes are evaluated
independently rather than combined. The original graph and nested attributes
are protected by deep copies.

`TorchGraphAdapter(model, node_attribute="features", scope="node", device="cpu")`
translates to float feature matrix `x` and integer `edge_index` (2,E).
`model(x, edge_index)` must return `(nodes, outputs)` for node scope or
`(1, outputs)` for graph scope. Undirected edges are emitted in both directions
once per non-self-loop; original graph node order is used consistently. It
does not consume edge weights, edge attributes, relation types, batch vectors,
multigraphs or heterogeneous graph data. Wrap specific PyG/DGL models in a
predictor that preserves those inputs; no dependency on PyG/DGL is required.
This is graph input sensitivity, not GNNExplainer learned mask optimization
or a graph causal analysis. Edge weights may be used in custom NetworkX
predictor functions.

## Result semantics and global cohort summaries

`StructuredExplanation.components` contains one component record with stable
input-local key, human label, perturbation score, signed delta and optional
coordinates. Delta = original model score minus perturbed score.
A positive delta means masking lowered the target output; a negative delta
means masking increased it. These changes need not sum to the original
prediction or any baseline difference. No completeness metric or SHAP
magnitude share is fabricated. `summary()` ranks by absolute delta,
`narrative()` explains the sign, and `to_dict()` records method, output units,
reference, metadata, and non-additivity.

`aggregate_structured(results, group_by=lambda c:c.label)` builds a cohort
summary for the same modality, method, target, output scale and reference
policy. The caller explicitly chooses grouping (e.g. token type or node role
rather than raw position). It means signed and absolute deltas within each
sample, then means across samples where the group occurs, reporting coverage
and observed component counts. Missing groups are not zero-filled. Do not
compare logit changes with probability changes, or align differently
preprocessed inputs without verifying semantic comparability. It is descriptive
cohort sensitivity, not performance-based feature importance.

## Reports and reproducibility

`structured_report_json([text_result, image_result, graph_result, cam])`
exports strict JSON. `render_structured_html(...)` produces standalone offline
HTML with escaped text, signed deltas and spatial maps. These structured
results deliberately do not masquerade as the existing tabular
`ExplanationReport`. No content is sent to an external service. Reports may
contain sensitive labels or graph identifiers; redact using an application
boundary before sharing.

```powershell
python -m pip install -e ".[all,dev,integrations]"
python -m pytest -q -W error --require-full --without-postgres
python examples/structured_modalities.py --torch
```

The example writes actual synthetic numerical explanations to the
`demo_reports/` directory. It demonstrates known toy model behavior, not
trained real-world accuracy. Test results and version information are in
`VALIDATION.md`. In deployment validate perturbation relevance,
out-of-distribution behavior, model architectures, fairness, stability,
performance and sensitive information handling. PyTorch wrappers preserve
per-module training flags and do not mutate input buffers, but shared model
access must be serialized (evaluation mode and hooks are process state).
Gradient-based methods require gradient-enabled floating-point models. Model
placement/dtype are caller-owned. No claim of full production certification.
