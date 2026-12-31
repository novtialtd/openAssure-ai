"""Offline, escaped HTML and strict JSON for structured explanations."""
from __future__ import annotations
import html
import json
import numpy as np
from .structured import StructuredExplanation
from .torch_structured import GradCAMResult


def _sections(explanations):
    results = []
    for item in explanations:
        if not isinstance(item, (StructuredExplanation, GradCAMResult)):
            raise TypeError("Expected structured explanations or GradCAMResult")
        results.append(item)
        if len(results) > 100:
            raise ValueError("Report section limit exceeded")
    if not results:
        raise ValueError("Report requires at least one explanation")
    return results


def structured_report_json(explanations, *, title="Structured explainability report"):
    """Text, image and graph explanations as JSON."""
    if not isinstance(title,str):
        raise TypeError("title must be a string")
    return json.dumps({"schema_version": "1.0", "title": title,
                       "explanations": [x.to_dict() for x in _sections(explanations)]},
                      ensure_ascii=True, allow_nan=False, indent=2)


def _escape(value):
    return html.escape(str(value), quote=True)


def _grid(values, *, signed):
    a = np.asarray(values,dtype=float)
    # Cap rendered cells, keeping actual full-resolution map in JSON.
    ys = np.array_split(np.arange(a.shape[0]), min(32,a.shape[0]))
    xs = np.array_split(np.arange(a.shape[1]), min(32,a.shape[1]))
    scale = float(np.max(np.abs(a)))
    rows = []
    for y in ys:
        cells = []
        for x in xs:
            block = a[np.ix_(y,x)]
            v = float(np.mean(block / scale)) * scale if scale else 0.
            fraction = min(1., abs(v)/scale) if scale else 0.
            base = (0,109,103) if v >= 0 else (190,79,25)
            rgb = tuple(round(245*(1-fraction)+c*fraction) for c in base)
            cells.append(f'<td style="background:rgb{rgb}" title="{v:+.5g}" aria-label="{v:+.5g}"></td>')
        rows.append("<tr>"+"".join(cells)+"</tr>")
    legend = "Green: positive delta; orange: negative delta" if signed else "Green: higher relative positive evidence"
    note = " Display block averages; full resolution in JSON." if a.shape[0]>32 or a.shape[1]>32 else ""
    return f'<p class="muted">{legend}.{note}</p><table class="heat" aria-label="Spatial heatmap"><tbody>{"".join(rows)}</tbody></table>'


def render_structured_html(explanations, *, title="Structured explainability report"):
    """Text, image and graph explanations as one HTML page."""
    if not isinstance(title,str):
        raise TypeError("title must be a string")
    sections = []
    for result in _sections(explanations):
        d = result.to_dict()
        parts = [f'<section><h2>{_escape(d["modality"].title())} · {_escape(d["method"])}</h2>',
                 f'<p class="meta">Target: {_escape(d["target"])} · {_escape(d["output_scale"])} · non-additive</p>',
                 f'<p class="score">{d["prediction"]:.6g}</p><p>{_escape(d["narrative"])}</p>']
        if isinstance(result, GradCAMResult):
            parts.append(f'<p>Layer: {_escape(result.layer)} · raw maximum {result.raw_max:.6g}</p>')
            parts.append(_grid(result.heatmap,signed=False))
        else:
            parts.append(f'<p class="muted">Reference: {_escape(json.dumps(result.reference,allow_nan=False))}</p>')
            if result.modality == "image" and result.method == "patch_occlusion":
                h,w = result.metadata["height"],result.metadata["width"]
                ph,pw = result.metadata["patch_size"]
                a = np.zeros(((h+ph-1)//ph,(w+pw-1)//pw))
                for c in result.components:
                    a[c.coordinates[0]//ph,c.coordinates[2]//pw]=c.delta
                parts.append(_grid(a,signed=True))
            parts.append('<div class="table"><table><thead><tr><th>Component</th><th>Type</th><th>Perturbed score</th><th>Original − perturbed</th></tr></thead><tbody>')
            for c in result.summary():
                cls = "positive" if c.delta>0 else "negative" if c.delta<0 else ""
                parts.append(f'<tr><td>{_escape(c.label)}</td><td>{_escape(c.kind)}</td>'
                             f'<td>{c.perturbed_score:.6g}</td><td class="{cls}">{c.delta:+.6g}</td></tr>')
            parts.append('</tbody></table></div>')
        sections.append("".join(parts)+"</section>")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_escape(title)}</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f2f5f4;color:#182925;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:960px;margin:auto;padding:32px 18px}}h1{{font-size:clamp(1.8rem,4vw,2.6rem);line-height:1.1;margin:8px 0 18px}}
h2{{margin:0;font-size:1.25rem}}header{{padding:18px 4px}}section{{background:white;border:1px solid #d7e2de;border-radius:14px;padding:22px;margin:14px 0 22px}}
.meta,.muted{{font-size:.87rem;color:#45635b;overflow-wrap:anywhere}}.score{{font-size:2rem;font-weight:650;margin:8px 0;color:#0b665d}}
.table{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;text-align:left}}th,td{{border-bottom:1px solid #e2e9e6;padding:9px;overflow-wrap:anywhere}}
th{{font-size:.83rem;background:#eef4f1}}.positive{{color:#006953}}.negative{{color:#a74819}}
.heat{{width:min(320px,100%);table-layout:fixed;margin-bottom:18px}}.heat td{{padding:0;aspect-ratio:1;height:12px;border:1px solid white}}
footer{{font-size:.88rem;color:#45635b}}@media print{{body{{background:white}}section{{break-inside:avoid}}}}
</style></head><body><main><header><p class="meta">OpenAssure AI · structured explanations</p><h1>{_escape(title)}</h1>
<p>Model-conditional local sensitivity and spatial evidence. Interpret effects only in their declared output units and intervention context.</p></header>
{"".join(sections)}
<footer>Not causal evidence, an additive decomposition, calibrated confidence, or independent assurance of model correctness.</footer></main></body></html>"""
