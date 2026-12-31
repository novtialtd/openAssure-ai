"""Portable assurance evidence reports and explicitly comparable cohort summaries."""
from __future__ import annotations
from dataclasses import dataclass
import html
import json
import hashlib
from collections.abc import Mapping

from .assurance import AssuranceReport
from .ranking_assurance import _strict_json, _finite, _mean


@dataclass(frozen=True)
class BenchmarkEntry:
    """One named report in a benchmark."""

    name: str
    report: AssuranceReport
    description: str = ""
    policy: dict | None = None

    def __post_init__(self):
        if not isinstance(self.name,str) or not self.name or not isinstance(self.description,str):
            raise ValueError("Benchmark entry requires a name and string description")
        if not isinstance(self.report,AssuranceReport): raise TypeError("Expected AssuranceReport")
        if self.policy is not None:
            if not isinstance(self.policy,dict) or self.policy.get("status") not in ("pass","fail","blocked"):
                raise ValueError("Expected explicit evidence policy result")
            _strict_json(self.policy)
            if self.policy.get("report_sha256")!=hashlib.sha256(_strict_json(self.report.to_dict()).encode()).hexdigest():
                raise ValueError("Policy is not bound to this assurance report")


def summarize_benchmark(reports, *, metric_name):
    """Average the measurements of reports that can fairly be compared. Others are refused.

    Returns coverage and descriptive statistics, never mixes modalities/targets.
    Different reference hashes or checkpoint conventions are not pooled.
    """
    if not isinstance(metric_name,str) or not metric_name: raise ValueError("Metric name required")
    signature=None
    values=[]; total=0; statuses={}
    for report in reports:
        if not isinstance(report,AssuranceReport): raise TypeError("Expected AssuranceReport")
        if total>=10000: raise ValueError("Cohort budget exceeded")
        meta=report.metadata
        sig=_strict_json([report.method,report.target,meta.get("kind"),meta.get("modality"),meta.get("output_scale"),
                          meta.get("semantics"),meta.get("reference"),meta.get("context"),meta.get("random_trials"),
                          meta.get("top_k"),meta.get("support_size"),meta.get("mode"),meta.get("prediction_shift_limit"),meta.get("atol"),meta.get("rtol")])
        if sig!=signature and signature is not None: raise ValueError("Incomparable benchmark reports")
        signature=sig; total+=1
        metric=report.metrics.get(metric_name)
        status="missing" if metric is None else metric.status
        statuses[status]=statuses.get(status,0)+1
        if status=="measured":
            if metric.value is None: raise ValueError("Measured metric has no value")
            values.append((_finite(metric.value,metric_name),
                           _strict_json({k:metric.details.get(k) for k in
                                         ("checkpoints","fraction_components","measure","units","atol","rtol")})))
    if not total: raise ValueError("Empty benchmark cohort")
    if len({settings for _,settings in values})>1: raise ValueError("Metric checkpoint/settings mismatch")
    numbers=[v for v,_ in values]
    return {"schema_version":"1.0","metric":metric_name,"total":total,"measured":len(numbers),
            "coverage":len(numbers)/total,"status_counts":statuses,
            "mean":_mean(numbers) if numbers else None,"minimum":min(numbers) if numbers else None,
            "maximum":max(numbers) if numbers else None,
            "interpretation":"Descriptive across comparable observed cases only; not a confidence interval."}


def _entries(entries):
    result=[]; names=set()
    for entry in entries:
        if not isinstance(entry,BenchmarkEntry): raise TypeError("Expected BenchmarkEntry objects")
        if entry.name in names: raise ValueError("Benchmark names must be unique")
        if len(result)>=100: raise ValueError("Benchmark section budget exceeded")
        names.add(entry.name); result.append(entry)
    if not result: raise ValueError("Benchmark requires at least one entry")
    return result


def benchmark_report_json(entries,*,title="Cross-modality explanation benchmark",metadata=None):
    """Benchmark entries as JSON."""
    if not isinstance(title,str): raise TypeError("Title must be a string")
    if metadata is not None and not isinstance(metadata,Mapping): raise TypeError("Metadata must be a mapping")
    return json.dumps({"schema_version":"1.0","title":title,"metadata":dict(metadata or {}),
                       "entries":[{"name":e.name,"description":e.description,"assurance":e.report.to_dict(),
                                   "policy":e.policy} for e in _entries(entries)]},allow_nan=False,ensure_ascii=True,indent=2)


def _e(value):
    return html.escape(str(value),quote=True)


def _number(value):
    return "—" if value is None else f"{_finite(value,'metric'):.6g}"


def _curve(details):
    steps=details["checkpoints"]; ranked=details["ranked"]; random=details["random_mean_curve"]
    if not (len(steps)==len(ranked)==len(random)): raise ValueError("Invalid benchmark curve")
    magnitude=max([abs(_finite(v,"curve value")) for v in ranked+random]+[1e-300])
    # Bounded width percentages; exact signed values remain in accessible table cells.
    def cell(v,cls):
        length=50*abs(v)/magnitude
        left=50-length if v<0 else 50
        return f'<td><span class="bartrack"><i class="{cls}" style="left:{left:.5f}%;width:{length:.5f}%"></i></span>{_number(v)}</td>'
    rows="".join(f"<tr><td>{_e(s)}</td>{cell(a,'ranked')}{cell(b,'random')}</tr>" for s,a,b in zip(steps,ranked,random))
    return f'<p class="muted">{_e(details["measure"])} · {_e(details["units"])}</p><div class="table"><table><thead><tr><th>Components</th><th>Ranked</th><th>Random mean</th></tr></thead><tbody>{rows}</tbody></table></div>'


def render_benchmark_html(entries,*,title="Cross-modality explanation benchmark"):
    """Benchmark entries as one HTML page."""
    if not isinstance(title,str): raise TypeError("Title must be a string")
    sections=[]
    for entry in _entries(entries):
        r=entry.report; m=r.metadata
        rows=[]; curves=[]
        for name,metric in r.metrics.items():
            reason=metric.details.get("reason","")
            if "within_tolerance" in metric.details: reason="within tolerance" if metric.details["within_tolerance"] else "outside tolerance"
            rows.append(f"<tr><td>{_e(name)}</td><td>{_number(metric.value)}</td><td>{_e(metric.status)}</td><td>{_e(reason)}</td></tr>")
            if name in ("deletion_advantage","insertion_advantage") and metric.status=="measured":
                curves.append(f"<h3>{_e(name.split('_')[0].title())} curve</h3>{_curve(metric.details)}")
        policy=""
        if entry.policy:
            policy=f'<h3>Application policy: {_e(entry.policy["status"].upper())}</h3><ul>'+ "".join(
                f'<li>{_e(p["metric"])} {_e(p["operator"])} {_number(p["threshold"])}: {_e(p["status"])} (observed {_number(p["value"])})</li>'
                for p in entry.policy.get("rules",[]))+"</ul>"
        warnings="".join(f"<li>{_e(w)}</li>" for w in r.warnings)
        sections.append(f'''<section><h2>{_e(entry.name)}</h2><p class="muted">{_e(m.get("modality",""))} · {_e(r.method)} · target {_e(r.target)} · {_e(m.get("output_scale",""))}</p>
<p>{_e(entry.description)}</p><div class="table"><table><thead><tr><th>Metric</th><th>Value</th><th>Evidence</th><th>Note</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
{"".join(curves)}{policy}<details><summary>Evidence limitations</summary><ul>{warnings}</ul></details></section>''')
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{_e(title)}</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6f4;color:#20342e;font:16px/1.55 system-ui,sans-serif}}main{{max-width:1000px;margin:auto;padding:24px 16px}}h1{{font-size:clamp(1.8rem,4vw,2.6rem);line-height:1.12}}h2{{font-size:1.32rem;margin:0}}h3{{font-size:1.05rem}}section{{background:white;border:1px solid #d8e2df;border-radius:12px;padding:20px;margin:18px 0}}.muted{{color:#45655b;font-size:.9rem;overflow-wrap:anywhere}}.table{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;text-align:left}}td,th{{border-bottom:1px solid #e0e7e4;padding:9px;overflow-wrap:anywhere}}th{{background:#eef4f1;font-size:.85rem}}.bartrack{{position:relative;display:block;height:9px;background:#edf3f0;border-radius:3px;margin:3px 0;width:100%;min-width:90px}}.bartrack:after{{content:'';position:absolute;left:50%;height:9px;border-left:1px solid #78928a}}.bartrack i{{position:absolute;top:0;height:9px;display:block}}.ranked{{background:#087e70}}.random{{background:#a8702e}}details{{margin-top:16px;font-size:.9rem}}footer{{font-size:.85rem;color:#45655b}}@media print{{body{{background:#fff}}section{{break-inside:avoid}}}}
</style></head><body><main><header><p class="muted">OpenAssure AI · assurance evidence</p><h1>{_e(title)}</h1><p>Ranked interventions are compared to seeded random controls at matched component counts. Metrics are diagnostic in their declared output units; no universal reliability score is implied.</p></header>
{"".join(sections)}<footer>Missing evidence does not silently pass. Synthetic support labels are not causal ground truth. Interpret all results in the stated model and intervention context.</footer></main></body></html>'''
