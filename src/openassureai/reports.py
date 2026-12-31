"""Portable, offline, evidence-oriented explanation reports.

No model execution, remote resources or executable scripts are embedded in exports.
All values are validated and converted into strictly serializable JSON primitives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path
from typing import Any, Mapping
import numpy as np

from .core import Attribution
from .assurance import AssuranceReport
from .domains import Interpretation
from .optimization import OptimizationResult

SCHEMA_VERSION = "1.0"
MAX_ITEMS = 1000


def _plain(value: Any, depth: int = 0) -> Any:
    if depth > 12:
        raise ValueError("Report nesting limit exceeded")
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise ValueError("Reports cannot contain NaN or infinity")
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _plain(value.tolist(), depth + 1)
    if isinstance(value, Mapping):
        if len(value) > MAX_ITEMS:
            raise ValueError("Report mapping exceeds size limit")
        if len({str(k) for k in value})!=len(value):
            raise ValueError("Duplicate JSON key after conversion")
        return {str(k): _plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > MAX_ITEMS:
            raise ValueError("Report sequence exceeds size limit")
        return [_plain(v, depth + 1) for v in value]
    raise TypeError(f"Unsupported report value type: {type(value).__name__}")


def _json(value: Any) -> str:
    return json.dumps(_plain(value), ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)


def _number(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, (float, int)) and not isinstance(value, bool) else str(value)


def _input(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return "Not known" if value is None else str(value)
    return f"{value:,.0f}" if float(value).is_integer() and abs(value) < 1e15 else f"{value:,.6g}"


def _change(name: str, before: Any, after: Any) -> str:
    old, new = _input(before), _input(after)
    if old == new:  # The difference is too small to see after rounding.
        old, new = repr(before), repr(after)
    return f"<div>{escape(name)}: {escape(old)} → <b>{escape(new)}</b></div>"


def _alternatives(cf: dict) -> str:
    goal = f"{'below' if cf['target_direction'] == 'decrease' else 'at least'} {100 * cf['threshold']:.4g}%"
    text = f"<p>Score now: {cf['original_score']:.1%}. Looking for: {goal}.</p>"
    if not cf["alternatives"]:
        return text + f"<p>No verified alternatives found. Options tried: {cf['evaluated']}.</p>"
    rows = "".join(f"<tr><td>{i}</td><td>{a['target_score']:.1%}</td><td>" + "".join(
        _change(k, cf["original"][k], v) for k, v in a["values"].items() if v != cf["original"][k]) + "</td></tr>"
        for i, a in enumerate(cf["alternatives"], 1))
    return (text + "<div class='table-scroll'><table class='options'><thead><tr><th scope='col'>Option</th><th scope='col'>New score</th>"
            "<th scope='col'>What changes</th></tr></thead><tbody>" + rows + "</tbody></table></div>"
            "<p>All other inputs stay the same. The JSON report has the full values and edit costs.</p>")


def _table(rows: list[dict], columns: list[str]) -> str:
    head = "".join(f"<th scope='col'>{escape(c.replace('_', ' ').title())}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(_number(r.get(c, '—')))}</td>" for c in columns) + "</tr>" for r in rows)
    return f"<div class='table-scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


@dataclass(frozen=True)
class ExplanationReport:
    """A report made by :func:`build_report`, to save as a page or as data.

    None means a section was not supplied; it is never presented as a successful check.
    """
    report_id: str
    model_name: str
    target: str
    prediction: float
    attribution: Attribution | None = None
    assurance: AssuranceReport | None = None
    optimization: OptimizationResult | None = None
    interactions: list[dict[str, Any]] | None = None
    communities: list[list[str]] | None = None
    narrative: str | None = None
    interpretation: Interpretation | None = None
    context: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self):
        if not self.report_id or not self.model_name or not self.target:
            raise ValueError("Report ID, model name and target must be nonempty")
        if not isinstance(self.prediction, (int, float)) or not math.isfinite(self.prediction) or not 0 <= self.prediction <= 1:
            raise ValueError("Prediction must be a finite probability between 0 and 1")
        if self.attribution is not None and (str(self.attribution.target) != self.target or not math.isclose(float(self.attribution.prediction), self.prediction, abs_tol=1e-6)):
            raise ValueError("Attribution target or prediction does not match report")
        if self.assurance is not None and str(self.assurance.target) != self.target:
            raise ValueError("Assurance target does not match report")
        if self.optimization is not None and not math.isclose(float(self.optimization.original_score), self.prediction, abs_tol=1e-6):
            raise ValueError("Counterfactual original prediction does not match report")
        if self.interpretation is not None and (self.interpretation.target != self.target or not math.isclose(self.interpretation.prediction, self.prediction, abs_tol=1e-6)):
            raise ValueError("Domain interpretation target or prediction does not match report")
        _plain(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """The report as a dictionary."""
        return _plain({
            "schema_version": SCHEMA_VERSION,
            "report_id": self.report_id,
            "created_at": self.created_at,
            "model": {"name": self.model_name, "target": self.target, "prediction": self.prediction, "output_scale": "probability"},
            "attribution": None if self.attribution is None else {
                "method": self.attribution.method, "target": str(self.attribution.target),
                "prediction": self.attribution.prediction, "baseline": self.attribution.baseline,
                "fidelity": self.attribution.fidelity, "values": self.attribution.values,
                "summary": self.attribution.summary(), "metadata": self.attribution.metadata},
            "assurance": None if self.assurance is None else self.assurance.to_dict(),
            "counterfactuals": None if self.optimization is None else self.optimization.to_dict(),
            "interactions": self.interactions,
            "communities": self.communities,
            "narrative": self.narrative,
            "domain_interpretation": None if self.interpretation is None else self.interpretation.to_dict(),
            "context": self.context,
            "limitations": ["Attributions describe model behaviour, not causation.",
                            "Counterfactuals are hypothetical model-input changes, not guaranteed real-world interventions.",
                            "Quality metrics are diagnostics, not a universal probability of correctness."]})

    def export_json(self, path: str | Path) -> Path:
        """Save the report as JSON. Returns the path."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(_json(self.to_dict()) + "\n", encoding="utf-8")
        return dest

    def _repr_html_(self) -> str:
        """Show the report in a notebook. The frame keeps its styles away from the rest of the page."""
        return (f'<iframe title="Explanation report" sandbox srcdoc="{escape(self.to_html())}" '
                'style="width:100%;height:720px;border:1px solid #dce4ed;border-radius:8px"></iframe>')

    def to_html(self) -> str:
        """The report as one HTML page."""
        data = self.to_dict()
        title = escape(self.model_name)
        cards = [f"<section class='card'><h2>Prediction</h2><p class='hero'>{self.prediction:.1%}</p><p>Target: {escape(self.target)} · probability scale</p></section>"]
        att = data["attribution"]
        if att is not None:
            bars = []
            for item in att["summary"]:
                pct = min(100, max(0, item["magnitude_share_pct"]))
                color = "positive" if item["contribution"] >= 0 else "negative"
                bars.append(f"<div class='bar-row'><span>{escape(item['feature'])}</span><div class='track'><div class='{color}' style='width:{pct:.3f}%'></div></div><span>{item['contribution']:+.4g}</span></div>")
            cards.append(f"<section class='card'><h2>Local attribution · {escape(att['method'])}</h2><p>Signed contributions to target output; bar length shows share of total absolute contribution.</p>{''.join(bars)}<p>Baseline: {escape(_number(att['baseline']))}</p>{_compared_with(att['metadata'])}</section>")
        else:
            cards.append("<section class='card'><h2>Local attribution</h2><p>Not supplied.</p></section>")
        assurance = data["assurance"]
        if assurance is not None:
            rows = [{"metric": k, "value": "—" if v["value"] is None else _number(v["value"]), "status": v["status"]} for k,v in assurance["metrics"].items()]
            cards.append("<section class='card'><h2>Explanation assurance</h2>" + _table(rows, ["metric", "value", "status"]) + "<p>Scores are diagnostics, not universal trust scores.</p>" + "".join(f"<p class='warning'>{escape(w)}</p>" for w in assurance["warnings"]) + "</section>")
        else:
            cards.append("<section class='card'><h2>Explanation assurance</h2><p>Not assessed.</p></section>")
        cf = data["counterfactuals"]
        if cf is not None:
            cards.append("<section class='card'><h2>Counterfactual alternatives</h2>" + _alternatives(cf) + "</section>")
        else:
            cards.append("<section class='card'><h2>Counterfactual alternatives</h2><p>Not supplied.</p></section>")
        pairs = data["interactions"]
        if pairs is not None:
            cards.append("<section class='card'><h2>Feature interactions</h2>" + (_table(pairs, ["left", "right", "strength"]) if pairs else "<p>No interactions supplied.</p>") + "<p>Feature interaction graphs do not imply causal relationships.</p></section>")
        if data["communities"] is not None:
            cards.append("<section class='card'><h2>Feature communities</h2><p>" + escape(" · ".join(", ".join(c) for c in data["communities"])) + "</p></section>")
        domain = data["domain_interpretation"]
        if domain is not None:
            cards.append("<section class='card'><h2>Domain interpretation · " + escape(domain["domain"]) +
                         "</h2><p>Audience: " + escape(domain["audience"]) + "</p>" +
                         "".join("<p>" + escape(v) + "</p>" for v in domain["statements"]) +
                         "".join("<p class='warning'>" + escape(v) + "</p>" for v in domain["warnings"]) + "</section>")
        if self.narrative is not None:
            cards.append("<section class='card'><h2>Interpretation</h2><p>" + escape(self.narrative) + "</p></section>")
        cards.append("<section class='card'><h2>Scope and limitations</h2><ul>" + "".join(f"<li>{escape(s)}</li>" for s in data["limitations"]) + "</ul></section>")
        return """<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><meta name='color-scheme' content='light'><title>OpenAssure AI Report</title><style>
:root{font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:#17253b;background:#f3f6fa}*{box-sizing:border-box}body{max-width:1100px;margin:auto;padding:24px}header{margin-bottom:22px}h1{font-size:1.8rem;margin:0}h2{font-size:1.1rem;margin-top:0}.muted{color:#526477}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,430px),1fr));gap:16px}.card{background:white;border:1px solid #dce4ed;border-radius:12px;padding:20px;overflow-wrap:anywhere}.hero{font-size:2.6rem;font-weight:750;margin:8px 0}.bar-row{display:grid;grid-template-columns:minmax(90px,1fr) 2fr 68px;gap:8px;align-items:center;margin:10px 0;font-size:.85rem}.track{height:13px;background:#e9edf2;border-radius:6px;overflow:hidden}.positive,.negative{height:100%}.positive{background:#c76d4f}.negative{background:#278e81}.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.85rem}th,td{text-align:left;padding:9px;border-bottom:1px solid #e6ebf1;vertical-align:top}th{background:#f6f8fb}.options th{white-space:nowrap}.options th:last-child{width:70%}.warning{color:#92500b}footer{margin-top:20px;font-size:.8rem;color:#526477}@media print{body{background:white}.card{break-inside:avoid}}
</style></head><body><header><h1>OpenAssure AI · Explanation Report</h1><p class='muted'>""" + title + " · " + escape(self.report_id) + " · " + escape(self.created_at) + "</p></header><main class='grid'>" + "".join(cards) + "</main><footer>Offline static report · No external scripts or network resources · OpenAssure AI</footer></body></html>"

    def export_html(self, path: str | Path) -> Path:
        """Save the report as one HTML page. Returns the path."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(self.to_html(), encoding="utf-8")
        return dest


def _compared_with(metadata) -> str:
    """Say how many past cases the explanation used, when the method recorded it."""
    used, given = metadata.get("background_rows"), metadata.get("background_given")
    if type(used) is not int:
        return ""
    text = f"Compared with {used:,} past case{'' if used == 1 else 's'}"
    if type(given) is int and given > used:
        text += f", picked at random from the {given:,} provided"
    return f"<p>{text}.</p>"


def build_report(*, report_id: str, model_name: str, target: Any, prediction: float,
                 attribution: Attribution | None = None, assurance: AssuranceReport | None = None,
                 optimization: OptimizationResult | None = None, interactions: list[dict] | None = None,
                 communities: list[list[str]] | None = None, narrative: str | None = None,
                 interpretation: Interpretation | None = None,
                 context: dict | None = None, created_at: str | None = None) -> ExplanationReport:
    """Put results you already have into one :class:`ExplanationReport`. Nothing is calculated again."""
    kwargs = {} if created_at is None else {"created_at": created_at}
    return ExplanationReport(report_id=report_id, model_name=model_name, target=str(target),
                             prediction=float(prediction), attribution=attribution,
                             assurance=assurance, optimization=optimization,
                             interactions=interactions, communities=communities,
                             narrative=narrative, interpretation=interpretation, context=context or {}, **kwargs)
