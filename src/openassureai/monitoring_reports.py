"""Portable review exports. HTML is offline, escaped, with no active content."""
from html import escape
from collections.abc import Iterable
import json

from .monitor_store import ReviewResult


def monitoring_report_json(reviews: Iterable[ReviewResult], *, indent=2):
    """Monitoring reviews as JSON."""
    items = list(reviews)
    if not 1 <= len(items) <= 100 or any(not isinstance(r, ReviewResult) for r in items):
        raise ValueError("Provide 1 to 100 monitoring review results")
    return json.dumps({"schema_version": "1.0", "reviews": [r.to_dict() for r in items]},
                      allow_nan=False, ensure_ascii=True, indent=indent, sort_keys=True)


def _fmt(v):
    if v is None:
        return "Unavailable"
    return format(v, ".6g") if isinstance(v, (float, int)) else str(v)


def render_monitoring_html(reviews: Iterable[ReviewResult], *, title="Explanation monitoring"):
    """Monitoring reviews as one HTML page."""
    source = json.loads(monitoring_report_json(reviews))
    def cells(*values):
        return "<tr>" + "".join("<td>" + escape(_fmt(v)) + "</td>" for v in values) + "</tr>"
    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>' + "".join(
            '<th scope="col">' + escape(h) + "</th>" for h in headers
        ) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    sections = []
    for item in source["reviews"]:
        r, d = item["report"], item["decision"]
        m = r["metadata"]; c = m["contract"]
        status = d["status"] if d["status"] in ("pass", "fail", "blocked") else "unknown"
        info = escape(f'{c["model_id"]} · {c["modality"]} · {c["method"]} · target {c["target"]} · {c["output_scale"]}')
        window_rows = [cells(label, m[label]["model_version"], m[label]["cohort"], m[label]["start"],
                             m[label]["end"], r["metrics"][label+"_count"]["value"]) for label in ("baseline","current")]
        rule_rows = [cells(x["metric"], x["operator"], x["threshold"], x["value"], x["status"]) for x in d["rules"]]
        gate_rows = [cells(x["metric"], x["minimum"], x["value"], x["status"]) for x in d["evidence_gates"]]
        metric_rows = [cells(k,v["value"],v["status"]) for k,v in r["metrics"].items()]
        features = [cells(x["feature"],100*x["baseline_share"],100*x["current_share"],100*x["share_delta"],
                         x["baseline_signed_share"],x["current_signed_share"]) for x in m["feature_profiles"]]
        warnings = "".join("<li>"+escape(w)+"</li>" for w in r["warnings"])
        evidence = escape(item["evidence_head"]["sha256"])
        event = escape(item["event_head"]["sha256"])
        sections.append(f'<section><div class="heading"><h2>{escape(item["event_id"])}</h2><span class="{status}">{status.upper()}</span></div>'
            f'<p>{info}</p><p>Policy: {escape(d["policy"]["policy_id"])} · evidence sequence {item["evidence_head"]["sequence"]}</p>'
            + table(["Window","Model version","Cohort","From (UTC)","To (exclusive)","Records"],window_rows)
            + "<h3>Policy thresholds</h3>"+table(["Metric","Operator","Threshold","Observed","Status"],rule_rows)
            + "<h3>Minimum evidence gates</h3>"+table(["Metric","Minimum","Observed","Status"],gate_rows)
            + "<h3>Feature magnitude distribution</h3>"+ (table(["Component","Baseline %","Current %","Change (pp)","Baseline signed share","Current signed share"],features) if features else "<p>Unavailable: both windows require nonzero attribution records.</p>")
            + "<h3>All measured diagnostics</h3>"+table(["Metric","Value","Status"],metric_rows)
            + f"<h3>Evidence binding</h3><p class='hash'>Snapshot SHA-256: {evidence}<br>Review event SHA-256: {event}<br>Report SHA-256: {escape(d['report_sha256'])}</p>"
            + "<ul>"+warnings+"</ul></section>")
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>"+escape(title)+"</title><style>"
        "*{box-sizing:border-box}body{font:15px/1.55 system-ui,sans-serif;background:#f3f6fa;color:#17253a;margin:0}"
        "main{max-width:1160px;margin:auto;padding:28px}h1{font-size:2.2rem;margin:0}h2{font-size:1.45rem;margin:0;overflow-wrap:anywhere}"
        "section{background:white;border:1px solid #d8e0eb;border-radius:14px;padding:24px;margin:24px 0}"
        ".heading{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}"
        ".pass,.fail,.blocked,.unknown{padding:5px 11px;font-weight:bold;border-radius:6px}.pass{background:#d7f5e4;color:#07552c}"
        ".fail{background:#ffdddd;color:#8b1d1d}.blocked,.unknown{background:#fff0ce;color:#704405}"
        ".scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:left}"
        "th,td{padding:9px 12px;border-bottom:1px solid #e3e7ef;overflow-wrap:anywhere}th{background:#edf2f8}"
        ".hash{overflow-wrap:anywhere;font:12px/1.6 monospace}li{margin:5px 0}@media(max-width:650px){main{padding:12px}section{padding:14px}h1{font-size:1.7rem}}"
        "</style><main><h1>"+escape(title)+"</h1><p>Model-conditional, application-defined evidence decisions. "
        "An exported review is not certification, a causal conclusion, nor a cryptographic signature.</p>"
        +"".join(sections)+"</main></html>")
