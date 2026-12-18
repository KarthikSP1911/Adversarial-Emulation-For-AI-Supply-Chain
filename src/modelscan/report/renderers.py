"""Renderers. All text from findings goes through ``clean`` first."""

from __future__ import annotations

import html as _html
import json
import re
import unicodedata

from modelscan.models import Severity
from modelscan.verdict import Decision, ORDER

from . import Report

MAX_FIELD = 300
_ICON = {Decision.BLOCK: "BLOCK", Decision.REVIEW: "REVIEW", Decision.INCONCLUSIVE: "INCONCLUSIVE", Decision.PASS: "PASS"}
_SARIF_LEVEL = {
    Severity.CRITICAL: "error", Severity.HIGH: "error", Severity.MEDIUM: "warning",
    Severity.LOW: "note", Severity.INFO: "note",
}  # fmt: skip
_COLOR = {Decision.BLOCK: "\033[1;31m", Decision.REVIEW: "\033[1;33m", Decision.INCONCLUSIVE: "\033[1;35m", Decision.PASS: "\033[1;32m"}
_SEV_COLOR = {"CRITICAL": "\033[31m", "HIGH": "\033[33m", "MEDIUM": "\033[36m", "LOW": "\033[2m", "INFO": "\033[2m"}


def clean(value: object, limit: int = MAX_FIELD) -> str:
    """Make attacker-controlled text safe to print: no escapes, controls or invisible characters."""
    s = str(value)
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if ch in "\n\r\t":
            out.append(" ")
        elif cat in ("Cc", "Cf", "Cs", "Co") or 0xE0000 <= ord(ch) <= 0xE007F:
            out.append(f"\\u{ord(ch):04x}" if ord(ch) <= 0xFFFF else f"\\U{ord(ch):08x}")
        else:
            out.append(ch)
    t = "".join(out)
    return t if len(t) <= limit else t[: limit - 3] + "..."


def _code(value: object) -> str:
    """Markdown inline code that the content cannot break out of."""
    return "`" + clean(value).replace("`", "'") + "`"


def _evidence(ev: dict) -> str:
    items = [f"{k}={clean(v, 80)}" for k, v in sorted(ev.items()) if k != "atlas" and v not in (None, "", [], {})]
    return ", ".join(items[:6])


# --- JSON -------------------------------------------------------------------


def json_(r: Report) -> str:
    return r.model_dump_json(indent=2)


# --- terminal text ------------------------------------------------------------


def text(r: Report, color: bool = False) -> str:
    def c(code: str, s: str) -> str:
        return f"{code}{s}\033[0m" if color else s

    v = r.verdict
    unit = "file(s)" if r.kind == "model" else "MCP input(s)"
    lines = [f"Scanned {r.total_inputs if r.total_inputs is not None else '?'} {unit} - status: {r.status.value}", ""]
    lines.append(f"{c(_COLOR[v.decision], 'VERDICT: ' + _ICON[v.decision])}  {v.summary}")
    lines.append(f"  {v.action}")
    sev = "  ".join(f"{s.value} {r.counts[s.value]}" for s in ORDER if r.counts.get(s.value))
    lines.append(f"  Findings: {sev or 'none'}")
    if r.categories:
        lines.append("  By area:  " + "; ".join(f"{k} ({x.count})" for k, x in r.categories.items()))
    if v.reasons:
        lines += ["", "Why:"]
        for x in v.reasons:
            lines.append(f"  [{x.severity.value}] {x.rule_id} {clean(x.file)}: {clean(x.message)}")
            if x.advice:
                lines.append(f"      -> {x.advice}")
        if v.reasons_omitted:
            lines.append(f"  ... and {v.reasons_omitted} more (see all findings below)")
    if r.findings:
        lines += ["", "All findings:"]
        for f in r.findings:
            lines.append(f"{c(_SEV_COLOR[f.severity.value], '[' + f.severity.value + ']')} {f.rule_id} {clean(f.file)}: {clean(f.message)}")
    if v.unverified_files:
        lines += ["", f"Not inspected ({len(v.unverified_files)}): " + ", ".join(clean(x, 60) for x in v.unverified_files[:8])]
    if r.error:
        lines += ["", f"Errors: {clean(r.error, 600)}"]
    lines += ["", "Limits: " + " ".join(r.limitations)]
    return "\n".join(lines)


# --- Markdown -----------------------------------------------------------------


def markdown(r: Report) -> str:
    v = r.verdict
    out = [f"# modelscan report: {v.decision.value}", "", f"**{clean(v.summary)}.** {v.action}", ""]
    out += [
        f"- Target: {_code(r.target)} ({r.kind})",
        f"- Generated: {r.generated_at} by modelscan {r.tool_version}",
        f"- Status: {r.status.value}",
        "",
        "## Findings by severity",
        "",
        "| Severity | Count |",
        "| --- | ---: |",
    ]
    out += [f"| {s.value} | {r.counts[s.value]} |" for s in ORDER]
    if r.categories:
        out += ["", "## By area", "", "| Area | Findings | Worst |", "| --- | ---: | --- |"]
        out += [f"| {k} | {x.count} | {x.max_severity.value} |" for k, x in r.categories.items()]
    if v.reasons:
        out += ["", "## Why this verdict", ""]
        for x in v.reasons:
            out.append(f"- **{x.severity.value}** {x.rule_id} {_code(x.file)}: {clean(x.message)}")
            if x.advice:
                out.append(f"  - Next step: {x.advice}")
            ev = _evidence(x.evidence)
            if ev:
                out.append(f"  - Evidence: {_code(ev)}")
        if v.reasons_omitted:
            out.append(f"- ... and {v.reasons_omitted} more in the full list")
    if r.findings:
        out += ["", "## All findings", "", "| Severity | Rule | File | Message |", "| --- | --- | --- | --- |"]
        for f in r.findings:
            out.append(f"| {f.severity.value} | {f.rule_id} | {_code(f.file)} | {clean(f.message).replace('|', '/')} |")
    if r.atlas:
        out += ["", "## MITRE ATLAS techniques", ""] + [f"- {k}: {n} finding(s)" for k, n in r.atlas.items()]
    if v.unverified_files:
        out += ["", "## Not inspected", ""] + [f"- {_code(x)}" for x in v.unverified_files]
    out += ["", "## What was checked", ""] + [f"- {clean(c, 500)}" for c in r.coverage]
    out += ["", "## Limits", ""] + [f"- {x}" for x in r.limitations]
    if r.error:
        out += ["", f"> Errors: {clean(r.error, 600)}"]
    return "\n".join(out) + "\n"


# --- HTML (one file, no scripts, no external requests) ------------------------

_CSS = """
body{font:15px/1.5 system-ui,sans-serif;margin:0;background:#f6f7f9;color:#1c1f24}
main{max-width:980px;margin:0 auto;padding:24px}
.banner{padding:20px 24px;border-radius:10px;color:#fff}
.BLOCK{background:#b42318}.REVIEW{background:#b54708}.INCONCLUSIVE{background:#6941c6}.PASS{background:#067647}
.banner h1{margin:0 0 4px;font-size:26px}.banner p{margin:2px 0}
section{background:#fff;border:1px solid #e3e6ea;border-radius:10px;padding:16px 20px;margin-top:16px}
h2{margin:0 0 10px;font-size:17px}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #eceff2;vertical-align:top}
code{font:13px ui-monospace,Consolas,monospace;background:#f0f2f5;padding:1px 4px;border-radius:4px;word-break:break-all}
.sev{font-weight:600;font-size:12px;padding:2px 7px;border-radius:999px;color:#fff;white-space:nowrap}
.s-CRITICAL{background:#b42318}.s-HIGH{background:#dc6803}.s-MEDIUM{background:#0e7090}.s-LOW{background:#667085}.s-INFO{background:#98a2b3}
.muted{color:#667085}li{margin:3px 0}
"""


def html(r: Report) -> str:
    e = lambda x, n=MAX_FIELD: _html.escape(clean(x, n), quote=True)  # noqa: E731
    v = r.verdict
    rows = "".join(
        f'<tr><td><span class="sev s-{f.severity.value}">{f.severity.value}</span></td><td>{e(f.rule_id)}</td>'
        f"<td><code>{e(f.file)}</code></td><td>{e(f.message)}</td></tr>"
        for f in r.findings
    )
    reasons = "".join(
        f'<li><span class="sev s-{x.severity.value}">{x.severity.value}</span> {e(x.rule_id)} <code>{e(x.file)}</code>: {e(x.message)}'
        + (f'<br><span class="muted">Next step: {e(x.advice)}</span>' if x.advice else "")
        + (f'<br><span class="muted">Evidence: <code>{e(_evidence(x.evidence), 400)}</code></span>' if _evidence(x.evidence) else "")
        + "</li>"
        for x in v.reasons
    )
    cats = "".join(f"<tr><td>{e(k)}</td><td>{x.count}</td><td>{x.max_severity.value}</td></tr>" for k, x in r.categories.items())
    counts = " &middot; ".join(f"{s.value} {r.counts[s.value]}" for s in ORDER)
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">',
        f"<title>modelscan: {v.decision.value}</title><style>{_CSS}</style></head><body><main>",
        f'<div class="banner {v.decision.value}"><h1>{v.decision.value}</h1><p>{e(v.summary)}</p><p>{e(v.action)}</p></div>',
        f"<section><h2>Overview</h2><p>Target <code>{e(r.target)}</code> ({e(r.kind)}) &middot; status {r.status.value} &middot; "
        f'{e(r.generated_at)} &middot; modelscan {e(r.tool_version)}</p><p class="muted">{counts}</p></section>',
    ]
    if reasons:
        parts.append(f"<section><h2>Why this verdict</h2><ul>{reasons}</ul>"
                     + (f'<p class="muted">... and {v.reasons_omitted} more below.</p>' if v.reasons_omitted else "") + "</section>")  # fmt: skip
    if cats:
        parts.append(f"<section><h2>By area</h2><table><tr><th>Area</th><th>Findings</th><th>Worst</th></tr>{cats}</table></section>")
    if rows:
        parts.append(f"<section><h2>All findings</h2><table><tr><th>Severity</th><th>Rule</th><th>File</th><th>Message</th></tr>{rows}</table></section>")
    if v.unverified_files:
        parts.append("<section><h2>Not inspected</h2><ul>" + "".join(f"<li><code>{e(x)}</code></li>" for x in v.unverified_files) + "</ul></section>")
    if r.atlas:
        parts.append("<section><h2>MITRE ATLAS techniques</h2><ul>" + "".join(f"<li>{e(k)}: {n} finding(s)</li>" for k, n in r.atlas.items()) + "</ul></section>")
    parts.append("<section><h2>What was checked</h2><ul>" + "".join(f"<li>{e(c, 500)}</li>" for c in r.coverage) + "</ul>"
                 + "<h2>Limits</h2><ul>" + "".join(f"<li>{e(x)}</li>" for x in r.limitations) + "</ul>"
                 + (f"<p><b>Errors:</b> {e(r.error, 600)}</p>" if r.error else "") + "</section></main></body></html>")  # fmt: skip
    return "".join(parts)


# --- SARIF 2.1.0 (GitHub code scanning and other CI viewers) -------------------


def sarif(r: Report) -> str:
    rules: dict[str, dict] = {}
    results = []
    for f in r.findings:
        rules.setdefault(f.rule_id, {"id": f.rule_id, "name": f.rule_id.replace("-", ""), "shortDescription": {"text": clean(f.message, 100)}})
        res: dict = {
            "ruleId": f.rule_id,
            "level": _SARIF_LEVEL[f.severity],
            "message": {"text": clean(f.message)},
            "properties": {"severity": f.severity.value, "inspector": f.inspector, "evidence": json.loads(json.dumps(f.evidence, default=str))},
        }
        if f.file and not f.file.startswith("<"):
            loc = {"artifactLocation": {"uri": re.sub(r"[\x00-\x1f]", "", f.file.split("!")[0]).replace("\\", "/")}}
            if f.offset is not None:
                loc["region"] = {"byteOffset": f.offset, "byteLength": 1}
            res["locations"] = [{"physicalLocation": loc}]
        results.append(res)
    doc = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {"name": "modelscan", "version": r.tool_version, "rules": list(rules.values())}},
            "results": results,
            "properties": {"verdict": r.verdict.decision.value, "target": r.target},
        }],
    }  # fmt: skip
    return json.dumps(doc, indent=2)
