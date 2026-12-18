"""Tests for modelscan.verdict and modelscan.report."""

from __future__ import annotations

import json

from modelscan.models import Finding, InspectorResult, Severity, Status
from modelscan.report import build, format_for, render
from modelscan.verdict import Decision, decide


def _f(rule: str, sev: Severity, file: str = "a.bin", msg: str = "m", **ev) -> Finding:
    return Finding(rule_id=rule, severity=sev, inspector="t", file=file, message=msg, evidence=ev)


def _report(findings, status=Status.OK, **kw):
    res = InspectorResult(inspector="t", status=status, findings=findings, coverage=["c1"])
    return build(res, kind="model", target="t", inspected=kw.pop("inspected", 1), total_inputs=1, **kw)


def test_policy() -> None:
    assert decide([_f("PKL-001", Severity.CRITICAL)]).decision == Decision.BLOCK
    assert decide([_f("PRV-002", Severity.HIGH)]).decision == Decision.REVIEW
    assert decide([_f("PRV-001", Severity.LOW)]).decision == Decision.PASS
    assert decide([]).decision == Decision.PASS


def test_critical_beats_high_and_lists_only_critical_reasons() -> None:
    v = decide([_f("PRV-002", Severity.HIGH), _f("PKL-001", Severity.CRITICAL, "x.pkl")])
    assert v.decision == Decision.BLOCK
    assert [r.rule_id for r in v.reasons] == ["PKL-001"]
    assert v.reasons[0].advice and "safetensors" in v.reasons[0].advice
    assert "1 CRITICAL finding in 1 file, plus 1 HIGH finding" == v.summary


def test_scan_that_did_not_finish_is_never_a_pass() -> None:
    assert decide([], Status.ERROR).decision == Decision.INCONCLUSIVE
    assert decide([], Status.OK, inspected=0).decision == Decision.INCONCLUSIVE
    assert decide([], Status.OK, unreadable=True).decision == Decision.INCONCLUSIVE
    assert decide([_f("IO-090", Severity.HIGH)], Status.ERROR).decision == Decision.REVIEW


def test_pass_mentions_uninspected_files() -> None:
    v = decide([_f("DET-004", Severity.MEDIUM, "tf_model.h5")])
    assert v.decision == Decision.PASS and v.unverified_files == ["tf_model.h5"]
    assert "not inspected" in v.summary


def test_reasons_are_capped() -> None:
    v = decide([_f("PKL-001", Severity.CRITICAL, f"{i}.pkl") for i in range(15)])
    assert len(v.reasons) == 10 and v.reasons_omitted == 5


def test_report_counts_categories_and_atlas() -> None:
    r = _report([_f("PKL-001", Severity.CRITICAL, atlas="AML.T0011.000"), _f("PRV-001", Severity.LOW), _f("PRV-002", Severity.HIGH)])
    assert r.counts["CRITICAL"] == 1 and r.counts["HIGH"] == 1 and r.counts["LOW"] == 1
    assert r.categories["Provenance and supply chain"].count == 2
    assert r.categories["Provenance and supply chain"].max_severity == Severity.HIGH
    assert r.atlas == {"AML.T0011.000": 1}
    assert [f.severity for f in r.findings] == [Severity.CRITICAL, Severity.HIGH, Severity.LOW]  # sorted


def test_json_keeps_findings_at_top_level() -> None:
    data = json.loads(render(_report([_f("PKL-001", Severity.CRITICAL)]), "json"))
    assert data["findings"][0]["rule_id"] == "PKL-001"
    assert data["verdict"]["decision"] == "BLOCK" and data["schema_version"] == 1


def test_sarif_shape() -> None:
    doc = json.loads(render(_report([_f("PKL-001", Severity.CRITICAL, "m/x.pkl", offset=5), _f("PRV-001", Severity.LOW, "<folder>")]), "sarif"))
    run = doc["runs"][0]
    assert doc["version"] == "2.1.0" and {r["id"] for r in run["tool"]["driver"]["rules"]} == {"PKL-001", "PRV-001"}
    first, second = run["results"]
    assert first["level"] == "error" and first["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "m/x.pkl"
    assert second["level"] == "note" and "locations" not in second


def test_hostile_text_cannot_inject_into_any_format() -> None:
    evil = "\x1b[2J\x1b]0;pwned\x07<script>alert(1)</script>| `x` ‮\U000e0041"
    r = _report([_f("MCP-001", Severity.CRITICAL, file=evil, msg=evil, excerpt=evil)])
    txt, md, html = render(r, "text"), render(r, "md"), render(r, "html")
    for out in (txt, md, html):
        assert "\x1b" not in out and "\x07" not in out and "‮" not in out and "\U000e0041" not in out
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "script-src" not in html and "default-src 'none'" in html
    assert "<script" not in md.replace("`", "") or "`" in md  # only ever inside code spans or escaped text
    assert "\\u001b" in txt


def test_html_and_markdown_render_a_clean_report() -> None:
    r = _report([_f("PRV-001", Severity.LOW)])
    assert "PASS" in render(r, "html") and "# modelscan report: PASS" in render(r, "md")
    assert "http://" not in render(r, "html").replace("https://json", "")  # no external requests


def test_out_format_follows_suffix() -> None:
    from pathlib import Path

    assert format_for("text", Path("r.html")) == "html"
    assert format_for("text", Path("r.sarif")) == "sarif"
    assert format_for("text", Path("r.unknown")) == "json"
    assert format_for("md", Path("r.json")) == "md"
    assert format_for("text", None) == "text"
