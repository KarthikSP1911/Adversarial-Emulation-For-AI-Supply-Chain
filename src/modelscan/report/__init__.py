"""Builds the final report and renders it as text, JSON, Markdown, HTML or SARIF.

JSON keeps ``findings`` at the top level. Every other renderer escapes finding
text first: tool descriptions, file names and excerpts come from the thing being
scanned, so they can hold terminal escapes, HTML or Markdown.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from modelscan import __version__
from modelscan.models import Finding, InspectorResult, Severity, Status
from modelscan.verdict import ORDER, Verdict, category_of, decide, sort_key

SCHEMA_VERSION = 1
FORMATS = ("text", "json", "md", "html", "sarif")
SUFFIX_FORMAT = {".json": "json", ".md": "md", ".html": "html", ".htm": "html", ".sarif": "sarif"}

LIMITATIONS = [
    "Static checks only: files and text were read, never loaded or executed.",
    "No findings means none were found by these checks, not that none exist.",
]


class CategorySummary(BaseModel):
    count: int
    max_severity: Severity


class Report(BaseModel):
    schema_version: int = SCHEMA_VERSION
    tool: str = "modelscan"
    tool_version: str = __version__
    generated_at: str
    kind: str  # "model" or "mcp"
    target: str
    inspected: int | None = None
    total_inputs: int | None = None
    status: Status
    error: str | None = None
    verdict: Verdict
    counts: dict[str, int]
    categories: dict[str, CategorySummary]
    atlas: dict[str, int] = Field(default_factory=dict)
    findings: list[Finding]
    coverage: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=lambda: list(LIMITATIONS))
    manifest: list[dict] = Field(default_factory=list)


def build(
    result: InspectorResult,
    *,
    kind: str,
    target: str,
    inspected: int | None = None,
    total_inputs: int | None = None,
    unreadable: bool = False,
) -> Report:
    findings = sorted(result.findings, key=sort_key)
    counts = Counter(f.severity for f in findings)
    cats: dict[str, CategorySummary] = {}
    for f in findings:  # sorted, so the first finding of a category is its worst
        name = category_of(f.rule_id)
        cur = cats.get(name)
        cats[name] = CategorySummary(count=(cur.count if cur else 0) + 1, max_severity=cur.max_severity if cur else f.severity)
    atlas = Counter(str(f.evidence["atlas"]) for f in findings if f.evidence.get("atlas"))
    manifest = [r.model_dump() for r in getattr(result, "manifest", [])]
    return Report(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        kind=kind,
        target=target,
        inspected=inspected,
        total_inputs=total_inputs,
        status=result.status,
        error=result.error,
        verdict=decide(findings, result.status, inspected, unreadable),
        counts={s.value: counts.get(s, 0) for s in ORDER},
        categories=cats,
        atlas=dict(sorted(atlas.items())),
        findings=findings,
        coverage=result.coverage,
        manifest=manifest,
    )


def render(report: Report, fmt: str) -> str:
    from . import renderers as r

    return {"text": r.text, "json": r.json_, "md": r.markdown, "html": r.html, "sarif": r.sarif}[fmt](report)


def format_for(fmt: str, out: Path | None) -> str:
    """Pick the file format for ``--out``: explicit --format, else the suffix, else JSON."""
    if fmt != "text":
        return fmt
    return SUFFIX_FORMAT.get(out.suffix.lower(), "json") if out else "text"
