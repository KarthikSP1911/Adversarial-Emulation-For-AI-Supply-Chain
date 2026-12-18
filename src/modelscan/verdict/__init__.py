"""Turns a list of findings into one decision, with the reasons behind it.

The policy is deliberately small and has no scores or weights, so anyone can
predict it:

* ``BLOCK``        any CRITICAL finding.
* ``REVIEW``       no CRITICAL, at least one HIGH.
* ``INCONCLUSIVE`` nothing CRITICAL or HIGH, but the scan could not finish
                   (a checker failed, nothing was inspected, or an MCP input
                   was unreadable or empty). Never reported as a pass.
* ``PASS``         everything else. MEDIUM and LOW findings are listed as notes.

PASS means these checks found nothing serious. It is not a proof of safety.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from modelscan.models import Finding, Severity, Status

ORDER = [Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM, Severity.LOW, Severity.INFO]
RANK = {s: i for i, s in enumerate(ORDER)}
MAX_REASONS = 10

# Rule ID prefix -> category shown in reports.
CATEGORIES: dict[str, str] = {
    "PKL": "Code execution (pickle)",
    "RCS": "Shipped code",
    "TPL": "Chat template",
    "FMT": "Format-specific",
    "SFT": "File structure",
    "ARC": "File structure",
    "DET": "File structure",
    "IO": "File structure",
    "INT": "Integrity",
    "PRV": "Provenance and supply chain",
    "MCP": "MCP tool security",
}

# What to do next, by exact rule ID first, then by prefix.
ADVICE: dict[str, str] = {
    "PKL": "Do not load this file. Get the weights as safetensors from a source you trust.",
    "RCS": "Read the shipped Python file before enabling trust_remote_code. Prefer a model that needs none.",
    "TPL": "Replace the chat template with a known-good one before rendering it.",
    "ARC": "Do not extract this archive with a standard tool. Re-download from the original source.",
    "SFT": "Treat the file as tampered: re-download it and compare hashes.",
    "DET": "The file is not what its name says. Do not open it with the loader its extension suggests.",
    "INT-001": "A file changed after it was approved. Re-download and investigate before use.",
    "INT": "Compare the files with a trusted source and re-download any that differ.",
    "PRV-003": "The file differs from what the hub recorded at download. Re-download it.",
    "PRV-004": "Do not pass trust_remote_code=True. Review the referenced code first.",
    "PRV-007": "Install dependencies only from your own index, pinned by hash.",
    "PRV-013": "The download does not match the Hub's published hash. Discard it and retry.",
    "PRV": "Check the model's origin and compare it with a baseline you trust.",
    "MCP-005": "Re-approve the server only after reading what changed.",
    "MCP-011": "Verify the server's identity and launch command before connecting.",
    "MCP": "Do not connect an agent to this server until the flagged text is reviewed.",
}


class Decision(str, Enum):
    BLOCK = "BLOCK"
    REVIEW = "REVIEW"
    INCONCLUSIVE = "INCONCLUSIVE"
    PASS = "PASS"


class Reason(BaseModel):
    rule_id: str
    severity: Severity
    file: str
    message: str
    advice: str | None = None
    evidence: dict = Field(default_factory=dict)


class Verdict(BaseModel):
    decision: Decision
    summary: str
    action: str
    reasons: list[Reason] = Field(default_factory=list)
    reasons_omitted: int = 0
    unverified_files: list[str] = Field(default_factory=list)


_ACTIONS = {
    Decision.BLOCK: "Do not load, deploy or connect this. Investigate the CRITICAL findings first.",
    Decision.REVIEW: "A person should review the HIGH findings before this is used.",
    Decision.INCONCLUSIVE: "The scan could not finish. Fix the errors and scan again; do not treat this as safe.",
    Decision.PASS: "No serious findings from these checks. This is not proof of safety.",
}


def category_of(rule_id: str) -> str:
    return CATEGORIES.get(rule_id.split("-", 1)[0], "Other")


def advice_for(rule_id: str) -> str | None:
    return ADVICE.get(rule_id) or ADVICE.get(rule_id.split("-", 1)[0])


def sort_key(f: Finding) -> tuple:
    return (RANK[f.severity], f.rule_id, f.file, f.offset or 0, f.message)


def decide(
    findings: list[Finding],
    status: Status = Status.OK,
    inspected: int | None = None,
    unreadable: bool = False,
) -> Verdict:
    """``inspected`` is how many inputs were actually examined (None = unknown)."""
    ranked = sorted(findings, key=sort_key)
    crit = [f for f in ranked if f.severity == Severity.CRITICAL]
    high = [f for f in ranked if f.severity == Severity.HIGH]
    unverified = sorted({f.file for f in findings if f.rule_id in ("DET-003", "DET-004", "IO-001")})

    if crit:
        decision, driving = Decision.BLOCK, crit
    elif high:
        decision, driving = Decision.REVIEW, high
    elif status == Status.ERROR or inspected == 0 or unreadable:
        decision, driving = Decision.INCONCLUSIVE, []
    else:
        decision, driving = Decision.PASS, []

    reasons = [
        Reason(
            rule_id=f.rule_id, severity=f.severity, file=f.file, message=f.message,
            advice=advice_for(f.rule_id), evidence=f.evidence,
        )
        for f in driving[:MAX_REASONS]
    ]  # fmt: skip
    return Verdict(
        decision=decision,
        summary=_summary(decision, crit, high, ranked, inspected, unverified),
        action=_ACTIONS[decision],
        reasons=reasons,
        reasons_omitted=max(0, len(driving) - MAX_REASONS),
        unverified_files=unverified,
    )


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _summary(decision, crit, high, ranked, inspected, unverified) -> str:
    if decision == Decision.BLOCK:
        files = len({f.file for f in crit})
        return f"{_plural(len(crit), 'CRITICAL finding')} in {_plural(files, 'file')}" + (
            f", plus {_plural(len(high), 'HIGH finding')}" if high else ""
        )
    if decision == Decision.REVIEW:
        return f"{_plural(len(high), 'HIGH finding')} in {_plural(len({f.file for f in high}), 'file')}"
    if decision == Decision.INCONCLUSIVE:
        why = "nothing was inspected" if inspected == 0 else "a check failed or an input was unreadable"
        return f"The scan did not complete: {why}"
    notes = len(ranked)
    text = "No serious findings" + (f"; {_plural(notes, 'lower-severity note')}" if notes else "")
    if unverified:
        text += f"; {_plural(len(unverified), 'file')} not inspected"
    return text
