"""Model provenance and supply-chain checks (PRV-* rules).

Everything here is offline and read-only: model card and config text, hub download
records, shipped dependency lists, adapter files and an optional saved baseline.

Rule IDs
--------
- PRV-001  No source information (model card missing or empty)
- PRV-002  Suspicious origin reference (URL, local path, parent path)
- PRV-003  Hub download record disagrees with the file (hash, mixed revisions)
- PRV-004  Config loads custom code (auto_map, trust_remote_code)
- PRV-005  Suspicious or implausible config content
- PRV-006  Weights disagree with config or shard index
- PRV-007  Dependency risk (index override, URL installs, typosquats, scripts)
- PRV-008  LoRA / PEFT adapter integrity
- PRV-009  Version or file set changed since baseline
- PRV-010  Config drift since baseline
- PRV-011  Dependency drift since baseline
- PRV-012  Baseline unusable (fail closed)
- PRV-013  hf:// download differs from the Hub's published SHA-256 (raised by ingest)
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from modelscan.models import Finding, InspectorResult, Severity, Status

from . import adapter, baseline, common, config, deps, metadata
from .common import Folder, finding

__all__ = ["make_baseline", "scan"]


def _folder(files: list[Path], root: Path, hashes: dict[str, str] | None) -> Folder:
    index: dict[str, Path] = {}
    for p in files:
        try:
            index[p.absolute().relative_to(root.absolute()).as_posix()] = p
        except ValueError:
            index[p.as_posix()] = p
    return Folder(root=root, files=index, hashes=hashes or {})


def make_baseline(files: list[Path], root: Path, hashes: dict[str, str] | None = None) -> dict[str, Any]:
    return baseline.make_baseline(_folder(files, root, hashes))


def scan(
    files: list[Path],
    root: Path,
    hashes: dict[str, str] | None = None,
    base: dict[str, Any] | None = None,
) -> InspectorResult:
    """Run every provenance check. A check that crashes is reported, never skipped."""
    folder = _folder(files, root, hashes)
    findings: list[Finding] = []
    coverage: list[str] = []
    errors: list[str] = []

    def run(name: str, fn: Callable[[], list[Finding]]) -> None:
        try:
            findings.extend(fn())
        except Exception as exc:  # noqa: BLE001 - fail closed
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            findings.append(finding(
                "PRV-012" if name == "baseline" else "IO-090", Severity.HIGH, "<folder>",
                f"provenance.{name} failed ({type(exc).__name__}: {exc}); not verified",
            ))  # fmt: skip

    def hub() -> list[Finding]:
        found, notes = metadata.check_hub_records(folder)
        coverage.extend(notes)
        return found

    card = metadata.model_card(folder)
    declared = card[1].get("base_model") if card else None
    card_bases = [str(b) for b in declared] if isinstance(declared, list) else ([str(declared)] if declared else [])

    run("model_card", lambda: metadata.check_card(folder))
    run("origin", lambda: metadata.check_origins(folder))
    run("hub_records", hub)
    run("remote_code", lambda: config.check_remote_code(folder))
    run("config", lambda: config.check_config_content(folder))
    run("weights", lambda: config.check_weights_vs_config(folder))
    run("dependencies", lambda: deps.check(folder))
    run("adapter", lambda: adapter.check(folder, card_bases))
    if base is not None:
        run("baseline", lambda: baseline.compare(folder, base))
        coverage.append(f"baseline: compared {len(base.get('files', {}))} file(s)")
    else:
        coverage.append("provenance: no baseline supplied; version-change checks did not run")
    coverage.append("provenance: checks read local files only; the hub is contacted only by the hf:// download")
    return InspectorResult(
        inspector=common.INSPECTOR,
        status=Status.ERROR if errors else Status.OK,
        findings=findings,
        coverage=coverage,
        error="; ".join(errors) or None,
    )
