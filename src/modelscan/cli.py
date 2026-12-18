import json
import sys
from pathlib import Path

import typer

from modelscan import __version__, provenance
from modelscan.ingest import open_target
from modelscan.ingest.hub import verify_published
from modelscan.mcp import scan as mcp_scan
from modelscan.mcp.scanner import snapshot_of
from modelscan.models import Severity, Status
from modelscan.provenance import baseline as baseline_mod
from modelscan.report import FORMATS, Report, build, render
from modelscan.report import format_for as report_format_for
from modelscan.report.renderers import text as report_text
from modelscan.static import scan as static_scan

app = typer.Typer(help="modelscan: a pre-production checkpoint for AI models.")


@app.callback()
def main() -> None:
    """Keeps 'scan' as a subcommand (Typer collapses single-command apps otherwise)."""


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


FAIL_ON = {"critical": Severity.CRITICAL, "high": Severity.HIGH, "medium": Severity.MEDIUM, "low": Severity.LOW}
_RANK = {Severity.CRITICAL: 0, Severity.HIGH: 1, Severity.MEDIUM: 2, Severity.LOW: 3, Severity.INFO: 4}


def _emit(report: Report, fmt: str, json_out: bool, out: Path | None, fail_on: str) -> None:
    """Print the report and exit 2 if any finding reaches the --fail-on severity."""
    if fail_on != "never" and fail_on not in FAIL_ON:
        raise typer.BadParameter(f"--fail-on must be one of: {', '.join([*FAIL_ON, 'never'])}")
    if fmt not in FORMATS:
        raise typer.BadParameter(f"--format must be one of: {', '.join(FORMATS)}")
    fmt = "json" if json_out else fmt
    if out:
        out.write_text(render(report, report_format_for(fmt, out)), encoding="utf-8")
    if fmt == "text":
        typer.echo(report_text(report, color=sys.stdout.isatty()))
    else:
        typer.echo(render(report, fmt))
    limit = FAIL_ON.get(fail_on)
    hit = limit is not None and any(_RANK[f.severity] <= _RANK[limit] for f in report.findings)
    raise typer.Exit(code=2 if hit else 0)


@app.command()
def scan(
    target: str = typer.Argument(..., help="File, folder, or hf://owner/name[@revision]"),
    json_out: bool = typer.Option(False, "--json", help="Same as --format json"),
    fmt: str = typer.Option("text", "--format", "-f", help="text, json, md, html or sarif"),
    out: Path | None = typer.Option(None, "--out", help="Also write the report to a file (format from --format, else the file suffix)"),
    fail_on: str = typer.Option("critical", "--fail-on", help="Exit 2 at this severity or worse: critical, high, medium, low, never"),
    baseline: Path | None = typer.Option(
        None, "--baseline", help="Baseline from 'modelscan baseline': detect hash, version and config changes"
    ),
    dest: Path | None = typer.Option(None, "--dest", help="For hf:// targets: keep the download here"),
) -> None:
    """Statically scan a model artifact and check its provenance."""
    with open_target(target, dest) as res:
        files, root = res.files, res.root
        base = None
        if baseline is not None:
            try:
                base = baseline_mod.load(baseline)
            except (OSError, ValueError) as exc:
                raise typer.BadParameter(f"Baseline {baseline}: {exc}") from exc

        result = static_scan(files, root=root, pinned=baseline_mod.pins_from(base) if base else None)
        hashes = {r.path: r.sha256 for r in result.manifest if r.sha256}
        prov = provenance.scan(files, root, hashes=hashes, base=base)

        result.findings += prov.findings
        result.coverage += res.notes + prov.coverage
        if res.hub:
            result.findings += verify_published(res.hub, hashes)
            result.coverage.append(
                f"hub: {len(res.hub.published)} file(s) compared with the SHA-256 the Hub publishes"
            )
        if prov.status == Status.ERROR:
            result.status = Status.ERROR
            result.error = "; ".join(e for e in (result.error, prov.error) if e)
    inspected = sum(1 for r in result.manifest if r.kind != "skipped")
    report = build(result, kind="model", target=target, inspected=inspected, total_inputs=len(files))
    _emit(report, fmt, json_out, out, fail_on)


@app.command()
def baseline(
    target: str = typer.Argument(..., help="Folder, or hf://owner/name[@rev], of a model you trust"),
    out: Path = typer.Option(..., "--out", help="Where to write the baseline JSON"),
    dest: Path | None = typer.Option(None, "--dest", help="For hf:// targets: keep the download here"),
) -> None:
    """Record hashes, revision, config keys and dependencies of a trusted model."""
    with open_target(target, dest) as res:
        result = static_scan(res.files, root=res.root)
        if any(f.severity == Severity.CRITICAL for f in result.findings):
            typer.echo("Refusing to baseline: the scan found CRITICAL findings. Run 'modelscan scan' first.", err=True)
            raise typer.Exit(code=2)
        hashes = {r.path: r.sha256 for r in result.manifest if r.sha256}
        if res.hub and verify_published(res.hub, hashes):
            typer.echo("Refusing to baseline: files do not match the Hub's published hashes.", err=True)
            raise typer.Exit(code=2)
        out.write_text(json.dumps(provenance.make_baseline(res.files, res.root, hashes), indent=2))
    typer.echo(f"Baseline of {len(hashes)} file(s) written to {out}")


@app.command("mcp-scan")
def mcp_scan_cmd(
    inputs: list[Path] = typer.Argument(..., help="tools/list JSON or MCP client config (mcpServers)"),
    pin: Path | None = typer.Option(None, "--pin", help="Snapshot to compare against (rug pull, schema, identity)"),
    write_pin: Path | None = typer.Option(None, "--write-pin", help="Save a snapshot of the first input"),
    json_out: bool = typer.Option(False, "--json", help="Same as --format json"),
    fmt: str = typer.Option("text", "--format", "-f", help="text, json, md, html or sarif"),
    out: Path | None = typer.Option(None, "--out", help="Also write the report to a file (format from --format, else the file suffix)"),
    fail_on: str = typer.Option("critical", "--fail-on", help="Exit 2 at this severity or worse: critical, high, medium, low, never"),
) -> None:
    """Scan MCP tool definitions, configs and tool outputs for poisoning."""
    for p in inputs:
        if not p.is_file():
            raise typer.BadParameter(f"File not found: {p}")
    result = mcp_scan(inputs, pin=pin)
    if write_pin:
        try:
            write_pin.write_text(json.dumps(snapshot_of(inputs[0]), indent=2))
            typer.echo(f"Snapshot written to {write_pin}", err=True)
        except ValueError as exc:
            raise typer.BadParameter(f"Cannot snapshot {inputs[0]}: {exc}") from exc
    unreadable = any(f.rule_id == "MCP-012" for f in result.findings)
    report = build(result, kind="mcp", target=", ".join(str(p) for p in inputs), total_inputs=len(inputs), unreadable=unreadable)
    _emit(report, fmt, json_out, out, fail_on)
