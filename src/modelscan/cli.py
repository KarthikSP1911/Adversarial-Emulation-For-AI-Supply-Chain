import json
from pathlib import Path

import typer

from modelscan import __version__, provenance
from modelscan.ingest import resolve_target
from modelscan.mcp import scan as mcp_scan
from modelscan.mcp.scanner import snapshot_of
from modelscan.models import InspectorResult, Severity, Status
from modelscan.provenance import baseline as baseline_mod
from modelscan.static import scan as static_scan

app = typer.Typer(help="modelscan: a pre-production checkpoint for AI models.")


@app.callback()
def main() -> None:
    """Keeps 'scan' as a subcommand (Typer collapses single-command apps otherwise)."""


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


def _root(target: str, files: list[Path]) -> Path:
    path = Path(target)
    return path if path.is_dir() else (files[0].parent if files else path)


def _emit(result: InspectorResult, json_out: bool, out: Path | None, header: str) -> None:
    payload = result.model_dump_json(indent=2)
    if out:
        out.write_text(payload)
    if json_out:
        typer.echo(payload)
    else:
        typer.echo(f"{header} - status: {result.status.value}")
        for f in result.findings:
            typer.echo(f"[{f.severity.value}] {f.rule_id} {f.file}: {f.message}")
        if result.error:
            typer.echo(f"error: {result.error}", err=True)
    critical = any(f.severity == Severity.CRITICAL for f in result.findings)
    raise typer.Exit(code=2 if critical else 0)


@app.command()
def scan(
    target: str = typer.Argument(..., help="File, folder, or hf://user/model"),
    json_out: bool = typer.Option(False, "--json", help="Print JSON output"),
    out: Path | None = typer.Option(None, "--out", help="Write JSON report to file"),
    baseline: Path | None = typer.Option(
        None, "--baseline", help="Baseline from 'modelscan baseline': detect hash, version and config changes"
    ),
) -> None:
    """Statically scan a model artifact and check its provenance."""
    files = resolve_target(target)
    root = _root(target, files)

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
    result.coverage += prov.coverage
    if prov.status == Status.ERROR:
        result.status = Status.ERROR
        result.error = "; ".join(e for e in (result.error, prov.error) if e)
    _emit(result, json_out, out, f"Scanned {len(files)} file(s)")


@app.command()
def baseline(
    target: str = typer.Argument(..., help="Folder of a model you trust"),
    out: Path = typer.Option(..., "--out", help="Where to write the baseline JSON"),
) -> None:
    """Record hashes, revision, config keys and dependencies of a trusted model."""
    files = resolve_target(target)
    root = _root(target, files)
    result = static_scan(files, root=root)
    if any(f.severity == Severity.CRITICAL for f in result.findings):
        typer.echo("Refusing to baseline: the scan found CRITICAL findings. Run 'modelscan scan' first.", err=True)
        raise typer.Exit(code=2)
    hashes = {r.path: r.sha256 for r in result.manifest if r.sha256}
    out.write_text(json.dumps(provenance.make_baseline(files, root, hashes), indent=2))
    typer.echo(f"Baseline of {len(hashes)} file(s) written to {out}")


@app.command("mcp-scan")
def mcp_scan_cmd(
    inputs: list[Path] = typer.Argument(..., help="tools/list JSON or MCP client config (mcpServers)"),
    pin: Path | None = typer.Option(None, "--pin", help="Snapshot to compare against (rug pull, schema, identity)"),
    write_pin: Path | None = typer.Option(None, "--write-pin", help="Save a snapshot of the first input"),
    json_out: bool = typer.Option(False, "--json", help="Print JSON output"),
    out: Path | None = typer.Option(None, "--out", help="Write JSON report to file"),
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
    _emit(result, json_out, out, f"Scanned {len(inputs)} MCP input(s)")
