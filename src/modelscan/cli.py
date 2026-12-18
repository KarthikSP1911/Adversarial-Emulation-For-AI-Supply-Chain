import json
from pathlib import Path

import typer

from modelscan import __version__, provenance
from modelscan.ingest import open_target
from modelscan.ingest.hub import verify_published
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
    target: str = typer.Argument(..., help="File, folder, or hf://owner/name[@revision]"),
    json_out: bool = typer.Option(False, "--json", help="Print JSON output"),
    out: Path | None = typer.Option(None, "--out", help="Write JSON report to file"),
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
    _emit(result, json_out, out, f"Scanned {len(files)} file(s)")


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
