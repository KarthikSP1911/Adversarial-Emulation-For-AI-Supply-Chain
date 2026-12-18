import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import typer

from .hub import HubError, HubModel, fetch


@dataclass
class Resolved:
    files: list[Path]
    root: Path
    hub: HubModel | None = None
    notes: list[str] = field(default_factory=list)


def resolve_target(target: str) -> list[Path]:
    """Local files only. Use ``open_target`` for ``hf://`` targets."""
    if target.startswith("hf://"):
        raise typer.BadParameter("hf:// targets are fetched by open_target()")
    path = Path(target)
    if not path.exists():
        raise typer.BadParameter(f"Path not found: {target}")
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file())


@contextmanager
def open_target(target: str, dest: Path | None = None) -> Iterator[Resolved]:
    """Yield the files to scan. Hub downloads go to ``dest``, or a temp folder removed afterwards."""
    if not target.startswith("hf://"):
        files = resolve_target(target)
        path = Path(target)
        yield Resolved(files, path if path.is_dir() else (files[0].parent if files else path))
        return

    tmp = None if dest else Path(tempfile.mkdtemp(prefix="modelscan-hf-"))
    folder = dest or tmp
    try:
        try:
            model = fetch(target, folder)
        except HubError as exc:
            raise typer.BadParameter(str(exc)) from exc
        note = f"hub: {model.repo_id} at commit {model.revision}"
        yield Resolved(model.files, model.root, model, [note + (f", kept in {dest}" if dest else "")])
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
