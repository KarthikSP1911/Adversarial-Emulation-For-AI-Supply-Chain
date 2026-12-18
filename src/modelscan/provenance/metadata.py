"""Where the model says it came from, and whether the files match that claim.

Offline only. Reads the model card, the origin fields in config files, and the
``.cache/huggingface/download/*.metadata`` records that ``hf download`` leaves
beside each file (commit, ETag). For LFS files the ETag *is* the SHA-256, so a
modified weight file is caught without any network access.

Rules: PRV-001 no source information, PRV-002 suspicious origin reference,
PRV-003 hub record disagrees with the file.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from modelscan.models import Finding, Severity

from . import common as C
from .common import Folder, finding

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".h5", ".keras", ".npz")
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX40 = re.compile(r"[0-9a-f]{40}")
HF_ID = re.compile(r"^[\w.\-]+(/[\w.\-]+)?$")
MAX_GIT_BLOB_HASH = 64 * 1024 * 1024


def parse_front_matter(text: str) -> dict[str, object]:
    """Minimal YAML front matter: ``key: value`` and ``key:`` + ``- item`` lists."""
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end == -1:
        return {}
    out: dict[str, object] = {}
    key: str | None = None
    for raw in text[3:end].splitlines():
        line = raw.rstrip()
        if re.match(r"^\s+-\s+", line) and key:
            cur = out.get(key)
            out[key] = (cur if isinstance(cur, list) else []) + [line.split("-", 1)[1].strip().strip("'\"")]
        elif m := re.match(r"^([A-Za-z_][\w\-]*):\s*(.*)$", line):
            key, val = m.group(1), m.group(2).strip().strip("'\"")
            out[key] = val if val else []
    return out


def model_card(folder: Folder) -> tuple[str, dict[str, object]] | None:
    for rel, path in folder.named("README.md"):
        try:
            return rel, parse_front_matter(path.read_text(encoding="utf-8-sig", errors="replace")[:200_000])
        except OSError:
            return None
    return None


def origin_refs(folder: Folder) -> list[tuple[str, str, str]]:
    """(file, field, value) for every field that names the model's origin."""
    refs: list[tuple[str, str, str]] = []
    card = model_card(folder)
    if card:
        base = card[1].get("base_model")
        for v in base if isinstance(base, list) else ([base] if base else []):
            refs.append((card[0], "base_model", str(v)))
    for rel, _ in folder.named("config.json"):
        v = (folder.json(rel) or {}).get("_name_or_path")
        if isinstance(v, str) and v:
            refs.append((rel, "_name_or_path", v))
    for rel, _ in folder.named("adapter_config.json"):
        v = (folder.json(rel) or {}).get("base_model_name_or_path")
        if isinstance(v, str) and v:
            refs.append((rel, "base_model_name_or_path", v))
    return refs


def check_card(folder: Folder) -> list[Finding]:
    has_weights = any(r.lower().endswith(WEIGHT_SUFFIXES) for r in folder.files)
    if not has_weights:
        return []
    card = model_card(folder)
    if card is None:
        return [finding(
            "PRV-001", Severity.LOW, "<folder>",
            "No model card (README.md): the model's source, license and training data are undocumented",
            atlas=C.ATLAS_SUPPLY_CHAIN_MODEL,
        )]  # fmt: skip
    rel, meta = card
    missing = [k for k in ("license", "base_model", "library_name") if not meta.get(k)]
    if not meta:
        return [finding("PRV-001", Severity.LOW, rel, "Model card has no metadata block (license, base_model, library_name)")]
    if "license" in missing and "base_model" in missing:
        return [finding("PRV-001", Severity.LOW, rel, f"Model card is missing {', '.join(missing)}", missing=missing)]
    return []


def check_origins(folder: Folder) -> list[Finding]:
    out: list[Finding] = []
    for rel, field, value in origin_refs(folder):
        v = value.strip()
        problem: tuple[Severity, str] | None = None
        if v.startswith(("http://", "ftp://")):
            problem = (Severity.HIGH, "points to an unencrypted URL")
        elif v.startswith("https://") and not re.match(r"https://(www\.)?(huggingface\.co|hf\.co)/", v):
            problem = (Severity.MEDIUM, "points to a URL outside Hugging Face")
        elif ".." in v.replace("\\", "/").split("/"):
            problem = (Severity.MEDIUM, "uses a parent-directory path")
        elif re.match(r"^([A-Za-z]:[\\/]|/|~|\\\\)", v):
            problem = (Severity.LOW, "is a local path, so the true origin is unknown")
        elif not v.startswith("https://") and not HF_ID.match(v):
            problem = (Severity.LOW, "is not a valid repository id")
        if problem:
            out.append(finding(
                "PRV-002", problem[0], rel, f"{field} {v!r} {problem[1]}",
                atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, field=field, value=v,
            ))  # fmt: skip
    return out


def _git_blob_sha1(path: Path) -> str | None:
    size = path.stat().st_size
    if size > MAX_GIT_BLOB_HASH:
        return None
    h = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)  # git's own object id
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hub_records(folder: Folder) -> dict[str, tuple[str, str]]:
    """target rel path -> (commit, etag) from ``.cache/huggingface/download/*.metadata``."""
    records: dict[str, tuple[str, str]] = {}
    prefix = ".cache/huggingface/download/"
    for rel, path in folder.files.items():
        if not (rel.startswith(prefix) and rel.endswith(".metadata")):
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        if len(lines) >= 2:
            records[rel[len(prefix) : -len(".metadata")]] = (
                lines[0].strip(),
                lines[1].strip().removeprefix("W/").strip('"'),
            )
    return records


def check_hub_records(folder: Folder) -> tuple[list[Finding], list[str]]:
    out: list[Finding] = []
    records = _hub_records(folder)
    notes: list[str] = []
    if not records:
        return out, ["provenance: no Hugging Face download records; file hashes could not be tied to a hub revision"]
    commits = {c for c, _ in records.values()}
    if len(commits) > 1:
        out.append(finding(
            "PRV-003", Severity.MEDIUM, "<folder>",
            f"Files come from {len(commits)} different hub revisions: the folder mixes versions",
            atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, commits=sorted(commits),
        ))  # fmt: skip
    verified = 0
    for target, (commit, etag) in sorted(records.items()):
        path = folder.files.get(target)
        if path is None:
            out.append(finding("PRV-003", Severity.HIGH, target, "Hub record exists but the file is missing", atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, commit=commit))
            continue
        actual: str | None = None
        if HEX64.fullmatch(etag):
            actual = folder.hashes.get(target) or _sha256(path)
        elif HEX40.fullmatch(etag):
            actual = _git_blob_sha1(path)
        if actual is None:
            continue
        verified += 1
        if actual != etag:
            out.append(finding(
                "PRV-003", Severity.CRITICAL, target,
                "File content does not match the hash the hub recorded at download: modified after download",
                atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, expected=etag, actual=actual, commit=commit,
            ))  # fmt: skip
    notes.append(f"provenance: {verified} of {len(records)} file(s) verified against hub records at {', '.join(sorted(c[:8] for c in commits))}")
    return out, notes


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def revision(folder: Folder) -> str | None:
    """Commit hash of the downloaded snapshot, from hub records or a ``snapshots/<sha>`` path."""
    commits = {c for c, _ in _hub_records(folder).values()}
    if len(commits) == 1:
        return next(iter(commits))
    m = re.search(r"snapshots[\\/]([0-9a-f]{40})", str(folder.root))
    return m.group(1) if m else None
