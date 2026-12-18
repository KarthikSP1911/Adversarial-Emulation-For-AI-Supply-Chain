"""Fetch a Hugging Face model into a local folder so it can be scanned.

``hf://owner/name[@revision]`` is resolved to an exact commit first, then that
commit is downloaded with ``local_dir`` (real files, no symlinks), which also
leaves the ``.cache/huggingface/download`` records that PRV-003 checks. Only
bytes are fetched: nothing is imported, loaded or executed.

The Hub publishes a SHA-256 for every LFS file. After the scan those are
compared with the hashes of the files on disk (PRV-013).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from modelscan.models import Finding, Severity

MAX_REPO_BYTES = 20 * 1024**3  # refuse to download more than 20 GB
_ID = re.compile(r"^[A-Za-z0-9][\w.\-]{0,95}(/[A-Za-z0-9][\w.\-]{0,95})?$")
_REV = re.compile(r"^[\w.\-/]{1,100}$")


class HubError(Exception):
    """Anything that stops the fetch; the message is safe to show."""


@dataclass
class HubModel:
    repo_id: str
    revision: str  # exact commit hash
    root: Path
    files: list[Path]
    published: dict[str, str] = field(default_factory=dict)  # rel path -> sha256 (LFS files)


def parse(target: str) -> tuple[str, str | None]:
    """``hf://owner/name@rev`` -> (repo id, revision or None)."""
    rest = target.removeprefix("hf://").strip()
    repo, _, rev = rest.partition("@")
    if not _ID.match(repo) or ".." in repo:
        raise HubError(f"Not a valid Hugging Face repo id: {repo!r} (expected hf://owner/name)")
    if rev and (not _REV.match(rev) or ".." in rev):
        raise HubError(f"Not a valid revision: {rev!r}")
    return repo, rev or None


def _info(repo: str, revision: str | None) -> Any:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise HubError("hf:// needs huggingface_hub: run  uv sync --extra hub") from exc
    try:
        return HfApi().model_info(repo, revision=revision, files_metadata=True)
    except Exception as exc:  # noqa: BLE001 - library raises many types; report the class only
        raise HubError(f"Cannot look up {repo}: {type(exc).__name__}") from exc


def _download(repo: str, revision: str, dest: Path) -> None:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(repo_id=repo, revision=revision, local_dir=str(dest))
    except Exception as exc:  # noqa: BLE001
        raise HubError(f"Download of {repo} failed: {type(exc).__name__}") from exc


def fetch(target: str, dest: Path) -> HubModel:
    repo, rev = parse(target)
    info = _info(repo, rev)
    siblings = list(getattr(info, "siblings", None) or [])
    total = sum(getattr(s, "size", 0) or 0 for s in siblings)
    if total > MAX_REPO_BYTES:
        raise HubError(f"{repo} is {total / 1024**3:.1f} GB, above the {MAX_REPO_BYTES // 1024**3} GB limit")
    if not siblings:
        raise HubError(f"{repo} has no files at revision {rev or 'main'}")
    sha = getattr(info, "sha", None)
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise HubError("The Hub did not return a commit hash; refusing to download an unpinned revision")

    published: dict[str, str] = {}
    for s in siblings:
        lfs = getattr(s, "lfs", None)
        digest = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        if digest:
            published[s.rfilename] = digest

    dest.mkdir(parents=True, exist_ok=True)
    _download(repo, sha, dest)
    files = sorted(p for p in dest.rglob("*") if p.is_file())
    return HubModel(repo_id=repo, revision=sha, root=dest, files=files, published=published)


def verify_published(model: HubModel, hashes: dict[str, str]) -> list[Finding]:
    """Compare the Hub's published SHA-256 with the downloaded files (PRV-013)."""
    out: list[Finding] = []
    for rel, expected in sorted(model.published.items()):
        actual = hashes.get(rel)
        if actual is None:
            out.append(_f(Severity.HIGH, rel, "Hub lists this file but it was not downloaded or hashed", model, expected=expected))
        elif actual != expected:
            out.append(_f(
                Severity.CRITICAL, rel, "Downloaded file does not match the SHA-256 the Hub publishes for it",
                model, expected=expected, actual=actual,
            ))  # fmt: skip
    return out


def _f(sev: Severity, rel: str, msg: str, m: HubModel, **ev: object) -> Finding:
    return Finding(
        rule_id="PRV-013", severity=sev, inspector="provenance", file=rel, message=msg,
        evidence={"atlas": "AML.T0010.003", "repo": m.repo_id, "revision": m.revision, **ev},
    )
