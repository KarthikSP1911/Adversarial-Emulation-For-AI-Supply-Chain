"""Version tracking: save what a trusted model looked like, report what changed.

Hash changes themselves are reported by the static ``INT-*`` checks (the baseline
doubles as a pinned manifest). This module explains *what kind* of change it was:
new revision, new executable files, security-relevant config keys, new packages.

Rules: PRV-009 version or file set changed, PRV-010 config drift,
PRV-011 dependency drift, PRV-012 baseline unusable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from modelscan.models import Finding, Severity

from . import common as C
from . import deps, metadata
from .config import CONFIG_NAMES
from .common import Folder, finding

VERSION = 1
# Config keys that change what code runs or what the weights mean.
SENSITIVE_KEYS = ("auto_map", "auto_mapping", "trust_remote_code", "architectures", "model_type", "_name_or_path",
                  "base_model_name_or_path", "quantization_config", "torch_dtype", "vocab_size", "hidden_size",
                  "num_hidden_layers", "tie_word_embeddings", "peft_type", "target_modules", "bos_token_id", "eos_token_id")  # fmt: skip
HIGH_KEYS = {"auto_map", "auto_mapping", "trust_remote_code", "architectures", "model_type", "_name_or_path", "base_model_name_or_path"}
RISKY_SUFFIXES = (".py", ".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".sh", ".bat", ".ps1", ".exe", ".dll", ".so", ".dylib", ".jinja", ".h5")


def make_baseline(folder: Folder) -> dict[str, Any]:
    configs = {}
    for rel, _ in folder.named(*CONFIG_NAMES):
        cfg = folder.json(rel)
        if cfg is not None:
            configs[rel] = {k: cfg[k] for k in SENSITIVE_KEYS if k in cfg}
    return {
        "version": VERSION,
        "revision": metadata.revision(folder),
        "files": {
            rel: {"sha256": folder.hashes.get(rel), "size": p.stat().st_size}
            for rel, p in sorted(folder.files.items())
            if not rel.startswith(".cache/")
        },
        "config": configs,
        "packages": {rel: sorted(names) for rel, names in deps.package_names(folder).items()},
    }


def load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != VERSION or not isinstance(data.get("files"), dict):
        raise ValueError("not a modelscan baseline (expected version 1 with a 'files' map)")
    return data


def pins_from(baseline: dict[str, Any]) -> dict[str, str]:
    """rel path -> sha256, for the static integrity check."""
    return {rel: v["sha256"] for rel, v in baseline["files"].items() if isinstance(v, dict) and v.get("sha256")}


def compare(folder: Folder, base: dict[str, Any]) -> list[Finding]:
    out: list[Finding] = []
    now = make_baseline(folder)

    old_rev, new_rev = base.get("revision"), now["revision"]
    if old_rev and new_rev and old_rev != new_rev:
        out.append(finding(
            "PRV-009", Severity.MEDIUM, "<folder>", f"Model revision changed: {old_rev[:12]} -> {new_rev[:12]}",
            atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, baseline=old_rev, current=new_rev,
        ))  # fmt: skip
    elif old_rev and not new_rev:
        out.append(finding("PRV-009", Severity.LOW, "<folder>", "Baseline has a hub revision but this folder carries none; cannot tell which version it is", baseline=old_rev))

    old_files, new_files = set(base["files"]), set(now["files"])
    for rel in sorted(new_files - old_files):
        risky = rel.lower().endswith(RISKY_SUFFIXES)
        out.append(finding(
            "PRV-009", Severity.HIGH if risky else Severity.LOW, rel,
            "File added since the baseline" + (" and it can carry code" if risky else ""),
            atlas=C.ATLAS_SUPPLY_CHAIN_MODEL,
        ))  # fmt: skip
    for rel in sorted(old_files - new_files):
        out.append(finding("PRV-009", Severity.MEDIUM, rel, "File in the baseline is missing now"))

    for rel in sorted(set(base.get("config", {})) | set(now["config"])):
        old, new = base.get("config", {}).get(rel), now["config"].get(rel)
        if old is None or new is None:
            continue  # added or removed files are reported above
        for key in sorted(set(old) | set(new)):
            if old.get(key) != new.get(key):
                out.append(finding(
                    "PRV-010", Severity.HIGH if key in HIGH_KEYS else Severity.MEDIUM, rel,
                    f"Config key {key!r} changed since the baseline: {_short(old.get(key))} -> {_short(new.get(key))}",
                    atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, key=key, baseline=old.get(key), current=new.get(key),
                ))  # fmt: skip

    for rel, names in now["packages"].items():
        before = set(base.get("packages", {}).get(rel, [])) if rel in base.get("packages", {}) else None
        if before is None:
            continue
        added = sorted(set(names) - before)
        if added:
            out.append(finding(
                "PRV-011", Severity.MEDIUM, rel, f"Dependencies added since the baseline: {', '.join(added)}",
                atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, added=added,
            ))  # fmt: skip
    return out


def _short(v: object) -> str:
    s = json.dumps(v, default=str)
    return s if len(s) <= 80 else s[:77] + "..."
