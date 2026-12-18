"""Shared helpers for provenance checks."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modelscan.models import Finding, Severity

INSPECTOR = "provenance"
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_HEADER_BYTES = 100 * 1024 * 1024
ATLAS_SUPPLY_CHAIN_MODEL = "AML.T0010.003"  # AI Supply Chain Compromise: Model
ATLAS_SUPPLY_CHAIN_DATA = "AML.T0010.002"  # AI Supply Chain Compromise: Data
ATLAS_BACKDOOR = "AML.T0018.000"  # Manipulate AI Model: Poison AI Model


def finding(rule: str, sev: Severity, file: str, msg: str, atlas: str | None = None, **ev: object) -> Finding:
    if atlas:
        ev["atlas"] = atlas
    return Finding(rule_id=rule, severity=sev, inspector=INSPECTOR, file=file, message=msg, evidence=ev)


@dataclass
class Folder:
    """The scanned files, indexed by scan-relative path."""

    root: Path
    files: dict[str, Path]
    hashes: dict[str, str]

    def named(self, *names: str) -> list[tuple[str, Path]]:
        wanted = {n.casefold() for n in names}
        return [(r, p) for r, p in sorted(self.files.items()) if Path(r).name.casefold() in wanted]

    def json(self, rel: str) -> dict[str, Any] | None:
        return read_json(self.files[rel])


def read_json(path: Path) -> dict[str, Any] | None:
    """A JSON object, or None if the file is missing, huge, or not an object."""
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def safetensors_header(path: Path) -> dict[str, Any] | None:
    """Read only the JSON header of a safetensors file. None if it is not valid."""
    try:
        with path.open("rb") as fh:
            raw = fh.read(8)
            if len(raw) < 8:
                return None
            (n,) = struct.unpack("<Q", raw)
            if n == 0 or n > MAX_HEADER_BYTES:
                return None
            header = json.loads(fh.read(n))
    except (OSError, ValueError, struct.error):
        return None
    return header if isinstance(header, dict) else None


def tensor_bytes(header: dict[str, Any]) -> int:
    """Bytes of tensor data a header declares."""
    end = 0
    for k, v in header.items():
        if k != "__metadata__" and isinstance(v, dict):
            offs = v.get("data_offsets")
            if isinstance(offs, list) and len(offs) == 2 and all(isinstance(x, int) for x in offs):
                end = max(end, offs[1])
    return end
