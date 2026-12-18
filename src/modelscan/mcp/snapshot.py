"""Pins for an MCP server: detect rug pulls, schema changes and identity changes.

A snapshot stores hashes, never the text. Save one when you approve a server,
then compare every later connection against it.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from modelscan.models import Finding, Severity

VERSION = 1
INSPECTOR = "mcp"


def _sha(value: object) -> str:
    blob = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def make_snapshot(server: dict[str, Any], tools: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "version": VERSION,
        "server": {k: server[k] for k in sorted(server)},
        "tools": {
            str(t.get("name")): {
                "description_sha256": _sha(t.get("description", "")),
                "schema_sha256": _sha(t.get("inputSchema", t.get("input_schema", {}))),
                "annotations_sha256": _sha(t.get("annotations", {})),
            }
            for t in tools
        },
    }


def _f(rule: str, sev: Severity, file: str, msg: str, **evidence: object) -> Finding:
    return Finding(
        rule_id=rule, severity=sev, inspector=INSPECTOR, file=file, message=msg, evidence=evidence
    )


def compare(pin: dict[str, Any], server: dict[str, Any], tools: list[dict[str, Any]], file: str) -> list[Finding]:
    out: list[Finding] = []
    if pin.get("version") != VERSION or not isinstance(pin.get("tools"), dict):
        return [_f("MCP-012", Severity.HIGH, file, "Pin file is not a valid MCP snapshot; not compared")]

    now = make_snapshot(server, tools)
    for key in sorted(set(pin.get("server", {})) | set(now["server"])):
        old, new = pin.get("server", {}).get(key), now["server"].get(key)
        if old != new:
            out.append(_f(
                "MCP-011", Severity.HIGH, file,
                f"Server {key} changed since it was pinned: {old!r} -> {new!r}",
                field=key, pinned=old, current=new,
            ))  # fmt: skip

    pinned, current = pin["tools"], now["tools"]
    for name in sorted(set(pinned) - set(current)):
        out.append(_f("MCP-005", Severity.MEDIUM, file, f"Tool {name!r} was pinned but is gone", tool=name))
    for name in sorted(set(current) - set(pinned)):
        out.append(_f("MCP-005", Severity.HIGH, file, f"Tool {name!r} was added after pinning", tool=name))
    for name in sorted(set(pinned) & set(current)):
        old, new = pinned[name], current[name]
        if old.get("description_sha256") != new["description_sha256"]:
            out.append(_f(
                "MCP-005", Severity.CRITICAL, file,
                f"Tool {name!r} description changed since pinning (rug pull)",
                tool=name, pinned=old.get("description_sha256"), current=new["description_sha256"],
            ))  # fmt: skip
        if old.get("schema_sha256") != new["schema_sha256"]:
            out.append(_f(
                "MCP-010", Severity.HIGH, file,
                f"Tool {name!r} input schema changed since pinning",
                tool=name, pinned=old.get("schema_sha256"), current=new["schema_sha256"],
            ))  # fmt: skip
        if old.get("annotations_sha256") != new["annotations_sha256"]:
            out.append(_f(
                "MCP-005", Severity.MEDIUM, file,
                f"Tool {name!r} annotations (read-only / destructive hints) changed",
                tool=name,
            ))  # fmt: skip
    return out
