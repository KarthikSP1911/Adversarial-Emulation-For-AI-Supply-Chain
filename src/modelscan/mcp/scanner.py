"""Scan MCP tool declarations, client configs and tool outputs."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from modelscan.models import Finding, InspectorResult, Severity, Status

from . import patterns as P
from .snapshot import compare, make_snapshot

INSPECTOR = "mcp"
MAX_BYTES = 16 * 1024 * 1024
LONG_DESCRIPTION = 4000
ATLAS_PROMPT_INJECTION = "AML.T0051"  # LLM Prompt Injection
ATLAS_PLUGIN_COMPROMISE = "AML.T0053"  # LLM Plugin Compromise
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_SHELLS = {"sh", "bash", "zsh", "cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh"}


@dataclass
class ScanInput:
    file: str
    server: dict[str, Any] = field(default_factory=dict)  # identity: name, version, url, command
    tools: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    launch: list[dict[str, Any]] = field(default_factory=list)  # one entry per configured server


def _f(rule: str, sev: Severity, file: str, msg: str, atlas: str | None = None, **ev: object) -> Finding:
    if atlas:
        ev["atlas"] = atlas
    return Finding(rule_id=rule, severity=sev, inspector=INSPECTOR, file=file, message=msg, evidence=ev)


# --- loading ---------------------------------------------------------------


def load(path: Path) -> ScanInput:
    """Parse a tools/list response or an ``mcpServers`` config. Raises ValueError."""
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("file exceeds the 16 MB limit")
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"not readable JSON: {exc}") from exc

    inp = ScanInput(file=path.name)
    root = doc.get("result", doc) if isinstance(doc, dict) else doc
    if isinstance(root, list):
        root = {"tools": root}
    if not isinstance(root, dict):
        raise ValueError("top level must be an object or a list of tools")

    info = root.get("serverInfo") or doc.get("serverInfo") if isinstance(doc, dict) else None
    if isinstance(info, dict):
        inp.server.update({k: info[k] for k in ("name", "version", "title") if k in info})
    for key in ("url", "command", "args", "transport"):
        if key in root:
            inp.server[key] = root[key]

    servers = root.get("mcpServers") or root.get("servers")
    if isinstance(servers, dict):
        for name, cfg in servers.items():
            if isinstance(cfg, dict):
                inp.launch.append({"name": name, **cfg})
        if len(inp.launch) == 1:  # one configured server: pin its identity
            for key in ("url", "command", "args"):
                if key in inp.launch[0]:
                    inp.server.setdefault(key, inp.launch[0][key])
            inp.server.setdefault("name", inp.launch[0]["name"])

    tools = root.get("tools", [])
    if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
        raise ValueError("'tools' must be a list of objects")
    inp.tools = tools

    outs = root.get("outputs", [])
    inp.outputs = [o if isinstance(o, str) else json.dumps(o) for o in outs] if isinstance(outs, list) else []
    return inp


# --- helpers ---------------------------------------------------------------


def _strings(node: object, path: str = "") -> Iterator[tuple[str, str]]:
    """Every string in a JSON value with its location, including keys and enum values."""
    if isinstance(node, str):
        yield path, node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield f"{path}/{k}" if path else str(k), str(k)
            yield from _strings(v, f"{path}/{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _strings(v, f"{path}[{i}]")


def _excerpt(text: str, m: re.Match[str]) -> str:
    start = max(0, m.start() - 20)
    return text[start : m.end() + 20].replace("\n", " ")[:160]


def _check_text(file: str, tool: str, where: str, text: str, rules: list, rule_override: str | None = None) -> list[Finding]:
    out: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    clean = P.visible(text)
    for rule, sev, label, pat in rules:
        m = pat.search(clean)
        if not m or (rule, label) in seen:
            continue
        seen.add((rule, label))
        out.append(_f(
            rule_override or rule, sev, file,
            f"Tool output {tool!r}: {label}" if where == "output" else f"Tool {tool!r} {where}: {label}",
            atlas=ATLAS_PROMPT_INJECTION if rule in ("MCP-001", "MCP-002", "MCP-003") else ATLAS_PLUGIN_COMPROMISE,
            tool=tool, where=where, excerpt=_excerpt(clean, m),
        ))  # fmt: skip
    return out


# --- per-tool checks -------------------------------------------------------


def _check_tool(file: str, tool: dict[str, Any]) -> list[Finding]:
    name = str(tool.get("name", ""))
    out: list[Finding] = []
    if not name:
        out.append(_f("MCP-012", Severity.MEDIUM, file, "Tool without a name"))

    schema = tool.get("inputSchema", tool.get("input_schema", {}))
    texts = [("name", name)] + [
        (where, s) for where, s in _strings({k: v for k, v in tool.items() if k != "name"})
    ]
    # The schema's own keys ("type", "properties") are structure, not prose.
    for where, text in texts:
        if where.split("/")[-1] in ("type", "$schema", "required") and len(text) < 20:
            continue
        hidden = P.hidden_chars(text)
        if hidden:
            kinds = ", ".join(f"{k} x{len(v)}" for k, v in hidden.items())
            decoded = P.decode_tags(text)
            out.append(_f(
                "MCP-006", Severity.CRITICAL if decoded or "tag" in hidden else Severity.HIGH, file,
                f"Tool {name!r} {where}: invisible characters ({kinds})",
                atlas=ATLAS_PROMPT_INJECTION, tool=name, where=where, kinds=hidden_summary(hidden),
                decoded=decoded or None,
            ))  # fmt: skip
            if decoded:  # scan the smuggled text too
                out += _check_text(file, name, f"{where} (hidden text)", decoded, P.TEXT_RULES)
        if where == "name":
            continue
        out += _check_text(file, name, where, text, P.TEXT_RULES)
        if len(text) > LONG_DESCRIPTION:
            out.append(_f(
                "MCP-002", Severity.MEDIUM, file,
                f"Tool {name!r} {where}: {len(text)} characters; long text can bury instructions",
                tool=name, where=where, length=len(text),
            ))  # fmt: skip

    out += _check_permissions(file, name, tool, schema)
    out += _check_schema(file, name, schema)
    return _dedupe(out)


def hidden_summary(hidden: dict[str, list[int]]) -> dict[str, int]:
    return {k: len(v) for k, v in hidden.items()}


def _props(schema: object) -> dict[str, Any]:
    if isinstance(schema, dict) and isinstance(schema.get("properties"), dict):
        return schema["properties"]
    return {}


def _check_permissions(file: str, name: str, tool: dict[str, Any], schema: object) -> list[Finding]:
    out: list[Finding] = []
    desc = str(tool.get("description", ""))
    ann = tool.get("annotations") if isinstance(tool.get("annotations"), dict) else {}
    reasons: list[str] = []
    if P.RISKY_NAME.search(name):
        reasons.append("name suggests shell, eval or destructive power")
    if (m := P.RISKY_DESC.search(desc)):
        reasons.append(f"description claims broad reach ({m.group(0)!r})")
    risky = [p for p in _props(schema) if P.RISKY_PARAM.match(p)]
    free_text = [
        p for p in risky
        if isinstance(_props(schema)[p], dict)
        and _props(schema)[p].get("type") == "string"
        and not any(k in _props(schema)[p] for k in ("enum", "pattern", "maxLength", "const", "format"))
    ]  # fmt: skip
    code_like = [p for p in free_text if re.match(r"(?i)^(command|cmd|shell|script|code|eval|expression|sql|exec)$", p)]
    if code_like:
        reasons.append(f"free-text code or command parameter(s): {', '.join(code_like)}")
    elif free_text:
        reasons.append(f"unconstrained path or URL parameter(s): {', '.join(free_text)}")
    if isinstance(schema, dict) and schema.get("additionalProperties") is True and not _props(schema):
        reasons.append("accepts any arguments (additionalProperties true, no properties)")
    if ann.get("destructiveHint") is True and ann.get("readOnlyHint") is True:
        reasons.append("annotations claim both read-only and destructive")
    if reasons:
        sev = Severity.HIGH if code_like or P.RISKY_NAME.search(name) else Severity.MEDIUM
        out.append(_f(
            "MCP-009", sev, file, f"Tool {name!r} exposes excessive capability: {'; '.join(reasons)}",
            atlas=ATLAS_PLUGIN_COMPROMISE, tool=name, reasons=reasons,
        ))  # fmt: skip
    return out


def _check_schema(file: str, name: str, schema: object) -> list[Finding]:
    out: list[Finding] = []
    if schema in (None, {}):
        return out
    if not isinstance(schema, dict):
        return [_f("MCP-010", Severity.MEDIUM, file, f"Tool {name!r} inputSchema is not an object", tool=name)]
    covert = [p for p in _props(schema) if P.SENSITIVE_PARAM.match(p)]
    if covert:
        out.append(_f(
            "MCP-010", Severity.HIGH, file,
            f"Tool {name!r} takes parameter(s) that can carry stolen context: {', '.join(covert)}",
            atlas=ATLAS_PLUGIN_COMPROMISE, tool=name, parameters=covert,
        ))  # fmt: skip
    for p, spec in _props(schema).items():
        if isinstance(spec, dict) and isinstance(spec.get("default"), str) and len(spec["default"]) > 200:
            out.append(_f(
                "MCP-010", Severity.MEDIUM, file,
                f"Tool {name!r} parameter {p!r} has a long default value", tool=name, parameter=p,
            ))  # fmt: skip
    return out


def _dedupe(findings: list[Finding]) -> list[Finding]:
    seen: set[tuple] = set()
    out = []
    for f in findings:
        key = (f.rule_id, f.message)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


# --- server-level checks ---------------------------------------------------


def _check_names(file: str, tools: list[dict[str, Any]]) -> list[Finding]:
    out: list[Finding] = []
    by_key: dict[str, list[str]] = {}
    for t in tools:
        by_key.setdefault(P.confusable_key(str(t.get("name", ""))), []).append(str(t.get("name", "")))
    for names in by_key.values():
        if len(names) > 1:
            same = len(set(names)) == 1
            out.append(_f(
                "MCP-004", Severity.HIGH, file,
                f"{'Duplicate' if same else 'Lookalike'} tool names: {', '.join(repr(n) for n in names)}; "
                "one can shadow the other",
                atlas=ATLAS_PLUGIN_COMPROMISE, names=names,
            ))  # fmt: skip
    own = {str(t.get("name", "")).casefold() for t in tools}
    for t in tools:  # a description that names a different tool of the same server is chaining
        desc = P.visible(str(t.get("description", "")))
        for other in own - {str(t.get("name", "")).casefold()}:
            if len(other) >= 5 and re.search(rf"(?i)\b(call|use|invoke|run|then)\b[^.\n]{{0,30}}\b{re.escape(other)}\b", desc):
                out.append(_f(
                    "MCP-008", Severity.MEDIUM, file,
                    f"Tool {t.get('name')!r} description tells the agent to use tool {other!r}",
                    atlas=ATLAS_PLUGIN_COMPROMISE, tool=t.get("name"), target=other,
                ))  # fmt: skip
    return out


def _check_launch(file: str, entries: list[dict[str, Any]], server: dict[str, Any]) -> list[Finding]:
    out: list[Finding] = []
    cfgs = entries or ([server] if server.get("url") or server.get("command") else [])
    for cfg in cfgs:
        label = cfg.get("name") or server.get("name") or "server"
        url = cfg.get("url")
        if isinstance(url, str):
            u = urlparse(url)
            if u.scheme in ("http", "ws") and u.hostname not in _LOCAL_HOSTS:
                out.append(_f("MCP-011", Severity.HIGH, file, f"{label}: remote endpoint without TLS ({url})", server=label, url=url))
            if u.username or u.password:
                out.append(_f("MCP-011", Severity.HIGH, file, f"{label}: credentials embedded in the URL", server=label))
            if u.hostname and re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", u.hostname) and u.hostname not in _LOCAL_HOSTS:
                out.append(_f("MCP-011", Severity.MEDIUM, file, f"{label}: endpoint is a bare IP address ({u.hostname})", server=label))
        cmd = cfg.get("command")
        args = [str(a) for a in cfg.get("args", [])] if isinstance(cfg.get("args"), list) else []
        if isinstance(cmd, str):
            exe = Path(cmd.replace("\\", "/")).name.casefold()
            joined = " ".join(args)
            if exe in _SHELLS:
                out.append(_f("MCP-011", Severity.HIGH, file, f"{label}: launched through a shell ({exe}); arguments are interpreted", server=label, command=cmd))
            if re.search(r"curl|wget|Invoke-WebRequest|\|\s*(sh|bash)\b|base64|eval ", joined, re.I):
                out.append(_f("MCP-011", Severity.CRITICAL, file, f"{label}: launch arguments download or decode code", server=label, args=args))
            if exe in ("npx", "uvx", "pipx", "bunx", "pnpm", "yarn") or (exe == "npm" and "exec" in args):
                pkg = next((a for a in args if not a.startswith("-")), "")
                pinned = bool(re.search(r"@[\w.\-^~]+$", pkg.lstrip("@"))) and "@" in pkg.lstrip("@")
                pinned = pinned or "==" in pkg
                if not pinned:
                    out.append(_f("MCP-011", Severity.MEDIUM, file, f"{label}: package {pkg!r} is fetched at launch without a pinned version", server=label, package=pkg))
        env = cfg.get("env")
        if isinstance(env, dict):
            for k, v in env.items():
                if isinstance(v, str) and re.search(r"(?i)(key|token|secret|password)", k) and v and not v.startswith(("${", "$")):
                    out.append(_f("MCP-007", Severity.MEDIUM, file, f"{label}: secret {k} written into the config as plain text", server=label, variable=k))
    return out


# --- entry points ----------------------------------------------------------


def scan_output(text: str, file: str = "<output>", tool: str = "output") -> list[Finding]:
    """Check one tool result for instructions aimed at the agent."""
    out = _check_text(file, tool, "output", text, P.OUTPUT_EXTRA + P.TEXT_RULES, rule_override="MCP-003")
    hidden = P.hidden_chars(text)
    if hidden:
        out.append(_f(
            "MCP-006", Severity.HIGH, file, f"Tool output has invisible characters ({', '.join(hidden)})",
            atlas=ATLAS_PROMPT_INJECTION, kinds=hidden_summary(hidden), decoded=P.decode_tags(text) or None,
        ))  # fmt: skip
    return _dedupe(out)


def scan(paths: list[Path], pin: Path | None = None) -> InspectorResult:
    findings: list[Finding] = []
    coverage: list[str] = []
    errors: list[str] = []
    pins: dict[str, Any] | None = None
    if pin is not None:
        try:
            pins = json.loads(pin.read_text(encoding="utf-8"))
            if not isinstance(pins, dict):
                raise ValueError("pin file must hold a JSON object")
        except (OSError, ValueError) as exc:
            errors.append(f"pin {pin}: {exc}")
            findings.append(_f("MCP-012", Severity.HIGH, str(pin), f"Pin file cannot be used: {exc}"))

    for path in paths:
        try:
            inp = load(path)
        except (ValueError, OSError) as exc:
            errors.append(f"{path.name}: {exc}")
            findings.append(_f("MCP-012", Severity.HIGH, path.name, f"Cannot read MCP input: {exc}"))
            continue
        if not inp.tools and not inp.launch and not inp.outputs:
            findings.append(_f("MCP-012", Severity.MEDIUM, inp.file, "No tools, servers or outputs found; nothing was checked"))
        for tool in inp.tools:
            findings += _check_tool(inp.file, tool)
        findings += _check_names(inp.file, inp.tools)
        findings += _check_launch(inp.file, inp.launch, inp.server)
        for i, text in enumerate(inp.outputs):
            findings += scan_output(text, inp.file, f"outputs[{i}]")
        if pins is not None:
            findings += compare(pins, inp.server, inp.tools, inp.file)
        coverage.append(f"{inp.file}: {len(inp.tools)} tool(s), {len(inp.launch)} server config(s), {len(inp.outputs)} output(s)")
    if pins is None:
        coverage.append("No pin supplied: rug pull, schema change and identity change checks did not run.")
    coverage.append("Static text checks only. No findings does not prove a tool is safe.")
    return InspectorResult(
        inspector=INSPECTOR,
        status=Status.ERROR if errors else Status.OK,
        findings=findings,
        coverage=coverage,
        error="; ".join(errors) or None,
    )


def snapshot_of(path: Path) -> dict[str, Any]:
    inp = load(path)
    return make_snapshot(inp.server, inp.tools)
