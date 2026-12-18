"""MCP server security scan (MCP-* rules).

Reads what an MCP server *declares* (a ``tools/list`` response, or a client
config with ``mcpServers``) and what its tools return. It never connects to a
server and never runs a command from a config.

Rule IDs
--------
- MCP-001  Prompt injection: text that tries to override system instructions
- MCP-002  Hidden instructions: concealed blocks or "do not tell the user"
- MCP-003  Indirect prompt injection in tool output
- MCP-004  Tool poisoning: shadowing other tools, lookalike or duplicate names
- MCP-005  Rug pull: tool description changed or tool added/removed vs pin
- MCP-006  Hidden Unicode: zero-width, bidi and tag characters
- MCP-007  Sensitive file access (.ssh, .env, credentials, ...)
- MCP-008  Tool chaining: instructions to invoke other tools
- MCP-009  Excessive permissions: shell, eval, arbitrary file or URL access
- MCP-010  Schema manipulation: changed schema, or covert parameters
- MCP-011  Server identity: changed name, URL or command; weak launch config
- MCP-012  Input cannot be read or has no tools (fail closed)
"""

from __future__ import annotations

from .scanner import ScanInput, load, scan, scan_output
from .snapshot import compare, make_snapshot

__all__ = ["ScanInput", "compare", "load", "make_snapshot", "scan", "scan_output"]
