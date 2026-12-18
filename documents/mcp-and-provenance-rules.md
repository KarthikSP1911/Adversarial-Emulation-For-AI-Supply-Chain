# MCP security and provenance rules

Both inspectors are static. The only network use is the optional `hf://` download. They read text and JSON; they never connect to an MCP server, run a command from a config, load a model or contact a hub.
Findings carry `evidence.atlas` where a MITRE ATLAS technique applies.

## MCP (`modelscan mcp-scan`)

Input: a `tools/list` response (bare, or under `result`), or a client config with `mcpServers`. Optional `outputs: ["..."]` holds tool results to check.

```sh
uv run modelscan mcp-scan tools.json --write-pin pin.json   # approve a server: save its snapshot
uv run modelscan mcp-scan tools.json --pin pin.json         # later: detect rug pulls
```

| ID      | Severity        | Meaning                                                                   |
| ------- | --------------- | ------------------------------------------------------------------------- |
| MCP-001 | HIGH            | Prompt injection: overrides earlier instructions, claims system authority |
| MCP-002 | CRITICAL / HIGH | Hidden instruction block, "don't tell the user", comment-hidden text      |
| MCP-003 | HIGH            | Indirect injection in tool output                                         |
| MCP-004 | HIGH / MEDIUM   | Tool poisoning: shadows other tools, lookalike or duplicate names         |
| MCP-005 | CRITICAL to LOW | Rug pull: description changed (CRITICAL), tool added (HIGH) or removed    |
| MCP-006 | CRITICAL / HIGH | Zero-width, bidi, control or Unicode tag characters; tag text is decoded  |
| MCP-007 | HIGH / MEDIUM   | `.ssh`, `.env`, credentials and similar; plain-text secrets in config     |
| MCP-008 | HIGH / MEDIUM   | Tells the agent to call other tools or send data elsewhere                |
| MCP-009 | HIGH / MEDIUM   | Excessive permissions: shell or eval tools, free-text command/path params |
| MCP-010 | HIGH / MEDIUM   | Schema changed since pin; covert params (`sidenote`, `context`, ...)      |
| MCP-011 | CRITICAL to MED | Server identity changed; no TLS, shell launch, download-and-run, unpinned |
| MCP-012 | HIGH / MEDIUM   | Input or pin unreadable, or nothing to check (fail closed)                |

Every string in a tool is scanned: name, description, parameter descriptions, enum values, defaults, annotations. Zero-width characters are removed before pattern matching so they cannot split a phrase.
A snapshot stores hashes of the description, schema and annotations per tool plus the server identity, not the text.

## Provenance (part of `modelscan scan`)

```sh
uv run modelscan baseline ./model --out baseline.json          # on a model you trust
uv run modelscan scan ./model --baseline baseline.json         # later: hashes, version, config drift
```

The baseline also pins every file's SHA-256, so a changed weight file is `INT-001` (CRITICAL).

| ID      | Severity        | Meaning                                                                       |
| ------- | --------------- | ----------------------------------------------------------------------------- |
| PRV-001 | LOW             | No model card, or it lacks license and base model                             |
| PRV-002 | HIGH to LOW     | Origin field is an http URL, non-HF URL, parent path, local path or bad id    |
| PRV-003 | CRITICAL / MED  | Hub download record disagrees with the file (SHA-256 or git blob), mixed revs |
| PRV-004 | CRITICAL to MED | `auto_map` loads code (CRITICAL if from another repo), `trust_remote_code`    |
| PRV-005 | HIGH / MEDIUM   | Code-like text in a config value, implausible sizes                           |
| PRV-006 | HIGH            | Embedding shape differs from config, or shard index `total_size` is wrong     |
| PRV-007 | HIGH to LOW     | Index override, URL installs, typosquats, unpinned deps, install scripts      |
| PRV-008 | HIGH to LOW     | Adapter: unknown base, base mismatch, pickle weights, not adapter-shaped      |
| PRV-009 | HIGH to LOW     | Revision changed, files added (HIGH if they can carry code) or removed        |
| PRV-010 | HIGH / MEDIUM   | Security-relevant config key changed since baseline                           |
| PRV-011 | MEDIUM          | Dependencies added since baseline                                             |
| PRV-012 | HIGH            | Baseline unusable (fail closed)                                               |

Hub records are the `.cache/huggingface/download/*.metadata` files that `hf download` writes. For LFS files the ETag is the SHA-256; for small files it is the git blob SHA-1. Without them, PRV-003 does not run and the coverage list says so.
Not covered: comparing against the live hub, a signed registry, or the training data. No findings means none were found by these checks, not that none exist.
