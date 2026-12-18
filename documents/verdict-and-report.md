# Verdict and report

Every `scan` and `mcp-scan` ends with one decision and the evidence behind it.

## Verdict policy

No scores or weights. The first matching line wins.

| Verdict        | When                                                                                                   | Meaning                                            |
| -------------- | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------- |
| `BLOCK`        | any CRITICAL finding                                                                                   | Do not load, deploy or connect                     |
| `REVIEW`       | no CRITICAL, at least one HIGH                                                                         | A person reviews the HIGH findings first           |
| `INCONCLUSIVE` | no CRITICAL or HIGH, but a checker failed, nothing was inspected, or an MCP input was empty/unreadable | The scan did not finish; never treated as a pass   |
| `PASS`         | everything else                                                                                        | No serious findings from these checks, not a proof |

MEDIUM and LOW findings are listed but do not change the verdict. Files that were recognised but not inspected (`DET-003`, `DET-004`, `IO-001`) are named in the summary and in `unverified_files`.

## Options

```sh
modelscan scan <target> [--format text|json|md|html|sarif] [--out FILE] [--fail-on critical|high|medium|low|never]
modelscan mcp-scan <files> [same options]
```

- `--json` is the same as `--format json`.
- `--out` writes the report as well. Its format is `--format` if given, otherwise taken from the suffix (`.html`, `.md`, `.sarif`, `.json`), otherwise JSON.
- `--fail-on` sets the exit code: 2 if any finding is at that severity or worse. Default `critical`, so `BLOCK` always exits 2.

## Formats

| Format  | Use                                                                   |
| ------- | --------------------------------------------------------------------- |
| `text`  | Terminal: verdict, why, next steps, all findings, limits              |
| `json`  | Machines. `findings` stays at the top level; `schema_version` is 1    |
| `md`    | Pull request comments and CI job summaries                            |
| `html`  | One self-contained file: no scripts, no external requests, strict CSP |
| `sarif` | SARIF 2.1.0 for GitHub code scanning and other CI viewers             |

JSON fields: `verdict` (`decision`, `summary`, `action`, `reasons[]` with `advice` and `evidence`, `reasons_omitted`, `unverified_files`), `counts`, `categories`, `atlas`, `findings`, `coverage`, `limitations`, `status`, `error`, `manifest`.

## Safe to open

Finding text comes from the thing being scanned (tool descriptions, file names, excerpts). Text, Markdown and HTML output replace control characters, escape sequences, bidi marks and Unicode tag characters with `\uXXXX`; HTML is also escaped, and Markdown puts untrusted text in code spans. JSON and SARIF are escaped by JSON encoding.
