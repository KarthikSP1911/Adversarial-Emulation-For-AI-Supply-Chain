# Hashvault

## Commits

Conventional Commits, enforced by commitlint.

Example: `feat: add login flow`

## Setup

```sh
npm install   # installs git hooks via husky
uv sync       # installs Python dependencies
uv run modelscan --help
```

## Running

```sh
uv run modelscan version
uv run modelscan scan <file-or-folder>          # human-readable output
uv run modelscan scan <file-or-folder> --json   # JSON output
uv run modelscan scan <file-or-folder> --out report.json
uv run pytest -q                                # run tests
```

```sh
uv run modelscan baseline <folder> --out baseline.json        # save a trusted model's hashes, revision, config
uv run modelscan scan <folder> --baseline baseline.json       # detect tampering and version changes
uv run modelscan mcp-scan tools.json [--pin pin.json]         # MCP tool poisoning, rug pulls
uv run modelscan mcp-scan tools.json --write-pin pin.json     # approve a server
```

Demo (synthetic data, nothing is executed): `uv run python demo/demo.py` runs the clean model, baseline, tampered model, MCP pin, rug pull and poisoned server in one go. Add `--keep` to keep the samples, or `--hf hf://owner/name` to add a live Hub scan as step 7.

Every scan ends with a verdict (`BLOCK`, `REVIEW`, `INCONCLUSIVE` or `PASS`) and the findings behind it:

```sh
uv run modelscan scan <target> --format html --out report.html   # also: text, json, md, sarif
uv run modelscan scan <target> --fail-on high                     # exit 2 at HIGH or worse (default: critical)
```

Policy and report fields: [documents/verdict-and-report.md](documents/verdict-and-report.md).

Rules: [documents/mcp-and-provenance-rules.md](documents/mcp-and-provenance-rules.md).

Exit code is `2` if any CRITICAL finding is reported, `0` otherwise.

### Try it on a sample model

A tiny real model (a few MB) with the same file layout as a full model: config, tokenizer and random weights.

```sh
uv run --with huggingface_hub hf download hf-internal-testing/tiny-random-gpt2 --local-dir samples/tiny-gpt2
uv run modelscan scan samples/tiny-gpt2
```

Or scan straight from the Hub (needs `uv sync --extra hub`):

```sh
uv run modelscan scan hf://hf-internal-testing/tiny-random-gpt2
uv run modelscan scan hf://owner/name@<revision> --dest ./downloads/name   # pin a revision, keep the files
uv run modelscan baseline hf://owner/name --out baseline.json
```

The revision is resolved to an exact commit before download, files are fetched into a temp folder (removed afterwards unless `--dest`), and each LFS file is compared with the SHA-256 the Hub publishes (PRV-013). Nothing is imported or executed. Repos over 20 GB are refused.

## Project structure

```
src/
└── modelscan/
    ├── __init__.py
    ├── __main__.py
    ├── cli.py
    ├── models.py
    ├── config.py
    ├── ingest/
    ├── static/
    ├── provenance/
    ├── behaviour/
    ├── verdict/
    ├── report/
    └── rules/
```
