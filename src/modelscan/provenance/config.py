"""Config tampering and weight/config consistency.

Rules: PRV-004 config loads code (``auto_map``, ``trust_remote_code``),
PRV-005 suspicious content inside a config, PRV-006 weights disagree with the
config or the shard index.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import PurePosixPath

from modelscan.models import Finding, Severity

from . import common as C
from .common import Folder, finding

CONFIG_NAMES = ("config.json", "generation_config.json", "tokenizer_config.json", "preprocessor_config.json",
                "special_tokens_map.json", "adapter_config.json")  # fmt: skip
# Fields that hold prose or templates other checkers own.
_SKIP_KEYS = {"chat_template", "_name_or_path", "base_model_name_or_path", "id2label", "label2id", "added_tokens_decoder"}
_CODE_IN_VALUE = re.compile(
    r"__import__|\bos\.system\b|\bsubprocess\b|\beval\s*\(|\bexec\s*\(|\bcurl\s+https?://|\bwget\s+https?://|"
    r"\bpowershell\b|\bnc\s+-e\b|/bin/(?:ba)?sh\b|\bbase64\s+-d\b", re.I)  # fmt: skip
_EMBED_KEYS = re.compile(r"(^|\.)(embed_tokens|wte|word_embeddings|tok_embeddings|embeddings)\.weight$|word_embeddings\.weight$")
_VOCAB = ("vocab_size",)
_HIDDEN = ("hidden_size", "n_embd", "d_model", "dim")


def _walk(node: object, path: str = "") -> Iterator[tuple[str, object]]:
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node[:2000]):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, node


def _module_file(folder: Folder, cfg_rel: str, module: str) -> str | None:
    base = PurePosixPath(cfg_rel).parent
    rel = (base / (module.replace(".", "/") + ".py")).as_posix()
    return rel if rel in folder.files else None


def check_remote_code(folder: Folder) -> list[Finding]:
    out: list[Finding] = []
    for rel, _ in folder.named(*CONFIG_NAMES):
        cfg = folder.json(rel)
        if cfg is None:
            continue
        if cfg.get("trust_remote_code") is True:
            out.append(finding("PRV-004", Severity.HIGH, rel, "Config sets trust_remote_code to true", atlas=C.ATLAS_SUPPLY_CHAIN_MODEL))
        for field in ("auto_map", "auto_mapping"):
            amap = cfg.get(field)
            if not isinstance(amap, dict):
                continue
            for cls, target in amap.items():
                for ref in target if isinstance(target, list) else [target]:
                    if not isinstance(ref, str):
                        continue
                    if "--" in ref:
                        repo = ref.split("--", 1)[0]
                        out.append(finding(
                            "PRV-004", Severity.CRITICAL, rel,
                            f"{field}[{cls}] loads code from another repository ({repo}); that repo can change it at any time",
                            atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, reference=ref, repository=repo,
                        ))  # fmt: skip
                        continue
                    module = ref.rsplit(".", 1)[0]
                    local = _module_file(folder, rel, module)
                    out.append(finding(
                        "PRV-004", Severity.HIGH if local else Severity.MEDIUM, rel,
                        f"{field}[{cls}] runs custom code from {local or module + '.py'}"
                        + ("" if local else " (file not shipped here)"),
                        atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, reference=ref, module_file=local,
                    ))  # fmt: skip
    return out


def check_config_content(folder: Folder) -> list[Finding]:
    out: list[Finding] = []
    for rel, _ in folder.named(*CONFIG_NAMES):
        cfg = folder.json(rel)
        if cfg is None:
            continue
        for path, value in _walk(cfg):
            leaf = path.split(".")[-1].split("[")[0]
            if leaf in _SKIP_KEYS or not isinstance(value, str):
                continue
            if _CODE_IN_VALUE.search(value):
                out.append(finding(
                    "PRV-005", Severity.HIGH, rel, f"{path} holds code- or shell-like text",
                    atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, field=path, excerpt=value[:120],
                ))  # fmt: skip
            elif len(value) > 20_000 and leaf not in ("merges", "vocab"):
                out.append(finding("PRV-005", Severity.LOW, rel, f"{path} is {len(value)} characters of text", field=path))
        if rel.endswith("config.json") and not rel.endswith(("adapter_config.json", "tokenizer_config.json")):
            for key in (*_VOCAB, *_HIDDEN, "num_hidden_layers", "num_attention_heads", "n_layer", "n_head"):
                v = cfg.get(key)
                if v is None:
                    continue
                if isinstance(v, bool) or not isinstance(v, int) or v <= 0 or v > 10_000_000:
                    out.append(finding("PRV-005", Severity.MEDIUM, rel, f"{key} is {v!r}, outside any plausible range", field=key, value=v))
    return out


def check_weights_vs_config(folder: Folder) -> list[Finding]:
    out: list[Finding] = []
    out += _check_index_sizes(folder)
    for rel, _ in folder.named("config.json"):
        cfg = folder.json(rel)
        if not cfg:
            continue
        vocab = next((cfg[k] for k in _VOCAB if isinstance(cfg.get(k), int)), None)
        hidden = next((cfg[k] for k in _HIDDEN if isinstance(cfg.get(k), int)), None)
        if vocab is None or hidden is None:
            continue
        base = PurePosixPath(rel).parent
        for wrel, wpath in sorted(folder.files.items()):
            if PurePosixPath(wrel).parent != base or not wrel.endswith(".safetensors"):
                continue
            header = C.safetensors_header(wpath)
            for name, info in (header or {}).items():
                if name == "__metadata__" or not isinstance(info, dict) or not _EMBED_KEYS.search(name):
                    continue
                shape = info.get("shape")
                if isinstance(shape, list) and len(shape) == 2 and shape != [vocab, hidden] and shape[::-1] != [vocab, hidden]:
                    out.append(finding(
                        "PRV-006", Severity.HIGH, wrel,
                        f"{name} has shape {shape}, but {rel} declares vocab_size={vocab} and hidden size={hidden}: "
                        "weights and config come from different models or were edited",
                        atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, tensor=name, shape=shape, vocab_size=vocab, hidden_size=hidden,
                    ))  # fmt: skip
    return out


def _check_index_sizes(folder: Folder) -> list[Finding]:
    out: list[Finding] = []
    for rel, _ in folder.named("model.safetensors.index.json", "adapter_model.safetensors.index.json"):
        idx = folder.json(rel)
        if not idx or not isinstance(idx.get("metadata"), dict) or not isinstance(idx.get("weight_map"), dict):
            continue
        declared = idx["metadata"].get("total_size")
        if not isinstance(declared, int):
            continue
        base = PurePosixPath(rel).parent
        total = 0
        for shard in sorted(set(v for v in idx["weight_map"].values() if isinstance(v, str))):
            p = folder.files.get((base / shard).as_posix())
            header = C.safetensors_header(p) if p else None
            if header is None:
                total = -1
                break
            total += C.tensor_bytes(header)
        if total >= 0 and total != declared:
            out.append(finding(
                "PRV-006", Severity.HIGH, rel,
                f"Index declares {declared} bytes of tensors but the shards hold {total}: weights were added, removed or swapped",
                atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, declared=declared, actual=total,
            ))  # fmt: skip
    return out
