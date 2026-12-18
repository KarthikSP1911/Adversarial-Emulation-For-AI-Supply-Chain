"""Tests for modelscan.provenance (PRV-* rules). All models here are synthetic."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

from modelscan.models import Severity, Status
from modelscan.provenance import make_baseline, scan
from modelscan.provenance import baseline as bl
from modelscan.provenance.deps import lookalike
from modelscan.provenance.metadata import parse_front_matter

CARD = "---\nlicense: mit\nlibrary_name: transformers\nbase_model: org/base\n---\n# Model\n"


def _st(path: Path, tensors: dict[str, list[int]]) -> None:
    """Write a tiny valid safetensors file (F32, zero-filled)."""
    header, off = {}, 0
    for name, shape in tensors.items():
        n = 4
        for d in shape:
            n *= d
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * off)


def _model(tmp_path: Path, **extra: str) -> Path:
    (tmp_path / "README.md").write_text(CARD)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2", "vocab_size": 10, "hidden_size": 4}))
    _st(tmp_path / "model.safetensors", {"wte.weight": [10, 4]})
    for name, text in extra.items():
        (tmp_path / name).write_text(text)
    return tmp_path


def _scan(root: Path, **kw):
    files = sorted(p for p in root.rglob("*") if p.is_file())
    return scan(files, root, **kw)


def _ids(r) -> set[str]:
    return {f.rule_id for f in r.findings}


def test_clean_model_has_no_findings(tmp_path: Path) -> None:
    r = _scan(_model(tmp_path))
    assert r.findings == [] and r.status == Status.OK


def test_front_matter_parser() -> None:
    meta = parse_front_matter("---\nlicense: mit\nbase_model:\n  - a/b\n  - c/d\n---\nbody")
    assert meta == {"license": "mit", "base_model": ["a/b", "c/d"]}


def test_missing_model_card(tmp_path: Path) -> None:
    root = _model(tmp_path)
    (root / "README.md").unlink()
    assert "PRV-001" in _ids(_scan(root))


def test_origin_references(tmp_path: Path) -> None:
    root = _model(tmp_path)
    (root / "config.json").write_text(json.dumps({"_name_or_path": "http://evil.example/model"}))
    r = _scan(root)
    assert any(f.rule_id == "PRV-002" and f.severity == Severity.HIGH for f in r.findings)


def test_local_path_origin_is_low(tmp_path: Path) -> None:
    root = _model(tmp_path)
    (root / "config.json").write_text(json.dumps({"_name_or_path": "/home/me/model", "vocab_size": 10, "hidden_size": 4}))
    assert any(f.rule_id == "PRV-002" and f.severity == Severity.LOW for f in _scan(root).findings)


def test_hub_record_detects_modified_weights(tmp_path: Path) -> None:
    root = _model(tmp_path)
    good = hashlib.sha256((root / "model.safetensors").read_bytes()).hexdigest()
    meta = root / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "model.safetensors.metadata").write_text(f"{'a' * 40}\n{good}\n1700000000.0\n")
    assert _scan(root).findings == []
    (meta / "model.safetensors.metadata").write_text(f"{'a' * 40}\n{'0' * 64}\n1700000000.0\n")
    f = next(f for f in _scan(root).findings if f.rule_id == "PRV-003")
    assert f.severity == Severity.CRITICAL and f.file == "model.safetensors"


def test_hub_record_git_blob_hash_for_small_files(tmp_path: Path) -> None:
    root = _model(tmp_path)
    data = (root / "config.json").read_bytes()
    etag = hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()
    meta = root / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "config.json.metadata").write_text(f"{'b' * 40}\n{etag}\n1.0\n")
    assert _scan(root).findings == []
    (root / "config.json").write_text(json.dumps({"model_type": "gpt2", "vocab_size": 10, "hidden_size": 4, "x": 1}))
    assert "PRV-003" in _ids(_scan(root))


def test_auto_map_local_and_cross_repo(tmp_path: Path) -> None:
    root = _model(tmp_path)
    (root / "modeling_x.py").write_text("x = 1\n")
    (root / "config.json").write_text(json.dumps({
        "vocab_size": 10, "hidden_size": 4,
        "auto_map": {"AutoModel": "modeling_x.XModel", "AutoConfig": "other/repo--configuration_y.YConfig"},
    }))  # fmt: skip
    sev = {f.severity for f in _scan(root).findings if f.rule_id == "PRV-004"}
    assert sev == {Severity.HIGH, Severity.CRITICAL}


def test_trust_remote_code_flag(tmp_path: Path) -> None:
    root = _model(tmp_path)
    (root / "tokenizer_config.json").write_text(json.dumps({"trust_remote_code": True}))
    assert "PRV-004" in _ids(_scan(root))


def test_code_in_config_value(tmp_path: Path) -> None:
    root = _model(tmp_path)
    (root / "generation_config.json").write_text(json.dumps({"note": "run os.system('id')"}))
    assert "PRV-005" in _ids(_scan(root))


def test_implausible_config_number(tmp_path: Path) -> None:
    root = _model(tmp_path)
    (root / "config.json").write_text(json.dumps({"vocab_size": -5, "hidden_size": 4}))
    assert "PRV-005" in _ids(_scan(root))


def test_weights_disagree_with_config(tmp_path: Path) -> None:
    root = _model(tmp_path)
    _st(root / "model.safetensors", {"wte.weight": [10, 8]})
    assert "PRV-006" in _ids(_scan(root))


def test_shard_index_total_size(tmp_path: Path) -> None:
    root = _model(tmp_path)
    (root / "model.safetensors").unlink()
    _st(root / "model-00001-of-00001.safetensors", {"wte.weight": [10, 4]})
    idx = {"metadata": {"total_size": 160}, "weight_map": {"wte.weight": "model-00001-of-00001.safetensors"}}
    (root / "model.safetensors.index.json").write_text(json.dumps(idx))
    assert _scan(root).findings == []
    idx["metadata"]["total_size"] = 999
    (root / "model.safetensors.index.json").write_text(json.dumps(idx))
    assert "PRV-006" in _ids(_scan(root))


def test_dependency_risks(tmp_path: Path) -> None:
    root = _model(tmp_path)
    (root / "requirements.txt").write_text(
        "--extra-index-url https://pypi.evil.example/simple\n"
        "git+https://github.com/x/y.git\n"
        "reqeusts==2.0\n"
        "numpy\n"
        "torch==2.1.0\n"
    )  # fmt: skip
    (root / "setup.py").write_text("print('hi')\n")
    msgs = " | ".join(f.message for f in _scan(root).findings if f.rule_id == "PRV-007")
    assert "dependency confusion" in msgs
    assert "not pinned to a commit" in msgs
    assert "typosquat" in msgs
    assert "Install or setup script" in msgs
    assert "1 dependency not pinned" in msgs


def test_lookalike_helper() -> None:
    assert lookalike("reqeusts") == "requests"
    assert lookalike("requests") is None
    assert lookalike("my-private-lib") is None


def test_adapter_checks(tmp_path: Path) -> None:
    root = tmp_path
    (root / "README.md").write_text(CARD)
    (root / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "base_model_name_or_path": "someone/else", "r": 8}))
    (root / "adapter_model.bin").write_bytes(b"\x80\x04N.")
    _st(root / "adapter_model.safetensors", {"model.layers.0.weight": [2, 2]})
    r = _scan(root)
    msgs = " | ".join(f.message for f in r.findings if f.rule_id == "PRV-008")
    assert "differs from what the model card" in msgs
    assert "does not list target_modules" in msgs
    assert "pickle file" in msgs
    assert "no adapter-style tensors" in msgs


def test_baseline_detects_drift(tmp_path: Path) -> None:
    root = _model(tmp_path)
    (root / "requirements.txt").write_text("numpy==1.26.0\n")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    saved = make_baseline(files, root)
    assert _scan(root, base=saved).findings == []
    assert bl.pins_from(saved) == {}  # no hashes were supplied

    (root / "config.json").write_text(json.dumps({"model_type": "llama", "vocab_size": 10, "hidden_size": 4}))
    (root / "extra.py").write_text("x = 1\n")
    (root / "requirements.txt").write_text("numpy==1.26.0\nbackdoor-lib==1.0\n")
    r = _scan(root, base=saved)
    by = {(f.rule_id, f.severity) for f in r.findings}
    assert ("PRV-010", Severity.HIGH) in by  # model_type changed
    assert ("PRV-009", Severity.HIGH) in by  # .py added
    assert ("PRV-011", Severity.MEDIUM) in by


def test_baseline_roundtrip_gives_pins(tmp_path: Path) -> None:
    root = _model(tmp_path)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    saved = make_baseline(files, root, {"model.safetensors": "ab" * 32})
    assert bl.pins_from(saved) == {"model.safetensors": "ab" * 32}


def test_revision_change(tmp_path: Path) -> None:
    root = _model(tmp_path)
    meta = root / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "config.json.metadata").write_text(f"{'a' * 40}\n{'c' * 40}\n1.0\n")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    saved = make_baseline(files, root)
    assert saved["revision"] == "a" * 40
    saved["revision"] = "d" * 40
    assert "PRV-009" in _ids(_scan(root, base=saved))


def test_no_network_or_load(tmp_path: Path) -> None:
    r = _scan(_model(tmp_path))
    assert any("the hub is contacted only by the hf:// download" in c for c in r.coverage)
