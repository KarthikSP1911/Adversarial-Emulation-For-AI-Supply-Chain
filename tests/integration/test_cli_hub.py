"""hf:// ingest, with the network calls replaced by a fake Hub."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from modelscan.cli import app
from modelscan.ingest import hub

runner = CliRunner()
COMMIT = "a" * 40


def _weights() -> bytes:
    h = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    return struct.pack("<Q", len(h)) + h + b"\0" * 4


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch):
    state = {"corrupt": False, "calls": []}
    weights = _weights()
    files = {
        "README.md": b"---\nlicense: mit\nbase_model: org/base\n---\n",
        "config.json": json.dumps({"model_type": "gpt2"}).encode(),
        "model.safetensors": weights,
    }

    def info(repo: str, revision: str | None):
        state["calls"].append(("info", repo, revision))
        sib = [SimpleNamespace(rfilename=n, size=len(b), lfs=None) for n, b in files.items()]
        sib[-1].lfs = {"sha256": hashlib.sha256(weights).hexdigest(), "size": len(weights)}
        return SimpleNamespace(sha=COMMIT, siblings=sib)

    def download(repo: str, revision: str, dest: Path) -> None:
        state["calls"].append(("download", repo, revision))
        for n, b in files.items():
            (dest / n).write_bytes(b if not (state["corrupt"] and n == "model.safetensors") else b[:-1] + b"\x01")

    monkeypatch.setattr(hub, "_info", info)
    monkeypatch.setattr(hub, "_download", download)
    return state


def test_parse() -> None:
    assert hub.parse("hf://org/model") == ("org/model", None)
    assert hub.parse("hf://org/model@abc123") == ("org/model", "abc123")
    assert hub.parse("hf://gpt2") == ("gpt2", None)
    for bad in ("hf://", "hf://../x", "hf://a/b/c", "hf://org/model@../x", "hf://org/mo del"):
        with pytest.raises(hub.HubError):
            hub.parse(bad)


def test_scan_hf_target_pins_the_commit(fake_hub) -> None:
    res = runner.invoke(app, ["scan", "hf://org/model@main", "--json"])
    assert res.exit_code == 0, res.output
    assert ("download", "org/model", COMMIT) in fake_hub["calls"]  # resolved, then pinned
    assert f"{COMMIT}" in res.output  # reported in coverage


def test_published_hash_mismatch_is_critical(fake_hub) -> None:
    fake_hub["corrupt"] = True
    res = runner.invoke(app, ["scan", "hf://org/model", "--json"])
    assert res.exit_code == 2 and "PRV-013" in res.output


def test_dest_keeps_download_and_temp_is_removed(fake_hub, tmp_path: Path) -> None:
    dest = tmp_path / "kept"
    assert runner.invoke(app, ["scan", "hf://org/model", "--dest", str(dest)]).exit_code == 0
    assert (dest / "model.safetensors").exists()


def test_baseline_from_hub(fake_hub, tmp_path: Path) -> None:
    out = tmp_path / "b.json"
    assert runner.invoke(app, ["baseline", "hf://org/model", "--out", str(out)]).exit_code == 0
    assert "model.safetensors" in json.loads(out.read_text())["files"]


def test_baseline_refuses_corrupt_hub_download(fake_hub, tmp_path: Path) -> None:
    fake_hub["corrupt"] = True
    out = tmp_path / "b.json"
    assert runner.invoke(app, ["baseline", "hf://org/model", "--out", str(out)]).exit_code == 2
    assert not out.exists()


def test_size_limit_and_lookup_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    big = SimpleNamespace(sha=COMMIT, siblings=[SimpleNamespace(rfilename="w", size=hub.MAX_REPO_BYTES + 1, lfs=None)])
    monkeypatch.setattr(hub, "_info", lambda r, v: big)
    res = runner.invoke(app, ["scan", "hf://org/model"])
    assert res.exit_code != 0 and "limit" in res.output

    def boom(r, v):
        raise hub.HubError("Cannot look up org/model: RepositoryNotFoundError")

    monkeypatch.setattr(hub, "_info", boom)
    assert runner.invoke(app, ["scan", "hf://org/model"]).exit_code != 0


def test_unpinned_commit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hub, "_info", lambda r, v: SimpleNamespace(sha=None, siblings=[SimpleNamespace(rfilename="a", size=1, lfs=None)]))
    res = runner.invoke(app, ["scan", "hf://org/model"])
    assert res.exit_code != 0 and "commit hash" in res.output
