"""Dependency analysis for files shipped with a model (PRV-007).

Reads ``requirements*.txt``, ``environment.yml`` and ``pyproject.toml`` as text.
Nothing is installed and no index is contacted.
"""

from __future__ import annotations

import re
import tomllib

from modelscan.models import Finding, Severity

from . import common as C
from .common import Folder, finding

POPULAR = (
    "numpy pandas requests torch torchvision torchaudio transformers tensorflow scikit-learn scipy matplotlib "
    "pillow tokenizers safetensors accelerate datasets huggingface-hub sentencepiece protobuf pyyaml urllib3 "
    "cryptography setuptools boto3 flask django jinja2 tqdm einops peft bitsandbytes onnx onnxruntime keras "
    "xgboost lightgbm opencv-python langchain openai anthropic pydantic fastapi uvicorn numba sympy "
    "diffusers timm gradio streamlit jax flax optimum trl deepspeed vllm"
).split()
INDEX_FLAGS = re.compile(r"^(--index-url|-i|--extra-index-url|--find-links|-f|--trusted-host|--pre)\b", re.I)
NAME = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._\-]*)")
PICKLERS = {"dill", "cloudpickle", "joblib", "jsonpickle", "pickle5"}
INSTALL_SCRIPTS = {"setup.py", "install.sh", "install.bat", "install.ps1", "post_install.sh", "setup.sh", "run.sh"}


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _distance(a: str, b: str) -> int:
    """Damerau-Levenshtein (adjacent swap counts as one edit)."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            c = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def lookalike(name: str) -> str | None:
    n = _norm(name)
    if n in POPULAR or len(n) < 5:
        return None
    for p in POPULAR:
        if len(p) >= 5 and _distance(n, p) == 1:
            return p
    return None


def requirement_lines(text: str) -> list[str]:
    return [ln for ln in (re.sub(r"\s+#.*$", "", raw).strip() for raw in text.splitlines()) if ln and not ln.startswith("#")]


def package_names(folder: Folder) -> dict[str, set[str]]:
    """file -> normalised package names, for baselines."""
    out: dict[str, set[str]] = {}
    for rel, lines in _specs(folder).items():
        names = set()
        for ln in lines:
            if not ln.startswith("-") and (m := NAME.match(ln)):
                names.add(_norm(m.group(1)))
        out[rel] = names
    return out


def _specs(folder: Folder) -> dict[str, list[str]]:
    specs: dict[str, list[str]] = {}
    for rel, path in sorted(folder.files.items()):
        base = rel.rsplit("/", 1)[-1].lower()
        try:
            if re.fullmatch(r"(requirements|constraints)[\w\-.]*\.txt", base):
                specs[rel] = requirement_lines(path.read_text(encoding="utf-8", errors="replace"))
            elif base == "pyproject.toml":
                data = tomllib.loads(path.read_text(encoding="utf-8"))
                specs[rel] = [str(x) for x in data.get("project", {}).get("dependencies", [])]
                specs[rel] += [str(x) for x in data.get("build-system", {}).get("requires", [])]
            elif base in ("environment.yml", "environment.yaml"):
                specs[rel] = [m.group(1) for m in re.finditer(r"^\s*-\s+([^\s#:]+(?:[=<>~!]+[^\s#]*)?)\s*$", path.read_text(encoding="utf-8", errors="replace"), re.M)]
        except (OSError, ValueError):
            continue
    return specs


def check(folder: Folder) -> list[Finding]:
    out: list[Finding] = []
    for rel, lines in _specs(folder).items():
        unpinned = []
        for ln in lines:
            if INDEX_FLAGS.match(ln):
                out.append(finding(
                    "PRV-007", Severity.HIGH, rel, f"Changes where packages come from: {ln!r}; enables dependency confusion",
                    atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, line=ln,
                ))  # fmt: skip
                continue
            if re.match(r"^(-e\s+)?(git\+|hg\+|svn\+|https?://|file:|\.{0,2}/|[A-Za-z]:[\\/])", ln):
                pinned = bool(re.search(r"@[0-9a-f]{40}\b", ln))
                sev = Severity.MEDIUM if pinned else Severity.HIGH
                out.append(finding(
                    "PRV-007", sev, rel,
                    f"Installs from a URL or path instead of an index: {ln[:120]!r}" + ("" if pinned else " (not pinned to a commit)"),
                    atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, line=ln[:200],
                ))  # fmt: skip
                continue
            m = NAME.match(ln)
            if not m or ln.startswith("-"):
                continue
            name = m.group(1)
            if (near := lookalike(name)):
                out.append(finding(
                    "PRV-007", Severity.HIGH, rel, f"Package {name!r} is one edit away from popular package {near!r} (typosquat?)",
                    atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, package=name, resembles=near,
                ))  # fmt: skip
            if _norm(name) in PICKLERS:
                out.append(finding("PRV-007", Severity.LOW, rel, f"{name} loads arbitrary objects; check how this model uses it", package=name))
            if "==" not in ln and "@" not in ln:
                unpinned.append(name)
        if unpinned:
            out.append(finding(
                "PRV-007", Severity.LOW, rel, f"{len(unpinned)} dependenc{'y' if len(unpinned) == 1 else 'ies'} not pinned with ==",
                packages=unpinned[:20],
            ))  # fmt: skip
    for rel in sorted(folder.files):
        if rel.rsplit("/", 1)[-1].lower() in INSTALL_SCRIPTS:
            out.append(finding(
                "PRV-007", Severity.MEDIUM, rel, "Install or setup script shipped with the model; it runs when someone follows the install steps",
                atlas=C.ATLAS_SUPPLY_CHAIN_MODEL,
            ))  # fmt: skip
    return out
