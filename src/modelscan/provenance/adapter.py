"""LoRA / PEFT adapter integrity (PRV-008)."""

from __future__ import annotations

from pathlib import PurePosixPath

from modelscan.models import Finding, Severity

from . import common as C
from .common import Folder, finding

KNOWN_PEFT = {
    "LORA", "ADALORA", "IA3", "LOHA", "LOKR", "OFT", "BOFT", "VERA", "FOURIERFT", "PREFIX_TUNING",
    "P_TUNING", "PROMPT_TUNING", "MULTITASK_PROMPT_TUNING", "ADAPTION_PROMPT", "POLY", "LN_TUNING",
    "XLORA", "HRA", "VBLORA", "CPT", "SHIRA", "ROAD", "BONE", "TRAINABLE_TOKENS",
}  # fmt: skip
ADAPTER_KEY_HINTS = ("lora", "ia3", "adapter", "prefix", "prompt", "oft", "boft", "vera", "hada", "lokr", "ln_tuning", "fourier", "vblora", "hra")
LARGE_ADAPTER_BYTES = 2 * 1024**3


def _norm(ref: str) -> str:
    return ref.strip().rstrip("/").lower()


def check(folder: Folder, card_bases: list[str]) -> list[Finding]:
    out: list[Finding] = []
    for rel, _ in folder.named("adapter_config.json"):
        cfg = folder.json(rel)
        base_dir = PurePosixPath(rel).parent
        if cfg is None:
            out.append(finding("PRV-008", Severity.MEDIUM, rel, "adapter_config.json is not readable JSON; adapter not verified"))
            continue

        base = cfg.get("base_model_name_or_path")
        if not isinstance(base, str) or not base:
            out.append(finding(
                "PRV-008", Severity.MEDIUM, rel, "Adapter does not say which base model it was trained on",
                atlas=C.ATLAS_SUPPLY_CHAIN_MODEL,
            ))  # fmt: skip
        else:
            claims = {_norm(b) for b in card_bases}
            sibling = folder.json((base_dir / "config.json").as_posix()) if (base_dir / "config.json").as_posix() in folder.files else None
            if sibling and isinstance(sibling.get("_name_or_path"), str):
                claims.add(_norm(sibling["_name_or_path"]))
            if claims and _norm(base) not in claims:
                out.append(finding(
                    "PRV-008", Severity.MEDIUM, rel,
                    f"Adapter base model {base!r} differs from what the model card or config names ({', '.join(sorted(claims))})",
                    atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, adapter_base=base, claimed=sorted(claims),
                ))  # fmt: skip

        peft = cfg.get("peft_type")
        if not isinstance(peft, str) or peft.upper() not in KNOWN_PEFT:
            out.append(finding("PRV-008", Severity.LOW, rel, f"Unrecognised peft_type {peft!r}", peft_type=peft))
        if peft == "LORA" or (isinstance(peft, str) and peft.upper() == "LORA"):
            if not cfg.get("target_modules"):
                out.append(finding("PRV-008", Severity.MEDIUM, rel, "LoRA adapter does not list target_modules"))
            r = cfg.get("r")
            if isinstance(r, int) and r >= 512:
                out.append(finding("PRV-008", Severity.MEDIUM, rel, f"LoRA rank {r} is far above normal; adapter may hide a full weight delta", r=r))
        if cfg.get("auto_mapping"):
            out.append(finding(
                "PRV-008", Severity.HIGH, rel, "Adapter config maps to custom model classes (auto_mapping)",
                atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, auto_mapping=cfg["auto_mapping"],
            ))  # fmt: skip

        siblings = {PurePosixPath(r).name: p for r, p in folder.files.items() if PurePosixPath(r).parent == base_dir}
        st = siblings.get("adapter_model.safetensors")
        legacy = siblings.get("adapter_model.bin")
        if legacy is not None:
            out.append(finding(
                "PRV-008", Severity.MEDIUM if st else Severity.HIGH,
                (base_dir / "adapter_model.bin").as_posix(),
                "Adapter weights are a pickle file (adapter_model.bin); loading runs code"
                + (" (a safetensors copy exists, but the .bin may differ)" if st else ""),
                atlas=C.ATLAS_SUPPLY_CHAIN_MODEL,
            ))  # fmt: skip
        if st is not None:
            header = C.safetensors_header(st)
            rel_st = (base_dir / "adapter_model.safetensors").as_posix()
            if header is not None:
                names = [k for k in header if k != "__metadata__"]
                if names and not any(h in n.lower() for n in names for h in ADAPTER_KEY_HINTS):
                    out.append(finding(
                        "PRV-008", Severity.HIGH, rel_st,
                        "adapter_model.safetensors has no adapter-style tensors: this looks like full weights, not an adapter",
                        atlas=C.ATLAS_SUPPLY_CHAIN_MODEL, sample=names[:3],
                    ))  # fmt: skip
                if C.tensor_bytes(header) > LARGE_ADAPTER_BYTES:
                    out.append(finding("PRV-008", Severity.MEDIUM, rel_st, "Adapter is over 2 GB; it may be a merged model", size=C.tensor_bytes(header)))
    return out
