#!/usr/bin/env python3
"""Inspect Megatron/HF module names matched by a LoRA preset, target_regex, or target_modules."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.common.profiles import resolve_model_profile


def classify_module(name: str) -> str:
    low = name.lower()
    if "ngram_embedding" in low or "ple_embedding" in low:
        return "ple_table"
    if "ple_gate" in low or "ple_proj" in low or ".ple." in low:
        return "ple_gate"
    if "mtp" in low:
        return "mtp"
    if "embed_tokens" in low or "word_embeddings" in low or "lm_head" in low or "output_layer" in low:
        return "embed_or_lm_head"
    if "visual.merger" in low or "aligner" in low:
        return "aligner"
    if "visual" in low or "vision" in low:
        return "vit"
    if "router" in low or low.endswith(".mlp.gate") or ".mlp.gate." in low:
        return "router"
    if "shared_expert" in low:
        return "shared_expert"
    if "experts" in low:
        return "routed_expert"
    if "linear_attn" in low or "in_proj" in low or "out_proj" in low:
        return "gdn"
    if "self_attn" in low or "self_attention" in low or "linear_qkv" in low or "linear_proj" in low:
        return "qsa_or_attn"
    if ".mlp." in low or "linear_fc1" in low or "linear_fc2" in low:
        return "dense_ffn"
    return "other"


def inspect_names(
    names: list[str],
    *,
    target_regex: str | None = None,
    target_modules: tuple[str, ...] = (),
    includes_router: bool = False,
) -> dict[str, Any]:
    matched: list[str] = []
    if target_regex:
        pat = re.compile(target_regex)
        matched = [n for n in names if pat.fullmatch(n)]
    elif target_modules:
        if "all-linear" in target_modules:
            for n in names:
                cat = classify_module(n)
                if cat in ("ple_table", "embed_or_lm_head", "mtp"):
                    continue
                if cat == "router" and "all-router" not in target_modules:
                    continue
                matched.append(n)
        else:
            suffixes = tuple(target_modules)
            for n in names:
                if n.split(".")[-1] in suffixes or any(n.endswith(f".{s}") for s in suffixes):
                    matched.append(n)

    counts = Counter(classify_module(m) for m in matched)
    errors: list[str] = []
    if not matched:
        errors.append("Zero modules matched.")
    if counts.get("router", 0) > 0 and not includes_router:
        errors.append(f"Matched {counts['router']} router modules while includes_router=False.")
    if counts.get("ple_table", 0) > 0:
        errors.append(f"Matched {counts['ple_table']} ple_table modules (ngram_embedding must stay frozen).")
    if counts.get("embed_or_lm_head", 0) > 0:
        errors.append(f"Matched {counts['embed_or_lm_head']} embed/lm_head modules unexpectedly.")

    return {
        "ok": len(errors) == 0,
        "total_names": len(names),
        "matched_count": len(matched),
        "counts_by_subsystem": dict(counts),
        "errors": errors,
        "sample_matched": matched[:15],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect LoRA target matches by architecture subsystem.")
    parser.add_argument("--names-file", required=True, type=Path)
    parser.add_argument("--model-family", default=None)
    parser.add_argument("--stage", default="cpt", choices=("cpt", "post"))
    parser.add_argument("--lora-preset", default=None)
    parser.add_argument("--target-regex", default=None)
    parser.add_argument("--target-modules", nargs="*", default=None)
    parser.add_argument("--includes-router", action="store_true")
    args = parser.parse_args(argv)

    names = [line.strip() for line in args.names_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    target_regex = args.target_regex
    target_modules: tuple[str, ...] = tuple(args.target_modules or ())
    includes_router = args.includes_router

    if args.model_family and not target_regex and not target_modules:
        prof = resolve_model_profile(args.model_family)
        presets = prof.cpt_lora_presets if args.stage == "cpt" else prof.post_lora_presets
        pid = args.lora_preset or (prof.default_cpt_lora_preset if args.stage == "cpt" else prof.default_post_lora_preset)
        preset = presets[pid]
        target_regex = preset.target_regex
        target_modules = preset.target_modules
        includes_router = preset.includes_router

    res = inspect_names(
        names,
        target_regex=target_regex,
        target_modules=target_modules,
        includes_router=includes_router,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
