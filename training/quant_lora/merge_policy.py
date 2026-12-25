#!/usr/bin/env python3
"""Quantized-Base LoRA Merge & Iterative Update Policy Engine (Dry-Run by Default).

Implements the 4 canonical 4xB300 update/merge architectures:
  1. zero_merge_adapter_only      : Immutable 4-bit base forever (default for RL & fast SFT).
  2. selective_non_expert_merge   : Merge ONLY into BF16 / FP8 / MXFP8 non-expert layers;
                                    hard-rejects any 4-bit MXFP4/NVFP4 routed expert or router/PLE.
  3. adapter_concat_svd           : Pure FP32 adapter-side consolidation via bit-exact block concat
                                    [A1; A2] / [s1*B1, s2*B2] or Frobenius-energy-bounded SVD (>=99%).
  4. dequant_merge_requant_guarded: Hard-blocks merging LoRA into 4-bit MXFP4/NVFP4 routed experts
                                    unless `--allow-destructive-4bit-requant --with-qad` is explicitly
                                    passed (or clean official BF16-master merge + QAD on Qwen3.8).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.common.profiles import (  # noqa: E402
    MERGE_UPDATE_POLICIES,
    resolve_quant_lora_profile,
)

# Precision buckets
FOUR_BIT_PRECISIONS = frozenset({"mxfp4", "nvfp4", "fp4", "int4", "nf4"})
SELECTIVE_MERGE_SAFE_PRECISIONS = frozenset({"bf16", "fp32", "fp16", "fp8", "mxfp8"})
FORBIDDEN_MERGE_PATTERNS = (
    r"(^|\.)router(\.|$)",
    r"\.mlp\.gate(\.|$)",
    r"(^|\.)(ple_embedding|ngram_embedding|ngram_table)(\.|$)",
    r"(^|\.)mtp(\.|$)",
)

# Canonical merge / requant drift gate thresholds
DEFAULT_DRIFT_THRESHOLDS: dict[str, float] = {
    "max_logit_kl_nats": 0.02,
    "min_router_top10_agreement": 0.97,
    "max_scale_flip_rate": 0.01,
    "max_accuracy_drop_pp": 0.30,
    "max_nothink_leak_count": 0.0,
}


# ---------------------------------------------------------------------------
# Quantization Manifest Inspection & Precision Classification
# ---------------------------------------------------------------------------


def _matches_wildcard_or_regex(name: str, pattern: str) -> bool:
    if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(name, f"*{pattern}*"):
        return True
    try:
        return re.search(pattern, name) is not None
    except re.error:
        return pattern in name


def _normalize_precision_label(raw: str) -> str:
    low = str(raw or "").strip().lower()
    if "nvfp4" in low or "modelopt_fp4" in low:
        return "nvfp4"
    if "mxfp4" in low:
        return "mxfp4"
    if "fp4" in low:
        return "fp4"
    if "mxfp8" in low:
        return "mxfp8"
    if "fp8" in low:
        return "fp8"
    if "bf16" in low or "bfloat16" in low:
        return "bf16"
    if "fp32" in low or "float32" in low:
        return "fp32"
    if "fp16" in low or "float16" in low:
        return "fp16"
    return low or "bf16"


def load_quant_manifest(path: str | Path) -> dict[str, Any]:
    """Load hf_quant_config.json, params.json, or quant_manifest.json."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Quant manifest not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def is_forbidden_merge_module(module_name: str) -> bool:
    return any(re.search(pat, module_name) for pat in FORBIDDEN_MERGE_PATTERNS)


def classify_base_tensor_precision(
    module_name: str,
    quant_manifest: Mapping[str, Any] | None = None,
    *,
    profile_id: str | None = None,
) -> str:
    """Resolve base tensor precision ('mxfp4', 'nvfp4', 'fp8', 'mxfp8', 'bf16', 'fp32').

    Supports:
    - NVIDIA ModelOpt `hf_quant_config.json` (`quantization.quant_algo`, `exclude_modules`, `quantized_layers`)
    - Mistral `params.json` (`quantization` / `mxfp4` / `mxfp8` layout)
    - Local `quant_manifest.json` (`layer_precisions` / `nvfp4_modules` / `fp8_modules` / `bf16_modules`)
    - Profile defaults from `QUANT_LORA_PROFILES` as fallback.
    """
    low = module_name.lower()
    manifest = dict(quant_manifest or {})

    # 1. Explicit per-layer mapping (quant_manifest.json or ModelOpt quantized_layers)
    for map_key in ("layer_precisions", "quantized_layers", "modules"):
        layer_map = manifest.get(map_key)
        if isinstance(layer_map, Mapping):
            if module_name in layer_map:
                entry = layer_map[module_name]
                if isinstance(entry, Mapping):
                    return _normalize_precision_label(
                        entry.get("quant_algo") or entry.get("precision") or entry.get("dtype") or "bf16"
                    )
                return _normalize_precision_label(str(entry))
            for k, v in layer_map.items():
                if _matches_wildcard_or_regex(module_name, str(k)):
                    if isinstance(v, Mapping):
                        return _normalize_precision_label(
                            v.get("quant_algo") or v.get("precision") or v.get("dtype") or "bf16"
                        )
                    return _normalize_precision_label(str(v))

    # 2. Explicit bucket lists (from QAT quant_manifest.json)
    for bucket_key, prec in (
        ("bf16_modules", "bf16"),
        ("bf16_keep", "bf16"),
        ("nvfp4_modules", "nvfp4"),
        ("mxfp4_modules", "mxfp4"),
        ("mxfp8_modules", "mxfp8"),
        ("fp8_modules", "fp8"),
    ):
        items = manifest.get(bucket_key)
        if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
            if any(_matches_wildcard_or_regex(module_name, str(p)) for p in items):
                return prec

    # 3. ModelOpt hf_quant_config.json structure
    qcfg = manifest.get("quantization") if isinstance(manifest.get("quantization"), Mapping) else manifest
    exclude = qcfg.get("exclude_modules") or qcfg.get("ignore") or []
    if isinstance(exclude, Sequence) and not isinstance(exclude, (str, bytes)):
        if any(_matches_wildcard_or_regex(module_name, str(pat)) for pat in exclude):
            return "bf16"

    # 4. Always-BF16 structural subsystems (router, PLE, MTP, vision, embed, norms, GDN/GDP ctrl)
    if (
        is_forbidden_merge_module(module_name)
        or any(
            tok in low
            for tok in (
                "norm",
                "embed_tokens",
                "word_embeddings",
                "lm_head",
                "output_layer",
                "vision",
                "visual",
                "gated_residual",
                "conv1d",
                "a_log",
                "dt_bias",
            )
        )
    ):
        return "bf16"

    # 5. Quant algo hints from manifest or profile
    q_algo = _normalize_precision_label(
        str(qcfg.get("quant_algo") or qcfg.get("routed_expert_format") or "")
    )
    dense_algo = _normalize_precision_label(
        str(qcfg.get("dense_format") or qcfg.get("dense_layer_format") or "")
    )
    if profile_id:
        prof = resolve_quant_lora_profile(profile_id)
        if q_algo == "bf16":
            q_algo = prof.routed_expert_format
        if dense_algo == "bf16":
            dense_algo = prof.dense_layer_format

    # Routed experts (NOT shared_expert!) and QSA sparse indexer Q/K -> 4-bit
    is_shared = "shared_expert" in low
    if (not is_shared and ("mlp.experts" in low or ".experts." in low or low.endswith(".experts"))) or (
        "indexer." in low and any(k in low for k in ("q_proj", "k_proj", "wq", "wk"))
    ):
        return q_algo if q_algo in FOUR_BIT_PRECISIONS else "mxfp4"

    # Shared expert & dense attention / GDP / GDN projections -> FP8 / MXFP8 or BF16
    if is_shared or any(
        tok in low
        for tok in (
            "self_attn",
            "self_attention",
            "linear_attn",
            "gdn",
            "gdp",
            "qsa",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj",
            "out_proj",
            "linear_qkv",
            "linear_proj",
        )
    ):
        return dense_algo if dense_algo in ("fp8", "mxfp8") else "bf16"

    return "bf16"


# ---------------------------------------------------------------------------
# Strategy 1: Zero-Merge Adapter Continuation
# ---------------------------------------------------------------------------


def plan_zero_merge_continuation(
    *,
    profile_id: str,
    stage: str = "rl_split",
    init_lora_adapter: str | None = None,
    lora_rank: int | None = None,
) -> dict[str, Any]:
    """Build zero-merge adapter continuation plan (4-bit base strictly immutable)."""
    prof = resolve_quant_lora_profile(profile_id)
    tier = prof.tiers["tier1_dense_safe"]
    eff_rank = int(lora_rank or tier.rank)
    return {
        "strategy": "zero_merge_adapter_only",
        "ok": True,
        "dry_run": True,
        "model_family": prof.family_id,
        "stage": stage,
        "base_mutated": False,
        "init_lora_adapter": init_lora_adapter,
        "lora_rank": eff_rank,
        "vllm_flags": [
            "--enable-lora",
            f"--max-lora-rank {max(eff_rank, 64)}",
        ],
        "vllm_env": {
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True" if stage == "rl_split" else "False",
            "VLLM_STRICT_QUANT_SCHEME": "1",
        },
        "errors": [],
        "warnings": [],
    }


# ---------------------------------------------------------------------------
# Strategy 2: Selective / Hybrid Merge (BF16 / FP8 / MXFP8 Non-Expert Only)
# ---------------------------------------------------------------------------


def plan_selective_non_expert_merge(
    lora_targets: Sequence[str],
    quant_manifest: Mapping[str, Any] | None = None,
    *,
    profile_id: str | None = None,
    static_fp8_activations: bool = True,
) -> dict[str, Any]:
    """Validate that EVERY LoRA target resolves to BF16/FP8/MXFP8 only (zero 4-bit experts)."""
    if not lora_targets:
        return {
            "strategy": "selective_non_expert_merge",
            "ok": False,
            "dry_run": True,
            "base_mutated": False,
            "errors": ["No LoRA target modules provided for selective merge."],
            "warnings": [],
            "target_classifications": {},
            "rejected_4bit_targets": [],
            "rejected_forbidden_targets": [],
            "requires_fp8_input_scale_recalibration": False,
        }

    classifications: dict[str, str] = {}
    rejected_4bit: list[str] = []
    rejected_forbidden: list[str] = []
    fp8_targets: list[str] = []
    errors: list[str] = []
    warnings: list[str] = []

    for mod in lora_targets:
        prec = classify_base_tensor_precision(mod, quant_manifest, profile_id=profile_id)
        classifications[mod] = prec
        if is_forbidden_merge_module(mod):
            rejected_forbidden.append(mod)
        elif prec in FOUR_BIT_PRECISIONS:
            rejected_4bit.append(mod)
        elif prec in ("fp8", "mxfp8"):
            fp8_targets.append(mod)
        elif prec not in SELECTIVE_MERGE_SAFE_PRECISIONS:
            errors.append(f"Unsupported base precision {prec!r} for selective merge on {mod!r}.")

    if rejected_4bit:
        errors.append(
            f"BLOCKED: {len(rejected_4bit)} target(s) hit 4-bit MXFP4/NVFP4 base weights "
            f"(e.g. {rejected_4bit[:3]}). Selective hybrid merge only allows BF16/FP8/MXFP8 non-expert layers."
        )
    if rejected_forbidden:
        errors.append(
            f"BLOCKED: {len(rejected_forbidden)} target(s) hit forbidden router/PLE/MTP modules "
            f"(e.g. {rejected_forbidden[:3]})."
        )

    needs_recal = bool(fp8_targets) and static_fp8_activations
    if needs_recal:
        warnings.append(
            f"{len(fp8_targets)} FP8/MXFP8 dense target(s) will be folded; re-calibrate static FP8 input_scale "
            "on 512-1024 samples (~2-5 min on 4xB300) and run drift regression gate before serving."
        )

    return {
        "strategy": "selective_non_expert_merge",
        "ok": len(errors) == 0,
        "dry_run": True,
        "base_mutated": False,
        "routed_experts_untouched": len(rejected_4bit) == 0,
        "target_classifications": classifications,
        "rejected_4bit_targets": rejected_4bit,
        "rejected_forbidden_targets": rejected_forbidden,
        "fp8_merge_count": len(fp8_targets),
        "requires_fp8_input_scale_recalibration": needs_recal,
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Strategy 3: Adapter-Side Exact Block Concatenation & Bounded-Energy SVD
# ---------------------------------------------------------------------------


def _matmul_py(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    rows = len(a)
    inner = len(b)
    cols = len(b[0]) if b else 0
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        ai = a[i]
        oi = out[i]
        for k in range(inner):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(cols):
                oi[j] += aik * bk[j]
    return out


def _transpose_py(m: list[list[float]]) -> list[list[float]]:
    if not m:
        return []
    rows = len(m)
    cols = len(m[0])
    return [[m[r][c] for r in range(rows)] for c in range(cols)]


def _thin_qr_mgs_py(mat: list[list[float]], tol: float = 1e-12) -> tuple[list[list[float]], list[list[float]]]:
    """Modified Gram-Schmidt thin QR for m x n matrix: returns Q (m x k), R (k x n)."""
    m = len(mat)
    n = len(mat[0]) if m else 0
    cols = [[mat[r][c] for r in range(m)] for c in range(n)]
    q_cols: list[list[float]] = []
    r_rows: list[list[float]] = []

    for j in range(n):
        v = list(cols[j])
        r_col: list[float] = []
        for qi in q_cols:
            proj = sum(qi[r] * v[r] for r in range(m))
            r_col.append(proj)
            for r in range(m):
                v[r] -= proj * qi[r]
        # Second orthogonalization pass for numerical stability
        for idx, qi in enumerate(q_cols):
            corr = sum(qi[r] * v[r] for r in range(m))
            r_col[idx] += corr
            for r in range(m):
                v[r] -= corr * qi[r]
        norm = math.sqrt(sum(x * x for x in v))
        if norm > tol:
            q_new = [x / norm for x in v]
            q_cols.append(q_new)
            new_row = [0.0] * n
            new_row[j] = norm
            r_rows.append(new_row)
            for idx, val in enumerate(r_col):
                r_rows[idx][j] = val
        else:
            for idx, val in enumerate(r_col):
                r_rows[idx][j] = val

    k = len(q_cols)
    q_mat = [[q_cols[c][r] for c in range(k)] for r in range(m)]
    return q_mat, r_rows


def _jacobi_symmetric_eigen_py(
    sym: list[list[float]], *, max_sweeps: int = 60, tol: float = 1e-13
) -> tuple[list[float], list[list[float]]]:
    """Cyclic Jacobi eigendecomposition of symmetric n x n matrix -> (eigenvalues, V_cols)."""
    n = len(sym)
    if n == 0:
        return [], []
    a = [list(row) for row in sym]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                val = abs(a[p][q])
                if val > max_off:
                    max_off = val
        if max_off <= tol:
            break
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= tol:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c

                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(n):
                    if r == p or r == q:
                        continue
                    arp = a[r][p]
                    arq = a[r][q]
                    a[r][p] = c * arp - s * arq
                    a[p][r] = a[r][p]
                    a[r][q] = s * arp + c * arq
                    a[q][r] = a[r][q]
                for r in range(n):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq

    eigvals = [a[i][i] for i in range(n)]
    return eigvals, v


def consolidate_adapters_concat_svd_py(
    adapters: Sequence[Mapping[str, Any]],
    *,
    max_rank: int | None = None,
    min_energy_ratio: float = 0.99,
) -> dict[str, Any]:
    """Consolidate multiple LoRA adapters in FP32 without touching 4-bit base weights.

    Each adapter dict has:
      - `a`: 2D list `[rank, in_dim]`
      - `b`: 2D list `[out_dim, rank]`
      - `scaling`: float (default `1.0`)

    Returns bit-exact `[A1; A2]` / `[s1*B1, s2*B2]` concatenation when `max_rank is None`
    or `sum(ranks) <= max_rank`, else compact QR+Jacobi optimal rank-`max_rank` SVD
    gated by Frobenius energy ratio `>= min_energy_ratio`.
    """
    if not adapters:
        raise ValueError("adapters must be a non-empty sequence")
    if max_rank is not None and max_rank <= 0:
        raise ValueError(f"max_rank must be positive, got {max_rank}")

    a_cat: list[list[float]] = []
    b_cols_cat: list[list[float]] = []
    in_dim: int | None = None
    out_dim: int | None = None
    total_rank = 0

    for idx, ad in enumerate(adapters):
        a_mat = [[float(x) for x in row] for row in ad["a"]]
        b_mat = [[float(x) for x in row] for row in ad["b"]]
        scaling = float(ad.get("scaling", 1.0))
        r_a = len(a_mat)
        if r_a == 0 or not b_mat:
            raise ValueError(f"Adapter {idx} has empty A or B matrix")
        r_b = len(b_mat[0])
        if r_a != r_b:
            raise ValueError(f"Adapter {idx} rank mismatch: A has {r_a}, B has {r_b}")
        cur_in = len(a_mat[0])
        cur_out = len(b_mat)
        if in_dim is None:
            in_dim, out_dim = cur_in, cur_out
        elif cur_in != in_dim or cur_out != out_dim:
            raise ValueError(
                f"Adapter {idx} dim mismatch: ({cur_out},{cur_in}) vs ({out_dim},{in_dim})"
            )
        total_rank += r_a
        a_cat.extend(a_mat)
        for col_idx in range(r_b):
            b_cols_cat.append([b_mat[row_idx][col_idx] * scaling for row_idx in range(cur_out)])

    assert in_dim is not None and out_dim is not None
    b_cat = [[b_cols_cat[c][r] for c in range(total_rank)] for r in range(out_dim)]

    if max_rank is None or total_rank <= max_rank:
        return {
            "strategy": "adapter_concat_svd",
            "mode": "exact_concat",
            "ok": True,
            "base_mutated": False,
            "input_total_rank": total_rank,
            "output_rank": total_rank,
            "scaling": 1.0,
            "energy_ratio": 1.0,
            "min_energy_ratio": min_energy_ratio,
            "singular_values": [],
            "a": a_cat,
            "b": b_cat,
            "errors": [],
        }

    # Compact QR-compressed SVD on tiny core matrix C = R_b @ R_a^T
    q_b, r_b = _thin_qr_mgs_py(b_cat)
    q_a, r_a = _thin_qr_mgs_py(_transpose_py(a_cat))
    k_b = len(r_b)
    k_a = len(r_a)
    if k_b == 0 or k_a == 0:
        zeros_a = [[0.0] * in_dim for _ in range(max_rank)]
        zeros_b = [[0.0] * max_rank for _ in range(out_dim)]
        return {
            "strategy": "adapter_concat_svd",
            "mode": "svd_truncated",
            "ok": True,
            "base_mutated": False,
            "input_total_rank": total_rank,
            "output_rank": max_rank,
            "scaling": 1.0,
            "energy_ratio": 1.0,
            "min_energy_ratio": min_energy_ratio,
            "singular_values": [0.0] * max_rank,
            "a": zeros_a,
            "b": zeros_b,
            "errors": [],
        }

    core = _matmul_py(r_b, _transpose_py(r_a))  # k_b x k_a
    gram = _matmul_py(_transpose_py(core), core)  # k_a x k_a
    eigvals, v_mat = _jacobi_symmetric_eigen_py(gram)
    order = sorted(range(len(eigvals)), key=lambda i: eigvals[i], reverse=True)
    sigmas = [math.sqrt(max(eigvals[i], 0.0)) for i in order]
    total_energy = sum(s * s for s in sigmas)

    eff_r = min(max_rank, len(sigmas))
    kept_energy = sum(s * s for s in sigmas[:eff_r])
    energy_ratio = kept_energy / total_energy if total_energy > 1e-24 else 1.0

    # Reconstruct balanced factors B_out (out_dim x eff_r) and A_out (eff_r x in_dim)
    b_out_cols: list[list[float]] = []
    a_out_rows: list[list[float]] = []
    for rank_idx in range(eff_r):
        orig_idx = order[rank_idx]
        sigma = sigmas[rank_idx]
        v_col = [v_mat[r][orig_idx] for r in range(k_a)]
        if sigma > 1e-12:
            # u_c = (core @ v_col) / sigma
            u_c = [
                sum(core[r][c] * v_col[c] for c in range(k_a)) / sigma
                for r in range(k_b)
            ]
            sqrt_s = math.sqrt(sigma)
            b_vec = [
                sum(q_b[r][c] * u_c[c] for c in range(k_b)) * sqrt_s
                for r in range(out_dim)
            ]
            a_vec = [
                sum(q_a[r][c] * v_col[c] for c in range(k_a)) * sqrt_s
                for r in range(in_dim)
            ]
        else:
            b_vec = [0.0] * out_dim
            a_vec = [0.0] * in_dim
        b_out_cols.append(b_vec)
        a_out_rows.append(a_vec)

    b_out = [[b_out_cols[c][r] for c in range(eff_r)] for r in range(out_dim)]
    ok = energy_ratio >= min_energy_ratio
    errors: list[str] = []
    if not ok:
        errors.append(
            f"SVD truncation to rank={eff_r} retained only {energy_ratio:.4%} Frobenius energy "
            f"(< required {min_energy_ratio:.2%}). Increase max_rank or keep exact block concatenation."
        )

    return {
        "strategy": "adapter_concat_svd",
        "mode": "svd_truncated",
        "ok": ok,
        "base_mutated": False,
        "input_total_rank": total_rank,
        "output_rank": eff_r,
        "scaling": 1.0,
        "energy_ratio": energy_ratio,
        "min_energy_ratio": min_energy_ratio,
        "singular_values": sigmas,
        "a": a_out_rows,
        "b": b_out,
        "errors": errors,
    }


try:
    import torch as _torch

    _HAS_TORCH = True
except ImportError:
    _torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


if _HAS_TORCH:

    def consolidate_adapters_concat_svd_torch(
        adapters: Sequence[Mapping[str, Any]],
        *,
        max_rank: int | None = None,
        min_energy_ratio: float = 0.99,
    ) -> dict[str, Any]:
        """FP32 GPU/CPU PyTorch adapter concat [A1;A2] / [s1*B1,s2*B2] + bounded QR-SVD."""
        if not adapters:
            raise ValueError("adapters must be non-empty")
        a_parts = []
        b_parts = []
        for ad in adapters:
            a_t = ad["a"].detach().float()
            b_t = ad["b"].detach().float() * float(ad.get("scaling", 1.0))
            a_parts.append(a_t)
            b_parts.append(b_t)
        a_cat = _torch.cat(a_parts, dim=0)
        b_cat = _torch.cat(b_parts, dim=1)
        total_rank = int(a_cat.shape[0])

        if max_rank is None or total_rank <= max_rank:
            return {
                "strategy": "adapter_concat_svd",
                "mode": "exact_concat",
                "ok": True,
                "base_mutated": False,
                "input_total_rank": total_rank,
                "output_rank": total_rank,
                "scaling": 1.0,
                "energy_ratio": 1.0,
                "min_energy_ratio": min_energy_ratio,
                "a": a_cat,
                "b": b_cat,
                "errors": [],
            }

        q_b, r_b = _torch.linalg.qr(b_cat, mode="reduced")
        q_a, r_a = _torch.linalg.qr(a_cat.t(), mode="reduced")
        core = r_b @ r_a.t()
        u_c, s_vals, vh_c = _torch.linalg.svd(core, full_matrices=False)
        eff_r = min(int(max_rank), int(s_vals.numel()))
        total_energy = float((s_vals ** 2).sum().item())
        kept_energy = float((s_vals[:eff_r] ** 2).sum().item())
        energy_ratio = kept_energy / total_energy if total_energy > 1e-24 else 1.0
        sqrt_s = _torch.sqrt(s_vals[:eff_r].clamp(min=0.0))
        b_out = (q_b @ u_c[:, :eff_r]) * sqrt_s.unsqueeze(0)
        a_out = sqrt_s.unsqueeze(1) * (vh_c[:eff_r, :] @ q_a.t())
        ok = energy_ratio >= min_energy_ratio
        errors = [] if ok else [
            f"SVD truncation to rank={eff_r} retained {energy_ratio:.4%} < {min_energy_ratio:.2%}"
        ]
        return {
            "strategy": "adapter_concat_svd",
            "mode": "svd_truncated",
            "ok": ok,
            "base_mutated": False,
            "input_total_rank": total_rank,
            "output_rank": eff_r,
            "scaling": 1.0,
            "energy_ratio": energy_ratio,
            "min_energy_ratio": min_energy_ratio,
            "singular_values": [float(x) for x in s_vals.tolist()],
            "a": a_out,
            "b": b_out,
            "errors": errors,
        }


# ---------------------------------------------------------------------------
# Strategy 4: Guarded Full Dequant -> FP32 Merge -> Re-Quantize (+ QAD)
# ---------------------------------------------------------------------------


def evaluate_merge_drift_gate(
    metrics: Mapping[str, float],
    *,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Verify post-merge / post-QAD golden-probe drift thresholds before release."""
    limits = dict(DEFAULT_DRIFT_THRESHOLDS)
    if thresholds:
        limits.update({k: float(v) for k, v in thresholds.items()})

    failures: list[str] = []
    kl = float(metrics.get("logit_kl_nats", math.inf))
    if kl >= limits["max_logit_kl_nats"]:
        failures.append(f"logit_kl_nats={kl:.4f} >= {limits['max_logit_kl_nats']}")

    router_agree = float(metrics.get("router_top10_agreement", 0.0))
    if router_agree < limits["min_router_top10_agreement"]:
        failures.append(
            f"router_top10_agreement={router_agree:.4f} < {limits['min_router_top10_agreement']}"
        )

    scale_flip = float(metrics.get("scale_flip_rate", 1.0))
    if scale_flip >= limits["max_scale_flip_rate"]:
        failures.append(
            f"scale_flip_rate={scale_flip:.4f} >= {limits['max_scale_flip_rate']}"
        )

    acc_drop = float(metrics.get("accuracy_drop_pp", math.inf))
    if acc_drop >= limits["max_accuracy_drop_pp"]:
        failures.append(
            f"accuracy_drop_pp={acc_drop:.4f} >= {limits['max_accuracy_drop_pp']}"
        )

    leak_cnt = float(metrics.get("nothink_leak_count", 0.0))
    if leak_cnt > limits["max_nothink_leak_count"]:
        failures.append(
            f"nothink_leak_count={leak_cnt:.0f} > {limits['max_nothink_leak_count']:.0f}"
        )

    return {
        "ok": len(failures) == 0,
        "thresholds": limits,
        "metrics": dict(metrics),
        "failures": failures,
    }


def plan_dequant_merge_requant_guarded(
    lora_targets: Sequence[str],
    quant_manifest: Mapping[str, Any] | None = None,
    *,
    profile_id: str,
    allow_destructive_4bit_requant: bool = False,
    with_qad: bool = False,
    bf16_master_path: str | None = None,
) -> dict[str, Any]:
    """Hard-block naive 4-bit merge+requant unless explicit override+QAD or BF16-master+QAD."""
    prof = resolve_quant_lora_profile(profile_id)
    classifications = {
        mod: classify_base_tensor_precision(mod, quant_manifest, profile_id=prof.family_id)
        for mod in lora_targets
    }
    four_bit_targets = [m for m, p in classifications.items() if p in FOUR_BIT_PRECISIONS]
    forbidden_targets = [m for m in lora_targets if is_forbidden_merge_module(m)]

    errors: list[str] = []
    warnings: list[str] = []
    merge_path = "bf16_master_single_pass_qad"

    if forbidden_targets:
        errors.append(
            f"BLOCKED: forbidden router/PLE/MTP targets included: {forbidden_targets[:5]}."
        )

    if four_bit_targets:
        if bf16_master_path and prof.has_official_bf16_master:
            if not with_qad:
                errors.append(
                    "BLOCKED: Merging into BF16 master and re-quantizing to 4-bit requires --with-qad "
                    "(ModelOpt Quantization-Aware Distillation, arXiv:2601.20088) or 1-epoch QAT recovery."
                )
            else:
                merge_path = "bf16_master_single_pass_qad"
                warnings.append(
                    f"Single-pass BF16 master merge ({bf16_master_path}) -> ModelOpt {prof.routed_expert_format.upper()} + QAD."
                )
        else:
            merge_path = "destructive_4bit_dequant_merge_qad"
            if not (allow_destructive_4bit_requant and with_qad):
                missing_flags: list[str] = []
                if not allow_destructive_4bit_requant:
                    missing_flags.append("--allow-destructive-4bit-requant")
                if not with_qad:
                    missing_flags.append("--with-qad")
                errors.append(
                    f"HARD-BLOCKED: {len(four_bit_targets)} LoRA target(s) hit 4-bit {prof.routed_expert_format.upper()} "
                    f"routed experts without an official BF16 master path. Direct W_4bit + BA -> 4-bit causes "
                    f"sub-grid dead-zone loss, E8M0/E4M3 block-scale cliff, and Top-10/512 routing drift. "
                    f"Prefer zero_merge_adapter_only, selective_non_expert_merge, or adapter_concat_svd; "
                    f"to override, pass BOTH: {' '.join(missing_flags)}."
                )
            else:
                warnings.append(
                    "OVERRIDE ACTIVE: Dequant -> FP32 merge -> QAD distillation from pre-merge LoRA teacher. "
                    "Must pass drift gate (KL < 0.02, router Top-10 >= 97%, scale-flip < 1%, acc drop < 0.3 pp)."
                )
    else:
        merge_path = "no_4bit_targets_use_selective_merge"
        warnings.append(
            "Zero 4-bit targets detected; prefer strategy='selective_non_expert_merge' instead of full requant."
        )

    policy = MERGE_UPDATE_POLICIES["dequant_merge_requant_guarded"]
    return {
        "strategy": "dequant_merge_requant_guarded",
        "ok": len(errors) == 0,
        "dry_run": True,
        "model_family": prof.family_id,
        "has_official_bf16_master": prof.has_official_bf16_master,
        "bf16_master_path": bf16_master_path,
        "merge_path": merge_path,
        "four_bit_target_count": len(four_bit_targets),
        "four_bit_targets": four_bit_targets,
        "drift_gate_thresholds": {
            "max_logit_kl_nats": policy.max_logit_kl_nats,
            "min_router_top10_agreement": policy.min_router_top10_agreement,
            "max_scale_flip_rate": policy.max_scale_flip_rate,
            "max_accuracy_drop_pp": policy.max_accuracy_drop_pp,
            "max_nothink_leak_count": policy.max_nothink_leak_count,
        },
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Dry-Run-by-Default CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantized-base LoRA merge & iterative update policy preflight (Dry-Run by default)."
    )
    parser.add_argument(
        "--strategy",
        default="zero_merge_adapter_only",
        choices=tuple(MERGE_UPDATE_POLICIES.keys()),
    )
    parser.add_argument("--model-family", default="mistral5_nano")
    parser.add_argument("--stage", default="rl_split")
    parser.add_argument("--quant-manifest", type=Path, default=None)
    parser.add_argument("--targets", nargs="*", default=[])
    parser.add_argument("--init-lora-adapter", default=None)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--bf16-master-path", default=None)
    parser.add_argument("--allow-destructive-4bit-requant", action="store_true")
    parser.add_argument("--with-qad", action="store_true")
    parser.add_argument("--print-json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = load_quant_manifest(args.quant_manifest) if args.quant_manifest else None

    if args.strategy == "zero_merge_adapter_only":
        res = plan_zero_merge_continuation(
            profile_id=args.model_family,
            stage=args.stage,
            init_lora_adapter=args.init_lora_adapter,
            lora_rank=args.lora_rank,
        )
    elif args.strategy == "selective_non_expert_merge":
        res = plan_selective_non_expert_merge(
            args.targets,
            manifest,
            profile_id=args.model_family,
        )
    elif args.strategy == "adapter_concat_svd":
        res = {
            "strategy": "adapter_concat_svd",
            "ok": True,
            "dry_run": True,
            "model_family": resolve_quant_lora_profile(args.model_family).family_id,
            "base_mutated": False,
            "notes": "Use consolidate_adapters_concat_svd_py() to fuse adapter A/B matrices in FP32 without touching 4-bit weights.",
            "errors": [],
        }
    else:
        res = plan_dequant_merge_requant_guarded(
            args.targets,
            manifest,
            profile_id=args.model_family,
            allow_destructive_4bit_requant=args.allow_destructive_4bit_requant,
            with_qad=args.with_qad,
            bf16_master_path=args.bf16_master_path,
        )

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
