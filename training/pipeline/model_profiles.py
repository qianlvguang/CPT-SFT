#!/usr/bin/env python3
"""Model family profiles and migration readiness checks (`Qwen3.5-27B` -> `Qwen3.8-Flash-Next`)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelFamilyProfile:
    """Hardware, storage, and distributed topology profile for a target model family."""

    family_id: str
    display_name: str
    total_params_b: float
    active_params_b: float
    ple_params_b: float
    bf16_weight_gib: float
    data_contract: str
    cpt_supported_single_node: tuple[str, ...]
    sft_supported_single_node: tuple[str, ...]
    default_storage_tier: str
    tp: int
    ep: int
    etp: int
    pp: int
    decoder_first_pipeline_num_layers: int | None
    ple_cpu_offload: bool
    moe_permute_fusion: bool
    recompute_granularity: str
    requires_hf_safetensors_dump: bool
    min_free_disk_gb: float
    min_gpus_recommended: int
    launcher_script: str
    notes: str

    @property
    def parallel_topology(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "ep": self.ep,
            "etp": self.etp,
            "pp": self.pp,
            "decoder_first_pipeline_num_layers": self.decoder_first_pipeline_num_layers,
            "ple_cpu_offload": self.ple_cpu_offload,
            "moe_permute_fusion": self.moe_permute_fusion,
            "recompute_granularity": self.recompute_granularity,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["parallel_topology"] = self.parallel_topology
        return payload


MODEL_PROFILES: dict[str, ModelFamilyProfile] = {
    "qwen35_27b": ModelFamilyProfile(
        family_id="qwen35_27b",
        display_name="Qwen3.5-27B Dense",
        total_params_b=27.0,
        active_params_b=27.0,
        ple_params_b=0.0,
        bf16_weight_gib=54.0,
        data_contract="ms_swift_jsonl_v3",
        cpt_supported_single_node=("full", "lora"),
        sft_supported_single_node=("full", "lora"),
        default_storage_tier="notebook",
        tp=2,
        ep=1,
        etp=1,
        pp=2,
        decoder_first_pipeline_num_layers=None,
        ple_cpu_offload=False,
        moe_permute_fusion=False,
        recompute_granularity="selective",
        requires_hf_safetensors_dump=False,
        min_free_disk_gb=250.0,
        min_gpus_recommended=8,
        launcher_script="training/cpt_27b/run_cpt_27b_b300.sh",
        notes="Active Lite & Flash baseline on 8xB300 (TP2/PP2 full CPT + LoRA/full SFT).",
    ),
    "qwen38_flash_next": ModelFamilyProfile(
        family_id="qwen38_flash_next",
        display_name="Qwen3.8-Flash-Next 180B/6B MoE + 51B PLE",
        total_params_b=180.0,
        active_params_b=6.0,
        ple_params_b=51.0,
        bf16_weight_gib=335.0,
        data_contract="ms_swift_jsonl_v3",
        cpt_supported_single_node=("lora",),
        sft_supported_single_node=("lora",),
        default_storage_tier="share1",
        tp=2,
        ep=4,
        etp=1,
        pp=2,
        decoder_first_pipeline_num_layers=12,
        ple_cpu_offload=True,
        moe_permute_fusion=True,
        recompute_granularity="full",
        requires_hf_safetensors_dump=True,
        min_free_disk_gb=900.0,
        min_gpus_recommended=8,
        launcher_script="training/flash_next/run_flash_next_b300.sh",
        notes=(
            "Target Lite/Flash migration backbone (180B total / 6B active MoE + 51B PLE ~335 GiB BF16). "
            "Requires PLE_CPU_OFFLOAD=1, TP2/EP4/ETP1/PP2, full activation recompute, LoRA-only on single-node 8xB300, "
            "HF safetensors dump for checkpoint conversion, and share-1 storage tier."
        ),
    ),
}

_MODEL_ALIASES: dict[str, str] = {
    "qwen35_27b": "qwen35_27b",
    "qwen3.5-27b": "qwen35_27b",
    "qwen3_5_27b": "qwen35_27b",
    "27b": "qwen35_27b",
    "qwen38_flash_next": "qwen38_flash_next",
    "qwen3.8-flash-next": "qwen38_flash_next",
    "qwen3_8_flash_next": "qwen38_flash_next",
    "flash_next": "qwen38_flash_next",
}


def get_model_profile(model_family: str) -> ModelFamilyProfile:
    """Resolves canonical or aliased model family name into a `ModelFamilyProfile`."""
    norm = str(model_family or "").strip().lower()
    canonical = _MODEL_ALIASES.get(norm)
    if canonical and canonical in MODEL_PROFILES:
        return MODEL_PROFILES[canonical]
    raise ValueError(
        f"Unknown model_family={model_family!r}; expected one of {sorted(MODEL_PROFILES.keys())}"
    )


def check_migration_readiness(
    target_profile: str | ModelFamilyProfile,
    *,
    data_manifests: dict[str, dict[str, Any]] | None = None,
    free_disk_gb: float | None = None,
    gpu_count: int = 8,
    has_hf_dump: bool = True,
    train_mode: str = "lora",
) -> dict[str, Any]:
    """Audits whether current v3.0 data bundles and B300 environment satisfy target model requirements."""
    profile = (
        get_model_profile(target_profile)
        if isinstance(target_profile, str)
        else target_profile
    )
    blocking_reasons: list[str] = []
    warnings: list[str] = []

    manifests = data_manifests or {}
    data_contract_ok = True
    mid = manifests.get("midtrain") or manifests.get("midtrain_manifest")
    if isinstance(mid, dict):
        if int(mid.get("doc_family_overlap", 0)) != 0:
            data_contract_ok = False
            blocking_reasons.append("midtrain doc_family_overlap != 0")
        qa_audit = mid.get("qa_cpt_risk_audit") or {}
        if int(qa_audit.get("eval_family_overlap", 0)) != 0:
            data_contract_ok = False
            blocking_reasons.append("midtrain eval_family_overlap != 0")
        if int(qa_audit.get("raw_chatml_in_cpt_count", 0)) != 0:
            data_contract_ok = False
            blocking_reasons.append("midtrain raw_chatml_in_cpt_count != 0")
        if int(qa_audit.get("template_family_overlap", 0)) != 0:
            data_contract_ok = False
            blocking_reasons.append("midtrain template_family_overlap != 0")

    sft_m = manifests.get("sft") or manifests.get("unified_sft")
    if isinstance(sft_m, dict):
        if int(sft_m.get("doc_family_overlap", 0)) != 0:
            data_contract_ok = False
            blocking_reasons.append("sft doc_family_overlap != 0")
        if int(sft_m.get("template_family_overlap", 0)) != 0:
            data_contract_ok = False
            blocking_reasons.append("sft template_family_overlap != 0")

    mode_norm = str(train_mode or "lora").strip().lower()
    train_mode_supported = mode_norm in profile.cpt_supported_single_node
    if not train_mode_supported:
        blocking_reasons.append(
            f"Single-node 8xB300 does not support train_mode={mode_norm!r} for {profile.family_id}; "
            f"supported={list(profile.cpt_supported_single_node)}"
        )

    gpu_topology_ok = int(gpu_count) >= profile.min_gpus_recommended
    if not gpu_topology_ok:
        blocking_reasons.append(
            f"gpu_count={gpu_count} < min_gpus_recommended={profile.min_gpus_recommended} "
            f"for topology TP={profile.tp}/EP={profile.ep}/PP={profile.pp}"
        )

    storage_headroom_ok = True
    if free_disk_gb is not None:
        storage_headroom_ok = float(free_disk_gb) >= profile.min_free_disk_gb
        if not storage_headroom_ok:
            blocking_reasons.append(
                f"free_disk_gb={free_disk_gb:.1f} < required={profile.min_free_disk_gb:.1f} "
                f"(route weights/checkpoints to storage_tier={profile.default_storage_tier})"
            )
    elif profile.default_storage_tier == "share1":
        warnings.append(
            "Disk headroom not probed; ensure --storage-tier share1 (share-1 has ~25T free vs notebook ~746G) before Flash-Next run."
        )

    hf_dump_ok = bool(has_hf_dump) or not profile.requires_hf_safetensors_dump
    if not hf_dump_ok:
        blocking_reasons.append(
            f"{profile.family_id} requires full HF safetensors dump (not config-only dir) for Megatron bridge conversion."
        )

    checks = {
        "data_contract_compatible": data_contract_ok,
        "train_mode_supported": train_mode_supported,
        "gpu_topology_ok": gpu_topology_ok,
        "storage_headroom_ok": storage_headroom_ok,
        "hf_safetensors_dump_ok": hf_dump_ok,
    }
    return {
        "schema": "migration_readiness_v1",
        "target_family": profile.family_id,
        "display_name": profile.display_name,
        "ready": all(checks.values()),
        "checks": checks,
        "blocking_reasons": blocking_reasons,
        "warnings": warnings,
        "recommended_launcher": profile.launcher_script,
        "default_storage_tier": profile.default_storage_tier,
        "parallel_topology": profile.parallel_topology,
        "data_reuse": (
            f"100% dataset schema reuse ({profile.data_contract}): midtrain_train.jsonl & "
            f"sft_unified_train.jsonl transfer directly from qwen35_27b to {profile.family_id}."
        ),
    }
