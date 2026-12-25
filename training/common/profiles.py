#!/usr/bin/env python3
"""Single source of truth for B300 (4x / 8x) Megatron topologies, LoRA presets, and guardrails.

Supports:
  1. qwen35_27b       (Qwen3.5-27B Dense: 64L = 48 GDN + 16 Full-Attn, KV=4)
  2. qwen4_35b_a3b    (Qwen4-35B-A3B MoE+PLE: 40L = 30 GDN + 10 QSA, 256E Top-8 + Shared, 20.5B PLE, KV=2)
  3. qwen38_flash_next (Qwen3.8-Flash-Next MoE+PLE: 48L = 36 GDN + 12 QSA, 512E Top-10 + Shared, 51B PLE, KV=2)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TopologyProfile:
    gpus: int
    tp: int
    pp: int
    ep: int
    etp: int
    cp: int
    sequence_parallel: bool
    micro_batch_size: int
    global_batch_size: int
    recompute_granularity: str
    recompute_method: str | None
    recompute_num_layers: int | None
    moe_permute_fusion: bool
    moe_grouped_gemm: bool
    moe_shared_expert_overlap: bool
    decoder_first_pipeline_num_layers: int | None
    ple_cpu_offload: bool
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LoraMountPreset:
    preset_id: str
    stage: str  # "cpt" | "post"
    summary: str
    target_modules: tuple[str, ...]
    target_regex: str | None
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    freeze_vit: bool
    freeze_aligner: bool
    freeze_llm: bool
    lr: float
    min_lr: float
    rl_lr: float | None = None
    aligner_lr: float | None = None
    vit_lr: float | None = None
    router_aux_loss_coeff: float | None = None
    includes_router: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelProfile:
    family_id: str
    display_name: str
    default_hf_id: str
    arch_kind: str  # "dense" | "moe_ple"
    num_layers: int
    gdn_layers: int
    attn_layers: int
    attn_kind: str
    hidden_size: int
    num_kv_heads: int
    num_experts: int
    top_k_experts: int
    has_shared_expert: bool
    has_hyper_connections: bool
    ple_params_b: float
    mtp_params_b: float
    bf16_weight_gib: float
    default_storage_tier: str
    min_free_disk_gb: float
    requires_hf_safetensors_dump: bool
    ple_gate_modules: tuple[str, ...]
    topologies: dict[int, TopologyProfile]
    cpt_lora_presets: dict[str, LoraMountPreset]
    default_cpt_lora_preset: str
    post_lora_presets: dict[str, LoraMountPreset]
    default_post_lora_preset: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "display_name": self.display_name,
            "default_hf_id": self.default_hf_id,
            "arch_kind": self.arch_kind,
            "num_layers": self.num_layers,
            "gdn_layers": self.gdn_layers,
            "attn_layers": self.attn_layers,
            "attn_kind": self.attn_kind,
            "hidden_size": self.hidden_size,
            "num_kv_heads": self.num_kv_heads,
            "num_experts": self.num_experts,
            "top_k_experts": self.top_k_experts,
            "has_shared_expert": self.has_shared_expert,
            "has_hyper_connections": self.has_hyper_connections,
            "ple_params_b": self.ple_params_b,
            "mtp_params_b": self.mtp_params_b,
            "bf16_weight_gib": self.bf16_weight_gib,
            "default_storage_tier": self.default_storage_tier,
            "min_free_disk_gb": self.min_free_disk_gb,
            "requires_hf_safetensors_dump": self.requires_hf_safetensors_dump,
            "ple_gate_modules": list(self.ple_gate_modules),
            "topologies": {str(k): v.to_dict() for k, v in self.topologies.items()},
            "default_cpt_lora_preset": self.default_cpt_lora_preset,
            "cpt_lora_presets": {k: v.to_dict() for k, v in self.cpt_lora_presets.items()},
            "default_post_lora_preset": self.default_post_lora_preset,
            "post_lora_presets": {k: v.to_dict() for k, v in self.post_lora_presets.items()},
        }


_SHARED_AND_ATTN_REGEX = (
    r"^.*(?:shared_experts?\.(?:linear_fc1|linear_fc2)"
    r"|(?:self_attention|linear_attn)\.(?:in_proj(?:_qkv|_z)?|out_proj|linear_qkv|linear_proj))$"
)
_DEEP_FFN_27B_REGEX = r"^.*decoder\.layers\.(1[6-9]|[2-5][0-9]|6[0-3])\.mlp\.(linear_fc1|linear_fc2)$"


MODEL_PROFILES: dict[str, ModelProfile] = {
    "qwen35_27b": ModelProfile(
        family_id="qwen35_27b",
        display_name="Qwen3.5-27B Dense",
        default_hf_id="Qwen/Qwen3.5-27B",
        arch_kind="dense",
        num_layers=64,
        gdn_layers=48,
        attn_layers=16,
        attn_kind="Gated Full Attention",
        hidden_size=5120,
        num_kv_heads=4,
        num_experts=0,
        top_k_experts=0,
        has_shared_expert=False,
        has_hyper_connections=False,
        ple_params_b=0.0,
        mtp_params_b=0.0,
        bf16_weight_gib=54.0,
        default_storage_tier="notebook",
        min_free_disk_gb=250.0,
        requires_hf_safetensors_dump=False,
        ple_gate_modules=(),
        topologies={
            4: TopologyProfile(
                gpus=4, tp=2, pp=1, ep=1, etp=1, cp=1,
                sequence_parallel=True, micro_batch_size=2, global_batch_size=16,
                recompute_granularity="selective", recompute_method=None, recompute_num_layers=None,
                moe_permute_fusion=False, moe_grouped_gemm=False, moe_shared_expert_overlap=False,
                decoder_first_pipeline_num_layers=None, ple_cpu_offload=False,
                notes="4xB300: TP=2/DP=2 (num_kv_heads=4 divisible by TP=2).",
            ),
            8: TopologyProfile(
                gpus=8, tp=2, pp=1, ep=1, etp=1, cp=1,
                sequence_parallel=True, micro_batch_size=2, global_batch_size=16,
                recompute_granularity="selective", recompute_method=None, recompute_num_layers=None,
                moe_permute_fusion=False, moe_grouped_gemm=False, moe_shared_expert_overlap=False,
                decoder_first_pipeline_num_layers=None, ple_cpu_offload=False,
                notes="8xB300: TP=2/DP=4 (TP=4 also valid; TP=8 forbidden by num_kv_heads=4).",
            ),
        },
        default_cpt_lora_preset="knowledge_default",
        cpt_lora_presets={
            "knowledge_default": LoraMountPreset(
                preset_id="knowledge_default", stage="cpt",
                summary="All-linear (48 GDN + 16 FullAttn + 64 Dense FFN) + Aligner",
                target_modules=("all-linear",), target_regex=None,
                lora_rank=64, lora_alpha=128, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=3e-5, min_lr=3e-6, aligner_lr=5e-6,
                notes="High-rank full linear LoRA for dense factual & visual-entity knowledge injection.",
            ),
            "ffn_memory_focus": LoraMountPreset(
                preset_id="ffn_memory_focus", stage="cpt",
                summary="Dense FFN (linear_fc1/2) + Aligner only; freezes GDN/Attn circuits",
                target_modules=("linear_fc1", "linear_fc2"), target_regex=None,
                lora_rank=64, lora_alpha=128, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=4e-5, min_lr=4e-6, aligner_lr=5e-6,
                notes="Minimizes attention/GDN drift while injecting factual knowledge into FFN.",
            ),
            "deep_ffn_regex": LoraMountPreset(
                preset_id="deep_ffn_regex", stage="cpt",
                summary="Mid-to-deep layers (L16-L63) FFN regex + Aligner",
                target_modules=(), target_regex=_DEEP_FFN_27B_REGEX,
                lora_rank=64, lora_alpha=128, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=4e-5, min_lr=4e-6, aligner_lr=5e-6,
                notes="Surgical deep-layer FFN injection; verify module names with tools/inspect_lora_targets.py.",
            ),
            "multimodal_deep": LoraMountPreset(
                preset_id="multimodal_deep", stage="cpt",
                summary="ViT + Aligner + all-linear LLM joint knowledge injection",
                target_modules=("all-linear",), target_regex=None,
                lora_rank=64, lora_alpha=128, lora_dropout=0.05,
                freeze_vit=False, freeze_aligner=False, freeze_llm=False,
                lr=3e-5, min_lr=3e-6, aligner_lr=1e-5, vit_lr=5e-6,
            ),
        },
        default_post_lora_preset="post_default",
        post_lora_presets={
            "post_default": LoraMountPreset(
                preset_id="post_default", stage="post",
                summary="All-linear post-training LoRA (freeze ViT & Aligner)",
                target_modules=("all-linear",), target_regex=None,
                lora_rank=32, lora_alpha=64, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=True, freeze_llm=False,
                lr=1e-5, min_lr=1e-6, rl_lr=3e-6,
            ),
            "post_multimodal": LoraMountPreset(
                preset_id="post_multimodal", stage="post",
                summary="All-linear + Aligner post-training LoRA",
                target_modules=("all-linear",), target_regex=None,
                lora_rank=32, lora_alpha=64, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=1e-5, min_lr=1e-6, rl_lr=3e-6, aligner_lr=3e-6,
            ),
        },
    ),
    "qwen4_35b_a3b": ModelProfile(
        family_id="qwen4_35b_a3b",
        display_name="Qwen4-35B-A3B (MoE + 20.5B PLE + 4-Stream HC)",
        default_hf_id="Qwen/Qwen4-35B-A3B",
        arch_kind="moe_ple",
        num_layers=40,
        gdn_layers=30,
        attn_layers=10,
        attn_kind="QSA (Qwen Sparse Attention)",
        hidden_size=2048,
        num_kv_heads=2,
        num_experts=256,
        top_k_experts=8,
        has_shared_expert=True,
        has_hyper_connections=True,
        ple_params_b=20.5,
        mtp_params_b=2.0,
        bf16_weight_gib=110.0,
        default_storage_tier="notebook",
        min_free_disk_gb=350.0,
        requires_hf_safetensors_dump=False,
        ple_gate_modules=("ple_gate", "ple_proj"),
        topologies={
            4: TopologyProfile(
                gpus=4, tp=1, pp=1, ep=4, etp=1, cp=1,
                sequence_parallel=False, micro_batch_size=1, global_batch_size=16,
                recompute_granularity="selective", recompute_method=None, recompute_num_layers=None,
                moe_permute_fusion=True, moe_grouped_gemm=True, moe_shared_expert_overlap=True,
                decoder_first_pipeline_num_layers=None, ple_cpu_offload=True,
                notes="4xB300: TP=1/EP=4 (64 experts/GPU), PLE offloaded to host RAM.",
            ),
            8: TopologyProfile(
                gpus=8, tp=1, pp=1, ep=8, etp=1, cp=1,
                sequence_parallel=False, micro_batch_size=2, global_batch_size=16,
                recompute_granularity="selective", recompute_method=None, recompute_num_layers=None,
                moe_permute_fusion=True, moe_grouped_gemm=True, moe_shared_expert_overlap=True,
                decoder_first_pipeline_num_layers=None, ple_cpu_offload=False,
                notes="8xB300: TP=1/EP=8 (32 experts/GPU); 38 GiB PLE GPU-resident by default (override --ple-cpu-offload 1 if needed).",
            ),
        },
        default_cpt_lora_preset="knowledge_default",
        cpt_lora_presets={
            "knowledge_default": LoraMountPreset(
                preset_id="knowledge_default", stage="cpt",
                summary="All-linear (GDN + QSA + Shared & 256 Routed Experts) + Aligner; Router/PLE frozen",
                target_modules=("all-linear",), target_regex=None,
                lora_rank=16, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=5e-5, min_lr=5e-6, aligner_lr=1e-5,
                router_aux_loss_coeff=0.001, includes_router=False,
                notes="Calibrated rank=16 prevents sparse-expert overfitting while keeping Router/PLE/HC stable.",
            ),
            "shared_and_attn": LoraMountPreset(
                preset_id="shared_and_attn", stage="cpt",
                summary="Dense Shared Expert + GDN/QSA regex + Aligner (zero sparse-expert drift)",
                target_modules=(), target_regex=_SHARED_AND_ATTN_REGEX,
                lora_rank=32, lora_alpha=64, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=6e-5, min_lr=6e-6, aligner_lr=1e-5,
                includes_router=False,
                notes="Adapts always-active shared expert + attention/GDN only; smallest adapter footprint.",
            ),
            "attn_gdn_only": LoraMountPreset(
                preset_id="attn_gdn_only", stage="cpt",
                summary="GDN/QSA projections (in_proj/out_proj/linear_proj/linear_qkv) + Aligner",
                target_modules=("in_proj", "out_proj", "linear_proj", "linear_qkv"), target_regex=None,
                lora_rank=32, lora_alpha=64, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=8e-5, min_lr=8e-6, aligner_lr=1e-5,
                includes_router=False,
            ),
            "with_router_rebalance": LoraMountPreset(
                preset_id="with_router_rebalance", stage="cpt",
                summary="All-linear + all-router with lowered LR and strong aux load-balance loss",
                target_modules=("all-linear", "all-router"), target_regex=None,
                lora_rank=16, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=3e-5, min_lr=3e-6, aligner_lr=5e-6,
                router_aux_loss_coeff=0.01, includes_router=True,
                notes="Use only for heavy novel-entity/domain shifts; monitor layer-0 MoE load balance.",
            ),
            "multimodal_deep": LoraMountPreset(
                preset_id="multimodal_deep", stage="cpt",
                summary="ViT + Aligner + all-linear MoE joint knowledge injection",
                target_modules=("all-linear",), target_regex=None,
                lora_rank=16, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=False, freeze_aligner=False, freeze_llm=False,
                lr=5e-5, min_lr=5e-6, aligner_lr=1e-5, vit_lr=5e-6,
                router_aux_loss_coeff=0.001, includes_router=False,
            ),
        },
        default_post_lora_preset="post_default",
        post_lora_presets={
            "post_default": LoraMountPreset(
                preset_id="post_default", stage="post",
                summary="All-linear post-training LoRA (r=8/a=32, freeze ViT/Aligner/Router)",
                target_modules=("all-linear",), target_regex=None,
                lora_rank=8, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=True, freeze_llm=False,
                lr=2e-5, min_lr=2e-6, rl_lr=5e-6,
                router_aux_loss_coeff=0.001, includes_router=False,
            ),
            "post_shared_attn": LoraMountPreset(
                preset_id="post_shared_attn", stage="post",
                summary="Shared Expert + GDN/QSA only (ultra-stable MoE GSPO/CHORD preset)",
                target_modules=(), target_regex=_SHARED_AND_ATTN_REGEX,
                lora_rank=16, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=True, freeze_llm=False,
                lr=3e-5, min_lr=3e-6, rl_lr=6e-6,
                includes_router=False,
            ),
        },
    ),
    "qwen38_flash_next": ModelProfile(
        family_id="qwen38_flash_next",
        display_name="Qwen3.8-Flash-Next (180B/6B MoE + 51B PLE)",
        default_hf_id="Qwen/Qwen3.8-Flash-Next",
        arch_kind="moe_ple",
        num_layers=48,
        gdn_layers=36,
        attn_layers=12,
        attn_kind="QSA (Qwen Sparse Attention)",
        hidden_size=2560,
        num_kv_heads=2,
        num_experts=512,
        top_k_experts=10,
        has_shared_expert=True,
        has_hyper_connections=True,
        ple_params_b=51.0,
        mtp_params_b=4.0,
        bf16_weight_gib=335.0,
        default_storage_tier="share1",
        min_free_disk_gb=900.0,
        requires_hf_safetensors_dump=True,
        ple_gate_modules=("ple_gate", "ple_proj"),
        topologies={
            4: TopologyProfile(
                gpus=4, tp=1, pp=1, ep=4, etp=1, cp=1,
                sequence_parallel=False, micro_batch_size=1, global_batch_size=8,
                recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1,
                moe_permute_fusion=True, moe_grouped_gemm=True, moe_shared_expert_overlap=True,
                decoder_first_pipeline_num_layers=None, ple_cpu_offload=True,
                notes="4xB300: TP=1/EP=4/PP=1 (128 experts/GPU), mandatory PLE CPU offload.",
            ),
            8: TopologyProfile(
                gpus=8, tp=2, pp=2, ep=4, etp=1, cp=1,
                sequence_parallel=True, micro_batch_size=1, global_batch_size=16,
                recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1,
                moe_permute_fusion=True, moe_grouped_gemm=True, moe_shared_expert_overlap=True,
                decoder_first_pipeline_num_layers=12, ple_cpu_offload=True,
                notes="8xB300: TP=2/EP=4/PP=2 + decoder_first_pipeline_num_layers=12 + PLE CPU offload.",
            ),
        },
        default_cpt_lora_preset="knowledge_default",
        cpt_lora_presets={
            "knowledge_default": LoraMountPreset(
                preset_id="knowledge_default", stage="cpt",
                summary="Low-rank all-linear (r=8/a=32) + Aligner; Router & 51B PLE frozen",
                target_modules=("all-linear",), target_regex=None,
                lora_rank=8, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=6e-5, min_lr=6e-6, aligner_lr=1e-5,
                router_aux_loss_coeff=0.001, includes_router=False,
                notes="r=8, alpha=32 prevents adapter HBM/overfit blowup across 512 experts x 48 layers.",
            ),
            "shared_and_attn": LoraMountPreset(
                preset_id="shared_and_attn", stage="cpt",
                summary="Dense Shared Expert + GDN/QSA regex + Aligner (best 4xB300 throughput)",
                target_modules=(), target_regex=_SHARED_AND_ATTN_REGEX,
                lora_rank=32, lora_alpha=64, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=8e-5, min_lr=8e-6, aligner_lr=1e-5,
                includes_router=False,
            ),
            "attn_gdn_only": LoraMountPreset(
                preset_id="attn_gdn_only", stage="cpt",
                summary="GDN/QSA projections (in_proj/out_proj/linear_proj/linear_qkv) + Aligner",
                target_modules=("in_proj", "out_proj", "linear_proj", "linear_qkv"), target_regex=None,
                lora_rank=16, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=8e-5, min_lr=8e-6, aligner_lr=1e-5,
                includes_router=False,
            ),
            "multimodal_deep": LoraMountPreset(
                preset_id="multimodal_deep", stage="cpt",
                summary="ViT + Aligner + all-linear MoE joint knowledge injection",
                target_modules=("all-linear",), target_regex=None,
                lora_rank=8, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=False, freeze_aligner=False, freeze_llm=False,
                lr=5e-5, min_lr=5e-6, aligner_lr=1e-5, vit_lr=5e-6,
                router_aux_loss_coeff=0.001, includes_router=False,
            ),
        },
        default_post_lora_preset="post_default",
        post_lora_presets={
            "post_default": LoraMountPreset(
                preset_id="post_default", stage="post",
                summary="GDN/QSA projections (r=8/a=32, freeze ViT/Aligner/Router)",
                target_modules=("in_proj", "out_proj", "linear_proj", "linear_qkv"), target_regex=None,
                lora_rank=8, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=True, freeze_llm=False,
                lr=2e-5, min_lr=2e-6, rl_lr=5e-6,
                includes_router=False,
            ),
            "post_all_linear": LoraMountPreset(
                preset_id="post_all_linear", stage="post",
                summary="All-linear post-training LoRA (r=8/a=32)",
                target_modules=("all-linear",), target_regex=None,
                lora_rank=8, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=True, freeze_llm=False,
                lr=1.5e-5, min_lr=1.5e-6, rl_lr=4e-6,
                router_aux_loss_coeff=0.001, includes_router=False,
            ),
            "post_sft_multimodal": LoraMountPreset(
                preset_id="post_sft_multimodal", stage="post",
                summary="All-linear + Aligner post-training LoRA for Stage 2 in-distribution multi-image SFT (r=8/a=32)",
                target_modules=("all-linear",), target_regex=None,
                lora_rank=8, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=False, freeze_llm=False,
                lr=1.5e-5, min_lr=1.5e-6, rl_lr=4e-6, aligner_lr=3e-6,
                router_aux_loss_coeff=0.001, includes_router=False,
            ),
            "post_callback": LoraMountPreset(
                preset_id="post_callback", stage="post",
                summary="Stage 3 general callback LoRA: GDN/QSA only, low LR, freezes ViT/Aligner/Router/Sparse Experts",
                target_modules=("in_proj", "out_proj", "linear_proj", "linear_qkv"), target_regex=None,
                lora_rank=8, lora_alpha=32, lora_dropout=0.05,
                freeze_vit=True, freeze_aligner=True, freeze_llm=False,
                lr=5e-6, min_lr=5e-7, rl_lr=3e-6,
                includes_router=False,
            ),
        },
    ),
}

_ALIASES: dict[str, str] = {
    "qwen35_27b": "qwen35_27b",
    "qwen3.5-27b": "qwen35_27b",
    "qwen3_5_27b": "qwen35_27b",
    "27b": "qwen35_27b",
    "qwen4_35b_a3b": "qwen4_35b_a3b",
    "qwen4-35b-a3b": "qwen4_35b_a3b",
    "35b_a3b": "qwen4_35b_a3b",
    "35b": "qwen4_35b_a3b",
    "qwen4": "qwen4_35b_a3b",
    "qwen38_flash_next": "qwen38_flash_next",
    "qwen3.8-flash-next": "qwen38_flash_next",
    "qwen3_8_flash_next": "qwen38_flash_next",
    "flash_next": "qwen38_flash_next",
}


def resolve_model_profile(family: str) -> ModelProfile:
    key = str(family or "").strip().lower()
    canonical = _ALIASES.get(key)
    if canonical and canonical in MODEL_PROFILES:
        return MODEL_PROFILES[canonical]
    raise ValueError(f"Unsupported model_family={family!r}; expected one of {sorted(MODEL_PROFILES)}")


def validate_topology_and_lora(
    profile: ModelProfile,
    *,
    gpus: int,
    tp: int,
    pp: int,
    ep: int,
    etp: int,
    cp: int,
    sequence_parallel: bool,
    decoder_first_pipeline_num_layers: int | None,
    ple_cpu_offload: bool,
    target_modules: tuple[str, ...],
    target_regex: str | None,
    optimizer: str = "adam",
    includes_router: bool = False,
    tune_ple_gate: bool = False,
    vllm_mode: str | None = None,
) -> list[str]:
    """Validates parallel topology, LoRA target mutual exclusion, optimizer & vLLM constraints.

    Returns a list of non-fatal warning strings; raises ValueError on hard violations.
    """
    warnings: list[str] = []
    if gpus not in (4, 8):
        raise ValueError(f"gpus must be 4 or 8 on B300, got {gpus}")
    if tp < 1 or pp < 1 or ep < 1 or etp < 1 or cp < 1:
        raise ValueError("Parallel sizes (tp/pp/ep/etp/cp) must all be >= 1")
    if gpus % (tp * pp * cp) != 0:
        raise ValueError(f"gpus={gpus} must be divisible by tp*pp*cp ({tp}*{pp}*{cp}={tp * pp * cp})")
    if (gpus // pp) % (ep * etp) != 0:
        raise ValueError(f"gpus//pp={gpus // pp} must be divisible by ep*etp ({ep}*{etp}={ep * etp})")
    if profile.num_kv_heads % tp != 0:
        raise ValueError(
            f"{profile.family_id} has num_kv_heads={profile.num_kv_heads}, which is not divisible by tp={tp}"
        )
    if profile.num_experts == 0 and ep != 1:
        raise ValueError(f"{profile.family_id} is dense (num_experts=0); ep must be 1, got {ep}")
    if profile.num_experts > 0 and profile.num_experts % ep != 0:
        raise ValueError(
            f"{profile.family_id} has num_experts={profile.num_experts}, not divisible by ep={ep}"
        )
    if sequence_parallel and tp == 1:
        raise ValueError("sequence_parallel=true requires tp > 1 (cannot enable sequence_parallel with tp=1)")
    if decoder_first_pipeline_num_layers is not None and pp == 1:
        raise ValueError("decoder_first_pipeline_num_layers requires pp > 1")
    if profile.family_id == "qwen38_flash_next" and gpus == 4 and not ple_cpu_offload:
        raise ValueError(
            "qwen38_flash_next on 4xB300 requires ple_cpu_offload=True (51B PLE ~95 GiB cannot safely reside on 4 GPUs)."
        )
    if target_modules and target_regex:
        raise ValueError("target_modules and target_regex are mutually exclusive; specify only one.")
    if not target_modules and not target_regex:
        raise ValueError("Either target_modules or target_regex must be non-empty.")
    if optimizer not in ("adam", "dist_muon"):
        raise ValueError(f"Unsupported optimizer={optimizer!r}; expected 'adam' or 'dist_muon'")
    if optimizer == "dist_muon" and includes_router:
        warnings.append(
            "dist_muon combined with all-router: verify in startup logs that MoE router weights fall back to AdamW."
        )
    if tune_ple_gate and profile.ple_params_b <= 0:
        raise ValueError(f"--tune-ple-gate is only valid on PLE models, not {profile.family_id}")
    if vllm_mode is not None:
        if vllm_mode not in ("colocate", "server"):
            raise ValueError(f"Unsupported vllm_mode={vllm_mode!r}; expected 'colocate' or 'server'")
        if profile.family_id == "qwen38_flash_next" and gpus == 4 and vllm_mode == "colocate":
            raise ValueError(
                "qwen38_flash_next on 4xB300 cannot run vLLM colocate (~70 GiB/GPU weights); use --vllm-mode server."
            )
    return warnings
