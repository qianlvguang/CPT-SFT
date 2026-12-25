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


# ---------------------------------------------------------------------------
# Unified 4xB300 Quantized-Base LoRA & Merge/Update Single Source of Truth
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MergeUpdatePolicy:
    policy_id: str
    display_name: str
    summary: str
    allows_4bit_expert_merge: bool
    requires_qad_or_qat: bool
    requires_bf16_master: bool
    recommended_stages: tuple[str, ...]
    max_logit_kl_nats: float = 0.02
    min_router_top10_agreement: float = 0.97
    max_scale_flip_rate: float = 0.01
    max_accuracy_drop_pp: float = 0.30
    max_nothink_leak_count: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuantLoRATopology:
    stage: str  # "sft" | "rl_split" | "serving_dp4_tp1" | "serving_tp2"
    gpus: int
    backend: str
    strategy: str
    actor_gpus: tuple[int, ...]
    rollout_gpus: tuple[int, ...]
    tp: int
    ep: int
    pp: int
    ple_cpu_offload: bool
    estimated_base_vram_gib_per_gpu: float
    estimated_rollout_vram_gib_per_gpu: float
    transient_dequant_buffer_gib_max: float
    free_vram_headroom_gib_per_gpu: float
    zero_extra_ref_vram: bool
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuantLoRATierSpec:
    tier_id: str  # "tier1_dense_safe" | "tier2_routed_experts"
    summary: str
    target_modules: tuple[str, ...]
    exclude_modules: tuple[str, ...]
    rank: int
    alpha: int
    dropout: float
    estimated_trainable_params_m: float
    estimated_rl_sync_payload_mb: str
    vllm_lora_ready: bool
    vllm_caveats: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuantLoRAProfile:
    family_id: str
    display_name: str
    default_hf_id: str
    has_official_bf16_master: bool
    total_params_b: float
    trunk_params_b: float
    active_params_b: float
    num_layers: int
    num_experts: int
    top_k_experts: int
    has_shared_expert: bool
    ple_params_b: float
    mtp_params_b: float
    quant_layout_id: str
    routed_expert_format: str  # "mxfp4" | "nvfp4"
    routed_expert_bits_per_param: float
    dense_layer_format: str  # "mxfp8" | "fp8"
    bf16_keep_subsystems: tuple[str, ...]
    packed_gpu_weight_gib: float
    bf16_full_weight_gib: float
    mandatory_ple_cpu_offload_on_4gpu: bool
    primary_train_backend: str
    required_frozen_storage_mixin: str
    default_merge_policies: dict[str, str]
    topologies: dict[str, QuantLoRATopology]
    tiers: dict[str, QuantLoRATierSpec]

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "display_name": self.display_name,
            "default_hf_id": self.default_hf_id,
            "has_official_bf16_master": self.has_official_bf16_master,
            "total_params_b": self.total_params_b,
            "trunk_params_b": self.trunk_params_b,
            "active_params_b": self.active_params_b,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "top_k_experts": self.top_k_experts,
            "has_shared_expert": self.has_shared_expert,
            "ple_params_b": self.ple_params_b,
            "mtp_params_b": self.mtp_params_b,
            "quant_layout_id": self.quant_layout_id,
            "routed_expert_format": self.routed_expert_format,
            "routed_expert_bits_per_param": self.routed_expert_bits_per_param,
            "dense_layer_format": self.dense_layer_format,
            "bf16_keep_subsystems": list(self.bf16_keep_subsystems),
            "packed_gpu_weight_gib": self.packed_gpu_weight_gib,
            "bf16_full_weight_gib": self.bf16_full_weight_gib,
            "mandatory_ple_cpu_offload_on_4gpu": self.mandatory_ple_cpu_offload_on_4gpu,
            "primary_train_backend": self.primary_train_backend,
            "required_frozen_storage_mixin": self.required_frozen_storage_mixin,
            "default_merge_policies": dict(self.default_merge_policies),
            "topologies": {k: v.to_dict() for k, v in self.topologies.items()},
            "tiers": {k: v.to_dict() for k, v in self.tiers.items()},
        }


MERGE_UPDATE_POLICIES: dict[str, MergeUpdatePolicy] = {
    "zero_merge_adapter_only": MergeUpdatePolicy(
        policy_id="zero_merge_adapter_only",
        display_name="Zero-Merge Adapter Continuation (Immutable 4-bit Base)",
        summary="Keep 4-bit base strictly frozen forever; SFT LoRA initializes RL LoRA; vLLM hot-reloads LoRA deltas.",
        allows_4bit_expert_merge=False,
        requires_qad_or_qat=False,
        requires_bf16_master=False,
        recommended_stages=("sft", "rl_split", "prod_default"),
        notes="0% double-quant drift, 0% E8M0/E4M3 scale cliff, 0 extra Ref VRAM, 100-350 MB/step Tier-1 RL sync.",
    ),
    "selective_non_expert_merge": MergeUpdatePolicy(
        policy_id="selective_non_expert_merge",
        display_name="Selective / Hybrid Merge (BF16 & FP8/MXFP8 Non-Expert Layers Only)",
        summary="Fold Tier-1 LoRA ONLY into BF16/FP8/MXFP8 Attention, GDP/GDN, and Shared Expert; never touch 4-bit routed experts.",
        allows_4bit_expert_merge=False,
        requires_qad_or_qat=False,
        requires_bf16_master=False,
        recommended_stages=("multi_iter_cpt_to_sft", "prod_zero_overhead"),
        notes="Eliminates vLLM LoRA serving overhead while leaving 85-97% 4-bit routed expert mass bit-identical.",
    ),
    "adapter_concat_svd": MergeUpdatePolicy(
        policy_id="adapter_concat_svd",
        display_name="Multi-Stage Adapter Stacking + FP32 Exact Concat / Bounded SVD",
        summary="Consolidate CPT+SFT+RL adapters purely in FP32 via bit-exact [A1;A2]/[s1*B1,s2*B2] concat or >=99% energy SVD.",
        allows_4bit_expert_merge=False,
        requires_qad_or_qat=False,
        requires_bf16_master=False,
        recommended_stages=("multi_iter_cpt_to_sft", "multi_iter_sft_to_rl"),
        notes="0% 4-bit base mutation; emits a single standard vLLM adapter (e.g. r=32+32 -> exact r=64).",
    ),
    "dequant_merge_requant_guarded": MergeUpdatePolicy(
        policy_id="dequant_merge_requant_guarded",
        display_name="Guarded Full Merge + ModelOpt NVFP4/MXFP4 Re-Quantize with QAD",
        summary="Hard-blocked on 4-bit routed experts unless explicit override + QAD recovery (or Qwen3.8 BF16-master merge + QAD).",
        allows_4bit_expert_merge=True,
        requires_qad_or_qat=True,
        requires_bf16_master=True,
        recommended_stages=("major_milestone_release",),
        notes="Preferred ONLY for Qwen3.8 Tier-2 major releases from official BF16 master + QAD (arXiv:2601.20088). Avoid on Mistral 5 Nano.",
    ),
}


QUANT_LORA_PROFILES: dict[str, QuantLoRAProfile] = {
    "mistral5_nano": QuantLoRAProfile(
        family_id="mistral5_nano",
        display_name="Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, Native MXFP4/MXFP8/BF16)",
        default_hf_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        has_official_bf16_master=False,
        total_params_b=95.2,
        trunk_params_b=95.2,
        active_params_b=6.7,
        num_layers=72,
        num_experts=512,
        top_k_experts=10,
        has_shared_expert=True,
        ple_params_b=0.0,
        mtp_params_b=0.0,
        quant_layout_id="mxfp4_experts+mxfp8_dense+bf16_gdp_router",
        routed_expert_format="mxfp4",
        routed_expert_bits_per_param=4.25,
        dense_layer_format="mxfp8",
        bf16_keep_subsystems=("router", "gdp_controls", "vision", "embedding", "lm_head", "norm", "mtp"),
        packed_gpu_weight_gib=63.0,
        bf16_full_weight_gib=190.4,
        mandatory_ple_cpu_offload_on_4gpu=False,
        primary_train_backend="nemo_automodel",
        required_frozen_storage_mixin="MXFP4ExpertStorageMixin",
        default_merge_policies={
            "sft": "zero_merge_adapter_only",
            "rl_split": "zero_merge_adapter_only",
            "multi_iter": "adapter_concat_svd",
            "prod_default": "zero_merge_adapter_only",
            "prod_zero_overhead": "selective_non_expert_merge",
        },
        topologies={
            "sft": QuantLoRATopology(
                stage="sft",
                gpus=4,
                backend="nemo_automodel",
                strategy="fsdp2_ep4",
                actor_gpus=(0, 1, 2, 3),
                rollout_gpus=(),
                tp=1,
                ep=4,
                pp=1,
                ple_cpu_offload=False,
                estimated_base_vram_gib_per_gpu=22.0,
                estimated_rollout_vram_gib_per_gpu=0.0,
                transient_dequant_buffer_gib_max=1.8,
                free_vram_headroom_gib_per_gpu=240.0,
                zero_extra_ref_vram=True,
                notes="4xB300 FSDP2 + EP=4 + HybridEP; assert MXFP4ExpertStorageMixin avoids silent BF16 upcast.",
            ),
            "rl_split": QuantLoRATopology(
                stage="rl_split",
                gpus=4,
                backend="nemo_rl_automodel_vllm",
                strategy="split_2actor_2rollout",
                actor_gpus=(0, 1),
                rollout_gpus=(2, 3),
                tp=1,
                ep=2,
                pp=1,
                ple_cpu_offload=False,
                estimated_base_vram_gib_per_gpu=35.0,
                estimated_rollout_vram_gib_per_gpu=63.0,
                transient_dequant_buffer_gib_max=2.5,
                free_vram_headroom_gib_per_gpu=200.0,
                zero_extra_ref_vram=True,
                notes="GPU 0-1 Actor+Ref (EP=2, disable LoRA for Ref) + GPU 2-3 2x DP1 TP1 vLLM MXFP4 hot-reloading Tier-1 LoRA.",
            ),
            "serving_dp4_tp1": QuantLoRATopology(
                stage="serving_dp4_tp1",
                gpus=4,
                backend="vllm",
                strategy="dp4_tp1",
                actor_gpus=(),
                rollout_gpus=(0, 1, 2, 3),
                tp=1,
                ep=1,
                pp=1,
                ple_cpu_offload=False,
                estimated_base_vram_gib_per_gpu=63.0,
                estimated_rollout_vram_gib_per_gpu=63.0,
                transient_dequant_buffer_gib_max=0.0,
                free_vram_headroom_gib_per_gpu=200.0,
                zero_extra_ref_vram=True,
                notes="4 independent vLLM replicas on 4xB300 (~200 GiB KV cache/GPU + multi-LoRA slots).",
            ),
            "serving_tp2": QuantLoRATopology(
                stage="serving_tp2",
                gpus=4,
                backend="vllm",
                strategy="tp2",
                actor_gpus=(),
                rollout_gpus=(0, 1, 2, 3),
                tp=2,
                ep=1,
                pp=1,
                ple_cpu_offload=False,
                estimated_base_vram_gib_per_gpu=32.0,
                estimated_rollout_vram_gib_per_gpu=32.0,
                transient_dequant_buffer_gib_max=0.0,
                free_vram_headroom_gib_per_gpu=230.0,
                zero_extra_ref_vram=True,
                notes="2x DP2 TP2 for 256K-1M long-context low-TTFT serving.",
            ),
        },
        tiers={
            "tier1_dense_safe": QuantLoRATierSpec(
                tier_id="tier1_dense_safe",
                summary="Attention (q/k/v/o_proj) + GDP linear-attn + Shared Expert; freeze Vision/Router/512 MXFP4 Experts",
                target_modules=("*_proj",),
                exclude_modules=("*vision*", "*router*", "*gate.weight", "*experts*"),
                rank=64,
                alpha=128,
                dropout=0.05,
                estimated_trainable_params_m=320.0,
                estimated_rl_sync_payload_mb="100-350",
                vllm_lora_ready=True,
                vllm_caveats="100% compatible with vLLM --enable-lora & VLLM_ALLOW_RUNTIME_LORA_UPDATING=True.",
            ),
            "tier2_routed_experts": QuantLoRATierSpec(
                tier_id="tier2_routed_experts",
                summary="Tier 1 + 512 MXFP4 routed experts 3D Grouped LoRA (r=8)",
                target_modules=("*_proj", "*experts*"),
                exclude_modules=("*vision*", "*router*", "*gate.weight"),
                rank=8,
                alpha=16,
                dropout=0.05,
                estimated_trainable_params_m=1700.0,
                estimated_rl_sync_payload_mb="2400-4400",
                vllm_lora_ready=False,
                vllm_caveats="Requires strict vLLM FusedMoE MXFP4 LoRA smoke gate (check VLLM_STRICT_QUANT_SCHEME & no silent BF16 fallback).",
            ),
        },
    ),
    "qwen38_flash_next": QuantLoRAProfile(
        family_id="qwen38_flash_next",
        display_name="Qwen3.8-Flash-Next Quantized (125B/6B MoE NVFP4/MXFP4 + FP8 Dense + 51B PLE Offload)",
        default_hf_id="nvidia/Qwen3.8-Flash-Next-NVFP4",
        has_official_bf16_master=True,
        total_params_b=180.0,
        trunk_params_b=125.0,
        active_params_b=6.0,
        num_layers=48,
        num_experts=512,
        top_k_experts=10,
        has_shared_expert=True,
        ple_params_b=51.0,
        mtp_params_b=4.0,
        quant_layout_id="nvfp4_or_mxfp4_experts+fp8_dense+bf16_ple_gdn_router",
        routed_expert_format="nvfp4",
        routed_expert_bits_per_param=4.5,
        dense_layer_format="fp8",
        bf16_keep_subsystems=("router", "gated_residual", "ple", "mtp", "gdn_controls", "vision", "embedding", "lm_head", "norm"),
        packed_gpu_weight_gib=85.0,
        bf16_full_weight_gib=335.0,
        mandatory_ple_cpu_offload_on_4gpu=True,
        primary_train_backend="nemo_automodel",
        required_frozen_storage_mixin="NVFP4ExpertStorageMixin",
        default_merge_policies={
            "sft": "zero_merge_adapter_only",
            "rl_split": "zero_merge_adapter_only",
            "multi_iter": "adapter_concat_svd",
            "prod_default": "zero_merge_adapter_only",
            "prod_zero_overhead": "selective_non_expert_merge",
        },
        topologies={
            "sft": QuantLoRATopology(
                stage="sft",
                gpus=4,
                backend="nemo_automodel",
                strategy="fsdp2_ep4",
                actor_gpus=(0, 1, 2, 3),
                rollout_gpus=(),
                tp=1,
                ep=4,
                pp=1,
                ple_cpu_offload=True,
                estimated_base_vram_gib_per_gpu=26.0,
                estimated_rollout_vram_gib_per_gpu=0.0,
                transient_dequant_buffer_gib_max=1.3,
                free_vram_headroom_gib_per_gpu=235.0,
                zero_extra_ref_vram=True,
                notes="4xB300 EP=4 + mandatory PLE_CPU_OFFLOAD=1 (~26 GiB/GPU NVFP4 base vs ~70 GiB/GPU BF16 trunk).",
            ),
            "rl_split": QuantLoRATopology(
                stage="rl_split",
                gpus=4,
                backend="nemo_rl_automodel_vllm",
                strategy="split_2actor_2rollout",
                actor_gpus=(0, 1),
                rollout_gpus=(2, 3),
                tp=1,
                ep=2,
                pp=1,
                ple_cpu_offload=True,
                estimated_base_vram_gib_per_gpu=40.0,
                estimated_rollout_vram_gib_per_gpu=85.0,
                transient_dequant_buffer_gib_max=2.52,
                free_vram_headroom_gib_per_gpu=180.0,
                zero_extra_ref_vram=True,
                notes="NVFP4 + PLE_CPU_OFFLOAD unlocks single-GPU TP=1 rollout (2x DP1 TP1 on GPU 2-3, ~180 GiB KV/GPU) + EP=2 Actor (0 Ref VRAM).",
            ),
            "serving_dp4_tp1": QuantLoRATopology(
                stage="serving_dp4_tp1",
                gpus=4,
                backend="vllm",
                strategy="dp4_tp1",
                actor_gpus=(),
                rollout_gpus=(0, 1, 2, 3),
                tp=1,
                ep=1,
                pp=1,
                ple_cpu_offload=True,
                estimated_base_vram_gib_per_gpu=85.0,
                estimated_rollout_vram_gib_per_gpu=85.0,
                transient_dequant_buffer_gib_max=0.0,
                free_vram_headroom_gib_per_gpu=180.0,
                zero_extra_ref_vram=True,
                notes="DP4xTP1 w/ VLLM_PLE_CPU_OFFLOAD=1 (~85 GiB/GPU trunk + ~47.5 GiB Host FP8 PLE; fits GPU-resident FP8 PLE at ~133 GiB too).",
            ),
            "serving_tp2": QuantLoRATopology(
                stage="serving_tp2",
                gpus=4,
                backend="vllm",
                strategy="tp2",
                actor_gpus=(),
                rollout_gpus=(0, 1, 2, 3),
                tp=2,
                ep=1,
                pp=1,
                ple_cpu_offload=True,
                estimated_base_vram_gib_per_gpu=45.0,
                estimated_rollout_vram_gib_per_gpu=45.0,
                transient_dequant_buffer_gib_max=0.0,
                free_vram_headroom_gib_per_gpu=220.0,
                zero_extra_ref_vram=True,
                notes="2x DP2 TP2 (num_kv_heads=2 divisible by TP=2) for 256K long-context low-latency serving.",
            ),
        },
        tiers={
            "tier1_dense_safe": QuantLoRATierSpec(
                tier_id="tier1_dense_safe",
                summary="Shared Expert + GDN/QSA main projections + optional Aligner; freeze Router/51B PLE/MTP/512 NVFP4 Experts",
                target_modules=("shared_expert", "in_proj", "out_proj", "linear_qkv", "linear_proj"),
                exclude_modules=("*router*", "*mlp.gate*", "*ple*", "*ngram*", "*mtp*", "*experts*", "*indexer*", "*vision*"),
                rank=32,
                alpha=64,
                dropout=0.05,
                estimated_trainable_params_m=240.0,
                estimated_rl_sync_payload_mb="100-350",
                vllm_lora_ready=True,
                vllm_caveats="Avoids vLLM FusedMoE NVFP4 LoRA bugs (#42629/#48862); check vllm#54765 fix for FP8 PLE weight_scale.",
            ),
            "tier2_routed_experts": QuantLoRATierSpec(
                tier_id="tier2_routed_experts",
                summary="Tier 1 + 512 NVFP4 routed experts LoRA (r=8; 1.887B LoRA params across 48L x 512E)",
                target_modules=("all-linear",),
                exclude_modules=("*router*", "*mlp.gate*", "*ple*", "*ngram*", "*mtp*", "*indexer*", "*vision*"),
                rank=8,
                alpha=32,
                dropout=0.05,
                estimated_trainable_params_m=1887.4,
                estimated_rl_sync_payload_mb="3700-4000",
                vllm_lora_ready=False,
                vllm_caveats="vLLM NVFP4 FusedMoE LoRA (#42629/#48862) high-risk; prefer BF16-master merge + ModelOpt NVFP4 QAD for milestone release.",
            ),
        },
    ),
}

_QUANT_LORA_ALIASES: dict[str, str] = {
    "mistral5_nano": "mistral5_nano",
    "mistral5-nano": "mistral5_nano",
    "nemochonk": "mistral5_nano",
    "nemochonk-nano": "mistral5_nano",
    "nemochonk-nano-95b-a7b-preview": "mistral5_nano",
    "qwen38_flash_next": "qwen38_flash_next",
    "qwen3.8-flash-next": "qwen38_flash_next",
    "qwen3_8_flash_next": "qwen38_flash_next",
    "qwen38_flash_next_nvfp4": "qwen38_flash_next",
    "flash_next": "qwen38_flash_next",
}


def resolve_quant_lora_profile(family: str) -> QuantLoRAProfile:
    key = str(family or "").strip().lower()
    canonical = _QUANT_LORA_ALIASES.get(key)
    if canonical and canonical in QUANT_LORA_PROFILES:
        return QUANT_LORA_PROFILES[canonical]
    raise ValueError(
        f"Unsupported quant-lora model_family={family!r}; expected one of {sorted(QUANT_LORA_PROFILES)}"
    )


def validate_quant_lora_config(
    profile: QuantLoRAProfile,
    *,
    stage: str,
    gpus: int = 4,
    tier_id: str = "tier1_dense_safe",
    merge_policy_id: str | None = None,
    ple_cpu_offload: bool | None = None,
    allow_tier2_unverified: bool = False,
) -> list[str]:
    """Validate 4xB300 quantized-base LoRA topology, PLE offload, tier, and merge policy."""
    warnings: list[str] = []
    if gpus != 4:
        raise ValueError(f"Unified Quant-LoRA profiles target 4xB300 (gpus=4), got gpus={gpus}")
    if stage not in profile.topologies:
        raise ValueError(f"Unsupported stage={stage!r} for {profile.family_id}; expected {sorted(profile.topologies)}")
    if tier_id not in profile.tiers:
        raise ValueError(f"Unsupported tier_id={tier_id!r}; expected {sorted(profile.tiers)}")

    eff_ple = profile.topologies[stage].ple_cpu_offload if ple_cpu_offload is None else ple_cpu_offload
    if profile.mandatory_ple_cpu_offload_on_4gpu and not eff_ple and stage in ("sft", "rl_split"):
        raise ValueError(
            f"{profile.family_id} on 4xB300 ({stage}) requires ple_cpu_offload=True "
            f"(51B PLE ~95 GiB BF16 / ~47.5 GiB FP8 must stay offloaded during training)."
        )

    eff_policy = merge_policy_id or profile.default_merge_policies.get(stage, "zero_merge_adapter_only")
    if eff_policy not in MERGE_UPDATE_POLICIES:
        raise ValueError(f"Unknown merge_policy={eff_policy!r}; expected {sorted(MERGE_UPDATE_POLICIES)}")
    if stage == "rl_split" and eff_policy != "zero_merge_adapter_only":
        raise ValueError(
            f"RL rollout sync ({stage}) MUST use merge_policy='zero_merge_adapter_only'; got {eff_policy!r}. "
            "Never merge/requantize inside an RL loop."
        )
    if eff_policy == "dequant_merge_requant_guarded" and not profile.has_official_bf16_master:
        warnings.append(
            f"{profile.family_id} has NO official BF16 master checkpoint; dequant-merge-requant is destructive "
            "and requires full QAD recovery from the pre-merge LoRA teacher."
        )

    tier = profile.tiers[tier_id]
    if not tier.vllm_lora_ready:
        msg = (
            f"Tier '{tier_id}' targets 512 4-bit routed experts ({tier.estimated_rl_sync_payload_mb} MB RL sync). "
            f"Caveat: {tier.vllm_caveats}"
        )
        if not allow_tier2_unverified and stage == "rl_split":
            raise ValueError(
                f"{msg} Pass allow_tier2_unverified=True only after passing vLLM FusedMoE strict-quant smoke test."
            )
        warnings.append(msg)

    return warnings

