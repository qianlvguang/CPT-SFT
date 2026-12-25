#!/usr/bin/env python3
"""Declarative Stage 2 Post-Training Scenario Recipes (SFT / FP-Suppress RL / OOD Rule RL)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PostRecipe:
    recipe_id: str
    route: str
    rl_algo: str
    reward_funcs: tuple[str, ...]
    thinking_style: str
    verdict_flat_deadband: float | None
    chord_mu_peak: float
    chord_mu_valley: float
    chord_mu_decay_steps: int
    save_steps: int
    save_total_limit: int
    image_max_token_num: int
    reward_guard_abort: bool
    reward_guard_patience: int | None
    auto_telemetry: bool
    summary: str
    stage_tag: str = "stage2"
    lr: float | None = None
    max_length: int | None = None
    beta: float | None = None
    enable_channel_loss: bool = False
    backend: str = "megatron"
    think_tag_style: str = "qwen"
    tau_pos: float = 1.0
    tau_neg: float = 1.05
    tis_cap: float | None = None
    seq_max_log_diff: float | None = None
    nothink_ratio: float | None = None
    enable_mtp_rollout: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


POST_RECIPES: dict[str, PostRecipe] = {
    "sft_coldstart": PostRecipe(
        recipe_id="sft_coldstart",
        route="sft",
        rl_algo="gspo",
        reward_funcs=(),
        thinking_style="sharp_critical",
        verdict_flat_deadband=None,
        chord_mu_peak=0.5,
        chord_mu_valley=0.05,
        chord_mu_decay_steps=100,
        save_steps=128,
        save_total_limit=8,
        image_max_token_num=16384,
        reward_guard_abort=False,
        reward_guard_patience=None,
        auto_telemetry=False,
        summary="Stage 2.0: v2 契约冷启动 SFT / RFT（锚定 think+JSON 格式与细粒度描述）",
    ),
    "ip_fp_suppress": PostRecipe(
        recipe_id="ip_fp_suppress",
        route="rl_chord",
        rl_algo="sapo_dapo",
        reward_funcs=("ip_fp_suppress",),
        thinking_style="sharp_critical",
        verdict_flat_deadband=1.0,
        chord_mu_peak=0.3,
        chord_mu_valley=0.05,
        chord_mu_decay_steps=80,
        save_steps=64,
        save_total_limit=12,
        image_max_token_num=2048,
        reward_guard_abort=True,
        reward_guard_patience=80,
        auto_telemetry=True,
        summary="Stage 2a 主力：二创/OC 压 FP 专用短跑 RL（CHORD + SAPO-DAPO + verdict_flat 死区 + 熔断）",
    ),
    "ip_caption_full": PostRecipe(
        recipe_id="ip_caption_full",
        route="rl_chord",
        rl_algo="sapo_dapo",
        reward_funcs=("ip_caption_rl",),
        thinking_style="sharp_critical",
        verdict_flat_deadband=0.0,
        chord_mu_peak=0.3,
        chord_mu_valley=0.05,
        chord_mu_decay_steps=80,
        save_steps=64,
        save_total_limit=12,
        image_max_token_num=2048,
        reward_guard_abort=True,
        reward_guard_patience=80,
        auto_telemetry=True,
        summary="Stage 2a 对照 Arm B：Verdict + Caption 全轴联合 RL（CHORD + SAPO-DAPO）",
    ),
    "ood_rule_audit": PostRecipe(
        recipe_id="ood_rule_audit",
        route="rl_chord",
        rl_algo="sapo_dapo",
        reward_funcs=("commodity_audit",),
        thinking_style="sharp_critical",
        verdict_flat_deadband=0.0,
        chord_mu_peak=0.4,
        chord_mu_valley=0.05,
        chord_mu_decay_steps=100,
        save_steps=64,
        save_total_limit=12,
        image_max_token_num=2048,
        reward_guard_abort=True,
        reward_guard_patience=80,
        auto_telemetry=True,
        summary="Stage 2b 主力：OOD 商品审核与规则匹配 RL（CHORD + SAPO-DAPO + 熔断）",
    ),
    "online_audit_v2": PostRecipe(
        recipe_id="online_audit_v2",
        route="rl_chord",
        rl_algo="sapo_dapo",
        reward_funcs=("online_audit_v2",),
        thinking_style="auto",
        verdict_flat_deadband=0.05,
        chord_mu_peak=0.4,
        chord_mu_valley=0.05,
        chord_mu_decay_steps=100,
        save_steps=64,
        save_total_limit=12,
        image_max_token_num=2048,
        reward_guard_abort=True,
        reward_guard_patience=80,
        auto_telemetry=True,
        summary="Stage 2b v2.0：契约驱动全域线上审核 RL（CHORD + SAPO-DAPO + 严格协议/类型/绑定/逻辑/优先级/多图对齐 + 熔断）",
    ),
    "online_audit_v2_gentle_lady": PostRecipe(
        recipe_id="online_audit_v2_gentle_lady",
        route="rl_chord",
        rl_algo="sapo_dapo",
        reward_funcs=("online_audit_v2",),
        thinking_style="gentle_lady",
        verdict_flat_deadband=0.0,
        chord_mu_peak=0.4,
        chord_mu_valley=0.05,
        chord_mu_decay_steps=100,
        save_steps=64,
        save_total_limit=12,
        image_max_token_num=2048,
        reward_guard_abort=True,
        reward_guard_patience=80,
        auto_telemetry=True,
        summary="Stage 2b v2.0 温婉大小姐风格版：CHORD + SAPO-DAPO + 契约硬约束优先 + 优雅从容措辞奖励",
    ),
    "sft_audit_indist": PostRecipe(
        recipe_id="sft_audit_indist",
        route="sft",
        rl_algo="gspo",
        reward_funcs=(),
        thinking_style="auto",
        verdict_flat_deadband=None,
        chord_mu_peak=0.5,
        chord_mu_valley=0.05,
        chord_mu_decay_steps=100,
        save_steps=128,
        save_total_limit=8,
        image_max_token_num=2048,
        reward_guard_abort=False,
        reward_guard_patience=None,
        auto_telemetry=False,
        stage_tag="stage2",
        max_length=16384,
        enable_channel_loss=True,
        summary="Stage 2 主力：全域线上审核模版同分布 SFT（实拍/商品图，单图+多图混合，控制单图视觉预算防截断）",
    ),
    "sft_general_callback": PostRecipe(
        recipe_id="sft_general_callback",
        route="sft",
        rl_algo="gspo",
        reward_funcs=(),
        thinking_style="auto",
        verdict_flat_deadband=None,
        chord_mu_peak=0.5,
        chord_mu_valley=0.05,
        chord_mu_decay_steps=100,
        save_steps=64,
        save_total_limit=12,
        image_max_token_num=2048,
        reward_guard_abort=False,
        reward_guard_patience=None,
        auto_telemetry=False,
        stage_tag="stage3",
        lr=5e-6,
        max_length=8192,
        enable_channel_loss=True,
        summary="Stage 3 主力：通用能力与智力回调 SFT（少量 Stage 2 分层回放 + 通用 SFT，低 LR 密存盘 + 分通道监控防退化）",
    ),
    "rl_general_callback": PostRecipe(
        recipe_id="rl_general_callback",
        route="rl_chord",
        rl_algo="sapo_dapo",
        reward_funcs=("commodity_audit",),
        thinking_style="auto",
        verdict_flat_deadband=0.0,
        chord_mu_peak=0.4,
        chord_mu_valley=0.1,
        chord_mu_decay_steps=100,
        save_steps=64,
        save_total_limit=12,
        image_max_token_num=2048,
        reward_guard_abort=True,
        reward_guard_patience=80,
        auto_telemetry=True,
        stage_tag="stage3",
        lr=3e-6,
        max_length=8192,
        beta=0.02,
        enable_channel_loss=False,
        summary="Stage 3 可选 RL 扩展：将部分可验证/高价值回调样本由 SFT 迁入 CHORD + SAPO-DAPO（带 KL 锚与高 SFT 托底防通用回退）",
    ),
}


MISTRAL5_RL_RECIPES: dict[str, PostRecipe] = {
    "mistral5_online_audit_v2_dual": PostRecipe(
        recipe_id="mistral5_online_audit_v2_dual",
        route="rl_chord",
        rl_algo="sapo_dapo",
        reward_funcs=("online_audit_v2",),
        thinking_style="auto",
        verdict_flat_deadband=0.05,
        chord_mu_peak=0.4,
        chord_mu_valley=0.05,
        chord_mu_decay_steps=100,
        save_steps=64,
        save_total_limit=12,
        image_max_token_num=2048,
        reward_guard_abort=True,
        reward_guard_patience=80,
        auto_telemetry=True,
        stage_tag="stage2",
        lr=1e-5,
        max_length=8192,
        beta=0.01,
        enable_channel_loss=False,
        backend="nemo_rl_automodel",
        think_tag_style="mistral",
        tau_pos=1.0,
        tau_neg=1.05,
        tis_cap=3.0,
        seq_max_log_diff=2.5,
        nothink_ratio=0.70,
        enable_mtp_rollout=False,
        summary=(
            "Mistral 5 Nano 4xB300 双模式（70% no_think + 30% effort_low）线上审核 LoRA-RL："
            "SAPO-DAPO + TIS(cap=3.0) + CHORD + online_audit_v2（[THINK] 兼容 + 分模式 RewardGuard）"
        ),
    ),
    "mistral5_online_audit_v2_gentle_lady": PostRecipe(
        recipe_id="mistral5_online_audit_v2_gentle_lady",
        route="rl_chord",
        rl_algo="sapo_dapo",
        reward_funcs=("online_audit_v2",),
        thinking_style="gentle_lady",
        verdict_flat_deadband=0.0,
        chord_mu_peak=0.4,
        chord_mu_valley=0.05,
        chord_mu_decay_steps=100,
        save_steps=64,
        save_total_limit=12,
        image_max_token_num=2048,
        reward_guard_abort=True,
        reward_guard_patience=80,
        auto_telemetry=True,
        stage_tag="stage2",
        lr=1e-5,
        max_length=8192,
        beta=0.01,
        enable_channel_loss=False,
        backend="nemo_rl_automodel",
        think_tag_style="mistral",
        tau_pos=1.0,
        tau_neg=1.05,
        tis_cap=3.0,
        seq_max_log_diff=2.5,
        nothink_ratio=0.70,
        enable_mtp_rollout=False,
        summary=(
            "Mistral 5 Nano 4xB300 双模式温婉大小姐风格版线上审核 LoRA-RL："
            "SAPO-DAPO + TIS(cap=3.0) + CHORD + online_audit_v2 + gentle_lady"
        ),
    ),
}


def resolve_post_recipe(name: str) -> PostRecipe:
    key = str(name or "").strip().lower()
    if key in POST_RECIPES:
        return POST_RECIPES[key]
    if key in MISTRAL5_RL_RECIPES:
        return MISTRAL5_RL_RECIPES[key]
    all_keys = sorted(set(POST_RECIPES) | set(MISTRAL5_RL_RECIPES))
    raise ValueError(f"Unknown --recipe={name!r}; expected one of {all_keys}")


def list_post_recipes(*, include_mistral5: bool = False) -> list[dict[str, Any]]:
    items = [r.to_dict() for r in POST_RECIPES.values()]
    if include_mistral5:
        items.extend(r.to_dict() for r in MISTRAL5_RL_RECIPES.values())
    return items


def list_mistral5_rl_recipes() -> list[dict[str, Any]]:
    return [r.to_dict() for r in MISTRAL5_RL_RECIPES.values()]
