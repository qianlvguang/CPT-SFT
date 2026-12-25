#!/usr/bin/env python3
"""Unified 4xB300 Quantized-Base LoRA SFT & Split-RL Launcher (Dry-Run by Default).

Reads `QUANT_LORA_PROFILES` and `MERGE_UPDATE_POLICIES` from `training/common/profiles.py`
(single source of truth) and emits validated 4xB300 plans & launch commands for:
  - mistral5_nano     (NemoChonk-Nano-95B-A7B-Preview: MXFP4/MXFP8/BF16)
  - qwen38_flash_next (Qwen3.8-Flash-Next NVFP4/MXFP4 + FP8 dense + 51B PLE CPU offload)
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.common.profiles import (  # noqa: E402
    MERGE_UPDATE_POLICIES,
    QUANT_LORA_PROFILES,
    resolve_quant_lora_profile,
    validate_quant_lora_config,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 4xB300 Quantized-Base LoRA SFT & 2+2 Split-RL launcher (default Dry-Run)."
    )
    parser.add_argument(
        "--model-family",
        default="mistral5_nano",
        help="Target model family (mistral5_nano | qwen38_flash_next + aliases).",
    )
    parser.add_argument(
        "--stage",
        default="sft",
        choices=("sft", "rl_split"),
        help="Training stage: 4-GPU SFT (EP=4) or 2+2 Split RL (2 Actor EP=2 + 2x TP1 Rollout).",
    )
    parser.add_argument(
        "--tier",
        default="tier1_dense_safe",
        choices=("tier1_dense_safe", "tier2_routed_experts"),
        help="LoRA mount tier (default: tier1_dense_safe, 100%% vLLM --enable-lora safe).",
    )
    parser.add_argument(
        "--merge-policy",
        default=None,
        choices=tuple(MERGE_UPDATE_POLICIES.keys()),
        help="Merge/update policy (defaults to profile stage default; RL enforces zero_merge_adapter_only).",
    )
    parser.add_argument("--model", default=None, help="Override base model HF ID or local path.")
    parser.add_argument("--dataset", default=None, help="Training dataset JSONL path.")
    parser.add_argument("--output-dir", default=None, help="Output directory for LoRA adapters.")
    parser.add_argument(
        "--init-lora-adapter",
        default=None,
        help="Initial SFT LoRA adapter path for zero-merge RL continuation.",
    )
    parser.add_argument("--gpus", type=int, default=4, help="GPU count (4xB300).")
    parser.add_argument(
        "--ple-cpu-offload",
        type=int,
        choices=(0, 1),
        default=None,
        help="Override 51B PLE CPU offload (mandatory 1 for qwen38_flash_next on 4xB300).",
    )
    parser.add_argument(
        "--backend",
        default=None,
        choices=("nemo_automodel", "ms_swift_megatron"),
        help="Override training backend (qwen38_flash_next supports nemo_automodel or ms_swift_megatron fallback).",
    )
    parser.add_argument(
        "--allow-tier2-unverified",
        action="store_true",
        help="Allow Tier-2 512 routed-expert LoRA in RL after passing vLLM strict-quant smoke gate.",
    )
    parser.add_argument("--list-profiles", action="store_true", help="Print QUANT_LORA_PROFILES JSON and exit.")
    parser.add_argument("--print-plan", action="store_true", help="Print full JSON execution plan and exit.")
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Execute the launch command (default is safe Dry-Run).",
    )
    return parser.parse_args(argv)


def _fmt_cmd(env: dict[str, str], cmd: list[str]) -> str:
    prefix = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
    body = " ".join(shlex.quote(c) for c in cmd)
    return f"{prefix} {body}".strip()


def build_quant_lora_plan(args: argparse.Namespace) -> dict[str, Any]:
    prof = resolve_quant_lora_profile(args.model_family)
    ple_flag = None if args.ple_cpu_offload is None else bool(args.ple_cpu_offload)
    eff_policy_id = args.merge_policy or prof.default_merge_policies.get(
        args.stage, "zero_merge_adapter_only"
    )
    warnings = validate_quant_lora_config(
        prof,
        stage=args.stage,
        gpus=args.gpus,
        tier_id=args.tier,
        merge_policy_id=eff_policy_id,
        ple_cpu_offload=ple_flag,
        allow_tier2_unverified=args.allow_tier2_unverified,
    )

    topo = prof.topologies[args.stage]
    tier = prof.tiers[args.tier]
    policy = MERGE_UPDATE_POLICIES[eff_policy_id]
    model_path = args.model or prof.default_hf_id
    output_dir = args.output_dir or str(
        REPO_ROOT / "output" / f"{prof.family_id}_{args.stage}_{args.tier}_4xb300"
    )
    eff_ple = topo.ple_cpu_offload if ple_flag is None else ple_flag
    eff_backend = args.backend or prof.primary_train_backend

    common_env: dict[str, str] = {
        "TORCH_CUDA_ARCH_LIST": "10.3",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "QUANT_LORA_FAMILY": prof.family_id,
        "QUANT_LORA_FROZEN_FORMAT": prof.routed_expert_format,
        "QUANT_LORA_REQUIRED_MIXIN": prof.required_frozen_storage_mixin,
        "QUANT_LORA_MERGE_POLICY": policy.policy_id,
        "QUANT_LORA_MAX_PACKED_VRAM_GIB": str(topo.estimated_base_vram_gib_per_gpu + 6.0),
    }
    if eff_ple:
        common_env["PLE_CPU_OFFLOAD"] = "1"
        common_env["NGRAM_EMBEDDING_CPU_OFFLOAD"] = "1"
        common_env["VLLM_PLE_CPU_OFFLOAD"] = "1"

    commands: list[dict[str, Any]] = []
    primary_cmd: list[str] = []

    if prof.family_id == "mistral5_nano":
        if args.stage == "sft":
            cfg = str(REPO_ROOT / "training" / "mistral5_nano" / "nemochonk_4xb300_lora_sft.yaml")
            cmd = [
                "torchrun",
                "--nproc-per-node=4",
                "-m",
                "nemo_automodel.cli.app",
                cfg,
                "--model.pretrained_model_name_or_path",
                model_path,
                "--processor.pretrained_model_name_or_path",
                model_path,
                "--peft.dim",
                str(tier.rank),
                "--peft.alpha",
                str(tier.alpha),
                "--checkpoint.checkpoint_dir",
                output_dir,
            ]
            if args.dataset:
                cmd.extend(["--dataset.path_or_dataset", args.dataset])
            primary_cmd = cmd
            commands.append({"role": "actor_sft_4gpu", "env": dict(common_env), "cmd": cmd})
        else:
            serve_sh = str(REPO_ROOT / "inference" / "serve_mistral5_nano.sh")
            for idx, gpu_id in enumerate(topo.rollout_gpus):
                port = 8001 + idx
                r_env = {
                    "BACKEND": "local",
                    "CUDA_VISIBLE_DEVICES": str(gpu_id),
                    "MODEL": model_path,
                    "TP_SIZE": "1",
                    "PORT": str(port),
                    "ENABLE_MTP": "0",
                    "ENABLE_LORA": "1",
                    "MAX_LORA_RANK": str(max(tier.rank, 64)),
                    "ENABLE_NOTHINK_PATCH": "1",
                    "ALLOW_RUNTIME_LORA_UPDATE": "1",
                }
                commands.append(
                    {"role": f"rollout_vllm_gpu{gpu_id}", "env": r_env, "cmd": ["bash", serve_sh]}
                )
            rl_cfg = str(REPO_ROOT / "training" / "mistral5_nano" / "nemochonk_4xb300_lora_rl.yaml")
            a_env = {
                **common_env,
                "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in topo.actor_gpus),
            }
            a_cmd = [
                "torchrun",
                f"--nproc-per-node={len(topo.actor_gpus)}",
                "-m",
                "nemo_rl.cli.app",
                rl_cfg,
                "--experiment.base_model",
                model_path,
                "--experiment.output_dir",
                output_dir,
            ]
            if args.init_lora_adapter:
                a_cmd.extend(["--experiment.init_lora_adapter", args.init_lora_adapter])
            primary_cmd = a_cmd
            commands.append({"role": "actor_rl_ep2", "env": a_env, "cmd": a_cmd})
    else:
        # Quantized Qwen3.8-Flash-Next (NVFP4/MXFP4 experts + FP8 dense + mandatory PLE CPU offload)
        if args.stage == "sft":
            if eff_backend == "ms_swift_megatron":
                warnings.append(
                    "ms-swift Megatron loads BF16/FP8 trunk (~65-72 GiB/GPU on EP=4) rather than native "
                    "packed NVFP4 buffers; use ModelOpt QAD or NeMo AutoModel NVFP4ExpertStorageMixin for exact NVFP4 grid."
                )
                cmd = [
                    "bash",
                    str(REPO_ROOT / "training" / "cpt" / "run_cpt.sh"),
                    "--model-family",
                    "qwen38_flash_next",
                    "--gpus",
                    "4",
                    "--lora-preset",
                    "shared_and_attn" if args.tier == "tier1_dense_safe" else "knowledge_default",
                    "--model",
                    model_path,
                    "--output-dir",
                    output_dir,
                ]
                if args.dataset:
                    cmd.extend(["--dataset", args.dataset])
            else:
                cmd = [
                    "torchrun",
                    "--nproc-per-node=4",
                    "-m",
                    "nemo_automodel.cli.app",
                    "--model.pretrained_model_name_or_path",
                    model_path,
                    "--distributed.strategy",
                    "fsdp2",
                    "--distributed.ep_size",
                    str(topo.ep),
                    "--distributed.tp_size",
                    str(topo.tp),
                    "--peft.dim",
                    str(tier.rank),
                    "--peft.alpha",
                    str(tier.alpha),
                    "--checkpoint.save_peft_only",
                    "true",
                    "--checkpoint.checkpoint_dir",
                    output_dir,
                ]
                if args.dataset:
                    cmd.extend(["--dataset.path_or_dataset", args.dataset])
            primary_cmd = cmd
            commands.append({"role": "actor_sft_4gpu", "env": dict(common_env), "cmd": cmd})
        else:
            serve_sh = str(REPO_ROOT / "inference" / "serve_qwen38_quant_lora.sh")
            for idx, gpu_id in enumerate(topo.rollout_gpus):
                port = 8001 + idx
                r_env = {
                    "CUDA_VISIBLE_DEVICES": str(gpu_id),
                    "MODEL": model_path,
                    "TP_SIZE": "1",
                    "PORT": str(port),
                    "PLE_CPU_OFFLOAD": "1",
                    "VLLM_STRICT_QUANT_SCHEME": "1",
                    "ENABLE_LORA": "1",
                    "MAX_LORA_RANK": str(max(tier.rank, 64)),
                    "ALLOW_RUNTIME_LORA_UPDATE": "1",
                }
                commands.append(
                    {"role": f"rollout_vllm_gpu{gpu_id}", "env": r_env, "cmd": ["bash", serve_sh]}
                )
            a_env = {
                **common_env,
                "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in topo.actor_gpus),
            }
            a_cmd = [
                "torchrun",
                f"--nproc-per-node={len(topo.actor_gpus)}",
                "-m",
                "nemo_rl.cli.app",
                "--experiment.model_family",
                "qwen38_flash_next",
                "--experiment.base_model",
                model_path,
                "--topology.actor.ep_size",
                str(topo.ep),
                "--peft.dim",
                str(tier.rank),
                "--peft.alpha",
                str(tier.alpha),
                "--experiment.output_dir",
                output_dir,
            ]
            if args.init_lora_adapter:
                a_cmd.extend(["--experiment.init_lora_adapter", args.init_lora_adapter])
            primary_cmd = a_cmd
            commands.append({"role": "actor_rl_ep2", "env": a_env, "cmd": a_cmd})

    return {
        "dry_run": not args.launch,
        "model_family": prof.family_id,
        "display_name": prof.display_name,
        "quant_layout_id": prof.quant_layout_id,
        "stage": args.stage,
        "backend": eff_backend,
        "tier": tier.to_dict(),
        "merge_policy": policy.to_dict(),
        "vram_budget": {
            "gpus": topo.gpus,
            "gpu_hbm_gib_each": 288.0,
            "packed_base_total_gib": prof.packed_gpu_weight_gib,
            "bf16_full_weight_gib": prof.bf16_full_weight_gib,
            "actor_base_vram_gib_per_gpu": topo.estimated_base_vram_gib_per_gpu,
            "rollout_base_vram_gib_per_gpu": topo.estimated_rollout_vram_gib_per_gpu,
            "transient_backward_dequant_gib_max": topo.transient_dequant_buffer_gib_max,
            "free_vram_headroom_gib_per_gpu": topo.free_vram_headroom_gib_per_gpu,
            "zero_extra_ref_vram": topo.zero_extra_ref_vram,
            "ple_cpu_offload": eff_ple,
        },
        "step0_guardrails": {
            "required_frozen_storage_mixin": prof.required_frozen_storage_mixin,
            "assert_packed_weights_requires_grad_false": True,
            "assert_routed_expert_sha256_immutable": True,
            "assert_vllm_strict_quant_scheme": True,
        },
        "env": common_env,
        "cmd": primary_cmd,
        "commands": commands,
        "formatted_commands": [
            {"role": item["role"], "shell": _fmt_cmd(item["env"], item["cmd"])}
            for item in commands
        ],
        "warnings": warnings,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_profiles:
        payload = {
            "quant_lora_profiles": {k: v.to_dict() for k, v in QUANT_LORA_PROFILES.items()},
            "merge_update_policies": {k: v.to_dict() for k, v in MERGE_UPDATE_POLICIES.items()},
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    plan = build_quant_lora_plan(args)
    if args.print_plan:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    if plan["dry_run"]:
        print(f"# [DRY-RUN] Unified 4xB300 Quant-LoRA ({plan['model_family']} | {plan['stage']})")
        print(f"# Layout      : {plan['quant_layout_id']}")
        print(f"# MergePolicy : {plan['merge_policy']['policy_id']} (4-bit base immutable)")
        vb = plan["vram_budget"]
        print(
            f"# VRAM Budget : actor_base~{vb['actor_base_vram_gib_per_gpu']} GiB/GPU, "
            f"rollout~{vb['rollout_base_vram_gib_per_gpu']} GiB/GPU, "
            f"transient_bwd<={vb['transient_backward_dequant_gib_max']} GiB, "
            f"ple_cpu_offload={vb['ple_cpu_offload']}"
        )
        for w in plan["warnings"]:
            print(f"# [WARN] {w}")
        for item in plan["formatted_commands"]:
            print(f"# [{item['role']}]")
            print(item["shell"])
        return 0

    if args.stage == "rl_split":
        print(
            "[ERROR] rl_split requires coordinating rollout vLLM servers (GPU 2-3) and actor (GPU 0-1). "
            "Launch each printed role command explicitly or via your cluster supervisor.",
            file=sys.stderr,
        )
        return 2

    run_env = os.environ.copy()
    run_env.update(plan["env"])
    return subprocess.call(plan["cmd"], env=run_env)


if __name__ == "__main__":
    raise SystemExit(main())
