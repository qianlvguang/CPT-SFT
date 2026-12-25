#!/usr/bin/env python3
"""Unified Stage 2 Post-Training Launcher: switchable SFT <-> RL (SAPO / GSPO / CHORD) on raw SFT data."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.common.profiles import resolve_model_profile, validate_topology_and_lora
from training.post.reward_preflight import run_reward_preflight
from training.post.rl_recipes import list_post_recipes, resolve_post_recipe
from training.post.sft_to_rl import convert_sft_jsonl_to_rl
from training.post.validate_post_dataset import validate_post_jsonl


def _apply_recipe_and_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Resolves explicit CLI args -> --recipe preset -> legacy defaults."""
    recipe = resolve_post_recipe(args.recipe) if getattr(args, "recipe", None) else None
    if getattr(args, "route", None) is None:
        if recipe is not None:
            args.route = recipe.route
        else:
            raise ValueError("Provide --route or --recipe.")
    if getattr(args, "rl_algo", None) is None:
        if recipe is not None:
            args.rl_algo = recipe.rl_algo
        elif args.route == "rl_sapo":
            args.rl_algo = "sapo"
        else:
            args.rl_algo = "gspo"
    if getattr(args, "reward_funcs", None) is None:
        args.reward_funcs = list(recipe.reward_funcs) if (recipe is not None and recipe.reward_funcs) else ["commodity_audit"]
    if getattr(args, "thinking_style", None) is None:
        args.thinking_style = recipe.thinking_style if recipe is not None else "auto"
    if getattr(args, "verdict_flat_deadband", None) is None and recipe is not None:
        args.verdict_flat_deadband = recipe.verdict_flat_deadband
    if getattr(args, "chord_mu_peak", None) is None:
        args.chord_mu_peak = recipe.chord_mu_peak if recipe is not None else 0.5
    if getattr(args, "chord_mu_valley", None) is None:
        args.chord_mu_valley = recipe.chord_mu_valley if recipe is not None else 0.05
    if getattr(args, "chord_mu_decay_steps", None) is None:
        args.chord_mu_decay_steps = recipe.chord_mu_decay_steps if recipe is not None else 100
    if getattr(args, "save_steps", None) is None:
        args.save_steps = recipe.save_steps if recipe is not None else 64
    if getattr(args, "save_total_limit", None) is None:
        args.save_total_limit = recipe.save_total_limit if recipe is not None else 4
    if getattr(args, "image_max_token_num", None) is None and recipe is not None:
        args.image_max_token_num = recipe.image_max_token_num
    if getattr(args, "reward_guard_abort", None) is None:
        args.reward_guard_abort = "true" if (recipe is not None and recipe.reward_guard_abort) else "false"
    if getattr(args, "reward_guard_patience", None) is None and recipe is not None:
        args.reward_guard_patience = recipe.reward_guard_patience
    if getattr(args, "reward_telemetry_path", None) is None and recipe is not None and recipe.auto_telemetry:
        args.reward_telemetry_path = str(Path(args.output_dir) / "reward_telemetry.jsonl")
    if getattr(args, "max_length", None) is None:
        args.max_length = recipe.max_length if (recipe is not None and recipe.max_length is not None) else 8192
    if getattr(args, "beta", None) is None:
        args.beta = recipe.beta if (recipe is not None and recipe.beta is not None) else 0.0
    ecl = getattr(args, "enable_channel_loss", "auto")
    if ecl == "auto":
        args.enable_channel_loss_resolved = bool(recipe.enable_channel_loss) if recipe is not None else False
    else:
        args.enable_channel_loss_resolved = str(ecl).lower() == "true"
    args.recipe_lr = recipe.lr if recipe is not None else None
    return args


def _parse_bool_override(val: str, default: bool) -> bool:
    if val == "auto":
        return default
    return val.lower() == "true"


def build_post_plan(args: argparse.Namespace) -> dict[str, Any]:
    args = _apply_recipe_and_defaults(args)
    profile = resolve_model_profile(args.model_family)
    gpus = int(args.gpus)
    if gpus not in profile.topologies:
        raise ValueError(f"Unsupported --gpus={gpus} for {profile.family_id}")
    topo = profile.topologies[gpus]

    preset_id = args.lora_preset or profile.default_post_lora_preset
    if preset_id not in profile.post_lora_presets:
        raise ValueError(f"Unknown post --lora-preset={preset_id!r}; expected {sorted(profile.post_lora_presets)}")
    preset = profile.post_lora_presets[preset_id]

    tp = args.tp if args.tp is not None else topo.tp
    pp = args.pp if args.pp is not None else topo.pp
    ep = args.ep if args.ep is not None else topo.ep
    etp = args.etp if args.etp is not None else topo.etp
    cp = args.cp if args.cp is not None else topo.cp
    seq_parallel = _parse_bool_override(args.sequence_parallel, topo.sequence_parallel)
    first_pp_layers = (
        args.decoder_first_pipeline_num_layers
        if args.decoder_first_pipeline_num_layers is not None
        else topo.decoder_first_pipeline_num_layers
    )
    ple_offload = topo.ple_cpu_offload if args.ple_cpu_offload == "auto" else (args.ple_cpu_offload == "1")

    if args.target_modules is not None:
        target_modules = tuple(args.target_modules)
        target_regex = None
    elif args.target_regex is not None:
        target_modules = ()
        target_regex = args.target_regex
    else:
        target_modules = preset.target_modules
        target_regex = preset.target_regex

    is_rl = args.route in ("rl_sapo", "rl_gspo", "rl_chord")
    warnings = validate_topology_and_lora(
        profile,
        gpus=gpus,
        tp=tp,
        pp=pp,
        ep=ep,
        etp=etp,
        cp=cp,
        sequence_parallel=seq_parallel,
        decoder_first_pipeline_num_layers=first_pp_layers,
        ple_cpu_offload=ple_offload,
        target_modules=target_modules,
        target_regex=target_regex,
        optimizer=args.optimizer,
        includes_router=preset.includes_router,
        vllm_mode=args.vllm_mode if is_rl else None,
    )

    lora_rank = args.lora_rank if args.lora_rank is not None else preset.lora_rank
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else preset.lora_alpha
    lora_dropout = args.lora_dropout if args.lora_dropout is not None else preset.lora_dropout
    freeze_vit = _parse_bool_override(args.freeze_vit, preset.freeze_vit)
    freeze_aligner = _parse_bool_override(args.freeze_aligner, preset.freeze_aligner)

    recipe_lr = getattr(args, "recipe_lr", None)
    default_lr = recipe_lr if recipe_lr is not None else ((preset.rl_lr or preset.lr) if is_rl else preset.lr)
    lr = args.lr if args.lr is not None else default_lr
    aligner_lr = getattr(args, "aligner_lr", None) if getattr(args, "aligner_lr", None) is not None else preset.aligner_lr
    if args.optimizer == "dist_muon" and aligner_lr is not None:
        warnings.append(
            "optimizer=dist_muon does not support --aligner_lr parameter group; omitting it automatically."
        )
        aligner_lr = None
    mbs = args.mbs if args.mbs is not None else topo.micro_batch_size
    gbs = args.gbs if args.gbs is not None else topo.global_batch_size

    cuda_devs = args.cuda_visible_devices or ("0,1,2,3" if gpus == 4 else "0,1,2,3,4,5,6,7")
    image_max_tokens = (
        int(args.image_max_token_num)
        if args.image_max_token_num is not None
        else (4096 if is_rl else 16384)
    )
    env: dict[str, str] = {
        "CUDA_VISIBLE_DEVICES": cuda_devs,
        "NPROC_PER_NODE": str(gpus),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "IMAGE_MAX_TOKEN_NUM": str(image_max_tokens),
        "VIDEO_MAX_TOKEN_NUM": "128",
        "FPS_MAX_FRAMES": "16",
    }
    if profile.ple_params_b > 0:
        env["PLE_CPU_OFFLOAD"] = "1" if ple_offload else "0"
        env["NGRAM_EMBEDDING_CPU_OFFLOAD"] = "1" if ple_offload else "0"
    if args.thinking_style != "auto":
        env["THINKING_STYLE"] = args.thinking_style
    if args.entity_aliases_path:
        env["ENTITY_ALIASES_PATH"] = args.entity_aliases_path
    if args.judge_multimodal == "true":
        env["JUDGE_MULTIMODAL"] = "1"
    if args.reward_guard_abort == "true":
        env["REWARD_GUARD_ABORT"] = "1"
    if args.reward_guard_patience is not None:
        env["REWARD_GUARD_PATIENCE"] = str(args.reward_guard_patience)
    if args.reward_telemetry_path:
        env["REWARD_TELEMETRY_PATH"] = args.reward_telemetry_path
    if args.verdict_flat_deadband is not None:
        env["REWARD_VERDICT_FLAT_DEADBAND"] = f"{args.verdict_flat_deadband:g}"

    subcmd = "rlhf" if is_rl else "sft"
    dataset_inputs = list(args.rl_dataset or []) if (is_rl and args.rl_dataset) else list(args.sft_dataset or [])
    if is_rl and args.sft_dataset and not args.rl_dataset:
        rl_out = Path(args.output_dir) / "rl_converted_dataset.jsonl"
        dataset_inputs = [str(rl_out)]

    cmd: list[str] = [
        "megatron", subcmd,
        "--model", args.model,
        "--dataset", *dataset_inputs,
        "--output_dir", args.output_dir,
        "--tuner_type", "lora",
        "--torch_dtype", "bfloat16",
        "--lora_rank", str(lora_rank),
        "--lora_alpha", str(lora_alpha),
        "--lora_dropout", str(lora_dropout),
        "--merge_lora", "false",
    ]
    if target_modules:
        cmd.extend(["--target_modules", *target_modules])
    if target_regex:
        cmd.extend(["--target_regex", target_regex])

    recompute_gran = topo.recompute_granularity if args.recompute_granularity == "auto" else args.recompute_granularity

    cmd.extend([
        "--freeze_llm", "false",
        "--freeze_vit", "true" if freeze_vit else "false",
        "--freeze_aligner", "true" if freeze_aligner else "false",
        "--tensor_model_parallel_size", str(tp),
        "--pipeline_model_parallel_size", str(pp),
        "--context_parallel_size", str(cp),
        "--sequence_parallel", "true" if seq_parallel else "false",
        "--use_distributed_optimizer", "true",
        "--attention_backend", "flash",
        "--gradient_accumulation_fusion", "false",
        "--max_length", str(args.max_length),
        "--micro_batch_size", str(mbs),
        "--global_batch_size", str(gbs),
        "--optimizer", args.optimizer,
        "--lr", f"{lr:g}",
        "--save_safetensors", "true",
        "--save_steps", str(1000000 if args.smoke else args.save_steps),
        "--save_total_limit", str(args.save_total_limit),
        "--logging_steps", str(args.logging_steps),
    ])
    if not freeze_aligner and aligner_lr is not None:
        cmd.extend(["--aligner_lr", f"{aligner_lr:g}"])
    if not is_rl and getattr(args, "enable_channel_loss_resolved", False):
        cmd.extend(["--enable_channel_loss", "true"])
    if not is_rl and getattr(args, "recipe", None) in ("sft_audit_indist", "sft_general_callback") and image_max_tokens > 4096:
        warnings.append(
            f"IMAGE_MAX_TOKEN_NUM={image_max_tokens} > 4096 in {args.recipe} risks multi-image sequence truncation; "
            "consider 2048-4096."
        )
    if recompute_gran != "none":
        cmd.extend(["--recompute_granularity", recompute_gran])
        if recompute_gran == "full" and topo.recompute_method:
            cmd.extend(["--recompute_method", topo.recompute_method])
            if topo.recompute_num_layers is not None:
                cmd.extend(["--recompute_num_layers", str(topo.recompute_num_layers)])
    if args.overlap_comm == "true":
        cmd.extend([
            "--overlap_grad_reduce", "true",
            "--overlap_param_gather", "true",
            "--cross_entropy_loss_fusion", "true",
        ])
    if args.padding_free == "true":
        cmd.extend(["--padding_free", "true"])
    if first_pp_layers is not None:
        cmd.extend(["--decoder_first_pipeline_num_layers", str(first_pp_layers)])
    if profile.num_experts > 0:
        cmd.extend([
            "--expert_model_parallel_size", str(ep),
            "--expert_tensor_parallel_size", str(etp),
            "--moe_permute_fusion", "true" if topo.moe_permute_fusion else "false",
            "--moe_grouped_gemm", "true" if topo.moe_grouped_gemm else "false",
            "--moe_shared_expert_overlap", "true" if topo.moe_shared_expert_overlap else "false",
        ])

    if is_rl:
        plugin_path = (
            str(Path(args.reward_plugin).resolve())
            if args.reward_plugin
            else str(REPO_ROOT / "training" / "post" / "reward_plugins.py")
        )
        is_sapo = args.rl_algo in ("sapo", "sapo_dapo")
        is_dapo = args.rl_algo in ("gspo_dapo", "sapo_dapo")
        is_level = "token" if (args.rl_algo == "grpo" or is_sapo) else "sequence"
        vllm_mem = (
            args.vllm_gpu_memory_utilization
            if args.vllm_gpu_memory_utilization is not None
            else (0.45 if args.vllm_mode == "colocate" else 0.85)
        )
        vllm_tp = args.vllm_tensor_parallel_size if args.vllm_tensor_parallel_size is not None else max(1, tp)
        vllm_max_len = args.vllm_max_model_len if args.vllm_max_model_len is not None else args.max_length
        async_gen = _parse_bool_override(args.async_generate, args.vllm_mode == "server")
        dyn_sample = _parse_bool_override(args.dynamic_sample, is_dapo)
        overlong_filter = _parse_bool_override(args.overlong_filter, is_dapo)

        cmd.extend([
            "--rlhf_type", "grpo",
            "--importance_sampling_level", is_level,
            "--beta", f"{args.beta:g}",
            "--num_iterations", str(args.num_iterations),
            "--external_plugins", plugin_path,
            "--reward_funcs", *args.reward_funcs,
            "--use_vllm", "true",
            "--vllm_mode", args.vllm_mode,
            "--vllm_gpu_memory_utilization", f"{vllm_mem:g}",
            "--vllm_tensor_parallel_size", str(vllm_tp),
            "--vllm_max_model_len", str(vllm_max_len),
            "--num_generations", str(args.num_generations),
            "--max_completion_length", str(args.max_completion_length),
        ])
        if is_sapo:
            tau_pos = args.tau_pos if args.tau_pos is not None else 1.0
            tau_neg = args.tau_neg if args.tau_neg is not None else 1.05
            cmd.extend([
                "--loss_type", "sapo",
                "--tau_pos", f"{tau_pos:g}",
                "--tau_neg", f"{tau_neg:g}",
            ])
            if tau_neg <= tau_pos:
                warnings.append(
                    f"SAPO recommends tau_neg > tau_pos (e.g. 1.05 > 1.0) for faster negative-advantage decay; "
                    f"got tau_pos={tau_pos:g}, tau_neg={tau_neg:g}."
                )
        if args.vllm_mode == "colocate":
            sleep_lvl = args.sleep_level if args.sleep_level is not None else 1
            if sleep_lvl > 0:
                cmd.extend(["--sleep_level", str(sleep_lvl)])
        if args.vllm_mode == "server":
            cmd.extend(["--vllm_server_port", str(args.vllm_server_port)])
            if async_gen:
                cmd.extend(["--async_generate", "true"])

        eps = args.epsilon if args.epsilon is not None else (0.2 if args.rl_algo == "gspo_dapo" else None)
        eps_hi = args.epsilon_high if args.epsilon_high is not None else (0.28 if args.rl_algo == "gspo_dapo" else None)
        if eps is not None:
            cmd.extend(["--epsilon", f"{eps:g}"])
        if eps_hi is not None:
            cmd.extend(["--epsilon_high", f"{eps_hi:g}"])
        if dyn_sample:
            cmd.extend(["--dynamic_sample", "true", "--max_resample_times", str(args.max_resample_times)])
        if overlong_filter:
            cmd.extend(["--overlong_filter", "true"])

        if args.vllm_mode == "colocate" and gpus == 8 and args.max_completion_length >= 1024:
            warnings.append(
                "RL colocate with max_completion_length>=1024 causes rollout/train GPU utilization sawtooth; "
                "consider --vllm-mode server --async-generate true for higher steady MFU."
            )
        if profile.num_experts > 0 and args.rl_algo == "grpo":
            warnings.append(
                "Token-level GRPO on MoE risks routing instability; prefer --rl-algo sapo_dapo, sapo, gspo, or gspo_dapo."
            )
        if image_max_tokens > 4096:
            warnings.append(
                f"IMAGE_MAX_TOKEN_NUM={image_max_tokens} > 4096 in RL increases sequence-length variance and lowers MFU."
            )
        if args.route in ("rl_gspo", "rl_sapo") and args.beta == 0.0:
            warnings.append(
                f"Pure {args.route} with beta=0.0 without CHORD SFT anchor risks OOD rule-matching rigidity; "
                "consider --route rl_chord or --beta 0.01."
            )
        if args.route in ("rl_gspo", "rl_sapo"):
            warnings.append(
                f"{args.route} has no SFT anchor: if the policy was not SFT'd on the exact RL output contract, "
                "expect format collapse; prefer --route rl_chord."
            )
        if args.save_steps > 256:
            warnings.append(
                f"RL save_steps={args.save_steps} > 256: an early healthy window can be lost "
                "(Caption-RL postmortem lost iters 180-400); use <=200 with a larger --save-total-limit."
            )
        if args.vllm_mode == "colocate" and args.vllm_gpu_memory_utilization is not None and args.vllm_gpu_memory_utilization < 0.35:
            warnings.append(
                f"vllm_gpu_memory_utilization={args.vllm_gpu_memory_utilization:g} < 0.35 in colocate "
                "starves vLLM KV cache / rollout throughput; launcher default 0.45."
            )

        if args.route == "rl_chord":
            if not args.sft_dataset:
                raise ValueError("--route rl_chord requires --sft-dataset for --chord_sft_dataset")
            cmd.extend([
                "--chord_sft_dataset", *args.sft_dataset,
                "--chord_sft_per_device_train_batch_size", str(args.chord_sft_mbs),
                "--chord_mu_peak", str(args.chord_mu_peak),
                "--chord_mu_valley", str(args.chord_mu_valley),
                "--chord_mu_decay_steps", str(args.chord_mu_decay_steps),
                "--chord_enable_phi_function", "true",
            ])

    if args.smoke:
        cmd.extend(["--train_iters", "10"])
    else:
        cmd.extend(["--num_train_epochs", str(args.epochs)])

    merge_cmd: list[str] | None = None
    if args.emit_merge_cmd and args.cpt_adapter and args.merged_model_dir:
        merge_cmd = [
            "swift", "export",
            "--model", args.model,
            "--adapters", args.cpt_adapter,
            "--merge_lora", "true",
            "--output_dir", args.merged_model_dir,
        ]

    if args.extra_args:
        cmd.extend(args.extra_args)

    return {
        "recipe": getattr(args, "recipe", None),
        "route": args.route,
        "model_family": profile.family_id,
        "gpus": gpus,
        "warnings": warnings,
        "env": env,
        "merge_cmd": merge_cmd,
        "cmd": cmd,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2 Post-Training Launcher (SFT | RL-SAPO | RL-GSPO | RL-CHORD)")
    parser.add_argument("--recipe", default=None, help="Scenario recipe preset (see --list-recipes)")
    parser.add_argument("--list-recipes", action="store_true")
    parser.add_argument("--route", default=None, choices=("sft", "rl_sapo", "rl_gspo", "rl_chord"))
    parser.add_argument("--model-family", default="qwen35_27b")
    parser.add_argument("--model", default=None)
    parser.add_argument("--sft-dataset", nargs="*", default=None)
    parser.add_argument("--rl-dataset", nargs="*", default=None)
    parser.add_argument("--output-dir", default="./output/post")
    parser.add_argument("--gpus", type=int, default=8, choices=(4, 8))
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--tp", type=int, default=None)
    parser.add_argument("--pp", type=int, default=None)
    parser.add_argument("--ep", type=int, default=None)
    parser.add_argument("--etp", type=int, default=None)
    parser.add_argument("--cp", type=int, default=None)
    parser.add_argument("--sequence-parallel", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--decoder-first-pipeline-num-layers", type=int, default=None)
    parser.add_argument("--ple-cpu-offload", default="auto", choices=("auto", "0", "1"))
    parser.add_argument("--lora-preset", default=None)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument("--target-modules", nargs="+", default=None)
    parser.add_argument("--target-regex", default=None)
    parser.add_argument("--freeze-vit", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--freeze-aligner", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--optimizer", default="adam", choices=("adam", "dist_muon"))
    parser.add_argument("--mbs", type=int, default=None)
    parser.add_argument("--gbs", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--aligner-lr", type=float, default=None)
    parser.add_argument("--enable-channel-loss", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--save-total-limit", type=int, default=None)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--rl-algo", default=None, choices=("sapo", "sapo_dapo", "gspo", "gspo_dapo", "grpo"))
    parser.add_argument("--tau-pos", type=float, default=None)
    parser.add_argument("--tau-neg", type=float, default=None)
    parser.add_argument("--reward-plugin", default=None)
    parser.add_argument("--image-max-token-num", type=int, default=None)
    parser.add_argument("--recompute-granularity", default="auto", choices=("auto", "none", "selective", "full"))
    parser.add_argument("--padding-free", default="true", choices=("true", "false"))
    parser.add_argument("--overlap-comm", default="true", choices=("true", "false"))
    parser.add_argument("--vllm-mode", default="colocate", choices=("colocate", "server"))
    parser.add_argument("--vllm-server-port", type=int, default=8000)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--vllm-tensor-parallel-size", type=int, default=None)
    parser.add_argument("--vllm-max-model-len", type=int, default=None)
    parser.add_argument("--sleep-level", type=int, default=None, choices=(0, 1, 2))
    parser.add_argument("--async-generate", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--num-iterations", type=int, default=1)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--epsilon-high", type=float, default=None)
    parser.add_argument("--dynamic-sample", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--max-resample-times", type=int, default=3)
    parser.add_argument("--overlong-filter", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--max-completion-length", type=int, default=1024)
    parser.add_argument("--reward-funcs", nargs="+", default=None)
    parser.add_argument("--thinking-style", default=None, choices=("auto", "neutral", "sharp_critical", "gentle_lady"))
    parser.add_argument("--entity-aliases-path", default=None)
    parser.add_argument("--judge-multimodal", default="false", choices=("true", "false"))
    parser.add_argument("--skip-reward-preflight", action="store_true")
    parser.add_argument("--preflight-samples", type=int, default=108)
    parser.add_argument("--preflight-min-gold-echo", type=float, default=0.5)
    parser.add_argument("--reward-guard-abort", default=None, choices=("true", "false"))
    parser.add_argument("--reward-guard-patience", type=int, default=None)
    parser.add_argument("--reward-telemetry-path", default=None)
    parser.add_argument("--verdict-flat-deadband", type=float, default=None)
    parser.add_argument("--chord-sft-mbs", type=int, default=1)
    parser.add_argument("--chord-mu-peak", type=float, default=None)
    parser.add_argument("--chord-mu-valley", type=float, default=None)
    parser.add_argument("--chord-mu-decay-steps", type=int, default=None)
    parser.add_argument("--emit-merge-cmd", action="store_true")
    parser.add_argument("--cpt-adapter", default="")
    parser.add_argument("--merged-model-dir", default="")
    parser.add_argument("--validate-data", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--print-plan", action="store_true")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("extra_args", nargs=argparse.REMAINDER)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_recipes:
        print(json.dumps(list_post_recipes(), ensure_ascii=False, indent=2))
        return 0
    if args.extra_args and args.extra_args[0] == "--":
        args.extra_args = args.extra_args[1:]
    if not args.model:
        print("[ERROR] --model is required.", file=sys.stderr)
        return 2
    args = _apply_recipe_and_defaults(args)
    if not args.sft_dataset and not args.rl_dataset:
        print("[ERROR] Provide --sft-dataset or --rl-dataset.", file=sys.stderr)
        return 2

    if args.validate_data:
        if args.sft_dataset:
            rep = validate_post_jsonl([Path(p) for p in args.sft_dataset], mode="sft")
            if not rep["ok"]:
                print(json.dumps(rep, ensure_ascii=False, indent=2), file=sys.stderr)
                return 1
        if args.rl_dataset:
            rep = validate_post_jsonl([Path(p) for p in args.rl_dataset], mode="rl")
            if not rep["ok"]:
                print(json.dumps(rep, ensure_ascii=False, indent=2), file=sys.stderr)
                return 1

    plan = build_post_plan(args)
    if args.route in ("rl_sapo", "rl_gspo", "rl_chord") and args.sft_dataset and not args.rl_dataset and (args.launch or args.validate_data):
        convert_sft_jsonl_to_rl([Path(p) for p in args.sft_dataset], Path(args.output_dir) / "rl_converted_dataset.jsonl")

    if args.route in ("rl_sapo", "rl_gspo", "rl_chord") and (args.launch or args.validate_data) and not args.skip_reward_preflight:
        rl_paths = (
            [Path(p) for p in args.rl_dataset]
            if args.rl_dataset
            else [Path(args.output_dir) / "rl_converted_dataset.jsonl"]
        )
        pf_env_keys = ("THINKING_STYLE", "STYLE_WEIGHT", "STYLE_SCOPE")
        prev_env = {k: os.environ.get(k) for k in pf_env_keys}
        try:
            for k in pf_env_keys:
                if k in plan["env"]:
                    os.environ[k] = str(plan["env"][k])
            pf_rep = run_reward_preflight(
                rl_paths,
                args.reward_funcs,
                samples=args.preflight_samples,
                min_gold_echo=args.preflight_min_gold_echo,
            )
        finally:
            for k, old_v in prev_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v
        if not pf_rep["ok"]:
            print(json.dumps(pf_rep, ensure_ascii=False, indent=2), file=sys.stderr)
            return 1
        print("[PREFLIGHT] ok", file=sys.stderr)

    for w in plan["warnings"]:
        print(f"[WARN] {w}", file=sys.stderr)

    if args.print_plan:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    else:
        if plan["merge_cmd"]:
            print("# Prerequisite Merge:")
            print(" ".join(shlex.quote(c) for c in plan["merge_cmd"]))
        env_part = " ".join(f"{k}={shlex.quote(v)}" for k, v in plan["env"].items())
        cmd_part = " ".join(shlex.quote(c) for c in plan["cmd"])
        print(f"{env_part} {cmd_part}")

    if args.launch and not args.dry_run and os.environ.get("DRY_RUN", "0") != "1":
        if shutil.which("megatron") is None:
            print("[ERROR] 'megatron' executable not found in PATH.", file=sys.stderr)
            return 1
        merged_env = os.environ.copy()
        merged_env.update(plan["env"])
        return subprocess.call(plan["cmd"], env=merged_env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
