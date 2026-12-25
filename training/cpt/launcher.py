#!/usr/bin/env python3
"""Unified Stage 1 Knowledge-Injection CPT launcher (ms-swift + Megatron LoRA)."""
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

from training.common.profiles import MODEL_PROFILES, resolve_model_profile, validate_topology_and_lora
from training.cpt.validate_dataset import validate_cpt_jsonl


def _parse_bool_override(val: str, default: bool) -> bool:
    if val == "auto":
        return default
    return val.lower() == "true"


def build_cpt_plan(args: argparse.Namespace) -> dict[str, Any]:
    profile = resolve_model_profile(args.model_family)
    gpus = int(args.gpus)
    if gpus not in profile.topologies:
        raise ValueError(f"Unsupported --gpus={gpus} for {profile.family_id}; expected {sorted(profile.topologies)}")
    topo = profile.topologies[gpus]
    preset_id = args.lora_preset or profile.default_cpt_lora_preset
    if preset_id not in profile.cpt_lora_presets:
        raise ValueError(
            f"Unknown CPT --lora-preset={preset_id!r} for {profile.family_id}; "
            f"expected {sorted(profile.cpt_lora_presets)}"
        )
    preset = profile.cpt_lora_presets[preset_id]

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
    if args.ple_cpu_offload == "auto":
        ple_offload = topo.ple_cpu_offload
    else:
        ple_offload = args.ple_cpu_offload == "1"

    if args.target_modules is not None:
        target_modules = tuple(args.target_modules)
        target_regex = None
    elif args.target_regex is not None:
        target_modules = ()
        target_regex = args.target_regex
    else:
        target_modules = preset.target_modules
        target_regex = preset.target_regex

    includes_router = preset.includes_router or ("all-router" in target_modules)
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
        includes_router=includes_router,
        tune_ple_gate=args.tune_ple_gate,
    )

    lora_rank = args.lora_rank if args.lora_rank is not None else preset.lora_rank
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else preset.lora_alpha
    lora_dropout = args.lora_dropout if args.lora_dropout is not None else preset.lora_dropout
    freeze_vit = _parse_bool_override(args.freeze_vit, preset.freeze_vit)
    freeze_aligner = _parse_bool_override(args.freeze_aligner, preset.freeze_aligner)
    freeze_llm = _parse_bool_override(args.freeze_llm, preset.freeze_llm)

    lr = args.lr if args.lr is not None else preset.lr
    min_lr = args.min_lr if args.min_lr is not None else preset.min_lr
    aligner_lr = args.aligner_lr if args.aligner_lr is not None else preset.aligner_lr
    vit_lr = args.vit_lr if args.vit_lr is not None else preset.vit_lr

    if args.optimizer == "dist_muon" and (aligner_lr is not None or vit_lr is not None):
        warnings.append(
            "optimizer=dist_muon does not support --aligner_lr / --vit_lr parameter groups; omitting them automatically."
        )
        aligner_lr = None
        vit_lr = None

    mbs = args.mbs if args.mbs is not None else topo.micro_batch_size
    gbs = args.gbs if args.gbs is not None else topo.global_batch_size
    lr_decay_style = "cosine" if args.smoke else args.lr_decay_style
    if lr_decay_style == "WSD" and args.train_iters is None and args.wsd_decay_iters is None:
        raise ValueError("lr_decay_style=WSD requires --train-iters or --wsd-decay-iters for deterministic cooldown.")

    cuda_devs = args.cuda_visible_devices or ("0,1,2,3" if gpus == 4 else "0,1,2,3,4,5,6,7")
    image_tokens = getattr(args, "image_max_token_num", None)
    if image_tokens is None:
        image_tokens = int(os.environ.get("IMAGE_MAX_TOKEN_NUM", "16384"))
    if image_tokens <= 0:
        raise ValueError("image-max-token-num must be positive")
    if profile.family_id == "qwen38_flash_next" and image_tokens > 4096:
        warnings.append(
            f"IMAGE_MAX_TOKEN_NUM={image_tokens} > 4096 on qwen38_flash_next 4-source caption CPT "
            "significantly increases visual token cost; consider 2048-4096 unless fine-grained OCR requires higher."
        )
    env: dict[str, str] = {
        "CUDA_VISIBLE_DEVICES": cuda_devs,
        "NPROC_PER_NODE": str(gpus),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "IMAGE_MAX_TOKEN_NUM": str(image_tokens),
        "VIDEO_MAX_TOKEN_NUM": "128",
        "FPS_MAX_FRAMES": "16",
    }
    if profile.ple_params_b > 0:
        env["PLE_CPU_OFFLOAD"] = "1" if ple_offload else "0"
        env["NGRAM_EMBEDDING_CPU_OFFLOAD"] = "1" if ple_offload else "0"

    cmd: list[str] = [
        "megatron", "pt",
        "--model", args.model,
        "--dataset", *args.dataset,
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

    modules_to_save: list[str] = list(args.modules_to_save or [])
    if args.tune_ple_gate:
        for m in profile.ple_gate_modules:
            if m not in modules_to_save:
                modules_to_save.append(m)
    if modules_to_save:
        cmd.extend(["--modules_to_save", *modules_to_save])
    if args.adapters:
        cmd.extend(["--adapters", args.adapters])

    cmd.extend([
        "--freeze_llm", "true" if freeze_llm else "false",
        "--freeze_vit", "true" if freeze_vit else "false",
        "--freeze_aligner", "true" if freeze_aligner else "false",
        "--tensor_model_parallel_size", str(tp),
        "--pipeline_model_parallel_size", str(pp),
        "--context_parallel_size", str(cp),
        "--sequence_parallel", "true" if seq_parallel else "false",
        "--use_distributed_optimizer", "true",
        "--recompute_granularity", topo.recompute_granularity,
    ])
    if topo.recompute_method:
        cmd.extend(["--recompute_method", topo.recompute_method])
    if topo.recompute_num_layers is not None:
        cmd.extend(["--recompute_num_layers", str(topo.recompute_num_layers)])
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
        if preset.router_aux_loss_coeff is not None:
            cmd.extend(["--moe_router_aux_loss_coef", str(preset.router_aux_loss_coeff)])

    cmd.extend([
        "--attention_backend", "flash",
        "--gradient_accumulation_fusion", "false",
        "--packing", "true",
        "--padding_free", "true",
        "--max_length", str(args.max_length),
        "--truncation_strategy", "delete",
        "--strict", "true",
        "--micro_batch_size", str(mbs),
        "--global_batch_size", str(gbs),
        "--optimizer", args.optimizer,
        "--lr", f"{lr:g}",
        "--min_lr", f"{min_lr:g}",
        "--weight_decay", str(args.weight_decay),
        "--clip_grad", str(args.clip_grad),
        "--enable_channel_loss", "true",
        "--mtp_num_layers", str(args.mtp_num_layers),
        "--finetune", "true",
        "--save_safetensors", "true",
        "--save_strategy", "steps",
        "--save_steps", str(1000000 if args.smoke else args.save_steps),
        "--save_total_limit", str(args.save_total_limit),
        "--logging_steps", str(args.logging_steps),
    ])
    if not freeze_aligner and aligner_lr is not None:
        cmd.extend(["--aligner_lr", f"{aligner_lr:g}"])
    if not freeze_vit and vit_lr is not None:
        cmd.extend(["--vit_lr", f"{vit_lr:g}"])

    if args.val_dataset:
        cmd.extend(["--val_dataset", *args.val_dataset, "--split_dataset_ratio", "0"])
        if args.eval_steps is not None:
            cmd.extend(["--eval_steps", str(args.eval_steps)])

    if args.smoke:
        cmd.extend(["--train_iters", "10"])
    elif args.train_iters is not None:
        cmd.extend(["--train_iters", str(args.train_iters)])
    else:
        cmd.extend(["--num_train_epochs", str(args.epochs)])

    cmd.extend(["--lr_decay_style", lr_decay_style])
    if lr_decay_style == "WSD":
        wsd_decay = args.wsd_decay_iters if args.wsd_decay_iters is not None else max(1, (args.train_iters or 100) * 15 // 100)
        if args.train_iters is not None:
            cmd.extend(["--lr_decay_iters", str(args.train_iters)])
        cmd.extend([
            "--lr_warmup_fraction", str(args.lr_warmup_fraction),
            "--lr_wsd_decay_iters", str(wsd_decay),
            "--lr_wsd_decay_style", args.wsd_decay_style,
        ])
    else:
        cmd.extend(["--lr_warmup_fraction", str(args.lr_warmup_fraction)])

    if args.extra_args:
        cmd.extend(args.extra_args)

    return {
        "model_family": profile.family_id,
        "gpus": gpus,
        "lora_preset": preset.preset_id,
        "optimizer": args.optimizer,
        "ple_cpu_offload": ple_offload if profile.ple_params_b > 0 else None,
        "warnings": warnings,
        "env": env,
        "cmd": cmd,
    }


def _format_shell(env: dict[str, str], cmd: list[str]) -> str:
    env_part = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    cmd_part = " ".join(shlex.quote(c) for c in cmd)
    return f"{env_part} {cmd_part}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1 Knowledge-Injection CPT Launcher (ms-swift + Megatron LoRA)")
    parser.add_argument("--list-profiles", action="store_true", help="Print all model profiles, topologies, and LoRA presets as JSON.")
    parser.add_argument("--model-family", default="qwen35_27b", help="qwen35_27b | qwen4_35b_a3b | qwen38_flash_next")
    parser.add_argument("--model", default="", help="Base model path or HF ID")
    parser.add_argument("--dataset", nargs="+", default=[], help="CPT JSONL dataset path(s)")
    parser.add_argument("--val-dataset", nargs="*", default=None)
    parser.add_argument("--output-dir", default="./output/cpt")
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
    parser.add_argument("--tune-ple-gate", action="store_true", help="Add PLE gate/projection modules to --modules_to_save.")
    parser.add_argument("--lora-preset", default=None)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument("--target-modules", nargs="+", default=None)
    parser.add_argument("--target-regex", default=None)
    parser.add_argument("--modules-to-save", nargs="*", default=None)
    parser.add_argument("--adapters", default=None)
    parser.add_argument("--freeze-vit", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--freeze-aligner", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--freeze-llm", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--optimizer", default="adam", choices=("adam", "dist_muon"))
    parser.add_argument("--mbs", type=int, default=None)
    parser.add_argument("--gbs", type=int, default=None)
    parser.add_argument("--image-max-token-num", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--aligner-lr", type=float, default=None)
    parser.add_argument("--vit-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--lr-decay-style", default="WSD", choices=("WSD", "cosine", "constant"))
    parser.add_argument("--wsd-decay-iters", type=int, default=None)
    parser.add_argument("--wsd-decay-style", default="linear")
    parser.add_argument("--lr-warmup-fraction", type=float, default=0.04)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-iters", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=64)
    parser.add_argument("--save-total-limit", type=int, default=4)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--mtp-num-layers", type=int, default=0)
    parser.add_argument("--validate-data", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--print-plan", action="store_true")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("extra_args", nargs=argparse.REMAINDER)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_profiles:
        print(json.dumps({k: v.to_dict() for k, v in MODEL_PROFILES.items()}, ensure_ascii=False, indent=2))
        return 0
    if not args.model or not args.dataset:
        print("[ERROR] --model and --dataset are required unless --list-profiles is set.", file=sys.stderr)
        return 2
    if args.extra_args and args.extra_args[0] == "--":
        args.extra_args = args.extra_args[1:]

    if args.validate_data:
        report = validate_cpt_jsonl(
            [Path(p) for p in args.dataset],
            val_paths=[Path(p) for p in args.val_dataset] if args.val_dataset else None,
            max_length=args.max_length,
        )
        if not report["ok"]:
            print(json.dumps(report, ensure_ascii=False, indent=2), file=sys.stderr)
            return 1

    plan = build_cpt_plan(args)
    for w in plan["warnings"]:
        print(f"[WARN] {w}", file=sys.stderr)

    if args.print_plan:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    else:
        print(_format_shell(plan["env"], plan["cmd"]))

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
