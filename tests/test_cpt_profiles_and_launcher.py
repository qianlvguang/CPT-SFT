#!/usr/bin/env python3
"""Unit tests for Stage 1 CPT profiles, B300 topologies, LoRA presets, and inspect_lora_targets."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.inspect_lora_targets import inspect_names
from training.common.profiles import MODEL_PROFILES, resolve_model_profile, validate_topology_and_lora
from training.cpt.launcher import build_cpt_plan, parse_args


class TestCPTProfilesAndLauncher(unittest.TestCase):
    def test_all_models_gpus_and_presets_build_valid_plans(self) -> None:
        for family, profile in MODEL_PROFILES.items():
            for gpus in (4, 8):
                for preset_id in profile.cpt_lora_presets:
                    args = parse_args([
                        "--model-family", family,
                        "--gpus", str(gpus),
                        "--lora-preset", preset_id,
                        "--model", f"/mock/{family}",
                        "--dataset", "schema/examples/cpt_text_example.jsonl",
                        "--train-iters", "100",
                    ])
                    plan = build_cpt_plan(args)
                    cmd = plan["cmd"]
                    self.assertEqual(cmd[:2], ["megatron", "pt"])
                    self.assertIn("--tuner_type", cmd)
                    self.assertEqual(cmd[cmd.index("--tuner_type") + 1], "lora")
                    if profile.num_experts == 0:
                        self.assertNotIn("--expert_model_parallel_size", cmd)
                        self.assertNotIn("PLE_CPU_OFFLOAD", plan["env"])
                    else:
                        self.assertIn("--expert_model_parallel_size", cmd)
                        self.assertIn("PLE_CPU_OFFLOAD", plan["env"])
                        self.assertIn("NGRAM_EMBEDDING_CPU_OFFLOAD", plan["env"])
                    self.assertFalse("--target_modules" in cmd and "--target_regex" in cmd)

    def test_topology_and_lora_guardrails(self) -> None:
        p27 = resolve_model_profile("qwen35_27b")
        with self.assertRaises(ValueError):
            validate_topology_and_lora(
                p27, gpus=8, tp=8, pp=1, ep=1, etp=1, cp=1,
                sequence_parallel=True, decoder_first_pipeline_num_layers=None,
                ple_cpu_offload=False, target_modules=("all-linear",), target_regex=None,
            )
        with self.assertRaises(ValueError):
            validate_topology_and_lora(
                p27, gpus=8, tp=2, pp=1, ep=1, etp=1, cp=1,
                sequence_parallel=True, decoder_first_pipeline_num_layers=None,
                ple_cpu_offload=False, target_modules=("all-linear",), target_regex=None,
                tune_ple_gate=True,
            )

        p35 = resolve_model_profile("qwen4_35b_a3b")
        with self.assertRaises(ValueError):
            validate_topology_and_lora(
                p35, gpus=8, tp=4, pp=1, ep=2, etp=1, cp=1,
                sequence_parallel=True, decoder_first_pipeline_num_layers=None,
                ple_cpu_offload=True, target_modules=("all-linear",), target_regex=None,
            )

        pfn = resolve_model_profile("qwen38_flash_next")
        with self.assertRaises(ValueError):
            validate_topology_and_lora(
                pfn, gpus=4, tp=1, pp=1, ep=4, etp=1, cp=1,
                sequence_parallel=False, decoder_first_pipeline_num_layers=None,
                ple_cpu_offload=False, target_modules=("all-linear",), target_regex=None,
            )

    def test_dist_muon_omits_aligner_and_vit_lr(self) -> None:
        args = parse_args([
            "--model-family", "qwen4_35b_a3b",
            "--gpus", "8",
            "--optimizer", "dist_muon",
            "--tune-ple-gate",
            "--model", "/mock/qwen4",
            "--dataset", "schema/examples/cpt_text_example.jsonl",
            "--train-iters", "50",
        ])
        plan = build_cpt_plan(args)
        self.assertNotIn("--aligner_lr", plan["cmd"])
        self.assertNotIn("--vit_lr", plan["cmd"])
        self.assertIn("--modules_to_save", plan["cmd"])
        self.assertTrue(any("dist_muon" in w for w in plan["warnings"]))

    def test_wsd_requires_iters_or_decay_iters(self) -> None:
        args = parse_args([
            "--model-family", "qwen35_27b",
            "--model", "/mock/27b",
            "--dataset", "schema/examples/cpt_text_example.jsonl",
            "--lr-decay-style", "WSD",
        ])
        with self.assertRaises(ValueError):
            build_cpt_plan(args)

    def test_shell_dry_run_and_inspect_lora_targets(self) -> None:
        proc = subprocess.run(
            [
                "bash", "training/cpt/run_cpt.sh",
                "--model-family", "qwen38_flash_next", "--gpus", "4",
                "--model", "/mock/fn", "--dataset", "schema/examples/cpt_text_example.jsonl",
                "--smoke", "--print-plan",
            ],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["env"]["PLE_CPU_OFFLOAD"], "1")
        self.assertNotIn("--decoder_first_pipeline_num_layers", plan["cmd"])

        names = [
            "module.decoder.layers.0.linear_attn.in_proj_qkv",
            "module.decoder.layers.0.linear_attn.out_proj",
            "module.decoder.layers.3.self_attention.linear_qkv",
            "module.decoder.layers.0.mlp.shared_expert.linear_fc1",
            "module.decoder.layers.0.mlp.experts.0.linear_fc1",
            "module.decoder.layers.0.mlp.router",
            "module.decoder.layers.1.ple.ngram_embedding",
        ]
        p35 = resolve_model_profile("qwen4_35b_a3b")
        res = inspect_names(names, target_regex=p35.cpt_lora_presets["shared_and_attn"].target_regex)
        self.assertTrue(res["ok"])
        self.assertEqual(res["counts_by_subsystem"].get("routed_expert", 0), 0)
        self.assertEqual(res["counts_by_subsystem"].get("router", 0), 0)

    def test_qwen38_image_token_warning(self) -> None:
        args_hi = parse_args([
            "--model-family", "qwen38_flash_next",
            "--gpus", "8",
            "--model", "/mock/fn",
            "--dataset", "schema/examples/cpt_multimodal_example.jsonl",
            "--image-max-token-num", "8192",
            "--train-iters", "50",
        ])
        plan_hi = build_cpt_plan(args_hi)
        self.assertTrue(any("IMAGE_MAX_TOKEN_NUM=8192" in w for w in plan_hi["warnings"]))

        args_ok = parse_args([
            "--model-family", "qwen38_flash_next",
            "--gpus", "8",
            "--model", "/mock/fn",
            "--dataset", "schema/examples/cpt_multimodal_example.jsonl",
            "--image-max-token-num", "2048",
            "--train-iters", "50",
        ])
        plan_ok = build_cpt_plan(args_ok)
        self.assertFalse(any("IMAGE_MAX_TOKEN_NUM=" in w for w in plan_ok["warnings"]))


if __name__ == "__main__":
    unittest.main()
