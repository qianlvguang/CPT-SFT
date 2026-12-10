#!/usr/bin/env python3
"""Unit tests for Stage 2 --recipe presets, ip_fp_suppress ORM, filter_rl_boundary, and eval_caption_rl."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.post.caption_reward_plugins import IPFPSuppressORM, orms as cap_orms
from training.post.eval_caption_rl import evaluate_caption_predictions
from training.post.filter_rl_boundary import filter_fp_rl_dataset
from training.post.launcher import build_post_plan, parse_args
from training.post.reward_guard import get_reward_guard
from training.post.reward_plugins import orms as main_orms
from training.post.reward_preflight import run_reward_preflight
from training.post.rl_recipes import list_post_recipes
from training.post.validate_post_dataset import validate_post_jsonl


class TestRLRecipesAndFPWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        get_reward_guard().reset()

    def test_recipes_and_launcher_override_precedence(self) -> None:
        recipes = list_post_recipes()
        self.assertEqual(
            {r["recipe_id"] for r in recipes},
            {"sft_coldstart", "ip_fp_suppress", "ip_caption_full", "ood_rule_audit"},
        )

        # ip_fp_suppress recipe defaults
        plan = build_post_plan(parse_args([
            "--recipe", "ip_fp_suppress",
            "--model-family", "qwen4_35b_a3b",
            "--gpus", "8",
            "--model", "/mock/qwen4",
            "--sft-dataset", "schema/examples/sft_ip_caption_example.jsonl",
            "--output-dir", "/tmp/out_fp",
            "--vllm-mode", "server",
        ]))
        self.assertEqual(plan["recipe"], "ip_fp_suppress")
        self.assertEqual(plan["route"], "rl_chord")
        self.assertEqual(plan["env"]["THINKING_STYLE"], "sharp_critical")
        self.assertEqual(plan["env"]["REWARD_VERDICT_FLAT_DEADBAND"], "1")
        self.assertEqual(plan["env"]["REWARD_GUARD_ABORT"], "1")
        self.assertEqual(plan["env"]["REWARD_TELEMETRY_PATH"], "/tmp/out_fp/reward_telemetry.jsonl")
        self.assertIn("ip_fp_suppress", plan["cmd"])
        self.assertIn("--chord_sft_dataset", plan["cmd"])

        # Explicit CLI overrides recipe
        over = build_post_plan(parse_args([
            "--recipe", "ip_fp_suppress",
            "--model-family", "qwen4_35b_a3b",
            "--gpus", "8",
            "--model", "/mock/qwen4",
            "--sft-dataset", "schema/examples/sft_ip_caption_example.jsonl",
            "--save-steps", "128",
            "--verdict-flat-deadband", "0.0",
        ]))
        self.assertEqual(over["cmd"][over["cmd"].index("--save_steps") + 1], "128")
        self.assertEqual(over["env"]["REWARD_VERDICT_FLAT_DEADBAND"], "0")

        # sft_coldstart & ood_rule_audit
        sft_plan = build_post_plan(parse_args([
            "--recipe", "sft_coldstart",
            "--model", "/mock/27b",
            "--sft-dataset", "schema/examples/sft_ip_caption_example.jsonl",
        ]))
        self.assertEqual(sft_plan["cmd"][:2], ["megatron", "sft"])

        ood_plan = build_post_plan(parse_args([
            "--recipe", "ood_rule_audit",
            "--model", "/mock/27b",
            "--sft-dataset", "schema/examples/sft_audit_example.jsonl",
        ]))
        self.assertIn("commodity_audit", ood_plan["cmd"])

    def test_ip_fp_suppress_orm_and_telemetry(self) -> None:
        self.assertIn("ip_fp_suppress", cap_orms)
        self.assertIn("ip_fp_suppress", main_orms)

        pf = run_reward_preflight(
            [REPO_ROOT / "schema/examples/sft_ip_caption_example.jsonl"],
            ["ip_fp_suppress"],
        )
        self.assertTrue(pf["ok"])

        sol = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女，绿色花朵发饰。"}'
        c1 = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女，绿色花朵发饰。"}'
        c2 = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "白发少女。"}'
        orm = IPFPSuppressORM()
        with tempfile.TemporaryDirectory() as td:
            t_path = Path(td) / "telem.jsonl"
            with patch.dict(os.environ, {"REWARD_TELEMETRY_PATH": str(t_path), "REWARD_TELEMETRY_EVERY": "1"}):
                scores = orm([c1, c2], [sol, sol])
                self.assertEqual(scores[0], scores[1])
            rec = json.loads(t_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("fp_rate", rec)
            self.assertIn("fn_rate", rec)

    def test_filter_rl_boundary_and_eval_caption_rl(self) -> None:
        ex_path = REPO_ROOT / "schema/examples/sft_ip_caption_example.jsonl"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rollouts_p = td_p / "rollouts.jsonl"
            filtered_p = td_p / "filtered.jsonl"

            # ip_cap_001: 1/2 exact (boundary); ip_cap_002: 1/2 FP (fp_target); ip_cap_003: 1/2 entity confusion
            rollouts = [
                {
                    "sample_id": "ip_cap_001",
                    "completions": [
                        '{"has_ip": true, "entities": ["艾米莉亚", "Re:Zero"], "caption": "银白长发精灵耳少女，绿色花朵发饰，紫白礼服。"}',
                        '{"has_ip": false, "entities": [], "caption": "银白长发精灵耳少女。"}',
                    ],
                },
                {
                    "sample_id": "ip_cap_002",
                    "completions": [
                        '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女。"}',
                        '{"has_ip": false, "entities": [], "caption": "原创银白长发精灵耳少女，金色月牙发冠。"}',
                    ],
                },
                {
                    "sample_id": "ip_cap_003",
                    "completions": [
                        '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女。"}',
                        '{"has_ip": true, "entities": ["芙莉莲", "葬送的芙莉莲"], "caption": "银白双马尾精灵耳少女，绿瞳，魔法使斗篷。"}',
                    ],
                },
            ]
            rollouts_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rollouts) + "\n", encoding="utf-8")

            summary = filter_fp_rl_dataset([ex_path], rollouts_p, filtered_p, target_fp_ratio=0.55)
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["selected_total"], 3)
            self.assertEqual(summary["fp_target"], 1)
            self.assertEqual(summary["entity_confusion_target"], 1)
            self.assertEqual(summary["recall_guard_boundary"], 1)
            self.assertTrue(validate_post_jsonl([filtered_p], mode="sft")["ok"])
            self.assertTrue(run_reward_preflight([filtered_p], ["ip_fp_suppress"])["ok"])

            # eval_caption_rl baseline gate: pass when FP drops & recall holds
            base_p = td_p / "baseline.json"
            base_p.write_text(json.dumps({"overall": {"fanart_fp_rate": 0.5, "std_ip_recall": 1.0, "overall_exact_acc": 0.67}}), encoding="utf-8")

            good_preds = td_p / "good_preds.jsonl"
            good_rows = [
                {"sample_id": "ip_cap_001", "completion": '{"has_ip": true, "entities": ["艾米莉亚", "Re:Zero"], "caption": "银白长发精灵耳少女，绿色花朵发饰，紫白礼服。"}'},
                {"sample_id": "ip_cap_002", "completion": '{"has_ip": false, "entities": [], "caption": "原创银白长发精灵耳少女，金色月牙发冠。"}'},
                {"sample_id": "ip_cap_003", "completion": '{"has_ip": true, "entities": ["芙莉莲", "葬送的芙莉莲"], "caption": "银白双马尾精灵耳少女，绿瞳，魔法使斗篷。"}'},
            ]
            good_preds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in good_rows) + "\n", encoding="utf-8")
            rep_ok = evaluate_caption_predictions([ex_path], good_preds, baseline_path=base_p)
            self.assertTrue(rep_ok["gate_pass"])
            self.assertEqual(rep_ok["delta"]["fanart_fp_delta"], -0.5)

            # fail when recall drops beyond max_recall_drop
            bad_preds = td_p / "bad_preds.jsonl"
            bad_rows = [
                {"sample_id": "ip_cap_001", "completion": '{"has_ip": false, "entities": [], "caption": "白发少女。"}'},
                {"sample_id": "ip_cap_002", "completion": '{"has_ip": false, "entities": [], "caption": "原创银白长发精灵耳少女。"}'},
                {"sample_id": "ip_cap_003", "completion": '{"has_ip": true, "entities": ["芙莉莲", "葬送的芙莉莲"], "caption": "银白双马尾精灵耳少女。"}'},
            ]
            bad_preds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bad_rows) + "\n", encoding="utf-8")
            rep_fail = evaluate_caption_predictions([ex_path], bad_preds, baseline_path=base_p, max_recall_drop=0.015)
            self.assertFalse(rep_fail["gate_pass"])

    def test_shell_dry_run_with_recipe(self) -> None:
        proc = subprocess.run(
            [
                "bash", "training/post/run_post.sh",
                "--recipe", "ip_fp_suppress",
                "--model-family", "qwen4_35b_a3b",
                "--gpus", "8",
                "--model", "/mock/qwen4",
                "--sft-dataset", "schema/examples/sft_ip_caption_example.jsonl",
                "--smoke",
            ],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        self.assertIn("--reward_funcs ip_fp_suppress", proc.stdout)
        self.assertIn("REWARD_VERDICT_FLAT_DEADBAND=1", proc.stdout)
        self.assertIn("THINKING_STYLE=sharp_critical", proc.stdout)
        self.assertIn("REWARD_GUARD_ABORT=1", proc.stdout)
        self.assertIn("--chord_sft_dataset", proc.stdout)


if __name__ == "__main__":
    unittest.main()
