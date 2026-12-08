#!/usr/bin/env python3
"""Unit tests for Stage 2 SFT->RL conversion, Post launcher (SFT/GSPO/CHORD), and 6-Axis Commodity Audit rewards."""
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

from training.post.launcher import build_post_plan, parse_args
from training.post.reward_plugins import (
    CommodityAuditORM,
    FormatHygieneORM,
    RefExactOrJsonORM,
    RefTokenF1ORM,
    analyze_rollout_group,
    score_commodity_audit_detail,
)
from training.post.sft_to_rl import convert_sft_jsonl_to_rl
from training.post.validate_post_dataset import validate_post_jsonl


class TestPostSFTToRLAndRewards(unittest.TestCase):
    def test_sft_to_rl_conversion_and_validation(self) -> None:
        sft_ex = REPO_ROOT / "schema/examples/sft_audit_example.jsonl"
        self.assertTrue(validate_post_jsonl([sft_ex], mode="sft")["ok"])
        with tempfile.TemporaryDirectory() as td:
            rl_out = Path(td) / "rl.jsonl"
            summary = convert_sft_jsonl_to_rl([sft_ex], rl_out)
            self.assertEqual(summary["converted"], 3)
            self.assertTrue(validate_post_jsonl([rl_out], mode="rl")["ok"])

    def test_post_launcher_routes_and_guards(self) -> None:
        for route in ("sft", "rl_gspo", "rl_chord"):
            args = parse_args([
                "--route", route,
                "--model-family", "qwen4_35b_a3b",
                "--gpus", "8",
                "--model", "/mock/qwen4",
                "--sft-dataset", "schema/examples/sft_audit_example.jsonl",
                "--emit-merge-cmd", "--cpt-adapter", "/mock/cpt_lora", "--merged-model-dir", "/mock/merged",
            ])
            plan = build_post_plan(args)
            if route == "sft":
                self.assertEqual(plan["cmd"][:2], ["megatron", "sft"])
            else:
                self.assertEqual(plan["cmd"][:2], ["megatron", "rlhf"])
                self.assertIn("--importance_sampling_level", plan["cmd"])
                self.assertEqual(plan["cmd"][plan["cmd"].index("--importance_sampling_level") + 1], "sequence")
            if route == "rl_chord":
                self.assertIn("--chord_sft_dataset", plan["cmd"])
            self.assertIsNotNone(plan["merge_cmd"])

        # Flash-Next 4xB300 colocate must be rejected, server accepted
        with self.assertRaises(ValueError):
            build_post_plan(parse_args([
                "--route", "rl_gspo", "--model-family", "qwen38_flash_next", "--gpus", "4",
                "--model", "/mock/fn", "--sft-dataset", "schema/examples/sft_audit_example.jsonl",
                "--vllm-mode", "colocate",
            ]))
        ok_plan = build_post_plan(parse_args([
            "--route", "rl_gspo", "--model-family", "qwen38_flash_next", "--gpus", "4",
            "--model", "/mock/fn", "--sft-dataset", "schema/examples/sft_audit_example.jsonl",
            "--vllm-mode", "server",
        ]))
        self.assertEqual(ok_plan["cmd"][:2], ["megatron", "rlhf"])

        proc = subprocess.run(
            [
                "bash", "training/post/run_post.sh",
                "--route", "rl_chord", "--model-family", "qwen35_27b", "--gpus", "8",
                "--model", "/mock/27b", "--sft-dataset", "schema/examples/sft_audit_example.jsonl", "--smoke",
            ],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        self.assertIn("megatron rlhf", proc.stdout)

    def test_commodity_audit_6_axis_and_anti_hacking(self) -> None:
        gold = (
            '<think>\n1. 商品载体观察：黑色手提包。\n2. 图案提取：正面见BrandX徽标。\n'
            '3. 规则核对：无授权，命中R1。\n4. 结论：判定侵权风险。\n</think>\n'
            '{"verdict": "risk", "entities": ["BrandX"], "rules": ["R1"], '
            '"bboxes": [[100, 200, 300, 400]], "evidence_source": "image", "reason": "包盖中央有BrandX徽标。"}'
        )
        meta = {"thinking_mode": "on", "difficulty": "medium", "visual_present": True, "allowed_rules": ["R1", "R2"], "require_json": True}

        exact = score_commodity_audit_detail(gold, gold, meta=meta)
        abstain = score_commodity_audit_detail(
            '<think>1. 商品观察 2. 图案提取 3. 规则核对 4. 结论：证据不足。</think>{"verdict": "abstain", "entities": [], "rules": [], "bboxes": [], "evidence_source": "none", "reason": "需人工复核"}',
            gold, meta=meta,
        )
        fp = score_commodity_audit_detail(
            '<think>1. 商品观察 2. 图案提取 3. 规则核对 4. 结论：侵权。</think>{"verdict": "risk", "entities": ["BrandX"], "rules": ["R1"], "bboxes": [], "evidence_source": "image", "reason": "侵权"}',
            '{"verdict": "safe", "entities": [], "rules": ["R4"], "bboxes": [], "evidence_source": "both", "reason": "无标"}',
            meta={"thinking_mode": "on", "difficulty": "medium", "visual_present": False, "image_text_conflict": True},
        )
        fn = score_commodity_audit_detail(
            '<think>1. 商品观察 2. 图案提取 3. 规则核对 4. 结论：合规。</think>{"verdict": "safe", "entities": ["BrandX"], "rules": ["R1"], "bboxes": [[100, 200, 300, 400]], "evidence_source": "image", "reason": "合规"}',
            gold, meta=meta,
        )
        self.assertGreater(exact["score"], 0.70)
        self.assertGreater(abstain["score"], fn["score"])
        self.assertLess(fp["score"], 0.0)
        self.assertLess(fn["score"], 0.0)
        self.assertEqual(fp["penalties"]["visual_hallucination"], -0.25)
        self.assertEqual(fp["penalties"]["strong_prior_trap"], -0.15)

        # Think-Answer contradiction penalty
        contradict = score_commodity_audit_detail(
            '<think>1. 商品观察 2. 规则核对 3. 结论：完全合规，无侵权风险。</think>{"verdict": "risk", "entities": ["BrandX"], "rules": ["R1"], "bboxes": [[100, 200, 300, 400]], "evidence_source": "image", "reason": "侵权"}',
            gold, meta=meta,
        )
        self.assertEqual(contradict["penalties"]["contradiction"], -0.20)

        # Repetition-padded <think> crushed
        padded = score_commodity_audit_detail(
            "<think>" + ("重复填充废话测试词汇 " * 30) + "</think>" + gold.split("</think>")[1],
            gold, meta=meta,
        )
        self.assertLess(padded["penalties"]["repetition"], 0.0)

        # Group monitor detects always-abstain & zero-advantage
        mon = analyze_rollout_group([abstain, abstain, abstain])
        self.assertIn("always_abstain_collapse", mon["alerts"])
        self.assertIn("zero_advantage_group", mon["alerts"])

        # Composable ORMs
        self.assertEqual(len(CommodityAuditORM()([gold], [gold], meta=[meta])), 1)
        self.assertEqual(RefExactOrJsonORM()(["abc"], ["abc"]), [1.0])
        self.assertGreater(RefTokenF1ORM()(["商品合规放行"], ["商品合规"]), [0.5])
        self.assertEqual(FormatHygieneORM()(["<think>ok</think>ans", "<|im_start|>bad"]), [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
