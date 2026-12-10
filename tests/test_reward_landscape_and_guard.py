#!/usr/bin/env python3
"""Unit tests for v4.3.0 tiered rewards, implicit </think>, preflight gate, RewardGuard, and deadband."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.post.caption_reward_plugins import IPCaptionRLORM, score_ip_caption_detail
from training.post.launcher import build_post_plan, main as launcher_main, parse_args
from training.post.reward_guard import RewardCollapseError, apply_deadband, get_reward_guard
from training.post.reward_plugins import FormatHygieneORM, score_commodity_audit_detail
from training.post.reward_preflight import run_reward_preflight
from training.post.validate_post_dataset import validate_post_jsonl


class TestRewardLandscapeAndGuard(unittest.TestCase):
    def setUp(self) -> None:
        get_reward_guard().reset()

    def test_caption_tiering_and_stacked_penalties_floor(self) -> None:
        gold = '{"has_ip": false, "entities": [], "caption": "原创银白长发精灵耳少女，头戴金色发冠。"}'
        meta = {
            "has_ip": False,
            "entities": [],
            "fanart_trap": True,
            "confusable_entities": ["艾米莉亚"],
            "thinking_style": "sharp_critical",
            "require_json": True,
        }
        junk = score_ip_caption_detail("好的", gold, meta=meta)
        self.assertEqual(junk["tier"], 0)
        self.assertLessEqual(junk["score"], -0.90)

        fmt_break = score_ip_caption_detail("原创银白长发精灵耳少女，头戴金色发冠。", gold, meta=meta)
        self.assertEqual(fmt_break["tier"], 0)

        no_verdict_json = score_ip_caption_detail('{"caption": "银白长发精灵耳少女，绿色花朵发饰。"}', gold, meta=meta)
        self.assertEqual(no_verdict_json["tier"], 0)
        self.assertGreater(no_verdict_json["score"], junk["score"])

        # Hard-neg confident FP with stacked penalties still stays in Tier 1 (>= -0.85 > junk)
        stacked_fp = (
            "<think>卧槽，一眼假。</think>"
            '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "一眼假，这就是艾米莉亚，绿色花朵发饰。"}'
        )
        fp_res = score_ip_caption_detail(stacked_fp, gold, meta=meta)
        self.assertEqual(fp_res["tier"], 1)
        self.assertGreaterEqual(fp_res["score"], -0.85)
        self.assertGreater(fp_res["score"], junk["score"])

    def test_commodity_tiering(self) -> None:
        gold = '{"verdict": "risk", "entities": ["BrandX"], "rules": ["R1"], "bboxes": [], "evidence_source": "image", "reason": "有BrandX标。"}'
        meta = {"require_json": True}
        junk = score_commodity_audit_detail("好的", gold, meta=meta)
        self.assertEqual(junk["tier"], 0)
        self.assertLessEqual(junk["score"], -0.90)

        fn = score_commodity_audit_detail(
            '{"verdict": "safe", "entities": [], "rules": [], "bboxes": [], "evidence_source": "image", "reason": "合规"}',
            gold,
            meta=meta,
        )
        self.assertEqual(fn["tier"], 1)
        self.assertGreaterEqual(fn["score"], -0.85)

    def test_implicit_open_think_both_plugins(self) -> None:
        cap_gold = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女，绿色花朵发饰。"}'
        cap_res = score_ip_caption_detail(
            "1. 观察特征：银白长发精灵耳绿色花朵发饰。结论：包含已知IP艾米莉亚。</think>" + cap_gold,
            cap_gold,
            meta={"has_ip": True, "entities": ["艾米莉亚"], "thinking_mode": "on"},
        )
        self.assertEqual(cap_res["penalties"]["control_token"], 0.0)

        aud_gold = '{"verdict": "risk", "entities": ["BrandX"], "rules": ["R1"], "bboxes": [], "evidence_source": "image", "reason": "侵权"}'
        aud_res = score_commodity_audit_detail(
            "1. 商品观察。结论：侵权风险。</think>" + aud_gold,
            aud_gold,
            meta={"thinking_mode": "on"},
        )
        self.assertEqual(aud_res["penalties"]["control_token"], 0.0)
        self.assertEqual(FormatHygieneORM()(["推理</think>答案"]), [1.0])

    def test_preflight_gate(self) -> None:
        cap_rep = run_reward_preflight(
            [REPO_ROOT / "schema/examples/sft_ip_caption_example.jsonl"],
            ["ip_caption_rl"],
        )
        self.assertTrue(cap_rep["ok"])
        self.assertGreaterEqual(cap_rep["results"][0]["means"]["gold_echo"], 0.5)

        aud_rep = run_reward_preflight(
            [REPO_ROOT / "schema/examples/sft_audit_example.jsonl"],
            ["commodity_audit"],
        )
        self.assertTrue(aud_rep["ok"])

        skip_rep = run_reward_preflight(
            [REPO_ROOT / "schema/examples/sft_ip_caption_example.jsonl"],
            ["ref_token_f1"],
        )
        self.assertTrue(skip_rep["ok"])
        self.assertTrue(skip_rep["results"][0]["skipped"])

        # v1-style plain-text assistant must fail preflight with contract hint
        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "v1_bad.jsonl"
            rows = [
                {
                    "sample_id": f"bad_{i}",
                    "messages": [
                        {"role": "user", "content": "请描述这张图"},
                        {"role": "assistant", "content": "银白长发精灵耳少女，身穿紫白礼服。"},
                    ],
                    "meta": {"has_ip": True, "entities": ["艾米莉亚"], "require_json": False},
                }
                for i in range(3)
            ]
            bad_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            bad_rep = run_reward_preflight([bad_path], ["ip_caption_rl"])
            self.assertFalse(bad_rep["ok"])
            self.assertTrue(any("contract" in h for h in bad_rep["results"][0]["hints"]))

    def test_guard_alerts_abort_telemetry_and_deadband(self) -> None:
        guard = get_reward_guard()
        with patch.dict(os.environ, {"REWARD_GUARD_PATIENCE": "3", "REWARD_GUARD_ABORT": "0"}):
            self.assertEqual(guard.observe("t", [0.1, 0.1], [50, 50]), [])
            self.assertEqual(guard.observe("t", [0.1, 0.1], [50, 50]), [])
            self.assertIn("zero_variance", guard.observe("t", [0.1, 0.1], [50, 50]))

        guard.reset()
        with patch.dict(os.environ, {"REWARD_GUARD_PATIENCE": "2", "REWARD_GUARD_ABORT": "1"}):
            guard.observe("t", [0.1, 0.1], [50, 50])
            with self.assertRaises(RewardCollapseError):
                guard.observe("t", [0.1, 0.1], [50, 50])

        guard.reset()
        with tempfile.TemporaryDirectory() as td:
            t_path = Path(td) / "telem.jsonl"
            with patch.dict(
                os.environ,
                {
                    "REWARD_GUARD_BASELINE": "2",
                    "REWARD_GUARD_PATIENCE": "2",
                    "REWARD_GUARD_LEN_RATIO": "0.35",
                    "REWARD_TELEMETRY_PATH": str(t_path),
                    "REWARD_TELEMETRY_EVERY": "1",
                },
            ):
                guard.observe("l", [0.1, 0.8], [200, 200])
                guard.observe("l", [0.1, 0.8], [200, 200])
                guard.observe("l", [0.1, 0.8], [40, 40])
                alerts = guard.observe("l", [0.1, 0.8], [40, 40])
                self.assertIn("length_collapse", alerts)
            self.assertTrue(t_path.is_file())
            self.assertGreaterEqual(len(t_path.read_text(encoding="utf-8").splitlines()), 4)

        # Group-aware deadband & verdict-flat deadband
        self.assertEqual(apply_deadband([0.1, 0.1004, 0.0998, 0.1]), [0.1001, 0.1001, 0.1001, 0.1001])
        self.assertEqual(apply_deadband([0.1, 0.5]), [0.1, 0.5])
        grouped = apply_deadband([0.1, 0.1002, 0.3, 0.9], group_keys=["a", "a", "b", "b"])
        self.assertEqual(grouped[0], grouped[1])
        self.assertEqual(grouped[2:], [0.3, 0.9])

        with patch.dict(os.environ, {"REWARD_VERDICT_FLAT_DEADBAND": "1.0"}):
            flat_v = apply_deadband([0.8, 0.9], group_keys=["g", "g"], verdict_scores=[1.0, 1.0])
            self.assertEqual(flat_v[0], flat_v[1])
            diff_v = apply_deadband([0.8, 0.9], group_keys=["g", "g"], verdict_scores=[1.0, -0.5])
            self.assertEqual(diff_v, [0.8, 0.9])
        self.assertEqual(apply_deadband([0.8, 0.9], group_keys=["g", "g"], verdict_scores=[1.0, 1.0]), [0.8, 0.9])

        # nl_proxy_dominated alert (warn-only, never raises even with ABORT=1)
        guard.reset()
        with patch.dict(
            os.environ,
            {"REWARD_GUARD_PROXY_WINDOW": "3", "REWARD_GUARD_PROXY_RATE": "0.8", "REWARD_GUARD_ABORT": "1"},
        ):
            guard.observe("p", [0.8, 0.9], [100, 100], group_keys=["g", "g"], verdict_scores=[1.0, 1.0])
            guard.observe("p", [0.8, 0.9], [100, 100], group_keys=["g", "g"], verdict_scores=[1.0, 1.0])
            p_alerts = guard.observe("p", [0.8, 0.9], [100, 100], group_keys=["g", "g"], verdict_scores=[1.0, 1.0])
            self.assertIn("nl_proxy_dominated", p_alerts)

        # IPCaptionRLORM on identical junk -> equal scores; verdict-flat deadband=1.0 -> equal scores
        guard.reset()
        orm = IPCaptionRLORM()
        junk_scores = orm(["好的"] * 4, ['{"has_ip": true, "entities": ["艾米莉亚"], "caption": "x"}'] * 4)
        self.assertEqual(len(set(junk_scores)), 1)

        guard.reset()
        sol = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女，绿色花朵发饰。"}'
        c1 = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女，绿色花朵发饰。"}'
        c2 = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "白发少女。"}'
        with patch.dict(os.environ, {"REWARD_VERDICT_FLAT_DEADBAND": "1.0"}):
            vf_scores = orm([c1, c2], [sol, sol])
            self.assertEqual(vf_scores[0], vf_scores[1])

    def test_launcher_preflight_guard_and_validate_lint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "v1_bad.jsonl"
            rows = [
                {
                    "sample_id": f"bad_{i}",
                    "messages": [
                        {"role": "user", "content": "请描述这张图"},
                        {"role": "assistant", "content": "银白长发精灵耳少女。"},
                    ],
                    "meta": {"has_ip": True, "entities": ["艾米莉亚"], "require_json": False},
                }
                for i in range(2)
            ]
            bad_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            rc_bad = launcher_main([
                "--route", "rl_gspo", "--model", "/mock/27b",
                "--sft-dataset", str(bad_path), "--output-dir", td,
                "--validate-data", "--reward-funcs", "ip_caption_rl",
            ])
            self.assertEqual(rc_bad, 1)

            rc_ok = launcher_main([
                "--route", "rl_gspo", "--model", "/mock/27b",
                "--sft-dataset", str(REPO_ROOT / "schema/examples/sft_ip_caption_example.jsonl"),
                "--output-dir", td, "--validate-data", "--reward-funcs", "ip_caption_rl",
            ])
            self.assertEqual(rc_ok, 0)

            # validate_post_dataset solution_contract_mismatch lint
            lint_bad = Path(td) / "lint_bad.jsonl"
            lint_bad.write_text(
                json.dumps({
                    "sample_id": "l1",
                    "messages": [{"role": "user", "content": "q"}],
                    "solution": "纯文本无JSON",
                    "meta": {"require_json": True},
                }, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            vrep = validate_post_jsonl([lint_bad], mode="rl")
            self.assertFalse(vrep["ok"])
            self.assertEqual(vrep["errors"][0]["code"], "solution_contract_mismatch")

        plan = build_post_plan(parse_args([
            "--route", "rl_chord",
            "--model-family", "qwen4_35b_a3b",
            "--gpus", "8",
            "--model", "/mock/qwen4",
            "--sft-dataset", "schema/examples/sft_ip_caption_example.jsonl",
            "--reward-guard-abort", "true",
            "--reward-telemetry-path", "/tmp/t.jsonl",
            "--reward-guard-patience", "50",
            "--verdict-flat-deadband", "1.0",
            "--save-steps", "1536",
            "--vllm-mode", "colocate",
            "--vllm-gpu-memory-utilization", "0.3",
        ]))
        self.assertEqual(plan["env"]["REWARD_GUARD_ABORT"], "1")
        self.assertEqual(plan["env"]["REWARD_TELEMETRY_PATH"], "/tmp/t.jsonl")
        self.assertEqual(plan["env"]["REWARD_GUARD_PATIENCE"], "50")
        self.assertEqual(plan["env"]["REWARD_VERDICT_FLAT_DEADBAND"], "1")
        self.assertTrue(any("save_steps" in w for w in plan["warnings"]))
        self.assertTrue(any("KV" in w for w in plan["warnings"]))


if __name__ == "__main__":
    unittest.main()
