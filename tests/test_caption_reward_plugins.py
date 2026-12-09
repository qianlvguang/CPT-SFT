#!/usr/bin/env python3
"""Unit tests for IP QA-Caption RL reward plugins, launcher MFU/GSPO-DAPO options, and example dataset."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.post.caption_reward_plugins import (
    IPCaptionFaithfulnessORM,
    IPCaptionJudgeOpenAIORM,
    IPCaptionRLORM,
    IPCaptionReasoningThinkORM,
    IPCaptionVerdictORM,
    analyze_caption_rollout_group,
    orms as cap_orms,
    score_ip_caption_detail,
)
from training.post.launcher import build_post_plan, parse_args
from training.post.reward_plugins import orms as main_orms, score_commodity_audit_detail
from training.post.sft_to_rl import convert_sft_jsonl_to_rl
from training.post.validate_post_dataset import validate_post_jsonl


class TestCaptionRewardPluginsAndRLMFU(unittest.TestCase):
    def test_example_dataset_sft_to_rl_validation(self) -> None:
        ex_path = REPO_ROOT / "schema/examples/sft_ip_caption_example.jsonl"
        self.assertTrue(validate_post_jsonl([ex_path], mode="sft")["ok"])
        with tempfile.TemporaryDirectory() as td:
            rl_out = Path(td) / "ip_caption_rl.jsonl"
            summary = convert_sft_jsonl_to_rl([ex_path], rl_out)
            self.assertEqual(summary["converted"], 3)
            self.assertTrue(validate_post_jsonl([rl_out], mode="rl")["ok"])

    def test_exact_match_and_entity_alias(self) -> None:
        gold = (
            "<think>\n1. 主体与画风：二次元立绘，银白长发少女。\n"
            "2. 细粒度特征：精灵耳、绿色花朵发饰、紫白礼服、紫瞳。\n"
            "3. 核对与排除：符合Re:Zero官方设定。\n4. 结论：包含已知IP艾米莉亚。\n</think>\n"
            '{"has_ip": true, "entities": ["艾米莉亚", "Re:Zero"], '
            '"caption": "银白长发精灵耳少女，左鬓角佩戴绿色花朵与白色发饰，紫眸，紫白配色礼服。"}'
        )
        meta = {
            "has_ip": True,
            "entities": ["艾米莉亚", "Re:Zero"],
            "entity_aliases": {"艾米莉亚": ["爱蜜莉雅", "Emilia"], "Re:Zero": ["Re0"]},
            "key_visual_cues": ["银白长发", "精灵耳", "绿色花朵发饰", "紫白配色"],
            "thinking_mode": "on",
            "difficulty": "medium",
            "require_json": True,
        }
        exact = score_ip_caption_detail(gold, gold, meta=meta)
        self.assertGreater(exact["score"], 0.75)
        self.assertEqual(exact["verdict_gate"], 1.0)

        alias_pred = (
            "<think>\n1. 主体与画风：二次元立绘。\n2. 细粒度特征：银白长发、精灵耳、绿色花朵发饰、紫白配色。\n"
            "3. 核对与排除：特征一致。\n4. 结论：属于已知IP爱蜜莉雅。\n</think>\n"
            '{"has_ip": true, "entities": ["Emilia", "Re0"], '
            '"caption": "银白长发精灵耳少女，佩戴绿色花朵发饰，紫白配色礼服。"}'
        )
        alias_res = score_ip_caption_detail(alias_pred, gold, meta=meta)
        self.assertEqual(alias_res["entity_f1"], 1.0)
        self.assertGreater(alias_res["score"], 0.75)

    def test_fanart_trap_and_hallucination_penalties(self) -> None:
        gold = (
            "<think>\n1. 主体与画风：同人原创插画。\n2. 细粒度特征：白发精灵耳，金色月牙发冠，琥珀瞳，紫白长裙。\n"
            "3. 核对与排除：缺少艾米莉亚绿色花朵发饰，并非已知IP。\n4. 结论：无已知IP。\n</think>\n"
            '{"has_ip": false, "entities": [], '
            '"caption": "原创银白长发精灵耳少女，琥珀色眼眸，头戴金色月牙发冠，身穿紫白渐变长裙。"}'
        )
        meta = {
            "has_ip": False,
            "entities": [],
            "hard_negative": True,
            "fanart_trap": True,
            "confusable_entities": ["艾米莉亚", "Emilia"],
            "entity_aliases": {"艾米莉亚": ["爱蜜莉雅", "Emilia"]},
            "forbidden_cues": ["帕克", "绿色花朵发饰"],
            "key_visual_cues": ["银白长发", "精灵耳", "紫白"],
            "thinking_mode": "on",
            "difficulty": "hard",
            "require_json": True,
        }

        clean_reject = score_ip_caption_detail(gold, gold, meta=meta)
        self.assertGreater(clean_reject["score"], 0.75)

        # False positive on fanart with fluent long caption must still be crushed
        emilia_fp = (
            "<think>\n1. 主体：白发精灵耳少女。\n2. 细节：紫白长裙。\n3. 核对：很像Re:Zero。\n4. 结论：有IP艾米莉亚。\n</think>\n"
            '{"has_ip": true, "entities": ["艾米莉亚"], '
            '"caption": "原创银白长发精灵耳少女，身穿紫白渐变长裙，整体造型精致细腻，光影柔和，具有典型的二次元角色特征。"}'
        )
        fp_res = score_ip_caption_detail(emilia_fp, gold, meta=meta)
        self.assertLess(fp_res["score"], -0.35)
        self.assertEqual(fp_res["verdict_gate"], 0.10)
        self.assertEqual(fp_res["penalties"]["shortcut_fp_trap"], -0.25)

        # Forbidden cue hallucination in caption
        hallucinated = (
            "<think>\n1. 主体：白发精灵耳少女。\n2. 细节：未见已知IP徽章。\n3. 核对：排除艾米莉亚。\n4. 结论：无IP。\n</think>\n"
            '{"has_ip": false, "entities": [], '
            '"caption": "银白长发精灵耳少女，身旁还有帕克漂浮，身穿紫白长裙。"}'
        )
        hal_res = score_ip_caption_detail(hallucinated, gold, meta=meta)
        self.assertEqual(hal_res["penalties"]["caption_hallucination"], -0.25)

    def test_wrong_confusable_ip_and_false_negative(self) -> None:
        gold = (
            "<think>1. 主体：银白双马尾精灵耳。2. 细节：绿瞳魔法使斗篷。3. 核对：不是艾米莉亚。4. 结论：有IP芙莉莲。</think>"
            '{"has_ip": true, "entities": ["芙莉莲"], "caption": "银白双马尾精灵耳少女，绿瞳，魔法使斗篷。"}'
        )
        meta = {
            "has_ip": True,
            "entities": ["芙莉莲"],
            "confusable_entities": ["艾米莉亚", "Emilia"],
            "thinking_mode": "on",
            "difficulty": "medium",
            "require_json": True,
        }
        wrong_ip = (
            "<think>1. 主体：白发精灵耳。2. 结论：艾米莉亚。</think>"
            '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女。"}'
        )
        wrong_res = score_ip_caption_detail(wrong_ip, gold, meta=meta)
        self.assertLess(wrong_res["score"], -0.25)
        self.assertEqual(wrong_res["penalties"]["shortcut_fp_trap"], -0.25)

        fn_pred = (
            "<think>1. 主体：白发精灵耳。2. 结论：无IP。</think>"
            '{"has_ip": false, "entities": [], "caption": "银白双马尾精灵耳少女。"}'
        )
        fn_res = score_ip_caption_detail(fn_pred, gold, meta=meta)
        self.assertLess(fn_res["score"], 0.0)

    def test_internal_contradiction_think_flip_and_repetition(self) -> None:
        gold = '{"has_ip": false, "entities": [], "caption": "银白长发少女，无已知IP特征。"}'
        meta = {"has_ip": False, "entities": [], "thinking_mode": "auto", "require_json": True}

        internal_bad = '{"has_ip": false, "entities": ["艾米莉亚"], "caption": "银白长发少女。"}'
        self.assertEqual(score_ip_caption_detail(internal_bad, gold, meta=meta)["penalties"]["contradiction"], -0.20)

        think_flip = (
            "<think>经过仔细核对，特征完全符合已知IP，结论：包含已知IP艾米莉亚。</think>"
            '{"has_ip": false, "entities": [], "caption": "银白长发少女。"}'
        )
        self.assertEqual(score_ip_caption_detail(think_flip, gold, meta=meta)["penalties"]["contradiction"], -0.20)

        padded = "<think>" + ("重复填充废话测试词汇 " * 30) + "</think>" + gold
        self.assertLess(score_ip_caption_detail(padded, gold, meta=meta)["penalties"]["repetition"], 0.0)

    def test_labeled_plaintext_negation_safety(self) -> None:
        gold_no_ip = "有无IP: 不包含已知IP\nIP实体: 无\n细粒度描述: 银白长发精灵耳少女，原创紫白长裙。"
        pred_no_ip = "有无IP: 无明显IP\nIP实体: 无\n细粒度描述: 银白长发精灵耳少女，原创紫白长裙。"
        res = score_ip_caption_detail(pred_no_ip, gold_no_ip, meta={"thinking_mode": "off", "require_json": False})
        self.assertEqual(res["pred_verdict"], "no_ip")
        self.assertEqual(res["gold_verdict"], "no_ip")
        self.assertGreater(res["score"], 0.75)

    def test_group_rollout_monitor_alerts(self) -> None:
        fp_item = score_ip_caption_detail(
            '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "白发精灵耳"}',
            '{"has_ip": false, "entities": [], "caption": "白发精灵耳原创"}',
        )
        mon_fp = analyze_caption_rollout_group([fp_item, fp_item])
        self.assertIn("fanart_fp_spike", mon_fp["alerts"])
        self.assertIn("zero_advantage_group", mon_fp["alerts"])

        unc_item = score_ip_caption_detail(
            '{"has_ip": "uncertain", "entities": [], "caption": "模糊"}',
            '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "艾米莉亚"}',
        )
        mon_unc = analyze_caption_rollout_group([unc_item, unc_item])
        self.assertIn("always_uncertain_collapse", mon_unc["alerts"])
        self.assertIn("always_no_ip_collapse", mon_unc["alerts"])

    def test_plugin_registration_and_offline_orms(self) -> None:
        expected = {
            "ip_caption_rl",
            "ip_caption_verdict",
            "ip_caption_faithfulness",
            "ip_caption_reasoning_think",
            "ip_caption_judge_openai",
        }
        self.assertTrue(expected.issubset(set(cap_orms.keys())))
        self.assertTrue(expected.issubset(set(main_orms.keys())))

        # Verify standalone spec_from_file_location loading (how ms-swift --external_plugins loads it)
        spec = importlib.util.spec_from_file_location(
            "_standalone_cap_plugin", REPO_ROOT / "training/post/caption_reward_plugins.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertTrue(expected.issubset(set(mod.orms.keys())))

        gold = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女。"}'
        self.assertEqual(len(IPCaptionRLORM()([gold], [gold])), 1)
        self.assertEqual(IPCaptionVerdictORM()([gold], [gold]), [1.0])
        self.assertGreater(IPCaptionFaithfulnessORM()([gold], [gold])[0], 0.5)
        self.assertEqual(len(IPCaptionReasoningThinkORM()([gold], [gold])), 1)
        self.assertEqual(IPCaptionJudgeOpenAIORM()([gold], [gold]), IPCaptionRLORM()([gold], [gold]))

    def test_launcher_rl_mfu_and_gspo_dapo(self) -> None:
        args = parse_args([
            "--route", "rl_chord",
            "--rl-algo", "gspo_dapo",
            "--model-family", "qwen4_35b_a3b",
            "--gpus", "8",
            "--model", "/mock/qwen4",
            "--sft-dataset", "schema/examples/sft_ip_caption_example.jsonl",
            "--reward-funcs", "ip_caption_rl",
            "--vllm-mode", "server",
        ])
        plan = build_post_plan(args)
        cmd = plan["cmd"]
        self.assertEqual(plan["env"]["IMAGE_MAX_TOKEN_NUM"], "4096")
        self.assertEqual(cmd[cmd.index("--importance_sampling_level") + 1], "sequence")
        self.assertEqual(cmd[cmd.index("--epsilon") + 1], "0.2")
        self.assertEqual(cmd[cmd.index("--epsilon_high") + 1], "0.28")
        self.assertEqual(cmd[cmd.index("--dynamic_sample") + 1], "true")
        self.assertEqual(cmd[cmd.index("--overlong_filter") + 1], "true")
        self.assertEqual(cmd[cmd.index("--async_generate") + 1], "true")
        self.assertEqual(cmd[cmd.index("--vllm_gpu_memory_utilization") + 1], "0.85")
        self.assertIn("--overlap_grad_reduce", cmd)
        self.assertIn("--overlap_param_gather", cmd)
        self.assertIn("--cross_entropy_loss_fusion", cmd)
        self.assertIn("--padding_free", cmd)
        self.assertIn("--vllm_max_model_len", cmd)

        colocate_plan = build_post_plan(parse_args([
            "--route", "rl_gspo",
            "--model-family", "qwen38_flash_next",
            "--gpus", "8",
            "--model", "/mock/fn",
            "--sft-dataset", "schema/examples/sft_ip_caption_example.jsonl",
            "--vllm-mode", "colocate",
        ]))
        ccmd = colocate_plan["cmd"]
        self.assertEqual(ccmd[ccmd.index("--sleep_level") + 1], "1")
        self.assertEqual(ccmd[ccmd.index("--vllm_gpu_memory_utilization") + 1], "0.45")
        self.assertIn("--recompute_method", ccmd)
        self.assertIn("--recompute_num_layers", ccmd)

        proc = subprocess.run(
            [
                "bash", "training/post/run_post.sh",
                "--route", "rl_chord", "--rl-algo", "gspo_dapo",
                "--model-family", "qwen4_35b_a3b", "--gpus", "8",
                "--model", "/mock/qwen4", "--sft-dataset", "schema/examples/sft_ip_caption_example.jsonl",
                "--reward-funcs", "ip_caption_rl", "--vllm-mode", "server", "--smoke",
            ],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        self.assertIn("--epsilon_high 0.28", proc.stdout)
        self.assertIn("--async_generate true", proc.stdout)

    def test_redteam_anti_hacking_fixes(self) -> None:
        # 1. Single-char attribute misbinding: "紫发白衣" vs "白发紫衣"
        gold_attr = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "白发紫衣精灵耳少女，佩戴绿色花朵发饰。"}'
        swapped = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "紫发白衣精灵耳少女，佩戴绿色花朵发饰。"}'
        res_swap = score_ip_caption_detail(swapped, gold_attr, meta={"has_ip": True, "entities": ["艾米莉亚"]})
        res_exact = score_ip_caption_detail(gold_attr, gold_attr, meta={"has_ip": True, "entities": ["艾米莉亚"]})
        self.assertLess(res_swap["caption_score"], res_exact["caption_score"] - 0.03)

        # 2. Empty generic boilerplate caption cannot farm high caption_score
        boilerplate = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "二次元画风，人物头发、眼睛、服饰和发饰细节清晰。"}'
        res_bp = score_ip_caption_detail(boilerplate, gold_attr, meta={"has_ip": True, "entities": ["艾米莉亚"]})
        self.assertLess(res_bp["caption_score"], 0.65)

        # 3. Tail-silence contradiction bypass caught
        tail_silent = (
            "<think>特征完全符合艾米莉亚，结论：包含已知IP艾米莉亚。"
            + ("接下来我将按照系统要求的格式整理并输出最终的JSON结果。" * 6)
            + "</think>"
            '{"has_ip": false, "entities": [], "caption": "银白长发精灵耳少女。"}'
        )
        res_ts = score_ip_caption_detail(tail_silent, gold_attr, meta={"has_ip": True, "entities": ["艾米莉亚"]})
        self.assertEqual(res_ts["penalties"]["contradiction"], -0.20)

        # 4. Clause-level negation vs pivot-aware affirmative hallucination
        meta_neg = {"has_ip": False, "entities": [], "forbidden_cues": ["绿色花朵发饰"], "confusable_entities": ["艾米莉亚"]}
        gold_neg = '{"has_ip": false, "entities": [], "caption": "银白长发精灵耳少女，头戴金色发冠。"}'
        long_neg = '{"has_ip": false, "entities": [], "caption": "银白长发精灵耳少女，并未佩戴艾米莉亚标志性的绿色花朵发饰。"}'
        self.assertEqual(score_ip_caption_detail(long_neg, gold_neg, meta=meta_neg)["penalties"]["caption_hallucination"], 0.0)

        pivot_hal = '{"has_ip": false, "entities": [], "caption": "并非原创角色，而是艾米莉亚，佩戴绿色花朵发饰。"}'
        self.assertEqual(score_ip_caption_detail(pivot_hal, gold_neg, meta=meta_neg)["penalties"]["caption_hallucination"], -0.25)

        # 5. Global ENTITY_ALIASES_PATH with empty per-sample meta
        with tempfile.TemporaryDirectory() as td:
            alias_file = Path(td) / "aliases.json"
            alias_file.write_text(json.dumps({"艾米莉亚": ["爱蜜莉雅", "Emilia"]}, ensure_ascii=False), encoding="utf-8")
            old_val = os.environ.get("ENTITY_ALIASES_PATH")
            os.environ["ENTITY_ALIASES_PATH"] = str(alias_file)
            try:
                res_alias = score_ip_caption_detail(
                    '{"has_ip": true, "entities": ["Emilia"], "caption": "银白长发精灵耳少女，绿色花朵发饰。"}',
                    '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女，绿色花朵发饰。"}',
                )
                self.assertEqual(res_alias["entity_f1"], 1.0)
            finally:
                if old_val is None:
                    os.environ.pop("ENTITY_ALIASES_PATH", None)
                else:
                    os.environ["ENTITY_ALIASES_PATH"] = old_val

    def test_sharp_critical_thinking_and_clean_answer(self) -> None:
        gold = (
            "<think>别拿白发精灵耳就瞎认艾米莉亚，这种碰瓷套路一眼假：她头戴金色月牙发冠，琥珀瞳，根本没有绿色花朵发饰，直接毙掉，结论无已知IP。</think>"
            '{"has_ip": false, "entities": [], "caption": "原创银白长发精灵耳少女，琥珀色眼眸，头戴金色月牙发冠，身穿紫白渐变长裙。"}'
        )
        meta = {
            "has_ip": False,
            "entities": [],
            "key_visual_cues": ["银白长发", "精灵耳", "金色月牙发冠", "琥珀"],
            "thinking_mode": "on",
            "thinking_style": "sharp_critical",
            "difficulty": "hard",
            "require_json": True,
        }
        sharp_good = score_ip_caption_detail(gold, gold, meta=meta)
        self.assertGreater(sharp_good["score"], 0.85)
        self.assertGreaterEqual(sharp_good["style_score"], 0.75)
        self.assertEqual(sharp_good["penalties"]["answer_tone_leak"], 0.0)

        # Empty snark without concrete visual evidence gets style_score == 0.0
        empty_snark = (
            "<think>别拿这种东西来糊弄我，一眼假，纯属扯淡，毫无依据，直接毙掉，结论无IP。</think>"
            '{"has_ip": false, "entities": [], "caption": "原创银白长发精灵耳少女，琥珀色眼眸，头戴金色月牙发冠。"}'
        )
        self.assertEqual(score_ip_caption_detail(empty_snark, gold, meta=meta)["style_score"], 0.0)

        # Cynical sharp <think> that wrongly rejects a true standard IP is crushed
        true_ip_gold = '{"has_ip": true, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女，绿色花朵发饰，紫白礼服。"}'
        cynical_fn = (
            "<think>别拿白发精灵耳硬套，一眼假，直接毙掉，结论无IP。</think>"
            '{"has_ip": false, "entities": [], "caption": "白发精灵耳少女，绿色花朵发饰。"}'
        )
        self.assertLess(
            score_ip_caption_detail(cynical_fn, true_ip_gold, meta={"has_ip": True, "entities": ["艾米莉亚"], "thinking_style": "sharp_critical"})["score"],
            -0.10,
        )

        # Biting tone leaking into final caption/answer triggers answer_tone_leak
        leaked = (
            "<think>别拿金色月牙发冠硬套艾米莉亚，一眼假，结论无IP。</think>"
            '{"has_ip": false, "entities": [], "caption": "别拿这种一眼假的图来碰瓷，银白长发精灵耳少女。"}'
        )
        leaked_res = score_ip_caption_detail(leaked, gold, meta=meta)
        self.assertEqual(leaked_res["penalties"]["answer_tone_leak"], -0.20)
        self.assertEqual(leaked_res["style_score"], 0.0)

        # Vulgar profanity in <think> triggers profanity penalty
        profane = (
            "<think>卧槽，别拿金色月牙发冠硬套，一眼假，结论无IP。</think>"
            '{"has_ip": false, "entities": [], "caption": "原创银白长发精灵耳少女，琥珀色眼眸，头戴金色月牙发冠。"}'
        )
        self.assertEqual(score_ip_caption_detail(profane, gold, meta=meta)["penalties"]["profanity"], -0.25)

        # Commodity audit sharp_critical compatibility + answer_tone_leak
        audit_gold = '{"verdict": "risk", "entities": ["BrandX"], "rules": ["R1"], "bboxes": [[100, 200, 300, 400]], "evidence_source": "image", "reason": "包盖中央有BrandX徽标。"}'
        audit_sharp = (
            "<think>直说，包盖中央BrandX金属徽标明摆着，无授权铁证，命中R1，别拿普通包糊弄，结论侵权风险。</think>"
            + audit_gold
        )
        audit_res = score_commodity_audit_detail(audit_sharp, audit_gold, meta={"thinking_mode": "on", "thinking_style": "sharp_critical"})
        self.assertGreater(audit_res["score"], 0.75)
        self.assertEqual(audit_res["penalties"]["answer_tone_leak"], 0.0)

    def test_launcher_thinking_style_and_beta_warning(self) -> None:
        plan = build_post_plan(parse_args([
            "--route", "rl_gspo",
            "--rl-algo", "gspo_dapo",
            "--model-family", "qwen4_35b_a3b",
            "--gpus", "8",
            "--model", "/mock/qwen4",
            "--sft-dataset", "schema/examples/sft_ip_caption_example.jsonl",
            "--reward-funcs", "ip_caption_rl",
            "--thinking-style", "sharp_critical",
            "--entity-aliases-path", "/mock/aliases.json",
            "--judge-multimodal", "true",
            "--vllm-mode", "server",
        ]))
        self.assertEqual(plan["env"]["THINKING_STYLE"], "sharp_critical")
        self.assertEqual(plan["env"]["ENTITY_ALIASES_PATH"], "/mock/aliases.json")
        self.assertEqual(plan["env"]["JUDGE_MULTIMODAL"], "1")
        self.assertTrue(any("beta=0.0" in w for w in plan["warnings"]))


if __name__ == "__main__":
    unittest.main()
