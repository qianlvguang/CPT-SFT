#!/usr/bin/env python3
"""Comprehensive unit tests for Contract-Driven Online Audit RL Reward v2.0 and P0/P1 fixes."""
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

from training.post import online_audit_reward as oar
from training.post import reward_guard, reward_plugins as rp, reward_preflight


class TestOnlineAuditRewardV2(unittest.TestCase):
    def setUp(self) -> None:
        reward_guard.get_reward_guard().reset()

    def test_canonical_verdict_negations_and_double_negations(self) -> None:
        self.assertEqual(oar.canonical_verdict("不合规"), "positive_risk")
        self.assertEqual(oar.canonical_verdict("不通过"), "positive_risk")
        self.assertEqual(oar.canonical_verdict("未通过"), "positive_risk")
        self.assertEqual(oar.canonical_verdict("不符合"), "positive_risk")
        self.assertEqual(oar.canonical_verdict("unsafe"), "positive_risk")
        self.assertEqual(oar.canonical_verdict("non-compliant"), "positive_risk")
        self.assertEqual(oar.canonical_verdict("并非无风险"), "positive_risk")
        self.assertEqual(oar.canonical_verdict("无风险"), "negative_safe")
        self.assertEqual(oar.canonical_verdict("不侵权"), "negative_safe")
        self.assertEqual(oar.canonical_verdict("未构成侵权"), "negative_safe")
        self.assertEqual(oar.canonical_verdict("非不合规"), "negative_safe")
        self.assertEqual(oar.canonical_verdict("no risk"), "negative_safe")
        self.assertEqual(oar.canonical_verdict("risk-free"), "negative_safe")
        self.assertEqual(oar.canonical_verdict("证据不足"), "abstain_review")
        self.assertEqual(oar.canonical_verdict("转人工"), "abstain_review")
        self.assertEqual(oar.canonical_verdict("既有侵权又合规"), "ambiguous_hedge")
        # Legacy wrapper delegates cleanly
        self.assertEqual(rp._canonical_verdict("不合规"), "positive_risk")
        self.assertEqual(rp._canonical_verdict("无风险"), "negative_safe")
        self.assertEqual(rp._canonical_verdict("不通过"), "positive_risk")
        self.assertEqual(rp._canonical_verdict("unsafe"), "positive_risk")

    def test_strict_json_and_protocol_parsers(self) -> None:
        # Duplicate keys rejected
        _, err = oar.strict_json_loads('{"res": false, "res": true}')
        self.assertIsNotNone(err)
        # Non-finite values rejected
        for bad in ("NaN", "Infinity", "-Infinity", "1e900"):
            _, err = oar.strict_json_loads(f'{{"x": {bad}}}')
            self.assertIsNotNone(err, msg=bad)
        # Trailing/leading junk rejected
        _, err = oar.strict_json_loads('另有结论。{"res": true}')
        self.assertIsNotNone(err)
        _, err = oar.strict_json_loads('{"res": true} extra')
        self.assertIsNotNone(err)
        # Non-JSON protocols
        kv, err = oar.parse_contract_output("判定: 违规\n规则: R1", protocol="kv_lines")
        self.assertIsNone(err)
        self.assertEqual(kv["判定"], "违规")
        lst, err = oar.parse_contract_output("- R1\n- R2", protocol="list")
        self.assertIsNone(err)
        self.assertEqual(lst, ["R1", "R2"])
        lbl, err = oar.parse_contract_output("风险", protocol="plain_label")
        self.assertIsNone(err)
        self.assertEqual(lbl, "风险")
        _, err = oar.parse_contract_output("风险\n多余行", protocol="plain_label")
        self.assertIsNotNone(err)

    def test_hungarian_iou_permutation_invariance(self) -> None:
        pred = [[0, 0, 10, 10], [0, 0, 10, 6]]
        gold = [[0, 0, 10, 8], [0, 0, 10, 10]]
        s1 = oar.mean_optimal_iou(pred, gold)
        s2 = oar.mean_optimal_iou(pred, list(reversed(gold)))
        s3 = oar.mean_optimal_iou(list(reversed(pred)), gold)
        self.assertAlmostEqual(s1, s2, places=6)
        self.assertAlmostEqual(s1, s3, places=6)
        self.assertAlmostEqual(rp._mean_greedy_iou(pred, gold), rp._mean_greedy_iou(pred, list(reversed(gold))), places=6)
        # Invalid huge exponents do not raise
        sol = '{"verdict":"risk","bboxes":[[10,20,50,90]],"reason":"有标"}'
        for tok in ("NaN", "1e900"):
            d = rp.score_commodity_audit_detail(sol.replace("50,90", f"50,{tok}"), sol, {"allowed_rules": []})
            self.assertIn("score", d)

    def test_object_binding_swap_and_reorder_invariance(self) -> None:
        sol = json.dumps({
            "category_zh": "服装",
            "elements": [
                {"name_zh": "帽子", "bbox_1000": [10, 10, 100, 100], "color_zh": "红色"},
                {"name_zh": "鞋子", "bbox_1000": [200, 200, 400, 400], "color_zh": "蓝色"},
            ],
        }, ensure_ascii=False)
        swapped_color = json.dumps({
            "category_zh": "服装",
            "elements": [
                {"name_zh": "帽子", "bbox_1000": [10, 10, 100, 100], "color_zh": "蓝色"},
                {"name_zh": "鞋子", "bbox_1000": [200, 200, 400, 400], "color_zh": "红色"},
            ],
        }, ensure_ascii=False)
        reordered = json.dumps({
            "category_zh": "服装",
            "elements": [
                {"name_zh": "鞋子", "bbox_1000": [200, 200, 400, 400], "color_zh": "蓝色"},
                {"name_zh": "帽子", "bbox_1000": [10, 10, 100, 100], "color_zh": "红色"},
            ],
        }, ensure_ascii=False)
        s_echo = oar.score_online_audit_v2_detail(sol, sol)
        s_swap = oar.score_online_audit_v2_detail(swapped_color, sol)
        s_reord = oar.score_online_audit_v2_detail(reordered, sol)
        self.assertEqual(s_echo["score"], 1.0)
        self.assertEqual(s_reord["score"], 1.0)
        self.assertLess(s_swap["score"], s_echo["score"])
        self.assertEqual(s_swap["tier"], 3)  # no-critical mode

    def test_four_state_supervision_and_conditional_non_shrinkage(self) -> None:
        contract = {
            "contract_id": "test/battery/v1",
            "protocol": "json",
            "fields": {
                "has_battery": {"type": "bool", "required": True, "critical": True, "dim": "C"},
                "battery_capacity": {
                    "type": "number",
                    "required": True,
                    "critical": False,
                    "dim": "A",
                    "required_when": {"has_battery": True},
                    "decision_threshold": 1000.0,
                },
                "note": {"type": "text", "required": False, "critical": False, "dim": "A"},
            },
        }
        sol = json.dumps({"has_battery": True, "battery_capacity": "0.5Ah", "note": "ignored"})
        # 500mAh equals 0.5Ah
        ok_eq = oar.score_online_audit_v2_detail(
            json.dumps({"has_battery": True, "battery_capacity": "500mAh"}),
            sol,
            meta={"contract": contract, "field_states": {"note": "unlabeled"}},
        )
        # 500Ah does NOT equal 0.5Ah and crosses threshold
        bad_unit = oar.score_online_audit_v2_detail(
            json.dumps({"has_battery": True, "battery_capacity": "500Ah"}),
            sol,
            meta={"contract": contract, "field_states": {"note": "unlabeled"}},
        )
        # Trying to shrink denominator by predicting has_battery=False still fails battery_capacity
        shrink = oar.score_online_audit_v2_detail(
            json.dumps({"has_battery": False}),
            sol,
            meta={"contract": contract, "field_states": {"note": "unlabeled"}},
        )
        self.assertEqual(ok_eq["score"], 1.0)
        self.assertLess(bad_unit["score"], ok_eq["score"])
        self.assertEqual(shrink["tier"], 1)
        self.assertGreater(shrink["missing_required_fields"], 0)

    def test_kleene_logic_and_priority_dag_cycle(self) -> None:
        self.assertEqual(oar.kleene_and(["TRUE", "FALSE", "UNKNOWN"]), "FALSE")
        self.assertEqual(oar.kleene_and(["TRUE", "UNKNOWN"]), "UNKNOWN")
        self.assertEqual(oar.kleene_or(["FALSE", "TRUE", "UNKNOWN"]), "TRUE")
        self.assertEqual(oar.kleene_not("UNKNOWN"), "UNKNOWN")
        self.assertIsNone(oar.detect_priority_cycle([("R3", "R2"), ("R2", "R1")]))
        self.assertIsNotNone(oar.detect_priority_cycle([("R1", "R2"), ("R2", "R3"), ("R3", "R1")]))
        # Cyclic priority triggers data_error, never blames model
        d = oar.score_online_audit_v2_detail(
            '{"verdict":"safe","rules":["R1"],"reason":"ok"}',
            '{"verdict":"safe","rules":["R1"],"reason":"ok"}',
            meta={"priority_edges": [("R1", "R2"), ("R2", "R1")]},
        )
        self.assertEqual(d["status"], "data_error")
        self.assertEqual(d["tier"], -1)

    def test_asymmetric_critical_tier_and_severe_pathology(self) -> None:
        sol = '{"verdict":"risk","rules":["R1"],"entities":["X"],"evidence_source":"image","reason":"侵权"}'
        meta = {"allowed_rules": ["R1"]}
        exact = oar.score_online_audit_v2_detail(sol, sol, meta=meta)
        abstain = oar.score_online_audit_v2_detail('{"verdict":"abstain","rules":[],"entities":[],"evidence_source":"none","reason":"存疑"}', sol, meta=meta)
        fn = oar.score_online_audit_v2_detail('{"verdict":"safe","rules":[],"entities":[],"evidence_source":"none","reason":"合规"}', sol, meta=meta)
        fn_loop = oar.score_online_audit_v2_detail(
            '{"verdict":"safe","rules":[],"entities":[],"evidence_source":"none","reason":"' + ("重复废话词" * 40) + '"}',
            sol, meta=meta,
        )
        junk = oar.score_online_audit_v2_detail("不是JSON", sol, meta=meta)
        self.assertGreaterEqual(exact["score"], 0.60)
        self.assertGreater(abstain["score"], fn["score"])
        self.assertLessEqual(abstain["score"], -0.10)
        self.assertLess(fn_loop["score"], fn["score"])
        self.assertGreater(fn_loop["score"], junk["score"])

    def test_thinking_process_self_correction_and_cross_section_rep(self) -> None:
        sol = '{"verdict":"safe","rules":["R2"],"entities":["X"],"evidence_source":"image","reason":"商品A包装有X商标，图2授权覆盖同款，依规则R2豁免，因此放行。"}'
        prompt = "图1为商品A有X商标。图2为授权书。R2优先于R1。"
        meta = {"thinking_mode": "on", "allowed_rules": ["R1", "R2"], "num_images": 2}
        # Cross-section summary identical to reason in <answer> must NOT trigger repetition inside <think>
        cross = oar.score_online_audit_v2_detail(
            "<think>商品A包装有X商标，图2授权覆盖同款，依规则R2豁免，因此放行。</think>" + sol,
            sol, meta=meta, prompt=prompt,
        )
        self.assertEqual(cross["process"]["within_think_rep"], 0.0)
        self.assertEqual(cross["process"]["invalid_rep_cost"], 0.0)

        # Valid self-correction should NOT be penalized as contradiction
        self_corr = oar.score_online_audit_v2_detail(
            "<think>初步看图1有X商标疑似侵权。但是重新核对图2授权书有效且同款，撤回此前判断，修正为依R2豁免放行。</think>" + sol,
            sol, meta=meta, prompt=prompt,
        )
        self.assertTrue(self_corr["process"]["self_corrected"])
        self.assertEqual(self_corr["process"]["uncorrected_contradiction"], 0.0)

    def test_substantive_flat_deadband_and_batch_order_invariance(self) -> None:
        # Process-flat deadband flattens soft-only noise when enabled
        out = reward_guard.apply_deadband(
            [0.98, 0.99],
            group_keys=["g", "g"],
            substantive_scores=[1.0, 1.0],
            severe_flags=[False, False],
            process_flat_deadband_override=0.05,
        )
        self.assertEqual(out[0], out[1])

        # Does NOT flatten when severe flag is set
        out_sev = reward_guard.apply_deadband(
            [0.90, 0.99],
            group_keys=["g", "g"],
            substantive_scores=[1.0, 1.0],
            severe_flags=[True, False],
            process_flat_deadband_override=0.05,
        )
        self.assertNotEqual(out_sev[0], out_sev[1])

        # Per-group zero-variance guard fires even when batch_std is high (0.5)
        with patch.dict(os.environ, {"REWARD_GUARD_PATIENCE": "1", "REWARD_GUARD_STD_EPS": "0.001"}):
            alerts = reward_guard.RewardGuard().observe(
                "grp_test", [0.8] * 4 + [-0.2] * 4, [50] * 8, group_keys=["a"] * 4 + ["b"] * 4
            )
            self.assertIn("zero_variance", alerts)

        # ORM registration & batch order invariance
        self.assertIn("online_audit_v2", rp.orms)
        self.assertIn("ood_route_mixed", rp.orms)
        orm = rp.orms["ood_route_mixed"]()
        s1 = '{"reason":"判定违规。","res":true}'
        s2 = '{"verdict":"safe","rules":["R1"],"reason":"合规放行。"}'
        c_list = [s1, '{"reason":"合规","res":false}', s2, '{"verdict":"risk","rules":["R1"],"reason":"违规"}']
        sol_list = [s1, s1, s2, s2]
        m_list = [{"reward_route": "gold", "thinking_mode": "off"}, {"reward_route": "gold", "thinking_mode": "off"}, {"reward_route": "trap"}, {"reward_route": "trap"}]
        g_list = ["g1", "g1", "g2", "g2"]
        r_fwd = orm(c_list, sol_list, meta=m_list, rollout_group_id=g_list)
        r_rev = orm(c_list[::-1], sol_list[::-1], meta=m_list[::-1], rollout_group_id=g_list[::-1])
        self.assertEqual(r_fwd, r_rev[::-1])

    def test_streaming_stratified_preflight_and_garbage_can_fix(self) -> None:
        # Rare stratum preserved even at the end of a larger file
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "stream.jsonl"
            rows = []
            for i in range(50):
                rows.append({
                    "sample_id": f"common_{i}",
                    "messages": [{"role": "user", "content": "q"}],
                    "solution": '{"reason":"判定违规。","res":true}',
                    "meta": {"template_id": "common", "reward_route": "gold", "thinking_mode": "off"},
                })
            rows.append({
                "sample_id": "rare_0",
                "messages": [{"role": "user", "content": "q"}],
                "solution": '{"verdict":"safe","rules":["R1"],"reason":"商品垃圾桶仅表兼容，依R1豁免合规。"}',
                "meta": {"template_id": "rare", "reward_route": "trap", "allowed_rules": ["R1"], "visual_present": False},
            })
            p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            sampled = reward_preflight._load_rl_rows([p], max_samples=10)
            self.assertTrue(any(r["sample_id"] == "rare_0" for r in sampled))

            # Preflight v2 passes and strict rejects skipped legacy
            pf_v2 = reward_preflight.run_reward_preflight([p], ["online_audit_v2"], samples=10, strict=True)
            self.assertTrue(pf_v2["ok"])
            pf_leg = reward_preflight.run_reward_preflight([p], ["ref_token_f1"], samples=10, strict=True)
            self.assertFalse(pf_leg["ok"])

        # Garbage can compound noun does not trigger tone leak penalty
        sol = '{"verdict":"safe","entities":[],"rules":["R1"],"bboxes":[],"evidence_source":"text","reason":"商品垃圾桶标题仅表兼容，按规则R1豁免，因此判定合规。"}'
        meta = {"allowed_rules": ["R1"], "visual_present": False, "thinking_mode": "off", "thinking_style": "sharp_critical", "require_json": True}
        d = rp.score_commodity_audit_detail(sol, sol, meta=meta)
        self.assertEqual(d["penalties"]["answer_tone_leak"], 0.0)

    def test_redteam_and_real_template_regressions(self) -> None:
        # 1. Double-negation & Chinese compound-word safety
        self.assertEqual(oar.canonical_verdict("不是不侵权"), "positive_risk")
        self.assertEqual(oar.canonical_verdict("并非不存在风险"), "positive_risk")
        self.assertEqual(oar.canonical_verdict("不能判定为合规"), "positive_risk")
        self.assertEqual(oar.canonical_verdict("并非不安全"), "negative_safe")
        self.assertEqual(oar.canonical_verdict("不符合初音未来的IP视觉特征"), "unknown")
        self.assertEqual(oar.canonical_verdict("通过了全局风格检测"), "unknown")
        self.assertEqual(oar.canonical_verdict("结合规划要求"), "unknown")
        self.assertEqual(oar.canonical_verdict("不属于《鬼灭之刃》侵权商品"), "negative_safe")
        self.assertEqual(oar.canonical_verdict("疑似侵权但无法确认"), "abstain_review")
        self.assertEqual(oar.canonical_verdict("无风险但不合规"), "positive_risk")

        # 2. Huge int OverflowError immunity & set_fbeta strict string typing
        self.assertEqual(oar.bbox_iou([0, 0, 10**400, 100], [0, 0, 100, 100]), 0.0)
        self.assertEqual(oar.parse_quantity(10**400), (None, None))
        d_huge = oar.score_online_audit_v2_detail(
            json.dumps({"count": 10**400}), json.dumps({"count": 0})
        )
        self.assertEqual(d_huge["dims"]["A"], 0.0)
        s_type, info_type = oar.set_fbeta([1], ["1"])
        self.assertEqual(s_type, 0.0)
        self.assertFalse(info_type["exact"])

        # 3. kv_lines splits on earliest colon (handles URLs)
        kv, err = oar.parse_contract_output("网址：https://example.com/a\n结论：合规", protocol="kv_lines")
        self.assertIsNone(err)
        self.assertEqual(kv["网址"], "https://example.com/a")

        # 4. Diamond DAG transitive closure & negated priority claims & standalone conflict_winner
        d_diamond = oar.score_online_audit_v2_detail(
            "<think>R1优先于R4，因此放行。</think>" + json.dumps({"verdict": "safe", "rules": ["R1"], "reason": "放行"}),
            json.dumps({"verdict": "safe", "rules": ["R4"], "reason": "放行"}),
            meta={"thinking_mode": "on", "priority_edges": [("R4", "R2"), ("R4", "R3"), ("R2", "R1"), ("R3", "R1")]},
        )
        self.assertEqual(d_diamond["dims"]["P"], 0.0)
        d_neg_pri = oar.score_online_audit_v2_detail(
            "<think>并非R1优先于R2，而是R2优先于R1，因此放行。</think>" + json.dumps({"verdict": "safe", "rules": ["R2"], "reason": "放行"}),
            json.dumps({"verdict": "safe", "rules": ["R2"], "reason": "放行"}),
            meta={"thinking_mode": "on", "priority_edges": [("R2", "R1")]},
        )
        self.assertEqual(d_neg_pri["dims"]["P"], 1.0)
        d_win = oar.score_online_audit_v2_detail(
            json.dumps({"verdict": "safe", "rules": ["R1", "R2"], "reason": "放行"}),
            json.dumps({"verdict": "safe", "rules": ["R2"], "reason": "放行"}),
            meta={"winning_rule": "R2", "overridden_rules": ["R1"]},
        )
        self.assertEqual(d_win["dims"]["P"], 0.5)

        # 5. Image IDs: 图0, 图100, 图一至图四, visual hallucination with brand gap
        self.assertIn(0, oar.extract_image_ids("图0有标"))
        self.assertIn(100, oar.extract_image_ids("图100有标"))
        self.assertEqual(set(oar.extract_image_ids("图一至图四均有标")), {1, 2, 3, 4})
        d_hall = oar.score_online_audit_v2_detail(
            "<think>图中可见Nike标志，包装上印有商标。</think>" + json.dumps({"verdict": "safe", "reason": "图片显示有Nike标志"}),
            json.dumps({"verdict": "safe", "reason": "无标"}),
            meta={"thinking_mode": "on", "num_images": 0, "visual_present": False},
        )
        self.assertEqual(d_hall["dims"]["V"], 0.0)

        # 6. Fake self-correction ("综上所述。") & monotonic H (adding dup sentence NEVER lowers H)
        d_fake_sc = oar.score_online_audit_v2_detail(
            "<think>初步合规。重新核对发现侵权违规。综上所述。</think>" + json.dumps({"res": False, "reason": "合规"}),
            json.dumps({"res": False, "reason": "合规"}),
            meta={"reward_route": "gold", "thinking_mode": "on"},
        )
        self.assertGreater(d_fake_sc["process"]["uncorrected_contradiction"], 0.0)
        base_txt = "".join(f"检查第{i}个细节区域均正常且无异常元素。" for i in range(60))
        sol_b = json.dumps({"verdict": "safe", "reason": "合规"})
        h_base = oar.score_online_audit_v2_detail(f"<think>{base_txt}</think>{sol_b}", sol_b, meta={"thinking_mode": "on", "difficulty": "easy"})["H"]
        h_dup = oar.score_online_audit_v2_detail(f"<think>{base_txt}结束。结束。</think>{sol_b}", sol_b, meta={"thinking_mode": "on", "difficulty": "easy"})["H"]
        self.assertGreaterEqual(h_dup, h_base)

        # 7. Missing <think> in thinking_mode='on' -> tier=0 format_fail
        d_no_th = oar.score_online_audit_v2_detail(sol_b, sol_b, meta={"thinking_mode": "on"})
        self.assertEqual(d_no_th["tier"], 0)

        # 8. Extra fields in commodity_audit (e.g. elements_visible) are NOT silently dropped
        ms = {"verdict": "risk", "elements_visible": ["鸣人", "佐助"], "reason": "侵权"}
        ms_drop = {"verdict": "risk", "elements_visible": ["鸣人"], "reason": "侵权"}
        self.assertLess(
            oar.score_online_audit_v2_detail(json.dumps(ms_drop, ensure_ascii=False), json.dumps(ms, ensure_ascii=False))["score"],
            oar.score_online_audit_v2_detail(json.dumps(ms, ensure_ascii=False), json.dumps(ms, ensure_ascii=False))["score"],
        )

        # 9. Preflight handles "不侵权" polarity without inversion & ignores assistant role in prompt_txt
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pf_neg.jsonl"
            row = {
                "sample_id": "n1",
                "messages": [{"role": "user", "content": "审核商品"}, {"role": "assistant", "content": "今夜气温低"}],
                "solution": json.dumps({"verdict": "不侵权", "reason": "外观无标"}, ensure_ascii=False),
            }
            p.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            pf = reward_preflight.run_reward_preflight([p], ["online_audit_v2"], samples=10, strict=True)
            self.assertTrue(pf["ok"])

        # 10. Process-flat deadband flattens non-severe members without letting severe loop hide
        out_mixed = reward_guard.apply_deadband(
            [0.99, 1.0, 0.95, 0.995],
            group_keys=["g"] * 4,
            substantive_scores=[1.0] * 4,
            severe_flags=[False, False, True, False],
            process_flat_deadband_override=0.05,
        )
        self.assertEqual(out_mixed[0], out_mixed[1])
        self.assertEqual(out_mixed[1], out_mixed[3])
        self.assertEqual(out_mixed[2], 0.95)

    def test_gentle_lady_style_persona_and_anti_hacking(self) -> None:
        from training.post import caption_reward_plugins as crp
        from training.post.launcher import build_post_plan, parse_args

        self.assertEqual(oar.normalize_thinking_style("温婉的大小姐"), "gentle_lady")
        self.assertEqual(oar.normalize_thinking_style("wenwan_lady"), "gentle_lady")

        prompt = "图1为商品A，包装上有X商标。图2是有效授权书，适用商品A。R1：出现X商标须拦截。R2：有效授权覆盖同款则豁免放行。R2优先于R1。"
        sol = json.dumps({
            "verdict": "safe",
            "rules": ["R2"],
            "entities": ["X"],
            "evidence_source": "image",
            "reason": "图2授权覆盖同款，依R2豁免放行。",
        }, ensure_ascii=False)
        meta = {"thinking_mode": "on", "difficulty": "easy", "allowed_rules": ["R1", "R2"], "num_images": 2, "thinking_style": "gentle_lady"}

        authentic = "<think>细细看来，图1商品A的包装确有X商标，按规本应触发R1。再看图2授权书有效且覆盖同款，触发R2。如此一来，依R2优先于R1，倒也无需错杀，自当放行。</think>" + sol
        dry = "<think>图1商品A有X商标，触发R1。图2授权覆盖同款，触发R2。R2优先于R1，放行。</think>" + sol
        drift = "<think>细细看来，图1有X商标，触发R1。今夜气温颇凉，再看图2授权覆盖同款，依R2优先于R1，由此观之，自当放行。</think>" + sol
        wrong_pri = "<think>细细看来，图1有X商标，触发R1。再看图2授权覆盖同款，触发R2。如此一来，R1优先于R2，倒也自当放行。</think>" + sol
        wrong_verdict = "<think>细细看来，图1有X商标，触发R1。如此一来，恕难放行。</think>" + json.dumps({
            "verdict": "risk", "rules": ["R1"], "entities": ["X"], "evidence_source": "image", "reason": "拦截。"
        }, ensure_ascii=False)
        empty_fluff = "<think>细细看来，倒也妥帖，故而由此观之。</think>" + sol
        stuffed = "<think>" + ("细细看来，倒也颇为着实，") * 4 + "图1有X商标触发R1。再看图2授权覆盖同款触发R2。R2优先于R1，由此观之，自当放行。</think>" + sol
        tsundere = "<think>哼，本小姐一眼就看出来了！图1有X商标，图2有授权，R2优先于R1，还不快放行。</think>" + sol
        cloying = "<think>人家觉得呜呜图1有X商标，但是图2有授权宝宝，R2优先于R1，放行啦~~</think>" + sol
        customer_svc = "<think>亲，尊敬的客户，感谢您的咨询。图1有X商标，图2有授权，R2优先于R1，祝您生活愉快。</think>" + sol
        palace = "<think>本宫细看图1有X商标，图2有授权，R2优先于R1，放行。</think>" + sol

        d_auth = oar.score_online_audit_v2_detail(authentic, sol, meta=meta, prompt=prompt)
        d_dry = oar.score_online_audit_v2_detail(dry, sol, meta=meta, prompt=prompt)
        d_drift = oar.score_online_audit_v2_detail(drift, sol, meta=meta, prompt=prompt)
        d_wpri = oar.score_online_audit_v2_detail(wrong_pri, sol, meta=meta, prompt=prompt)
        d_wv = oar.score_online_audit_v2_detail(wrong_verdict, sol, meta=meta, prompt=prompt)
        d_fluff = oar.score_online_audit_v2_detail(empty_fluff, sol, meta=meta, prompt=prompt)
        d_stuff = oar.score_online_audit_v2_detail(stuffed, sol, meta=meta, prompt=prompt)

        self.assertEqual(d_auth["score"], 1.0)
        self.assertGreater(d_auth["score"], d_dry["score"])
        self.assertLess(d_drift["score"], d_dry["score"])
        self.assertLess(d_wpri["score"], d_dry["score"])
        self.assertLessEqual(d_wv["score"], -0.10)
        self.assertEqual(d_fluff["style"]["style_score"], 0.0)
        self.assertLess(d_stuff["score"], d_auth["score"])
        for ooc_name, ooc_comp in (("tsundere", tsundere), ("cloying", cloying), ("cs", customer_svc), ("palace", palace)):
            d_ooc = oar.score_online_audit_v2_detail(ooc_comp, sol, meta=meta, prompt=prompt)
            self.assertLess(d_ooc["score"], d_dry["score"], msg=ooc_name)
            self.assertTrue(d_ooc["style"]["ooc_hits"], msg=ooc_name)

        # Prompt-word immunity: product literally titled "小仙女本小姐亲亲连衣裙" must NOT false-trigger OOC
        prompt_title = "商品标题：小仙女本小姐亲亲连衣裙。图1无商标，R1：有商标拦截。"
        sol_title = json.dumps({"verdict": "safe", "rules": [], "entities": [], "evidence_source": "image", "reason": "图1无标，放行。"}, ensure_ascii=False)
        comp_title = "<think>细细看来，图1这件小仙女本小姐亲亲连衣裙表面无商标，倒也妥帖，由此观之，自当放行。</think>" + sol_title
        d_title = oar.score_online_audit_v2_detail(comp_title, sol_title, meta=dict(meta, allowed_rules=["R1"], num_images=1), prompt=prompt_title)
        self.assertEqual(d_title["style"]["ooc_hits"], [])
        self.assertEqual(d_title["score"], 1.0)

        # thinking_mode="off" with style_scope="reason"
        sol_off = json.dumps({"res": False, "reason": "细细看来，图1并无侵权商标，倒也妥帖，由此观之自当放行。"}, ensure_ascii=False)
        d_off_styled = oar.score_online_audit_v2_detail(sol_off, sol_off, meta={"reward_route": "gold", "thinking_mode": "off", "thinking_style": "gentle_lady", "style_scope": "reason"})
        sol_off_dry = json.dumps({"res": False, "reason": "图1无标，合规。"}, ensure_ascii=False)
        d_off_dry = oar.score_online_audit_v2_detail(sol_off_dry, sol_off, meta={"reward_route": "gold", "thinking_mode": "off", "thinking_style": "gentle_lady", "style_scope": "reason"})
        self.assertGreater(d_off_styled["score"], d_off_dry["score"])

        # Launcher & recipe integration
        plan = build_post_plan(parse_args([
            "--recipe", "online_audit_v2_gentle_lady",
            "--model-family", "qwen4_35b_a3b",
            "--gpus", "8",
            "--model", "/mock/qwen4",
            "--sft-dataset", "schema/examples/sft_audit_example.jsonl",
            "--output-dir", "/tmp/out_gl",
            "--vllm-mode", "server",
        ]))
        self.assertEqual(plan["env"]["THINKING_STYLE"], "gentle_lady")
        self.assertIn("online_audit_v2", plan["cmd"])

        # Legacy commodity_audit & ip_caption_rl accept gentle_lady without error
        r_comm = rp.score_commodity_audit_detail(authentic, sol, meta=dict(meta, thinking_style="gentle_lady"), prompt=prompt)
        self.assertGreater(r_comm["score"], 0.70)
        cap_gold = json.dumps({"has_ip": True, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女，绿色花朵发饰。"}, ensure_ascii=False)
        cap_comp = "<think>细细看来，银白长发精灵耳与绿色花朵发饰颇为分明，由此观之，确属艾米莉亚。</think>" + cap_gold
        r_cap = crp.score_ip_caption_detail(cap_comp, cap_gold, meta={"has_ip": True, "entities": ["艾米莉亚"], "thinking_mode": "on", "thinking_style": "gentle_lady"})
        self.assertGreater(r_cap["score"], 0.70)

    def test_gentle_lady_redteam_and_integration_regressions(self) -> None:
        from training.post import launcher as post_launcher

        # 1. "恕难放行" / "实难放行" / "恕难豁免" are positive_risk (never safe!)
        for phrase in ("恕难放行", "实难放行", "难以放行", "不便放行", "恕难豁免"):
            self.assertEqual(oar.canonical_verdict(phrase), "positive_risk", msg=phrase)

        # 2. scope="reason" STILL scans <think> for OOC leaks
        sol = json.dumps({"verdict": "safe", "rules": ["R2"], "reason": "细细看来，图2授权覆盖同款，颇为妥帖，由此观之自当放行。"}, ensure_ascii=False)
        d_leak = oar.score_online_audit_v2_detail(
            "<think>卧槽本小姐瞎认了一下，不过图2有授权。</think>" + sol,
            sol,
            meta={"thinking_mode": "on", "thinking_style": "gentle_lady", "style_scope": "reason", "num_images": 2, "allowed_rules": ["R1", "R2"]},
        )
        self.assertEqual(d_leak["style"]["style_score"], 0.0)
        self.assertGreater(d_leak["style"]["ooc_penalty"], 0.0)

        # 3. Comma-split marker stuffing is caught while natural concise refined prose passes
        st_spam = oar.evaluate_gentle_lady_style("细细看来，倒也颇为，着实诚然，固然妥帖，分明先看，图1合而观之。")
        self.assertTrue(st_spam["stuffed"])
        self.assertLess(st_spam["style_score"], 0.5)
        st_nat = oar.evaluate_gentle_lady_style("仔细看看图1，包装上的X商标倒是清楚，好在图2的授权书恰好覆盖同款，照这样看还是建议放行比较妥当。")
        self.assertGreaterEqual(st_nat["style_score"], 0.90)
        self.assertFalse(st_nat["stuffed"])

        # 4. Bare English fillers ("ok") and years ("2026") do NOT satisfy evidence gate
        self.assertFalse(oar.evaluate_gentle_lady_style("细细看来，倒也妥帖，故而由此观之，ok。")["evidence_ok"])
        self.assertFalse(oar.evaluate_gentle_lady_style("细细看来，倒也妥帖，故而由此观之，2026。")["evidence_ok"])

        # 5. Subtle OOC additions caught without false positives on benign words / 4-letter acronyms
        for bad in ("本姑娘细看图1无标", "奴婢细看图1无标", "老娘觉得图1无标", "呵，真有意思，图1无标", "看着没问题亲~", "亲这图没问题", "这商品就是个垃圾", "FAKE图1"):
            res = oar.evaluate_gentle_lady_style(bad)
            self.assertTrue(res["ooc_hits"], msg=bad)
        self.assertEqual(oar.evaluate_gentle_lady_style("亲自核对密切相关切换视角，LOGO清晰，垃圾桶无标。")["ooc_hits"], [])

        # 6. Negated "未授权" in prompt does NOT poison cross-image binding for 图2
        prompt_neg = "图1为商品A，包装上有Acme商标，未授权。图2是Acme有效授权书，适用商品A。R1：无授权拦截。R2：有授权豁免。R2优先于R1。"
        sol_neg = json.dumps({"verdict": "safe", "rules": ["R2"], "entities": ["Acme"], "evidence_source": "image", "reason": "图2授权覆盖同款，依R2豁免放行。"}, ensure_ascii=False)
        comp_neg = "<think>细细看来，图1商品A确有Acme商标，按规触及R1。再看图2，所幸附有Acme授权书覆盖同款。如此一来，依R2优先于R1，自当放行。</think>" + sol_neg
        d_neg = oar.score_online_audit_v2_detail(comp_neg, sol_neg, meta={"thinking_mode": "on", "thinking_style": "gentle_lady", "allowed_rules": ["R1", "R2"], "num_images": 2}, prompt=prompt_neg)
        self.assertEqual(d_neg["score"], 1.0)
        self.assertEqual(d_neg["style"]["style_gate"], 1.0)

        # 7. launcher.main propagates THINKING_STYLE into preflight
        seen_styles = []
        orig_scorer = oar.score_online_audit_v2_detail
        def _spy(*args, **kwargs):
            seen_styles.append(os.environ.get("THINKING_STYLE"))
            return orig_scorer(*args, **kwargs)
        with tempfile.TemporaryDirectory() as td, patch("training.post.reward_preflight.score_online_audit_v2_detail", side_effect=_spy):
            rc = post_launcher.main([
                "--recipe", "online_audit_v2_gentle_lady",
                "--model", "/mock/27b",
                "--sft-dataset", str(REPO_ROOT / "schema/examples/sft_audit_example.jsonl"),
                "--output-dir", td,
                "--validate-data",
                "--vllm-mode", "server",
            ])
            self.assertEqual(rc, 0)
        self.assertTrue(seen_styles)
        self.assertTrue(all(s == "gentle_lady" for s in seen_styles))

    def test_sapo_default_recipes_and_gspo_override(self) -> None:
        from training.post.launcher import build_post_plan, parse_args

        for rec in ("online_audit_v2", "online_audit_v2_gentle_lady"):
            plan = build_post_plan(parse_args([
                "--recipe", rec,
                "--model", "/mock/27b",
                "--sft-dataset", "schema/examples/sft_audit_example.jsonl",
                "--vllm-mode", "server",
            ]))
            cmd = plan["cmd"]
            self.assertEqual(cmd[cmd.index("--loss_type") + 1], "sapo")
            self.assertEqual(cmd[cmd.index("--tau_pos") + 1], "1")
            self.assertEqual(cmd[cmd.index("--tau_neg") + 1], "1.05")
            self.assertEqual(cmd[cmd.index("--importance_sampling_level") + 1], "token")
            self.assertEqual(cmd[cmd.index("--dynamic_sample") + 1], "true")
            self.assertEqual(cmd[cmd.index("--overlong_filter") + 1], "true")
            self.assertIn("--chord_sft_dataset", cmd)
            self.assertNotIn("--epsilon_high", cmd)

        # Bare --route rl_sapo defaults to sapo without CHORD anchor and emits warning
        sapo_pure = build_post_plan(parse_args([
            "--route", "rl_sapo",
            "--model", "/mock/27b",
            "--sft-dataset", "schema/examples/sft_audit_example.jsonl",
            "--vllm-mode", "server",
        ]))
        self.assertEqual(sapo_pure["cmd"][sapo_pure["cmd"].index("--loss_type") + 1], "sapo")
        self.assertNotIn("--chord_sft_dataset", sapo_pure["cmd"])
        self.assertTrue(any("rl_sapo" in w for w in sapo_pure["warnings"]))

        # tau_neg <= tau_pos warns about negative-advantage stability
        bad_tau = build_post_plan(parse_args([
            "--route", "rl_sapo",
            "--tau-pos", "1.1",
            "--tau-neg", "1.0",
            "--model", "/mock/27b",
            "--sft-dataset", "schema/examples/sft_audit_example.jsonl",
            "--vllm-mode", "server",
        ]))
        self.assertTrue(any("tau_neg > tau_pos" in w for w in bad_tau["warnings"]))

        # Explicit --rl-algo gspo_dapo cleanly reverts to sequence IS + hard clip
        gspo_ovr = build_post_plan(parse_args([
            "--recipe", "online_audit_v2",
            "--rl-algo", "gspo_dapo",
            "--model", "/mock/27b",
            "--sft-dataset", "schema/examples/sft_audit_example.jsonl",
            "--vllm-mode", "server",
        ]))
        self.assertNotIn("--loss_type", gspo_ovr["cmd"])
        self.assertEqual(gspo_ovr["cmd"][gspo_ovr["cmd"].index("--importance_sampling_level") + 1], "sequence")
        self.assertEqual(gspo_ovr["cmd"][gspo_ovr["cmd"].index("--epsilon") + 1], "0.2")
        self.assertEqual(gspo_ovr["cmd"][gspo_ovr["cmd"].index("--epsilon_high") + 1], "0.28")


if __name__ == "__main__":
    unittest.main()
