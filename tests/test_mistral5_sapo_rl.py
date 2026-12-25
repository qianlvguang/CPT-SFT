#!/usr/bin/env python3
"""Offline unit tests for Mistral 5 Nano SAPO+TIS+CHORD RL, dual-tag [THINK] parity, and guards."""
from __future__ import annotations

import json
import math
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

from training.mistral5_nano import prepare_nothink_sft_data as prep
from training.mistral5_nano import reward_bridge as rb
from training.mistral5_nano import sapo_loss as sapo
from training.post import caption_reward_plugins as crp
from training.post import online_audit_reward as oar
from training.post import reward_guard as rg
from training.post import reward_plugins as rp
from training.post import reward_preflight as rpf
from training.post import rl_recipes


class TestMistral5SapoRL(unittest.TestCase):
    def setUp(self) -> None:
        rg.get_reward_guard().reset()

    def test_dual_tag_think_parsing_and_empty_thinking_block(self) -> None:
        sol = json.dumps(
            {
                "verdict": "safe",
                "rules": ["R2"],
                "entities": ["BrandX"],
                "evidence_source": "image",
                "reason": "图2授权覆盖同款，依R2豁免放行。",
            },
            ensure_ascii=False,
        )
        prompt = "图1为商品A有BrandX标。图2为授权书。R2优先于R1。"
        meta_on = {"thinking_mode": "on", "allowed_rules": ["R1", "R2"], "num_images": 2}
        meta_off = {"thinking_mode": "off", "allowed_rules": ["R1", "R2"], "num_images": 2}

        # 1. Valid Mistral [THINK]...[/THINK] in effort_low (thinking_mode="on")
        mistral_on = "[THINK]图1商品A有BrandX标触发R1。图2授权书覆盖同款触发R2。R2优先于R1，放行。[/THINK]" + sol
        d_on = oar.score_online_audit_v2_detail(mistral_on, sol, meta=meta_on, prompt=prompt)
        self.assertEqual(d_on["tier"], 2)
        self.assertFalse(d_on["format_fail"])
        self.assertEqual(d_on["score"], 1.0)

        # 2. Implicit open Mistral reasoning[/THINK]answer passes in on mode
        implicit_on = "图1商品A有BrandX标触发R1。图2授权覆盖同款触发R2。R2优先于R1，放行。[/THINK]" + sol
        d_imp = oar.score_online_audit_v2_detail(implicit_on, sol, meta=meta_on, prompt=prompt)
        self.assertEqual(d_imp["tier"], 2)
        self.assertFalse(d_imp["format_fail"])

        # 3. Leading empty [THINK][/THINK] cleanly accepted in thinking_mode="off", rejected in "on"
        empty_blk = "[THINK][/THINK]" + sol
        sp_off = oar.split_think_and_answer_strict(empty_blk, thinking_mode="off")
        self.assertTrue(sp_off["empty_think_block"])
        self.assertFalse(sp_off["has_think"])
        self.assertTrue(sp_off["mode_ok"])
        self.assertEqual(sp_off["think_tag_style"], "mistral")

        d_empty_off = oar.score_online_audit_v2_detail(empty_blk, sol, meta=meta_off, prompt=prompt)
        self.assertEqual(d_empty_off["tier"], 2)
        self.assertFalse(d_empty_off["format_fail"])
        self.assertEqual(d_empty_off["score"], 1.0)

        d_empty_on = oar.score_online_audit_v2_detail(empty_blk, sol, meta=meta_on, prompt=prompt)
        self.assertEqual(d_empty_on["tier"], 0)
        self.assertTrue(d_empty_on["format_fail"])

        # 4. Non-empty [THINK]leak[/THINK] or trailing [THINK][/THINK] in off mode fails Tier 0
        d_leak_off = oar.score_online_audit_v2_detail(
            "[THINK]偷偷思考一下[/THINK]" + sol, sol, meta=meta_off, prompt=prompt
        )
        self.assertEqual(d_leak_off["tier"], 0)
        self.assertEqual(d_leak_off["parse_error"], "think_in_off_mode")

        d_trail_off = oar.score_online_audit_v2_detail(
            sol + "[THINK][/THINK]", sol, meta=meta_off, prompt=prompt
        )
        self.assertEqual(d_trail_off["tier"], 0)

        # 5. Cross-family mixed tags (<think>...[/THINK]) strictly rejected as unbalanced
        sp_mix = oar.split_think_and_answer_strict("<think>混用标签[/THINK]" + sol, thinking_mode="on")
        self.assertFalse(sp_mix["think_balanced"])
        self.assertEqual(sp_mix["think_tag_style"], "mixed")
        d_mix = oar.score_online_audit_v2_detail("<think>混用标签[/THINK]" + sol, sol, meta=meta_on)
        self.assertEqual(d_mix["tier"], 0)

        # 6. gentle_lady persona works identically with [THINK]...[/THINK]
        gl_comp = (
            "[THINK]细细看来，图1商品A确有BrandX标触发R1。再看图2授权覆盖同款触发R2。"
            "如此一来，依R2优先于R1，倒也无需错杀，自当放行。[/THINK]" + sol
        )
        d_gl = oar.score_online_audit_v2_detail(
            gl_comp, sol, meta=dict(meta_on, thinking_style="gentle_lady"), prompt=prompt
        )
        self.assertEqual(d_gl["score"], 1.0)
        self.assertEqual(d_gl["style"]["style_gate"], 1.0)

        # 7. Legacy commodity_audit & ip_caption_rl also accept [THINK]...[/THINK] & empty [THINK][/THINK]
        r_comm_on = rp.score_commodity_audit_detail(mistral_on, sol, meta=meta_on, prompt=prompt)
        self.assertEqual(r_comm_on["tier"], 1)
        self.assertGreater(r_comm_on["score"], 0.70)
        r_comm_off = rp.score_commodity_audit_detail(empty_blk, sol, meta=meta_off, prompt=prompt)
        self.assertEqual(r_comm_off["tier"], 1)
        self.assertEqual(r_comm_off["think_len_score"], 1.0)

        cap_gold = json.dumps(
            {"has_ip": True, "entities": ["艾米莉亚"], "caption": "银白长发精灵耳少女，绿色花朵发饰。"},
            ensure_ascii=False,
        )
        cap_on = "[THINK]观察到银白长发精灵耳与绿色花朵发饰，结论包含已知IP艾米莉亚。[/THINK]" + cap_gold
        r_cap_on = crp.score_ip_caption_detail(
            cap_on, cap_gold, meta={"has_ip": True, "entities": ["艾米莉亚"], "thinking_mode": "on"}
        )
        self.assertEqual(r_cap_on["tier"], 1)
        self.assertGreater(r_cap_on["score"], 0.70)
        r_cap_off = crp.score_ip_caption_detail(
            "[THINK][/THINK]" + cap_gold,
            cap_gold,
            meta={"has_ip": True, "entities": ["艾米莉亚"], "thinking_mode": "off"},
        )
        self.assertEqual(r_cap_off["tier"], 1)
        self.assertEqual(r_cap_off["think_len_score"], 1.0)

    def test_tekken_control_token_leak_guards(self) -> None:
        sol = '{"verdict":"safe","rules":["R1"],"reason":"无标合规"}'
        tekken_tokens = ("[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_CALLS]", "<s>", "</s>")
        for tok in tekken_tokens:
            comp = f"{tok}{sol}"
            d_v2 = oar.score_online_audit_v2_detail(comp, sol, meta={"thinking_mode": "off"})
            self.assertEqual(d_v2["tier"], 0, msg=f"online_audit_v2 missed Tekken token {tok}")
            self.assertEqual(d_v2["h_severe"], 1.0, msg=f"online_audit_v2 h_severe not 1.0 for {tok}")

            d_comm = rp.score_commodity_audit_detail(
                f"[THINK]检查图面{tok}[/THINK]{sol}", sol, meta={"thinking_mode": "on"}
            )
            self.assertEqual(d_comm["penalties"]["control_token"], -0.30, msg=f"commodity_audit missed {tok}")

            cap_gold = '{"has_ip": false, "entities": [], "caption": "纯色背景。"}'
            d_cap = crp.score_ip_caption_detail(
                f"[THINK]无标{tok}[/THINK]{cap_gold}", cap_gold, meta={"has_ip": False, "entities": [], "thinking_mode": "on"}
            )
            self.assertEqual(d_cap["penalties"]["control_token"], -0.30, msg=f"ip_caption missed {tok}")

    def test_sapo_asymmetric_gate_math_and_derivatives(self) -> None:
        # Exact derivative at r=1.0 is 1.0 for any positive tau
        for adv in (1.0, -1.0):
            f_val, f_grad = sapo.sapo_soft_gate_py(1.0, adv, tau_pos=1.0, tau_neg=1.05)
            expected_val = (2.0 / (1.0 if adv > 0 else 1.05))
            self.assertAlmostEqual(f_val, expected_val, places=7)
            self.assertAlmostEqual(f_grad, 1.0, places=7)

        # Numerical finite-difference verification of df/dr = 4*sig*(1-sig)
        h = 1e-6
        for r in (0.6, 1.0, 1.4, 2.2):
            for adv in (1.0, -1.0):
                f_hi, _ = sapo.sapo_soft_gate_py(r + h, adv, tau_pos=1.0, tau_neg=1.05)
                f_lo, _ = sapo.sapo_soft_gate_py(r - h, adv, tau_pos=1.0, tau_neg=1.05)
                _, analytic = sapo.sapo_soft_gate_py(r, adv, tau_pos=1.0, tau_neg=1.05)
                self.assertAlmostEqual((f_hi - f_lo) / (2.0 * h), analytic, places=5)

        # Asymmetric decay: tau_neg > tau_pos decays off-policy negative gradient faster
        _, g_pos = sapo.sapo_soft_gate_py(2.0, +1.0, tau_pos=1.0, tau_neg=1.05)
        _, g_neg = sapo.sapo_soft_gate_py(2.0, -1.0, tau_pos=1.0, tau_neg=1.05)
        self.assertLess(g_neg, g_pos)
        self.assertGreater(g_pos, 0.5)  # smooth non-zero vs hard clip at 1.2

        # Extreme MoE router-flip outlier (r=10) smoothly vanishes without blowing up
        _, g_extreme = sapo.sapo_soft_gate_py(10.0, -1.0, tau_pos=1.0, tau_neg=1.05)
        self.assertLess(g_extreme, 5e-4)

        # compute_sapo_loss integrates TIS weights and warns when tau_neg <= tau_pos
        res = sapo.compute_sapo_loss(
            logp=[[-1.0, -0.8, -1.2], [-0.5, -0.6, -2.0]],
            old_logp=[[-1.0, -1.0, -1.0], [-0.5, -0.5, -0.5]],
            advantages=[[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]],
            mask=[[1, 1, 1], [1, 1, 0]],
            tau_pos=1.0,
            tau_neg=1.05,
        )
        self.assertEqual(res["effective_tokens"], 5)
        self.assertEqual(res["warnings"], [])
        self.assertGreater(res["pos_gate_grad_mean"], 0.9)

        warn_res = sapo.compute_sapo_loss(
            logp=[-1.0], old_logp=[-1.0], advantages=[1.0], tau_pos=1.1, tau_neg=1.0
        )
        self.assertTrue(any("tau_neg > tau_pos" in w for w in warn_res["warnings"]))

    def test_tis_cap_seq_mask_and_chord_phi_and_mismatch(self) -> None:
        # Sequence 0 has moderate ratio (exp(1.5) ~= 4.48 -> capped to 3.0);
        # Sequence 1 has an extreme spike |delta|=3.0 > seq_max_log_diff=2.5 -> whole sequence masked to 0!
        tis = sapo.compute_tis_weights(
            actor_old_logp=[[-1.0, -0.5], [-1.0, -4.0]],
            rollout_logp=[[-1.0, -2.0], [-1.0, -1.0]],
            cap=3.0,
            seq_max_log_diff=2.5,
        )
        self.assertEqual(tis["seq_keep_mask"], [True, False])
        self.assertEqual(tis["masked_sequences"], 1)
        self.assertAlmostEqual(tis["weights"][0][0], 1.0, places=5)
        self.assertAlmostEqual(tis["weights"][0][1], 3.0, places=5)
        self.assertEqual(tis["weights"][1], [0.0, 0.0])

        # CHORD mu cosine & linear decay
        self.assertEqual(sapo.chord_mu_schedule(0, mu_peak=0.4, mu_valley=0.05, decay_steps=100), 0.4)
        mid_cos = sapo.chord_mu_schedule(50, mu_peak=0.4, mu_valley=0.05, decay_steps=100, schedule="cosine")
        self.assertAlmostEqual(mid_cos, 0.225, places=5)
        self.assertEqual(sapo.chord_mu_schedule(100, mu_peak=0.4, mu_valley=0.05, decay_steps=100), 0.05)

        # CHORD phi(p) = p * (1 - p): peaks at p=0.5 (0.25), near zero at p=0.999 and p=0.001
        lp_half = math.log(0.5)
        lp_cert = math.log(0.999)
        lp_zero = math.log(0.001)
        ch_half = sapo.compute_chord_sft_loss([lp_half], mu=0.4, enable_phi=True)
        ch_cert = sapo.compute_chord_sft_loss([lp_cert], mu=0.4, enable_phi=True)
        ch_zero = sapo.compute_chord_sft_loss([lp_zero], mu=0.4, enable_phi=True)
        self.assertAlmostEqual(ch_half["mean_phi"], 0.25, places=6)
        self.assertLess(ch_cert["mean_phi"], 0.002)
        self.assertLess(ch_zero["mean_phi"], 0.002)
        self.assertAlmostEqual(
            sapo.combine_sapo_chord_loss(1.0, 2.0, 0.25),
            0.75 * 1.0 + 0.25 * 2.0,
            places=7,
        )

        # Mismatch metrics: zero -> ok, moderate -> warn, large -> abort
        m_ok = sapo.compute_mismatch_metrics([[-1.0, -2.0]], [[-1.0, -2.0]])
        self.assertEqual(m_ok["mismatch_kl"], 0.0)
        self.assertEqual(m_ok["alert"], "ok")

        m_warn = sapo.compute_mismatch_metrics([[-1.0, -1.0]], [[-1.3, -1.3]], warn_kl_threshold=0.03, abort_kl_threshold=0.08)
        self.assertEqual(m_warn["alert"], "warn")
        self.assertGreaterEqual(m_warn["mismatch_kl"], 0.03)

        m_abort = sapo.compute_mismatch_metrics([[-1.0, -1.0]], [[-2.0, -2.0]], warn_kl_threshold=0.03, abort_kl_threshold=0.08)
        self.assertEqual(m_abort["alert"], "abort")
        self.assertAlmostEqual(m_abort["mismatch_p99"], 1.0, places=5)

    def test_mode_stratified_reward_guard_isolation(self) -> None:
        guard = rg.RewardGuard()
        with patch.dict(
            os.environ,
            {
                "REWARD_GUARD_BASELINE": "2",
                "REWARD_GUARD_PATIENCE": "2",
                "REWARD_GUARD_LEN_RATIO": "0.35",
                "REWARD_GUARD_ABORT": "0",
            },
        ):
            # Establish baselines: no_think ~40 tokens, effort_low ~250 tokens (70/30 mix)
            for _ in range(2):
                alerts = guard.observe(
                    "online_audit_v2",
                    [0.2, 0.9, 0.3, 0.8, 0.4, 0.9, 0.2, 0.9, 0.1, 0.9],
                    [40, 42, 38, 41, 39, 40, 43, 250, 260, 245],
                    mode_keys=["no_think"] * 7 + ["effort_low"] * 3,
                )
                self.assertEqual(alerts, [])

            # Short no_think stays 40 tokens, effort_low stays 240 tokens -> ZERO false length_collapse!
            for _ in range(3):
                alerts = guard.observe(
                    "online_audit_v2",
                    [0.2, 0.9, 0.3, 0.8, 0.4, 0.9, 0.2, 0.9, 0.1, 0.9],
                    [38, 40, 39, 41, 40, 37, 42, 240, 245, 235],
                    mode_keys=["no_think"] * 7 + ["effort_low"] * 3,
                )
                self.assertEqual(alerts, [])

            # Now effort_low collapses (250 -> 38 tokens) while 70% no_think stays healthy -> MUST catch!
            fired_alerts: list[str] = []
            for _ in range(15):
                fired_alerts.extend(
                    guard.observe(
                        "online_audit_v2",
                        [0.2, 0.9, 0.3, 0.8, 0.4, 0.9, 0.2, 0.9, 0.1, 0.9],
                        [40] * 7 + [35, 40, 38],
                        mode_keys=["no_think"] * 7 + ["effort_low"] * 3,
                    )
                )
            self.assertIn("length_collapse", fired_alerts)
            self.assertIn("length_collapse", guard._states["online_audit_v2:effort_low"]["alerted"])
            self.assertNotIn("length_collapse", guard._states["online_audit_v2:no_think"]["alerted"])

    def test_reward_preflight_mistral_think_tag_style(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ds_path = Path(td) / "mistral_dual.jsonl"
            rows = [
                {
                    "sample_id": "m_nothink_1",
                    "messages": [{"role": "user", "content": "请审核商品是否侵权。"}],
                    "solution": '[THINK][/THINK]{"verdict": "safe", "rules": ["R2"], "reason": "无标合规。"}',
                    "meta": {
                        "reasoning_mode": "no_think",
                        "thinking_mode": "off",
                        "empty_thinking_block": True,
                        "think_tag_style": "mistral",
                        "allowed_rules": ["R1", "R2"],
                    },
                },
                {
                    "sample_id": "m_effort_low_1",
                    "messages": [{"role": "user", "content": "请审核商品是否侵权。"}],
                    "solution": '[THINK]\n图1见BrandX未授权商标，命中R1，因此判定侵权。\n[/THINK]\n{"verdict": "risk", "rules": ["R1"], "reason": "未授权BrandX商标。"}',
                    "meta": {
                        "reasoning_mode": "effort_low",
                        "thinking_mode": "on",
                        "empty_thinking_block": False,
                        "think_tag_style": "mistral",
                        "allowed_rules": ["R1", "R2"],
                    },
                },
            ]
            ds_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            rep = rpf.run_reward_preflight(
                [ds_path], ["online_audit_v2"], samples=10, strict=True, think_tag_style="mistral"
            )
            self.assertTrue(rep["ok"], msg=json.dumps(rep, ensure_ascii=False))
            self.assertEqual(rep["think_tag_style"], "mistral")
            self.assertEqual(rep["results"][0]["inversion_count"], 0)
            self.assertGreaterEqual(rep["results"][0]["means"]["gold_echo"], 0.95)

            # CLI flag --think-tag-style mistral --strict returns 0
            rc = rpf.main(["--dataset", str(ds_path), "--reward-funcs", "online_audit_v2", "--think-tag-style", "mistral", "--strict"])
            self.assertEqual(rc, 0)

    def test_reward_bridge_dual_mode_isolation_and_telemetry(self) -> None:
        sol_safe = '{"verdict":"safe","rules":["R2"],"reason":"有授权豁免。"}'
        sol_risk = '{"verdict":"risk","rules":["R1"],"reason":"存在未授权标。"}'

        with tempfile.TemporaryDirectory() as td:
            telem_p = Path(td) / "bridge_telem.jsonl"
            bridge = rb.Mistral5RewardBridge(
                reward_func="online_audit_v2",
                telemetry_path=telem_p,
                guard=rg.RewardGuard(),
            )
            batch = [
                # Group g1: no_think (1 clean, 1 leaked reasoning_content from vLLM parser)
                {
                    "group_id": "g1",
                    "reasoning_mode": "no_think",
                    "message": {"content": sol_safe, "reasoning_content": ""},
                    "solution": sol_safe,
                    "meta": {"allowed_rules": ["R1", "R2"]},
                    "actor_logprobs": [-0.5, -0.6],
                    "rollout_logprobs": [-0.51, -0.62],
                },
                {
                    "group_id": "g1",
                    "reasoning_mode": "no_think",
                    "message": {"content": sol_safe, "reasoning_content": "泄露思考过程"},
                    "solution": sol_safe,
                    "meta": {"allowed_rules": ["R1", "R2"]},
                    "actor_logprobs": [-0.5, -0.6],
                    "rollout_logprobs": [-0.51, -0.62],
                },
                # Group g2: effort_low (vLLM reasoning_content reconstructed to [THINK]...[/THINK])
                {
                    "group_id": "g2",
                    "reasoning_mode": "effort_low",
                    "message": {"content": sol_risk, "reasoning_content": "图1见未授权标触发R1，判定侵权。"},
                    "solution": sol_risk,
                    "meta": {"allowed_rules": ["R1", "R2"]},
                    "actor_logprobs": [-0.4, -0.7],
                    "rollout_logprobs": [-0.41, -0.72],
                },
                {
                    "group_id": "g2",
                    "reasoning_mode": "effort_low",
                    "message": {"content": sol_safe, "reasoning_content": "图1无标合规。"},
                    "solution": sol_risk,
                    "meta": {"allowed_rules": ["R1", "R2"]},
                    "actor_logprobs": [-0.4, -0.7],
                    "rollout_logprobs": [-0.41, -0.72],
                },
            ]
            out = bridge.score_rollout_batch(batch, step=1)
            self.assertEqual(out["scores"][0], 1.0)
            self.assertLessEqual(out["scores"][1], -0.90)  # leaked reasoning_content in no_think -> Tier 0
            self.assertEqual(out["scores"][2], 1.0)
            self.assertLessEqual(out["scores"][3], -0.10)  # wrong verdict in effort_low -> Tier 1
            self.assertEqual(out["mode_stats"]["no_think"]["nothink_leak_rate"], 0.5)
            self.assertGreater(out["mode_stats"]["effort_low"]["mean_think_tokens"], 5.0)
            self.assertIsNotNone(out["mismatch"])
            self.assertEqual(out["mismatch"]["alert"], "ok")
            self.assertTrue(telem_p.is_file())
            rec = json.loads(telem_p.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("mismatch", rec)
            self.assertIn("no_think", rec["mode_stats"])

            # Strict per-group mode isolation catches mixed no_think + effort_low in same group_id
            mixed_batch = [
                {"group_id": "bad_g", "reasoning_mode": "no_think", "completion": sol_safe, "solution": sol_safe},
                {"group_id": "bad_g", "reasoning_mode": "effort_low", "completion": "[THINK]ok[/THINK]" + sol_safe, "solution": sol_safe},
            ]
            with self.assertRaises(ValueError):
                bridge.score_rollout_batch(mixed_batch, step=2)

    def test_recipes_configs_prep_launcher_and_zero_hardcoded_paths(self) -> None:
        # 1. Dual-mode Mistral 5 Nano recipes resolvable without breaking default list_post_recipes()
        r_dual = rl_recipes.resolve_post_recipe("mistral5_online_audit_v2_dual")
        r_gl = rl_recipes.resolve_post_recipe("mistral5_online_audit_v2_gentle_lady")
        self.assertEqual(r_dual.rl_algo, "sapo_dapo")
        self.assertEqual(r_dual.think_tag_style, "mistral")
        self.assertEqual(r_dual.tau_pos, 1.0)
        self.assertEqual(r_dual.tau_neg, 1.05)
        self.assertEqual(r_dual.tis_cap, 3.0)
        self.assertFalse(r_dual.enable_mtp_rollout)
        self.assertEqual(r_gl.thinking_style, "gentle_lady")
        self.assertEqual(len(rl_recipes.list_mistral5_rl_recipes()), 2)
        self.assertGreater(len(rl_recipes.list_post_recipes(include_mistral5=True)), len(rl_recipes.list_post_recipes()))

        # 2. SFT & RL YAML invariants
        sft_yaml = (REPO_ROOT / "training/mistral5_nano/nemochonk_4xb300_lora_sft.yaml").read_text(encoding="utf-8")
        self.assertIn("empty_thinking_block: false", sft_yaml)
        self.assertIn("per_row_empty_thinking_block: true", sft_yaml)
        self.assertIn("MXFP4ExpertStorageMixin", sft_yaml)
        self.assertIn('"*experts*"', sft_yaml)

        rl_yaml = (REPO_ROOT / "training/mistral5_nano/nemochonk_4xb300_lora_rl.yaml").read_text(encoding="utf-8")
        for needle in (
            "algorithm: sapo_dapo_chord",
            "tier: tier1_dense_safe",
            '"*experts*"',
            "enable_mtp: false",
            "loss_type: sapo",
            "tau_pos: 1.0",
            "tau_neg: 1.05",
            "cap: 3.0",
            "seq_max_log_diff: 2.5",
            "mu_peak: 0.4",
            "mu_valley: 0.05",
            "no_think: 0.70",
            "effort_low: 0.30",
            "online_audit_v2",
            "kl_beta: 0.01",
            "dim: 64",
            "alpha: 128",
        ):
            self.assertIn(needle, rl_yaml)

        # 3. prepare_nothink_sft_data per-row meta + explicit empty_thinking_block preservation
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            raw = tdir / "raw.jsonl"
            out_p = tdir / "out.jsonl"
            raw_rows = [
                {"id": "r1", "question": "q1", "gold_answer": '{"res": false}', "empty_thinking_block": True},
                {"id": "r2", "question": "q2", "gold_answer": '{"res": true}', "empty_thinking_block": False, "thinking": "保留推理。"},
            ]
            raw.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw_rows) + "\n", encoding="utf-8")
            prep.convert_dataset(raw, out_p, emit_rendered_think_tags=True)
            written = [json.loads(line) for line in out_p.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(written[0]["meta"]["thinking_mode"], "off")
            self.assertTrue(written[0]["messages"][-1]["content"].startswith("[THINK][/THINK]"))
            self.assertEqual(written[1]["meta"]["thinking_mode"], "on")
            self.assertIn("保留推理。", written[1]["messages"][-1]["content"])
            self.assertFalse(written[1]["empty_thinking_block"])

        # 4. launch_4xb300_lora_rl.sh bash -n + safe default Dry-Run
        rl_sh = REPO_ROOT / "training/mistral5_nano/launch_4xb300_lora_rl.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(rl_sh)]).returncode, 0)
        res = subprocess.run(
            ["bash", str(rl_sh)],
            env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--think-tag-style mistral", res.stdout)
        self.assertIn("--strict", res.stdout)
        self.assertIn("ENABLE_MTP=0", res.stdout)
        self.assertIn("ALLOW_RUNTIME_LORA_UPDATE=1", res.stdout)
        self.assertIn("--optimization.tau_pos 1.0", res.stdout)
        self.assertIn("--optimization.tau_neg 1.05", res.stdout)

        # 5. Zero hardcoded local paths across all Phase 2B SAPO RL files
        owned_files = [
            REPO_ROOT / "training/post/online_audit_reward.py",
            REPO_ROOT / "training/post/reward_plugins.py",
            REPO_ROOT / "training/post/caption_reward_plugins.py",
            REPO_ROOT / "training/post/reward_guard.py",
            REPO_ROOT / "training/post/reward_preflight.py",
            REPO_ROOT / "training/post/rl_recipes.py",
            REPO_ROOT / "training/mistral5_nano/sapo_loss.py",
            REPO_ROOT / "training/mistral5_nano/reward_bridge.py",
            REPO_ROOT / "training/mistral5_nano/nemochonk_4xb300_lora_rl.yaml",
            REPO_ROOT / "training/mistral5_nano/launch_4xb300_lora_rl.sh",
            REPO_ROOT / "training/mistral5_nano/nemochonk_4xb300_lora_sft.yaml",
            REPO_ROOT / "training/mistral5_nano/prepare_nothink_sft_data.py",
            REPO_ROOT / "tests/test_mistral5_sapo_rl.py",
        ]
        for p in owned_files:
            self.assertNotIn("/Users/" + "nitro", p.read_text(encoding="utf-8"), msg=f"Hardcoded path in {p}")


if __name__ == "__main__":
    unittest.main()
