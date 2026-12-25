#!/usr/bin/env python3
"""Offline unit test suite for Unified 4xB300 Quantized-Base LoRA & Merge/Update Guardrails."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.common.profiles import (  # noqa: E402
    MERGE_UPDATE_POLICIES,
    MODEL_PROFILES,
    QUANT_LORA_PROFILES,
    resolve_quant_lora_profile,
    validate_quant_lora_config,
)
from training.quant_lora import merge_policy as mp  # noqa: E402
from training.quant_lora import primitives as qp  # noqa: E402
from training.quant_lora.launcher import build_quant_lora_plan, parse_args  # noqa: E402


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    out = [[0.0] * len(b[0]) for _ in range(len(a))]
    for i in range(len(a)):
        for k in range(len(b)):
            for j in range(len(b[0])):
                out[i][j] += a[i][k] * b[k][j]
    return out


class TestQuantLoRAPrimitives(unittest.TestCase):
    def test_mxfp4_and_nvfp4_exact_roundtrip(self) -> None:
        # Exact representable E2M1 levels across block-32 (MXFP4) and block-16 (NVFP4)
        e2m1_16 = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0,
        ]
        vals32 = e2m1_16 * 2

        p_mx, s_mx = qp.quantize_mxfp4_block_py(vals32)
        rec_mx = qp.dequantize_mxfp4_block_py(p_mx, s_mx)
        for orig, got in zip(vals32, rec_mx):
            self.assertAlmostEqual(orig, got, places=5)

        g_scale = qp.compute_nvfp4_global_scale_py(e2m1_16)
        p_nv, bs_nv = qp.quantize_nvfp4_block_py(e2m1_16, g_scale)
        rec_nv = qp.dequantize_nvfp4_block_py(p_nv, bs_nv, g_scale)
        for orig, got in zip(e2m1_16, rec_nv):
            self.assertAlmostEqual(orig, got, places=3)

        # Matrix helpers with non-divisible padding
        vals_unaligned = [0.25 * (i - 10) for i in range(37)]
        pm, sm, pad_m = qp.quantize_mxfp4_matrix_py(vals_unaligned)
        self.assertEqual(len(qp.dequantize_mxfp4_matrix_py(pm, sm, pad_m)), len(vals_unaligned))
        pn, bsn, gn, pad_n = qp.quantize_nvfp4_matrix_py(vals_unaligned)
        self.assertEqual(
            len(qp.dequantize_nvfp4_matrix_py(pn, bsn, gn, pad_n)), len(vals_unaligned)
        )

    def test_scale_cliff_and_dead_zone_drift(self) -> None:
        # 1) E8M0 block-scale cliff: push 1 weight from 6.0 -> 6.1 so scale doubles (1.0 -> 2.0),
        # causing collateral damage to untouched zero-delta 0.5/1.5/3.0 neighbors.
        base32 = [6.0] + [0.5, 1.5, 3.0] * 10 + [0.5]
        delta_cliff = [0.1] + [0.0] * 31
        drift_mx = qp.analyze_requant_drift_py(base32, delta_cliff, fmt="mxfp4")
        self.assertEqual(drift_mx["scale_flip_rate"], 1.0)
        self.assertAlmostEqual(drift_mx["max_scale_ratio"], 2.0, places=5)
        self.assertGreater(drift_mx["collateral_damaged_ratio"], 0.5)

        # 2) NVFP4 E4M3 has finer ~1.125x scale step & global-scale shift detection
        base32_nv = [6.0] + [0.5, 1.5, 3.0] * 5 + [2.0] * 16
        delta_nv = [0.3] + [0.0] * 31
        flip_nv = qp.compute_block_scale_flip_rate(
            base32_nv, [a + b for a, b in zip(base32_nv, delta_nv)], fmt="nvfp4"
        )
        self.assertTrue(flip_nv["global_scale_changed"])
        self.assertLess(flip_nv["max_scale_ratio"], 1.5)

        # 3) Sub-grid dead-zone absorption: tiny 1e-4 LoRA deltas inside an interior block
        #    (max=4.0 < 6.0 ceiling so scale stays fixed) vanish 100% under RTNE 4-bit requant
        base_interior = [4.0] + [0.5, 1.0, 1.5, 2.0, 3.0] * 6 + [1.0]
        tiny_delta = [1e-4] * 32
        drift_tiny = qp.analyze_requant_drift_py(base_interior, tiny_delta, fmt="mxfp4")
        self.assertGreaterEqual(drift_tiny["dead_zone_absorbed_ratio"], 0.95)
        self.assertEqual(drift_tiny["scale_flip_rate"], 0.0)

    def test_verify_frozen_4bit_state_guards(self) -> None:
        raw_w = b"\x12\x34\x56\x78" * 16
        raw_s = b"\x7f\x7f"
        exp_sha = {
            "layers.0.mlp.experts.packed_weight": qp.compute_bytes_sha256(raw_w),
            "layers.0.mlp.experts.scales": qp.compute_bytes_sha256(raw_s),
        }
        good_snap = {
            "parameters": {
                "layers.0.self_attn.q_proj.lora_a": SimpleNamespace(requires_grad=True, numel=lambda: 1024),
                "layers.0.mlp.router.weight": SimpleNamespace(requires_grad=False, numel=lambda: 512),
            },
            "buffers": {
                "layers.0.mlp.experts.packed_weight": SimpleNamespace(
                    requires_grad=False, nbytes=len(raw_w), raw_bytes=raw_w
                ),
                "layers.0.mlp.experts.scales": SimpleNamespace(
                    requires_grad=False, nbytes=len(raw_s), raw_bytes=raw_s
                ),
            },
        }
        res_ok = qp.verify_frozen_4bit_state(
            good_snap, max_packed_vram_gib=0.01, expected_checksums=exp_sha
        )
        self.assertTrue(res_ok["ok"])
        self.assertEqual(res_ok["unfrozen_4bit_buffers"], [])
        self.assertEqual(res_ok["mutated_checksums"], [])

        # Unfrozen buffer must fail
        bad_grad = dict(good_snap)
        bad_grad["buffers"] = dict(good_snap["buffers"])
        bad_grad["buffers"]["layers.0.mlp.experts.packed_weight"] = SimpleNamespace(
            requires_grad=True, nbytes=len(raw_w), raw_bytes=raw_w
        )
        res_bad_grad = qp.verify_frozen_4bit_state(bad_grad)
        self.assertFalse(res_bad_grad["ok"])
        self.assertIn("layers.0.mlp.experts.packed_weight", res_bad_grad["unfrozen_4bit_buffers"])

        # Mutated packed bytes must fail SHA-256 bit-identity check
        bad_sha = dict(good_snap)
        bad_sha["buffers"] = dict(good_snap["buffers"])
        bad_sha["buffers"]["layers.0.mlp.experts.packed_weight"] = SimpleNamespace(
            requires_grad=False, nbytes=len(raw_w), raw_bytes=b"\xff" * len(raw_w)
        )
        res_bad_sha = qp.verify_frozen_4bit_state(bad_sha, expected_checksums=exp_sha)
        self.assertFalse(res_bad_sha["ok"])
        self.assertIn("layers.0.mlp.experts.packed_weight", res_bad_sha["mutated_checksums"])

        # Exceeding VRAM watermark (e.g. silent BF16 upcast) must fail
        huge_snap = dict(good_snap)
        huge_snap["buffers"] = {
            "layers.0.mlp.experts.packed_weight": SimpleNamespace(
                requires_grad=False, nbytes=int(55 * (1024**3)), raw_bytes=raw_w
            )
        }
        res_vram = qp.verify_frozen_4bit_state(huge_snap, max_packed_vram_gib=28.0)
        self.assertFalse(res_vram["ok"])
        self.assertFalse(res_vram["vram_within_budget"])


class TestQuantLoRAProfilesAndMergePolicy(unittest.TestCase):
    def test_profiles_registry_and_zero_regression(self) -> None:
        # Existing MODEL_PROFILES keys untouched
        self.assertEqual(
            set(MODEL_PROFILES.keys()),
            {"qwen35_27b", "qwen4_35b_a3b", "qwen38_flash_next"},
        )
        self.assertEqual(
            set(QUANT_LORA_PROFILES.keys()),
            {"mistral5_nano", "qwen38_flash_next"},
        )
        self.assertEqual(
            set(MERGE_UPDATE_POLICIES.keys()),
            {
                "zero_merge_adapter_only",
                "selective_non_expert_merge",
                "adapter_concat_svd",
                "dequant_merge_requant_guarded",
            },
        )

        m5 = resolve_quant_lora_profile("nemochonk")
        self.assertEqual(m5.family_id, "mistral5_nano")
        self.assertFalse(m5.has_official_bf16_master)
        self.assertEqual(m5.routed_expert_format, "mxfp4")
        self.assertEqual(m5.topologies["rl_split"].actor_gpus, (0, 1))
        self.assertEqual(m5.topologies["rl_split"].rollout_gpus, (2, 3))
        self.assertTrue(m5.topologies["rl_split"].zero_extra_ref_vram)

        q38 = resolve_quant_lora_profile("qwen3.8-flash-next")
        self.assertEqual(q38.family_id, "qwen38_flash_next")
        self.assertTrue(q38.has_official_bf16_master)
        self.assertTrue(q38.mandatory_ple_cpu_offload_on_4gpu)
        self.assertEqual(q38.topologies["rl_split"].tp, 1)  # single-GPU TP=1 rollout unlocked

        # Mandatory PLE CPU offload on 4xB300 for Qwen3.8
        with self.assertRaises(ValueError):
            validate_quant_lora_config(q38, stage="sft", gpus=4, ple_cpu_offload=False)

        # RL must enforce zero_merge_adapter_only
        with self.assertRaises(ValueError):
            validate_quant_lora_config(
                m5, stage="rl_split", gpus=4, merge_policy_id="selective_non_expert_merge"
            )

        # Tier-2 in RL blocked unless explicitly unlocked
        with self.assertRaises(ValueError):
            validate_quant_lora_config(
                m5, stage="rl_split", gpus=4, tier_id="tier2_routed_experts"
            )

    def test_selective_non_expert_merge_vs_4bit_rejection(self) -> None:
        manifest = {
            "quantization": {
                "quant_algo": "NVFP4",
                "dense_format": "FP8",
                "exclude_modules": ["*router*", "*ple*", "*lm_head*"],
            }
        }
        safe_targets = [
            "model.language_model.layers.0.linear_attn.in_proj",
            "model.language_model.layers.3.self_attention.linear_qkv",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj",
        ]
        ok_res = mp.plan_selective_non_expert_merge(
            safe_targets, manifest, profile_id="qwen38_flash_next"
        )
        self.assertTrue(ok_res["ok"])
        self.assertTrue(ok_res["routed_experts_untouched"])
        self.assertTrue(ok_res["requires_fp8_input_scale_recalibration"])

        bad_targets = safe_targets + [
            "model.language_model.layers.0.mlp.experts.0.gate_proj",
        ]
        bad_res = mp.plan_selective_non_expert_merge(
            bad_targets, manifest, profile_id="qwen38_flash_next"
        )
        self.assertFalse(bad_res["ok"])
        self.assertEqual(len(bad_res["rejected_4bit_targets"]), 1)

        router_res = mp.plan_selective_non_expert_merge(
            ["model.language_model.layers.0.mlp.router"],
            manifest,
            profile_id="qwen38_flash_next",
        )
        self.assertFalse(router_res["ok"])
        self.assertEqual(len(router_res["rejected_forbidden_targets"]), 1)

    def test_dequant_merge_requant_hard_block_and_drift_gate(self) -> None:
        expert_targets = ["layers.0.mlp.experts.linear_fc1"]

        # Hard-blocked by default on Mistral 5 Nano
        r0 = mp.plan_dequant_merge_requant_guarded(
            expert_targets, profile_id="mistral5_nano"
        )
        self.assertFalse(r0["ok"])

        # Only one flag is NOT enough
        r1 = mp.plan_dequant_merge_requant_guarded(
            expert_targets, profile_id="mistral5_nano", allow_destructive_4bit_requant=True
        )
        self.assertFalse(r1["ok"])

        # Both flags allow guarded destructive path with QAD
        r2 = mp.plan_dequant_merge_requant_guarded(
            expert_targets,
            profile_id="mistral5_nano",
            allow_destructive_4bit_requant=True,
            with_qad=True,
        )
        self.assertTrue(r2["ok"])

        # Qwen3.8 with official BF16 master + QAD succeeds cleanly without destructive flag
        r3 = mp.plan_dequant_merge_requant_guarded(
            expert_targets,
            profile_id="qwen38_flash_next",
            bf16_master_path="/mock/qwen38_bf16",
            with_qad=True,
        )
        self.assertTrue(r3["ok"])
        self.assertEqual(r3["merge_path"], "bf16_master_single_pass_qad")
        self.assertEqual(
            set(r3["drift_gate_thresholds"].keys()),
            {
                "max_logit_kl_nats",
                "min_router_top10_agreement",
                "max_scale_flip_rate",
                "max_accuracy_drop_pp",
                "max_nothink_leak_count",
            },
        )

        # Drift gate thresholds
        gate_pass = mp.evaluate_merge_drift_gate(
            {
                "logit_kl_nats": 0.011,
                "router_top10_agreement": 0.985,
                "scale_flip_rate": 0.004,
                "accuracy_drop_pp": 0.15,
                "nothink_leak_count": 0,
            }
        )
        self.assertTrue(gate_pass["ok"])

        gate_fail = mp.evaluate_merge_drift_gate(
            {
                "logit_kl_nats": 0.05,
                "router_top10_agreement": 0.91,
                "scale_flip_rate": 0.03,
                "accuracy_drop_pp": 0.8,
                "nothink_leak_count": 2,
            }
        )
        self.assertFalse(gate_fail["ok"])
        self.assertEqual(len(gate_fail["failures"]), 5)

    def test_adapter_concat_bit_exact_and_svd_energy_guard(self) -> None:
        a1 = [
            [1.0, 0.5, -0.2, 0.3, 0.1, -0.4],
            [-0.3, 0.8, 0.4, -0.1, 0.6, 0.2],
        ]
        b1 = [
            [0.4, -0.2],
            [0.7, 0.5],
            [-0.1, 0.9],
            [0.3, -0.6],
            [0.2, 0.1],
        ]
        a2 = [
            [0.2, -0.7, 0.5, 0.8, -0.3, 0.1],
            [0.6, 0.1, -0.9, 0.2, 0.4, -0.5],
        ]
        b2 = [
            [-0.5, 0.3],
            [0.2, -0.8],
            [0.6, 0.4],
            [-0.7, 0.1],
            [0.9, -0.2],
        ]
        s1, s2 = 2.0, 0.5

        # Reference stacked matrix: s1*(B1@A1) + s2*(B2@A2)
        m1 = _matmul(b1, a1)
        m2 = _matmul(b2, a2)
        ref = [
            [s1 * m1[r][c] + s2 * m2[r][c] for c in range(len(a1[0]))]
            for r in range(len(b1))
        ]

        # 1) Exact block concatenation (max_rank=4 == 2+2)
        exact = mp.consolidate_adapters_concat_svd_py(
            [
                {"a": a1, "b": b1, "scaling": s1},
                {"a": a2, "b": b2, "scaling": s2},
            ],
            max_rank=4,
        )
        self.assertTrue(exact["ok"])
        self.assertEqual(exact["mode"], "exact_concat")
        self.assertEqual(exact["output_rank"], 4)
        got_exact = _matmul(exact["b"], exact["a"])
        for r in range(len(ref)):
            for c in range(len(ref[0])):
                self.assertAlmostEqual(ref[r][c], got_exact[r][c], places=10)

        # 2) Compressible rank-4 -> rank-2 SVD passes >= 99% energy gate
        a_small = [[1e-3 * x for x in row] for row in a2]
        svd_ok = mp.consolidate_adapters_concat_svd_py(
            [
                {"a": a1, "b": b1, "scaling": s1},
                {"a": a_small, "b": b2, "scaling": 1.0},
            ],
            max_rank=2,
            min_energy_ratio=0.99,
        )
        self.assertTrue(svd_ok["ok"])
        self.assertEqual(svd_ok["mode"], "svd_truncated")
        self.assertGreaterEqual(svd_ok["energy_ratio"], 0.999)

        # Verify SVD reconstruction matches dominant rank-2 matrix closely
        rec_svd = _matmul(svd_ok["b"], svd_ok["a"])
        max_err = max(
            abs(s1 * m1[r][c] - rec_svd[r][c])
            for r in range(len(m1))
            for c in range(len(m1[0]))
        )
        self.assertLess(max_err, 5e-3)

        # 3) Equal-energy orthogonal rank-4 truncated to rank-1 MUST fail 99% gate
        eye4 = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        svd_fail = mp.consolidate_adapters_concat_svd_py(
            [
                {"a": eye4[:2], "b": [row[:2] for row in eye4], "scaling": 1.0},
                {"a": eye4[2:], "b": [row[2:] for row in eye4], "scaling": 1.0},
            ],
            max_rank=1,
            min_energy_ratio=0.99,
        )
        self.assertFalse(svd_fail["ok"])
        self.assertAlmostEqual(svd_fail["energy_ratio"], 0.25, places=6)


class TestLaunchersAndServingScripts(unittest.TestCase):
    def test_launcher_plans_and_run_quant_lora_dry_run(self) -> None:
        run_sh = REPO_ROOT / "training" / "quant_lora" / "run_quant_lora.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(run_sh)]).returncode, 0)

        for family in ("mistral5_nano", "qwen38_flash_next"):
            for stage in ("sft", "rl_split"):
                args = parse_args(["--model-family", family, "--stage", stage])
                plan = build_quant_lora_plan(args)
                self.assertTrue(plan["dry_run"])
                self.assertEqual(plan["model_family"], family)
                self.assertEqual(plan["merge_policy"]["policy_id"], "zero_merge_adapter_only")
                if family == "qwen38_flash_next":
                    self.assertTrue(plan["vram_budget"]["ple_cpu_offload"])
                    self.assertEqual(plan["env"]["PLE_CPU_OFFLOAD"], "1")
                if stage == "rl_split":
                    self.assertIn("nemo_rl.cli.app", plan["cmd"])
                    self.assertIn("--experiment.base_model", plan["cmd"])
                    self.assertIn("--experiment.output_dir", plan["cmd"])
                    if family == "mistral5_nano":
                        rollout_cmds = [c for c in plan["commands"] if c["role"].startswith("rollout_")]
                        self.assertEqual(len(rollout_cmds), 2)
                        for rc in rollout_cmds:
                            self.assertEqual(rc["env"]["ENABLE_NOTHINK_PATCH"], "1")
                            self.assertEqual(rc["env"]["ENABLE_MTP"], "0")

                # Shell dry-run returns exit 0 and emits valid JSON with --print-plan
                proc = subprocess.run(
                    ["bash", str(run_sh), "--model-family", family, "--stage", stage, "--print-plan"],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                parsed = json.loads(proc.stdout)
                self.assertTrue(parsed["dry_run"])
                self.assertEqual(parsed["model_family"], family)

        # Default Dry-Run human output (no --launch)
        proc_def = subprocess.run(
            ["bash", str(run_sh), "--model-family", "qwen38_flash_next", "--stage", "rl_split"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("[DRY-RUN]", proc_def.stdout)
        self.assertIn("serve_qwen38_quant_lora.sh", proc_def.stdout)
        self.assertIn("ALLOW_RUNTIME_LORA_UPDATE=1", proc_def.stdout)

    def test_serve_qwen38_quant_lora_dry_run(self) -> None:
        serve_sh = REPO_ROOT / "inference" / "serve_qwen38_quant_lora.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(serve_sh)]).returncode, 0)

        # Docker DP4xTP1 (TP_SIZE=1) + LoRA + runtime updating + strict quant + PLE offload
        res_docker = subprocess.run(
            ["bash", str(serve_sh)],
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": "/tmp",
                "DRY_RUN": "1",
                "TP_SIZE": "1",
                "ENABLE_LORA": "1",
                "MAX_LORAS": "4",
                "MAX_LORA_RANK": "64",
                "LORA_MODULES": "sft=/loras/sft rl=/loras/rl",
                "ALLOW_RUNTIME_LORA_UPDATE": "1",
                "VLLM_STRICT_QUANT_SCHEME": "1",
                "PLE_CPU_OFFLOAD": "1",
            },
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("docker run", res_docker.stdout)
        self.assertIn("--enable-lora", res_docker.stdout)
        self.assertIn("VLLM_ALLOW_RUNTIME_LORA_UPDATING=True", res_docker.stdout)
        self.assertIn("VLLM_STRICT_QUANT_SCHEME=1", res_docker.stdout)
        self.assertIn("VLLM_PLE_CPU_OFFLOAD=1", res_docker.stdout)

        # Local backend TP2
        res_local = subprocess.run(
            ["bash", str(serve_sh)],
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": "/tmp",
                "BACKEND": "local",
                "DRY_RUN": "1",
                "TP_SIZE": "2",
                "MODEL": "Qwen/Qwen3.8-Flash-Next-FP8",
                "ENABLE_LORA": "1",
                "ALLOW_RUNTIME_LORA_UPDATE": "1",
            },
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("vllm serve", res_local.stdout)
        self.assertIn("--tensor-parallel-size 2", res_local.stdout)
        self.assertIn("VLLM_ALLOW_RUNTIME_LORA_UPDATING=True", res_local.stdout)

        # TP_SIZE=4 without EXPERT_PARALLEL=1 must reject cleanly (num_kv_heads=2)
        res_bad_tp = subprocess.run(
            ["bash", str(serve_sh)],
            env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "DRY_RUN": "1", "TP_SIZE": "4"},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res_bad_tp.returncode, 0)

    def test_merge_policy_cli_dry_run_and_zero_hardcoded_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path = Path(td) / "hf_quant_config.json"
            manifest_path.write_text(
                json.dumps({"quantization": {"quant_algo": "MXFP4", "dense_format": "MXFP8"}}),
                encoding="utf-8",
            )
            # Blocked destructive 4-bit merge exits 2
            rc_blocked = mp.main(
                [
                    "--strategy", "dequant_merge_requant_guarded",
                    "--model-family", "mistral5_nano",
                    "--quant-manifest", str(manifest_path),
                    "--targets", "layers.0.mlp.experts.linear_fc1",
                ]
            )
            self.assertEqual(rc_blocked, 2)

            # Safe selective merge exits 0
            rc_ok = mp.main(
                [
                    "--strategy", "selective_non_expert_merge",
                    "--model-family", "mistral5_nano",
                    "--quant-manifest", str(manifest_path),
                    "--targets", "layers.0.self_attn.q_proj", "layers.0.mlp.shared_expert.up_proj",
                ]
            )
            self.assertEqual(rc_ok, 0)

        # AGENTS.md Rule 1: Zero hardcoded local paths
        owned_files = [
            REPO_ROOT / "training" / "common" / "profiles.py",
            REPO_ROOT / "training" / "quant_lora" / "__init__.py",
            REPO_ROOT / "training" / "quant_lora" / "primitives.py",
            REPO_ROOT / "training" / "quant_lora" / "merge_policy.py",
            REPO_ROOT / "training" / "quant_lora" / "launcher.py",
            REPO_ROOT / "training" / "quant_lora" / "run_quant_lora.sh",
            REPO_ROOT / "training" / "mistral5_nano" / "frozen_mxfp4_lora.py",
            REPO_ROOT / "inference" / "serve_qwen38_quant_lora.sh",
            REPO_ROOT / "tests" / "test_quant_lora_unified.py",
        ]
        for path in owned_files:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("/Users/" + "nitro", text, msg=f"Hardcoded local path in {path}")


if __name__ == "__main__":
    unittest.main()
