#!/usr/bin/env python3
"""Comprehensive v3.0 unit and integration tests for CPT-SFT pipeline upgrade.

Validates:
  - Modular streaming batch/shard runner & crash-safe resume (`batch_runner.py`)
  - Cross-batch canonical consolidation + OOD locks + junk discard (`canonical_store.py`)
  - Read-only Assert x Datawheel alignment + 3 coverage rates + ambiguity tagging (`asset_aligner.py`)
  - Audit template hygiene, CJK typo regex, family folding, 10 archetypes & rule triplets (`template_rule_registry.py`)
  - CoT v0.5 rule-grounded generation + CPT prose JSON-strip (`gen_cot_from_qa.py`)
  - ImageGen v2 patent/sports domains + T1 3-way triage (`build_v2_image_pipeline.py`)
  - Line B V6->v11 prompt assembly + v7-vs-v6_1 dedup (`build_v6_edit_pairs.py`)
  - Midtrain OOD/consumed/template-family guards (`build_mm_wiki_cpt.py`)
  - Unified SFT `rule_grounded_audit_sft` + `--sft-mixed-budget` + `--template-exclusion-map` (`refactor_v1_v4_pipeline.py`)
  - Pro-deferred DPO multi-run aggregation + template-quarantine miner (`enhance_flash_to_pro.py`, `error_cluster_miner.py`)
  - Dual-model readiness & orchestrator Lite/Flash focus (`model_profiles.py`, `orchestrator.py`)
  - Idempotent MTP weight grafting (`tools/graft_mtp_weights.py`) & B300 Flash-Next shell contracts
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
PIPELINE_DIR = TRAINING_DIR / "pipeline"
FLASH_DIR = TRAINING_DIR / "flash"
LITE_DIR = TRAINING_DIR / "lite"
PRO_DIR = TRAINING_DIR / "pro"
TOOLS_DIR = REPO_ROOT / "tools"

for _p in (PIPELINE_DIR, FLASH_DIR, PRO_DIR, TOOLS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import asset_aligner  # noqa: E402
import batch_runner  # noqa: E402
import build_mm_wiki_cpt as cpt_builder  # noqa: E402
import build_v2_image_pipeline as v2_img  # noqa: E402
import build_v6_edit_pairs as v6_edit  # noqa: E402
import canonical_store  # noqa: E402
import enhance_flash_to_pro as pro_enh  # noqa: E402
import error_cluster_miner as pro_miner  # noqa: E402
import gen_cot_from_qa as cot_gen  # noqa: E402
import graft_mtp_weights as mtp_graft  # noqa: E402
import model_profiles  # noqa: E402
import orchestrator  # noqa: E402
import refactor_v1_v4_pipeline as sft_refactor  # noqa: E402
import template_rule_registry as tpl_reg  # noqa: E402
from schemas import AUDIT_ARCHETYPES, EXCLUDED_OOD_RUNS, JUNK_DISCARD_RUNS  # noqa: E402


class V3AuditTemplatePipelineTests(unittest.TestCase):
    def test_batch_runner_sharding_equivalence_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            records = [{"sample_id": f"id_{i:02d}", "val": i} for i in range(11)]
            in_path = tmp_p / "input.jsonl"
            batch_runner.atomic_write_jsonl(in_path, records)

            def _double_val(batch: list[dict[str, Any]], _bidx: int) -> list[dict[str, Any]]:
                return [{"sample_id": r["sample_id"], "val2": r["val"] * 2} for r in batch]

            single_out = tmp_p / "single.jsonl"
            s_report = batch_runner.run_batched_stage(
                [in_path],
                single_out,
                _double_val,
                config=batch_runner.BatchConfig(batch_size=3, shard_index=0, num_shards=1),
            )
            self.assertEqual(s_report["output_rows"], 11)
            self.assertFalse(s_report["resumed_from_completed"])

            # Resume run on already-completed single_out should skip compute
            res_report = batch_runner.run_batched_stage(
                [in_path],
                single_out,
                _double_val,
                config=batch_runner.BatchConfig(batch_size=3, shard_index=0, num_shards=1, resume=True),
            )
            self.assertTrue(res_report["resumed_from_completed"])
            self.assertGreater(res_report["batches_skipped_resume"], 0)

            # 2-shard run + merge_shards equals single-shard result
            sh0 = tmp_p / "shard_0.jsonl"
            sh1 = tmp_p / "shard_1.jsonl"
            batch_runner.run_batched_stage(
                [in_path],
                sh0,
                _double_val,
                config=batch_runner.BatchConfig(batch_size=3, shard_index=0, num_shards=2),
            )
            batch_runner.run_batched_stage(
                [in_path],
                sh1,
                _double_val,
                config=batch_runner.BatchConfig(batch_size=3, shard_index=1, num_shards=2),
            )
            merged_out = tmp_p / "merged.jsonl"
            m_report = batch_runner.merge_shards(
                [sh0, sh1],
                merged_out,
                dedup_key_fn=lambda r: str(r["sample_id"]),
            )
            self.assertEqual(m_report["rows_written"], 11)

            single_map = {r["sample_id"]: r["val2"] for r in batch_runner.iter_records_stream([single_out])}
            merged_map = {r["sample_id"]: r["val2"] for r in batch_runner.iter_records_stream([merged_out])}
            self.assertEqual(single_map, merged_map)

    def test_canonical_store_consolidates_batches_and_locks_ood(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "store"
            report = canonical_store._run_demo(out_dir, batch_size=2)
            self.assertEqual(report["final_rows_by_store"]["cpt_master"], 3)
            self.assertEqual(report["final_rows_by_store"]["dpo_inventory"], 1)
            self.assertEqual(report["final_rows_by_store"]["ood_eval"], 1)
            self.assertEqual(report["duplicates_skipped_by_store"].get("cpt_master"), 1)
            self.assertIn("sch_v04", report["ood_redirected_by_run"])
            self.assertIn("trial100", report["junk_discarded_by_run"])

            # Incremental merge_existing=True on identical input adds zero duplicates
            inc_file = Path(tmp) / "inc_b007.jsonl"
            batch_runner.atomic_write_jsonl(
                inc_file,
                [
                    {
                        "sample_id": "demo_prose_03_inc",
                        "doc_family_id": "fam_03",
                        "channel": "ch_qa_knowledge_prose",
                        "images": [],
                        "messages": [{"role": "assistant", "content": "[领域知识] remaining_v04 净增量条目 03。"}],
                    },
                    {
                        "sample_id": "demo_prose_04_inc",
                        "doc_family_id": "fam_04",
                        "channel": "ch_qa_knowledge_prose",
                        "images": [],
                        "messages": [{"role": "assistant", "content": "[领域知识] b007 新增长尾条目 04。"}],
                    },
                ],
            )
            report2 = canonical_store.consolidate_batches(
                [canonical_store.BatchInputSpec(path=inc_file, source_batch="b007", source_run="remaining_v04")],
                out_dir,
                batch_size=2,
                merge_existing=True,
            )
            self.assertEqual(report2["net_new_rows_by_store"].get("cpt_master"), 1)
            self.assertEqual(report2["duplicates_skipped_by_store"].get("cpt_master"), 1)
            self.assertEqual(report2["final_rows_by_store"]["cpt_master"], 4)

    def test_asset_aligner_coverage_and_ambiguity_tagging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            assert_data, dw_data = asset_aligner.build_demo_asset_inputs()
            # Add cross-domain "Diesel" ambiguity + 2-letter ISO "bo" false-positive trap
            assert_data["links"].append(
                {
                    "entity_id": "kb_diesel_train",
                    "title": "柴油机车（Diesel）",
                    "source_domain": "anime_char",
                    "priority": "P2",
                    "image_route": "t2i_character",
                    "status": "needs_identity_review",
                    "approved_asset_ids": [],
                }
            )
            assert_data["links"].append(
                {
                    "entity_id": "kb_bo_char",
                    "title": "波比（Bo）",
                    "source_domain": "anime_char",
                    "priority": "P2",
                    "image_route": "t2i_character",
                    "status": "needs_identity_review",
                    "approved_asset_ids": [],
                }
            )
            dw_data["items"].append(
                {
                    "source_manifest": "luxury_brands.json",
                    "domain": "luxury",
                    "canonical_entity_id": "luxury:diesel",
                    "slug": "diesel",
                    "name_en": "Diesel",
                    "name_zh": "迪赛",
                    "local_path": "assets/brand_logos/luxury_100/041_diesel.svg",
                    "is_synthetic_image": False,
                }
            )
            dw_data["items"].append(
                {
                    "source_manifest": "flags_and_emblems.json",
                    "domain": "official_flag",
                    "canonical_entity_id": "flag:bo",
                    "slug": "bo",
                    "name_en": "Bolivia",
                    "name_zh": "玻利维亚",
                    "local_path": "assets/flags/bo.svg",
                    "is_synthetic_image": False,
                }
            )

            report = asset_aligner.align_and_evaluate_standard_assets(
                assert_data=assert_data,
                datawheel_data=dw_data,
                output_dir=out_dir,
            )
            metrics = report["assert_three_coverage_metrics"]
            self.assertIn("raw_entry_mapped_rate", metrics)
            self.assertIn("dedup_entity_approved_rate", metrics)
            self.assertIn("visual_required_approved_rate", metrics)
            self.assertEqual(report["asset_health_audit"]["synthetic_in_standard_approved"], 0)
            self.assertGreaterEqual(report["unified_canonical_summary"]["cross_repo_merged_records"], 1)

            rescues = list(
                batch_runner.iter_records_stream([out_dir / "canonical/standard_assets/cross_repo_rescue_candidates.jsonl"])
            )
            by_ent = {r["entity_id"]: r for r in rescues}
            self.assertIn("kb_diesel_train", by_ent)
            self.assertEqual(
                by_ent["kb_diesel_train"]["matched_datawheel_assets"][0]["rescue_confidence"],
                "cross_domain_disambiguate",
            )
            # 2-letter flag ISO code "bo" must not pollute unrelated anime entity
            self.assertNotIn("kb_bo_char", by_ent)

    def test_template_rule_registry_hygiene_cjk_regex_folding_and_triplets(self) -> None:
        # CJK-adjacent JSON typo fix (`即判treue` -> `即判true`)
        hyg = tpl_reg.audit_template_hygiene(
            {
                "id": 999,
                "title": "IP_test_cjk_json",
                "rel": ["brand:Demo"],
                "body_head": '规则满足即判treue，请输出合法 JSON：{"res": true, "reason": "ok"}。',
            }
        )
        self.assertEqual(hyg["disposition"], "active_ip")
        self.assertIn("broken_json_schema", hyg["flags"])
        self.assertIn("即判true", hyg["sanitized_body"])

        sample_path = FLASH_DIR / "examples" / "audit_templates_v3_sample.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            report = tpl_reg.run_template_registry_pipeline(
                sample_path,
                out_dir,
                batch_size=5,
                shard_index=0,
                num_shards=1,
            )
            self.assertEqual(report["disposition_counts"]["quarantine_paste_bug"], 2)
            self.assertEqual(report["disposition_counts"]["quarantine_test_junk"], 2)
            self.assertEqual(report["disposition_counts"]["route_auxiliary_non_ip"], 4)
            self.assertLess(report["folded_active_families"], report["active_ip_templates"])
            for arch in AUDIT_ARCHETYPES:
                self.assertGreaterEqual(report["archetype_counts"].get(arch, 0), 1, f"Missing archetype {arch}")

            self.assertEqual(report["sft_rule_scenarios_rows"], report["folded_active_families"] * 3)
            triplets = list(
                batch_runner.iter_records_stream([out_dir / "canonical/templates/template_sft_rule_scenarios.jsonl"])
            )
            roles = [r["rule_triplet_role"] for r in triplets]
            self.assertEqual(roles.count("clause_satisfied_positive"), report["folded_active_families"])
            self.assertEqual(roles.count("single_clause_flip_negative"), report["folded_active_families"])
            self.assertEqual(roles.count("clean_direct_rule_twin"), report["folded_active_families"])
            for r in triplets:
                self.assertEqual(r["channel"], "rule_grounded_audit_sft")
                if r["rule_triplet_role"] == "clean_direct_rule_twin":
                    self.assertFalse(r["enable_thinking"])
                else:
                    self.assertTrue(r["enable_thinking"])
                    self.assertIn("<think>", r["messages"][-1]["content"])

    def test_cot_v05_mode_and_prose_strips_json(self) -> None:
        v04_records = cot_gen.load_jsonl(FLASH_DIR / "examples" / "qa_kb_v04_example.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = cot_gen.run_cot_generation_pipeline(
                qa_records=v04_records,
                output_dir=out_dir,
                cot_mode="template_rule_v05",
                mode="mock",
                seed=42,
            )
            self.assertEqual(manifest["schema"], "qa_cot_v0.5")
            self.assertGreater(manifest["cot_passed_rows"], 0)
            self.assertEqual(manifest["midtrain_prose_rows"], manifest["cot_passed_rows"])

            prose_rows = cot_gen.load_jsonl(out_dir / "qa_midtrain_prose.jsonl")
            for r in prose_rows:
                self.assertEqual(len(r["messages"]), 1)
                self.assertEqual(r["messages"][0]["role"], "assistant")
                content = r["messages"][0]["content"]
                self.assertNotIn("<think>", content)
                self.assertNotIn('{"res":', content)

    def test_v2_image_pipeline_t1_triage_patent_and_sports(self) -> None:
        entities = [
            {
                "entity_id": "pat_saddle_bag",
                "doc_family_id": "fam_pat_bag",
                "title": "经典马鞍包外观设计专利",
                "domain": "design_patent",
                "mm": True,
                "ref_images": ["/demo/ref/bag_std.png"],
                "doc_text": "非对称弧面盖体、马蹄锁扣与斜向双轨缝线。",
            },
            {
                "entity_id": "ncaa_sample_conference",
                "doc_family_id": "fam_ncaa_league",
                "title": "示例大学体育联盟",
                "domain": "collegiate",
                "sub_entities": [
                    {
                        "sub_id": "club_u1",
                        "sub_kind": "crest",
                        "title": "示例U1队",
                        "doc_text": "主色深红配白边盾徽。",
                    }
                ],
            },
        ]
        t1_records = [
            {
                "sample_id": "t1_faith_01",
                "entity_id": "pat_saddle_bag",
                "doc_family_id": "fam_pat_bag",
                "title": "马鞍包标准结构图",
                "verdict": "faithful",
                "faithfulness": 0.90,
                "quality": 0.92,
                "derivative_style": False,
                "gen_image": "/demo/t1/faith_bag.png",
            },
            {
                "sample_id": "t1_deriv_01",
                "entity_id": "pat_saddle_bag",
                "doc_family_id": "fam_pat_bag_deriv",
                "title": "马鞍包二创风格改绘",
                "verdict": "derivative",
                "faithfulness": 0.62,
                "quality": 0.88,
                "derivative_style": True,
                "gen_image": "/demo/t1/deriv_bag.png",
                "ref_image": "/demo/ref/bag_std.png",
                "reason": "像素化改绘但保留马蹄锁扣与弧面盖体拓扑。",
            },
            {
                "sample_id": "t1_rej_01",
                "entity_id": "pat_saddle_bag",
                "doc_family_id": "fam_pat_bag_rej",
                "title": "普通托特包错图",
                "verdict": "reject",
                "faithfulness": 0.20,
                "quality": 0.45,
                "gen_image": "/demo/t1/rej_tote.png",
                "ref_image": "/demo/ref/bag_std.png",
                "reason": "结构错乱，丢失关键马蹄锁扣",
            },
            {
                "sample_id": "t1_locked_01",
                "locked_consumed": True,
                "verdict": "faithful",
                "gen_image": "/demo/t1/locked.png",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = v2_img.run_v2_image_pipeline(
                entities=entities,
                t1_triage_records=t1_records,
                output_dir=out_dir,
                mode="mock",
            )
            t1_sum = manifest["t1_triage_summary"]
            self.assertEqual(t1_sum["verdict_counts"]["faithful"], 1)
            self.assertEqual(t1_sum["verdict_counts"]["derivative"], 1)
            self.assertEqual(t1_sum["verdict_counts"]["reject"], 1)
            self.assertEqual(t1_sum["locked_consumed_skipped"], 1)
            self.assertEqual(t1_sum["faithful_positives_extracted"], 1)
            self.assertEqual(t1_sum["derivative_pairs_built"], 1)
            self.assertEqual(t1_sum["reject_cf_pairs_built"], 1)

            deriv_rows = cot_gen.load_jsonl(out_dir / "v2_derivative_pairs.jsonl")
            self.assertEqual(len(deriv_rows), 1)
            self.assertEqual(deriv_rows[0]["channel"], "ch_v2_derivative_pair")

    def test_v6_edit_pairs_line_b_and_v7_dedup(self) -> None:
        prompt = v6_edit.build_v11_omni_edit_prompt("brand_logo", "Swoosh Logo", [120, 200, 340, 420])
        self.assertIn("crisp-edged", prompt)
        self.assertIn("keep the product geometry, lighting and perspective unchanged", prompt)

        sample_in = FLASH_DIR / "examples" / "v6_edit_inventory_sample.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = v6_edit.run_v6_edit_pairs_pipeline(
                [sample_in],
                out_dir,
                batch_size=3,
            )
            self.assertGreaterEqual(manifest["v7_dedup_summary"]["v7_skipped_v3_t"], 1)
            pk = manifest["pair_kind_counts"]
            self.assertGreaterEqual(pk.get("edit_before_after_cf", 0), 1)
            self.assertGreaterEqual(pk.get("subject_vs_background_host", 0), 1)
            self.assertGreaterEqual(pk.get("obfuscated_logo_evasion", 0), 1)
            self.assertGreaterEqual(pk.get("title_image_conflict_sft", 0), 1)

    def test_midtrain_ood_consumed_template_guards_and_sft_budget(self) -> None:
        base = cpt_builder.build_demo_records()
        extra = [
            {
                "sample_id": "sch_v04_leak_attempt",
                "doc_family_id": "fam_sch_v04_trap",
                "source_run": "sch_v04",
                "channel": "ch_qa_knowledge_prose",
                "images": [],
                "messages": [{"role": "assistant", "content": "[OOD] sch_v04 不得进主池。"}],
            },
            {
                "sample_id": "already_consumed_ckpt2257",
                "doc_family_id": "fam_consumed_01",
                "channel": "ch_text_doc",
                "images": [],
                "messages": [{"role": "assistant", "content": "已被 checkpoint-2257 消费的条目。"}],
            },
            {
                "sample_id": "heldout_tpl_cpt_01",
                "doc_family_id": "fam_tpl_ok",
                "template_family_id": "tpl_eval_sealed_01",
                "channel": "ch_text_doc",
                "images": [],
                "messages": [{"role": "assistant", "content": "密封评估模板族不得进入训练。"}],
            },
            {
                "sample_id": "accidental_rule_sft_in_cpt",
                "doc_family_id": "fam_rule_sanitized",
                "channel": "rule_grounded_audit_sft",
                "enable_thinking": True,
                "images": [],
                "messages": [
                    {"role": "system", "content": "审核专家"},
                    {"role": "user", "content": "问题：Demo规则测试？"},
                    {"role": "assistant", "content": "<think>\n推演边界\n</think>\n\n结论文本。"},
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            mid_dir = Path(tmp) / "mid"
            manifest = cpt_builder.build_midtrain_bundle(
                base + extra,
                mid_dir,
                val_ratio=0.18,
                excluded_runs=("sch_v04", "sch_ood"),
                consumed_ids={"already_consumed_ckpt2257"},
                excluded_template_families={"tpl_eval_sealed_01"},
            )
            audit = manifest["qa_cpt_risk_audit"]
            self.assertEqual(audit["ood_run_rows_blocked"], 1)
            self.assertEqual(audit["incremental_already_consumed_skipped"], 1)
            self.assertEqual(audit["template_family_overlap"], 0)
            self.assertEqual(audit["raw_chatml_in_cpt_count"], 0)
            self.assertGreaterEqual(audit["raw_chatml_sanitized_to_prose"], 1)

            # Unified SFT: rule_grounded_audit_sft channel preserved + template exclusion + sft_mixed budget cap
            v1_v4 = sft_refactor.load_records_auto(FLASH_DIR / "examples" / "v1_v4_legacy_sample.jsonl")
            rule_sft = [
                {
                    "sample_id": "rule_sft_keep_pos",
                    "doc_family_id": "fam_keep_01",
                    "template_family_id": "tpl_keep_01",
                    "channel": "rule_grounded_audit_sft",
                    "rule_triplet_role": "clause_satisfied_positive",
                    "enable_thinking": True,
                    "messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "<think>\nt\n</think>\n{\"res\":true}"}],
                },
                {
                    "sample_id": "rule_sft_keep_direct",
                    "doc_family_id": "fam_keep_01",
                    "template_family_id": "tpl_keep_01",
                    "channel": "rule_grounded_audit_sft",
                    "rule_triplet_role": "clean_direct_rule_twin",
                    "enable_thinking": False,
                    "messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "{\"res\":false}"}],
                },
                {
                    "sample_id": "rule_sft_leak_drop",
                    "doc_family_id": "fam_leak_02",
                    "template_family_id": "tpl_eval_sealed_01",
                    "channel": "rule_grounded_audit_sft",
                    "enable_thinking": True,
                    "messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
                },
            ] + [
                {
                    "sample_id": f"rem_sft_mixed_{i}",
                    "doc_family_id": f"fam_rem_{i}",
                    "source_run": "remaining_v04",
                    "cate_id": f"cat_{i % 3}",
                    "task_type": "fact" if i % 2 == 0 else "audit",
                    "enable_thinking": True,
                    "messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": f"<think>\nR{i}\n</think>\nA{i}"}],
                }
                for i in range(12)
            ]
            train_out, val_out, summary = sft_refactor.build_unified_sft_bundle(
                v1_v4,
                rule_sft,
                sft_arm="ood_plus_qa_cot",
                excluded_template_families={"tpl_eval_sealed_01"},
                sft_mixed_budget=4,
                val_ratio=0.2,
                seed=42,
            )
            self.assertEqual(summary["template_families_excluded_count"], 1)
            self.assertEqual(summary["template_family_overlap"], 0)
            self.assertTrue(summary["sft_mixed_cap_applied"])
            self.assertEqual(summary["sft_mixed_before_cap"], 12)
            self.assertEqual(summary["sft_mixed_after_cap"], 4)
            rule_rows = [r for r in (train_out + val_out) if r.get("channel") == "rule_grounded_audit_sft"]
            self.assertEqual(len(rule_rows), 2)
            self.assertEqual({r["enable_thinking"] for r in rule_rows}, {True, False})

    def test_pro_deferred_dpo_aggregation_and_quarantine_miner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            p_rem = tmp_p / "remaining_v04_dpo.jsonl"
            p_sch = tmp_p / "sch_v04_dpo.jsonl"
            p_trial = tmp_p / "trial100_dpo.jsonl"
            batch_runner.atomic_write_jsonl(
                p_rem,
                [
                    {"sample_id": "d1", "rejected_response": "bad_1"},
                    {"sample_id": "d1", "rejected_response": "bad_1"},  # duplicate
                    {"sample_id": "d2", "rejected_response": "bad_2"},
                ],
            )
            batch_runner.atomic_write_jsonl(p_sch, [{"sample_id": "sch1", "rejected_response": "ood"}])
            batch_runner.atomic_write_jsonl(p_trial, [{"sample_id": "t1", "rejected_response": "junk"}])

            agg, report = pro_enh.aggregate_dpo_rejected_runs([p_rem, p_sch, p_trial])
            self.assertEqual(report["kept_rows"], 2)
            self.assertEqual(report["duplicates_removed"], 1)
            self.assertEqual(report["ood_blocked"], 1)
            self.assertEqual(report["junk_discarded"], 1)
            self.assertEqual(len(agg), 2)

            # Error cluster miner routes quarantined paste-bug template to fix_template_prompt_bug
            quarantine = [{"id": 7, "title": "IP_marvel_paste_bug", "disposition": "quarantine_paste_bug", "paste_bug_reasons": ["cross_entity"]}]
            fam_map = {"tpl_fam_pkmn": ["IP_pkmn_v1", "IP_pkmn_v2"]}
            errs = [
                {"sample_id": "e1", "template_id": 7, "template_title": "IP_marvel_paste_bug", "verified": True, "error_type": "style_collision"},
                {"sample_id": "e2", "template_title": "IP_pkmn_v2", "verified": False, "error_type": "missing_index_evidence"},
            ]
            triaged = pro_miner.mine_error_clusters(
                errs,
                template_quarantine_records=quarantine,
                template_family_map=fam_map,
            )
            self.assertEqual(triaged["quarantine_prescribed"], 1)
            self.assertEqual(triaged["cpt_gap_rows"], [])
            actions = {p["sample_id"]: p for p in triaged["index_prescriptions"]}
            self.assertEqual(actions["e1"]["action"], "fix_template_prompt_bug")
            self.assertFalse(actions["e1"]["requires_weight_update"])
            self.assertEqual(actions["e2"]["template_family_id"], "tpl_fam_pkmn")

    def test_model_profiles_and_orchestrator_lite_flash_focus(self) -> None:
        bad_ready = model_profiles.check_migration_readiness("qwen38_flash_next", train_mode="full", gpu_count=8)
        self.assertFalse(bad_ready["ready"])
        self.assertIn("Single-node 8xB300", bad_ready["blocking_reasons"][0])

        ok_ready = model_profiles.check_migration_readiness(
            "qwen38_flash_next",
            train_mode="lora",
            free_disk_gb=2500.0,
            gpu_count=8,
            has_hf_dump=True,
        )
        self.assertTrue(ok_ready["ready"])

        with tempfile.TemporaryDirectory() as tmp:
            out_default = Path(tmp) / "orch_default"
            m_default = orchestrator.run_orchestrator(
                output_dir=out_default,
                stages=list(orchestrator.DEFAULT_LITE_FLASH_STAGES),
                demo=True,
                target_model="both",
            )
            self.assertEqual(m_default["active_focus"], "lite_and_flash")
            self.assertEqual(m_default["pro_dpo_opd_status"], "deferred_to_pro_line")
            self.assertTrue(m_default["model_migration_readiness"]["qwen38_flash_next"]["ready"])

            out_pro = Path(tmp) / "orch_pro"
            m_pro = orchestrator.run_orchestrator(
                output_dir=out_pro,
                stages=orchestrator.resolve_stage_list("all", include_pro_future=True),
                include_pro_future=True,
                demo=True,
                target_model="qwen38_flash_next",
            )
            self.assertEqual(m_pro["pro_dpo_opd_status"], "executed_opt_in")
            self.assertEqual(m_pro["stage_statuses"]["pro_dpo"], "completed")

    def test_graft_mtp_weights_idempotency_and_shell_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            config_only_dir = tmp_p / "cfg_only"
            config_only_dir.mkdir()
            (config_only_dir / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")

            base_dir = tmp_p / "base"
            base_dir.mkdir()
            (base_dir / "config.json").write_text('{"model_type":"qwen3_5","num_nextn_predict_layers":1}', encoding="utf-8")
            (base_dir / "model-00001-of-00001.safetensors").write_bytes(b"HEADER" + b"\x00" * 64)
            (base_dir / "model_mtp.safetensors").write_bytes(b"MTP_TENSORS" + b"\x00" * 64)
            (base_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.embed_tokens.weight": "model-00001-of-00001.safetensors",
                            "mtp.fc.weight": "model_mtp.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                mtp_graft.graft_mtp_weights(config_only_dir, base_dir, dry_run=False)

            ckpt_dir = tmp_p / "ckpt_2257"
            ckpt_dir.mkdir()
            (ckpt_dir / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
            (ckpt_dir / "model-00001-of-00001.safetensors").write_bytes(b"HEADER" + b"\x00" * 64)
            (ckpt_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"}}),
                encoding="utf-8",
            )

            plan_res = mtp_graft.graft_mtp_weights(ckpt_dir, base_dir, dry_run=True)
            self.assertEqual(plan_res["status"], "planned_dry_run")
            self.assertFalse((ckpt_dir / "model_mtp.safetensors").exists())

            apply_res = mtp_graft.graft_mtp_weights(ckpt_dir, base_dir, dry_run=False)
            self.assertEqual(apply_res["status"], "grafted")
            self.assertTrue((ckpt_dir / "model_mtp.safetensors").exists())
            self.assertEqual(len(list(ckpt_dir.glob("config.json.bak.*"))), 1)
            idx_after = json.loads((ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertIn("mtp.fc.weight", idx_after["weight_map"])

            second_res = mtp_graft.graft_mtp_weights(ckpt_dir, base_dir, dry_run=False)
            self.assertEqual(second_res["status"], "already_grafted_idempotent")
            self.assertEqual(len(list(ckpt_dir.glob("config.json.bak.*"))), 1)

            # Shell contracts: run_flash_next_b300.sh + run_cpt_27b_b300.sh --storage-tier + dual-model DRY_RUN
            fn_script = TRAINING_DIR / "flash_next" / "run_flash_next_b300.sh"
            fn_cpt = subprocess.run(
                ["bash", str(fn_script), "flash_cpt", "--model", "/tmp/mock_fn", "--dataset", "/tmp/d.jsonl", "--output-dir", "/tmp/o"],
                cwd=str(REPO_ROOT),
                env={**os.environ, "DRY_RUN": "1"},
                capture_output=True,
                text=True,
                check=True,
            )
            for flag in (
                "PLE_CPU_OFFLOAD=1",
                "STORAGE_TIER=share1",
                "--tensor_model_parallel_size 2",
                "--expert_model_parallel_size 4",
                "--pipeline_model_parallel_size 2",
                "--decoder_first_pipeline_num_layers 12",
                "--recompute_granularity full",
                "--enable_channel_loss true",
            ):
                self.assertIn(flag, fn_cpt.stdout)

            fn_sft = subprocess.run(
                ["bash", str(fn_script), "flash_sft", "--model", "/tmp/mock_fn", "--dataset", "/tmp/d.jsonl", "--output-dir", "/tmp/o"],
                cwd=str(REPO_ROOT),
                env={**os.environ, "DRY_RUN": "1"},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("--num_train_epochs 1", fn_sft.stdout)
            self.assertIn("--save_total_limit 6", fn_sft.stdout)

            fn_smoke = subprocess.run(
                ["bash", str(fn_script), "flash_sft", "--model", "/tmp/mock_fn", "--dataset", "/tmp/d.jsonl", "--output-dir", "/tmp/o", "--smoke"],
                cwd=str(REPO_ROOT),
                env={**os.environ, "DRY_RUN": "1"},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertNotIn("--num_train_epochs", fn_smoke.stdout)

            bad_full = subprocess.run(
                ["bash", str(fn_script), "flash_cpt", "--train-mode", "full", "--model", "/tmp/mock_fn"],
                cwd=str(REPO_ROOT),
                env={**os.environ, "DRY_RUN": "1"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad_full.returncode, 2)

            bad_27b = subprocess.run(
                ["bash", str(fn_script), "flash_cpt", "--model", "/tmp/Qwen3.5-27B"],
                cwd=str(REPO_ROOT),
                env={**os.environ, "DRY_RUN": "1"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad_27b.returncode, 2)

            share1_27b = subprocess.run(
                ["bash", str(TRAINING_DIR / "cpt_27b" / "run_cpt_27b_b300.sh"), "flash", "--model", "/tmp/Qwen3.5-27B", "--storage-tier", "share1"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("share-1", share1_27b.stdout)

            flash_fn_orch = subprocess.run(
                ["bash", str(FLASH_DIR / "run_flash_pipeline.sh")],
                cwd=str(REPO_ROOT),
                env={
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin"),
                    "WORK_DIR": str(tmp_p / "flash_fn_work"),
                    "DEMO": "1",
                    "DRY_RUN": "1",
                    "MODEL_FAMILY": "qwen38_flash_next",
                },
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("PLE_CPU_OFFLOAD=1", flash_fn_orch.stdout)
            self.assertIn("--expert_model_parallel_size 4", flash_fn_orch.stdout)
            self.assertTrue(
                (tmp_p / "flash_fn_work" / "step0_templates" / "canonical" / "templates" / "template_sft_rule_scenarios.jsonl").exists()
            )
            self.assertTrue(
                (tmp_p / "flash_fn_work" / "step0_v6_edit" / "canonical" / "v6_edit_pairs" / "v6_line_b_cpt_cf_pairs.jsonl").exists()
            )


if __name__ == "__main__":
    unittest.main()
