#!/usr/bin/env python3
"""Canonical schemas, production CPT asset catalog, and unified store layout (v3.0)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Runs strictly locked out of primary CPT/SFT/DPO training pools to preserve OOD evaluation purity.
EXCLUDED_OOD_RUNS: frozenset[str] = frozenset({"sch_v04", "sch_ood"})

# Deprecated/withdrawn runs discarded cleanly during cross-batch consolidation.
JUNK_DISCARD_RUNS: frozenset[str] = frozenset({"trial100", "b010b_withdrawn", "withdrawn"})

# Canonical 10 cognitive audit archetypes distilled from 461 production IP review templates.
AUDIT_ARCHETYPES: tuple[str, ...] = (
    "subject_host_isolation",
    "image_title_conflict",
    "common_word_disambiguation",
    "auto_parts_compatibility_obfuscation",
    "design_patent_trade_dress",
    "anime_derivative_two_step",
    "sports_collegiate_celebrity",
    "boolean_rule_reverse_elim",
    "multi_image_open_set",
    "fuzzy_ocr_deformation",
)

# Unified canonical store layout: consolidates identical data types regardless of production batch.
CANONICAL_STORE_LAYOUT: dict[str, dict[str, str]] = {
    "cpt_master": {
        "data_file": "canonical/cpt_master/cpt_master_unified.jsonl",
        "ledger_file": "canonical/cpt_master/consolidation_ledger.jsonl",
        "report_file": "canonical/cpt_master/consolidation_report.json",
    },
    "sft_unified": {
        "data_file": "canonical/sft_unified/sft_unified_pool.jsonl",
        "val_file": "canonical/sft_unified/sft_unified_val.jsonl",
        "report_file": "canonical/sft_unified/sft_consolidation_report.json",
    },
    "dpo_inventory": {
        "data_file": "canonical/dpo_inventory/student_dpo_unified.jsonl",
        "report_file": "canonical/dpo_inventory/dpo_consolidation_report.json",
    },
    "ood_eval": {
        "data_file": "canonical/ood_eval/ood_holdout_locked.jsonl",
        "report_file": "canonical/ood_eval/ood_holdout_report.json",
    },
    "standard_assets": {
        "data_file": "canonical/standard_assets/unified_standard_images.jsonl",
        "rescue_file": "canonical/standard_assets/cross_repo_rescue_candidates.jsonl",
        "report_file": "canonical/standard_assets/standard_image_eval_report.json",
    },
    "templates": {
        "clean_file": "canonical/templates/template_registry_clean.jsonl",
        "quarantine_file": "canonical/templates/template_hygiene_quarantine.jsonl",
        "exclusion_map": "canonical/templates/template_family_exclusion_map.json",
        "sft_rules_file": "canonical/templates/template_sft_rule_scenarios.jsonl",
        "cpt_seeds_file": "canonical/templates/template_cpt_ontology_seeds.jsonl",
        "report_file": "canonical/templates/template_registry_report.json",
    },
    "v6_edit_pairs": {
        "cpt_cf_file": "canonical/v6_edit_pairs/v6_line_b_cpt_cf_pairs.jsonl",
        "sft_audit_file": "canonical/v6_edit_pairs/v6_line_b_sft_audit_pairs.jsonl",
        "report_file": "canonical/v6_edit_pairs/v6_line_b_manifest.json",
    },
}


@dataclass(frozen=True)
class ProductionSourceSpec:
    """Declarative metadata binding a real production dataset/batch to its canonical store."""

    source_id: str
    logical_type: str
    pod_rel_path: str
    storage_tier: str
    approx_rows: int
    approx_families: int
    policy: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Maps real 2026-11-22 production CPT/SFT/DPO/V6/Standard-Image inventories to canonical targets.
PRODUCTION_SOURCE_CATALOG: tuple[ProductionSourceSpec, ...] = (
    ProductionSourceSpec(
        source_id="cpt_master_pool",
        logical_type="cpt_master",
        pod_rel_path="share-1/tpz/data/v-CPT/pt/cpt_master_pool.jsonl",
        storage_tier="share1",
        approx_rows=274939,
        approx_families=186274,
        policy="canonical_base_pool",
        notes="Includes b001/b002 KB MM (15,203), b003/b004 Assert+ch2 CF (9,889), b005 v-bank (110,000), b006/b007 QA prose (133,805), b008a/b08b/patch v2 (~6,075).",
    ),
    ProductionSourceSpec(
        source_id="lite_midtrain_consumed",
        logical_type="cpt_master",
        pod_rel_path="algo4/tpz/runs/lite_v3/data/midtrain/midtrain_train.jsonl",
        storage_tier="notebook",
        approx_rows=83618,
        approx_families=0,
        policy="consumed_into_ckpt_2257",
        notes="Already trained into Lite CPT checkpoint-2257 (dropped=0); excluded from duplicate counting.",
    ),
    ProductionSourceSpec(
        source_id="cot_anime_film_v04",
        logical_type="sft_unified",
        pod_rel_path="qa/cot_anime_film_v04",
        storage_tier="share1",
        approx_rows=51614,
        approx_families=36130,
        policy="consumed_in_master_and_lite_sft",
        notes="36,130 cot_passed/prose + 51,614 sft_mixed + 12,565 dpo_rejected.",
    ),
    ProductionSourceSpec(
        source_id="cot_remaining_v04_prose",
        logical_type="cpt_master",
        pod_rel_path="qa/cot_remaining_v04/qa_midtrain_prose.jsonl",
        storage_tier="share1",
        approx_rows=144850,
        approx_families=47175,
        policy="incremental_merge_net_47175",
        notes="144,850 passed/prose total; dedup against cpt_master_pool.batches yields ~47,175 net incremental prose rows (sampled <=15% share in Mid-Training).",
    ),
    ProductionSourceSpec(
        source_id="cot_remaining_v04_sft_mixed",
        logical_type="sft_unified",
        pod_rel_path="qa/cot_remaining_v04/qa_sft_mixed_8_2.jsonl",
        storage_tier="share1",
        approx_rows=206929,
        approx_families=144850,
        policy="stratified_budget_merge",
        notes="Unconsumed SFT mixed CoT/Direct rows; merge under stratified budget cap to avoid overwhelming visual channels.",
    ),
    ProductionSourceSpec(
        source_id="cot_sch_v04_ood",
        logical_type="ood_eval",
        pod_rel_path="qa/cot_sch_v04",
        storage_tier="share1",
        approx_rows=7746,
        approx_families=5422,
        policy="strict_ood_lock",
        notes="5,422 prose + 7,746 sft_mixed + 1,191 dpo_rejected; strictly isolated from master CPT/SFT/DPO training pools.",
    ),
    ProductionSourceSpec(
        source_id="dpo_multi_run_inventory",
        logical_type="dpo_inventory",
        pod_rel_path="qa/cot_*/qa_dpo_rejected_cots.jsonl",
        storage_tier="share1",
        approx_rows=51913,
        approx_families=0,
        policy="consolidate_exclude_sch_and_trial100",
        notes="51,913 raw total across 6 runs; excluding sch_v04 (1,191) and trial100 (53) yields 50,669 student DPO pairs.",
    ),
    ProductionSourceSpec(
        source_id="t1_triage_and_v2_run1",
        logical_type="cpt_master",
        pod_rel_path="logos-remote/synthesis/bridge/triage_ledger.jsonl",
        storage_tier="share1",
        approx_rows=562,
        approx_families=562,
        policy="three_bucket_route",
        notes="faithful (448) -> v2 positives, derivative (10) -> ch_v2_derivative_pair, reject (104 + 300 deterministic) -> ch_v2_cf_pair; 11,346 v2_omni_full_run1 locked.",
    ),
    ProductionSourceSpec(
        source_id="v6_1_edit_inventory",
        logical_type="v6_edit_pairs",
        pod_rel_path="share-1/tpz/data/v6_1.parquet",
        storage_tier="share1",
        approx_rows=1733586,
        approx_families=0,
        policy="batched_sharded_line_b",
        notes="Pre-inferred V6 detections (98.3% ok); feeds v11_frozen Omni edit pairs directly without re-inference.",
    ),
    ProductionSourceSpec(
        source_id="v7_pending_inference",
        logical_type="v6_edit_pairs",
        pod_rel_path="share-1/tpz/data/v7_inputs.parquet",
        storage_tier="share1",
        approx_rows=3132803,
        approx_families=0,
        policy="dedup_v3_t_against_v6_1_net_2440k",
        notes="3.13M raw rows (v5 excluded); removing v3_t overlap with v6_1 yields ~2.44M net new inference rows.",
    ),
    ProductionSourceSpec(
        source_id="assert_standard_images",
        logical_type="standard_assets",
        pod_rel_path="Assert/manifests",
        storage_tier="repo_readonly",
        approx_rows=1347,
        approx_families=4668,
        policy="readonly_manifest_align",
        notes="1,347 verified image files, 4,668 entity backlog links, 37 approved references, 1,058 pending visual review, 469 CPT supplement.",
    ),
    ProductionSourceSpec(
        source_id="datawheel_standard_assets",
        logical_type="standard_assets",
        pod_rel_path="Datawheel/assets/manifests",
        storage_tier="repo_readonly",
        approx_rows=982,
        approx_families=482,
        policy="readonly_manifest_align",
        notes="Flags/emblems, brand_logos, ip_brands (100), luxury_brands (100), luxury_heritage_codes (16), character_ips (87), subculture (115), visual_index (982).",
    ),
)


def summarize_source_catalog() -> dict[str, Any]:
    """Returns serializable summary of production CPT data mappings."""
    return {
        "schema": "cpt_sft_v3_source_catalog",
        "sources": [spec.to_dict() for spec in PRODUCTION_SOURCE_CATALOG],
        "canonical_layout": CANONICAL_STORE_LAYOUT,
        "excluded_ood_runs": sorted(EXCLUDED_OOD_RUNS),
        "discarded_junk_runs": sorted(JUNK_DISCARD_RUNS),
    }
