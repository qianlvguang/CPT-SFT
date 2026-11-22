#!/usr/bin/env python3
"""Unified Modular v3.0 Pipeline Orchestrator (Lite & Flash active; DPO/OPD deferred to Pro).

Coordinates streaming batched stages, cross-batch canonical store consolidation,
read-only `Assert x Datawheel` standard asset alignment, template hygiene &
fine-grained rule-grounded SFT triplet generation, ImageGen v2 + V6->v11 Edit
Line B pairs, CoT v0.5 bridging, MS-SWIFT mid-training/SFT bundle emission, and
`Qwen3.5-27B` -> `Qwen3.8-Flash-Next` readiness auditing.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
TRAINING_DIR = THIS_DIR.parent
FLASH_DIR = TRAINING_DIR / "flash"
PRO_DIR = TRAINING_DIR / "pro"

for _p in (THIS_DIR, FLASH_DIR, PRO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from asset_aligner import (  # noqa: E402
    align_and_evaluate_standard_assets,
    build_demo_asset_inputs,
    load_assert_manifests,
    load_datawheel_manifests,
)
from batch_runner import atomic_write_json, iter_records_stream  # noqa: E402
import build_mm_wiki_cpt as cpt_builder  # noqa: E402
from build_v2_image_pipeline import run_v2_image_pipeline  # noqa: E402
from build_v6_edit_pairs import run_v6_edit_pairs_pipeline  # noqa: E402
from canonical_store import (  # noqa: E402
    BatchInputSpec,
    _parse_batch_spec_arg,
    _run_demo as run_canonical_demo,
    consolidate_batches,
)
from enhance_flash_to_pro import enhance_flash_to_pro  # noqa: E402
from gen_cot_from_qa import run_cot_generation_pipeline  # noqa: E402
from model_profiles import check_migration_readiness  # noqa: E402
from refactor_v1_v4_pipeline import run_refactor_pipeline  # noqa: E402
from schemas import CANONICAL_STORE_LAYOUT, summarize_source_catalog  # noqa: E402
from template_rule_registry import run_template_registry_pipeline  # noqa: E402

DEFAULT_LITE_FLASH_STAGES: tuple[str, ...] = (
    "templates",
    "assets",
    "consolidate",
    "v2_images",
    "v6_edit",
    "cot",
    "midtrain_sft",
)
PRO_DEFERRED_STAGES: tuple[str, ...] = ("pro_dpo",)
ALL_STAGES: tuple[str, ...] = DEFAULT_LITE_FLASH_STAGES + PRO_DEFERRED_STAGES


def resolve_stage_list(stages_arg: str, *, include_pro_future: bool) -> list[str]:
    raw = str(stages_arg or "").strip()
    if not raw:
        chosen = list(DEFAULT_LITE_FLASH_STAGES)
    elif raw.lower() == "all":
        chosen = list(ALL_STAGES if include_pro_future else DEFAULT_LITE_FLASH_STAGES)
    else:
        chosen = [s.strip() for s in raw.split(",") if s.strip()]

    unknown = [s for s in chosen if s not in ALL_STAGES]
    if unknown:
        raise ValueError(f"Unknown orchestrator stage(s): {unknown}; valid={ALL_STAGES}")
    if include_pro_future and "pro_dpo" not in chosen:
        chosen.append("pro_dpo")
    return chosen


def _load_capped_records(
    paths: list[Path],
    *,
    batch_size: int,
    max_batches: int | None,
) -> list[dict[str, Any]]:
    stream = iter_records_stream(paths)
    if max_batches is not None and max_batches > 0:
        stream = itertools.islice(stream, batch_size * max_batches)
    return list(stream)


def _demo_t1_triage_records() -> list[dict[str, Any]]:
    return [
        {
            "sample_id": "demo_t1_deriv_01",
            "entity_id": "ip_pkmn_025_pikachu",
            "doc_family_id": "fam_ip_pikachu_deriv",
            "title": "经典电鼠P衍生对比",
            "verdict": "derivative",
            "faithfulness": 0.65,
            "quality": 0.85,
            "derivative_style": True,
            "gen_image": "/demo/v2/t1_deriv_pikachu.png",
            "ref_image": "/demo/ref/ip_pikachu_std.png",
            "reason": "保留黄色双耳、红腮与闪电尾折角特征的拟人化二创改绘，构成IP衍生关联。",
        },
        {
            "sample_id": "demo_t1_reject_01",
            "entity_id": "ip_brand_generic_shoe",
            "doc_family_id": "fam_t1_reject_01",
            "title": "常规运动鞋无标条纹",
            "verdict": "reject",
            "faithfulness": 0.25,
            "quality": 0.60,
            "gen_image": "/demo/v2/t1_reject_shoe.png",
            "ref_image": "/demo/ref/brand_stripes_std.png",
            "reason": "视觉条纹数量与排布角度未命中标准受保护三道斜杠图案",
        },
    ]


def run_orchestrator(
    *,
    output_dir: Path,
    stages: list[str],
    include_pro_future: bool = False,
    target_model: str = "both",
    demo: bool = False,
    batch_size: int = 5000,
    max_batches: int | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
    resume: bool = False,
    cot_mode: str = "template_rule_v05",
    sft_arm: str = "unified",
    sft_mixed_budget: int | None = None,
    free_disk_gb: float | None = None,
    gpu_count: int = 8,
    templates_input: Path | None = None,
    assert_manifest_dir: Path | None = None,
    datawheel_manifest_dir: Path | None = None,
    consolidate_inputs: list[str] | None = None,
    v2_entities_path: Path | None = None,
    v1_audit_path: Path | None = None,
    t1_triage_path: Path | None = None,
    v6_inputs: list[Path] | None = None,
    v6_1_ref: list[Path] | None = None,
    qa_input: Path | None = None,
    v1_v4_inputs: list[Path] | None = None,
    new_qa_inputs: list[Path] | None = None,
    template_exclusion_map: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Executes selected v3.0 pipeline stages with modular canonical outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_reports: dict[str, Any] = {}
    stage_statuses: dict[str, str] = {}

    tpl_clean_path = output_dir / CANONICAL_STORE_LAYOUT["templates"]["clean_file"]
    tpl_sft_path = output_dir / CANONICAL_STORE_LAYOUT["templates"]["sft_rules_file"]
    v6_cpt_path = output_dir / CANONICAL_STORE_LAYOUT["v6_edit_pairs"]["cpt_cf_file"]
    v6_sft_path = output_dir / CANONICAL_STORE_LAYOUT["v6_edit_pairs"]["sft_audit_file"]
    v2_dir = output_dir / "stages" / "v2_images"
    cot_dir = output_dir / "stages" / "cot"

    # 1. Templates hygiene, folding, 10 archetypes & rule-grounded SFT triplets
    if "templates" in stages:
        if demo and templates_input is None:
            tpl_in: Path | list[dict[str, Any]] = FLASH_DIR / "examples" / "audit_templates_v3_sample.jsonl"
        elif templates_input is not None:
            tpl_in = templates_input
        else:
            raise ValueError("Stage `templates` requires --demo or --templates-input.")

        if max_batches is not None and max_batches > 0 and isinstance(tpl_in, Path):
            tpl_records: list[dict[str, Any]] | Path = _load_capped_records(
                [tpl_in], batch_size=batch_size, max_batches=max_batches
            )
        else:
            tpl_records = tpl_in

        stage_reports["templates"] = run_template_registry_pipeline(
            tpl_records,
            output_dir,
            batch_size=batch_size,
            shard_index=shard_index,
            num_shards=num_shards,
            resume=resume,
            seed=seed,
        )
        stage_statuses["templates"] = "completed"

    # 2. Read-only Assert x Datawheel standard image asset alignment
    if "assets" in stages:
        if assert_manifest_dir or datawheel_manifest_dir:
            assert_data = load_assert_manifests(assert_manifest_dir)
            dw_data = load_datawheel_manifests(datawheel_manifest_dir)
        elif demo:
            assert_data, dw_data = build_demo_asset_inputs()
        else:
            raise ValueError("Stage `assets` requires --demo or --assert-manifest-dir / --datawheel-manifest-dir.")

        clean_tpls = (
            list(iter_records_stream([tpl_clean_path]))
            if tpl_clean_path.exists()
            else None
        )
        stage_reports["assets"] = align_and_evaluate_standard_assets(
            assert_data=assert_data,
            datawheel_data=dw_data,
            output_dir=output_dir,
            template_records=clean_tpls,
        )
        stage_statuses["assets"] = "completed"

    # 3. Cross-batch canonical store consolidation with OOD lock & junk discard
    if "consolidate" in stages:
        if consolidate_inputs:
            specs: list[BatchInputSpec] = [_parse_batch_spec_arg(s) for s in consolidate_inputs]
            stage_reports["consolidate"] = consolidate_batches(
                specs,
                output_dir,
                batch_size=batch_size,
                merge_existing=resume,
            )
        elif demo:
            stage_reports["consolidate"] = run_canonical_demo(
                output_dir,
                batch_size=min(batch_size, 50),
            )
        else:
            raise ValueError("Stage `consolidate` requires --demo or --consolidate-inputs.")
        stage_statuses["consolidate"] = "completed"

    # 4. ImageGen v2 (+ T1 triage & design_patent / expanded sports domains)
    if "v2_images" in stages:
        ent_path = v2_entities_path or (FLASH_DIR / "examples" / "v2_image_entities_sample.jsonl" if demo else None)
        aud_path = v1_audit_path or (FLASH_DIR / "examples" / "v2_image_v1_audit_sample.jsonl" if demo else None)
        if ent_path is None or not ent_path.exists():
            raise ValueError("Stage `v2_images` requires --demo or valid --v2-entities.")
        entities = _load_capped_records([ent_path], batch_size=batch_size, max_batches=max_batches)
        v1_aud = (
            _load_capped_records([aud_path], batch_size=batch_size, max_batches=max_batches)
            if (aud_path and aud_path.exists())
            else []
        )
        t1_rows = (
            _load_capped_records([t1_triage_path], batch_size=batch_size, max_batches=max_batches)
            if (t1_triage_path and t1_triage_path.exists())
            else (_demo_t1_triage_records() if demo else [])
        )
        stage_reports["v2_images"] = run_v2_image_pipeline(
            entities=entities,
            v1_audit_records=v1_aud,
            t1_triage_records=t1_rows,
            output_dir=v2_dir,
            mode="mock",
            seed=seed,
        )
        stage_statuses["v2_images"] = "completed"

    # 5. V6->v11 Omni Edit Line B & v7-vs-v6_1 dedup
    if "v6_edit" in stages:
        v6_paths = v6_inputs or ([FLASH_DIR / "examples" / "v6_edit_inventory_sample.jsonl"] if demo else [])
        if not v6_paths:
            raise ValueError("Stage `v6_edit` requires --demo or --v6-inputs.")
        v6_arg: list[Path] | list[dict[str, Any]] = (
            _load_capped_records(v6_paths, batch_size=batch_size, max_batches=max_batches)
            if (max_batches is not None and max_batches > 0)
            else v6_paths
        )
        stage_reports["v6_edit"] = run_v6_edit_pairs_pipeline(
            v6_arg,
            output_dir,
            v6_1_reference_paths=v6_1_ref,
            batch_size=batch_size,
            shard_index=shard_index,
            num_shards=num_shards,
            resume=resume,
        )
        stage_statuses["v6_edit"] = "completed"

    # 6. QA->CoT v0.5 rule-grounded & v0.4 internalized teacher synthesis
    if "cot" in stages:
        qa_path_eff = qa_input or (FLASH_DIR / "examples" / "qa_kb_v04_example.jsonl" if demo else None)
        if qa_path_eff is None or not qa_path_eff.exists():
            raise ValueError("Stage `cot` requires --demo or valid --qa-input.")
        qa_rows = _load_capped_records([qa_path_eff], batch_size=batch_size, max_batches=max_batches)
        stage_reports["cot"] = run_cot_generation_pipeline(
            qa_records=qa_rows,
            output_dir=cot_dir,
            cot_mode=cot_mode,
            mode="mock",
            seed=seed,
        )
        stage_statuses["cot"] = "completed"

    # 7. Unified CPT Mid-Training & Unified SFT Bundling
    midtrain_manifest: dict[str, Any] = {}
    sft_manifest: dict[str, Any] = {}
    if "midtrain_sft" in stages:
        cpt_records: list[dict[str, Any]] = cpt_builder.build_demo_records() if demo else []
        for extra_cpt in (
            v2_dir / "v2_packed_cpt_docs.jsonl",
            v2_dir / "v2_cf_neg_pairs.jsonl",
            v2_dir / "v2_derivative_pairs.jsonl",
            v6_cpt_path,
            cot_dir / "qa_midtrain_prose.jsonl",
        ):
            if extra_cpt.exists():
                cpt_records.extend(iter_records_stream([extra_cpt]))

        # Include non-duplicate consolidated CPT master rows cleanly
        master_cpt = output_dir / CANONICAL_STORE_LAYOUT["cpt_master"]["data_file"]
        if master_cpt.exists():
            seen_sids = {str(r.get("sample_id") or "") for r in cpt_records if r.get("sample_id")}
            for row in iter_records_stream([master_cpt]):
                sid = str(row.get("sample_id") or "")
                if sid and sid in seen_sids:
                    continue
                if row.get("channel") in cpt_builder.CANONICAL_CHANNELS:
                    cpt_records.append(row)
                    if sid:
                        seen_sids.add(sid)

        mid_dir = output_dir / "bundles" / "midtrain"
        excl_tpl_set = (
            cpt_builder.extract_template_families_from_paths([template_exclusion_map])
            if (template_exclusion_map and template_exclusion_map.exists())
            else set()
        )
        midtrain_manifest = cpt_builder.build_midtrain_bundle(
            cpt_records,
            mid_dir,
            val_ratio=0.18 if demo else 0.05,
            max_tokens=8192,
            max_row_repeats=2,
            max_synth_image_share=0.25,
            max_qa_prose_share=0.15,
            excluded_template_families=excl_tpl_set,
            seed=seed,
        )

        v1_v4_eff = v1_v4_inputs or ([FLASH_DIR / "examples" / "v1_v4_legacy_sample.jsonl"] if demo else [])
        qa_sft_eff: list[Path] = list(new_qa_inputs or [])
        for cand_sft in (
            tpl_sft_path,
            v6_sft_path,
            cot_dir / "qa_sft_mixed_8_2.jsonl",
        ):
            if cand_sft.exists() and cand_sft not in qa_sft_eff:
                qa_sft_eff.append(cand_sft)

        sft_dir = output_dir / "bundles" / "sft_unified"
        sft_manifest = run_refactor_pipeline(
            v1_v4_eff,
            sft_dir,
            new_qa_paths=qa_sft_eff,
            template_exclusion_map_path=template_exclusion_map,
            sft_arm=sft_arm,
            sft_mixed_budget=sft_mixed_budget,
            val_ratio=0.20 if demo else 0.02,
            seed=seed,
        )
        stage_reports["midtrain_sft"] = {
            "midtrain": midtrain_manifest,
            "sft_unified": sft_manifest,
        }
        stage_statuses["midtrain_sft"] = "completed"

    # 8. Optional Pro DPO/OPD stage (deferred unless explicitly enabled)
    if "pro_dpo" in stages or include_pro_future:
        mid_train_p = output_dir / "bundles" / "midtrain" / "midtrain_train.jsonl"
        mid_val_p = output_dir / "bundles" / "midtrain" / "midtrain_val.jsonl"
        if mid_train_p.exists() and mid_val_p.exists():
            dpo_inv_p = output_dir / CANONICAL_STORE_LAYOUT["dpo_inventory"]["data_file"]
            cot_rej_rows: list[dict[str, Any]] = []
            for rp in (cot_dir / "qa_dpo_rejected_cots.jsonl", dpo_inv_p):
                if rp.exists():
                    cot_rej_rows.extend(iter_records_stream([rp]))
            cot_pass_rows = (
                list(iter_records_stream([cot_dir / "qa_cot_passed.jsonl"]))
                if (cot_dir / "qa_cot_passed.jsonl").exists()
                else []
            )
            v2_docs_rows = (
                list(iter_records_stream([v2_dir / "v2_packed_cpt_docs.jsonl"]))
                if (v2_dir / "v2_packed_cpt_docs.jsonl").exists()
                else []
            )
            stage_reports["pro_dpo"] = enhance_flash_to_pro(
                flash_train_rows=list(iter_records_stream([mid_train_p])),
                flash_val_rows=list(iter_records_stream([mid_val_p])),
                cot_passed=cot_pass_rows,
                cot_rejected=cot_rej_rows,
                v2_docs=v2_docs_rows,
                output_dir=output_dir / "stages" / "pro_dpo",
                seed=seed,
            )
            stage_statuses["pro_dpo"] = "completed"
        else:
            stage_statuses["pro_dpo"] = "skipped_missing_midtrain_bundle"
        pro_status = "executed_opt_in"
    else:
        stage_statuses["pro_dpo"] = "deferred_to_pro_line"
        pro_status = "deferred_to_pro_line"

    target_families = (
        ["qwen35_27b", "qwen38_flash_next"]
        if target_model == "both"
        else [target_model]
    )
    readiness_inputs = {
        "midtrain": midtrain_manifest,
        "sft": sft_manifest.get("unified_sft") if sft_manifest else {},
    }
    readiness_reports = {
        fam: check_migration_readiness(
            fam,
            data_manifests=readiness_inputs,
            free_disk_gb=free_disk_gb,
            gpu_count=gpu_count,
            has_hf_dump=True,
            train_mode="lora",
        )
        for fam in target_families
    }

    run_manifest = {
        "schema": "cpt_sft_v3_orchestrator_run",
        "active_focus": "lite_and_flash",
        "pro_dpo_opd_status": pro_status,
        "stages_requested": stages,
        "stage_statuses": stage_statuses,
        "batch_config": {
            "batch_size": batch_size,
            "max_batches": max_batches,
            "shard_index": shard_index,
            "num_shards": num_shards,
            "resume": resume,
        },
        "canonical_store_paths": {
            k: {sk: str(output_dir / sv) for sk, sv in layout.items()}
            for k, layout in CANONICAL_STORE_LAYOUT.items()
        },
        "model_migration_readiness": readiness_reports,
        "production_catalog_summary": summarize_source_catalog(),
        "stage_reports": stage_reports,
    }
    atomic_write_json(output_dir / "pipeline_run_manifest.json", run_manifest)
    return run_manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--stages",
        default=",".join(DEFAULT_LITE_FLASH_STAGES),
        help="Comma-separated stages or `all` (default: Lite+Flash stages; `pro_dpo` deferred unless included)",
    )
    parser.add_argument("--include-pro-future", action="store_true")
    parser.add_argument(
        "--target-model",
        choices=["qwen35_27b", "qwen38_flash_next", "both"],
        default="both",
    )
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--cot-mode",
        choices=["internalized", "template_rule_v05", "rag_citation"],
        default="template_rule_v05",
    )
    parser.add_argument(
        "--sft-arm",
        choices=["unified", "ood_only", "ood_plus_qa_direct", "ood_plus_qa_cot"],
        default="unified",
    )
    parser.add_argument("--sft-mixed-budget", type=int, default=None)
    parser.add_argument("--free-disk-gb", type=float, default=None)
    parser.add_argument("--gpu-count", type=int, default=8)
    parser.add_argument("--templates-input", type=Path, default=None)
    parser.add_argument("--assert-manifest-dir", type=Path, default=None)
    parser.add_argument("--datawheel-manifest-dir", type=Path, default=None)
    parser.add_argument("--consolidate-inputs", nargs="*", default=[])
    parser.add_argument("--v2-entities", type=Path, default=None)
    parser.add_argument("--v1-audit", type=Path, default=None)
    parser.add_argument("--t1-triage", type=Path, default=None)
    parser.add_argument("--v6-inputs", nargs="*", type=Path, default=[])
    parser.add_argument("--v6-1-ref", nargs="*", type=Path, default=[])
    parser.add_argument("--qa-input", type=Path, default=None)
    parser.add_argument("--v1-v4-inputs", nargs="*", type=Path, default=[])
    parser.add_argument("--new-qa-inputs", nargs="*", type=Path, default=[])
    parser.add_argument("--template-exclusion-map", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stages = resolve_stage_list(args.stages, include_pro_future=args.include_pro_future)
    manifest = run_orchestrator(
        output_dir=args.output_dir,
        stages=stages,
        include_pro_future=args.include_pro_future,
        target_model=args.target_model,
        demo=args.demo,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        resume=args.resume,
        cot_mode=args.cot_mode,
        sft_arm=args.sft_arm,
        sft_mixed_budget=args.sft_mixed_budget,
        free_disk_gb=args.free_disk_gb,
        gpu_count=args.gpu_count,
        templates_input=args.templates_input,
        assert_manifest_dir=args.assert_manifest_dir,
        datawheel_manifest_dir=args.datawheel_manifest_dir,
        consolidate_inputs=args.consolidate_inputs or None,
        v2_entities_path=args.v2_entities,
        v1_audit_path=args.v1_audit,
        t1_triage_path=args.t1_triage,
        v6_inputs=args.v6_inputs or None,
        v6_1_ref=args.v6_1_ref or None,
        qa_input=args.qa_input,
        v1_v4_inputs=args.v1_v4_inputs or None,
        new_qa_inputs=args.new_qa_inputs or None,
        template_exclusion_map=args.template_exclusion_map,
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
