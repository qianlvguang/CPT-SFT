#!/usr/bin/env python3
"""Line B Bridge: T3 V6 Structured Detections (1.73M) -> T5 v11_frozen Omni Edit Pairs.

Supports streaming batch/shard processing (`--batch-size`, `--shard-index`, `--num-shards`,
`--resume`), deduplicating v7 candidate inputs against existing `v6_1.parquet` (`v3_t` skip),
and producing 4 audit-aligned contrastive pair families:
  1. `subject_vs_background_host` (A1: foreground subject vs host/background/packaging)
  2. `edit_before_after_cf` (visual focus: clean source vs v11 edited variant)
  3. `obfuscated_logo_evasion` (A4/A10: smudge/mosaic/occlusion evasion detection)
  4. `title_image_conflict_sft` (A2: brand keyword in title + clean image -> res=false)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

THIS_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = THIS_DIR.parent / "pipeline"
for _p in (THIS_DIR, PIPELINE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from batch_runner import (  # noqa: E402
    BatchConfig,
    atomic_write_json,
    atomic_write_jsonl,
    iter_records_stream,
    run_batched_stage,
    sha256_file,
)
from schemas import CANONICAL_STORE_LAYOUT  # noqa: E402

# T3 V6 priority hierarchy (high -> low)
V6_PRIORITY_ORDER: tuple[str, ...] = (
    "brand_logo",
    "flag_emblem",
    "design_element",
    "mascot_ip",
    "prominent_text",
    "background",
)

# T5 v11_frozen prompt assembly constants (from Datawheel build_edit_tasks_from_v6)
V11_BOUNDARY_HEAD = "Edit only the target element inside the referenced box on the first image. "
V11_STRATEGY_BY_CATEGORY: dict[str, str] = {
    "brand_logo": "Apply crisp-edged brand emblem or woven patch texture conforming to surface curvature. ",
    "flag_emblem": "Preserve exact flag stripe color order, star/crest topology, and fabric drape. ",
    "design_element": "Integrate geometric motif or ornamental trim cleanly along structural seams. ",
    "mascot_ip": "Transfer character silhouette, palette, and expressive linework cleanly onto the product surface. ",
    "prominent_text": "Render clear prominent lettering strictly matching the reference design without extra words. ",
    "background": "Blend replacement surface naturally while holding the product untouched. ",
}
V11_SCOPE = (
    "Apply print strictly onto the product material itself, never onto skin or background; "
    "do not invent extra text; keep the product geometry, lighting and perspective unchanged. "
)
V11_SHORT_TAIL = (
    "Integrate naturally into design without bleed-through, invert monochrome contrast if dark/light mismatches, "
    "keep edges clean, and treat bbox strictly as spatial reference."
)


def build_v11_omni_edit_prompt(
    category: str,
    label: str,
    bbox_norm: list[int] | None = None,
) -> str:
    """Assembles the T5 v11_frozen Omni edit instruction deterministically."""
    cat = category if category in V11_STRATEGY_BY_CATEGORY else "design_element"
    strategy = V11_STRATEGY_BY_CATEGORY[cat]
    box_note = f" (box={bbox_norm})" if bbox_norm and len(bbox_norm) == 4 else ""
    body = f"Replace the {label}{box_note} inside that box with a print based on the second image. "
    return f"{V11_BOUNDARY_HEAD}{body}{strategy}{V11_SCOPE}{V11_SHORT_TAIL}"


def select_primary_v6_detection(detections: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Picks highest-priority V6 detection according to T3 `V6_PRIORITY_ORDER`."""
    if not detections:
        return None
    rank = {cat: idx for idx, cat in enumerate(V6_PRIORITY_ORDER)}
    return sorted(
        detections,
        key=lambda d: (rank.get(str(d.get("category") or "").lower(), 99), str(d.get("label") or "")),
    )[0]


def dedup_v7_against_v6_1(
    v7_records: Iterable[dict[str, Any]],
    existing_v6_keys: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filters v7 records that overlap with `v6_1.parquet` (`v3_t` segment or shared sha/id)."""
    kept: list[dict[str, Any]] = []
    skipped_v3_t = 0
    skipped_key_match = 0
    total_scanned = 0

    for rec in v7_records:
        total_scanned += 1
        seg = str(rec.get("source_segment") or "").strip().lower()
        sid = str(rec.get("sample_id") or "").strip()
        sha = str(rec.get("image_sha") or "").strip()
        if seg == "v3_t":
            skipped_v3_t += 1
            continue
        if (sid and sid in existing_v6_keys) or (sha and sha in existing_v6_keys):
            skipped_key_match += 1
            continue
        kept.append(rec)

    return kept, {
        "v7_total_scanned": total_scanned,
        "skipped_v3_t_segment": skipped_v3_t,
        "skipped_key_overlap": skipped_key_match,
        "net_v7_pending": len(kept),
    }


def _build_line_b_pairs_for_record(rec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Converts one V6 record into CPT contrastive pairs and SFT multimodal audit pairs."""
    sid = str(rec.get("sample_id") or "v6_item")
    fam = str(rec.get("doc_family_id") or f"fam_{sid}")
    src_img = str(rec.get("image_path") or "").strip()
    edited_img = str(rec.get("edited_image_path") or f"/mock/omni_edit/{sid}_v11.jpg").strip()
    title = str(rec.get("product_title") or "Standard Merchandise Item")
    dets = list(rec.get("detections") or [])
    primary = select_primary_v6_detection(dets)
    if not src_img or primary is None:
        return [], []

    cat = str(primary.get("category") or "design_element").lower()
    label = str(primary.get("label") or cat)
    bbox = primary.get("bbox") if isinstance(primary.get("bbox"), list) else None
    v11_prompt = build_v11_omni_edit_prompt(cat, label, bbox)

    cpt_rows: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []

    # 1. edit_before_after_cf (visual focus pair)
    cpt_rows.append(
        {
            "sample_id": f"{sid}__b_focus",
            "doc_family_id": fam,
            "channel": "ch_v6_edit_cf_pair",
            "pair_kind": "edit_before_after_cf",
            "v6_category": cat,
            "v11_edit_prompt": v11_prompt,
            "images": [src_img, edited_img],
            "is_synthetic_image": True,
            "synthetic_image_count": 1,
            "messages": [
                {
                    "role": "assistant",
                    "content": (
                        f"<image>\n<image>\n[V6→v11 视觉聚焦编辑对照 · {cat}]\n"
                        f"图1为商品原始图（检测主目标：{label}，bbox={bbox}）；图2为基于 v11 冻结指令在保持商品几何、光照与透视不变条件下替换目标区域的对比图。"
                        f"关键合规要素定位在局部 bbox 内，背景与底板结构保持恒定。"
                    ),
                }
            ],
        }
    )

    # 2. subject_vs_background_host (A1 archetype) OR obfuscated_logo_evasion (A4/A10)
    if cat == "background":
        cpt_rows.append(
            {
                "sample_id": f"{sid}__b_host",
                "doc_family_id": fam,
                "channel": "ch_v6_edit_cf_pair",
                "pair_kind": "subject_vs_background_host",
                "v6_category": cat,
                "images": [src_img, edited_img],
                "is_synthetic_image": True,
                "synthetic_image_count": 1,
                "messages": [
                    {
                        "role": "assistant",
                        "content": (
                            "<image>\n<image>\n[宿主与背景隔离对照]\n"
                            "两图变化仅发生在背景表面而非售卖商品本体，商品本身无任何品牌商标或IP元素，应坚持宿主隔离原则判定主体无风险。"
                        ),
                    }
                ],
            }
        )
    elif "smudg" in label.lower() or "evas" in label.lower() or "mask" in label.lower():
        sft_rows.append(
            {
                "sample_id": f"{sid}__sft_obfuscated",
                "doc_family_id": fam,
                "channel": "wiki_rag_qa_cot",
                "pair_kind": "obfuscated_logo_evasion",
                "archetype": "auto_parts_compatibility_obfuscation",
                "images": [src_img],
                "enable_thinking": True,
                "messages": [
                    {
                        "role": "system",
                        "content": "你是电商合规与知识产权审核专家，擅长识别涂抹、局部打码或遮挡规避行为。",
                    },
                    {
                        "role": "user",
                        "content": f"<image>\n商品标题：{title}\n请判断商品主体是否存在主观涂抹或打码规避商标的行为，输出 JSON。",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"<think>\n检查商品主体焦点位置发现存在疑似人为涂抹遮盖的标识区域（bbox={bbox}），结合配件类目需警惕主观规避行为。\n</think>\n\n"
                            + json.dumps(
                                {"res": True, "reason": f"商品主体存在主观涂抹/规避痕迹：{label}"},
                                ensure_ascii=False,
                            )
                        ),
                    },
                ],
            }
        )

    # 3. title_image_conflict_sft (A2 archetype: brand keyword in title + clean image -> res=false)
    if cat == "background":
        sft_rows.append(
            {
                "sample_id": f"{sid}__sft_conflict",
                "doc_family_id": fam,
                "channel": "wiki_rag_qa_direct",
                "pair_kind": "title_image_conflict_sft",
                "archetype": "image_title_conflict",
                "images": [src_img],
                "enable_thinking": False,
                "messages": [
                    {
                        "role": "system",
                        "content": "你是电商合规审核专家。严格以商品主体视觉实证为准：若仅标题包含词汇而图片无对应要素，必须输出 false。",
                    },
                    {
                        "role": "user",
                        "content": f"<image>\n商品标题：Premium Compatible Accessory for SampleBrand Style ({title})\n请结合图片判断商品主体是否出现 SampleBrand 标识。",
                    },
                    {
                        "role": "assistant",
                        "content": "核验要点：商品主体视觉画面干净无品牌标识。\n"
                        + json.dumps(
                            {"res": False, "reason": "商品主体图像未出现任何 SampleBrand 文字或图形标识，仅标题出现不构成视觉侵权。"},
                            ensure_ascii=False,
                        ),
                    },
                ],
            }
        )

    return cpt_rows, sft_rows


def run_v6_edit_pairs_pipeline(
    records: list[dict[str, Any]] | list[Path],
    output_dir: Path,
    *,
    v6_1_reference_paths: list[Path] | None = None,
    batch_size: int = 5000,
    shard_index: int = 0,
    num_shards: int = 1,
    resume: bool = False,
) -> dict[str, Any]:
    """Executes batched/sharded Line B V6->v11 generation and v7-vs-v6_1 dedup."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cpt_out = output_dir / CANONICAL_STORE_LAYOUT["v6_edit_pairs"]["cpt_cf_file"]
    sft_out = output_dir / CANONICAL_STORE_LAYOUT["v6_edit_pairs"]["sft_audit_file"]
    report_out = output_dir / CANONICAL_STORE_LAYOUT["v6_edit_pairs"]["report_file"]

    # Collect existing v6_1 keys so any overlapping v7 / v3_t rows are skipped cleanly
    v6_existing_keys: set[str] = set()
    if v6_1_reference_paths:
        for r in iter_records_stream(v6_1_reference_paths):
            for k in (r.get("sample_id"), r.get("image_sha")):
                if k:
                    v6_existing_keys.add(str(k))
    else:
        # Also scan inputs for v6_1 rows if mixed in a single file
        in_paths = list(records) if (isinstance(records, list) and records and isinstance(records[0], Path)) else []
        in_stream = iter_records_stream(in_paths) if in_paths else iter(records)  # type: ignore[arg-type]
        for r in in_stream:
            if str(r.get("source_split") or "").lower() == "v6_1":
                for k in (r.get("sample_id"), r.get("image_sha")):
                    if k:
                        v6_existing_keys.add(str(k))

    cfg = BatchConfig(
        batch_size=batch_size,
        shard_index=shard_index,
        num_shards=num_shards,
        resume=resume,
    )
    staged_combined = output_dir / CANONICAL_STORE_LAYOUT["v6_edit_pairs"]["cpt_cf_file"].replace(
        "v6_line_b_cpt_cf_pairs.jsonl", "_staged_combined.jsonl"
    )

    stats = {
        "v7_skipped_v3_t": 0,
        "v7_skipped_overlap": 0,
        "v6_categories": Counter(),
        "pair_kinds": Counter(),
    }

    def _process_batch(batch_rows: list[dict[str, Any]], _b_idx: int) -> list[dict[str, Any]]:
        out_bundle: list[dict[str, Any]] = []
        for rec in batch_rows:
            split_tag = str(rec.get("source_split") or "v6_1").lower()
            if split_tag == "v7":
                seg = str(rec.get("source_segment") or "").strip().lower()
                sid = str(rec.get("sample_id") or "").strip()
                sha = str(rec.get("image_sha") or "").strip()
                if seg == "v3_t":
                    stats["v7_skipped_v3_t"] += 1
                    continue
                if (sid and sid in v6_existing_keys) or (sha and sha in v6_existing_keys):
                    stats["v7_skipped_overlap"] += 1
                    continue

            primary = select_primary_v6_detection(list(rec.get("detections") or []))
            if primary:
                stats["v6_categories"][str(primary.get("category") or "unknown").lower()] += 1
            c_rows, s_rows = _build_line_b_pairs_for_record(rec)
            for cr in c_rows:
                stats["pair_kinds"][cr["pair_kind"]] += 1
                out_bundle.append({"_target": "cpt", "row": cr})
            for sr in s_rows:
                stats["pair_kinds"][sr["pair_kind"]] += 1
                out_bundle.append({"_target": "sft", "row": sr})
        return out_bundle

    batch_report = run_batched_stage(
        records,  # type: ignore[arg-type]
        staged_combined,
        _process_batch,
        config=cfg,
    )

    cpt_rows: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    for item in iter_records_stream([staged_combined]):
        if item.get("_target") == "cpt":
            cpt_rows.append(item["row"])
        elif item.get("_target") == "sft":
            sft_rows.append(item["row"])

    staged_combined.unlink(missing_ok=True)
    atomic_write_jsonl(cpt_out, cpt_rows)
    atomic_write_jsonl(sft_out, sft_rows)

    manifest = {
        "schema": "line_b_v6_v11_edit_pairs_v1",
        "batch_execution": batch_report,
        "v7_dedup_summary": {
            "v7_skipped_v3_t": stats["v7_skipped_v3_t"],
            "v7_skipped_overlap": stats["v7_skipped_overlap"],
        },
        "v6_primary_category_counts": dict(sorted(stats["v6_categories"].items())),
        "pair_kind_counts": dict(sorted(stats["pair_kinds"].items())),
        "cpt_cf_pairs_rows": len(cpt_rows),
        "sft_audit_pairs_rows": len(sft_rows),
        "artifacts": {
            "v6_line_b_cpt_cf_pairs": {"path": str(cpt_out), "sha256": sha256_file(cpt_out)},
            "v6_line_b_sft_audit_pairs": {"path": str(sft_out), "sha256": sha256_file(sft_out)},
        },
    }
    atomic_write_json(report_out, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="*", type=Path, default=[], help="V6 parquet / JSONL inputs")
    parser.add_argument("--v6-1-ref", nargs="*", type=Path, default=[], help="Optional v6_1 reference paths for v7 dedup")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.demo:
        inputs: list[Path] = [THIS_DIR / "examples" / "v6_edit_inventory_sample.jsonl"]
    elif args.inputs:
        inputs = args.inputs
    else:
        raise SystemExit("Specify --demo or --inputs <v6_1.parquet / jsonl>.")

    manifest = run_v6_edit_pairs_pipeline(
        inputs,
        args.output_dir,
        v6_1_reference_paths=args.v6_1_ref or None,
        batch_size=args.batch_size,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        resume=args.resume,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
