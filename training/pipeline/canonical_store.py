#!/usr/bin/env python3
"""Cross-batch canonical store consolidator.

Merges identical logical data types scattered across multiple production batches
(e.g., CoT runs, CPT batches b001-b008b, T1 triage buckets, V6 Line B outputs)
into unified canonical stores while enforcing OOD isolation (`sch_v04`) and
junk discard (`trial100`, `withdrawn`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from batch_runner import (  # noqa: E402
    BatchConfig,
    atomic_write_json,
    iter_records_stream,
    sha256_file,
)
from schemas import (  # noqa: E402
    CANONICAL_STORE_LAYOUT,
    EXCLUDED_OOD_RUNS,
    JUNK_DISCARD_RUNS,
)


@dataclass(frozen=True)
class BatchInputSpec:
    """Describes one batch artifact to consolidate into a canonical store."""

    path: Path
    source_batch: str
    source_run: str = ""
    logical_type: str = "auto"  # auto | cpt_master | sft_unified | dpo_inventory | ood_eval


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _infer_run_name(rec: dict[str, Any], spec_run: str, path: Path | None) -> str:
    for candidate in (
        rec.get("source_run"),
        rec.get("run_id"),
        spec_run,
        rec.get("source_batch"),
        rec.get("batch_id"),
    ):
        val = str(candidate or "").strip()
        if val:
            return val
    if path is not None:
        return path.parent.name if path.stem in {"qa_midtrain_prose", "qa_sft_mixed_8_2", "qa_dpo_rejected_cots"} else path.stem
    return "unknown_run"


def _matches_run_tag(tag: str, run_set: Iterable[str]) -> bool:
    norm = tag.strip().lower()
    if not norm:
        return False
    for blocked in run_set:
        b = blocked.strip().lower()
        if b and (norm == b or b in norm):
            return True
    return False


def infer_logical_type(rec: dict[str, Any], hint: str = "auto") -> str:
    """Infers canonical logical store type from record structure or explicit hint."""
    if hint in {"cpt_master", "sft_unified", "dpo_inventory", "ood_eval"}:
        return hint
    if "rejected_response" in rec or "rejected" in rec:
        return "dpo_inventory"
    if rec.get("is_mutable_rule_sft"):
        return "sft_unified"
    msgs = rec.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        roles = {str(m.get("role") or "") for m in msgs if isinstance(m, dict)}
        if "user" in roles or "system" in roles:
            return "sft_unified"
    if rec.get("variant") in (1, 2, 3, 4, 5, 6) and rec.get("channel") not in {
        "ch6_general_replay",
        "ch5_flash_rag_raft",
    }:
        return "sft_unified"
    return "cpt_master"


def canonical_dedup_key(rec: dict[str, Any], logical_type: str) -> str:
    """Computes a stable cross-batch deduplication key per logical data type."""
    images = tuple(str(x) for x in (rec.get("images") or []))
    sid = str(rec.get("sample_id") or "").strip()

    if logical_type == "dpo_inventory":
        rej = str(rec.get("rejected_response") or rec.get("rejected") or "")
        return f"dpo|{sid}|{_sha256_str(rej)[:16]}"

    variant = rec.get("variant")
    cate = str(rec.get("cate_id") or "").strip()
    if variant in (1, 2, 3, 4, 5, 6) and sid and cate:
        return f"v{variant}|{sid}|{cate}|{','.join(images)}"

    fam = str(rec.get("doc_family_id") or rec.get("template_family_id") or "").strip()
    ch = str(rec.get("channel") or "").strip()
    if sid:
        mode = str(rec.get("enable_thinking", ""))
        return f"{logical_type}|{ch}|{fam}|{sid}|{mode}|{','.join(images)}"

    payload = json.dumps(rec.get("messages") or [], ensure_ascii=False, sort_keys=True)
    return f"{logical_type}|anon|{_sha256_str(payload + '|' + ','.join(images))[:24]}"


def consolidate_batches(
    batch_specs: list[BatchInputSpec],
    output_root: Path,
    *,
    excluded_ood_runs: Iterable[str] = EXCLUDED_OOD_RUNS,
    discard_junk_runs: Iterable[str] = JUNK_DISCARD_RUNS,
    batch_size: int = 5000,
    merge_existing: bool = True,
) -> dict[str, Any]:
    """Consolidates scattered batch inputs into unified canonical stores by logical type.

    Identical data types from multiple production batches (e.g. anime_film_v04 +
    remaining_v04 + bridge_5k + b001..b008b) land in ONE canonical store per type,
    keeping `source_batch` / `source_run` provenance in metadata and ledger.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    ood_set = {r.strip().lower() for r in excluded_ood_runs if str(r).strip()}
    junk_set = {r.strip().lower() for r in discard_junk_runs if str(r).strip()}

    store_paths: dict[str, Path] = {
        k: output_root / CANONICAL_STORE_LAYOUT[k]["data_file"]
        for k in ("cpt_master", "sft_unified", "dpo_inventory", "ood_eval")
    }
    ledger_path = output_root / CANONICAL_STORE_LAYOUT["cpt_master"]["ledger_file"]
    report_path = output_root / CANONICAL_STORE_LAYOUT["cpt_master"]["report_file"]

    seen_keys_by_store: dict[str, set[str]] = defaultdict(set)
    existing_counts: Counter[str] = Counter()
    tmp_files: dict[str, Path] = {}
    writers: dict[str, Any] = {}

    try:
        for store_name, dest in store_paths.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_dest = dest.parent / f".{dest.name}.tmp.{os.getpid()}"
            tmp_files[store_name] = tmp_dest
            fout = tmp_dest.open("w", encoding="utf-8")
            writers[store_name] = fout

            if merge_existing and dest.exists():
                for old_row in iter_records_stream([dest]):
                    k = canonical_dedup_key(old_row, store_name)
                    if k not in seen_keys_by_store[store_name]:
                        seen_keys_by_store[store_name].add(k)
                        fout.write(json.dumps(old_row, ensure_ascii=False) + "\n")
                        existing_counts[store_name] += 1

        new_kept_counts: Counter[str] = Counter()
        dup_skipped_counts: Counter[str] = Counter()
        ood_redirected_counts: Counter[str] = Counter()
        junk_discarded_counts: Counter[str] = Counter()
        ledger_entries: list[dict[str, Any]] = []
        now_iso = datetime.now(timezone.utc).isoformat()

        for spec in batch_specs:
            if not spec.path.exists():
                ledger_entries.append(
                    {
                        "source_batch": spec.source_batch,
                        "source_run": spec.source_run,
                        "source_path": str(spec.path),
                        "status": "missing_skipped",
                        "rows_read": 0,
                        "net_new_kept": 0,
                        "recorded_at": now_iso,
                    }
                )
                continue

            b_read = 0
            b_kept = 0
            b_dup = 0
            b_ood = 0
            b_junk = 0
            b_stores: Counter[str] = Counter()

            stream = iter_records_stream([spec.path], parquet_batch_size=max(256, batch_size))
            batch_buf: list[dict[str, Any]] = []

            def _flush(buf: list[dict[str, Any]]) -> None:
                nonlocal b_kept, b_dup, b_ood, b_junk
                for raw in buf:
                    rec = dict(raw)
                    run_tag = _infer_run_name(rec, spec.source_run or spec.source_batch, spec.path)
                    batch_tag = str(rec.get("source_batch") or spec.source_batch or run_tag)

                    if _matches_run_tag(run_tag, junk_set) or _matches_run_tag(batch_tag, junk_set):
                        b_junk += 1
                        junk_discarded_counts[run_tag] += 1
                        continue

                    base_type = infer_logical_type(rec, spec.logical_type)
                    if _matches_run_tag(run_tag, ood_set) or _matches_run_tag(batch_tag, ood_set):
                        target_store = "ood_eval"
                        b_ood += 1
                        ood_redirected_counts[run_tag] += 1
                        rec["ood_locked"] = True
                        rec["orig_logical_type"] = base_type
                    else:
                        target_store = base_type

                    rec["source_batch"] = batch_tag
                    rec["source_run"] = run_tag
                    rec.setdefault("logical_type", target_store)

                    d_key = canonical_dedup_key(rec, target_store)
                    if d_key in seen_keys_by_store[target_store]:
                        b_dup += 1
                        dup_skipped_counts[target_store] += 1
                        continue

                    seen_keys_by_store[target_store].add(d_key)
                    writers[target_store].write(json.dumps(rec, ensure_ascii=False) + "\n")
                    new_kept_counts[target_store] += 1
                    b_kept += 1
                    b_stores[target_store] += 1

            for item in stream:
                b_read += 1
                batch_buf.append(item)
                if len(batch_buf) >= batch_size:
                    _flush(batch_buf)
                    batch_buf = []
            if batch_buf:
                _flush(batch_buf)

            ledger_entries.append(
                {
                    "source_batch": spec.source_batch,
                    "source_run": spec.source_run or spec.source_batch,
                    "source_path": str(spec.path),
                    "logical_type_hint": spec.logical_type,
                    "status": "consolidated",
                    "rows_read": b_read,
                    "net_new_kept": b_kept,
                    "duplicates_skipped": b_dup,
                    "ood_redirected": b_ood,
                    "junk_discarded": b_junk,
                    "by_target_store": dict(sorted(b_stores.items())),
                    "recorded_at": now_iso,
                }
            )
    finally:
        for f in writers.values():
            f.close()

    for store_name, tmp_dest in tmp_files.items():
        os.replace(tmp_dest, store_paths[store_name])

    # Append or create unified consolidation ledger atomically
    prior_ledger: list[dict[str, Any]] = []
    if merge_existing and ledger_path.exists():
        prior_ledger = list(iter_records_stream([ledger_path]))
    ledger_tmp = ledger_path.parent / f".{ledger_path.name}.tmp.{os.getpid()}"
    with ledger_tmp.open("w", encoding="utf-8") as lf:
        for row in prior_ledger + ledger_entries:
            lf.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(ledger_tmp, ledger_path)

    store_totals = {
        k: existing_counts[k] + new_kept_counts[k] for k in sorted(store_paths.keys())
    }
    report = {
        "schema": "canonical_store_consolidation_v1",
        "batch_size": batch_size,
        "merge_existing": merge_existing,
        "input_batches_count": len(batch_specs),
        "existing_rows_by_store": dict(sorted(existing_counts.items())),
        "net_new_rows_by_store": dict(sorted(new_kept_counts.items())),
        "final_rows_by_store": store_totals,
        "duplicates_skipped_by_store": dict(sorted(dup_skipped_counts.items())),
        "ood_redirected_by_run": dict(sorted(ood_redirected_counts.items())),
        "junk_discarded_by_run": dict(sorted(junk_discarded_counts.items())),
        "artifacts": {
            k: {"path": str(p), "sha256": sha256_file(p), "rows": store_totals[k]}
            for k, p in sorted(store_paths.items())
        },
        "ledger_path": str(ledger_path),
        "ledger_entries_added": len(ledger_entries),
    }
    atomic_write_json(report_path, report)
    return report


def _parse_batch_spec_arg(raw: str) -> BatchInputSpec:
    # Format: [batch_id:[run_id:[logical_type:]]]path (supports simple path too)
    parts = raw.split(":", 3)
    if len(parts) == 1:
        p = Path(parts[0])
        return BatchInputSpec(path=p, source_batch=p.stem, source_run=p.parent.name)
    if len(parts) == 2:
        p = Path(parts[1])
        return BatchInputSpec(path=p, source_batch=parts[0], source_run=parts[0])
    if len(parts) == 3:
        p = Path(parts[2])
        return BatchInputSpec(path=p, source_batch=parts[0], source_run=parts[1])
    return BatchInputSpec(
        path=Path(parts[3]),
        source_batch=parts[0],
        source_run=parts[1],
        logical_type=parts[2] or "auto",
    )


def _run_demo(output_root: Path, *, batch_size: int) -> dict[str, Any]:
    demo_dir = output_root / "_demo_scattered_batches"
    demo_dir.mkdir(parents=True, exist_ok=True)

    b1 = demo_dir / "b006_anime_film_v04_prose.jsonl"
    b2 = demo_dir / "remaining_v04_prose.jsonl"
    b3 = demo_dir / "sch_v04_prose.jsonl"
    b4 = demo_dir / "trial100_dpo.jsonl"
    b5 = demo_dir / "remaining_v04_dpo.jsonl"

    b1.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sample_id": "demo_prose_01",
                        "doc_family_id": "fam_01",
                        "channel": "ch_qa_knowledge_prose",
                        "images": [],
                        "messages": [{"role": "assistant", "content": "[领域知识] 示例条目 01。"}],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "sample_id": "demo_prose_02",
                        "doc_family_id": "fam_02",
                        "channel": "ch_qa_knowledge_prose",
                        "images": [],
                        "messages": [{"role": "assistant", "content": "[领域知识] 示例条目 02。"}],
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Duplicate demo_prose_01 + 1 net-new incremental row
    b2.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sample_id": "demo_prose_01",
                        "doc_family_id": "fam_01",
                        "channel": "ch_qa_knowledge_prose",
                        "images": [],
                        "messages": [{"role": "assistant", "content": "[领域知识] 示例条目 01。"}],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "sample_id": "demo_prose_03_inc",
                        "doc_family_id": "fam_03",
                        "channel": "ch_qa_knowledge_prose",
                        "images": [],
                        "messages": [{"role": "assistant", "content": "[领域知识] remaining_v04 净增量条目 03。"}],
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # sch_v04 must be redirected to ood_eval!
    b3.write_text(
        json.dumps(
            {
                "sample_id": "sch_ood_01",
                "doc_family_id": "fam_sch_01",
                "channel": "ch_qa_knowledge_prose",
                "images": [],
                "messages": [{"role": "assistant", "content": "[OOD] sch_v04 保留集样本。"}],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    # trial100 junk must be discarded
    b4.write_text(
        json.dumps(
            {
                "sample_id": "trial_01",
                "messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
                "rejected_response": "bad",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    # valid student DPO row
    b5.write_text(
        json.dumps(
            {
                "sample_id": "dpo_rem_01",
                "doc_family_id": "fam_dpo_01",
                "messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
                "rejected_response": "参考答案指出合规。[S1]",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    specs = [
        BatchInputSpec(path=b1, source_batch="b006", source_run="anime_film_v04", logical_type="cpt_master"),
        BatchInputSpec(path=b2, source_batch="b009_inc", source_run="remaining_v04", logical_type="cpt_master"),
        BatchInputSpec(path=b3, source_batch="sch_v04", source_run="sch_v04", logical_type="cpt_master"),
        BatchInputSpec(path=b4, source_batch="trial100", source_run="trial100", logical_type="dpo_inventory"),
        BatchInputSpec(path=b5, source_batch="rem_dpo", source_run="remaining_v04", logical_type="dpo_inventory"),
    ]
    return consolidate_batches(specs, output_root, batch_size=batch_size, merge_existing=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch",
        action="append",
        default=[],
        help="Batch spec: `[batch_id:[run_id:[logical_type:]]]path` (repeatable)",
    )
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--no-merge-existing", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.demo:
        report = _run_demo(args.output_dir, batch_size=args.batch_size)
    elif args.batch:
        specs = [_parse_batch_spec_arg(raw) for raw in args.batch]
        report = consolidate_batches(
            specs,
            args.output_dir,
            batch_size=args.batch_size,
            merge_existing=not args.no_merge_existing,
        )
    else:
        raise SystemExit("Specify --demo or at least one --batch spec.")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
