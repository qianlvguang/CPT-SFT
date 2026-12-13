#!/usr/bin/env python3
"""Source-agnostic Caption-RL checkpoint evaluator & Pareto gate (FP drop vs Recall hold)."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.post.caption_reward_plugins import score_ip_caption_detail
from training.post.sft_to_rl import convert_sft_record_to_rl


def _summarize_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"count": 0}
    no_ip = [d for d in items if d["gold_verdict"] == "no_ip"]
    has_ip = [d for d in items if d["gold_verdict"] == "has_ip"]
    return {
        "count": n,
        "overall_exact_acc": round(sum(1 for d in items if d["is_exact_match"]) / n, 4),
        "fanart_fp_rate": round(sum(1 for d in no_ip if d["is_fp"]) / len(no_ip), 4) if no_ip else 0.0,
        "std_ip_recall": round(sum(1 for d in has_ip if d["is_exact_match"]) / len(has_ip), 4) if has_ip else 0.0,
        "entity_confusion_rate": round(sum(1 for d in has_ip if d["is_entity_confusion"]) / len(has_ip), 4) if has_ip else 0.0,
        "format_fail_rate": round(sum(1 for d in items if d["format_fail"]) / n, 4),
        "tone_leak_rate": round(sum(1 for d in items if d["penalties"]["answer_tone_leak"] < 0) / n, 4),
        "hallucination_rate": round(sum(1 for d in items if d["penalties"]["caption_hallucination"] < 0) / n, 4),
        "mean_score": round(sum(d["score"] for d in items) / n, 4),
        "mean_think_tokens": round(sum(d["think_tokens"] for d in items) / n, 1),
    }


def evaluate_caption_predictions(
    gold_paths: list[Path],
    pred_path: Path,
    *,
    baseline_path: Path | None = None,
    max_recall_drop: float = 0.015,
    max_format_fail: float = 0.02,
    max_tone_leak: float = 0.01,
) -> dict[str, Any]:
    preds: dict[str, str] = {}
    with pred_path.open("r", encoding="utf-8") as pf:
        for line in pf:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            sid = str(obj.get("sample_id") or obj.get("id") or "")
            txt = obj.get("completion") or obj.get("prediction") or obj.get("response") or ""
            if not sid or sid in preds or not str(txt).strip():
                raise ValueError(f"Missing or duplicate prediction: {sid!r}")
            preds[sid] = str(txt)

    expected_ids: set[str] = set()
    all_details: list[dict[str, Any]] = []
    by_channel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for gp in gold_paths:
        with gp.open("r", encoding="utf-8") as gf:
            for line in gf:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                sid = str(row.get("sample_id") or row.get("id") or "")
                if sid in expected_ids or sid not in preds:
                    raise ValueError(f"Duplicate gold or missing prediction: {sid}")
                expected_ids.add(sid)
                rl_row = convert_sft_record_to_rl(row) if "solution" not in row else row
                sol = str(rl_row["solution"])
                meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
                d = score_ip_caption_detail(preds[sid], sol, meta=meta)
                all_details.append(d)
                by_channel[str(row.get("channel") or "default")].append(d)
                b_key = str(meta.get("bucket") or meta.get("rl_bucket") or "").strip()
                if b_key:
                    by_bucket[b_key].append(d)

    if set(preds) != expected_ids:
        raise ValueError("Predictions contain unknown sample IDs")
    overall = _summarize_items(all_details)
    channels = {ch: _summarize_items(items) for ch, items in sorted(by_channel.items())}
    buckets = {bk: _summarize_items(items) for bk, items in sorted(by_bucket.items())}

    delta: dict[str, float] | None = None
    gate_pass = (
        overall.get("format_fail_rate", 1.0) <= max_format_fail
        and overall.get("tone_leak_rate", 1.0) <= max_tone_leak
    ) if all_details else False
    if baseline_path is not None and all_details:
        base_rep = json.loads(baseline_path.read_text(encoding="utf-8"))
        base_ov = base_rep.get("overall", base_rep)
        fp_delta = round(overall["fanart_fp_rate"] - float(base_ov.get("fanart_fp_rate", 0.0)), 4)
        rec_delta = round(overall["std_ip_recall"] - float(base_ov.get("std_ip_recall", 0.0)), 4)
        acc_delta = round(overall["overall_exact_acc"] - float(base_ov.get("overall_exact_acc", 0.0)), 4)
        delta = {
            "fanart_fp_delta": fp_delta,
            "std_ip_recall_delta": rec_delta,
            "overall_acc_delta": acc_delta,
        }
        merch_ok = True
        base_buckets = base_rep.get("buckets") or {}
        if "bucket_B" in buckets and "bucket_B" in base_buckets:
            merch_delta = round(buckets["bucket_B"]["std_ip_recall"] - float(base_buckets["bucket_B"].get("std_ip_recall", 0.0)), 4)
            delta["merch_recall_delta"] = merch_delta
            merch_ok = merch_delta >= -max_recall_drop
        gate_pass = (
            fp_delta < 0.0
            and rec_delta >= -max_recall_drop
            and merch_ok
            and overall["format_fail_rate"] <= max_format_fail
            and overall["tone_leak_rate"] <= max_tone_leak
        )

    return {
        "gate_pass": gate_pass,
        "overall": overall,
        "channels": channels,
        "buckets": buckets,
        "delta": delta,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Caption-RL checkpoint predictions with Pareto FP/Recall gate.")
    parser.add_argument("--gold", nargs="+", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--max-recall-drop", type=float, default=0.015)
    parser.add_argument("--max-format-fail", type=float, default=0.02)
    parser.add_argument("--max-tone-leak", type=float, default=0.01)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    report = evaluate_caption_predictions(
        args.gold,
        args.predictions,
        baseline_path=args.baseline,
        max_recall_drop=args.max_recall_drop,
        max_format_fail=args.max_format_fail,
        max_tone_leak=args.max_tone_leak,
    )
    out_txt = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_txt + "\n", encoding="utf-8")
    print(out_txt)
    return 0 if report["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
