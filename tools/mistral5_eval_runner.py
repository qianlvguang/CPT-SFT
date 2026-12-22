#!/usr/bin/env python3
"""Standalone dual-mode multimodal benchmark runner for Mistral 5 Nano."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mistral5_client import Mistral5Client, VALID_MODES  # noqa: E402

DEFAULT_IMAGE_ROOT = os.environ.get("IMAGE_ROOT", ".")
_COMPACT_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def compact_key(text: str) -> str:
    return _COMPACT_RE.sub("", str(text or "").lower())


def score_prediction(sample: dict[str, Any], prediction: str) -> tuple[bool | None, str]:
    """Match ip_flywheel/s6_stress_eval.py scoring when gold fields exist."""
    has_gold = ("expected_entity" in sample) or ("answerable" in sample)
    if not has_gold:
        return None, "unlabeled"

    pred = str(prediction or "").strip()
    if not pred:
        return False, "empty_prediction"

    if not sample.get("answerable", True):
        abstain_kws = ("不能", "不足", "没有", "未出现", "无法认定", "无可见")
        ok = any(k in pred for k in abstain_kws)
        return ok, "ok" if ok else "false_positive_overclaim"

    cands = [sample.get("expected_entity", "")] + list(sample.get("expected_aliases") or [])
    pred_ck = compact_key(pred)
    hit = any(
        (c in pred or (compact_key(c) and compact_key(c) in pred_ck))
        for c in cands
        if c
    )
    if sample.get("dimension") == "confusable_disambiguation" and "不能" in str(
        sample.get("gold_answer", "")
    ):
        return hit, "ok" if hit else "missing_entity_anchor"
    return hit, "ok" if hit else "missed_entity_or_detail"


def _resolve_image_path(raw: str, image_root: Path, dataset_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    cand_root = image_root / p
    if cand_root.exists():
        return cand_root
    cand_ds = dataset_dir / p
    if cand_ds.exists():
        return cand_ds
    return cand_root


def normalize_sample(
    row: dict[str, Any], idx: int, *, image_root: Path, dataset_dir: Path
) -> dict[str, Any]:
    sample_id = str(
        row.get("qa_id") or row.get("id") or row.get("sample_id") or f"row_{idx}"
    )
    raw_images: list[str] = []
    for key in ("image_rel_path", "image_path", "image"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            raw_images.append(val.strip())
    for key in ("image_paths", "images"):
        val = row.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    raw_images.append(item.strip())

    # Deduplicate while preserving order
    seen: set[str] = set()
    resolved_images: list[str] = []
    for img in raw_images:
        if img not in seen:
            seen.add(img)
            resolved_images.append(str(_resolve_image_path(img, image_root, dataset_dir)))

    sample: dict[str, Any] = {
        "qa_id": sample_id,
        "dimension": row.get("dimension", "unknown"),
        "category_type": row.get("category_type", "unknown"),
        "doc_id": row.get("doc_id"),
        "image_paths": resolved_images,
        "raw_messages": row.get("messages"),
        "prompt": row.get("question") or row.get("prompt"),
    }
    for gold_key in ("expected_entity", "expected_aliases", "answerable", "gold_answer"):
        if gold_key in row:
            sample[gold_key] = row[gold_key]
    return sample


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _mock_mode_result(sample: dict[str, Any], mode: str) -> dict[str, Any]:
    if "gold_answer" in sample and sample["gold_answer"]:
        text = str(sample["gold_answer"])
    elif not sample.get("answerable", True):
        text = "不能。现有视觉证据不足以认定。"
    elif sample.get("expected_entity"):
        text = f"该实体为 {sample['expected_entity']}。"
    else:
        text = "mock answer"

    if mode == "no_think":
        reasoning = ""
        comp_tokens = 24
        latency_ms = 120.0
        strategy = "mock_nothink"
    else:
        reasoning = "先观察图片主体，再对照细节特征。"
        comp_tokens = 96
        latency_ms = 410.0
        strategy = "official"

    correct, reason = score_prediction(sample, text)
    return {
        "clean_content": text,
        "raw_content": text,
        "reasoning": reasoning,
        "strategy_used": strategy,
        "thinking_leaked": False,
        "prompt_tokens": 128,
        "completion_tokens": comp_tokens,
        "reasoning_tokens": 0 if mode == "no_think" else 64,
        "latency_ms": latency_ms,
        "correct": correct,
        "score_reason": reason,
        "error": None,
    }


def _run_one_sample(
    sample: dict[str, Any],
    *,
    modes: list[str],
    client: Mistral5Client | None,
    nothink_strategy: str,
    system_prompt: str | None,
    temperature: float,
    max_tokens: int,
    mock: bool,
) -> dict[str, Any]:
    mode_results: dict[str, dict[str, Any]] = {}
    for mode in modes:
        if mock:
            mode_results[mode] = _mock_mode_result(sample, mode)
            continue
        assert client is not None
        try:
            resp = client.call(
                sample.get("prompt"),
                image_paths=sample.get("image_paths") or None,
                system_prompt=system_prompt,
                raw_messages=sample.get("raw_messages"),
                mode=mode,
                nothink_strategy=nothink_strategy,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            correct, reason = score_prediction(sample, resp.clean_content)
            mode_results[mode] = {
                "clean_content": resp.clean_content,
                "raw_content": resp.raw_content,
                "reasoning": resp.reasoning,
                "strategy_used": resp.strategy_used,
                "thinking_leaked": resp.thinking_leaked,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "reasoning_tokens": resp.reasoning_tokens,
                "latency_ms": resp.latency_ms,
                "correct": correct,
                "score_reason": reason,
                "error": None,
            }
        except Exception as exc:
            mode_results[mode] = {
                "clean_content": "",
                "raw_content": "",
                "reasoning": "",
                "strategy_used": nothink_strategy if mode == "no_think" else "official",
                "thinking_leaked": False,
                "prompt_tokens": None,
                "completion_tokens": None,
                "reasoning_tokens": None,
                "latency_ms": None,
                "correct": False if ("expected_entity" in sample or "answerable" in sample) else None,
                "score_reason": "request_error",
                "error": str(exc)[:300],
            }

    return {
        "qa_id": sample["qa_id"],
        "doc_id": sample.get("doc_id"),
        "dimension": sample.get("dimension", "unknown"),
        "category_type": sample.get("category_type", "unknown"),
        "image_count": len(sample.get("image_paths") or []),
        "modes": mode_results,
    }


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(p * len(s)) - 1))
    return round(s[idx], 2)


def build_summary(records: list[dict[str, Any]], modes: list[str]) -> dict[str, Any]:
    per_mode: dict[str, Any] = {}
    for mode in modes:
        n = len(records)
        errors = 0
        scored_n = 0
        correct_n = 0
        leak_n = 0
        comp_tokens: list[int] = []
        latencies: list[float] = []
        by_dim: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "ok": 0})
        by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "ok": 0})

        for rec in records:
            mr = rec["modes"].get(mode)
            if not mr:
                continue
            if mr.get("error"):
                errors += 1
            if mr.get("thinking_leaked"):
                leak_n += 1
            if isinstance(mr.get("completion_tokens"), int):
                comp_tokens.append(mr["completion_tokens"])
            if isinstance(mr.get("latency_ms"), (int, float)):
                latencies.append(float(mr["latency_ms"]))
            corr = mr.get("correct")
            if corr is not None:
                scored_n += 1
                correct_n += int(bool(corr))
                dim = str(rec.get("dimension") or "unknown")
                cat = str(rec.get("category_type") or "unknown")
                by_dim[dim]["n"] += 1
                by_dim[dim]["ok"] += int(bool(corr))
                by_cat[cat]["n"] += 1
                by_cat[cat]["ok"] += int(bool(corr))

        per_mode[mode] = {
            "n": n,
            "errors": errors,
            "scored_n": scored_n,
            "accuracy": round(correct_n / scored_n, 4) if scored_n else None,
            "thinking_leak_count": leak_n,
            "thinking_leak_rate": round(leak_n / n, 4) if n else 0.0,
            "avg_completion_tokens": round(sum(comp_tokens) / len(comp_tokens), 2)
            if comp_tokens
            else None,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2)
            if latencies
            else None,
            "p95_latency_ms": _percentile(latencies, 0.95),
            "by_dimension": {
                k: {"n": v["n"], "accuracy": round(v["ok"] / v["n"], 4)}
                for k, v in sorted(by_dim.items())
            },
            "by_category": {
                k: {"n": v["n"], "accuracy": round(v["ok"] / v["n"], 4)}
                for k, v in sorted(by_cat.items())
            },
        }

    comparison: dict[str, Any] = {}
    if "no_think" in per_mode and "effort_low" in per_mode:
        nt = per_mode["no_think"]
        el = per_mode["effort_low"]
        if nt["accuracy"] is not None and el["accuracy"] is not None:
            comparison["acc_gap_pp"] = round((el["accuracy"] - nt["accuracy"]) * 100.0, 2)
        if nt["avg_completion_tokens"] is not None and el["avg_completion_tokens"]:
            comparison["token_reduction_pct"] = round(
                (1.0 - nt["avg_completion_tokens"] / el["avg_completion_tokens"]) * 100.0,
                2,
            )
        if nt["avg_latency_ms"] and el["avg_latency_ms"]:
            comparison["latency_speedup"] = round(
                el["avg_latency_ms"] / nt["avg_latency_ms"], 2
            )

    return {
        "total_samples": len(records),
        "modes": per_mode,
        "comparison_effort_low_vs_no_think": comparison,
    }


def print_markdown_summary(summary: dict[str, Any]) -> None:
    print("| mode | n | errors | acc | leak_rate | avg_tok | avg_ms | p95_ms |")
    print("| :--- | -: | -: | -: | -: | -: | -: | -: |")
    for mode, m in summary["modes"].items():
        acc = f"{m['accuracy'] * 100:.2f}%" if m["accuracy"] is not None else "-"
        leak = f"{m['thinking_leak_rate'] * 100:.2f}%"
        tok = f"{m['avg_completion_tokens']:.1f}" if m["avg_completion_tokens"] is not None else "-"
        avg_ms = f"{m['avg_latency_ms']:.1f}" if m["avg_latency_ms"] is not None else "-"
        p95_ms = f"{m['p95_latency_ms']:.1f}" if m["p95_latency_ms"] is not None else "-"
        print(f"| {mode} | {m['n']} | {m['errors']} | {acc} | {leak} | {tok} | {avg_ms} | {p95_ms} |")

    cmp_info = summary.get("comparison_effort_low_vs_no_think") or {}
    if cmp_info:
        parts = []
        if "acc_gap_pp" in cmp_info:
            parts.append(f"acc_gap(low-nothink)={cmp_info['acc_gap_pp']:+.2f}pp")
        if "token_reduction_pct" in cmp_info:
            parts.append(f"token_reduction={cmp_info['token_reduction_pct']:.1f}%")
        if "latency_speedup" in cmp_info:
            parts.append(f"speedup={cmp_info['latency_speedup']:.2f}x")
        if parts:
            print("\n" + "  ".join(parts))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dual-mode multimodal eval runner for Mistral 5 Nano")
    parser.add_argument("--dataset", required=True, help="Path to JSONL test set")
    parser.add_argument("--output-dir", required=True, help="Directory for predictions.jsonl and summary.json")
    parser.add_argument("--api-base", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="mistral5-nano")
    parser.add_argument("--modes", default="no_think,effort_low")
    parser.add_argument("--nothink-strategy", default="auto")
    parser.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in VALID_MODES:
            parser.error(f"Invalid mode {m!r}; expected one of {VALID_MODES}")

    dataset_path = Path(args.dataset)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions.jsonl"
    summary_path = out_dir / "summary.json"

    raw_rows = load_jsonl(dataset_path)
    if args.limit > 0:
        raw_rows = raw_rows[: args.limit]
    samples = [
        normalize_sample(
            r, i, image_root=Path(args.image_root), dataset_dir=dataset_path.parent
        )
        for i, r in enumerate(raw_rows)
    ]

    existing_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and preds_path.exists():
        for rec in load_jsonl(preds_path):
            qid = str(rec.get("qa_id"))
            rec_modes = rec.get("modes") or {}
            if all(m in rec_modes for m in modes):
                existing_by_id[qid] = rec

    pending = [s for s in samples if s["qa_id"] not in existing_by_id]
    client = (
        None
        if args.mock
        else Mistral5Client(
            base_url=args.api_base,
            api_key=args.api_key,
            model=args.model,
            timeout=args.timeout,
        )
    )

    new_records: list[dict[str, Any]] = []
    if pending:
        if args.concurrency <= 1:
            for s in pending:
                new_records.append(
                    _run_one_sample(
                        s,
                        modes=modes,
                        client=client,
                        nothink_strategy=args.nothink_strategy,
                        system_prompt=args.system_prompt,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        mock=args.mock,
                    )
                )
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.concurrency
            ) as executor:
                futs = [
                    executor.submit(
                        _run_one_sample,
                        s,
                        modes=modes,
                        client=client,
                        nothink_strategy=args.nothink_strategy,
                        system_prompt=args.system_prompt,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        mock=args.mock,
                    )
                    for s in pending
                ]
                for fut in concurrent.futures.as_completed(futs):
                    new_records.append(fut.result())

    merged_by_id = {**existing_by_id}
    for rec in new_records:
        merged_by_id[rec["qa_id"]] = rec
    ordered_records = [merged_by_id[s["qa_id"]] for s in samples if s["qa_id"] in merged_by_id]

    with preds_path.open("w", encoding="utf-8") as f:
        for rec in ordered_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = build_summary(ordered_records, modes)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print_markdown_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
