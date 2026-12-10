#!/usr/bin/env python3
"""Source-agnostic Pass@K boundary filter for FP-Suppression Caption RL.

Reads standard SFT JSONL + Pass@K rollout completions JSONL, prioritizes high-risk
FP & entity-confusion targets paired with positive recall guardrails, and writes
a balanced SFT JSONL ready for `run_post.sh --recipe ip_fp_suppress`.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.post.caption_reward_plugins import score_ip_caption_detail
from training.post.sft_to_rl import convert_sft_record_to_rl


def filter_fp_rl_dataset(
    sft_paths: list[Path],
    rollout_path: Path,
    output_path: Path,
    *,
    target_fp_ratio: float = 0.55,
    max_samples: int = 0,
    keep_zero_pass_fp: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    rollout_map: dict[str, list[str]] = {}
    with rollout_path.open("r", encoding="utf-8") as rf:
        for line in rf:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            sid = str(obj.get("sample_id") or obj.get("id") or "")
            comps = obj.get("completions") or obj.get("responses") or []
            if sid and isinstance(comps, list) and comps:
                rollout_map[sid] = [str(c) for c in comps]

    fp_targets: list[tuple[float, dict[str, Any]]] = []
    ent_conf_targets: list[tuple[float, dict[str, Any]]] = []
    recall_boundary: list[dict[str, Any]] = []
    recall_anchor: list[dict[str, Any]] = []
    input_total = 0
    matched_rollouts = 0
    dropped_trivial = 0

    for sp in sft_paths:
        with sp.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                input_total += 1
                row = json.loads(s)
                sid = str(row.get("sample_id") or row.get("id") or "")
                comps = rollout_map.get(sid)
                if not comps:
                    dropped_trivial += 1
                    continue
                matched_rollouts += 1
                rl_row = convert_sft_record_to_rl(row) if "solution" not in row else row
                sol = str(rl_row["solution"])
                meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}

                details = [score_ip_caption_detail(c, sol, meta=meta) for c in comps]
                gv = details[0]["gold_verdict"]
                k = len(details)
                fp_rate = sum(1 for d in details if d["is_fp"]) / k
                conf_rate = sum(1 for d in details if d["is_entity_confusion"]) / k
                exact_rate = sum(1 for d in details if d["is_exact_match"]) / k

                tagged = copy.deepcopy(row)
                tagged.setdefault("meta", {})

                if gv == "no_ip":
                    if fp_rate > 0.0 and (keep_zero_pass_fp or exact_rate > 0.0):
                        tagged["meta"]["rl_bucket"] = "fp_target"
                        fp_targets.append((fp_rate, tagged))
                    else:
                        dropped_trivial += 1
                elif gv == "has_ip":
                    if conf_rate > 0.0:
                        tagged["meta"]["rl_bucket"] = "entity_confusion_target"
                        ent_conf_targets.append((conf_rate, tagged))
                    elif 0.0 < exact_rate < 1.0:
                        tagged["meta"]["rl_bucket"] = "recall_guard_boundary"
                        recall_boundary.append(tagged)
                    elif exact_rate >= 1.0:
                        tagged["meta"]["rl_bucket"] = "recall_guard_anchor"
                        recall_anchor.append(tagged)
                    else:
                        # 0/K exact match on has_ip -> still keep as boundary if CHORD can rescue
                        tagged["meta"]["rl_bucket"] = "recall_guard_boundary"
                        recall_boundary.append(tagged)
                else:
                    dropped_trivial += 1

    # Prioritize worst FP & entity-confusion offenders
    fp_targets.sort(key=lambda x: x[0], reverse=True)
    ent_conf_targets.sort(key=lambda x: x[0], reverse=True)
    neg_pool = [r for _, r in fp_targets] + [r for _, r in ent_conf_targets]

    rng = random.Random(seed)
    rng.shuffle(recall_boundary)
    rng.shuffle(recall_anchor)
    pos_pool = recall_boundary + recall_anchor

    if max_samples > 0:
        n_neg_target = min(len(neg_pool), int(round(max_samples * target_fp_ratio)))
        n_pos_target = min(len(pos_pool), max_samples - n_neg_target)
    else:
        n_neg_target = len(neg_pool)
        if n_neg_target > 0 and target_fp_ratio < 1.0:
            desired_pos = int(round(n_neg_target * (1.0 - target_fp_ratio) / max(1e-6, target_fp_ratio)))
            n_pos_target = min(len(pos_pool), desired_pos)
        else:
            n_pos_target = len(pos_pool)

    selected = neg_pool[:n_neg_target] + pos_pool[:n_pos_target]
    rng.shuffle(selected)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as out_f:
        for r in selected:
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_path.replace(output_path)

    sel_fp = sum(1 for r in selected if r["meta"]["rl_bucket"] == "fp_target")
    sel_conf = sum(1 for r in selected if r["meta"]["rl_bucket"] == "entity_confusion_target")
    sel_rb = sum(1 for r in selected if r["meta"]["rl_bucket"] == "recall_guard_boundary")
    sel_ra = sum(1 for r in selected if r["meta"]["rl_bucket"] == "recall_guard_anchor")
    total_sel = len(selected)

    return {
        "ok": True,
        "output_path": str(output_path),
        "input_total": input_total,
        "matched_rollouts": matched_rollouts,
        "selected_total": total_sel,
        "fp_target": sel_fp,
        "entity_confusion_target": sel_conf,
        "recall_guard_boundary": sel_rb,
        "recall_guard_anchor": sel_ra,
        "dropped_trivial": dropped_trivial + (len(neg_pool) - n_neg_target) + (len(pos_pool) - n_pos_target),
        "neg_ratio": round((sel_fp + sel_conf) / max(1, total_sel), 4),
        "pos_ratio": round((sel_rb + sel_ra) / max(1, total_sel), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Filter Pass@K rollouts into an FP-Suppression + Recall-Guard RL dataset.")
    parser.add_argument("--sft-dataset", nargs="+", required=True, type=Path)
    parser.add_argument("--rollouts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-fp-ratio", type=float, default=0.55)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--keep-zero-pass-fp", default="true", choices=("true", "false"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    summary = filter_fp_rl_dataset(
        args.sft_dataset,
        args.rollouts,
        args.output,
        target_fp_ratio=args.target_fp_ratio,
        max_samples=args.max_samples,
        keep_zero_pass_fp=(args.keep_zero_pass_fp == "true"),
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
