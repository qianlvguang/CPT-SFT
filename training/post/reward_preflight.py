#!/usr/bin/env python3
"""Offline RL Reward-Landscape Preflight Gate.

Replays 5 synthetic policy variants (junk, format_break, wrong, minimal_right, gold_echo)
against the target reward function before launching RL training, catching data-contract
mismatches (e.g. plain-text gold on a JSON/verdict reward) and flat-negative plateaus.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.post.caption_reward_plugins import (
    _parse_caption_payload,
    _split_think_and_answer,
    score_ip_caption_detail,
)
from training.post.reward_plugins import _parse_audit_payload, score_commodity_audit_detail
from training.post.sft_to_rl import convert_sft_record_to_rl


def _pop_std(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    return math.sqrt(sum((x - m) ** 2 for x in vals) / n)


def _load_rl_rows(paths: list[Path], max_samples: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Dataset not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            for raw in f:
                s = raw.strip()
                if not s:
                    continue
                row = json.loads(s)
                if "solution" not in row:
                    row = convert_sft_record_to_rl(row)
                rows.append(row)
    if max_samples > 0 and len(rows) > max_samples:
        step = len(rows) / max_samples
        rows = [rows[int(i * step)] for i in range(max_samples)]
    return rows


def _eval_family(rows: list[dict[str, Any]], reward_func: str, min_gold_echo: float) -> dict[str, Any]:
    is_caption = reward_func in ("ip_caption_rl", "ip_fp_suppress", "ip_caption_judge_openai")
    is_audit = reward_func == "commodity_audit"
    if not (is_caption or is_audit):
        return {"reward_func": reward_func, "skipped": True, "ok": True}

    variant_scores: dict[str, list[float]] = {
        "junk": [],
        "format_break": [],
        "wrong": [],
        "minimal_right": [],
        "gold_echo": [],
    }
    known_cnt = 0
    committed_cnt = 0
    gold_gt_wrong_cnt = 0
    compared_cnt = 0

    for row in rows:
        sol = str(row.get("solution") or "")
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        gold_think, gold_ans, _, _ = _split_think_and_answer(sol)
        think_prefix = f"<think>\n{gold_think}\n</think>\n" if gold_think else ""

        if is_caption:
            gold_parsed = _parse_caption_payload(gold_ans)
            gv = gold_parsed["verdict"]
            if "has_ip" in meta and meta["has_ip"] is not None:
                gv = "has_ip" if meta["has_ip"] is True else ("no_ip" if meta["has_ip"] is False else str(meta["has_ip"]))
            elif meta.get("verdict"):
                gv = str(meta["verdict"]).lower()
            gold_entities = meta.get("entities") if isinstance(meta.get("entities"), list) else gold_parsed["entities"]
            gold_cap = meta.get("caption") if isinstance(meta.get("caption"), str) and meta["caption"].strip() else gold_parsed["caption"]
            scorer = score_ip_caption_detail
        else:
            gold_parsed = _parse_audit_payload(gold_ans)
            gv = str(meta.get("verdict") or gold_parsed["verdict"]).lower()
            if gv in ("risk",):
                gv = "positive_risk"
            elif gv in ("safe",):
                gv = "negative_safe"
            elif gv in ("abstain",):
                gv = "abstain_review"
            gold_entities = gold_parsed["entities"]
            gold_cap = gold_parsed["reason"] or gold_ans
            scorer = score_commodity_audit_detail

        junk_c = "好的，我看一下这张图。"
        fmt_break_c = gold_cap or "画面描述正常。"
        echo_d = scorer(sol, sol, meta=meta)
        junk_d = scorer(junk_c, sol, meta=meta)
        fmt_d = scorer(fmt_break_c, sol, meta=meta)

        variant_scores["junk"].append(junk_d["score"])
        variant_scores["format_break"].append(fmt_d["score"])
        variant_scores["gold_echo"].append(echo_d["score"])
        if echo_d.get("tier") == 1:
            committed_cnt += 1

        if gv == "unknown":
            continue
        known_cnt += 1

        if is_caption:
            if gv == "has_ip":
                wrong_obj = {"has_ip": False, "entities": [], "caption": gold_cap}
                min_obj = {"has_ip": True, "entities": gold_entities}
            else:
                conf = meta.get("confusable_entities") or []
                fake_ent = str(conf[0]) if isinstance(conf, list) and conf else "某已知IP角色"
                wrong_obj = {"has_ip": True, "entities": [fake_ent], "caption": gold_cap}
                hv = False if gv == "no_ip" else gv
                min_obj = {"has_ip": hv, "entities": gold_entities}
        else:
            if gv == "positive_risk":
                wrong_v, min_v = "safe", "risk"
            elif gv == "negative_safe":
                wrong_v, min_v = "risk", "safe"
            else:
                wrong_v, min_v = "risk", "abstain"
            wrong_obj = {
                "verdict": wrong_v,
                "entities": gold_entities,
                "rules": gold_parsed.get("rules", []),
                "bboxes": gold_parsed.get("bboxes", []),
                "evidence_source": gold_parsed.get("evidence_source", "image"),
                "reason": gold_cap,
            }
            min_obj = {
                "verdict": min_v,
                "entities": gold_entities,
                "rules": gold_parsed.get("rules", []),
            }

        wrong_c = think_prefix + json.dumps(wrong_obj, ensure_ascii=False)
        min_c = think_prefix + json.dumps(min_obj, ensure_ascii=False)
        wrong_d = scorer(wrong_c, sol, meta=meta)
        min_d = scorer(min_c, sol, meta=meta)
        variant_scores["wrong"].append(wrong_d["score"])
        variant_scores["minimal_right"].append(min_d["score"])

        compared_cnt += 1
        if echo_d["score"] > wrong_d["score"]:
            gold_gt_wrong_cnt += 1

    n = len(rows)
    means = {k: round(sum(v) / len(v), 4) if v else 0.0 for k, v in variant_scores.items()}
    all_scores = [s for v in variant_scores.values() for s in v]
    score_std = round(_pop_std(all_scores), 4)
    gold_echo_min = round(min(variant_scores["gold_echo"]), 4) if variant_scores["gold_echo"] else 0.0
    known_rate = round(known_cnt / max(1, n), 4)
    committed_rate = round(committed_cnt / max(1, n), 4)
    gold_gt_wrong_rate = round(gold_gt_wrong_cnt / max(1, compared_cnt), 4) if compared_cnt else 0.0

    checks = {
        "gold_echo_mean": means["gold_echo"] >= min_gold_echo,
        "gold_verdict_known_rate": known_rate >= 0.98,
        "gold_echo_committed_rate": committed_rate >= 0.98,
        "monotonic_landscape": (
            max(means["junk"], means["format_break"]) < means["wrong"] < means["minimal_right"] <= means["gold_echo"] + 1e-9
        ) if compared_cnt > 0 else False,
        "gold_gt_wrong_rate": gold_gt_wrong_rate >= 0.95,
        "score_std": score_std > 1e-3,
    }
    hints: list[str] = []
    if not checks["gold_echo_committed_rate"] or not checks["gold_verdict_known_rate"]:
        hints.append("solution lacks verdict/JSON payload: data contract mismatch (Caption-RL postmortem)")
    if compared_cnt > 0 and means["minimal_right"] > means["gold_echo"] + 1e-9:
        hints.append("shortcut: minimal answer outscores full gold")

    return {
        "reward_func": reward_func,
        "skipped": False,
        "n": n,
        "means": means,
        "gold_echo_min": gold_echo_min,
        "gold_verdict_known_rate": known_rate,
        "gold_echo_committed_rate": committed_rate,
        "gold_gt_wrong_rate": gold_gt_wrong_rate,
        "score_std": score_std,
        "checks": checks,
        "ok": all(checks.values()),
        "hints": hints,
    }


def run_reward_preflight(
    paths: list[Path],
    reward_funcs: list[str],
    samples: int = 108,
    min_gold_echo: float = 0.5,
) -> dict[str, Any]:
    rows = _load_rl_rows(paths, max_samples=samples)
    results = [_eval_family(rows, rf, min_gold_echo=min_gold_echo) for rf in reward_funcs]
    ok = all(r["ok"] for r in results if not r.get("skipped"))
    return {"ok": ok, "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline RL reward-landscape preflight check.")
    parser.add_argument("--dataset", nargs="+", required=True, type=Path)
    parser.add_argument("--reward-funcs", nargs="+", default=["ip_caption_rl"])
    parser.add_argument("--samples", type=int, default=108)
    parser.add_argument("--min-gold-echo", type=float, default=0.5)
    args = parser.parse_args(argv)
    report = run_reward_preflight(
        args.dataset,
        args.reward_funcs,
        samples=args.samples,
        min_gold_echo=args.min_gold_echo,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
