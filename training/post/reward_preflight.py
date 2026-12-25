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
import random
import sys
from collections import defaultdict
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
from training.post.online_audit_reward import canonical_verdict, score_online_audit_v2_detail
from training.post.reward_plugins import _parse_audit_payload, score_commodity_audit_detail
from training.post.sft_to_rl import convert_sft_record_to_rl


def _pop_std(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    return math.sqrt(sum((x - m) ** 2 for x in vals) / n)


def _row_stratum(row: dict[str, Any]) -> str:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    return str(
        meta.get("template_id")
        or meta.get("reward_route")
        or row.get("channel")
        or "default"
    )


def _load_rl_rows(paths: list[Path], max_samples: int, seed: int = 42) -> list[dict[str, Any]]:
    """Streaming stratified reservoir sampling (O(max_samples) memory)."""
    rng = random.Random(seed)
    if max_samples <= 0:
        all_rows: list[dict[str, Any]] = []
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
                    all_rows.append(row)
        return all_rows

    # Bounded total reservoir buffer across all strata (prevents S * max_samples RAM blowup at 352+ templates)
    per_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_stratum: dict[str, int] = defaultdict(int)
    max_total_buffer = max(4 * max_samples, 512)
    cap_per_stratum = max(1, max_samples)
    total_seen = 0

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
                total_seen += 1
                st = _row_stratum(row)
                seen_stratum[st] += 1
                bucket = per_stratum[st]
                # Dynamically tighten per-stratum cap when many strata appear
                if len(per_stratum) * cap_per_stratum > max_total_buffer:
                    cap_per_stratum = max(1, max_total_buffer // len(per_stratum))
                    for b_key, b_vals in per_stratum.items():
                        if len(b_vals) > cap_per_stratum:
                            del b_vals[cap_per_stratum:]
                if len(bucket) < cap_per_stratum:
                    bucket.append(row)
                else:
                    j = rng.randrange(seen_stratum[st])
                    if j < cap_per_stratum:
                        bucket[j] = row

    if total_seen <= max_samples:
        out: list[dict[str, Any]] = []
        for st in sorted(per_stratum):
            out.extend(per_stratum[st])
        return out

    # Balanced round-robin draw across strata so rare strata are preserved
    selected: list[dict[str, Any]] = []
    strata = sorted(per_stratum)
    ptrs = {st: 0 for st in strata}
    while len(selected) < max_samples:
        progressed = False
        for st in strata:
            if len(selected) >= max_samples:
                break
            idx = ptrs[st]
            if idx < len(per_stratum[st]):
                selected.append(per_stratum[st][idx])
                ptrs[st] = idx + 1
                progressed = True
        if not progressed:
            break
    return selected


def _resolve_think_prefix(
    gold_think: str,
    sol: str,
    meta: dict[str, Any],
    think_tag_style: str = "auto",
) -> str:
    style = str(think_tag_style or "auto").strip().lower()
    if style not in ("auto", "qwen", "mistral"):
        raise ValueError(f"Unsupported think_tag_style={think_tag_style!r}; expected 'auto', 'qwen', or 'mistral'")
    sol_u = str(sol or "").upper()
    use_mistral = style == "mistral" or (
        style == "auto"
        and (
            "[THINK]" in sol_u
            or "[/THINK]" in sol_u
            or str(meta.get("think_tag_style") or "").strip().lower() == "mistral"
            or "empty_thinking_block" in meta
        )
    )
    if use_mistral:
        if gold_think:
            return f"[THINK]\n{gold_think}\n[/THINK]\n"
        if (
            meta.get("empty_thinking_block") is True
            or str(meta.get("reasoning_mode") or "").strip().lower() == "no_think"
            or "[THINK]" in sol_u
        ):
            return "[THINK][/THINK]"
        return ""
    return f"<think>\n{gold_think}\n</think>\n" if gold_think else ""


def _eval_family(
    rows: list[dict[str, Any]],
    reward_func: str,
    min_gold_echo: float,
    strict: bool = False,
    think_tag_style: str = "auto",
) -> dict[str, Any]:
    is_caption = reward_func in ("ip_caption_rl", "ip_fp_suppress", "ip_caption_judge_openai")
    is_audit = reward_func == "commodity_audit"
    is_v2 = reward_func in ("online_audit_v2", "ood_route_mixed")
    if not (is_caption or is_audit or is_v2):
        return {"reward_func": reward_func, "think_tag_style": think_tag_style, "skipped": True, "ok": (not strict)}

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
    inversion_cnt = 0
    compared_cnt = 0

    for row in rows:
        sol = str(row.get("solution") or "")
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        gold_think, gold_ans, _, _ = _split_think_and_answer(sol)
        think_prefix = _resolve_think_prefix(gold_think, sol, meta, think_tag_style=think_tag_style)

        if is_v2:
            raw_msgs = row.get("messages")
            prompt_txt = (
                "\n".join(
                    str(m.get("content") or "")
                    for m in raw_msgs
                    if isinstance(m, dict) and m.get("role") != "assistant"
                )
                if isinstance(raw_msgs, list)
                else None
            )
            echo_d = score_online_audit_v2_detail(sol, sol, meta=meta, prompt=prompt_txt)
            junk_c = "好的，我看一下这张图。"
            fmt_break_c = "画面描述正常。" if not gold_ans.strip().startswith("{") else "无格式纯文本结论。"
            junk_d = score_online_audit_v2_detail(junk_c, sol, meta=meta, prompt=prompt_txt)
            fmt_d = score_online_audit_v2_detail(fmt_break_c, sol, meta=meta, prompt=prompt_txt)
            variant_scores["junk"].append(junk_d["score"])
            variant_scores["format_break"].append(fmt_d["score"])
            variant_scores["gold_echo"].append(echo_d["score"])
            if echo_d.get("tier") in (1, 2, 3):
                committed_cnt += 1
            if echo_d.get("status") != "ok":
                continue
            try:
                gobj = json.loads(gold_ans)
            except Exception:
                gobj = None
            if not isinstance(gobj, dict):
                continue
            # Build wrong and minimal_right variants honoring the row's exact schema
            wrong_obj = dict(gobj)
            min_obj = dict(gobj)
            if "res" in gobj and type(gobj["res"]) is bool:
                wrong_obj["res"] = not gobj["res"]
                min_obj = {"res": gobj["res"], "reason": "判定合规。" if not gobj["res"] else "判定违规。"}
                known_cnt += 1
            elif any(k in gobj for k in ("verdict", "decision", "label", "结论", "判定")):
                vk = next(k for k in ("verdict", "decision", "label", "结论", "判定") if k in gobj)
                gv_canon = canonical_verdict(meta.get("verdict") or gobj[vk])
                if gv_canon == "positive_risk":
                    wrong_obj[vk], min_v = "safe", gobj[vk]
                elif gv_canon == "negative_safe":
                    wrong_obj[vk], min_v = "risk", gobj[vk]
                elif gv_canon == "abstain_review":
                    wrong_obj[vk], min_v = "risk", gobj[vk]
                else:
                    continue
                min_obj[vk] = min_v
                known_cnt += 1
            elif echo_d.get("tier") == 3 and gobj:
                # Pure attribute / object-list schema (no critical verdict): mutate by dropping first key
                first_k = next(iter(gobj))
                wrong_obj = {k: v for k, v in gobj.items() if k != first_k}
                min_obj = dict(gobj)
                known_cnt += 1
            else:
                continue
            wrong_c = think_prefix + json.dumps(wrong_obj, ensure_ascii=False)
            min_c = think_prefix + json.dumps(min_obj, ensure_ascii=False)
            wrong_d = score_online_audit_v2_detail(wrong_c, sol, meta=meta, prompt=prompt_txt)
            min_d = score_online_audit_v2_detail(min_c, sol, meta=meta, prompt=prompt_txt)
            variant_scores["wrong"].append(wrong_d["score"])
            variant_scores["minimal_right"].append(min_d["score"])
            compared_cnt += 1
            if echo_d["score"] > wrong_d["score"]:
                gold_gt_wrong_cnt += 1
            if echo_d["score"] + 1e-9 < min_d["score"]:
                inversion_cnt += 1
            continue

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
        if echo_d["score"] + 1e-9 < min_d["score"]:
            inversion_cnt += 1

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
            if not is_v2
            else max(means["junk"], means["format_break"]) < means["wrong"] < means["gold_echo"] and means["minimal_right"] <= means["gold_echo"] + 1e-9
        ) if compared_cnt > 0 else False,
        "gold_gt_wrong_rate": gold_gt_wrong_rate >= 0.95,
        "no_sample_inversion": inversion_cnt == 0,
        "score_std": score_std > 1e-3,
    }
    hints: list[str] = []
    if not checks["gold_echo_committed_rate"] or not checks["gold_verdict_known_rate"]:
        hints.append("solution lacks verdict/JSON payload: data contract mismatch (Caption-RL postmortem)")
    if inversion_cnt > 0:
        hints.append(f"shortcut: {inversion_cnt} sample(s) had minimal_right > gold_echo")

    return {
        "reward_func": reward_func,
        "think_tag_style": think_tag_style,
        "skipped": False,
        "n": n,
        "compared": compared_cnt,
        "inversion_count": inversion_cnt,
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
    strict: bool = False,
    think_tag_style: str = "auto",
) -> dict[str, Any]:
    rows = _load_rl_rows(paths, max_samples=samples)
    results = [
        _eval_family(
            rows,
            rf,
            min_gold_echo=min_gold_echo,
            strict=strict,
            think_tag_style=think_tag_style,
        )
        for rf in reward_funcs
    ]
    ok = all(r["ok"] for r in results) if strict else all(r["ok"] for r in results if not r.get("skipped"))
    return {"ok": ok, "think_tag_style": think_tag_style, "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline RL reward-landscape preflight check.")
    parser.add_argument("--dataset", nargs="+", required=True, type=Path)
    parser.add_argument("--reward-funcs", nargs="+", default=["ip_caption_rl"])
    parser.add_argument("--samples", type=int, default=108)
    parser.add_argument("--min-gold-echo", type=float, default=0.5)
    parser.add_argument("--strict", action="store_true", help="Fail if any reward function is skipped.")
    parser.add_argument(
        "--think-tag-style",
        default="auto",
        choices=("auto", "qwen", "mistral"),
        help="Thinking tag style emitted for synthetic wrong/minimal_right variants.",
    )
    args = parser.parse_args(argv)
    report = run_reward_preflight(
        args.dataset,
        args.reward_funcs,
        samples=args.samples,
        min_gold_echo=args.min_gold_echo,
        strict=args.strict,
        think_tag_style=args.think_tag_style,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
