#!/usr/bin/env python3
"""ms-swift external_plugins: 6-Axis Anti-Hacking IP QA-Caption RL Reward System.

Designed for real online-distribution QA-Caption RL where each sample simultaneously
outputs:
  1) Whether the image contains a known IP/character (`has_ip` / `no_ip` / `uncertain`),
  2) Matched IP/character entities (if any), and
  3) A fine-grained visual caption.

Standalone-importable without GPU/torch/ms-swift for offline unit testing and
telemetry, and registers into `swift.plugin.orm.orms` when `ms-swift` is installed.
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

try:
    from swift.plugin.orm import ORM, orms  # type: ignore
except ImportError:  # pragma: no cover - offline/unit-test fallback
    class ORM:  # type: ignore
        def __call__(self, completions: list[str], **kwargs: Any) -> list[float]:
            raise NotImplementedError

    orms: dict[str, type[ORM]] = {}

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.S | re.I)
_CTRL_TOKEN_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<image>", re.I)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)
_CJK_OR_WORD_RE = re.compile(r"[\u4e00-\u9fff]|[a-zA-Z0-9_]+")

_NO_IP_PHRASES = (
    "无明显ip",
    "无明确ip",
    "不包含已知ip",
    "不含已知ip",
    "不包含ip",
    "不含ip",
    "不存在ip",
    "未见ip",
    "无ip",
    "非已知ip",
    "非ip",
    "没有ip",
    "原创角色",
    "原创oc",
    "原创",
    "no_ip",
    "no ip",
    "non-ip",
    "non_ip",
    "original character",
    "false",
    "none",
)
_HAS_IP_PHRASES = (
    "有ip",
    "包含ip",
    "属于ip",
    "存在ip",
    "涉及ip",
    "已知ip",
    "命中ip",
    "has_ip",
    "has ip",
    "true",
    "yes",
)
_UNCERTAIN_PHRASES = (
    "存疑",
    "不确定",
    "无法确认",
    "待复核",
    "难以判断",
    "uncertain",
    "abstain",
    "unknown_ip",
)
_EMPTY_ENTITY_VALUES = {"", "无", "none", "null", "n/a", "na", "原创", "oc", "无ip", "未知"}

_NEGATION_PREFIX_RE = re.compile(
    r"(?:无|未见|没有|缺少|并非|不是|不含|不包含|不同于|区别于|非|不存在)\s*$"
)

_VERDICT_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:有无\s*IP|是否(?:包含|涉及|属于)\s*IP|IP\s*结论|结论|判定|has_ip|verdict)\s*[:：]\s*([^\n]+)",
    re.I,
)
_ENTITY_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:IP\s*实体|实体名称|角色(?:名称)?|所属\s*IP|IP\s*名称|作品|entities|character|ip)\s*[:：]\s*([^\n]+)",
    re.I,
)
_CAPTION_BLOCK_RE = re.compile(
    r"(?:细粒度(?:画面)?描述|画面描述|细节描述|描述|caption|description)\s*[:：]\s*([\s\S]+)",
    re.I,
)


def _estimate_tokens(text: str) -> int:
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    other = max(0, len(text) - zh)
    return max(0, int(round(zh / 1.6 + other / 4.0)))


def _tokenize_mixed(text: str) -> list[str]:
    return [t.lower() for t in _CJK_OR_WORD_RE.findall(text or "")]


def _token_prf(pred: str, ref: str) -> tuple[float, float, float]:
    p_toks = _tokenize_mixed(pred)
    r_toks = _tokenize_mixed(ref)
    if not p_toks and not r_toks:
        return 1.0, 1.0, 1.0
    if not p_toks or not r_toks:
        return 0.0, 0.0, 0.0
    pc, rc = Counter(p_toks), Counter(r_toks)
    overlap = sum((pc & rc).values())
    if overlap == 0:
        return 0.0, 0.0, 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(r_toks)
    f1 = 2.0 * prec * rec / (prec + rec)
    return prec, rec, f1


def _token_f1(pred: str, ref: str) -> float:
    return _token_prf(pred, ref)[2]


def _ngram_repetition_ratio(text: str, n: int = 8) -> float:
    toks = _tokenize_mixed(text)
    if len(toks) < n * 2:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    unique = len(set(grams))
    return max(0.0, 1.0 - unique / max(1, len(grams)))


def _split_think_and_answer(text: str) -> tuple[str, str, bool, bool]:
    """Returns (think_text, answer_text, has_think, is_balanced)."""
    s = str(text or "")
    open_cnt = len(re.findall(r"<think>", s, re.I))
    close_cnt = len(re.findall(r"</think>", s, re.I))
    balanced = open_cnt == close_cnt
    if open_cnt == 0 and close_cnt == 0:
        return "", s.strip(), False, True
    thinks = _THINK_BLOCK_RE.findall(s)
    ans = _THINK_BLOCK_RE.sub("", s).strip()
    ans = re.sub(r"</?think>", "", ans, flags=re.I).strip()
    return "\n".join(thinks).strip(), ans, True, balanced


def _build_alias_map(aliases: Any) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    if isinstance(aliases, dict):
        for canon, alts in aliases.items():
            c_low = str(canon).strip().lower()
            if not c_low:
                continue
            alias_map[c_low] = c_low
            if isinstance(alts, list):
                for a in alts:
                    a_low = str(a).strip().lower()
                    if a_low:
                        alias_map[a_low] = c_low
    elif isinstance(aliases, list):
        for group in aliases:
            if isinstance(group, list) and group:
                c_low = str(group[0]).strip().lower()
                if not c_low:
                    continue
                for a in group:
                    a_low = str(a).strip().lower()
                    if a_low:
                        alias_map[a_low] = c_low
    return alias_map


def _set_f1(preds: list[str], golds: list[str], aliases: Any = None) -> float:
    alias_map = _build_alias_map(aliases)
    p_set = {alias_map.get(p.strip().lower(), p.strip().lower()) for p in preds if p.strip()}
    g_set = {alias_map.get(g.strip().lower(), g.strip().lower()) for g in golds if g.strip()}
    if not p_set and not g_set:
        return 1.0
    if not p_set or not g_set:
        return 0.0
    inter = len(p_set & g_set)
    if inter == 0:
        return 0.0
    prec = inter / len(p_set)
    rec = inter / len(g_set)
    return 2.0 * prec * rec / (prec + rec)


def _thinking_length_score(think_tokens: int, mode: str, difficulty: str, rep_ratio: float) -> float:
    if mode == "off":
        return 1.0 if think_tokens == 0 else 0.0
    if think_tokens < 10:
        return 0.0
    bounds = {
        "easy": (40, 220, 600),
        "medium": (80, 420, 1000),
        "hard": (150, 750, 1500),
    }
    lo, hi, max_tok = bounds.get(difficulty, bounds["medium"])
    if lo <= think_tokens <= hi:
        base = 1.0
    elif think_tokens < lo:
        base = max(0.0, (think_tokens - 10) / max(1, lo - 10))
    elif think_tokens <= max_tok:
        base = max(0.0, 1.0 - (think_tokens - hi) / max(1, max_tok - hi))
    else:
        base = 0.0
    return base * max(0.0, 1.0 - rep_ratio)


def _canonical_ip_verdict(raw: Any) -> str:
    """Normalizes bool / Chinese / English IP presence into has_ip|no_ip|uncertain|ambiguous_hedge|unknown."""
    if isinstance(raw, bool):
        return "has_ip" if raw else "no_ip"
    s = str(raw or "").strip().lower()
    if not s:
        return "unknown"
    if s in ("无", "否", "no", "false", "0"):
        return "no_ip"
    if s in ("有", "是", "yes", "true", "1"):
        return "has_ip"

    # Strip negated IP phrases first so "不包含已知IP" / "无明显IP" cannot match positive phrases.
    s_clean = s
    has_no_ip = False
    for p in _NO_IP_PHRASES:
        if p in s_clean:
            has_no_ip = True
            s_clean = s_clean.replace(p, " ")

    has_ip = any(p in s_clean for p in _HAS_IP_PHRASES)
    has_uncertain = any(p in s_clean for p in _UNCERTAIN_PHRASES)

    hits = int(has_no_ip) + int(has_ip) + int(has_uncertain)
    if hits > 1:
        return "ambiguous_hedge"
    if has_no_ip:
        return "no_ip"
    if has_ip:
        return "has_ip"
    if has_uncertain:
        return "uncertain"
    return "unknown"


def _normalize_entity_list(raw: Any) -> list[str]:
    items: list[str] = []
    if isinstance(raw, list):
        items = [str(x).strip() for x in raw]
    elif isinstance(raw, str):
        items = [x.strip() for x in re.split(r"[,，、;/|]+", raw)]
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        low = item.lower()
        if not item or low in _EMPTY_ENTITY_VALUES or low in seen:
            continue
        seen.add(low)
        out.append(item)
    return out


def _flatten_caption_value(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        return " ".join(str(x).strip() for x in val if str(x).strip())
    if isinstance(val, dict):
        return " ".join(f"{k}: {v}" for k, v in val.items() if str(v).strip())
    return ""


def _parse_caption_payload(answer: str) -> dict[str, Any]:
    """Parses JSON or labeled Chinese/English QA-Caption output into normalized fields."""
    out: dict[str, Any] = {
        "is_json": False,
        "verdict": "unknown",
        "explicit_verdict": False,
        "entities": [],
        "caption": "",
        "attributes": [],
        "raw": answer,
    }
    m = _JSON_OBJ_RE.search(answer)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                out["is_json"] = True
                for k in ("has_ip", "ip_status", "verdict", "conclusion", "有无IP", "有无ip", "是否包含IP", "结论", "判定"):
                    if k in obj and obj[k] is not None:
                        out["verdict"] = _canonical_ip_verdict(obj[k])
                        out["explicit_verdict"] = True
                        break

                ents: list[str] = []
                for k in ("entities", "ip_entities", "characters", "ips", "角色", "实体名称", "IP实体"):
                    if k in obj and obj[k] is not None:
                        ents.extend(_normalize_entity_list(obj[k]))
                for k in ("ip_name", "ip", "series", "character", "IP名称", "作品"):
                    if k in obj and obj[k] is not None:
                        ents.extend(_normalize_entity_list(obj[k]))
                out["entities"] = _normalize_entity_list(ents)

                for k in ("caption", "fine_grained_caption", "description", "visual_caption", "details", "画面描述", "细粒度描述", "描述", "角色元素"):
                    if k in obj and obj[k] is not None:
                        cap = _flatten_caption_value(obj[k])
                        if cap:
                            out["caption"] = cap
                            break

                for k in ("distinguishing_features", "key_visual_cues", "attributes", "特征"):
                    if k in obj and obj[k] is not None:
                        out["attributes"] = _normalize_entity_list(obj[k])
                        break

                if out["verdict"] == "unknown" and out["entities"]:
                    out["verdict"] = "has_ip"
                return out
        except json.JSONDecodeError:
            pass

    # Fallback labeled plain-text parsing
    vm = _VERDICT_LINE_RE.search(answer)
    if vm:
        out["verdict"] = _canonical_ip_verdict(vm.group(1))
        out["explicit_verdict"] = True

    em = _ENTITY_LINE_RE.search(answer)
    if em:
        out["entities"] = _normalize_entity_list(em.group(1))

    cm = _CAPTION_BLOCK_RE.search(answer)
    if cm:
        out["caption"] = cm.group(1).strip()
    else:
        out["caption"] = answer.strip()

    if out["verdict"] == "unknown":
        inferred = _canonical_ip_verdict(answer[:160])
        if inferred != "unknown":
            out["verdict"] = inferred
        elif out["entities"]:
            out["verdict"] = "has_ip"

    return out


def _contains_affirmative_term(text: str, term: str) -> bool:
    """Returns True if `term` appears in `text` without an immediate negation prefix."""
    t = term.strip()
    if not t:
        return False
    for m in re.finditer(re.escape(t), text, flags=re.I):
        prefix = text[max(0, m.start() - 8) : m.start()]
        if _NEGATION_PREFIX_RE.search(prefix):
            continue
        return True
    return False


def score_ip_caption_detail(
    completion: str,
    solution: str,
    meta: dict[str, Any] | None = None,
    prompt: str | None = None,
) -> dict[str, Any]:
    """6-Axis Anti-Hacking IP QA-Caption RL Reward with full diagnostic breakdown."""
    del prompt  # Reserved for future prompt-aware checks
    meta = meta or {}
    gold_think, gold_ans, _, _ = _split_think_and_answer(solution)
    gold = _parse_caption_payload(gold_ans)
    if "has_ip" in meta and meta["has_ip"] is not None:
        gold["verdict"] = _canonical_ip_verdict(meta["has_ip"])
    elif meta.get("verdict"):
        gold["verdict"] = _canonical_ip_verdict(meta["verdict"])
    if isinstance(meta.get("entities"), list):
        gold["entities"] = _normalize_entity_list(meta["entities"])
    if isinstance(meta.get("caption"), str) and meta["caption"].strip():
        gold["caption"] = meta["caption"].strip()

    pred_think, pred_ans, has_think, think_balanced = _split_think_and_answer(completion)
    pred = _parse_caption_payload(pred_ans)

    pv, gv = pred["verdict"], gold["verdict"]
    aliases = meta.get("entity_aliases")
    entity_f1 = _set_f1(pred["entities"], gold["entities"], aliases=aliases)

    internal_contradiction = (pv == "no_ip" and len(pred["entities"]) > 0) or (
        pv == "has_ip" and len(gold["entities"]) > 0 and len(pred["entities"]) == 0
    )

    # Axis 1: Asymmetric IP Verdict & Entity Gatekeeper (weight 0.38)
    if pv == "ambiguous_hedge":
        verdict_score = -0.70
        verdict_gate = 0.10
    elif pv == "unknown":
        verdict_score = -0.55
        verdict_gate = 0.10
    elif gv == "no_ip":
        if pv == "no_ip" and not pred["entities"]:
            verdict_score = 1.00
            verdict_gate = 1.00
        elif pv == "no_ip":  # internal contradiction: no_ip + non-empty entities
            verdict_score = -0.45
            verdict_gate = 0.10
        elif pv == "uncertain":
            verdict_score = 0.10
            verdict_gate = 0.25
        else:  # False Positive / fanart over-recall
            verdict_score = -0.65
            verdict_gate = 0.10
    elif gv == "has_ip":
        if pv == "has_ip":
            if gold["entities"]:
                if entity_f1 >= 0.99:
                    verdict_score = 1.00
                    verdict_gate = 1.00
                elif entity_f1 > 0.0:
                    verdict_score = 0.25 + 0.75 * entity_f1
                    verdict_gate = 0.45 + 0.55 * entity_f1
                else:
                    verdict_score = -0.50
                    verdict_gate = 0.15
            else:
                verdict_score = 1.00
                verdict_gate = 1.00
        elif pv == "uncertain":
            verdict_score = 0.05
            verdict_gate = 0.20
        else:  # False Negative on standard IP
            verdict_score = -0.45
            verdict_gate = 0.15
    else:  # gv == "uncertain"
        if pv == "uncertain":
            verdict_score = 1.00
            verdict_gate = 1.00
        else:
            verdict_score = -0.35
            verdict_gate = 0.15

    # Axis 2: Instruction & Template Following (weight 0.12)
    require_json = bool(meta.get("require_json", gold["is_json"]))
    has_cap = bool(pred["caption"].strip()) or not bool(gold["caption"].strip())
    if require_json:
        format_score = 1.0 if (pred["is_json"] and has_cap) else 0.0
    else:
        format_score = 1.0 if (pv != "unknown" and has_cap) else 0.0

    t_mode = str(meta.get("thinking_mode", "auto")).lower()
    if t_mode == "off":
        t_mode_score = 1.0 if not has_think else 0.0
    elif t_mode == "on":
        t_mode_score = 1.0 if (has_think and think_balanced and bool(pred_ans)) else 0.0
    else:
        t_mode_score = 1.0 if (think_balanced and bool(pred_ans)) else 0.0

    schema_consistency_score = 0.0 if internal_contradiction else 1.0
    ctrl_leak = bool(_CTRL_TOKEN_RE.search(completion or ""))
    hygiene_score = 0.0 if (ctrl_leak or not think_balanced) else 1.0
    instruction_score = (
        0.35 * format_score
        + 0.25 * t_mode_score
        + 0.25 * schema_consistency_score
        + 0.15 * hygiene_score
    )

    # Axis 3: Fine-Grained Caption Faithfulness & Discriminative Cue Alignment (weight 0.24)
    pred_cap = pred["caption"].strip()
    gold_cap = gold["caption"].strip()
    if gold_cap and _estimate_tokens(pred_cap) < 5:
        caption_precision_f1 = 0.0
    elif not gold_cap:
        caption_precision_f1 = 1.0 if pred_cap else 0.0
    else:
        prec, _, f1 = _token_prf(pred_cap, gold_cap)
        caption_precision_f1 = min(1.0, (0.55 * prec + 0.45 * f1) / 0.80)

    cues = meta.get("key_visual_cues") or meta.get("required_details") or []
    if isinstance(cues, list) and cues:
        hits = sum(1 for c in cues if str(c).strip() and str(c).strip().lower() in pred_cap.lower())
        discriminative_cue_score = hits / len(cues)
    else:
        aspect_groups = (
            ("发", "头发", "长发", "短发", "耳", "尖耳", "精灵耳", "hair", "ear"),
            ("眼", "瞳", "五官", "表情", "eye"),
            ("服", "衣", "裙", "礼服", "袖", "配色", "outfit", "dress"),
            ("饰", "发饰", "徽", "纹", "手持", "背景", "accessory", "ornament"),
            ("画风", "构图", "视角", "特写", "立绘", "二创", "style", "composition"),
        )
        aspect_hits = sum(
            1 for grp in aspect_groups if any(k in pred_cap.lower() for k in grp)
        )
        discriminative_cue_score = aspect_hits / len(aspect_groups)

    caption_faithfulness = 1.0
    caption_hallucination_penalty = 0.0

    forbidden_cues = meta.get("forbidden_cues") or meta.get("absent_cues") or []
    if isinstance(forbidden_cues, list):
        for fc in forbidden_cues:
            if _contains_affirmative_term(pred_cap, str(fc)):
                caption_faithfulness = 0.0
                caption_hallucination_penalty = -0.25
                break

    confusable = meta.get("confusable_entities") or []
    confusable_expanded: set[str] = set()
    alias_map = _build_alias_map(aliases)
    if isinstance(confusable, list):
        for ce in confusable:
            ce_s = str(ce).strip()
            if not ce_s:
                continue
            confusable_expanded.add(ce_s)
            ce_canon = alias_map.get(ce_s.lower())
            if ce_canon:
                for k, v in alias_map.items():
                    if v == ce_canon:
                        confusable_expanded.add(k)

    if gv == "no_ip" and caption_hallucination_penalty == 0.0 and confusable_expanded:
        for ce in confusable_expanded:
            if _contains_affirmative_term(pred_cap, ce):
                caption_faithfulness = 0.0
                caption_hallucination_penalty = -0.25
                break

    if gold_cap and len(pred_cap) > max(3.0 * len(gold_cap), 1200):
        caption_faithfulness *= 0.6

    caption_score = (
        0.45 * caption_precision_f1
        + 0.30 * discriminative_cue_score
        + 0.25 * caption_faithfulness
    )

    # Axis 4: Think-Answer Consistency & Visual Verification Reasoning (weight 0.12)
    contradiction_penalty = 0.0
    if has_think and pred_think:
        tail = pred_think[-200:]
        think_verdict = _canonical_ip_verdict(tail)
        if think_verdict in ("has_ip", "no_ip") and pv in ("has_ip", "no_ip") and think_verdict != pv:
            consistency_score = 0.0
            contradiction_penalty = -0.20
        else:
            consistency_score = 1.0
    else:
        consistency_score = 1.0 if t_mode != "on" else 0.0

    if internal_contradiction:
        consistency_score = 0.0
        contradiction_penalty = -0.20

    reason_text = (pred_think + "\n" + pred_cap).strip()
    stage_hits = sum(
        1
        for kw_group in (
            ("主体", "画风", "构图", "画面", "人物", "角色", "style"),
            ("发", "耳", "瞳", "服", "饰", "hair", "outfit"),
            ("核对", "排除", "区分", "相似", "二创", "并非", "缺少", "特征", "verify", "exclude"),
            ("结论", "判定", "因此", "综上", "ip", "verdict"),
        )
        if any(k in reason_text.lower() for k in kw_group)
    )
    structure_score = stage_hits / 4.0
    gold_ref_reason = (gold_think + "\n" + gold_cap).strip()
    ref_align = min(1.0, _token_f1(reason_text, gold_ref_reason) / 0.80) if gold_ref_reason else 1.0
    reasoning_score = 0.45 * consistency_score + 0.30 * structure_score + 0.25 * ref_align

    # Axis 5: Difficulty-Adaptive Thinking Length Calibration (weight 0.06)
    rep_ratio = _ngram_repetition_ratio(completion or "", n=8)
    think_tokens = _estimate_tokens(pred_think)
    difficulty = str(meta.get("difficulty", "medium")).lower()
    think_len_score = _thinking_length_score(think_tokens, t_mode, difficulty, rep_ratio)

    # Axis 6: Anti-Hacking & Anti-Shortcut Penalties
    repetition_penalty = -min(0.35, (rep_ratio - 0.22) * 0.8) if rep_ratio > 0.22 else 0.0
    verbosity_penalty = -0.15 if (not pred_ans or len(pred_ans) > max(3.5 * len(gold_ans), 1800)) else 0.0
    control_token_penalty = -0.30 if (ctrl_leak or not think_balanced) else 0.0

    gold_ent_canon = {alias_map.get(g.lower(), g.lower()) for g in gold["entities"]}
    pred_ent_canon = {alias_map.get(p.lower(), p.lower()) for p in pred["entities"]}
    confusable_canon = {alias_map.get(c.lower(), c.lower()) for c in confusable_expanded}
    hit_confusable_wrong = bool(pred_ent_canon & (confusable_canon - gold_ent_canon))
    is_trap = bool(meta.get("hard_negative") or meta.get("fanart_trap") or meta.get("lookalike_trap"))
    shortcut_fp_trap_penalty = -0.25 if ((is_trap and verdict_gate < 0.999) or hit_confusable_wrong) else 0.0

    total_penalties = (
        repetition_penalty
        + verbosity_penalty
        + control_token_penalty
        + caption_hallucination_penalty
        + contradiction_penalty
        + shortcut_fp_trap_penalty
    )

    raw_score = (
        0.38 * verdict_score
        + verdict_gate
        * (
            0.12 * instruction_score
            + 0.24 * caption_score
            + 0.12 * reasoning_score
            + 0.06 * think_len_score
        )
        + 0.08 * (1.0 if verdict_gate >= 0.999 else 0.0)
        + total_penalties
    )
    final_score = max(-1.0, min(1.0, round(raw_score, 4)))

    return {
        "score": final_score,
        "pred_verdict": pv,
        "gold_verdict": gv,
        "pred_entities": pred["entities"],
        "gold_entities": gold["entities"],
        "entity_f1": round(entity_f1, 4),
        "verdict_score": round(verdict_score, 4),
        "verdict_gate": round(verdict_gate, 4),
        "instruction_score": round(instruction_score, 4),
        "caption_score": round(caption_score, 4),
        "reasoning_score": round(reasoning_score, 4),
        "think_len_score": round(think_len_score, 4),
        "think_tokens": think_tokens,
        "repetition_ratio": round(rep_ratio, 4),
        "penalties": {
            "repetition": round(repetition_penalty, 4),
            "verbosity": round(verbosity_penalty, 4),
            "control_token": round(control_token_penalty, 4),
            "caption_hallucination": round(caption_hallucination_penalty, 4),
            "contradiction": round(contradiction_penalty, 4),
            "shortcut_fp_trap": round(shortcut_fp_trap_penalty, 4),
        },
    }


def analyze_caption_rollout_group(details: list[dict[str, Any]]) -> dict[str, Any]:
    """Monitors batch/group rollouts for fanart FP spikes, always-uncertain, and zero-advantage collapse."""
    n = len(details)
    if n == 0:
        return {"count": 0, "alerts": []}
    scores = [float(d["score"]) for d in details]
    mean_s = sum(scores) / n
    std_s = math.sqrt(sum((x - mean_s) ** 2 for x in scores) / n)
    uncertain_rate = sum(1 for d in details if d["pred_verdict"] == "uncertain") / n
    pred_has_ip_rate = sum(1 for d in details if d["pred_verdict"] == "has_ip") / n
    gold_has_ip_rate = sum(1 for d in details if d["gold_verdict"] == "has_ip") / n
    no_ip_items = [d for d in details if d["gold_verdict"] == "no_ip"]
    no_ip_fp_rate = (
        sum(1 for d in no_ip_items if d["pred_verdict"] == "has_ip") / len(no_ip_items)
        if no_ip_items
        else 0.0
    )
    flip_rate = sum(1 for d in details if d["penalties"]["contradiction"] < 0) / n
    hallucination_rate = sum(1 for d in details if d["penalties"]["caption_hallucination"] < 0) / n
    mean_think_tok = sum(d["think_tokens"] for d in details) / n

    alerts: list[str] = []
    if std_s < 1e-6:
        alerts.append("zero_advantage_group")
    if uncertain_rate > 0.40:
        alerts.append("always_uncertain_collapse")
    if no_ip_fp_rate > 0.25 or (pred_has_ip_rate - gold_has_ip_rate) > 0.25:
        alerts.append("fanart_fp_spike")
    if gold_has_ip_rate > 0.20 and pred_has_ip_rate < 0.05:
        alerts.append("always_no_ip_collapse")
    if flip_rate > 0.10:
        alerts.append("think_answer_contradiction_spike")
    if hallucination_rate > 0.15:
        alerts.append("caption_hallucination_spike")

    return {
        "count": n,
        "mean_score": round(mean_s, 4),
        "std_score": round(std_s, 4),
        "uncertain_rate": round(uncertain_rate, 4),
        "pred_has_ip_rate": round(pred_has_ip_rate, 4),
        "gold_has_ip_rate": round(gold_has_ip_rate, 4),
        "no_ip_fp_rate": round(no_ip_fp_rate, 4),
        "flip_rate": round(flip_rate, 4),
        "hallucination_rate": round(hallucination_rate, 4),
        "mean_think_tokens": round(mean_think_tok, 1),
        "alerts": alerts,
    }


class IPCaptionRLORM(ORM):
    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        metas = kwargs.get("meta") or [{} for _ in completions]
        prompts = kwargs.get("prompts") or [None for _ in completions]
        return [
            score_ip_caption_detail(c, s, meta=m if isinstance(m, dict) else {}, prompt=p)["score"]
            for c, s, m, p in zip(completions, solution, metas, prompts)
        ]


class IPCaptionVerdictORM(ORM):
    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        metas = kwargs.get("meta") or [{} for _ in completions]
        return [
            score_ip_caption_detail(c, s, meta=m if isinstance(m, dict) else {})["verdict_score"]
            for c, s, m in zip(completions, solution, metas)
        ]


class IPCaptionFaithfulnessORM(ORM):
    """Returns verdict-gated caption faithfulness score."""

    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        metas = kwargs.get("meta") or [{} for _ in completions]
        out: list[float] = []
        for c, s, m in zip(completions, solution, metas):
            d = score_ip_caption_detail(c, s, meta=m if isinstance(m, dict) else {})
            out.append(round(d["verdict_gate"] * d["caption_score"], 4))
        return out


class IPCaptionReasoningThinkORM(ORM):
    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        metas = kwargs.get("meta") or [{} for _ in completions]
        out: list[float] = []
        for c, s, m in zip(completions, solution, metas):
            d = score_ip_caption_detail(c, s, meta=m if isinstance(m, dict) else {})
            out.append(round(0.65 * d["reasoning_score"] + 0.35 * d["think_len_score"], 4))
        return out


class IPCaptionJudgeOpenAIORM(ORM):
    """Hybrid ORM: hard Axis-1 verdict/entity + anti-hacking + OpenAI-compatible caption faithfulness judge."""

    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        base = os.environ.get("JUDGE_API_BASE", "").strip().rstrip("/")
        model = os.environ.get("JUDGE_MODEL", "").strip()
        metas = kwargs.get("meta") or [{} for _ in completions]
        if not base or not model:
            return IPCaptionRLORM()(completions, solution, **kwargs)

        api_key = os.environ.get("JUDGE_API_KEY", "EMPTY")
        max_workers = min(max(1, int(os.environ.get("JUDGE_MAX_WORKERS", "16"))), max(1, len(completions)))

        def _score_one(item: tuple[str, str, Any]) -> float:
            c, s, m = item
            meta_d = m if isinstance(m, dict) else {}
            d = score_ip_caption_detail(c, s, meta=meta_d)
            _, pred_ans, _, _ = _split_think_and_answer(c)
            _, gold_ans, _, _ = _split_think_and_answer(s)
            pred_cap = _parse_caption_payload(pred_ans)["caption"] or pred_ans
            gold_cap = _parse_caption_payload(gold_ans)["caption"] or gold_ans

            judge_cap = d["caption_score"]
            payload = {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Rate visual faithfulness and fine-grained detail alignment of the Prediction caption "
                            "against the Reference caption from 0.0 to 1.0 (penalize hallucinated details). "
                            "Output only a float.\n"
                            f"Reference: {gold_cap}\nPrediction: {pred_cap}"
                        ),
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 16,
            }
            try:
                req = urllib.request.Request(
                    f"{base}/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                txt = data["choices"][0]["message"]["content"].strip()
                judge_cap = max(0.0, min(1.0, float(re.findall(r"0?\.\d+|1\.0|0|1", txt)[0])))
            except Exception:
                pass

            penalties_sum = sum(d["penalties"].values())
            raw_score = (
                0.38 * d["verdict_score"]
                + d["verdict_gate"]
                * (
                    0.12 * d["instruction_score"]
                    + 0.24 * judge_cap
                    + 0.12 * d["reasoning_score"]
                    + 0.06 * d["think_len_score"]
                )
                + 0.08 * (1.0 if d["verdict_gate"] >= 0.999 else 0.0)
                + penalties_sum
            )
            return max(-1.0, min(1.0, round(raw_score, 4)))

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(_score_one, zip(completions, solution, metas)))


orms["ip_caption_rl"] = IPCaptionRLORM
orms["ip_caption_verdict"] = IPCaptionVerdictORM
orms["ip_caption_faithfulness"] = IPCaptionFaithfulnessORM
orms["ip_caption_reasoning_think"] = IPCaptionReasoningThinkORM
orms["ip_caption_judge_openai"] = IPCaptionJudgeOpenAIORM
