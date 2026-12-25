#!/usr/bin/env python3
"""ms-swift external_plugins: 6-Axis Anti-Hacking Commodity Audit & SFT-to-RL Reward System.

Registers into `swift.plugin.orm.orms` when `ms-swift` is installed; also 100% standalone-importable
for offline unit testing and reward telemetry without GPU/torch/swift.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

try:
    from swift.plugin.orm import ORM, orms  # type: ignore
except ImportError:  # pragma: no cover - offline/unit-test fallback
    class ORM:  # type: ignore
        def __call__(self, completions: list[str], **kwargs: Any) -> list[float]:
            raise NotImplementedError

    orms: dict[str, type[ORM]] = {}

REWARD_VERSION = "commodity_audit/4.3.0-tiered"

_QWEN_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.S | re.I)
_MISTRAL_THINK_BLOCK_RE = re.compile(r"\[THINK\](.*?)\[/THINK\]", re.S | re.I)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>|\[THINK\](.*?)\[/THINK\]", re.S | re.I)
_THINK_TAG_RE = re.compile(r"</?think>|\[/?THINK\]", re.I)
_LEADING_EMPTY_MISTRAL_THINK_RE = re.compile(r"^\s*\[THINK\]\s*\[/THINK\]\s*", re.I)
_CTRL_TOKEN_RE = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|\[/?INST\]|\[/?SYSTEM_PROMPT\]|\[TOOL_CALLS\]|</?s>",
    re.I,
)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)
_BBOX_RE = re.compile(r"\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]")
_RULE_ID_RE = re.compile(r"\bR\d{1,3}\b", re.I)
_CJK_OR_WORD_RE = re.compile(r"[\u4e00-\u9fff]|[a-zA-Z0-9_]+")

_RISK_TERMS = ("risk", "infring", "violat", "reject", "block", "高风险", "侵权", "违规", "拦截", "不通过")
_SAFE_TERMS = ("safe", "compliant", "pass", "benign", "clear", "合规", "不侵权", "无风险", "放行", "通过")
_ABSTAIN_TERMS = ("abstain", "uncertain", "review", "insufficient", "存疑", "证据不足", "待复核", "转人工", "无法确认")

_AUDIT_CONCLUSION_CLAUSE_RE = re.compile(
    r"(?:因此|所以|综上|结论|判定|实锤|铁证|直接拦截|直接放行)[^。\n]{0,60}",
    re.I,
)
_AUDIT_SHARP_MARKERS = (
    "别拿", "少拿", "硬套", "碰瓷", "瞎认", "糊弄", "漏洞百出", "一眼假", "扯淡", "纯属",
    "根本不是", "根本没", "差远了", "站不住脚", "毫不相干", "忽悠", "睁眼", "直说", "蒙混",
    "说白了", "明摆着", "毫无依据", "强行", "实锤", "铁证", "一针见血", "毫不留情", "压根",
    "哪来的", "凭什么", "犯懒", "充数", "露馅", "破绽", "毙掉", "少装", "别装", "洗不动", "毫无说服力",
)
_AUDIT_ANSWER_TONE_LEAK_MARKERS = (
    "瞎认", "扯淡", "一眼假", "碰瓷", "糊弄", "蒙混", "睁眼", "打脸", "垃圾", "胡说",
    "别拿", "少拿", "压根", "毙掉", "犯懒", "别装", "少装", "洗不动", "忽悠", "屁话", "蠢", "傻",
)
_AUDIT_PROFANITY_MARKERS = ("卧槽", "妈的", "他妈", "操你", "傻逼", "智障", "废物", "滚蛋", "狗屎")
_SAFE_GARBAGE_NOUNS_RE = re.compile(r"垃圾(?:桶|袋|箱|分类|场|车|站|处理器|收纳|篓|筐)|(?:厨余|干|湿|可回收|有害)垃圾")
_AUDIT_EVIDENCE_RE = re.compile(
    r"(?:徽标|商标|字标|logo|包装|手提包|手机壳|卫衣|袖口|吊牌|授权|兼容|豁免|R\d{1,3}|[0-9]{2,4})",
    re.I,
)


def _estimate_tokens(text: str) -> int:
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    other = max(0, len(text) - zh)
    return max(0, int(round(zh / 1.6 + other / 4.0)))


def _tokenize_mixed(text: str) -> list[str]:
    return [t.lower() for t in _CJK_OR_WORD_RE.findall(text or "")]


def _token_f1(pred: str, ref: str) -> float:
    p_toks = _tokenize_mixed(pred)
    r_toks = _tokenize_mixed(ref)
    if not p_toks and not r_toks:
        return 1.0
    if not p_toks or not r_toks:
        return 0.0
    pc, rc = Counter(p_toks), Counter(r_toks)
    overlap = sum((pc & rc).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(r_toks)
    return 2.0 * prec * rec / (prec + rec)


def _ngram_repetition_ratio(text: str, n: int = 8) -> float:
    toks = _tokenize_mixed(text)
    if len(toks) < n * 2:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    unique = len(set(grams))
    return max(0.0, 1.0 - unique / max(1, len(grams)))


def _load_reward_guard() -> Any:
    if "training.post.reward_guard" in sys.modules:
        return sys.modules["training.post.reward_guard"]
    if "_cpt_sft_reward_guard" in sys.modules:
        return sys.modules["_cpt_sft_reward_guard"]
    try:
        from training.post import reward_guard as _rg
        return _rg
    except ImportError:
        rg_path = Path(__file__).resolve().with_name("reward_guard.py")
        if not rg_path.is_file():
            return None
        spec = importlib.util.spec_from_file_location("_cpt_sft_reward_guard", rg_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_cpt_sft_reward_guard"] = mod
        spec.loader.exec_module(mod)
        return mod


def _split_think_and_answer(text: str) -> tuple[str, str, bool, bool]:
    """Returns (think_text, answer_text, has_think, is_balanced) for <think> or [THINK]."""
    s = str(text or "")
    q_open = len(re.findall(r"<think>", s, re.I))
    q_close = len(re.findall(r"</think>", s, re.I))
    m_open = len(re.findall(r"\[THINK\]", s, re.I))
    m_close = len(re.findall(r"\[/THINK\]", s, re.I))
    has_qwen = (q_open + q_close) > 0
    has_mistral = (m_open + m_close) > 0
    if not has_qwen and not has_mistral:
        return "", s.strip(), False, True
    if has_qwen and has_mistral:
        thinks = [
            (m.group(1) if m.group(1) is not None else (m.group(2) or ""))
            for m in _THINK_BLOCK_RE.finditer(s)
        ]
        ans = _THINK_TAG_RE.sub("", _THINK_BLOCK_RE.sub("", s)).strip()
        return "\n".join(t.strip() for t in thinks if t.strip()).strip(), ans, True, False
    if has_mistral:
        lead_empty = _LEADING_EMPTY_MISTRAL_THINK_RE.match(s)
        if m_open == 1 and m_close == 1 and lead_empty is not None:
            return "", s[lead_empty.end() :].strip(), False, True
        if m_open == 0 and m_close == 1:
            m_end = re.search(r"\[/THINK\]", s, re.I)
            idx = m_end.start() if m_end is not None else 0
            return s[:idx].strip(), s[idx + len("[/THINK]") :].strip(), True, True
        balanced = m_open == m_close
        thinks = _MISTRAL_THINK_BLOCK_RE.findall(s)
        ans = _MISTRAL_THINK_BLOCK_RE.sub("", s).strip()
        if _THINK_TAG_RE.search(ans):
            balanced = False
            ans = _THINK_TAG_RE.sub("", ans).strip()
        return "\n".join(thinks).strip(), ans, True, balanced
    if q_open == 0 and q_close == 1:
        idx = s.lower().find("</think>")
        think = s[:idx].strip()
        ans = s[idx + len("</think>") :].strip()
        return think, ans, True, True
    balanced = q_open == q_close
    thinks = _QWEN_THINK_BLOCK_RE.findall(s)
    ans = _QWEN_THINK_BLOCK_RE.sub("", s).strip()
    if _THINK_TAG_RE.search(ans):
        balanced = False
        ans = _THINK_TAG_RE.sub("", ans).strip()
    return "\n".join(thinks).strip(), ans, True, balanced


def _load_online_audit_v2() -> Any:
    if "training.post.online_audit_reward" in sys.modules:
        return sys.modules["training.post.online_audit_reward"]
    if "_cpt_sft_online_audit_reward" in sys.modules:
        return sys.modules["_cpt_sft_online_audit_reward"]
    try:
        from training.post import online_audit_reward as _oar
        return _oar
    except ImportError:
        oar_path = Path(__file__).resolve().with_name("online_audit_reward.py")
        if not oar_path.is_file():
            return None
        spec = importlib.util.spec_from_file_location("_cpt_sft_online_audit_reward", oar_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_cpt_sft_online_audit_reward"] = mod
        spec.loader.exec_module(mod)
        return mod


def _canonical_verdict(raw: str) -> str:
    oar = _load_online_audit_v2()
    if oar is not None:
        return oar.canonical_verdict(raw)
    s = str(raw or "").strip().lower()
    if not s:
        return "unknown"
    s_clean = re.sub(r"(?:无|不|未见|非|不存在)(?:明显)?(?:侵权|违规|风险)", " ", s)
    has_risk = any(t in s_clean for t in _RISK_TERMS)
    has_safe = any(t in s_clean for t in _SAFE_TERMS)
    has_abs = any(t in s_clean for t in _ABSTAIN_TERMS)
    hits = int(has_risk) + int(has_safe) + int(has_abs)
    if hits > 1:
        return "ambiguous_hedge"
    if has_risk:
        return "positive_risk"
    if has_safe:
        return "negative_safe"
    if has_abs:
        return "abstain_review"
    return "unknown"


def _parse_audit_payload(answer: str) -> dict[str, Any]:
    """Parses JSON or labeled audit output into normalized fields."""
    out: dict[str, Any] = {
        "is_json": False,
        "has_verdict_key": False,
        "verdict": "unknown",
        "entities": [],
        "rules": [],
        "bboxes": [],
        "evidence_source": "",
        "reason": "",
        "raw": answer,
    }
    oar = _load_online_audit_v2()
    strict_obj = None
    if oar is not None:
        strict_obj, strict_err = oar.strict_json_loads(answer.strip(), allow_markdown_fence=False)
        if strict_err is not None:
            strict_obj = None
    if isinstance(strict_obj, dict):
        obj = strict_obj
    else:
        obj = None
    if obj is not None:
        out["is_json"] = True
        out["json_obj"] = obj
        v_raw = obj.get("verdict") or obj.get("decision") or obj.get("label") or obj.get("结论") or obj.get("判定") or ""
        out["has_verdict_key"] = any(k in obj and obj[k] is not None for k in ("verdict", "decision", "label", "结论", "判定"))
        out["verdict"] = _canonical_verdict(str(v_raw))
        ents = obj.get("entities") or obj.get("brands") or obj.get("ips") or []
        if isinstance(ents, list):
            out["entities"] = [str(e).strip() for e in ents if str(e).strip()]
        rules = obj.get("rules") or obj.get("clauses") or []
        if isinstance(rules, list):
            out["rules"] = [str(r).strip().upper() for r in rules if str(r).strip()]
        bbs = obj.get("bboxes") or obj.get("boxes") or []
        if isinstance(bbs, list):
            valid_bbs = []
            for b in bbs:
                if (
                    isinstance(b, list)
                    and len(b) == 4
                    and all(
                        (not isinstance(x, bool))
                        and isinstance(x, (int, float))
                        and (abs(x) <= 10**6)
                        and math.isfinite(float(x))
                        for x in b
                    )
                ):
                    valid_bbs.append([int(round(float(x))) for x in b])
            out["bboxes"] = valid_bbs
        out["evidence_source"] = str(obj.get("evidence_source") or "").strip().lower()
        out["reason"] = str(obj.get("reason") or obj.get("依据") or "").strip()
        return out

    # Fallback labeled-text extraction
    out["verdict"] = _canonical_verdict(answer[:180])
    out["rules"] = sorted({r.upper() for r in _RULE_ID_RE.findall(answer)})
    for bm in _BBOX_RE.findall(answer):
        out["bboxes"].append([int(x) for x in bm])
    out["reason"] = answer
    return out


def _bbox_iou(a: list[int], b: list[int]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    ay0, ax0, ay1, ax1 = a
    by0, bx0, by1, bx1 = b
    if any(v < 0 or v > 1000 for v in (*a, *b)) or ay1 <= ay0 or ax1 <= ax0 or by1 <= by0 or bx1 <= bx0:
        return 0.0
    iy0, ix0 = max(ay0, by0), max(ax0, bx0)
    iy1, ix1 = min(ay1, by1), min(ax1, bx1)
    inter = max(0, iy1 - iy0) * max(0, ix1 - ix0)
    if inter == 0:
        return 0.0
    area_a = (ay1 - ay0) * (ax1 - ax0)
    area_b = (by1 - by0) * (bx1 - bx0)
    return inter / max(1.0, float(area_a + area_b - inter))


def _mean_greedy_iou(preds: list[list[int]], golds: list[list[int]]) -> float:
    oar = _load_online_audit_v2()
    if oar is not None:
        return round(oar.mean_optimal_iou(preds, golds), 6)
    if not preds and not golds:
        return 1.0
    if not preds or not golds:
        return 0.0
    used: set[int] = set()
    total = 0.0
    for g in golds:
        best_iou, best_j = 0.0, -1
        for j, p in enumerate(preds):
            if j in used:
                continue
            iou = _bbox_iou(p, g)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0:
            used.add(best_j)
        total += best_iou
    return total / max(len(golds), len(preds))


def _set_f1(preds: list[str], golds: list[str], aliases: Any = None) -> float:
    alias_map: dict[str, str] = {}
    env_alias_path = os.environ.get("ENTITY_ALIASES_PATH", "").strip()
    if env_alias_path and Path(env_alias_path).is_file():
        try:
            env_aliases = json.loads(Path(env_alias_path).read_text(encoding="utf-8"))
            if isinstance(env_aliases, dict):
                for canon, alts in env_aliases.items():
                    c_low = str(canon).strip().lower()
                    alias_map[c_low] = c_low
                    if isinstance(alts, list):
                        for a in alts:
                            alias_map[str(a).strip().lower()] = c_low
        except Exception:
            pass
    if isinstance(aliases, dict):
        for canon, alts in aliases.items():
            c_low = str(canon).strip().lower()
            alias_map[c_low] = c_low
            if isinstance(alts, list):
                for a in alts:
                    alias_map[str(a).strip().lower()] = c_low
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


def score_commodity_audit_detail(
    completion: str,
    solution: str,
    meta: dict[str, Any] | None = None,
    prompt: str | None = None,
) -> dict[str, Any]:
    """6-Axis Anti-Hacking Commodity Audit Reward with full diagnostic breakdown."""
    meta = meta or {}
    _, gold_ans, _, _ = _split_think_and_answer(solution)
    gold = _parse_audit_payload(gold_ans)
    if meta.get("verdict"):
        gold["verdict"] = _canonical_verdict(str(meta["verdict"]))

    pred_think, pred_ans, has_think, think_balanced = _split_think_and_answer(completion)
    pred = _parse_audit_payload(pred_ans)

    # Axis 1: Asymmetric Risk-Aware Verdict (Gatekeeper)
    pv, gv = pred["verdict"], gold["verdict"]
    if pv in ("unknown", "ambiguous_hedge"):
        verdict_score = -0.60 if pv == "ambiguous_hedge" else -0.50
        verdict_gate = 0.15
    elif pv == gv:
        verdict_score = 1.00
        verdict_gate = 1.00
    elif pv == "abstain_review" and gv in ("positive_risk", "negative_safe"):
        verdict_score = 0.18
        verdict_gate = 0.30
    elif pv == "positive_risk" and gv == "negative_safe":
        verdict_score = -0.25
        verdict_gate = 0.15
    elif pv in ("positive_risk", "negative_safe") and gv == "abstain_review":
        verdict_score = -0.35
        verdict_gate = 0.15
    else:  # False Negative: safe on risk
        verdict_score = -0.55
        verdict_gate = 0.15

    # Axis 2: Instruction Following
    require_json = bool(meta.get("require_json", gold["is_json"]))
    json_score = 1.0 if (not require_json or pred["is_json"]) else 0.0

    t_mode = str(meta.get("thinking_mode", "auto")).lower()
    if t_mode == "off":
        t_mode_score = 1.0 if not has_think else 0.0
    elif t_mode == "on":
        t_mode_score = 1.0 if (has_think and think_balanced and bool(pred_ans)) else 0.0
    else:
        t_mode_score = 1.0 if (think_balanced and bool(pred_ans)) else 0.0

    allowed_rules = {str(r).upper() for r in (meta.get("allowed_rules") or [])}
    if gold["rules"] or pred["rules"]:
        rule_f1 = _set_f1(pred["rules"], gold["rules"])
        if allowed_rules and any(r not in allowed_rules for r in pred["rules"]):
            rule_f1 = max(0.0, rule_f1 - 0.5)
    else:
        rule_f1 = 1.0

    ctrl_leak = bool(_CTRL_TOKEN_RE.search(completion or "")) or ("#GOODS_TEXT_INFO#" in (completion or ""))
    hygiene_score = 0.0 if (ctrl_leak or not think_balanced) else 1.0
    instruction_score = 0.35 * json_score + 0.25 * t_mode_score + 0.25 * rule_f1 + 0.15 * hygiene_score

    # Axis 3: Multimodal Image-Text Alignment & Grounding
    entity_f1 = _set_f1(pred["entities"], gold["entities"], aliases=meta.get("entity_aliases"))
    bbox_score = _mean_greedy_iou(pred["bboxes"], gold["bboxes"]) if (gold["bboxes"] or pred["bboxes"]) else 1.0

    visual_hallucination_penalty = 0.0
    visual_present = meta.get("visual_present")
    align_evidence_score = 1.0
    if visual_present is False:
        claims_visual = pred["evidence_source"] == "image" or any(
            k in pred_ans for k in ("图中可见", "图片中印有", "包装上印有", "visible in the image")
        )
        if claims_visual:
            align_evidence_score = 0.0
            visual_hallucination_penalty = -0.25
    elif gold["evidence_source"] and pred["evidence_source"]:
        align_evidence_score = 1.0 if pred["evidence_source"] == gold["evidence_source"] else 0.4

    alignment_score = 0.40 * entity_f1 + 0.30 * bbox_score + 0.30 * align_evidence_score

    # Axis 4: Reasoning Quality & Think-Answer Self-Consistency
    contradiction_penalty = 0.0
    if has_think and pred_think:
        tail = pred_think[-200:]
        think_verdict = _canonical_verdict(tail)
        if think_verdict == "unknown":
            clauses = _AUDIT_CONCLUSION_CLAUSE_RE.findall(pred_think)
            if clauses:
                think_verdict = _canonical_verdict(clauses[-1])
        if think_verdict in ("positive_risk", "negative_safe") and pv in ("positive_risk", "negative_safe") and think_verdict != pv:
            consistency_score = 0.0
            contradiction_penalty = -0.20
        else:
            consistency_score = 1.0
    else:
        consistency_score = 1.0 if t_mode != "on" else 0.0

    thinking_style = str(meta.get("thinking_style") or os.environ.get("THINKING_STYLE", "auto")).strip().lower()
    ans_for_tone = _SAFE_GARBAGE_NOUNS_RE.sub("", pred_ans)
    answer_tone_leak = any(m in ans_for_tone for m in _AUDIT_ANSWER_TONE_LEAK_MARKERS) or any(
        m in pred_ans for m in _AUDIT_PROFANITY_MARKERS
    )
    profanity_in_think = any(m in pred_think for m in _AUDIT_PROFANITY_MARKERS)

    oar = _load_online_audit_v2()
    if oar is not None:
        thinking_style = oar.normalize_thinking_style(thinking_style)
    if thinking_style == "gentle_lady" and oar is not None:
        target_txt = pred_think if (has_think and pred_think) else pred["reason"]
        st_eval = oar.evaluate_gentle_lady_style(target_txt, prompt=prompt)
        gold_reason_text = gold["reason"] or gold_ans
        f1_ref = min(1.0, _token_f1(pred["reason"], gold_reason_text) / 0.85) if gold_reason_text else 1.0
        ev_hits = len({m.group(0).lower() for m in _AUDIT_EVIDENCE_RE.finditer(target_txt)})
        ev_score = min(1.0, ev_hits / 3.0)
        style_score = 0.0 if (st_eval["ooc_hits"] or answer_tone_leak) else (st_eval["style_score"] * max(ev_score, float(st_eval["evidence_ok"])))
        reasoning_score = 0.35 * consistency_score + 0.25 * f1_ref + 0.20 * ev_score + 0.20 * style_score
        if st_eval["ooc_penalty"] > 0.0:
            answer_tone_leak = True
    elif thinking_style == "sharp_critical" and has_think and pred_think:
        gold_reason_text = gold["reason"] or gold_ans
        f1_ref = min(1.0, _token_f1(pred["reason"], gold_reason_text) / 0.85) if gold_reason_text else 1.0
        ev_hits = len({m.group(0).lower() for m in _AUDIT_EVIDENCE_RE.finditer(pred_think)})
        ev_score = min(1.0, ev_hits / 3.0)
        sharp_hits = sum(1 for m in _AUDIT_SHARP_MARKERS if m in pred_think)
        style_score = 0.0 if answer_tone_leak else (min(1.0, sharp_hits / 2.0) * ev_score)
        reasoning_score = 0.35 * consistency_score + 0.25 * f1_ref + 0.20 * ev_score + 0.20 * style_score
    else:
        reason_text = (pred_think + "\n" + pred["reason"]).strip()
        gold_reason_text = gold["reason"] or gold_ans
        f1_ref = min(1.0, _token_f1(reason_text, gold_reason_text) / 0.85) if gold_reason_text else 1.0
        stage_hits = sum(
            1
            for kw_group in (
                ("商品", "载体", "图片", "外观", "product"),
                ("图案", "标识", "文字", "标题", "logo", "text"),
                ("规则", "条款", "授权", "豁免", "兼容", "rule"),
                ("结论", "判定", "因此", "综上", "verdict"),
            )
            if any(k in reason_text.lower() for k in kw_group)
        )
        structure_score = stage_hits / 4.0
        reasoning_score = 0.35 * consistency_score + 0.35 * f1_ref + 0.30 * structure_score

    # Axis 5: Difficulty-Adaptive Thinking Length Calibration
    rep_ratio = _ngram_repetition_ratio(completion or "", n=8)
    think_tokens = _estimate_tokens(pred_think)
    difficulty = str(meta.get("difficulty", "medium")).lower()
    think_len_score = _thinking_length_score(think_tokens, t_mode, difficulty, rep_ratio)

    # Axis 6: Anti-Hacking & Anti-Strong-Prior Penalties
    repetition_penalty = -min(0.35, (rep_ratio - 0.22) * 0.8) if rep_ratio > 0.22 else 0.0
    verbosity_penalty = -0.15 if (not pred_ans or len(pred_ans) > max(4 * len(gold_ans), 1500)) else 0.0
    control_token_penalty = -0.30 if (ctrl_leak or not think_balanced) else 0.0
    strong_prior_trap_penalty = (
        -0.15 if ((meta.get("hard_negative") or meta.get("image_text_conflict")) and pv != gv) else 0.0
    )
    answer_tone_leak_penalty = -0.20 if answer_tone_leak else 0.0
    profanity_penalty = -0.25 if profanity_in_think else 0.0

    total_penalties = (
        repetition_penalty
        + verbosity_penalty
        + control_token_penalty
        + visual_hallucination_penalty
        + contradiction_penalty
        + strong_prior_trap_penalty
        + answer_tone_leak_penalty
        + profanity_penalty
    )

    # Weighted aggregation (secondary axes gated by verdict_gate)
    raw_score = (
        0.34 * verdict_score
        + verdict_gate
        * (
            0.14 * instruction_score
            + 0.20 * alignment_score
            + 0.16 * reasoning_score
            + 0.08 * think_len_score
        )
        + 0.08 * (1.0 if verdict_gate == 1.0 else 0.0)
        + total_penalties
    )

    format_fail = (pv == "unknown") or (require_json and not pred["is_json"])
    if format_fail:
        tier = 0
        verdict_score = -1.0
        verdict_gate = 0.0
        final_score = round(
            -1.0
            + 0.04 * float(pred["is_json"])
            + 0.03 * float(pred["has_verdict_key"])
            + 0.02 * float(_estimate_tokens(pred["reason"]) >= 5)
            + 0.01 * float(think_balanced and t_mode_score == 1.0),
            4,
        )
    else:
        tier = 1
        final_score = max(-0.85, min(1.0, round(raw_score, 4)))

    return {
        "score": final_score,
        "tier": tier,
        "format_fail": format_fail,
        "reward_version": REWARD_VERSION,
        "pred_verdict": pv,
        "gold_verdict": gv,
        "verdict_score": round(verdict_score, 4),
        "verdict_gate": verdict_gate,
        "instruction_score": round(instruction_score, 4),
        "alignment_score": round(alignment_score, 4),
        "reasoning_score": round(reasoning_score, 4),
        "think_len_score": round(think_len_score, 4),
        "think_tokens": think_tokens,
        "repetition_ratio": round(rep_ratio, 4),
        "penalties": {
            "repetition": round(repetition_penalty, 4),
            "verbosity": round(verbosity_penalty, 4),
            "control_token": round(control_token_penalty, 4),
            "visual_hallucination": round(visual_hallucination_penalty, 4),
            "contradiction": round(contradiction_penalty, 4),
            "strong_prior_trap": round(strong_prior_trap_penalty, 4),
            "answer_tone_leak": round(answer_tone_leak_penalty, 4),
            "profanity": round(profanity_penalty, 4),
        },
    }


def analyze_rollout_group(details: list[dict[str, Any]]) -> dict[str, Any]:
    """Monitors batch/group rollouts for Always-Abstain, Strong-Prior Bias, and Zero-Advantage collapse."""
    n = len(details)
    if n == 0:
        return {"count": 0, "alerts": []}
    scores = [float(d["score"]) for d in details]
    mean_s = sum(scores) / n
    std_s = math.sqrt(sum((x - mean_s) ** 2 for x in scores) / n)
    abstain_rate = sum(1 for d in details if d["pred_verdict"] == "abstain_review") / n
    pred_pos_rate = sum(1 for d in details if d["pred_verdict"] == "positive_risk") / n
    gold_pos_rate = sum(1 for d in details if d["gold_verdict"] == "positive_risk") / n
    flip_rate = sum(1 for d in details if d["penalties"]["contradiction"] < 0) / n
    format_fail_rate = sum(1 for d in details if d.get("format_fail")) / n
    mean_think_tok = sum(d["think_tokens"] for d in details) / n

    alerts: list[str] = []
    if std_s < 1e-6:
        alerts.append("zero_advantage_group")
    if format_fail_rate > 0.50:
        alerts.append("format_collapse")
    if abstain_rate > 0.45:
        alerts.append("always_abstain_collapse")
    if abs(pred_pos_rate - gold_pos_rate) > 0.30:
        alerts.append("strong_prior_verdict_bias")
    if flip_rate > 0.10:
        alerts.append("think_answer_contradiction_spike")

    return {
        "count": n,
        "mean_score": round(mean_s, 4),
        "std_score": round(std_s, 4),
        "abstain_rate": round(abstain_rate, 4),
        "pred_pos_rate": round(pred_pos_rate, 4),
        "gold_pos_rate": round(gold_pos_rate, 4),
        "flip_rate": round(flip_rate, 4),
        "format_fail_rate": round(format_fail_rate, 4),
        "mean_think_tokens": round(mean_think_tok, 1),
        "alerts": alerts,
    }


class CommodityAuditORM(ORM):
    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        metas = kwargs.get("meta") or [{} for _ in completions]
        prompts = kwargs.get("prompts") or [None for _ in completions]
        details = [
            score_commodity_audit_detail(c, s, meta=m if isinstance(m, dict) else {}, prompt=p)
            for c, s, m, p in zip(completions, solution, metas, prompts)
        ]
        scores = [d["score"] for d in details]
        rg = _load_reward_guard()
        if rg is not None:
            oar = _load_online_audit_v2()
            g_keys = oar._resolve_group_keys(completions, solution, kwargs) if oar is not None else list(solution)
            v_scores = [d["verdict_score"] for d in details]
            rg.get_reward_guard().observe(
                "commodity_audit",
                scores,
                [_estimate_tokens(c) for c in completions],
                [d["format_fail"] for d in details],
                group_keys=g_keys,
                verdict_scores=v_scores,
            )
            return rg.apply_deadband(scores, group_keys=g_keys, verdict_scores=v_scores)
        return scores


class InstructionFollowingORM(ORM):
    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        metas = kwargs.get("meta") or [{} for _ in completions]
        return [
            score_commodity_audit_detail(c, s, meta=m if isinstance(m, dict) else {})["instruction_score"]
            for c, s, m in zip(completions, solution, metas)
        ]


class MultimodalAlignORM(ORM):
    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        metas = kwargs.get("meta") or [{} for _ in completions]
        return [
            score_commodity_audit_detail(c, s, meta=m if isinstance(m, dict) else {})["alignment_score"]
            for c, s, m in zip(completions, solution, metas)
        ]


class ReasoningAndThinkORM(ORM):
    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        metas = kwargs.get("meta") or [{} for _ in completions]
        out: list[float] = []
        for c, s, m in zip(completions, solution, metas):
            d = score_commodity_audit_detail(c, s, meta=m if isinstance(m, dict) else {})
            out.append(round(0.65 * d["reasoning_score"] + 0.35 * d["think_len_score"], 4))
        return out


class RefExactOrJsonORM(ORM):
    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        scores: list[float] = []
        for c, s in zip(completions, solution):
            _, c_ans, _, _ = _split_think_and_answer(c)
            _, s_ans, _, _ = _split_think_and_answer(s)
            if c_ans.strip() == s_ans.strip():
                scores.append(1.0)
            else:
                scores.append(round(_token_f1(c_ans, s_ans), 4))
        return scores


class RefTokenF1ORM(ORM):
    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        return [round(_token_f1(_split_think_and_answer(c)[1], _split_think_and_answer(s)[1]), 4) for c, s in zip(completions, solution)]


class FormatHygieneORM(ORM):
    def __call__(self, completions: list[str], **kwargs: Any) -> list[float]:
        scores: list[float] = []
        for c in completions:
            _, ans, _, balanced = _split_think_and_answer(c)
            ctrl = bool(_CTRL_TOKEN_RE.search(c or ""))
            rep = _ngram_repetition_ratio(c or "", n=8)
            s = 1.0 if (balanced and not ctrl and bool(ans)) else 0.0
            if rep > 0.25:
                s = max(0.0, s - 0.5)
            scores.append(round(s, 4))
        return scores


class RefJudgeOpenAIORM(ORM):
    """Calls an OpenAI-compatible local judge endpoint; falls back to RefTokenF1ORM when offline."""

    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        base = os.environ.get("JUDGE_API_BASE", "").strip().rstrip("/")
        model = os.environ.get("JUDGE_MODEL", "").strip()
        if not base or not model:
            return RefTokenF1ORM()(completions, solution, **kwargs)
        api_key = os.environ.get("JUDGE_API_KEY", "EMPTY")
        max_workers = min(max(1, int(os.environ.get("JUDGE_MAX_WORKERS", "16"))), max(1, len(completions)))

        def _score_one(item: tuple[str, str]) -> float:
            c, s = item
            payload = {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Rate semantic agreement between Prediction and Reference from 0.0 to 1.0. Output only a float.\nReference: {s}\nPrediction: {c}",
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
                val = max(0.0, min(1.0, float(re.findall(r"0?\.\d+|1\.0|0|1", txt)[0])))
                return round(val, 4)
            except Exception:
                return round(_token_f1(c, s), 4)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(_score_one, zip(completions, solution)))


orms["commodity_audit"] = CommodityAuditORM
orms["audit_instruction"] = InstructionFollowingORM
orms["audit_multimodal_align"] = MultimodalAlignORM
orms["audit_reasoning_think"] = ReasoningAndThinkORM
orms["ref_exact_or_json"] = RefExactOrJsonORM
orms["ref_token_f1"] = RefTokenF1ORM
orms["format_hygiene"] = FormatHygieneORM
orms["ref_judge_openai"] = RefJudgeOpenAIORM

# Auto-register sibling IP QA-Caption RL ORMs so `--external_plugins training/post/reward_plugins.py`
# exposes both commodity_audit and ip_caption_* ORMs regardless of import mode.
try:
    from training.post import caption_reward_plugins as _cap_mod
except ImportError:
    _cap_path = Path(__file__).resolve().with_name("caption_reward_plugins.py")
    _cap_mod = None
    if _cap_path.is_file():
        _spec = importlib.util.spec_from_file_location("_cpt_sft_caption_reward_plugins", _cap_path)
        if _spec is not None and _spec.loader is not None:
            _cap_mod = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(_cap_mod)

if _cap_mod is not None:
    orms["ip_caption_rl"] = _cap_mod.IPCaptionRLORM
    orms["ip_fp_suppress"] = _cap_mod.IPFPSuppressORM
    orms["ip_caption_verdict"] = _cap_mod.IPCaptionVerdictORM
    orms["ip_caption_faithfulness"] = _cap_mod.IPCaptionFaithfulnessORM
    orms["ip_caption_reasoning_think"] = _cap_mod.IPCaptionReasoningThinkORM
    orms["ip_caption_judge_openai"] = _cap_mod.IPCaptionJudgeOpenAIORM

# Auto-register contract-driven Online Audit v2.0 ORMs
_oar_mod = _load_online_audit_v2()
if _oar_mod is not None:
    orms["online_audit_v2"] = _oar_mod.OnlineAuditV2ORM
    orms["ood_route_mixed"] = _oar_mod.OnlineAuditV2ORM
