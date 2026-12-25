#!/usr/bin/env python3
"""Contract-driven Online Audit RL Reward Engine v2.0 (pure Python stdlib).

Implements:
- Strict multi-format protocol parsing (json / kv_lines / list / plain_label / phrase)
- Declarative contract & 4-state supervision (confirmed / not_applicable / insufficient_evidence / unlabeled)
- Typed field scoring (bool / enum / verdict / ordinal / number+unit / set / ordered_list / object_list / evidence_list / text)
- Exact Hungarian maximum-weight bipartite matching (order-invariant for bboxes & object lists)
- Kleene 3-valued rule logic & priority DAG cycle detection + conflict override verification
- Single/multi-image visual-text alignment (coverage, invented IDs, cross-image binding, negation-safe observation)
- Thinking process quality analyzer (separate think/answer, fact-aware repetition, budget-only length, drift, self-correction)
- Tiered aggregation with zero double-counting, asymmetric critical costs, severe-pathology penalty, and substantive-score export
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from swift.plugin.orm import ORM, orms  # type: ignore
except ImportError:  # pragma: no cover - offline/unit-test fallback
    class ORM:  # type: ignore
        def __call__(self, completions: list[str], **kwargs: Any) -> list[float]:
            raise NotImplementedError

    orms: dict[str, type[ORM]] = {}

REWARD_VERSION = "online_audit/2.0.0-contract"

# ---------------------------------------------------------------------------
# Compiled Patterns
# ---------------------------------------------------------------------------

_QWEN_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.S | re.I)
_MISTRAL_THINK_BLOCK_RE = re.compile(r"\[THINK\](.*?)\[/THINK\]", re.S | re.I)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>|\[THINK\](.*?)\[/THINK\]", re.S | re.I)
_THINK_TAG_RE = re.compile(r"</?think>|\[/?THINK\]", re.I)
_LEADING_EMPTY_MISTRAL_THINK_RE = re.compile(r"^\s*\[THINK\]\s*\[/THINK\]\s*", re.I)
_CTRL_TOKEN_RE = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|#GOODS_TEXT_INFO#"
    r"|\[/?INST\]|\[/?SYSTEM_PROMPT\]|\[TOOL_CALLS\]|</?s>",
    re.I,
)
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.S | re.I)
_CJK_OR_WORD_RE = re.compile(r"[\u4e00-\u9fff]|[a-zA-Z0-9_]+")
_RULE_ID_RE = re.compile(r"(?<![A-Za-z0-9_])(R\d{1,3})(?![A-Za-z0-9_])", re.I)
_PRIORITY_CLAIM_RE = re.compile(
    r"(?<![A-Za-z0-9_])(R\d{1,3})(?![A-Za-z0-9_])\s*"
    r"(?:严格)?(?:优先于|高于|覆盖|大于|>)\s*"
    r"(?<![A-Za-z0-9_])(R\d{1,3})(?![A-Za-z0-9_])",
    re.I,
)
_PRIORITY_INDIRECT_1_RE = re.compile(
    r"(?:忽略|跳过|排除)\s*(?<![A-Za-z0-9_])(R\d{1,3})(?![A-Za-z0-9_]).{0,6}(?:按|执行|用)\s*(?<![A-Za-z0-9_])(R\d{1,3})(?![A-Za-z0-9_])",
    re.I,
)
_PRIORITY_INDIRECT_2_RE = re.compile(
    r"(?<![A-Za-z0-9_])(R\d{1,3})(?![A-Za-z0-9_])\s*让位于\s*(?<![A-Za-z0-9_])(R\d{1,3})(?![A-Za-z0-9_])",
    re.I,
)
_PRIORITY_INDIRECT_3_RE = re.compile(
    r"以\s*(?<![A-Za-z0-9_])(R\d{1,3})(?![A-Za-z0-9_])\s*为准.{0,8}(?:排除|忽略|覆盖)\s*(?<![A-Za-z0-9_])(R\d{1,3})(?![A-Za-z0-9_])",
    re.I,
)
_PRIORITY_EXEC_RE = re.compile(
    r"(?:所以|因此|故|最终)?(?:按|依据|执行|采用)\s*(?<![A-Za-z0-9_])(R\d{1,3})(?![A-Za-z0-9_])\s*(?:执行|处置|拦截|放行|判定|为准)",
    re.I,
)
_NEG_PREFIX_RE = re.compile(r"(?:并非|不是|而非|并不是|不)\s*$")
_PRIORITY_PROMPT_RE = _PRIORITY_CLAIM_RE

_CHINESE_NUM_MAP = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

# Image citation patterns (supports Chinese numerals & preserves out-of-range IDs like 图0 / 图100!)
_IMG_LIST_RE = re.compile(r"图\s*(\d+(?:\s*[、,，/和及]\s*\d+)+)")
_IMG_RANGE_RE = re.compile(r"图\s*(\d+|[一二三四五六七八九十])\s*[-–~至到]\s*(?:图\s*)?(\d+|[一二三四五六七八九十])")
_IMG_SINGLE_RE = re.compile(r"(?:第\s*(\d+|[零一二两三四五六七八九十])\s*张图|图\s*(\d+|[零一二两三四五六七八九十])|(?<![a-zA-Z])(?:image|img)\s*#?\s*(\d+))", re.I)

# Off-topic drift lexical probes (deterministic layer; only active when terms are NOT in prompt)
_DRIFT_LEXICON = (
    "气温", "天气", "下雨", "下雪", "晴天", "阴天", "摄氏度", "台风",
    "股票", "基金", "比特币", "大盘", "涨停",
    "菜谱", "红烧肉", "烹饪", "煮沸",
    "星座", "运势", "塔罗", "八字",
    "足球", "篮球", "nba", "世界杯", "进球",
    "高考", "微积分", "线性代数", "薛定谔",
    "python", "javascript", "leetcode", "二分查找", "红黑树", "排序算法",
    "演唱会", "吉他谱", "和弦", "流行歌曲", "周杰伦",
    "攻略", "民宿", "机票", "酒店预订", "景点门票", "旅游行程",
    "咖啡馆", "奶茶", "外卖好评", "减肥食谱",
    "weather", "temperature", "stock market", "recipe", "horoscope",
)

# Negative visual observation indicators (valid evidence even when visual_present=False)
_NEG_VISUAL_RE = re.compile(
    r"(?:图(?:片|中)?(?:为|显示|可见|表面|上)?\s*(?:均)?(?:无标|未见|没有|无任何|不含|不存在|纯色|空白|未发现|无图形|无商标|无徽标|无明显))"
    r"|(?:未(?:在)?图(?:片|中)?(?:看到|发现|见到|检出))"
    r"|(?:no\s+(?:logo|mark|trademark|brand)\s+(?:is\s+)?visible)"
    r"|(?:not\s+visible\s+in\s+the\s+image)",
    re.I,
)
_POS_VISUAL_CLAIM_RE = re.compile(
    r"(?:图(?:\d+|片|中)?(?:中|里|内|上|表面)?(?:为|呈|显示|可见|出现|存在|印有|绘有|带有|含|有).{0,12}(?:有标|徽标|商标|字标|logo|标志|图案|品牌))|(?:包装上印有)|visible\s+in\s+the\s+image",
    re.I,
)

# Negation / double-negation safe polarity patterns (double-negation safe checked FIRST, then risk!)
_DOUBLE_NEG_SAFE_RE = re.compile(
    r"(?:(?:非|并非|不是)不合规|(?:并非|不是)不安全|(?:并非|不是)(?:违规|侵权)|不构成(?:明显|任何)?(?:侵权|违规|风险)|未构成(?:明显|任何)?(?:侵权|违规|风险)|not\s+unsafe|not\s+non[- ]?compliant|not\s+infringing|does\s+not\s+infringe|no\s+infringement|risk[- ]?free|no\s+risk)",
    re.I,
)
_DOUBLE_NEG_RISK_RE = re.compile(
    r"(?:(?:并非|不是|不能说|无法说)(?:不|无|没有|不存在|未见)(?:明显|任何)?(?:侵权|违规|风险|违法)|(?:并非|不是)(?:合规|安全)|不能判定为(?:合规|安全)|算不上(?:合规|安全)|谈不上(?:合规|安全)|(?:恕难|实难|难以|不便|无法)(?:予以)?(?:放行|豁免|通过)|(?:非|不)(?:合规|安全)|不通过|未通过|not\s+compliant|non[- ]?compliant|non[- ]?conforming|uncompliant|unsafe|no\s+reason\s+to\s+believe\s+it\s+is\s+safe|far\s+from\s+safe|never\s+safe)",
    re.I,
)
_NEGATED_RISK_RE = re.compile(
    r"(?:无|不|未见|未发现|非|没有|不存在|不构成|未构成|不属于|不涉及)(?:明显|任何|该|本|此|《[^》]{1,20}》|的){0,4}(?:侵权|违规|风险|违法|假冒|问题)",
    re.I,
)
_RISK_CN_TERMS = ("侵权", "违规", "高风险", "有风险", "存在风险", "拦截", "不通过", "未通过", "不合规", "不安全", "判罚", "驳回", "违禁")
_SAFE_CN_TERMS = ("不侵权", "无侵权", "无风险", "未构成", "放行", "豁免", "安全", "正常", "合法")
_SAFE_CN_BOUNDARY_RE = re.compile(r"(?<![符综结])合规(?!则|划|模|定|律|范|章)")
_SAFE_PASS_BOUNDARY_RE = re.compile(r"通过(?!了?(?:全局|风格|模型|初步|上述|以下)?(?:检测|初筛|检查|扫描|识别|ocr|提取|对比|检索))", re.I)
_COMPOUND_NOISE_RE = re.compile(
    r"符合规则|符合条款|符合要求|符合条件|符合规定|不符合规则|不符合条款|不符合规定"
    r"|不符合.{0,16}(?:视觉特征|特征|标准|形象|设定|样式|外貌|ip|角色|款式|风格|图案)"
    r"|结合规划|综合规模|综合规则|联合规则"
    r"|通过了?.{0,10}(?:检测|初筛|检查|扫描|识别|ocr|提取|对比|检索)",
    re.I,
)
_CONTRAST_SPLIT_RE = re.compile(r"(?:但是|然而|但|不过|却|however|but)\s*", re.I)
_UNCERTAIN_TAIL_RE = re.compile(r"(?:无法确认|无法判断|难以判断|证据不足|存疑|待复核|转人工|insufficient|inconclusive|uncertain)", re.I)
_ABSTAIN_CN_TERMS = ("存疑", "证据不足", "待复核", "转人工", "无法确认", "无法判断", "难以判断", "人工审核", "信息不足")

_RISK_EN_RE = re.compile(r"\b(?:risk|risky|infring(?:e|ing|ement)?|violat(?:e|ion|ing)?|reject(?:ed)?|block(?:ed)?|unsafe|non[- ]?compliant|fail(?:ed)?)\b", re.I)
_SAFE_EN_RE = re.compile(r"\b(?:safe|compliant|pass(?:ed)?|benign|clear|allow(?:ed)?|exempt(?:ed)?|approved)\b", re.I)
_ABSTAIN_EN_RE = re.compile(r"\b(?:abstain|uncertain|review|insufficient|inconclusive|manual[-_ ]?review|unknown[-_ ]?evidence)\b", re.I)

# Self-correction markers (distinguish valid retraction+update from unresolved contradiction)
_SELF_CORRECTION_RE = re.compile(
    r"(?:修正|更正|纠正|撤回|推翻|改判|重新核对|仔细看|其实|并非如此|刚才.{0,12}(?:有误|看错|误判|不对)|此前.{0,12}(?:有误|不对)|实际上|however[, ]+recheck|wait[, ]+|correction[: ]|upon closer inspection|on second look)",
    re.I,
)

# Conclusion clause extractor
_CONCLUSION_CLAUSE_RE = re.compile(
    r"(?:因此|所以|综上(?:所述)?|最终(?:结论|判定)?|结论(?:为|是|[:：])?|判定(?:为|是|[:：])?|故(?:应|判定)?|therefore|thus|in conclusion|final verdict)[^。\n；;]{0,60}",
    re.I,
)

# Quantity unit normalization to canonical base units
_UNIT_CONVERSIONS: dict[str, tuple[str, float]] = {
    "ah": ("mah", 1000.0),
    "mah": ("mah", 1.0),
    "wh": ("wh", 1.0),
    "kwh": ("wh", 1000.0),
    "kg": ("g", 1000.0),
    "g": ("g", 1.0),
    "mg": ("g", 0.001),
    "l": ("ml", 1000.0),
    "ml": ("ml", 1.0),
    "m": ("mm", 1000.0),
    "cm": ("mm", 10.0),
    "mm": ("mm", 1.0),
    "v": ("v", 1.0),
    "mv": ("v", 0.001),
    "w": ("w", 1.0),
    "kw": ("w", 1000.0),
    "小时": ("h", 1.0),
    "h": ("h", 1.0),
    "分钟": ("h", 1.0 / 60.0),
    "min": ("h", 1.0 / 60.0),
    "%": ("%", 1.0),
}
_QUANTITY_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([a-zA-Z%小时分钟]+)?\s*$")


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class CheckItem:
    """Atomic check item guaranteeing zero double-counting."""
    check_id: str
    dim: str  # "I", "A", "L", "P", "V", "C"
    critical: bool
    weight: float
    score: float  # [0, 1]
    passed: bool
    applicable: bool = True
    diagnostic_tags: tuple[str, ...] = ()
    detail: str = ""


class KleeneValue:
    TRUE = "TRUE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


def kleene_not(v: str) -> str:
    if v == KleeneValue.TRUE:
        return KleeneValue.FALSE
    if v == KleeneValue.FALSE:
        return KleeneValue.TRUE
    if v == KleeneValue.NOT_APPLICABLE:
        return KleeneValue.NOT_APPLICABLE
    return KleeneValue.UNKNOWN


def kleene_and(vals: list[str]) -> str:
    active = [v for v in vals if v != KleeneValue.NOT_APPLICABLE]
    if not active:
        return KleeneValue.NOT_APPLICABLE
    if any(v == KleeneValue.FALSE for v in active):
        return KleeneValue.FALSE
    if all(v == KleeneValue.TRUE for v in active):
        return KleeneValue.TRUE
    return KleeneValue.UNKNOWN


def kleene_or(vals: list[str]) -> str:
    active = [v for v in vals if v != KleeneValue.NOT_APPLICABLE]
    if not active:
        return KleeneValue.NOT_APPLICABLE
    if any(v == KleeneValue.TRUE for v in active):
        return KleeneValue.TRUE
    if all(v == KleeneValue.FALSE for v in active):
        return KleeneValue.FALSE
    return KleeneValue.UNKNOWN


def detect_priority_cycle(edges: list[tuple[str, str]]) -> list[str] | None:
    """Returns a cycle path if directed priority edges (higher -> lower) contain a cycle."""
    graph: dict[str, list[str]] = defaultdict(list)
    nodes: set[str] = set()
    for hi, lo in edges:
        h, l = str(hi).upper().strip(), str(lo).upper().strip()
        if not h or not l:
            continue
        if h == l:
            return [h, h]
        graph[h].append(l)
        nodes.add(h)
        nodes.add(l)
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []

    def dfs(u: str) -> list[str] | None:
        state[u] = 1
        stack.append(u)
        for v in graph.get(u, ()):
            st = state.get(v, 0)
            if st == 1:
                idx = stack.index(v)
                return stack[idx:] + [v]
            if st == 0:
                res = dfs(v)
                if res is not None:
                    return res
        stack.pop()
        state[u] = 2
        return None

    for n in sorted(nodes):
        if state.get(n, 0) == 0:
            cyc = dfs(n)
            if cyc is not None:
                return cyc
    return None


# ---------------------------------------------------------------------------
# Shared Low-Level Primitives
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    other = max(0, len(text) - zh)
    return max(0, int(round(zh / 1.6 + other / 4.0)))


def tokenize_mixed(text: str) -> list[str]:
    return [t.lower() for t in _CJK_OR_WORD_RE.findall(text or "")]


def ngram_repetition_ratio(text: str, n: int = 8) -> float:
    toks = tokenize_mixed(text)
    if len(toks) < n * 2:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    unique = len(set(grams))
    return max(0.0, 1.0 - unique / max(1, len(grams)))


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return abs(val) <= 10**18
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def _safe_float(val: Any) -> float | None:
    if not _is_finite_number(val):
        return None
    try:
        fv = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    return fv if math.isfinite(fv) else None


def _validate_finite_json(obj: Any, depth: int = 0, max_depth: int = 64) -> bool:
    if depth > max_depth:
        return False
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and _validate_finite_json(v, depth + 1, max_depth) for k, v in obj.items())
    if isinstance(obj, list):
        return all(_validate_finite_json(v, depth + 1, max_depth) for v in obj)
    return True


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_nonfinite_constant(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {val!r}")


def strict_json_loads(text: str, allow_markdown_fence: bool = False) -> tuple[Any, str | None]:
    """Full-string strict JSON parser rejecting duplicate keys, NaN/Inf, trailing/leading junk."""
    if not isinstance(text, str):
        return None, "not_string"
    raw = text.strip()
    if raw.startswith("\ufeff"):
        return None, "bom_prefix"
    if not raw:
        return None, "empty"
    if allow_markdown_fence:
        fm = _FENCE_RE.match(raw)
        if fm:
            raw = fm.group(1).strip()
    if raw[0] not in ("{", "["):
        return None, "non_json_prefix"
    try:
        obj = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
        )
    except (ValueError, RecursionError, TypeError) as exc:
        return None, f"json_error:{type(exc).__name__}"
    if not _validate_finite_json(obj):
        return None, "non_finite_value"
    return obj, None


def canonical_verdict(raw: Any) -> str:
    """Negation-first, double-negation-aware, ASCII word-boundary verdict canonicalizer."""
    if type(raw) is bool:
        return "positive_risk" if raw else "negative_safe"
    s = str(raw or "").strip().lower()
    if not s:
        return "unknown"
    # Direct exact fast-paths for common structured labels
    if s in ("true", "risk", "high_risk", "unsafe", "reject", "block", "violate", "infringing", "non_compliant", "non-compliant", "违规", "侵权", "高风险", "拦截", "不通过", "未通过", "不合规", "不符合", "不安全"):
        return "positive_risk"
    if s in ("false", "safe", "compliant", "pass", "benign", "clear", "allow", "exempt", "合规", "不侵权", "无侵权", "无风险", "未构成", "放行", "通过", "豁免", "安全"):
        return "negative_safe"
    if s in ("abstain", "uncertain", "review", "insufficient", "manual_review", "存疑", "证据不足", "待复核", "转人工", "无法确认", "无法判断"):
        return "abstain_review"

    has_risk = False
    has_safe = False
    has_abs = False

    # Also handle explicit "不排除/cannot rule out" as abstain_review? No, keep risk-leaning diagnostic unless contrast tail is uncertain.
    # For real-template free-text checks, ignore descriptive "符合/不符合...特征" & "通过...检测" already masked above.
    if _CONTRAST_SPLIT_RE.search(s):
        parts = _CONTRAST_SPLIT_RE.split(s)
        tail_part = parts[-1].strip()
        if tail_part and _UNCERTAIN_TAIL_RE.search(tail_part):
            return "abstain_review"
        # Check whether the contrast tail carries a clean single polarity ("无风险但不合规")
        if tail_part and tail_part != s:
            tail_pol = canonical_verdict(tail_part)
            if tail_pol in ("positive_risk", "negative_safe"):
                return tail_pol

    # Mask descriptive non-verdict compounds FIRST ("不符合...视觉特征", "通过...检测", "结合规划", "综合规模")
    s_work = _COMPOUND_NOISE_RE.sub(" ", s)

    # Step 1: Double-negation safe FIRST ("非不合规", "并非不安全") then double-negation risk ("不是不侵权", "并非没有风险", "不能判定为合规")
    if _DOUBLE_NEG_SAFE_RE.search(s_work):
        has_safe = True
        s_work = _DOUBLE_NEG_SAFE_RE.sub(" ", s_work)
    if _DOUBLE_NEG_RISK_RE.search(s_work):
        has_risk = True
        s_work = _DOUBLE_NEG_RISK_RE.sub(" ", s_work)

    # Step 2: Negated risk phrases ("无风险", "不侵权", "未见明显风险", etc.)
    if _NEGATED_RISK_RE.search(s_work):
        has_safe = True
        s_work = _NEGATED_RISK_RE.sub(" ", s_work)

    # Step 3: Remaining positive / safe / abstain terms
    if any(t in s_work for t in _RISK_CN_TERMS) or _RISK_EN_RE.search(s_work):
        has_risk = True
    if (
        any(t in s_work for t in _SAFE_CN_TERMS)
        or _SAFE_CN_BOUNDARY_RE.search(s_work)
        or _SAFE_PASS_BOUNDARY_RE.search(s_work)
        or _SAFE_EN_RE.search(s_work)
    ):
        has_safe = True
    if any(t in s_work for t in _ABSTAIN_CN_TERMS) or _ABSTAIN_EN_RE.search(s_work):
        has_abs = True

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


def split_think_and_answer_strict(
    text: str,
    thinking_mode: str = "auto",
    allow_implicit_open_think: bool = True,
) -> dict[str, Any]:
    """Splits <think>...</think> or Mistral [THINK]...[/THINK] and answer with strict hygiene checks."""
    s = str(text or "")
    ctrl_leak = bool(_CTRL_TOKEN_RE.search(s))
    q_open = len(re.findall(r"<think>", s, re.I))
    q_close = len(re.findall(r"</think>", s, re.I))
    m_open = len(re.findall(r"\[THINK\]", s, re.I))
    m_close = len(re.findall(r"\[/THINK\]", s, re.I))
    open_cnt = q_open + m_open
    close_cnt = q_close + m_close
    has_qwen_tag = (q_open + q_close) > 0
    has_mistral_tag = (m_open + m_close) > 0
    mode = str(thinking_mode or "auto").strip().lower()
    implicit_open = False
    empty_think_block = False
    think_tag_style = "none"

    if not has_qwen_tag and not has_mistral_tag:
        think_text, ans_text, has_think, balanced = "", s.strip(), False, True
    elif has_qwen_tag and has_mistral_tag:
        # Cross-family mixed tags (e.g. <think>...[/THINK]) are strictly unbalanced.
        think_tag_style = "mixed"
        balanced = False
        thinks = [
            (m.group(1) if m.group(1) is not None else (m.group(2) or ""))
            for m in _THINK_BLOCK_RE.finditer(s)
        ]
        ans_text = _THINK_TAG_RE.sub("", _THINK_BLOCK_RE.sub("", s)).strip()
        think_text = "\n".join(t.strip() for t in thinks if t.strip()).strip()
        has_think = True
    elif has_mistral_tag:
        think_tag_style = "mistral"
        lead_empty = _LEADING_EMPTY_MISTRAL_THINK_RE.match(s)
        if m_open == 1 and m_close == 1 and lead_empty is not None:
            think_text = ""
            ans_text = s[lead_empty.end() :].strip()
            has_think = False
            balanced = True
            empty_think_block = True
        elif m_open == 0 and m_close == 1 and allow_implicit_open_think:
            m_end = re.search(r"\[/THINK\]", s, re.I)
            idx = m_end.start() if m_end is not None else 0
            think_text = s[:idx].strip()
            ans_text = s[idx + len("[/THINK]") :].strip()
            has_think, balanced, implicit_open = True, True, True
        else:
            balanced = m_open == m_close and m_open <= 1
            thinks = _MISTRAL_THINK_BLOCK_RE.findall(s)
            ans_text = _MISTRAL_THINK_BLOCK_RE.sub("", s).strip()
            if _THINK_TAG_RE.search(ans_text):
                balanced = False
                ans_text = _THINK_TAG_RE.sub("", ans_text).strip()
            think_text = "\n".join(t.strip() for t in thinks).strip()
            has_think = True
    else:
        think_tag_style = "qwen"
        if q_open == 0 and q_close == 1 and allow_implicit_open_think:
            idx = s.lower().find("</think>")
            think_text = s[:idx].strip()
            ans_text = s[idx + len("</think>") :].strip()
            has_think, balanced, implicit_open = True, True, True
        else:
            balanced = q_open == q_close and q_open <= 1
            thinks = _QWEN_THINK_BLOCK_RE.findall(s)
            ans_text = _QWEN_THINK_BLOCK_RE.sub("", s).strip()
            # Reject stray think tags left outside balanced block
            if _THINK_TAG_RE.search(ans_text):
                balanced = False
                ans_text = _THINK_TAG_RE.sub("", ans_text).strip()
            think_text = "\n".join(t.strip() for t in thinks).strip()
            has_think = True

    if mode == "off":
        mode_ok = (not has_think) and balanced and ((open_cnt == 0 and close_cnt == 0) or empty_think_block)
    elif mode == "on":
        mode_ok = has_think and balanced and bool(think_text.strip()) and bool(ans_text)
    else:
        mode_ok = balanced and bool(ans_text)

    return {
        "think": think_text,
        "answer": ans_text,
        "has_think": has_think,
        "think_balanced": balanced,
        "implicit_open": implicit_open,
        "empty_think_block": empty_think_block,
        "think_tag_style": think_tag_style,
        "ctrl_leak": ctrl_leak,
        "mode_ok": mode_ok,
        "raw_has_think_tag": (open_cnt + close_cnt) > 0,
    }


def optimal_bipartite_match(weight_matrix: list[list[float]]) -> tuple[float, list[tuple[int, int]]]:
    """Exact maximum-weight bipartite matching (Kuhn-Munkres / Hungarian algorithm).

    Handles rectangular m x n matrices with non-negative weights; strictly permutation-invariant.
    """
    m = len(weight_matrix)
    if m == 0:
        return 0.0, []
    n = len(weight_matrix[0])
    if n == 0:
        return 0.0, []

    transposed = False
    if m > n:
        transposed = True
        mat = [[float(weight_matrix[i][j]) for i in range(m)] for j in range(n)]
        rows, cols = n, m
    else:
        mat = [[float(weight_matrix[i][j]) for j in range(n)] for i in range(m)]
        rows, cols = m, n

    # Convert max-weight to min-cost (1-indexed Hungarian)
    max_w = max((max(r) for r in mat), default=0.0)
    cost = [[0.0] * (cols + 1)]
    for r in mat:
        cost.append([0.0] + [max_w - w for w in r])

    u = [0.0] * (rows + 1)
    v = [0.0] * (cols + 1)
    p = [0] * (cols + 1)
    way = [0] * (cols + 1)

    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (cols + 1)
        used = [False] * (cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, cols + 1):
                if not used[j]:
                    cur = cost[i0][j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    total = 0.0
    for j in range(1, cols + 1):
        i = p[j]
        if i != 0:
            r_idx, c_idx = i - 1, j - 1
            w = mat[r_idx][c_idx]
            if transposed:
                pairs.append((c_idx, r_idx))
            else:
                pairs.append((r_idx, c_idx))
            total += w
    return total, pairs


def bbox_iou(a: list[Any], b: list[Any]) -> float:
    if not (isinstance(a, list) and isinstance(b, list) and len(a) == 4 and len(b) == 4):
        return 0.0
    fa = [_safe_float(v) for v in a]
    fb = [_safe_float(v) for v in b]
    if any(v is None for v in fa) or any(v is None for v in fb):
        return 0.0
    ay0, ax0, ay1, ax1 = fa  # type: ignore[misc]
    by0, bx0, by1, bx1 = fb  # type: ignore[misc]
    if any(v < 0.0 or v > 1000.0 for v in (ay0, ax0, ay1, ax1, by0, bx0, by1, bx1)):
        return 0.0
    if ay1 <= ay0 or ax1 <= ax0 or by1 <= by0 or bx1 <= bx0:
        return 0.0
    iy0, ix0 = max(ay0, by0), max(ax0, bx0)
    iy1, ix1 = min(ay1, by1), min(ax1, bx1)
    inter = max(0.0, iy1 - iy0) * max(0.0, ix1 - ix0)
    if inter == 0.0:
        return 0.0
    area_a = (ay1 - ay0) * (ax1 - ax0)
    area_b = (by1 - by0) * (bx1 - bx0)
    return inter / max(1.0, area_a + area_b - inter)


def mean_optimal_iou(preds: list[list[Any]], golds: list[list[Any]]) -> float:
    """Strictly order-invariant mean optimal IoU across predicted and gold bounding boxes."""
    if not preds and not golds:
        return 1.0
    if not preds or not golds:
        return 0.0
    mat = [[bbox_iou(p, g) for g in golds] for p in preds]
    total, _ = optimal_bipartite_match(mat)
    return total / max(len(preds), len(golds))


def _load_env_aliases() -> dict[str, str]:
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
    return alias_map


def _build_alias_map(aliases: Any = None) -> dict[str, str]:
    alias_map = _load_env_aliases()
    if isinstance(aliases, dict):
        for canon, alts in aliases.items():
            c_low = str(canon).strip().lower()
            alias_map[c_low] = c_low
            if isinstance(alts, list):
                for a in alts:
                    alias_map[str(a).strip().lower()] = c_low
    elif isinstance(aliases, list):
        for grp in aliases:
            if isinstance(grp, list) and grp:
                c_low = str(grp[0]).strip().lower()
                for a in grp:
                    alias_map[str(a).strip().lower()] = c_low
    return alias_map


def set_fbeta(
    preds: list[Any],
    golds: list[Any],
    aliases: Any = None,
    beta: float = 1.0,
    allowed_values: set[str] | None = None,
    mutex_groups: list[list[str]] | None = None,
) -> tuple[float, dict[str, Any]]:
    alias_map = _build_alias_map(aliases)

    def _norm(items: list[Any]) -> tuple[set[str], int]:
        out: set[str] = set()
        dups = 0
        for it in items:
            s = str(it).strip().lower()
            if not s:
                continue
            canon = alias_map.get(s, s)
            if canon in out:
                dups += 1
            out.add(canon)
        return out, dups

    # Enforce string element typing when golds are strings (non-strings never earn TP credit!)
    non_str_type_err = 0
    if golds and all(isinstance(g, str) for g in golds):
        filtered_preds: list[Any] = []
        for it in preds:
            if isinstance(it, str):
                filtered_preds.append(it)
            else:
                non_str_type_err += 1
        p_set, p_dups = _norm(filtered_preds)
    else:
        p_set, p_dups = _norm(preds)
    g_set, _ = _norm(golds)
    illegal = 0
    if allowed_values is not None:
        allowed_norm = {alias_map.get(str(v).strip().lower(), str(v).strip().lower()) for v in allowed_values}
        illegal = sum(1 for v in p_set if v not in allowed_norm)
    mutex_viol = 0
    if mutex_groups:
        for grp in mutex_groups:
            gn = {alias_map.get(str(v).strip().lower(), str(v).strip().lower()) for v in grp}
            if len(p_set & gn) > 1:
                mutex_viol += 1

    if not p_set and not g_set:
        base = 1.0
    elif not p_set or not g_set:
        base = 0.0
    else:
        inter = len(p_set & g_set)
        if inter == 0:
            base = 0.0
        else:
            prec = inter / len(p_set)
            rec = inter / len(g_set)
            b2 = beta * beta
            base = (1.0 + b2) * prec * rec / (b2 * prec + rec)

    penalty = min(1.0, 0.25 * illegal + 0.25 * mutex_viol + 0.05 * p_dups + 0.25 * non_str_type_err)
    score = max(0.0, base - penalty)
    return score, {
        "exact": p_set == g_set and illegal == 0 and mutex_viol == 0 and p_dups == 0 and non_str_type_err == 0,
        "illegal": illegal,
        "mutex_violations": mutex_viol,
        "duplicates": p_dups,
        "tp": len(p_set & g_set),
        "fp": len(p_set - g_set),
        "fn": len(g_set - p_set),
    }


def parse_quantity(val: Any) -> tuple[float | None, str | None]:
    """Parses a number or quantity string with canonical unit conversion."""
    if _is_finite_number(val):
        fv = _safe_float(val)
        return (fv, "") if fv is not None else (None, None)
    if not isinstance(val, str):
        return None, None
    m = _QUANTITY_RE.match(val)
    if not m:
        return None, None
    try:
        num = float(m.group(1))
    except (ValueError, OverflowError):
        return None, None
    if not math.isfinite(num):
        return None, None
    unit_raw = (m.group(2) or "").strip().lower()
    if not unit_raw:
        return num, ""
    if unit_raw in _UNIT_CONVERSIONS:
        base_unit, mult = _UNIT_CONVERSIONS[unit_raw]
        return num * mult, base_unit
    return num, unit_raw


def ordered_list_score(preds: list[Any], golds: list[Any]) -> float:
    """Order-preserving score combining exact position match and pairwise order agreement."""
    if not preds and not golds:
        return 1.0
    if not preds or not golds:
        return 0.0
    p_norm = [str(x).strip().lower() for x in preds]
    g_norm = [str(x).strip().lower() for x in golds]
    if p_norm == g_norm:
        return 1.0
    max_len = max(len(p_norm), len(g_norm))
    pos_hits = sum(1 for i in range(min(len(p_norm), len(g_norm))) if p_norm[i] == g_norm[i])
    pos_score = pos_hits / max_len
    if len(g_norm) >= 2 and set(p_norm) == set(g_norm) and len(p_norm) == len(g_norm):
        p_idx = {v: i for i, v in enumerate(p_norm)}
        total_pairs = 0
        concordant = 0
        for i in range(len(g_norm)):
            for j in range(i + 1, len(g_norm)):
                if g_norm[i] == g_norm[j]:
                    continue
                total_pairs += 1
                if p_idx.get(g_norm[i], -1) < p_idx.get(g_norm[j], -1):
                    concordant += 1
        kendall = concordant / max(1, total_pairs)
        return round(0.5 * pos_score + 0.5 * kendall, 6)
    return round(pos_score, 6)


# ---------------------------------------------------------------------------
# Strict Multi-Format Protocol Parsers
# ---------------------------------------------------------------------------

def parse_contract_output(
    answer: str,
    protocol: str = "json",
    allow_markdown_fence: bool = False,
    expected_root_type: str | None = None,
) -> tuple[Any, str | None]:
    """Parses model answer strictly according to the declared template protocol."""
    proto = str(protocol or "json").strip().lower()
    raw = str(answer or "").strip()
    if not raw:
        return None, "empty_answer"

    if proto == "json":
        obj, err = strict_json_loads(raw, allow_markdown_fence=allow_markdown_fence)
        if err is not None:
            return None, err
        if expected_root_type == "object" and not isinstance(obj, dict):
            return None, "expected_json_object"
        if expected_root_type == "array" and not isinstance(obj, list):
            return None, "expected_json_array"
        return obj, None

    if proto == "kv_lines":
        out: dict[str, str] = {}
        for line in raw.splitlines():
            ln = line.strip()
            if not ln:
                continue
            idx_en = ln.find(":")
            idx_cn = ln.find("：")
            if idx_en == -1 and idx_cn == -1:
                return None, "invalid_kv_line"
            if idx_en == -1:
                sep = "："
            elif idx_cn == -1:
                sep = ":"
            else:
                sep = ":" if idx_en < idx_cn else "："
            k, v = ln.split(sep, 1)
            k = k.strip()
            if not k:
                return None, "empty_kv_key"
            if k in out:
                return None, "duplicate_kv_key"
            out[k] = v.strip()
        if not out:
            return None, "empty_kv"
        return out, None

    if proto == "list":
        if raw.startswith("["):
            obj, err = strict_json_loads(raw, allow_markdown_fence=allow_markdown_fence)
            if err is not None or not isinstance(obj, list):
                return None, err or "expected_list"
            return obj, None
        items: list[str] = []
        for line in raw.splitlines():
            ln = line.strip()
            if not ln:
                continue
            cleaned = re.sub(r"^(?:[-*•]|\d+[.)、])\s*", "", ln).strip()
            if cleaned:
                items.append(cleaned)
        if not items:
            return None, "empty_list"
        return items, None

    if proto == "plain_label":
        if "\n" in raw:
            return None, "multiline_label"
        return raw, None

    if proto == "phrase":
        return raw, None

    return None, f"unknown_protocol:{proto}"


# ---------------------------------------------------------------------------
# Image Reference Extraction & Binding
# ---------------------------------------------------------------------------

def _to_int_cn(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    if token in _CHINESE_NUM_MAP:
        return _CHINESE_NUM_MAP[token]
    return None


def extract_image_ids(text: str) -> list[int]:
    """Extracts image IDs cited in text (supports 图1, 图0, 图100, 图一, 图1、2、3, 图1-4, 图一至图四, image 1, 第2张图)."""
    s = str(text or "")
    ids: list[int] = []
    # Ranges: 图1-4 / 图1至4 / 图一至图四
    for m in _IMG_RANGE_RE.finditer(s):
        a = _to_int_cn(m.group(1))
        b = _to_int_cn(m.group(2))
        if a is not None and b is not None and 0 <= a <= b and (b - a) <= 32:
            ids.extend(range(a, b + 1))
    # Lists: 图1、2、3、4
    for m in _IMG_LIST_RE.finditer(s):
        for num in re.findall(r"\d+", m.group(1)):
            v = int(num)
            if 0 <= v <= 10000:
                ids.append(v)
    # Single citations (preserve 0 and >64 so invented_image_id catches 图0 / 图100!)
    for m in _IMG_SINGLE_RE.finditer(s):
        tok = m.group(1) or m.group(2) or m.group(3)
        if tok:
            v = _to_int_cn(tok)
            if v is not None and 0 <= v <= 10000:
                ids.append(v)
    return ids


def infer_num_images(prompt: str | None, meta: dict[str, Any]) -> int | None:
    if meta.get("num_images") is not None and _is_finite_number(meta["num_images"]):
        return int(meta["num_images"])
    if isinstance(meta.get("images"), list):
        return len(meta["images"])
    if meta.get("visual_present") is False and meta.get("has_images") is False:
        return 0
    if prompt:
        ids = extract_image_ids(prompt)
        if ids:
            return max(ids)
        if "<image>" in prompt:
            return prompt.count("<image>")
    return None


def _extract_image_fact_bindings(text: str) -> dict[int, set[str]]:
    """Extracts rough clause-level (image_id -> entities/rules/attrs) bindings for cross-image swap detection."""
    bindings: dict[int, set[str]] = defaultdict(set)
    clauses = re.split(r"[。；;\n①②③④⑤⑥⑦⑧⑨⑩]+", str(text or ""))
    for cl in clauses:
        cl = cl.strip()
        if not cl:
            continue
        ids = sorted(set(extract_image_ids(cl)))
        if len(ids) != 1:
            continue
        img_id = ids[0]
        # Extract rules and key descriptors attached to this image
        for r in _RULE_ID_RE.findall(cl):
            bindings[img_id].add(f"rule:{r.upper()}")
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9_]{0,15}(?:商标|标志|标|授权|商品)?|授权书|包装|徽标|logo|红|蓝|绿|黑|白|黄|紫|灰|粉|橙|棕", cl):
            t_low = tok.lower()
            if t_low in ("image", "img", "r1", "r2", "r3", "r4", "r5"):
                continue
            bindings[img_id].add(t_low)
    return dict(bindings)


def _extract_priority_claims(text: str) -> list[tuple[str, str]]:
    """Extracts explicit (higher_rule, lower_rule) priority claims, skipping negated claims."""
    s = str(text or "")
    out: list[tuple[str, str]] = []
    for m in _PRIORITY_CLAIM_RE.finditer(s):
        if _NEG_PREFIX_RE.search(s[max(0, m.start() - 4) : m.start()]):
            continue
        out.append((m.group(1).upper(), m.group(2).upper()))
    for m in _PRIORITY_INDIRECT_1_RE.finditer(s):
        if _NEG_PREFIX_RE.search(s[max(0, m.start() - 4) : m.start()]):
            continue
        out.append((m.group(2).upper(), m.group(1).upper()))
    for m in _PRIORITY_INDIRECT_2_RE.finditer(s):
        if _NEG_PREFIX_RE.search(s[max(0, m.start() - 4) : m.start()]):
            continue
        out.append((m.group(2).upper(), m.group(1).upper()))
    for m in _PRIORITY_INDIRECT_3_RE.finditer(s):
        if _NEG_PREFIX_RE.search(s[max(0, m.start() - 4) : m.start()]):
            continue
        out.append((m.group(1).upper(), m.group(2).upper()))
    return out


def _priority_transitive_closure(edges: list[tuple[str, str]]) -> set[tuple[str, str]]:
    adj: dict[str, set[str]] = defaultdict(set)
    for a, b in edges:
        adj[str(a).upper()].add(str(b).upper())
    closure: set[tuple[str, str]] = set()
    for start in list(adj):
        seen: set[str] = set()
        stack = list(adj[start])
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            closure.add((start, cur))
            stack.extend(adj.get(cur, ()))
    return closure


def _extract_prompt_priority_edges(prompt: str | None, meta: dict[str, Any]) -> list[tuple[str, str]]:
    edges: list[tuple[str, str]] = []
    if isinstance(meta.get("priority_edges"), list):
        for e in meta["priority_edges"]:
            if isinstance(e, (list, tuple)) and len(e) == 2:
                edges.append((str(e[0]).upper(), str(e[1]).upper()))
    contract = meta.get("contract") if isinstance(meta.get("contract"), dict) else {}
    if isinstance(contract.get("priority_edges"), list):
        for e in contract["priority_edges"]:
            if isinstance(e, (list, tuple)) and len(e) == 2:
                edges.append((str(e[0]).upper(), str(e[1]).upper()))
    if prompt:
        edges.extend(_extract_priority_claims(prompt))
    # Deduplicate preserving order
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for e in edges:
        if e not in seen:
            seen.add(e)
            out.append(e)
    return out


# ---------------------------------------------------------------------------
# Contract Resolution & Validation
# ---------------------------------------------------------------------------

def resolve_contract(
    gold_raw: str,
    meta: dict[str, Any] | None = None,
    prompt: str | None = None,
) -> dict[str, Any]:
    """Deterministically builds/resolves the scoring contract from meta + gold ONLY (never completion)."""
    meta = meta or {}
    if isinstance(meta.get("contract"), dict):
        contract = dict(meta["contract"])
        contract.setdefault("protocol", "json")
        contract.setdefault("thinking_mode", str(meta.get("thinking_mode", "auto")).lower())
        contract.setdefault("allow_markdown_fence", False)
        contract.setdefault("fields", {})
        contract.setdefault("strict_keys", False)
        contract.setdefault("has_critical_items", any(f.get("critical") for f in contract["fields"].values() if isinstance(f, dict)) or bool(contract.get("critical_fields")))
        contract.setdefault("priority_edges", _extract_prompt_priority_edges(prompt, meta))
        contract.setdefault("num_images", infer_num_images(prompt, meta))
        return contract

    _, gold_ans_meta = split_think_and_answer_strict(gold_raw, thinking_mode="auto")["think"], split_think_and_answer_strict(gold_raw, thinking_mode="auto")["answer"]
    gold_obj, gold_err = strict_json_loads(gold_ans_meta, allow_markdown_fence=False)
    route = str(meta.get("reward_route") or "").strip().lower()
    t_mode = str(meta.get("thinking_mode", "auto")).strip().lower()
    num_images = infer_num_images(prompt, meta)
    priority_edges = _extract_prompt_priority_edges(prompt, meta)
    allowed_rules = [str(r).upper() for r in (meta.get("allowed_rules") or [])]

    # Route 1: Strict binary gold contract {reason, res} (with or without explicit reward_route='gold')
    if (
        isinstance(gold_obj, dict)
        and set(gold_obj.keys()) == {"reason", "res"}
        and type(gold_obj.get("res")) is bool
        and (route == "gold" or not route)
    ):
        return {
            "contract_id": "builtin/gold_binary_bool/v2",
            "protocol": "json",
            "expected_root_type": "object",
            "thinking_mode": t_mode,
            "strict_keys": True,
            "allow_markdown_fence": False,
            "has_critical_items": True,
            "priority_edges": priority_edges,
            "num_images": num_images,
            "allowed_rules": allowed_rules,
            "fields": {
                "res": {"type": "bool", "required": True, "critical": True, "dim": "C", "weight": 1.0},
                "reason": {"type": "text", "required": True, "critical": False, "dim": "A", "weight": 1.0, "non_empty": True, "check_polarity_vs": "res"},
            },
        }

    # Route 2: Object-binding attribute schema (e.g. elements list)
    if isinstance(gold_obj, dict) and isinstance(gold_obj.get("elements"), list):
        fields: dict[str, Any] = {}
        for k, v in gold_obj.items():
            if k == "elements":
                fields[k] = {
                    "type": "object_list",
                    "required": True,
                    "critical": False,
                    "dim": "A",
                    "weight": 2.0,
                    "anchor_keys": ["name_zh", "name", "bbox_1000", "bbox", "id"],
                    "bbox_keys": ["bbox_1000", "bbox"],
                    "color_keys": ["color_zh", "color"],
                }
            elif type(v) is bool:
                fields[k] = {"type": "bool", "required": True, "critical": True, "dim": "C", "weight": 1.0}
            elif isinstance(v, list):
                fields[k] = {"type": "set", "required": True, "critical": False, "dim": "A", "weight": 1.0}
            elif _is_finite_number(v):
                fields[k] = {"type": "number", "required": True, "critical": False, "dim": "A", "weight": 1.0}
            else:
                fields[k] = {"type": "exact_str", "required": True, "critical": False, "dim": "A", "weight": 1.0}
        return {
            "contract_id": "builtin/object_attributes/v2",
            "protocol": "json",
            "expected_root_type": "object",
            "thinking_mode": t_mode,
            "strict_keys": False,
            "allow_markdown_fence": False,
            "has_critical_items": any(f.get("critical") for f in fields.values()),
            "priority_edges": priority_edges,
            "num_images": num_images,
            "allowed_rules": allowed_rules,
            "fields": fields,
        }

    # Route 3: Multi-field audit schema (evidence list / confidence / risk_types)
    if isinstance(gold_obj, dict) and ("evidence" in gold_obj or "confidence" in gold_obj or "risk_types" in gold_obj):
        fields = {}
        for k, v in gold_obj.items():
            if k in ("res", "verdict", "decision", "label", "结论", "判定"):
                ftype = "bool" if type(v) is bool else "verdict"
                fields[k] = {"type": ftype, "required": True, "critical": True, "dim": "C", "weight": 1.0}
            elif k == "evidence" and isinstance(v, list):
                fields[k] = {"type": "evidence_list", "required": True, "critical": False, "dim": "V", "weight": 1.0}
            elif k == "confidence":
                fields[k] = {"type": "number", "required": True, "critical": False, "dim": "A", "weight": 1.0, "min": 0.0, "max": 100.0, "diagnostic_only_match": True}
            elif k in ("risk_types", "entities", "brands", "ips", "rules"):
                fields[k] = {"type": "set", "required": True, "critical": False, "dim": "L" if k == "rules" else "A", "weight": 1.0}
            elif k in ("reason", "依据"):
                fields[k] = {"type": "text", "required": True, "critical": False, "dim": "A", "weight": 1.0, "non_empty": True}
            elif isinstance(v, list):
                fields[k] = {"type": "set", "required": True, "critical": False, "dim": "A", "weight": 1.0}
            else:
                fields[k] = {"type": "exact_str", "required": True, "critical": False, "dim": "A", "weight": 1.0}
        return {
            "contract_id": "builtin/multi_field_audit/v2",
            "protocol": "json",
            "expected_root_type": "object",
            "thinking_mode": t_mode,
            "strict_keys": False,
            "allow_markdown_fence": False,
            "has_critical_items": any(f.get("critical") for f in fields.values()),
            "priority_edges": priority_edges,
            "num_images": num_images,
            "allowed_rules": allowed_rules,
            "fields": fields,
        }

    # Route 4: Commodity Audit / Trap structured JSON schema
    if isinstance(gold_obj, dict) and any(k in gold_obj for k in ("verdict", "decision", "label", "结论", "判定")):
        v_key = next(k for k in ("verdict", "decision", "label", "结论", "判定") if k in gold_obj)
        fields = {
            v_key: {
                "type": "bool" if type(gold_obj[v_key]) is bool else "verdict",
                "required": True,
                "critical": True,
                "dim": "C",
                "weight": 1.0,
            }
        }
        if "entities" in gold_obj:
            fields["entities"] = {"type": "set", "required": True, "critical": False, "dim": "A", "weight": 1.0, "aliases": meta.get("entity_aliases")}
        if "rules" in gold_obj:
            fields["rules"] = {"type": "set", "required": True, "critical": False, "dim": "L", "weight": 1.0, "allowed_values": allowed_rules or None}
        if "bboxes" in gold_obj:
            fields["bboxes"] = {"type": "bbox_list", "required": True, "critical": False, "dim": "V", "weight": 1.0}
        if "evidence_source" in gold_obj:
            fields["evidence_source"] = {"type": "enum", "required": True, "critical": False, "dim": "V", "weight": 1.0}
        if "reason" in gold_obj:
            fields["reason"] = {"type": "text", "required": True, "critical": False, "dim": "A", "weight": 1.0, "non_empty": True, "check_polarity_vs": v_key}
        # Never silently drop extra real-template fields (e.g. elements_visible, elements_absent, is_main_subject, confidence)!
        for extra_k, extra_v in gold_obj.items():
            if extra_k in fields:
                continue
            if type(extra_v) is bool:
                fields[extra_k] = {"type": "bool", "required": True, "critical": False, "dim": "A", "weight": 1.0}
            elif isinstance(extra_v, list):
                fields[extra_k] = {"type": "set", "required": True, "critical": False, "dim": "A", "weight": 1.0}
            elif _is_finite_number(extra_v):
                fields[extra_k] = {"type": "number", "required": True, "critical": False, "dim": "A", "weight": 1.0}
            else:
                fields[extra_k] = {"type": "exact_str", "required": True, "critical": False, "dim": "A", "weight": 1.0}
        return {
            "contract_id": "builtin/commodity_audit/v2",
            "protocol": "json",
            "expected_root_type": "object",
            "thinking_mode": t_mode,
            "strict_keys": False,
            "allow_markdown_fence": False,
            "has_critical_items": True,
            "priority_edges": priority_edges,
            "num_images": num_images,
            "allowed_rules": allowed_rules,
            "fields": fields,
        }

    # Route 5: Generic JSON object (e.g. image-keyed attrs & ordered priority lists)
    if isinstance(gold_obj, dict):
        fields = {}
        for k, v in gold_obj.items():
            is_ordered = ("顺序" in k) or ("order" in k.lower()) or ("priority" in k.lower()) or ("优先" in k)
            is_image_key = bool(extract_image_ids(k))
            dim = "P" if is_ordered else ("V" if is_image_key else "A")
            if type(v) is bool:
                fields[k] = {"type": "bool", "required": True, "critical": True, "dim": "C", "weight": 1.0}
            elif isinstance(v, list) and is_ordered:
                fields[k] = {"type": "ordered_list", "required": True, "critical": False, "dim": "P", "weight": 1.0}
            elif isinstance(v, list):
                fields[k] = {"type": "set", "required": True, "critical": False, "dim": dim, "weight": 1.0}
            elif _is_finite_number(v):
                fields[k] = {"type": "number", "required": True, "critical": False, "dim": dim, "weight": 1.0}
            else:
                fields[k] = {"type": "exact_str", "required": True, "critical": False, "dim": dim, "weight": 1.0}
        return {
            "contract_id": "builtin/generic_json_dict/v2",
            "protocol": "json",
            "expected_root_type": "object",
            "thinking_mode": t_mode,
            "strict_keys": False,
            "allow_markdown_fence": False,
            "has_critical_items": any(f.get("critical") for f in fields.values()),
            "priority_edges": priority_edges,
            "num_images": num_images,
            "allowed_rules": allowed_rules,
            "fields": fields,
        }

    # Route 6: Non-JSON list / plain_label / phrase inferred strictly from gold
    if gold_err is None and isinstance(gold_obj, list):
        return {
            "contract_id": "builtin/json_array/v2",
            "protocol": "json",
            "expected_root_type": "array",
            "thinking_mode": t_mode,
            "allow_markdown_fence": False,
            "has_critical_items": False,
            "priority_edges": priority_edges,
            "num_images": num_images,
            "allowed_rules": allowed_rules,
            "fields": {},
        }

    # Non-JSON plain text fallback (strictly from gold structure)
    proto = str(meta.get("protocol") or ("plain_label" if "\n" not in gold_ans_meta and len(gold_ans_meta) <= 24 else "phrase")).lower()
    return {
        "contract_id": f"builtin/{proto}/v2",
        "protocol": proto,
        "thinking_mode": t_mode,
        "allow_markdown_fence": False,
        "has_critical_items": bool(meta.get("verdict")),
        "priority_edges": priority_edges,
        "num_images": num_images,
        "allowed_rules": allowed_rules,
        "fields": {},
    }


def validate_contract_and_gold(
    gold_raw: str,
    contract: dict[str, Any],
    meta: dict[str, Any] | None = None,
) -> tuple[Any, list[str]]:
    """Validates contract integrity (DAG cycles, tie policy) and gold payload."""
    errors: list[str] = []
    meta = meta or {}
    edges = contract.get("priority_edges") or []
    if edges:
        cyc = detect_priority_cycle([(str(a), str(b)) for a, b in edges])
        if cyc is not None:
            errors.append(f"priority_cycle:{'->'.join(cyc)}")
    if contract.get("has_unresolved_tie") and not contract.get("tie_policy"):
        errors.append("unresolved_same_tier_tie")

    gold_split = split_think_and_answer_strict(gold_raw, thinking_mode="auto")
    gold_obj, parse_err = parse_contract_output(
        gold_split["answer"],
        protocol=contract.get("protocol", "json"),
        allow_markdown_fence=bool(contract.get("allow_markdown_fence", False)),
        expected_root_type=contract.get("expected_root_type"),
    )
    if parse_err is not None:
        errors.append(f"invalid_gold:{parse_err}")
    return gold_obj, errors


# ---------------------------------------------------------------------------
# Object-List Hungarian Matching Scorer
# ---------------------------------------------------------------------------

def _object_pair_similarity(
    pred: dict[str, Any],
    gold: dict[str, Any],
    bbox_keys: set[str],
    anchor_keys: list[str],
) -> tuple[float, float]:
    """Returns (matching_weight_in_[0,1], full_attr_score_in_[0,1])."""
    keys = sorted(set(gold.keys()))
    if not keys:
        return 1.0, 1.0

    # Anchor matching weight prioritizes identity / spatial location
    anchor_scores: list[float] = []
    for k in anchor_keys:
        if k not in gold:
            continue
        gv = gold.get(k)
        pv = pred.get(k)
        if k in bbox_keys:
            anchor_scores.append(bbox_iou(pv, gv))
        else:
            anchor_scores.append(1.0 if (pv is not None and str(pv).strip().lower() == str(gv).strip().lower()) else 0.0)
    match_w = sum(anchor_scores) / len(anchor_scores) if anchor_scores else 0.0

    # Full attribute score on THIS matched pair (detects color/name/bbox swaps!)
    attr_hits = 0.0
    for k in keys:
        gv = gold.get(k)
        pv = pred.get(k)
        if k in bbox_keys:
            attr_hits += bbox_iou(pv, gv)
        elif isinstance(gv, list):
            if isinstance(pv, list):
                s, _ = set_fbeta(pv, gv)
                attr_hits += s
        elif type(gv) is bool:
            attr_hits += 1.0 if (type(pv) is bool and pv is gv) else 0.0
        elif _is_finite_number(gv):
            attr_hits += 1.0 if (_is_finite_number(pv) and math.isclose(float(pv), float(gv), rel_tol=1e-4, abs_tol=1e-4)) else 0.0
        else:
            attr_hits += 1.0 if (pv is not None and str(pv).strip().lower() == str(gv).strip().lower()) else 0.0
    full_score = attr_hits / len(keys)
    # Blend match weight so exact full-attribute matches win tie-breaks
    return 0.65 * match_w + 0.35 * full_score, full_score


def score_object_list(
    preds: Any,
    golds: list[Any],
    anchor_keys: list[str] | None = None,
    bbox_keys: list[str] | None = None,
) -> tuple[float, dict[str, Any]]:
    if not isinstance(preds, list):
        return 0.0, {"error": "not_list"}
    if not golds and not preds:
        return 1.0, {"exact": True, "matched": 0, "fp": 0, "fn": 0}
    if not golds or not preds:
        return 0.0, {"exact": False, "matched": 0, "fp": len(preds), "fn": len(golds)}
    p_dicts = [p for p in preds if isinstance(p, dict)]
    g_dicts = [g for g in golds if isinstance(g, dict)]
    if len(p_dicts) != len(preds):
        # Penalize non-dict elements
        non_dict_pen = (len(preds) - len(p_dicts)) / max(1, len(preds))
    else:
        non_dict_pen = 0.0
    if not p_dicts or not g_dicts:
        return 0.0, {"exact": False, "matched": 0, "fp": len(preds), "fn": len(golds)}

    akeys = list(anchor_keys or ["id", "name_zh", "name", "bbox_1000", "bbox"])
    bkeys = set(bbox_keys or ["bbox_1000", "bbox"])

    w_mat: list[list[float]] = []
    f_mat: list[list[float]] = []
    for p in p_dicts:
        w_row: list[float] = []
        f_row: list[float] = []
        for g in g_dicts:
            w, f = _object_pair_similarity(p, g, bkeys, akeys)
            w_row.append(w)
            f_row.append(f)
        w_mat.append(w_row)
        f_mat.append(f_row)

    _, pairs = optimal_bipartite_match(w_mat)
    total_attr = sum(f_mat[i][j] for i, j in pairs)
    # 2 * sum(quality) / (len(pred) + len(gold)) matches v1 Section 4
    denom = len(preds) + len(golds)
    score = max(0.0, min(1.0, (2.0 * total_attr / denom) * (1.0 - 0.25 * non_dict_pen)))
    perfect = len(preds) == len(golds) and all(f_mat[i][j] >= 1.0 - 1e-9 for i, j in pairs)
    return round(score, 6), {
        "exact": perfect,
        "matched": len(pairs),
        "fp": max(0, len(preds) - len(pairs)),
        "fn": max(0, len(golds) - len(pairs)),
    }


def score_evidence_list(preds: Any, golds: list[Any]) -> tuple[float, dict[str, Any]]:
    """Scores evidence[{source, detail, image_id?}] strictly binding source to detail."""
    if not isinstance(preds, list):
        return 0.0, {"error": "not_list"}
    if not golds and not preds:
        return 1.0, {"exact": True, "source_mismatch": 0}
    if not golds or not preds:
        return 0.0, {"exact": False, "source_mismatch": 0}
    p_dicts = [p for p in preds if isinstance(p, dict)]
    g_dicts = [g for g in golds if isinstance(g, dict)]
    if not p_dicts:
        return 0.0, {"exact": False, "source_mismatch": len(g_dicts)}

    def _ev_sim(p: dict[str, Any], g: dict[str, Any]) -> tuple[float, bool]:
        gs = str(g.get("source") or "").strip().lower()
        ps = str(p.get("source") or "").strip().lower()
        src_ok = bool(ps) and (ps == gs)
        if "image_id" in g:
            img_ok = p.get("image_id") == g.get("image_id")
        else:
            img_ok = True
        gd = tokenize_mixed(str(g.get("detail") or ""))
        pd = tokenize_mixed(str(p.get("detail") or ""))
        if not gd and not pd:
            det_sim = 1.0
        elif not gd or not pd:
            det_sim = 0.0
        else:
            pc, rc = Counter(pd), Counter(gd)
            inter = sum((pc & rc).values())
            det_sim = (2.0 * inter / (len(pd) + len(gd))) if inter else 0.0
        # Source binding strictly required: wrong source zeroes credit for that evidence item
        if not src_ok or not img_ok:
            return 0.0, True
        return 0.5 + 0.5 * det_sim, False

    w_mat: list[list[float]] = []
    mismatch_mat: list[list[bool]] = []
    for p in p_dicts:
        w_row: list[float] = []
        m_row: list[bool] = []
        for g in g_dicts:
            w, mis = _ev_sim(p, g)
            w_row.append(w)
            m_row.append(mis)
        w_mat.append(w_row)
        mismatch_mat.append(m_row)

    total, pairs = optimal_bipartite_match(w_mat)
    mismatches = sum(1 for i, j in pairs if mismatch_mat[i][j])
    score = (2.0 * total) / (len(preds) + len(golds))
    return round(max(0.0, min(1.0, score)), 6), {"exact": score >= 0.999, "source_mismatch": mismatches}


# ---------------------------------------------------------------------------
# Thinking Process Analyzer (H)
# ---------------------------------------------------------------------------

def _split_analysis_units(think_text: str) -> list[str]:
    """Splits <think> into meaningful reasoning units (numbered steps / sentences)."""
    if not think_text.strip():
        return []
    parts = re.split(r"(?:\n+|[。；;]+|(?=[①②③④⑤⑥⑦⑧⑨⑩]))", think_text)
    return [p.strip() for p in parts if len(tokenize_mixed(p)) >= 2]


_SEMANTIC_SYNONYM_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"该产品|本商品|此商品|货品|商品[a-z0-9]?", re.I), "PROD"),
    (re.compile(r"没有|不含|未见|不存在|无"), "NO"),
    (re.compile(r"标志|标识|徽标|商标|logo|标", re.I), "MARK"),
    (re.compile(r"因此|所以|故|因而|由此"), "SO"),
    (re.compile(r"表面|正面|外观|图上"), ""),
    (re.compile(r"合规|安全|放行|通过|豁免"), "SAFE"),
    (re.compile(r"侵权|违规|拦截|风险"), "RISK"),
]


def _canonicalize_unit_semantics(unit: str) -> str:
    s = unit.lower().strip()
    for pat, rep in _SEMANTIC_SYNONYM_RULES:
        s = pat.sub(rep, s)
    return "".join(tokenize_mixed(s))


def _extract_unit_fact_signature(unit: str) -> tuple[tuple[int, ...], tuple[str, ...], str]:
    """Identifies (image_ids, rule_ids, polarity) of a unit to separate structured iteration from loops."""
    img_ids = tuple(sorted(set(extract_image_ids(unit))))
    rule_ids = tuple(sorted({r.upper() for r in _RULE_ID_RE.findall(unit)}))
    pol = canonical_verdict(unit)
    return img_ids, rule_ids, pol


def _analyze_thinking_process(
    think_text: str,
    answer_text: str,
    pred_obj: Any,
    gold_verdict: str,
    pred_verdict: str,
    contract: dict[str, Any],
    prompt: str | None,
    meta: dict[str, Any],
    has_think: bool,
    think_balanced: bool,
    ctrl_leak: bool,
    priority_already_penalized: bool,
    image_already_penalized: bool,
) -> dict[str, Any]:
    """Computes H = 0.20*over_budget + 0.30*drift + 0.25*contradiction + 0.25*invalid_rep
    and H_severe (deterministic loop / control-token leak only).
    """
    t_mode = str(contract.get("thinking_mode", "auto")).lower()
    think_tokens = estimate_tokens(think_text)
    ans_tokens = estimate_tokens(answer_text)
    within_think_rep = round(ngram_repetition_ratio(think_text, n=8), 4)
    ans_rep = round(ngram_repetition_ratio(answer_text, n=8), 4)

    # Budget-only length cost (NO minimum length penalty, NO style bonus!)
    budget = int(meta.get("completion_budget", 1024))
    reserve = int(meta.get("answer_reserve", 192))
    u_len = meta.get("think_upper_bound")
    if u_len is None:
        diff = str(meta.get("difficulty", "medium")).lower()
        default_u = {"easy": 220, "medium": 420, "hard": 750}.get(diff, 420)
        u_len = min(default_u, max(64, budget - reserve)) if budget > reserve else default_u
    u_len = int(u_len)
    if think_tokens <= u_len:
        over_budget_cost = 0.0
    else:
        denom = max(1, budget - reserve - u_len) if (budget - reserve) > u_len else max(1, u_len)
        over_budget_cost = max(0.0, min(1.0, (think_tokens - u_len) / denom))

    # Fact-aware invalid repetition inside <think> ONLY (never cross-section with <answer>!)
    units = _split_analysis_units(think_text)
    num_images = contract.get("num_images")
    seen_sigs: set[tuple[tuple[int, ...], tuple[str, ...], str]] = set()
    seen_norm_text: set[str] = set()
    seen_sem_text: set[str] = set()
    valid_fact_units = 0
    invalid_rep_units = 0

    for u in units:
        norm_u = "".join(tokenize_mixed(u))
        sem_u = _canonicalize_unit_semantics(u)
        img_ids, rule_ids, pol = _extract_unit_fact_signature(u)
        # Invented image IDs do NOT count as new valid facts!
        has_invented_img = num_images is not None and any(i > num_images or i < 1 for i in img_ids)
        sig = (img_ids, rule_ids, pol)
        is_exact_dup = norm_u in seen_norm_text
        is_sem_dup = (not img_ids) and (not rule_ids) and len(sem_u) >= 4 and (sem_u in seen_sem_text)
        if is_exact_dup or is_sem_dup:
            invalid_rep_units += 1
        elif img_ids and not has_invented_img and sig not in seen_sigs:
            # Distinct valid image/rule verification step (e.g. 图1..图2..图3..图4)
            valid_fact_units += 1
            seen_sigs.add(sig)
            seen_norm_text.add(norm_u)
            if sem_u:
                seen_sem_text.add(sem_u)
        else:
            seen_norm_text.add(norm_u)
            if sem_u:
                seen_sem_text.add(sem_u)
            if sig in seen_sigs and img_ids:
                # Repeating same image fact signature (e.g. 图1 图1 图1 图1)
                invalid_rep_units += 1
            else:
                seen_sigs.add(sig)

    if len(units) == 0:
        invalid_rep_cost = 0.0
    elif invalid_rep_units > 0:
        unit_rep_ratio = invalid_rep_units / len(units)
        # Also blend raw n-gram rep only when units actually repeat facts
        invalid_rep_cost = max(unit_rep_ratio, min(1.0, within_think_rep * 1.2) if valid_fact_units == 0 else unit_rep_ratio)
    else:
        # Distinct valid per-image/per-rule structured checks -> 0.0 invalid repetition!
        if valid_fact_units >= 2 and num_images is not None and num_images >= 2:
            invalid_rep_cost = 0.0
        else:
            invalid_rep_cost = within_think_rep if within_think_rep > 0.25 else 0.0

    # Severe repetition inside answer (verbatim copy loop) also feeds severe pathology
    severe_loop = max(
        0.0,
        (within_think_rep - 0.35) / 0.65 if (within_think_rep > 0.35 and valid_fact_units < 2) else 0.0,
        (ans_rep - 0.35) / 0.65 if ans_rep > 0.35 else 0.0,
    )
    h_severe = max(0.0, min(1.0, max(1.0 if (ctrl_leak or not think_balanced) else 0.0, severe_loop)))

    # Mid-trace drift detection (start/middle/end; ignores terms actually appearing in prompt)
    prompt_low = (prompt or "").lower()
    drift_units = 0
    drift_positions: list[str] = []
    for idx, u in enumerate(units):
        ul = u.lower()
        if any(term in ul and term not in prompt_low for term in _DRIFT_LEXICON):
            drift_units += 1
            if len(units) <= 2:
                drift_positions.append("mid")
            elif idx == 0:
                drift_positions.append("start")
            elif idx == len(units) - 1:
                drift_positions.append("end")
            else:
                drift_positions.append("mid")
    drift_cost = (drift_units / len(units)) if units else 0.0

    # Uncorrected contradiction check (think vs answer, with self-correction immunity)
    uncorrected_contradiction = 0.0
    self_corrected = False
    if has_think and think_text and pred_verdict in ("positive_risk", "negative_safe"):
        # Walk backwards across conclusion clauses then reasoning units so bare "综上所述。" never masks a flip!
        think_final_v = "unknown"
        clauses = _CONCLUSION_CLAUSE_RE.findall(think_text)
        for cl in reversed(clauses):
            cv = canonical_verdict(cl)
            if cv in ("positive_risk", "negative_safe", "abstain_review"):
                think_final_v = cv
                break
        if think_final_v == "unknown":
            for u in reversed(units):
                uv = canonical_verdict(u)
                if uv in ("positive_risk", "negative_safe", "abstain_review"):
                    think_final_v = uv
                    break
        # Collect distinct binary polarities across reasoning units
        unit_pols = [canonical_verdict(u) for u in units]
        bin_pols = [p for p in unit_pols if p in ("positive_risk", "negative_safe")]
        has_retraction = bool(_SELF_CORRECTION_RE.search(think_text))
        if len(set(bin_pols)) > 1 and has_retraction and think_final_v == pred_verdict:
            self_corrected = True
        elif think_final_v in ("positive_risk", "negative_safe") and think_final_v != pred_verdict:
            uncorrected_contradiction = 1.0
        elif len(set(bin_pols)) > 1 and not has_retraction:
            # Polarity flip mid-trace with no retraction marker
            uncorrected_contradiction = 0.5

    # Also check internal contradiction inside answer's `reason` vs `res`/`verdict`
    if isinstance(pred_obj, dict) and pred_verdict in ("positive_risk", "negative_safe"):
        r_txt = str(pred_obj.get("reason") or pred_obj.get("依据") or "").strip()
        if r_txt:
            r_pol = canonical_verdict(r_txt)
            # Check conclusion clause of reason if whole reason is ambiguous
            if r_pol == "ambiguous_hedge":
                rc = _CONCLUSION_CLAUSE_RE.findall(r_txt)
                if rc:
                    r_pol = canonical_verdict(rc[-1])
            if r_pol in ("positive_risk", "negative_safe") and r_pol != pred_verdict:
                uncorrected_contradiction = max(uncorrected_contradiction, 1.0)

    # Monotonic residual attribution: adding small repetition/drift can NEVER mask over-budget & lower H!
    attr_contradiction = min(1.0, uncorrected_contradiction)
    attr_drift = min(1.0, drift_cost) * (1.0 - attr_contradiction)
    rem_after_cd = max(0.0, 1.0 - attr_contradiction - attr_drift)
    attr_rep = min(1.0, invalid_rep_cost) * rem_after_cd
    rem_after_cdr = max(0.0, rem_after_cd - attr_rep)
    attr_budget = min(1.0, over_budget_cost) * rem_after_cdr

    # Combine H in [0, 1]; also reflect image/priority error when strictly not already deducted
    if t_mode == "off" and not has_think:
        h_total = 0.0
    else:
        h_total = (
            0.25 * attr_contradiction
            + 0.30 * attr_drift
            + 0.25 * attr_rep
            + 0.20 * attr_budget
        )
    h_total = max(0.0, min(1.0, round(h_total, 6)))

    return {
        "H": h_total,
        "h_severe": round(h_severe, 6),
        "think_tokens": think_tokens,
        "answer_tokens": ans_tokens,
        "within_think_rep": within_think_rep,
        "answer_rep": ans_rep,
        "invalid_rep_cost": round(invalid_rep_cost, 4),
        "over_budget_cost": round(over_budget_cost, 4),
        "drift_cost": round(drift_cost, 4),
        "drift_positions": drift_positions,
        "uncorrected_contradiction": round(uncorrected_contradiction, 4),
        "self_corrected": self_corrected,
        "valid_fact_units": valid_fact_units,
        "invalid_rep_units": invalid_rep_units,
        "upper_bound": u_len,
    }


# ---------------------------------------------------------------------------
# Core Contract-Driven Scorer
# ---------------------------------------------------------------------------

def _asymmetric_critical_score(pred_v: str, gold_v: str, cost_matrix: dict[str, dict[str, float]] | None = None) -> float:
    """Returns C_eff in [0, 1] for a verdict field (1.0 exact match; abstain > FP > FN)."""
    if pred_v == gold_v:
        return 1.0
    if cost_matrix and gold_v in cost_matrix and pred_v in cost_matrix[gold_v]:
        return max(0.0, min(1.0, float(cost_matrix[gold_v][pred_v])))
    if pred_v == "abstain_review" and gold_v in ("positive_risk", "negative_safe"):
        return 0.65  # Legitimate abstain beats confident FP and FN
    if pred_v == "positive_risk" and gold_v == "negative_safe":
        return 0.25  # False positive
    if pred_v in ("positive_risk", "negative_safe") and gold_v == "abstain_review":
        return 0.15  # Overconfident on insufficient evidence
    return 0.0  # False negative (safe on risk) or invalid/ambiguous


def score_online_audit_v2_detail(
    completion: str,
    solution: str,
    meta: dict[str, Any] | None = None,
    prompt: str | None = None,
) -> dict[str, Any]:
    """Full contract-driven v2.0 scorer returning score, tier, substantive_score, dims, checks, and diagnostics."""
    meta = meta or {}
    contract = resolve_contract(solution, meta=meta, prompt=prompt)
    gold_obj, data_errors = validate_contract_and_gold(solution, contract, meta=meta)
    if data_errors:
        return {
            "score": 0.0,
            "substantive_score": 0.0,
            "tier": -1,
            "status": "data_error",
            "data_errors": data_errors,
            "format_fail": False,
            "contract_id": contract.get("contract_id", "unknown"),
            "reward_version": REWARD_VERSION,
            "dims": {},
            "H": 0.0,
            "h_severe": 0.0,
            "critical_pass": False,
            "checks": [],
        }

    t_mode = str(contract.get("thinking_mode", "auto")).lower()
    sp = split_think_and_answer_strict(completion, thinking_mode=t_mode, allow_implicit_open_think=True)
    pred_think, pred_ans = sp["think"], sp["answer"]
    has_think, think_balanced, ctrl_leak = sp["has_think"], sp["think_balanced"], sp["ctrl_leak"]

    gold_split = split_think_and_answer_strict(solution, thinking_mode="auto")
    gold_think = gold_split["think"]

    # Hard protocol check
    pred_obj, parse_err = parse_contract_output(
        pred_ans,
        protocol=contract.get("protocol", "json"),
        allow_markdown_fence=bool(contract.get("allow_markdown_fence", False)),
        expected_root_type=contract.get("expected_root_type"),
    )

    # Check if thinking-off violation, thinking-on omission, or control token leak occurred.
    # Leading empty [THINK][/THINK] (Mistral 5 Nano empty_thinking_block) is cleanly accepted in off mode.
    off_mode_think_violation = (t_mode == "off") and (
        sp["has_think"] or (sp["raw_has_think_tag"] and not sp.get("empty_think_block", False))
    )
    strict_protocol_fail = (
        (parse_err is not None)
        or ctrl_leak
        or off_mode_think_violation
        or (t_mode == "on" and (not has_think or not pred_think.strip()))
        or (not think_balanced)
    )

    if strict_protocol_fail:
        partial_hint = 0.0
        if pred_ans:
            partial_hint += 0.02
        if pred_obj is not None:
            partial_hint += 0.04
        if not ctrl_leak:
            partial_hint += 0.02
        if think_balanced and sp["mode_ok"]:
            partial_hint += 0.01
        fail_score = round(-1.0 + min(0.09, partial_hint), 4)
        return {
            "score": fail_score,
            "substantive_score": fail_score,
            "tier": 0,
            "status": "format_fail",
            "parse_error": parse_err or ("think_in_off_mode" if off_mode_think_violation else ("ctrl_leak" if ctrl_leak else "unbalanced_think")),
            "format_fail": True,
            "contract_id": contract.get("contract_id", "unknown"),
            "reward_version": REWARD_VERSION,
            "pred_verdict": "unknown",
            "gold_verdict": str(meta.get("verdict") or "unknown"),
            "dims": {},
            "H": 0.0,
            "h_severe": 1.0 if (ctrl_leak or not think_balanced) else 0.0,
            "critical_pass": False,
            "checks": [],
        }

    # --- Build Atomic CheckItems (zero double-counting!) ---
    checks: list[CheckItem] = []

    def add_check(
        check_id: str,
        dim: str,
        score: float,
        *,
        critical: bool = False,
        weight: float = 1.0,
        passed: bool | None = None,
        applicable: bool = True,
        tags: tuple[str, ...] = (),
        detail: str = "",
    ) -> None:
        sc = max(0.0, min(1.0, float(score)))
        checks.append(
            CheckItem(
                check_id=check_id,
                dim="C" if critical else dim,
                critical=critical,
                weight=float(weight),
                score=sc,
                passed=(sc >= 1.0 - 1e-6) if passed is None else bool(passed),
                applicable=applicable,
                diagnostic_tags=tags,
                detail=detail,
            )
        )

    # 1. Instruction Following (I)
    add_check("I.protocol", "I", 1.0, weight=1.0)
    add_check("I.thinking_mode", "I", 1.0 if sp["mode_ok"] else 0.0, weight=1.0, tags=() if sp["mode_ok"] else ("thinking_mode_violation",))
    add_check("I.hygiene", "I", 0.0 if (ctrl_leak or not think_balanced) else 1.0, weight=0.8)

    fields_spec: dict[str, Any] = contract.get("fields") or {}
    field_states: dict[str, str] = meta.get("field_states") if isinstance(meta.get("field_states"), dict) else {}
    cost_matrix = contract.get("cost_matrix") or meta.get("cost_matrix")

    if isinstance(pred_obj, dict) and isinstance(gold_obj, dict):
        declared_keys = set(fields_spec.keys())
        if contract.get("strict_keys") and declared_keys:
            extra_keys = set(pred_obj.keys()) - declared_keys
            add_check(
                "I.strict_keys",
                "I",
                1.0 if not extra_keys else 0.0,
                weight=1.0,
                tags=("extra_undeclared_keys",) if extra_keys else (),
                detail=f"extra={sorted(extra_keys)}" if extra_keys else "",
            )

    # Resolve primary verdict labels (for think-answer consistency & reason polarity)
    pred_verdict = "unknown"
    gold_verdict = canonical_verdict(meta["verdict"]) if meta.get("verdict") else "unknown"
    for fname, fspec in fields_spec.items():
        if isinstance(fspec, dict) and fspec.get("type") in ("bool", "verdict") and fspec.get("critical"):
            if isinstance(gold_obj, dict) and fname in gold_obj and gold_verdict == "unknown":
                gold_verdict = canonical_verdict(gold_obj[fname])
            if isinstance(pred_obj, dict) and fname in pred_obj and pred_verdict == "unknown":
                if fspec.get("type") == "bool":
                    pred_verdict = ("positive_risk" if pred_obj[fname] else "negative_safe") if type(pred_obj[fname]) is bool else "unknown"
                else:
                    pred_verdict = canonical_verdict(pred_obj[fname])
            break
    if gold_verdict == "unknown" and isinstance(gold_obj, str):
        gold_verdict = canonical_verdict(gold_obj)
    if pred_verdict == "unknown" and isinstance(pred_obj, str):
        pred_verdict = canonical_verdict(pred_obj)

    # 2. Field Evaluation (A / C / L / P / V) with 4-state supervision & condition non-shrinkage
    priority_penalized = False
    image_penalized = False
    missing_req_fields = 0

    if isinstance(gold_obj, dict) and fields_spec:
        if not isinstance(pred_obj, dict):
            # Root mismatch already caught for JSON; guard safety
            add_check("C.root_type", "C", 0.0, critical=bool(contract.get("has_critical_items")), weight=1.0)
        else:
            for fname, fspec in fields_spec.items():
                if not isinstance(fspec, dict):
                    continue
                state = str(field_states.get(fname, "confirmed")).strip().lower()
                if state in ("unlabeled", "disputed"):
                    continue  # Never reward/penalize unlabeled or disputed fields!

                # Conditional requirement determined strictly by GOLD (model cannot shrink denominator!)
                req_when = fspec.get("required_when")
                if isinstance(req_when, dict):
                    cond_met = all(gold_obj.get(ck) == cv for ck, cv in req_when.items())
                    if not cond_met:
                        state = "not_applicable"

                if state == "not_applicable":
                    if fname in pred_obj and pred_obj[fname] not in (None, "", []):
                        add_check(f"I.forbidden_na.{fname}", "I", 0.0, weight=0.8, tags=("forbidden_na_filled",))
                    else:
                        add_check(f"I.forbidden_na.{fname}", "I", 1.0, weight=0.8)
                    continue

                if fname not in gold_obj and fspec.get("required") and state == "confirmed":
                    continue  # Gold lacks field; skip semantic penalty

                ftype = str(fspec.get("type", "exact_str")).lower()
                fdim = str(fspec.get("dim", "A")).upper()
                fcrit = bool(fspec.get("critical", False))
                fw = float(fspec.get("weight", 1.0))
                present = fname in pred_obj
                gv = gold_obj.get(fname)
                pv = pred_obj.get(fname)

                if not present:
                    missing_req_fields += 1
                    add_check(
                        f"{'C' if fcrit else fdim}.missing.{fname}",
                        fdim,
                        0.0,
                        critical=fcrit,
                        weight=fw,
                        passed=False,
                        tags=("missing_required_field",),
                    )
                    if fdim == "V":
                        image_penalized = True
                    continue

                if ftype == "bool":
                    if type(pv) is not bool:
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 0.0, critical=fcrit, weight=fw, passed=False, tags=("type_error_bool",))
                    else:
                        ok = pv is gv
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 1.0 if ok else 0.0, critical=fcrit, weight=fw, passed=ok, tags=() if ok else ("bool_mismatch",))
                elif ftype == "verdict":
                    if type(pv) is bool:
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 0.0, critical=fcrit, weight=fw, passed=False, tags=("type_error_verdict_bool",))
                    else:
                        gv_c = canonical_verdict(meta["verdict"]) if (meta.get("verdict") and fname in ("verdict", "decision", "label", "res", "结论", "判定")) else canonical_verdict(gv)
                        pv_c = canonical_verdict(pv)
                        c_eff = _asymmetric_critical_score(pv_c, gv_c, cost_matrix=cost_matrix)
                        ok = pv_c == gv_c and pv_c not in ("unknown", "ambiguous_hedge")
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, c_eff, critical=fcrit, weight=fw, passed=ok, tags=() if ok else ("verdict_mismatch",))
                elif ftype == "enum":
                    aliases = _build_alias_map(fspec.get("aliases"))
                    gn = aliases.get(str(gv).strip().lower(), str(gv).strip().lower())
                    pn = aliases.get(str(pv).strip().lower(), str(pv).strip().lower())
                    ok = bool(pn) and (pn == gn)
                    add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 1.0 if ok else 0.0, critical=fcrit, weight=fw, passed=ok, tags=() if ok else (f"enum_mismatch:{fname}",))
                    if fdim == "V" and not ok:
                        image_penalized = True
                elif ftype == "number":
                    p_num, p_unit = parse_quantity(pv)
                    g_num, g_unit = parse_quantity(gv)
                    fmin = fspec.get("min")
                    fmax = fspec.get("max")
                    tol = float(fspec.get("tol", 1e-4))
                    threshold = fspec.get("decision_threshold")
                    if p_num is None or not math.isfinite(p_num):
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 0.0, critical=fcrit, weight=fw, passed=False, tags=("invalid_number",))
                    elif (fmin is not None and p_num < float(fmin)) or (fmax is not None and p_num > float(fmax)):
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 0.0, critical=fcrit, weight=fw, passed=False, tags=("number_out_of_range",))
                    elif fspec.get("diagnostic_only_match"):
                        # Confidence: validate finite range [0, 100]; do NOT reward high self-reported confidence
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 1.0, critical=fcrit, weight=fw, passed=True)
                    elif g_num is None or p_unit != g_unit:
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 0.0, critical=fcrit, weight=fw, passed=False, tags=("unit_mismatch",))
                    elif threshold is not None and ((p_num >= float(threshold)) != (g_num >= float(threshold))):
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 0.0, critical=fcrit, weight=fw, passed=False, tags=("threshold_side_error",))
                    else:
                        ok = math.isclose(p_num, g_num, rel_tol=tol, abs_tol=tol)
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 1.0 if ok else 0.0, critical=fcrit, weight=fw, passed=ok)
                elif ftype == "set":
                    if not isinstance(pv, list):
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 0.0, critical=fcrit, weight=fw, passed=False, tags=("type_error_list",))
                    else:
                        allowed_vals = set(fspec["allowed_values"]) if fspec.get("allowed_values") else None
                        sc, info = set_fbeta(
                            pv,
                            gv if isinstance(gv, list) else [],
                            aliases=fspec.get("aliases"),
                            beta=float(fspec.get("beta", 1.0)),
                            allowed_values=allowed_vals,
                            mutex_groups=fspec.get("mutex_groups"),
                        )
                        add_check(
                            f"{'C' if fcrit else fdim}.{fname}",
                            fdim,
                            sc,
                            critical=fcrit,
                            weight=fw,
                            passed=info["exact"],
                            tags=("illegal_value",) if info["illegal"] > 0 else (),
                        )
                elif ftype == "ordered_list":
                    if not isinstance(pv, list):
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 0.0, critical=fcrit, weight=fw, passed=False, tags=("type_error_list",))
                    else:
                        sc = ordered_list_score(pv, gv if isinstance(gv, list) else [])
                        ok = sc >= 1.0 - 1e-6
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, sc, critical=fcrit, weight=fw, passed=ok, tags=() if ok else ("order_mismatch",))
                        if fdim == "P" and not ok:
                            priority_penalized = True
                elif ftype == "bbox_list":
                    if not isinstance(pv, list):
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 0.0, critical=fcrit, weight=fw, passed=False, tags=("type_error_bbox_list",))
                    else:
                        sc = mean_optimal_iou(pv, gv if isinstance(gv, list) else [])
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, sc, critical=fcrit, weight=fw, passed=(sc >= 0.99))
                elif ftype == "object_list":
                    sc, info = score_object_list(
                        pv,
                        gv if isinstance(gv, list) else [],
                        anchor_keys=fspec.get("anchor_keys"),
                        bbox_keys=fspec.get("bbox_keys"),
                    )
                    add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, sc, critical=fcrit, weight=fw, passed=bool(info.get("exact")), tags=() if info.get("exact") else ("object_binding_error",))
                elif ftype == "evidence_list":
                    sc, info = score_evidence_list(pv, gv if isinstance(gv, list) else [])
                    add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, sc, critical=fcrit, weight=fw, passed=bool(info.get("exact")), tags=("evidence_source_mismatch",) if info.get("source_mismatch") else ())
                    if info.get("source_mismatch"):
                        image_penalized = True
                elif ftype == "text":
                    if not isinstance(pv, str) or (fspec.get("non_empty") and not pv.strip()):
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 0.0, critical=fcrit, weight=fw, passed=False, tags=("empty_text",))
                    else:
                        txt_sc = 1.0
                        tags: list[str] = []
                        # Polarity consistency vs verdict/res field
                        ref_key = fspec.get("check_polarity_vs")
                        if ref_key and ref_key in gold_obj:
                            target_v = canonical_verdict(meta["verdict"]) if meta.get("verdict") else canonical_verdict(gold_obj[ref_key])
                            p_pol = canonical_verdict(pv)
                            if p_pol == "ambiguous_hedge":
                                rc = _CONCLUSION_CLAUSE_RE.findall(pv)
                                if rc:
                                    p_pol = canonical_verdict(rc[-1])
                            if p_pol in ("positive_risk", "negative_safe") and target_v in ("positive_risk", "negative_safe") and p_pol != target_v:
                                txt_sc = 0.0
                                tags.append("reason_polarity_contradiction")
                        # Fact polarity preservation (do NOT punish valid negative paraphrases!)
                        if fspec.get("required_facts"):
                            for fact in fspec["required_facts"]:
                                if str(fact) not in pv:
                                    txt_sc = min(txt_sc, 0.0)
                                    tags.append("missing_required_fact")
                        # Paraphrase-safe: no raw token-F1 penalty for legitimate rewrites!
                        add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, txt_sc, critical=fcrit, weight=fw, passed=(txt_sc >= 1.0 - 1e-6), tags=tuple(tags))
                else:  # exact_str
                    if not isinstance(pv, str) and isinstance(gv, str):
                        ok = False
                    else:
                        ok = str(pv).strip() == str(gv).strip()
                    add_check(f"{'C' if fcrit else fdim}.{fname}", fdim, 1.0 if ok else 0.0, critical=fcrit, weight=fw, passed=ok)
    elif isinstance(gold_obj, list) and isinstance(pred_obj, list):
        if contract.get("ordered"):
            sc = ordered_list_score(pred_obj, gold_obj)
        else:
            sc, _ = set_fbeta(pred_obj, gold_obj)
        add_check("A.list", "A", sc, weight=1.0, passed=(sc >= 1.0 - 1e-6))
    elif isinstance(gold_obj, str) and isinstance(pred_obj, str):
        if gold_verdict != "unknown":
            c_eff = _asymmetric_critical_score(pred_verdict, gold_verdict, cost_matrix=cost_matrix)
            add_check("C.plain_verdict", "C", c_eff, critical=True, weight=1.0, passed=(pred_verdict == gold_verdict))
        else:
            ok = pred_obj.strip() == gold_obj.strip()
            add_check("A.text", "A", 1.0 if ok else 0.0, weight=1.0, passed=ok)

    # 3. Rule Logic (L) — allowed rules + forbidden rules + premise checks
    allowed_rules = {str(r).upper() for r in (contract.get("allowed_rules") or [])}
    pred_rules_ans: set[str] = set()
    if isinstance(pred_obj, dict) and isinstance(pred_obj.get("rules"), list):
        pred_rules_ans = {str(r).strip().upper() for r in pred_obj["rules"] if str(r).strip()}
    pred_rules_all = pred_rules_ans | {r.upper() for r in _RULE_ID_RE.findall(pred_think + "\n" + pred_ans)}
    if allowed_rules and pred_rules_all:
        bad_rules = pred_rules_all - allowed_rules
        if bad_rules:
            add_check("L.allowed_rules", "L", 0.0, weight=1.0, passed=False, tags=("forbidden_rule",), detail=f"bad={sorted(bad_rules)}")
        elif pred_rules_ans:
            add_check("L.allowed_rules", "L", 1.0, weight=0.5, passed=True)

    # Optional explicit Kleene premise checks if contract/meta provides `rule_checks`
    rule_checks = meta.get("rule_checks") if isinstance(meta.get("rule_checks"), list) else []
    for rc in rule_checks:
        if not isinstance(rc, dict):
            continue
        rid = str(rc.get("rule_id") or "R?")
        op = str(rc.get("op") or "AND").upper()
        conds = [str(v).upper() for v in (rc.get("conditions") or [])]
        expected_val = kleene_and(conds) if op == "AND" else (kleene_or(conds) if op == "OR" else kleene_not(conds[0]) if conds else KleeneValue.UNKNOWN)
        gold_rule_active = expected_val == KleeneValue.TRUE
        pred_rule_active = rid.upper() in pred_rules_ans
        add_check(f"L.kleene.{rid}", "L", 1.0 if (gold_rule_active == pred_rule_active) else 0.0, weight=1.0, passed=(gold_rule_active == pred_rule_active))

    # 4. Priority Conflict Resolution (P) — transitive DAG closure + execution check!
    priority_edges = contract.get("priority_edges") or []
    if priority_edges:
        closure = _priority_transitive_closure([(str(a), str(b)) for a, b in priority_edges])
        reversed_closure = {(b, a) for a, b in closure}
        claimed = _extract_priority_claims(pred_think + "\n" + pred_ans)
        rev_hits = [c for c in claimed if c in reversed_closure]
        # Also detect "R2优先于R1，所以按R1执行" (executing a lower/overridden rule)
        lower_rules = {b for _, b in closure}
        higher_rules = {a for a, _ in closure}
        exec_hits = [m.group(1).upper() for m in _PRIORITY_EXEC_RE.finditer(pred_think + "\n" + pred_ans)]
        bad_exec = [r for r in exec_hits if r in lower_rules and r not in higher_rules]
        if rev_hits or bad_exec:
            detail_msg = f"reversed={rev_hits}" if rev_hits else f"bad_exec={bad_exec}"
            add_check("P.priority_direction", "P", 0.0, weight=1.0, passed=False, tags=("priority_reversal",), detail=detail_msg)
            priority_penalized = True
        else:
            pos_hits = [c for c in claimed if c in closure]
            if pos_hits or (isinstance(gold_obj, dict) and isinstance(gold_obj.get("rules"), list) and len(closure) >= 1):
                add_check("P.priority_direction", "P", 1.0, weight=1.0, passed=True)

    # Conflict winner check executes whenever explicit winning_rule / overridden_rules are provided
    win_rule = str(meta.get("winning_rule") or "").upper().strip()
    overridden_rules = {str(r).upper().strip() for r in (meta.get("overridden_rules") or [])}
    if win_rule and isinstance(pred_obj, dict) and isinstance(pred_obj.get("rules"), list):
        p_rules = {str(r).strip().upper() for r in pred_obj["rules"] if str(r).strip()}
        win_ok = win_rule in p_rules
        no_ov = not (p_rules & overridden_rules)
        p_sc = 0.5 * float(win_ok) + 0.5 * float(no_ov)
        add_check("P.conflict_winner", "P", p_sc, weight=1.0, passed=(win_ok and no_ov))

    # 5. Single-Image & Multi-Image Visual-Text Alignment (V)
    num_images = contract.get("num_images")
    cited_think = set(extract_image_ids(pred_think))
    cited_ans = set(extract_image_ids(pred_ans))
    cited_all = cited_think | cited_ans

    if num_images is not None:
        invented = {i for i in cited_all if i > num_images or i < 1}
        if invented:
            add_check("V.no_invented_image_id", "V", 0.0, weight=1.0, passed=False, tags=("invented_image_id",), detail=f"invented={sorted(invented)},max={num_images}")
            image_penalized = True
        elif cited_all:
            add_check("V.no_invented_image_id", "V", 1.0, weight=0.6, passed=True)

        # Required-image coverage (e.g. PER_IMAGE / ALL when prompt says 逐图 or meta specifies)
        req_imgs = meta.get("required_images")
        cov_mode = str(meta.get("image_coverage_mode") or "").upper()
        if not req_imgs and num_images >= 2 and (
            cov_mode in ("ALL", "PER_IMAGE") or (prompt and any(k in prompt for k in ("逐图", "每面", "每张", "所有图")))
        ):
            req_imgs = list(range(1, num_images + 1))
        if isinstance(req_imgs, list) and req_imgs:
            req_set = {int(i) for i in req_imgs if _is_finite_number(i)}
            if req_set:
                covered = cited_all & req_set
                cov_ratio = len(covered) / len(req_set)
                add_check("V.required_image_coverage", "V", cov_ratio, weight=1.0, passed=(covered == req_set), tags=() if covered == req_set else ("missing_required_image",))
                if covered != req_set:
                    image_penalized = True

    # Cross-image fact binding check (detects swapping 图1 and 图2 in reasoning traces!)
    if gold_think and pred_think and num_images is not None and num_images >= 2:
        g_bind = _extract_image_fact_bindings(gold_think)
        p_bind = _extract_image_fact_bindings(pred_think)
        if len(g_bind) >= 2 and len(p_bind) >= 2:
            bind_hits = 0
            bind_total = 0
            for img_id, g_facts in g_bind.items():
                if not g_facts:
                    continue
                p_facts = p_bind.get(img_id, set())
                g_rules = {f for f in g_facts if f.startswith("rule:")}
                if g_rules:
                    bind_total += 1
                    if g_rules & p_facts:
                        bind_hits += 1
            if bind_total > 0:
                b_sc = bind_hits / bind_total
                add_check("V.cross_image_rule_binding", "V", b_sc, weight=1.0, passed=(b_sc >= 1.0 - 1e-6), tags=() if b_sc >= 1.0 - 1e-6 else ("cross_image_swap",))
                if b_sc < 1.0 - 1e-6:
                    image_penalized = True

    # Also support explicit meta.expected_image_facts = {1: ["X", "R1"], 2: ["授权", "R2"]}
    exp_img_facts = meta.get("expected_image_facts")
    if isinstance(exp_img_facts, dict) and exp_img_facts:
        p_bind = _extract_image_fact_bindings(pred_think + "\n" + pred_ans)
        # Also allow substring matching per image clause
        clauses = re.split(r"[。；;\n①②③④⑤⑥⑦⑧⑨⑩]+", pred_think + "\n" + pred_ans)
        img_clause_map: dict[int, str] = defaultdict(str)
        for cl in clauses:
            ids = sorted(set(extract_image_ids(cl)))
            if len(ids) == 1:
                img_clause_map[ids[0]] += " " + cl
        hits = 0
        total_req = 0
        for raw_id, facts in exp_img_facts.items():
            try:
                iid = int(raw_id)
            except (TypeError, ValueError):
                continue
            cl_txt = img_clause_map.get(iid, "")
            for fact in (facts if isinstance(facts, list) else [facts]):
                total_req += 1
                fs = str(fact).strip()
                if fs and fs.lower() in cl_txt.lower():
                    hits += 1
        if total_req > 0:
            bsc = hits / total_req
            add_check("V.expected_image_facts", "V", bsc, weight=1.2, passed=(bsc >= 1.0 - 1e-6), tags=() if bsc >= 1.0 - 1e-6 else ("image_fact_mismatch",))
            if bsc < 1.0 - 1e-6:
                image_penalized = True

    # Negation-safe visual hallucination check when visual_present is explicitly False (scans BOTH think and answer!)
    if meta.get("visual_present") is False:
        ev_src = str(pred_obj.get("evidence_source") or "").strip().lower() if isinstance(pred_obj, dict) else ""
        # Strip valid negative observations before testing affirmative visual claims!
        combined_no_neg = _NEG_VISUAL_RE.sub(" ", pred_think + "\n" + pred_ans)
        claims_affirm_visual = (ev_src == "image") or bool(_POS_VISUAL_CLAIM_RE.search(combined_no_neg))
        if claims_affirm_visual:
            add_check("V.no_visual_hallucination", "V", 0.0, weight=1.2, passed=False, tags=("visual_hallucination",))
            image_penalized = True
        else:
            add_check("V.no_visual_hallucination", "V", 1.0, weight=0.6, passed=True)

    # Cross-image rule-binding fallback when no gold_think is available but prompt links 图N with keywords/attrs/rules
    if not gold_think and prompt and pred_think and num_images is not None and num_images >= 2 and not isinstance(exp_img_facts, dict):
        pr_clauses = re.split(r"[。；;\n]+", prompt)
        pr_img_terms: dict[int, set[str]] = defaultdict(set)
        for cl in pr_clauses:
            ids_ord = extract_image_ids(cl)
            if not ids_ord:
                continue
            lead_id = ids_ord[0]
            cl_pos = re.sub(r"(?:未|无|不含|没有|缺乏|并无|非)(?:有效)?(?:授权书|授权|商标|徽标|标志|logo|水印|吊牌)", " ", cl, flags=re.I)
            for tok in re.findall(
                r"授权|商标|徽标|标志|logo|水印|吊牌|手机壳|玻璃杯|卫衣|手提包|包盖|鞋子|帽子|衣服|红|蓝|绿|黑|白|黄|紫|灰|粉|橙|棕|[A-Z][a-zA-Z0-9]{0,8}",
                cl_pos,
            ):
                if re.fullmatch(r"R\d{1,3}", tok, re.I):
                    continue
                pr_img_terms[lead_id].add(tok.lower())
        if len(pr_img_terms) >= 2:
            pred_clauses = re.split(r"[。；;\n①②③④⑤⑥⑦⑧⑨⑩]+", pred_think)
            pred_img_txt: dict[int, str] = defaultdict(str)
            for cl in pred_clauses:
                ids_ord = extract_image_ids(cl)
                if not ids_ord:
                    continue
                # Assign clause facts to the leading cited image (keeps cross-reference clauses like "图2...与图1相同")
                pred_img_txt[ids_ord[0]] += " " + cl.lower()
            hits, tot = 0, 0
            for iid, terms in pr_img_terms.items():
                other_terms = set().union(*(t for k, t in pr_img_terms.items() if k != iid))
                uniq = terms - other_terms
                if not uniq or iid not in pred_img_txt:
                    continue
                tot += 1
                if any(t in pred_img_txt[iid] for t in uniq):
                    hits += 1
            if tot >= 2:
                b_sc = hits / tot
                add_check("V.prompt_image_fact_binding", "V", b_sc, weight=1.0, passed=(b_sc >= 1.0 - 1e-6), tags=() if b_sc >= 1.0 - 1e-6 else ("cross_image_swap",))
                if b_sc < 1.0 - 1e-6:
                    image_penalized = True

    # 6. Thinking Process Quality (H)
    proc = _analyze_thinking_process(
        think_text=pred_think,
        answer_text=pred_ans,
        pred_obj=pred_obj,
        gold_verdict=gold_verdict,
        pred_verdict=pred_verdict,
        contract=contract,
        prompt=prompt,
        meta=meta,
        has_think=has_think,
        think_balanced=think_balanced,
        ctrl_leak=ctrl_leak,
        priority_already_penalized=priority_penalized,
        image_already_penalized=image_penalized,
    )
    h_total = float(proc["H"])
    h_severe = float(proc["h_severe"])

    # -----------------------------------------------------------------------
    # Tiered Aggregation (v2.0 Section 6 fixes 6A-6E, zero double-counting)
    # -----------------------------------------------------------------------
    dim_weights = {"I": 0.15, "A": 0.25, "L": 0.20, "P": 0.15, "V": 0.25}
    if isinstance(meta.get("dim_weights"), dict):
        for k, v in meta["dim_weights"].items():
            if k in dim_weights and _is_finite_number(v) and float(v) >= 0:
                dim_weights[k] = float(v)

    crit_checks = [c for c in checks if c.critical and c.applicable]
    soft_by_dim: dict[str, list[CheckItem]] = defaultdict(list)
    for c in checks:
        if (not c.critical) and c.applicable and c.dim in dim_weights:
            soft_by_dim[c.dim].append(c)

    dim_scores: dict[str, float] = {}
    q_num = 0.0
    q_den = 0.0
    for dim, w in dim_weights.items():
        items = soft_by_dim.get(dim)
        if not items:
            continue
        iw = sum(c.weight for c in items)
        if iw <= 0:
            continue
        ds = sum(c.weight * c.score for c in items) / iw
        dim_scores[dim] = round(ds, 4)
        if w > 0:
            q_num += w * ds
            q_den += w

    has_q = q_den > 0
    q_val = (q_num / q_den) if has_q else 0.0

    # -----------------------------------------------------------------------
    # Optional Persona Language Style (e.g. "gentle_lady" = 温婉的大小姐)
    # Zero effect when thinking_style != "gentle_lady"
    # -----------------------------------------------------------------------
    thinking_style = normalize_thinking_style(meta.get("thinking_style") or os.environ.get("THINKING_STYLE", "auto"))
    style_info: dict[str, Any] | None = None
    style_delta = 0.0
    style_w = 0.0
    style_gate = 0.0
    style_active = thinking_style == "gentle_lady"

    if crit_checks:
        cw = sum(c.weight for c in crit_checks)
        c_eff = sum(c.weight * c.score for c in crit_checks) / max(1e-9, cw)
        crit_pass = all(c.passed for c in crit_checks)
    else:
        crit_pass = True
        c_eff = 1.0
        if not has_q:
            return {
                "score": 0.0,
                "substantive_score": 0.0,
                "tier": -1,
                "status": "no_verifiable_target",
                "format_fail": False,
                "contract_id": contract.get("contract_id", "unknown"),
                "reward_version": REWARD_VERSION,
                "dims": {},
                "H": 0.0,
                "h_severe": 0.0,
                "critical_pass": False,
                "checks": [],
            }

    if style_active:
        raw_sw = meta.get("style_weight")
        if raw_sw is None:
            raw_sw = os.environ.get("STYLE_WEIGHT", "0.04")
        try:
            style_w = max(0.0, min(0.06, float(raw_sw)))
        except (TypeError, ValueError):
            style_w = 0.04

        scope = str(meta.get("style_scope") or os.environ.get("STYLE_SCOPE", "auto")).strip().lower()
        reason_txt = _extract_reason_text(pred_obj, pred_ans, contract.get("protocol", "json"))
        ev_hints: list[str] = []
        if isinstance(gold_obj, dict):
            for hk in ("entities", "rules"):
                hv = gold_obj.get(hk)
                if isinstance(hv, list):
                    ev_hints.extend(str(x) for x in hv)

        if scope == "think":
            st_eval = evaluate_gentle_lady_style(pred_think, prompt=prompt, evidence_hint_tokens=ev_hints)
            if reason_txt:
                ans_ooc = evaluate_gentle_lady_style(reason_txt, prompt=prompt, evidence_hint_tokens=ev_hints)
                if ans_ooc["ooc_hits"]:
                    st_eval["ooc_hits"] = list(dict.fromkeys(st_eval["ooc_hits"] + ans_ooc["ooc_hits"]))
                    st_eval["ooc_penalty"] = max(st_eval["ooc_penalty"], ans_ooc["ooc_penalty"])
                    st_eval["style_score"] = 0.0
        elif scope in ("reason", "answer"):
            st_eval = evaluate_gentle_lady_style(reason_txt or pred_ans, prompt=prompt, evidence_hint_tokens=ev_hints)
            if has_think and pred_think.strip():
                th_ooc = evaluate_gentle_lady_style(pred_think, prompt=prompt, evidence_hint_tokens=ev_hints)
                if th_ooc["ooc_hits"]:
                    st_eval["ooc_hits"] = list(dict.fromkeys(st_eval["ooc_hits"] + th_ooc["ooc_hits"]))
                    st_eval["ooc_penalty"] = max(st_eval["ooc_penalty"], th_ooc["ooc_penalty"])
                    st_eval["style_score"] = 0.0
        elif scope == "both" and has_think and pred_think.strip() and reason_txt:
            ev_t = evaluate_gentle_lady_style(pred_think, prompt=prompt, evidence_hint_tokens=ev_hints)
            ev_r = evaluate_gentle_lady_style(reason_txt, prompt=prompt, evidence_hint_tokens=ev_hints)
            combined_ooc = list(dict.fromkeys(ev_t["ooc_hits"] + ev_r["ooc_hits"]))
            comb_ooc_pen = max(ev_t["ooc_penalty"], ev_r["ooc_penalty"])
            st_eval = {
                "style_score": 0.0 if combined_ooc else round(0.5 * (ev_t["style_score"] + ev_r["style_score"]), 4),
                "ooc_penalty": comb_ooc_pen,
                "ooc_hits": combined_ooc,
                "pillars_hit": sorted(set(ev_t["pillars_hit"] + ev_r["pillars_hit"])),
                "distinct_markers": ev_t["distinct_markers"] + ev_r["distinct_markers"],
                "total_hits": ev_t["total_hits"] + ev_r["total_hits"],
                "evidence_ok": bool(ev_t["evidence_ok"] and ev_r["evidence_ok"]),
                "stuffed": bool(ev_t["stuffed"] or ev_r["stuffed"]),
                "stuffing_penalty": max(ev_t["stuffing_penalty"], ev_r["stuffing_penalty"]),
            }
        else:  # "auto"
            target_txt = pred_think if (has_think and pred_think.strip()) else (reason_txt or pred_ans)
            st_eval = evaluate_gentle_lady_style(target_txt, prompt=prompt, evidence_hint_tokens=ev_hints)
            if has_think and pred_think.strip() and reason_txt:
                ans_ooc = evaluate_gentle_lady_style(reason_txt, prompt=prompt, evidence_hint_tokens=ev_hints)
                if ans_ooc["ooc_hits"]:
                    st_eval["ooc_hits"] = list(dict.fromkeys(st_eval["ooc_hits"] + ans_ooc["ooc_hits"]))
                    st_eval["ooc_penalty"] = max(st_eval["ooc_penalty"], ans_ooc["ooc_penalty"])
                    st_eval["style_score"] = 0.0

        # Ironclad gate: positive style bonus ONLY when core correctness, L/P/V, and H are completely clean!
        lpv_ok = all(dim_scores.get(d, 1.0) >= 0.999 for d in ("L", "P", "V"))
        q_ok = (not has_q) or (q_val >= 0.95)
        if crit_pass and h_total == 0.0 and h_severe == 0.0 and q_ok and lpv_ok:
            style_gate = 1.0
        else:
            style_gate = 0.0

        style_delta = style_w * st_eval["style_score"] * style_gate - style_w * st_eval["ooc_penalty"]
        style_info = dict(
            st_eval,
            thinking_style=thinking_style,
            style_scope=scope,
            style_weight=style_w,
            style_gate=style_gate,
            style_delta=round(style_delta, 4),
        )

    if crit_checks:
        if not crit_pass:
            tier = 1
            substantive = max(-0.40, min(-0.10, -0.40 + 0.30 * c_eff))
            final_score = max(-0.48, min(-0.10, substantive - 0.08 * h_severe))
        else:
            tier = 2
            q_eff = q_val if has_q else 0.0
            if style_active:
                base_sub = 0.60 + (0.40 - style_w) * q_eff
                substantive = max(0.52, min(1.00, base_sub + style_delta))
                final_score = max(0.52, min(1.00, substantive - 0.08 * max(h_total, h_severe)))
            else:
                substantive = max(0.60, min(1.00, 0.60 + 0.40 * q_eff))
                final_score = max(0.52, min(1.00, substantive - 0.08 * max(h_total, h_severe)))
    else:
        tier = 3
        if style_active:
            base_sub = -0.40 + (1.40 - style_w) * q_val
            substantive = max(-0.48, min(1.00, base_sub + style_delta))
            final_score = max(-0.48, min(1.00, substantive - 0.08 * h_total))
        else:
            substantive = max(-0.40, min(1.00, -0.40 + 1.40 * q_val))
            final_score = max(-0.48, min(1.00, substantive - 0.08 * h_total))

    result_payload: dict[str, Any] = {
        "score": round(final_score, 4),
        "substantive_score": round(substantive, 4),
        "tier": tier,
        "status": "ok",
        "format_fail": False,
        "contract_id": contract.get("contract_id", "unknown"),
        "reward_version": REWARD_VERSION,
        "pred_verdict": pred_verdict,
        "gold_verdict": gold_verdict,
        "critical_pass": crit_pass,
        "C_eff": round(c_eff, 4),
        "Q": round(q_val, 4) if has_q else None,
        "dims": dim_scores,
        "H": h_total,
        "h_severe": h_severe,
        "process": proc,
        "style": style_info,
        "missing_required_fields": missing_req_fields,
        "checks": [
            {
                "id": c.check_id,
                "dim": c.dim,
                "critical": c.critical,
                "w": c.weight,
                "s": round(c.score, 4),
                "pass": c.passed,
                "tags": list(c.diagnostic_tags),
            }
            for c in checks
        ],
    }
    return result_payload


# ---------------------------------------------------------------------------
# Persona Style Engine: "温婉的大小姐" (gentle_lady) with Anti-Hacking Guards
# ---------------------------------------------------------------------------

_GENTLE_LADY_ALIASES = frozenset({"gentle_lady", "wenwan_lady", "温婉大小姐", "温婉的大小姐", "大小姐"})

_GENTLE_OBS_MARKERS: tuple[str, ...] = (
    "细细看来", "仔细端详", "细看之下", "静心核对", "循着图面", "不妨先看",
    "从容核验", "细察", "端详", "细加辨别", "逐一审视", "看得分明",
    "依图可见", "细细核对", "细心查验", "仔细看去", "仔细看看", "留意一下",
    "先留意", "细查一下", "认真核对", "仔细核对", "细看", "细辨",
)
_GENTLE_GRACE_MARKERS: tuple[str, ...] = (
    "倒也", "颇为", "着实", "确有", "确属", "未免", "怕是", "想来", "大抵",
    "好在", "所幸", "尚且", "不妨", "谨按", "依规", "稳妥起见", "以免错漏",
    "以免误判", "恕难放行", "自当放行", "理应拦截", "宜作拦截", "宜予放行",
    "还需留心", "倒也不难分辨", "实难", "诚然", "诚属", "固然", "妥帖", "分明",
    "不难看出", "无碍", "安心", "恰如", "恰好", "有条不紊", "比较妥当",
    "较为稳妥", "还是建议", "倒是清楚", "不必担心",
)
_GENTLE_CADENCE_MARKERS: tuple[str, ...] = (
    "先看", "再看", "继而", "如此一来", "综上细察", "合而观之", "由此观之",
    "既如此", "故而", "是以", "便可知", "便可定夺", "自是", "亦可见",
    "兼之", "且看", "终究", "可见一斑", "细算下来", "思虑至此",
    "这样便", "综合来看", "这么看下来", "照这样看",
)

_GENTLE_EVIDENCE_RE = re.compile(
    r"(?:R\d{1,3}|图\s*\d+|图[一二两三四五六七八九十]"
    r"|商标|徽标|字标|logo|授权|标题|包装|颜色|款式|图案|印花|元素|字段|合规|违规|侵权|豁免"
    r"|角色|商品|图面|主体|背景|手机壳|手提包|卫衣|帽子|鞋子|品类|类目|凭证|定位|框)",
    re.I,
)
_GENTLE_LATIN_EV_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9_]{1,}(?![A-Za-z0-9_])")
_GENTLE_LATIN_STOPWORDS = frozenset({
    "ok", "okay", "yes", "no", "hi", "hey", "hello", "haha", "lol", "so", "is", "it",
    "in", "on", "at", "to", "of", "by", "or", "and", "the", "for", "well", "good", "nice",
})
_GENTLE_NUM_EV_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:%|ah|mah|wh|cm|mm|kg|g|ml|l|v|w|元|件|张|条|款|次|分|度)(?![A-Za-z])", re.I)

# OOC Literal terms (prompt-whitelisted so product names like "小仙女" never false-penalize)
_GENTLE_OOC_PROFANITY: tuple[str, ...] = (
    "卧槽", "妈的", "他妈", "操你", "傻逼", "智障", "废物", "滚蛋", "狗屎", "屁话",
)
_GENTLE_OOC_HARSH: tuple[str, ...] = (
    "瞎认", "扯淡", "一眼假", "碰瓷", "糊弄", "蒙混", "睁眼", "打脸", "别拿", "少拿",
    "毙掉", "犯懒", "别装", "少装", "洗不动", "忽悠", "愚蠢", "蠢货", "傻瓜", "垃圾", "真是服了",
)
_GENTLE_OOC_TSUNDERE: tuple[str, ...] = (
    "本小姐", "本大小姐", "给本小姐", "本姑娘", "老娘", "老子", "本大爷", "小妮子",
    "还不快", "快点吧", "别磨蹭", "听好了", "区区", "凡人", "可笑至极", "笑死",
)
_GENTLE_OOC_CLOYING: tuple[str, ...] = (
    "人家", "宝宝", "呜呜", "嘤嘤", "么么哒", "讨厌啦", "小仙女", "亲亲", "啦啦啦", "呢呢", "呀呀",
)
_GENTLE_OOC_CS_PALACE: tuple[str, ...] = (
    "亲爱的", "尊敬的客户", "尊敬的用户", "尊敬的买家", "尊贵的先生", "尊贵的女士",
    "感谢您的咨询", "祝您生活愉快", "本宫", "奴家", "奴婢", "贱妾", "哀家", "臣妾",
    "微臣", "本王", "小女子不才",
)
_GENTLE_OOC_PUNCT_BOUNDARY_RE = re.compile(
    r"(?:^|[，,。！？!\s])(?:亲|哼|切|啧|滚|呵)[，,！!。~～]|(?:^|[，,。！？!\s])亲(?=(?:这|看|您|的|可以|放心))|亲[~～!！]|(?:哼|切|啧|呵)[！!~～]|~~~|~~|！！|!!|？！|\?!"
)
_GENTLE_OOC_SHOUT_CAPS_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Z]{4,}(?![A-Za-z0-9_])")
_GENTLE_CAPS_ALLOWLIST = frozenset({
    "LOGO", "HTML", "JSON", "HTTP", "HTTPS", "JPEG", "WEBP", "PNGS", "ISBN", "CCTV",
    "NIKE", "ZARA", "DIOR", "SONY", "OPPO", "VIVO", "PUMA", "LEGO", "ADID", "GUCCI",
    "PRADA", "APPLE", "ASUS", "DELL", "ACER", "TRUE", "NONE", "NULL", "UUID", "DOCS",
    "RULE", "RISK", "SAFE", "PASS", "FAIL", "HIGH", "INFO", "TEXT", "ITEM", "AREA",
})
_GENTLE_OOC_SAFE_GARBAGE_RE = re.compile(r"垃圾(?:桶|袋|箱|分类|场|车|站|处理器|收纳|篓|筐)|(?:厨余|干|湿|可回收|有害)垃圾")


def normalize_thinking_style(raw: Any) -> str:
    s = str(raw or "auto").strip().lower()
    if s in _GENTLE_LADY_ALIASES:
        return "gentle_lady"
    return s or "auto"


def evaluate_gentle_lady_style(
    text: str,
    prompt: str | None = None,
    evidence_hint_tokens: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluates authentic '温婉的大小姐' tone with diversity, grounding, anti-stuffing & anti-OOC guards."""
    raw = str(text or "").strip()
    if not raw:
        return {
            "style_score": 0.0,
            "ooc_penalty": 0.0,
            "ooc_hits": [],
            "pillars_hit": [],
            "distinct_markers": 0,
            "total_hits": 0,
            "evidence_ok": False,
            "stuffed": False,
            "stuffing_penalty": 0.0,
        }

    prompt_low = str(prompt or "").lower()
    masked = _GENTLE_OOC_SAFE_GARBAGE_RE.sub("", raw)
    masked_low = masked.lower()

    # 1. Anti-OOC detection (prompt-whitelisted so product titles never false-trigger)
    ooc_hits: list[str] = []
    for cat_name, bank in (
        ("profanity", _GENTLE_OOC_PROFANITY),
        ("harsh_snark", _GENTLE_OOC_HARSH),
        ("arrogant_tsundere", _GENTLE_OOC_TSUNDERE),
        ("cloying_cringe", _GENTLE_OOC_CLOYING),
        ("customer_service_or_palace", _GENTLE_OOC_CS_PALACE),
    ):
        for term in bank:
            if term in masked and term.lower() not in prompt_low:
                ooc_hits.append(f"{cat_name}:{term}")

    for m in _GENTLE_OOC_PUNCT_BOUNDARY_RE.finditer(masked):
        tok = m.group(0).strip()
        if tok and tok.lower() not in prompt_low:
            ooc_hits.append(f"punct_or_interj:{tok}")

    excl_cnt = raw.count("!") + raw.count("！")
    if excl_cnt >= 3:
        ooc_hits.append(f"exclamation_spam:{excl_cnt}")

    for m in _GENTLE_OOC_SHOUT_CAPS_RE.finditer(raw):
        tok = m.group(0)
        if tok not in _GENTLE_CAPS_ALLOWLIST and tok.lower() not in prompt_low:
            ooc_hits.append(f"caps_shout:{tok}")

    ooc_penalty = 0.0
    if ooc_hits:
        has_severe_ooc = any(
            h.startswith(("profanity:", "harsh_snark:", "arrogant_tsundere:"))
            for h in ooc_hits
        )
        ooc_penalty = 1.0 if (has_severe_ooc or len(ooc_hits) >= 2) else 0.7

    # 2. Orthogonal 3-pillar positive marker matching (longest-first non-overlapping per count)
    def _count_bank(bank: tuple[str, ...]) -> tuple[list[str], int, int, int]:
        matched_distinct: list[str] = []
        total = 0
        max_single = 0
        matched_chars = 0
        consumed = raw
        for mk in sorted(bank, key=len, reverse=True):
            c = consumed.count(mk)
            if c > 0:
                matched_distinct.append(mk)
                total += c
                matched_chars += c * len(mk)
                if c > max_single:
                    max_single = c
                consumed = consumed.replace(mk, " ")
        return matched_distinct, total, max_single, matched_chars

    obs_d, obs_t, obs_m, obs_ch = _count_bank(_GENTLE_OBS_MARKERS)
    grc_d, grc_t, grc_m, grc_ch = _count_bank(_GENTLE_GRACE_MARKERS)
    cad_d, cad_t, cad_m, cad_ch = _count_bank(_GENTLE_CADENCE_MARKERS)

    pillars_hit: list[str] = []
    if obs_d:
        pillars_hit.append("observation")
    if grc_d:
        pillars_hit.append("grace")
    if cad_d:
        pillars_hit.append("cadence")

    distinct_markers = len(obs_d) + len(grc_d) + len(cad_d)
    total_hits = obs_t + grc_t + cad_t
    max_single = max(obs_m, grc_m, cad_m)
    marker_chars = obs_ch + grc_ch + cad_ch

    # 3. Pillar diversity score
    n_pil = len(pillars_hit)
    if n_pil == 3:
        base_score = 1.0
    elif n_pil == 2:
        base_score = min(0.82, 0.72 + 0.05 * max(0, distinct_markers - 2))
    elif n_pil == 1:
        base_score = min(0.45, 0.35 + 0.05 * max(0, distinct_markers - 1))
    else:
        base_score = 0.0

    # 4. Evidence grounding gate (blocks empty fluff and bare fillers like "ok" / "2026")
    ev_ok = bool(_GENTLE_EVIDENCE_RE.search(raw)) or bool(_GENTLE_NUM_EV_RE.search(raw))
    if not ev_ok:
        for m in _GENTLE_LATIN_EV_RE.finditer(raw):
            tok = m.group(0).lower()
            if tok not in _GENTLE_LATIN_STOPWORDS:
                ev_ok = True
                break
    if not ev_ok and evidence_hint_tokens:
        ev_ok = any(str(t).strip().lower() in masked_low for t in evidence_hint_tokens if str(t).strip())

    # 5. Anti-stuffing guard (single marker >= 3x OR high density OR high marker-char coverage)
    raw_no_punct = re.sub(r"[\s，,。；;！？!、：:\"'“”‘’()（）\[\]]+", "", raw)
    char_ratio = marker_chars / max(1, len(raw_no_punct))
    clauses = [cl.strip() for cl in re.split(r"[，,。；;！？!\n]+", raw) if cl.strip()]
    density = total_hits / max(1, len(clauses))
    stuffing_penalty = 0.0
    stuffed = False
    if max_single >= 3:
        stuffed = True
        stuffing_penalty = max(stuffing_penalty, min(1.0, 0.40 * (max_single - 2)))
    if total_hits >= 5 and density > 1.8:
        stuffed = True
        stuffing_penalty = max(stuffing_penalty, min(1.0, (density - 1.8) * 0.75))
    elif density > 2.5:
        stuffed = True
        stuffing_penalty = max(stuffing_penalty, min(1.0, (density - 2.5) * 0.75))
    if total_hits >= 5 and char_ratio > 0.60:
        stuffed = True
        stuffing_penalty = max(stuffing_penalty, min(1.0, (char_ratio - 0.60) * 3.0))

    if ooc_hits or (not ev_ok):
        final_style = 0.0
    else:
        final_style = max(0.0, round(base_score * (1.0 - stuffing_penalty), 4))

    return {
        "style_score": final_style,
        "ooc_penalty": round(ooc_penalty, 4),
        "ooc_hits": ooc_hits,
        "pillars_hit": pillars_hit,
        "distinct_markers": distinct_markers,
        "total_hits": total_hits,
        "max_single_marker": max_single,
        "marker_density": round(density, 3),
        "evidence_ok": ev_ok,
        "stuffed": stuffed,
        "stuffing_penalty": round(stuffing_penalty, 4),
    }


def _extract_reason_text(pred_obj: Any, pred_ans: str, protocol: str) -> str:
    if isinstance(pred_obj, dict):
        for k in ("reason", "依据", "caption", "explanation", "说明"):
            val = pred_obj.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
    if protocol == "phrase":
        return str(pred_ans or "").strip()
    return ""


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


def _prompt_to_text(prompt: Any) -> str | None:
    if prompt is None:
        return None
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts: list[str] = []
        for m in prompt:
            if isinstance(m, dict):
                parts.append(str(m.get("content") or ""))
            else:
                parts.append(str(m))
        return "\n".join(parts)
    return str(prompt)


def _resolve_group_keys(completions: list[str], solution: list[str], kwargs: dict[str, Any]) -> list[str]:
    n = len(completions)
    prompts = kwargs.get("prompts")
    has_prompts = isinstance(prompts, list) and len(prompts) == n
    for key in ("rollout_group_id", "group_id"):
        vals = kwargs.get(key)
        if isinstance(vals, list) and len(vals) == n and all(v is not None and str(v) != "" for v in vals):
            return [str(v) for v in vals]
    for key in ("sample_id", "id"):
        vals = kwargs.get(key)
        if isinstance(vals, list) and len(vals) == n and all(v is not None and str(v) != "" for v in vals):
            if has_prompts:
                return [
                    f"{v}:{hashlib.sha1((_prompt_to_text(p) or '').encode('utf-8')).hexdigest()[:8]}"
                    for v, p in zip(vals, prompts)  # type: ignore[arg-type]
                ]
            return [str(v) for v in vals]
    if has_prompts:
        out: list[str] = []
        for p, s in zip(prompts, solution):  # type: ignore[arg-type]
            pt = _prompt_to_text(p) or ""
            h = hashlib.sha1(f"{pt}\x00{s}".encode("utf-8")).hexdigest()[:12]
            out.append(h)
        return out
    return [hashlib.sha1(str(s).encode("utf-8")).hexdigest()[:12] for s in solution]


class OnlineAuditV2ORM(ORM):
    """Contract-driven v2.0 ORM supporting mixed routes, strict parsing, and group-safe deadband."""

    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        n = len(completions)
        if len(solution) != n:
            raise ValueError(f"Mismatched batch lengths: completions={n}, solution={len(solution)}")
        metas = kwargs.get("meta") if isinstance(kwargs.get("meta"), list) else [{} for _ in completions]
        prompts = kwargs.get("prompts") if isinstance(kwargs.get("prompts"), list) else [None for _ in completions]
        if len(metas) != n or len(prompts) != n:
            raise ValueError("Mismatched meta/prompts lengths in OnlineAuditV2ORM")

        details = [
            score_online_audit_v2_detail(
                c,
                s,
                meta=m if isinstance(m, dict) else {},
                prompt=_prompt_to_text(p),
            )
            for c, s, m, p in zip(completions, solution, metas, prompts)
        ]
        scores = [float(d["score"]) for d in details]
        substantive_scores = [float(d["substantive_score"]) for d in details]
        severe_flags = [float(d.get("h_severe", 0.0)) > 0.0 for d in details]

        rg = _load_reward_guard()
        if rg is not None:
            g_keys = _resolve_group_keys(completions, solution, kwargs)
            raw_mode_keys = kwargs.get("mode_keys")
            mode_keys: list[str] | None = None
            if isinstance(raw_mode_keys, list) and len(raw_mode_keys) == n:
                mode_keys = [str(mk or "").strip() for mk in raw_mode_keys]
            elif any(isinstance(m, dict) and m.get("reasoning_mode") for m in metas):
                mode_keys = [
                    str((m.get("reasoning_mode") if isinstance(m, dict) else "") or "default").strip()
                    for m in metas
                ]
            rg.get_reward_guard().observe(
                "online_audit_v2",
                scores,
                [estimate_tokens(c) for c in completions],
                [bool(d.get("format_fail")) for d in details],
                group_keys=g_keys,
                verdict_scores=substantive_scores,
                mode_keys=mode_keys,
            )
            return rg.apply_deadband(
                scores,
                group_keys=g_keys,
                verdict_scores=substantive_scores,
                substantive_scores=substantive_scores,
                severe_flags=severe_flags,
            )
        return scores


orms["online_audit_v2"] = OnlineAuditV2ORM
orms["ood_route_mixed"] = OnlineAuditV2ORM
