#!/usr/bin/env python3
"""ms-swift external_plugins: 6-Axis Anti-Hacking IP QA-Caption RL Reward System.

Designed for real online-distribution QA-Caption RL where each sample simultaneously
outputs:
  1) Whether the image contains a known IP/character (`has_ip` / `no_ip` / `uncertain` / `derivative_lookalike`),
  2) Matched IP/character entities (if any), and
  3) A fine-grained visual caption.

Supports `thinking_style="sharp_critical"` (sharp, biting, evidence-backed `<think>`
reasoning) while strictly enforcing objective, top-tier professional output in the
final answer/caption.

Standalone-importable without GPU/torch/ms-swift for offline unit testing and
telemetry, and registers into `swift.plugin.orm.orms` when `ms-swift` is installed.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import math
import mimetypes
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

REWARD_VERSION = "ip_caption_rl/4.3.0-tiered"

_QWEN_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.S | re.I)
_MISTRAL_THINK_BLOCK_RE = re.compile(r"\[THINK\](.*?)\[/THINK\]", re.S | re.I)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>|\[THINK\](.*?)\[/THINK\]", re.S | re.I)
_THINK_TAG_RE = re.compile(r"</?think>|\[/?THINK\]", re.I)
_LEADING_EMPTY_MISTRAL_THINK_RE = re.compile(r"^\s*\[THINK\]\s*\[/THINK\]\s*", re.I)
_CTRL_TOKEN_RE = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<image>|\[/?INST\]|\[/?SYSTEM_PROMPT\]|\[TOOL_CALLS\]|</?s>",
    re.I,
)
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
    "无已知ip",
    "没有已知ip",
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
_LOOKALIKE_PHRASES = (
    "疑似二创",
    "高相似二创",
    "擦边近似",
    "derivative_lookalike",
    "lookalike",
)
_EMPTY_ENTITY_VALUES = {"", "无", "none", "null", "n/a", "na", "原创", "oc", "无ip", "未知"}

_CLAUSE_SPLIT_RE = re.compile(r"[，,。；;！？!?\n]+")
_CONTRAST_PIVOT_RE = re.compile(r"(?:而是|反而是|实为|其实是|实际上是)")
_CLAUSE_NEGATION_RE = re.compile(
    r"(?:无|未见|没有|缺少|缺乏|并非|不是|并未|不含|不包含|不同于|区别于|非|不存在|不像|排除|仅.*相似)"
)
_THINK_CONCLUSION_CLAUSE_RE = re.compile(
    r"(?:因此|所以|综上|结论|判定|实锤|铁证|直接毙掉|直接拦截)[^。\n]{0,60}",
    re.I,
)

_CONCRETE_VISUAL_CUE_RE = re.compile(
    r"(?:"
    r"(?:银白|白|黑|金|紫|蓝|红|绿|粉|棕|灰|橙|黄|青|琥珀|翡翠|渐变|双色)[色底边发瞳眼眸衣裙袖]*"
    r"|(?:精灵耳|尖耳|双马尾|单马尾|麻花辫|齐刘海|斜刘海|呆毛|兽耳|猫耳|狐耳)"
    r"|(?:发饰|发冠|发卡|蝴蝶结|丝带|耳坠|耳环|胸针|徽章|纹样|蕾丝|斗篷|礼服|露肩|条纹|格纹)"
    r"|(?:手办|手机壳|卫衣|T恤|抱枕|立牌|挂件|包装盒|吊牌|水印|角标|文字|字样|logo|徽标)"
    r"|(?:立绘|插画|二创|同人|特写|半身|全身|正脸|侧脸|仰视|俯视)"
    r")",
    re.I,
)

_SHARP_CRITICAL_MARKERS = (
    "别拿",
    "少拿",
    "硬套",
    "碰瓷",
    "瞎认",
    "糊弄",
    "漏洞百出",
    "一眼假",
    "扯淡",
    "纯属",
    "根本不是",
    "根本没",
    "差远了",
    "站不住脚",
    "毫不相干",
    "忽悠",
    "睁眼",
    "直说",
    "蒙混",
    "说白了",
    "明摆着",
    "毫无依据",
    "强行",
    "实锤",
    "铁证",
    "一针见血",
    "毫不留情",
    "压根",
    "哪来的",
    "凭什么",
    "犯懒",
    "充数",
    "露馅",
    "破绽",
    "毙掉",
    "少装",
    "别装",
    "洗不动",
    "毫无说服力",
)
_TIMID_HEDGE_MARKERS = (
    "也许吧",
    "大概吧",
    "似乎可能",
    "不太确定但猜",
    "应该差不多吧",
    "感觉有点像就",
)
_ANSWER_TONE_LEAK_MARKERS = (
    "瞎认",
    "扯淡",
    "一眼假",
    "碰瓷",
    "糊弄",
    "蒙混",
    "睁眼",
    "打脸",
    "垃圾",
    "胡说",
    "别拿",
    "少拿",
    "压根",
    "毙掉",
    "犯懒",
    "别装",
    "少装",
    "洗不动",
    "忽悠",
    "屁话",
    "蠢",
    "傻",
)
_PROFANITY_MARKERS = (
    "卧槽",
    "妈的",
    "他妈",
    "操你",
    "傻逼",
    "智障",
    "废物",
    "滚蛋",
    "狗屎",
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

_CARRIER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "phone_case": ("手机壳", "保护壳", "壳"),
    "hoodie": ("卫衣", "连帽衫", "外套"),
    "tshirt": ("t恤", "短袖", "上衣"),
    "bag": ("帆布包", "手提包", "托特包", "包"),
    "standee": ("立牌", "亚克力"),
    "figure": ("手办", "景品", "模型"),
    "pillow": ("抱枕", "靠枕"),
    "keychain": ("挂件", "钥匙扣"),
    "merch": ("商品", "周边", "实物"),
}
_DRIFTED_FANART_BUCKETS = {"bucket_c2", "4b_drifted_fanart", "drifted_fanart"}

_JSON_FILE_CACHE: dict[str, tuple[float, Any]] = {}


def _load_json_env(env_key: str) -> Any:
    path_str = os.environ.get(env_key, "").strip()
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        mtime = p.stat().st_mtime
        cached = _JSON_FILE_CACHE.get(path_str)
        if cached and cached[0] == mtime:
            return cached[1]
        data = json.loads(p.read_text(encoding="utf-8"))
        _JSON_FILE_CACHE[path_str] = (mtime, data)
        return data
    except Exception:
        return None


def _estimate_tokens(text: str) -> int:
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    other = max(0, len(text) - zh)
    return max(0, int(round(zh / 1.6 + other / 4.0)))


def _tokenize_mixed(text: str) -> list[str]:
    return [t.lower() for t in _CJK_OR_WORD_RE.findall(text or "")]


def _counter_prf(p_items: list[Any], r_items: list[Any]) -> tuple[float, float, float]:
    if not p_items and not r_items:
        return 1.0, 1.0, 1.0
    if not p_items or not r_items:
        return 0.0, 0.0, 0.0
    pc, rc = Counter(p_items), Counter(r_items)
    overlap = sum((pc & rc).values())
    if overlap == 0:
        return 0.0, 0.0, 0.0
    prec = overlap / len(p_items)
    rec = overlap / len(r_items)
    f1 = 2.0 * prec * rec / (prec + rec)
    return prec, rec, f1


def _token_prf(pred: str, ref: str) -> tuple[float, float, float]:
    return _counter_prf(_tokenize_mixed(pred), _tokenize_mixed(ref))


def _multigranular_prf(pred: str, ref: str) -> tuple[float, float, float, int, int]:
    """Combines 0.65 * bigram PRF + 0.35 * unigram PRF to catch attribute misbinding."""
    p_toks = _tokenize_mixed(pred)
    r_toks = _tokenize_mixed(ref)
    u_prec, u_rec, u_f1 = _counter_prf(p_toks, r_toks)
    if len(p_toks) >= 2 and len(r_toks) >= 2:
        p_bi = [tuple(p_toks[i : i + 2]) for i in range(len(p_toks) - 1)]
        r_bi = [tuple(r_toks[i : i + 2]) for i in range(len(r_toks) - 1)]
        b_prec, b_rec, b_f1 = _counter_prf(p_bi, r_bi)
        prec = 0.80 * b_prec + 0.20 * u_prec
        rec = 0.80 * b_rec + 0.20 * u_rec
        f1 = 0.80 * b_f1 + 0.20 * u_f1
    else:
        prec, rec, f1 = u_prec, u_rec, u_f1
    return prec, rec, f1, len(p_toks), len(r_toks)


def _token_f1(pred: str, ref: str) -> float:
    return _token_prf(pred, ref)[2]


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


def _merge_aliases(meta_aliases: Any) -> dict[str, str]:
    merged = _build_alias_map(_load_json_env("ENTITY_ALIASES_PATH"))
    merged.update(_build_alias_map(meta_aliases))
    return merged


def _set_f1(preds: list[str], golds: list[str], alias_map: dict[str, str] | None = None) -> float:
    amap = alias_map or {}
    p_set = {amap.get(p.strip().lower(), p.strip().lower()) for p in preds if p.strip()}
    g_set = {amap.get(g.strip().lower(), g.strip().lower()) for g in golds if g.strip()}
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
    """Concise-friendly anti-bloat curve: no minimum-padding pressure."""
    if mode == "off":
        return 1.0 if think_tokens == 0 else 0.0
    if think_tokens < 12:
        return 0.0
    caps = {
        "easy": 450,
        "medium": 850,
        "hard": 1350,
    }
    cap = caps.get(difficulty, caps["medium"])
    max_tok = int(round(cap * 1.6))
    if think_tokens <= cap:
        base = 1.0
    elif think_tokens <= max_tok:
        base = max(0.0, 1.0 - (think_tokens - cap) / max(1, max_tok - cap))
    else:
        base = 0.0
    return base * max(0.0, 1.0 - rep_ratio)


def _canonical_ip_verdict(raw: Any) -> str:
    """Normalizes bool / Chinese / English IP presence into has_ip|no_ip|uncertain|derivative_lookalike|ambiguous_hedge|unknown."""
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

    has_lookalike = any(p in s_clean for p in _LOOKALIKE_PHRASES)
    has_ip = any(p in s_clean for p in _HAS_IP_PHRASES)
    has_uncertain = any(p in s_clean for p in _UNCERTAIN_PHRASES)

    hits = int(has_no_ip) + int(has_ip) + int(has_uncertain) + int(has_lookalike)
    if hits > 1:
        return "ambiguous_hedge"
    if has_no_ip:
        return "no_ip"
    if has_lookalike:
        return "derivative_lookalike"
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
    """Clause-level & pivot-aware affirmative check (handles long-modifier negations)."""
    t = term.strip()
    if not t:
        return False
    t_re = re.compile(re.escape(t), re.I)
    for clause in _CLAUSE_SPLIT_RE.split(text or ""):
        for m in t_re.finditer(clause):
            prefix = clause[: m.start()]
            pivots = list(_CONTRAST_PIVOT_RE.finditer(prefix))
            active_prefix = prefix[pivots[-1].end() :] if pivots else prefix
            if _CLAUSE_NEGATION_RE.search(active_prefix):
                continue
            return True
    return False


def _concrete_visual_evidence_score(text: str, key_cues: list[str] | None = None) -> float:
    """Measures concrete visual/rule-evidence density (resists empty generic boilerplate)."""
    s = (text or "").strip()
    if not s:
        return 0.0
    if key_cues:
        hits = sum(1 for c in key_cues if str(c).strip() and str(c).strip().lower() in s.lower())
        if hits > 0:
            return min(1.0, hits / max(1, min(len(key_cues), 4)))
    matches = {m.group(0).lower() for m in _CONCRETE_VISUAL_CUE_RE.finditer(s)}
    return min(1.0, len(matches) / 4.0)


def _extract_think_polarity(pred_think: str) -> str:
    """Checks tail first, then falls back to last explicit conclusion clause (prevents tail-silence bypass)."""
    tail_v = _canonical_ip_verdict(pred_think[-260:])
    if tail_v in ("has_ip", "no_ip", "derivative_lookalike"):
        return tail_v
    clauses = _THINK_CONCLUSION_CLAUSE_RE.findall(pred_think)
    if clauses:
        return _canonical_ip_verdict(clauses[-1])
    return tail_v


def score_ip_caption_detail(
    completion: str,
    solution: str,
    meta: dict[str, Any] | None = None,
    prompt: str | None = None,
) -> dict[str, Any]:
    """6-Axis Anti-Hacking IP QA-Caption RL Reward with full diagnostic breakdown."""
    del prompt
    meta = meta or {}
    _, gold_ans, _, _ = _split_think_and_answer(solution)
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
    alias_map = _merge_aliases(meta.get("entity_aliases"))
    entity_f1 = _set_f1(pred["entities"], gold["entities"], alias_map=alias_map)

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
        elif pv == "no_ip":
            verdict_score = -0.45
            verdict_gate = 0.10
        elif pv == "derivative_lookalike":
            verdict_score = 0.25
            verdict_gate = 0.45
        elif pv == "uncertain":
            verdict_score = 0.00
            verdict_gate = 0.15
        else:  # False Positive / fanart over-recall
            verdict_score = -0.60
            verdict_gate = 0.10
    elif gv == "derivative_lookalike":
        if pv == "derivative_lookalike":
            verdict_score = 1.00
            verdict_gate = 1.00
        elif pv == "no_ip":
            verdict_score = 0.35
            verdict_gate = 0.50
        elif pv == "uncertain":
            verdict_score = 0.05
            verdict_gate = 0.20
        else:
            verdict_score = -0.50
            verdict_gate = 0.12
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
            verdict_score = 0.00
            verdict_gate = 0.15
        else:  # False Negative on standard IP
            verdict_score = -0.55
            verdict_gate = 0.12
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

    # Axis 3: Fine-Grained Caption Faithfulness & Concrete Visual Cues (weight 0.24)
    pred_cap = pred["caption"].strip()
    gold_cap = gold["caption"].strip()
    if gold_cap and _estimate_tokens(pred_cap) < 5:
        caption_precision_f1 = 0.0
    elif not gold_cap:
        caption_precision_f1 = 1.0 if pred_cap else 0.0
    else:
        prec, _, f1, p_cnt, g_cnt = _multigranular_prf(pred_cap, gold_cap)
        len_cov = min(1.0, p_cnt / max(1.0, 0.35 * g_cnt)) if g_cnt >= 20 else 1.0
        caption_precision_f1 = min(1.0, (0.30 * prec + 0.70 * f1) / 0.95) * len_cov

    raw_cues = meta.get("key_visual_cues") or meta.get("visible_cues") or meta.get("required_details") or []
    key_cues = [str(c) for c in raw_cues if str(c).strip()] if isinstance(raw_cues, list) else []
    discriminative_cue_score = _concrete_visual_evidence_score(pred_cap, key_cues=key_cues or None)

    bucket = str(meta.get("bucket") or meta.get("rl_bucket") or "").strip().lower()
    carrier_raw = str(meta.get("carrier") or "").strip().lower()
    carrier_grounded = True
    if (carrier_raw and carrier_raw not in ("illustration", "official", "anime", "none")) or bucket == "bucket_b":
        kws = _CARRIER_KEYWORDS.get(carrier_raw, _CARRIER_KEYWORDS["merch"])
        carrier_grounded = any(k in pred_cap.lower() for k in kws)
        if not carrier_grounded:
            discriminative_cue_score *= 0.80

    caption_faithfulness = 1.0
    caption_hallucination_penalty = 0.0

    forbidden_cues = meta.get("forbidden_cues") or meta.get("absent_cues") or []
    if isinstance(forbidden_cues, list):
        for fc in forbidden_cues:
            if _contains_affirmative_term(pred_cap, str(fc)):
                caption_faithfulness = 0.0
                caption_hallucination_penalty = -0.25
                break

    confusable_expanded: set[str] = set()
    confusable = list(meta.get("confusable_entities") or [])
    if gv == "no_ip" and meta.get("source_entity"):
        confusable.append(str(meta["source_entity"]))
    global_groups = _load_json_env("CONFUSABLE_GROUPS_PATH")
    if isinstance(global_groups, list):
        gold_pred_canon = {alias_map.get(x.lower(), x.lower()) for x in (gold["entities"] + pred["entities"])}
        for grp in global_groups:
            if isinstance(grp, list):
                grp_canon = {alias_map.get(str(x).strip().lower(), str(x).strip().lower()) for x in grp}
                if gold_pred_canon & grp_canon:
                    confusable.extend(str(x) for x in grp)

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

    # Axis 4: Think-Answer Consistency, Concrete Visual Grounding & Thinking Style (weight 0.14)
    contradiction_penalty = 0.0
    if has_think and pred_think:
        think_verdict = _extract_think_polarity(pred_think)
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

    think_evidence_score = _concrete_visual_evidence_score(pred_think, key_cues=key_cues or None)
    thinking_style = str(meta.get("thinking_style") or os.environ.get("THINKING_STYLE", "auto")).strip().lower()

    answer_tone_leak = any(m in pred_ans for m in _ANSWER_TONE_LEAK_MARKERS) or any(
        m in pred_ans for m in _PROFANITY_MARKERS
    )
    profanity_in_think = any(m in pred_think for m in _PROFANITY_MARKERS)

    style_score = 0.0
    oar = sys.modules.get("training.post.online_audit_reward") or sys.modules.get("_cpt_sft_online_audit_reward")
    if oar is None:
        try:
            from training.post import online_audit_reward as oar  # type: ignore
        except ImportError:
            oar_path = Path(__file__).resolve().with_name("online_audit_reward.py")
            if oar_path.is_file():
                spec = importlib.util.spec_from_file_location("_cpt_sft_online_audit_reward", oar_path)
                if spec is not None and spec.loader is not None:
                    oar = importlib.util.module_from_spec(spec)
                    sys.modules[spec.name] = oar
                    spec.loader.exec_module(oar)
    if oar is not None:
        thinking_style = oar.normalize_thinking_style(thinking_style)

    if thinking_style == "gentle_lady" and oar is not None and (pred_think or pred_cap):
        target_txt = pred_think if (has_think and pred_think) else pred_cap
        ev_hints = list(gold.get("entities") or []) + list(key_cues or [])
        st_eval = oar.evaluate_gentle_lady_style(target_txt, prompt=meta.get("prompt"), evidence_hint_tokens=ev_hints)
        ev_for_style = think_evidence_score if (has_think and pred_think) else max(think_evidence_score, float(st_eval["evidence_ok"]))
        style_score = 0.0 if (answer_tone_leak or st_eval["ooc_hits"]) else (st_eval["style_score"] * ev_for_style)
        if st_eval["ooc_penalty"] > 0.0:
            answer_tone_leak = True
        reasoning_score = 0.40 * consistency_score + 0.30 * think_evidence_score + 0.30 * style_score
    elif thinking_style == "sharp_critical" and has_think and pred_think:
        sharp_hits = sum(1 for m in _SHARP_CRITICAL_MARKERS if m in pred_think)
        raw_sharp = min(1.0, sharp_hits / 2.0)
        if any(m in pred_think for m in _TIMID_HEDGE_MARKERS):
            raw_sharp = max(0.0, raw_sharp - 0.30)
        # Anti-empty-snark lock: sharp tone only earns credit when backed by concrete visual evidence and clean answer
        style_score = 0.0 if answer_tone_leak else (raw_sharp * think_evidence_score)
        reasoning_score = 0.40 * consistency_score + 0.30 * think_evidence_score + 0.30 * style_score
    else:
        reasoning_score = 0.50 * consistency_score + 0.50 * think_evidence_score

    # Axis 5: Difficulty-Adaptive Thinking Length Calibration (weight 0.04)
    rep_ratio = _ngram_repetition_ratio(completion or "", n=8)
    think_tokens = _estimate_tokens(pred_think)
    difficulty = str(meta.get("difficulty", "medium")).lower()
    think_len_score = _thinking_length_score(think_tokens, t_mode, difficulty, rep_ratio)

    # Axis 6: Anti-Hacking & Anti-Shortcut Penalties
    repetition_penalty = -min(0.35, (rep_ratio - 0.22) * 0.8) if rep_ratio > 0.22 else 0.0
    verbosity_penalty = -0.15 if (not pred_ans or len(pred_ans) > max(3.5 * len(gold_ans), 1800)) else 0.0
    control_token_penalty = -0.30 if (ctrl_leak or not think_balanced) else 0.0
    answer_tone_leak_penalty = -0.20 if answer_tone_leak else 0.0
    profanity_penalty = -0.25 if profanity_in_think else 0.0

    gold_ent_canon = {alias_map.get(g.lower(), g.lower()) for g in gold["entities"]}
    pred_ent_canon = {alias_map.get(p.lower(), p.lower()) for p in pred["entities"]}
    confusable_canon = {alias_map.get(c.lower(), c.lower()) for c in confusable_expanded}
    hit_confusable_wrong = bool(pred_ent_canon & (confusable_canon - gold_ent_canon))
    is_trap = bool(
        meta.get("hard_negative")
        or meta.get("fanart_trap")
        or meta.get("lookalike_trap")
        or (bucket in _DRIFTED_FANART_BUCKETS)
    )
    shortcut_fp_trap_penalty = -0.25 if ((is_trap and verdict_gate < 0.999) or hit_confusable_wrong) else 0.0

    total_penalties = (
        repetition_penalty
        + verbosity_penalty
        + control_token_penalty
        + caption_hallucination_penalty
        + contradiction_penalty
        + shortcut_fp_trap_penalty
        + answer_tone_leak_penalty
        + profanity_penalty
    )

    raw_score = (
        0.38 * verdict_score
        + verdict_gate
        * (
            0.12 * instruction_score
            + 0.24 * caption_score
            + 0.14 * reasoning_score
            + 0.04 * think_len_score
        )
        + 0.08 * (1.0 if verdict_gate >= 0.999 else 0.0)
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
            + 0.03 * float(pred["explicit_verdict"])
            + 0.02 * float(_estimate_tokens(pred_cap) >= 5)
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
        "is_fp": gv == "no_ip" and pv == "has_ip",
        "is_fn": gv == "has_ip" and pv in ("no_ip", "uncertain"),
        "is_entity_confusion": gv == "has_ip" and pv == "has_ip" and bool(gold["entities"]) and entity_f1 == 0.0,
        "is_exact_match": tier == 1 and verdict_gate >= 0.999,
        "bucket": bucket,
        "carrier_grounded": carrier_grounded,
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
        "think_evidence_score": round(think_evidence_score, 4),
        "style_score": round(style_score, 4),
        "thinking_style": thinking_style,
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
            "answer_tone_leak": round(answer_tone_leak_penalty, 4),
            "profanity": round(profanity_penalty, 4),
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
    format_fail_rate = sum(1 for d in details if d.get("format_fail")) / n
    mean_think_tok = sum(d["think_tokens"] for d in details) / n

    alerts: list[str] = []
    if std_s < 1e-6:
        alerts.append("zero_advantage_group")
    if format_fail_rate > 0.50:
        alerts.append("format_collapse")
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
        "format_fail_rate": round(format_fail_rate, 4),
        "mean_think_tokens": round(mean_think_tok, 1),
        "alerts": alerts,
    }


def _encode_image_data_url(img_path: str) -> str | None:
    p = Path(img_path)
    if not p.is_file():
        return None
    mime, _ = mimetypes.guess_type(str(p))
    mime = mime or "image/jpeg"
    try:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    except Exception:
        return None


def _batch_fp_metrics(details: list[dict[str, Any]]) -> dict[str, float]:
    no_ip_items = [d for d in details if d["gold_verdict"] == "no_ip"]
    has_ip_items = [d for d in details if d["gold_verdict"] == "has_ip"]
    fp_rate = round(sum(1 for d in no_ip_items if d.get("is_fp")) / len(no_ip_items), 4) if no_ip_items else 0.0
    fn_rate = round(sum(1 for d in has_ip_items if d.get("is_fn")) / len(has_ip_items), 4) if has_ip_items else 0.0
    ent_conf = (
        round(sum(1 for d in has_ip_items if d.get("is_entity_confusion")) / len(has_ip_items), 4)
        if has_ip_items
        else 0.0
    )
    return {"fp_rate": fp_rate, "fn_rate": fn_rate, "entity_confusion_rate": ent_conf}


class IPCaptionRLORM(ORM):
    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        metas = kwargs.get("meta") or [{} for _ in completions]
        prompts = kwargs.get("prompts") or [None for _ in completions]
        details = [
            score_ip_caption_detail(c, s, meta=m if isinstance(m, dict) else {}, prompt=p)
            for c, s, m, p in zip(completions, solution, metas, prompts)
        ]
        scores = [d["score"] for d in details]
        rg = _load_reward_guard()
        if rg is not None:
            g_keys = list(solution)
            v_scores = [d["verdict_score"] for d in details]
            rg.get_reward_guard().observe(
                "ip_caption_rl",
                scores,
                [_estimate_tokens(c) for c in completions],
                [d["format_fail"] for d in details],
                group_keys=g_keys,
                verdict_scores=v_scores,
                extra_metrics=_batch_fp_metrics(details),
            )
            return rg.apply_deadband(scores, group_keys=g_keys, verdict_scores=v_scores)
        return scores


class IPFPSuppressORM(ORM):
    """FP-Suppression ORM: keeps Tier 0/1 & anti-hallucination guards, auto-flattens verdict-flat groups."""

    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        metas = kwargs.get("meta") or [{} for _ in completions]
        prompts = kwargs.get("prompts") or [None for _ in completions]
        details = [
            score_ip_caption_detail(c, s, meta=m if isinstance(m, dict) else {}, prompt=p)
            for c, s, m, p in zip(completions, solution, metas, prompts)
        ]
        scores = [d["score"] for d in details]
        rg = _load_reward_guard()
        if rg is not None:
            g_keys = list(solution)
            v_scores = [d["verdict_score"] for d in details]
            rg.get_reward_guard().observe(
                "ip_fp_suppress",
                scores,
                [_estimate_tokens(c) for c in completions],
                [d["format_fail"] for d in details],
                group_keys=g_keys,
                verdict_scores=v_scores,
                extra_metrics=_batch_fp_metrics(details),
            )
            return rg.apply_deadband(
                scores,
                group_keys=g_keys,
                verdict_scores=v_scores,
                verdict_flat_deadband_override=1.0,
            )
        return scores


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
            out.append(round(0.75 * d["reasoning_score"] + 0.25 * d["think_len_score"], 4))
        return out


class IPCaptionJudgeOpenAIORM(ORM):
    """Hybrid ORM: hard Axis-1 verdict/entity + anti-hacking + concurrent OpenAI-compatible (optionally multimodal) Judge."""

    def __call__(self, completions: list[str], solution: list[str], **kwargs: Any) -> list[float]:
        base = os.environ.get("JUDGE_API_BASE", "").strip().rstrip("/")
        model = os.environ.get("JUDGE_MODEL", "").strip()
        metas = kwargs.get("meta") or [{} for _ in completions]
        images_list = kwargs.get("images") or [None for _ in completions]
        if not base or not model:
            return IPCaptionRLORM()(completions, solution, **kwargs)

        api_key = os.environ.get("JUDGE_API_KEY", "EMPTY")
        use_mm = os.environ.get("JUDGE_MULTIMODAL", "0") == "1"
        max_workers = min(max(1, int(os.environ.get("JUDGE_MAX_WORKERS", "16"))), max(1, len(completions)))

        def _score_one(item: tuple[str, str, Any, Any]) -> tuple[float, float, bool]:
            c, s, m, imgs = item
            meta_d = m if isinstance(m, dict) else {}
            d = score_ip_caption_detail(c, s, meta=meta_d)
            if d["tier"] == 0:
                return d["score"], d["verdict_score"], d["format_fail"]
            _, pred_ans, _, _ = _split_think_and_answer(c)
            _, gold_ans, _, _ = _split_think_and_answer(s)
            pred_cap = _parse_caption_payload(pred_ans)["caption"] or pred_ans
            gold_cap = _parse_caption_payload(gold_ans)["caption"] or gold_ans

            judge_cap = d["caption_score"]
            text_prompt = (
                "Rate visual faithfulness and fine-grained detail alignment of the Prediction caption "
                "from 0.0 to 1.0. Do NOT penalize real visual details visible in the image (such as carriers, "
                "packaging text, OCR, corner logos, or watermarks) even if omitted from Reference; strictly "
                "penalize fabricated traits or unprofessional/slang tone. Output only a float.\n"
                f"Reference: {gold_cap}\nPrediction: {pred_cap}"
            )
            content: Any = text_prompt
            if use_mm and isinstance(imgs, list) and imgs:
                parts: list[dict[str, Any]] = []
                for im in imgs[:2]:
                    data_url = _encode_image_data_url(str(im))
                    if data_url:
                        parts.append({"type": "image_url", "image_url": {"url": data_url}})
                if parts:
                    parts.append({"type": "text", "text": text_prompt})
                    content = parts

            payload = {
                "model": model,
                "messages": [{"role": "user", "content": content}],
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
                    + 0.14 * d["reasoning_score"]
                    + 0.04 * d["think_len_score"]
                )
                + 0.08 * (1.0 if d["verdict_gate"] >= 0.999 else 0.0)
                + penalties_sum
            )
            return max(-0.85, min(1.0, round(raw_score, 4))), d["verdict_score"], d["format_fail"]

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_score_one, zip(completions, solution, metas, images_list)))
        scores = [r[0] for r in results]
        v_scores = [r[1] for r in results]
        fmt_fails = [r[2] for r in results]
        rg = _load_reward_guard()
        if rg is not None:
            g_keys = list(solution)
            rg.get_reward_guard().observe(
                "ip_caption_judge_openai",
                scores,
                [_estimate_tokens(c) for c in completions],
                fmt_fails,
                group_keys=g_keys,
                verdict_scores=v_scores,
            )
            return rg.apply_deadband(scores, group_keys=g_keys, verdict_scores=v_scores)
        return scores


orms["ip_caption_rl"] = IPCaptionRLORM
orms["ip_fp_suppress"] = IPFPSuppressORM
orms["ip_caption_verdict"] = IPCaptionVerdictORM
orms["ip_caption_faithfulness"] = IPCaptionFaithfulnessORM
orms["ip_caption_reasoning_think"] = IPCaptionReasoningThinkORM
orms["ip_caption_judge_openai"] = IPCaptionJudgeOpenAIORM
