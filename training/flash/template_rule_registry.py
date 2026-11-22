#!/usr/bin/env python3
"""Online Audit Template Rule Registry, Hygiene Cleaner, Family Folder & 10-Archetype Engine.

Ingests raw production IP audit template indices (e.g. 461 online templates),
runs batched hygiene sanitation, folds multi-version variants into canonical
`template_family_id` groups, classifies templates across 10 production cognitive
archetypes, and routes outputs cleanly:
  - Mutable rule/format/conflict prompts -> SFT ONLY (`is_mutable_rule_sft=True`)
  - Stable ontology/patent/disambiguation gaps -> CPT / ImageGen v2 / Line B seeds
  - Folded family exclusion map -> CPT/SFT/Pro atomic `sft_overlap=0` isolation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = THIS_DIR.parent / "pipeline"
for _p in (THIS_DIR, PIPELINE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from batch_runner import (  # noqa: E402
    BatchConfig,
    atomic_write_json,
    atomic_write_jsonl,
    iter_records_stream,
    run_batched_stage,
    sha256_file,
)
from schemas import AUDIT_ARCHETYPES, CANONICAL_STORE_LAYOUT  # noqa: E402

TEST_JUNK_TITLE_RE = re.compile(
    r"(?:^\d+$|^nyetest|test\d+$|^testhemier$|^lingjinglan_test$|_(?:test|ceshi)(?:_\d+)?$|bushangxian$)",
    re.IGNORECASE,
)
TEST_JUNK_BODY_RE = re.compile(r"(?:TEST-DO-NOT-BUY|Pyytest|固定返回\*\*true)", re.IGNORECASE)

AUXILIARY_NON_IP_RE = re.compile(
    r"(?:^crawlplatform_anti_risk$|^invoices$|^tro_warning_case_process|^ip_brand_alliance_|^ip_brand_collab_|^identifying_fake_brands$|^tro_brandname_|^ip_audit_feedback_optimizer$|^logos_review_verification_text$)",
    re.IGNORECASE,
)
AUXILIARY_BODY_RE = re.compile(
    r"(?:反爬虫检测|进货凭证|Invoices/Receipts|联邦法院知识产权侵权诉讼|案件立案|品牌关联关系|JudgmentReport|Case\s+\d+:\d+-cv-)",
    re.IGNORECASE,
)

HARDCODED_TITLE_LEAK_RE = re.compile(
    r"(?:"
    r"(?:已知售卖商品的(?:goods\s+name|名称|标题)是?\s*[:：]?\s*[\"「])([^\"」\n]{12,})(?:[\"」])"
    r"|(?:商品标题[（(])([^（）()\n]{15,})(?:[）)])"
    r"|(?:商品(?:信息)?文本(?:信息)?为\s*)((?:\d+\s*pcs?\b|Men'?s|Women'?s|Plus\s+Size|Stainless\s+Steel|2D\s+Flat|Complete\s+No-Sew|Telescoping|Akane|Tall\s+Bookshelf|Heartstopper|Soft\s+Microfiber)[^\n]{10,})"
    r")",
    re.IGNORECASE,
)
BROKEN_JSON_RE = re.compile(
    r"(?:(?<![a-zA-Z])jason(?![a-zA-Z])|(?<![a-zA-Z])(?:ture|treue)(?![a-zA-Z])|default形式|\(\"res\"|【\"res\"|\"reason\"：)",
    re.IGNORECASE,
)

# Explicit cross-entity paste-bug signatures observed in template audits
CROSS_ENTITY_PASTE_RULES: tuple[tuple[str, re.Pattern[str], re.Pattern[str], str], ...] = (
    (
        "marvel_title_disney_body",
        re.compile(r"marvel", re.IGNORECASE),
        re.compile(r"迪士尼", re.IGNORECASE),
        "title targets Marvel while prompt body checks Disney elements without Marvel scope",
    ),
    (
        "allblacks_title_belgium_fa_body",
        re.compile(r"allblak?cs|all\s*blacks", re.IGNORECASE),
        re.compile(r"比利时足协", re.IGNORECASE),
        "title targets All Blacks rugby while prompt body asks for Belgian FA",
    ),
    (
        "tintin_title_rusty_body",
        re.compile(r"tintin", re.IGNORECASE),
        re.compile(r"rusty", re.IGNORECASE),
        "title targets Tintin while prompt body references Rusty feature rule",
    ),
    (
        "southcarolina_usc_confusion",
        re.compile(r"southcarolina", re.IGNORECASE),
        re.compile(r"University\s+of\s+Southern\s+California", re.IGNORECASE),
        "South Carolina template mistakenly references University of Southern California",
    ),
)

# Multi-version suffix/prefix patterns folded into canonical template_family_id
FAMILY_PREFIX_RE = re.compile(r"^(?:ip[-_]|ip(?=band|counterfeit|general))", re.IGNORECASE)
FAMILY_SUFFIX_RE = re.compile(
    r"(?:[-_](?:v\d+|ver\d+|prompt|selfmodel|strategy\d*|coarse_recall|highaccuracy|allrule|"
    r"trademark|exception|excepmtion|background|copy\d*|test\d*|ceshi\d*|bushangxian|"
    r"db(?:_\d+)?|mianshen\d*|llm|black|auto|quanliang|img|word|ocr|penalty|"
    r"accuracyimprove|1103.*|0325.*|0409|0511|\d+)|selfmodel)+$",
    re.IGNORECASE,
)
VERSION_HEADER_RE = re.compile(r"\*\*同一对象的\s*\d+\s*个版本\*\*[：:]\s*([^\n]+)")

ARCHETYPE_PATTERNS: dict[str, re.Pattern[str]] = {
    "subject_host_isolation": re.compile(
        r"(?:售卖主体|商品主体|宿主|背景中|包装盒|透明保护壳|展示架|模特.*身上|不出现在背景|透出|主体一致性|宿主隔离)",
        re.IGNORECASE,
    ),
    "image_title_conflict": re.compile(
        r"(?:只有商品文本|商品图片未出现|标题.*图片.*矛盾|绝对不要.*参考.*标题|商品名称仅做参考|未出现.*输出\s*false|图文一致)",
        re.IGNORECASE,
    ),
    "common_word_disambiguation": re.compile(
        r"(?:单独出现|唯一出现|最大那个|最大的那一个|普通贝壳|人名|26\s*letters|单词里|不作为商标|常见词|帕尼尼三明治|真实意义|大小写)",
        re.IGNORECASE,
    ),
    "auto_parts_compatibility_obfuscation": re.compile(
        r"(?:适配关键词|suitable\s+for|汽车配件|后备箱垫|汽车品牌|涂抹规避|打码|carparts|car\s*mat|车标|车型)",
        re.IGNORECASE,
    ),
    "design_patent_trade_dress": re.compile(
        r"(?:外观专利|专利|视觉装潢|trade\s*dress|斜纹老花|四角缝线|工程缝线|五金|锁扣|连续.*c.?字形|悬臂|拉链.*螺旋|嵌套管|网格结构|包型)",
        re.IGNORECASE,
    ),
    "anime_derivative_two_step": re.compile(
        r"(?:全局风格检测|核心角色档案|二次创作|二创|同人|动漫|漫画|游戏角色|动漫宇宙|Q版)",
        re.IGNORECASE,
    ),
    "sports_collegiate_celebrity": re.compile(
        r"(?:大学|university|ncaa|足协|橄榄球|体育联盟|nba|mlb|nhl|nfl|球队|队徽|球衣|乐队|歌手|明星|肖像|名人)",
        re.IGNORECASE,
    ),
    "boolean_rule_reverse_elim": re.compile(
        r"(?:反向剔除|免审|排除标准|规则\s*1|条件\s*1|满足以下所有|满足任意一条|满足任一|（规则\d+=是）)",
        re.IGNORECASE,
    ),
    "multi_image_open_set": re.compile(
        r"(?:商品主图|轮播图|sku图|第\d+到第\d+张|tro|多图|全图扫描|开放|多规格组合图)",
        re.IGNORECASE,
    ),
    "fuzzy_ocr_deformation": re.compile(
        r"(?:音节|拼写近似|ocr|遮挡|裁剪|断裂|倒写|变形|模糊|被遮盖|变体)",
        re.IGNORECASE,
    ),
}


def audit_template_hygiene(record: dict[str, Any]) -> dict[str, Any]:
    """Audits one raw template record for the 5 known hygiene/contamination classes."""
    title = str(record.get("title") or "").strip()
    body = str(record.get("body_head") or record.get("body") or "")
    chars = int(record.get("chars") or len(body))

    flags: list[str] = []
    paste_reasons: list[str] = []

    if TEST_JUNK_TITLE_RE.search(title) or TEST_JUNK_BODY_RE.search(body) or chars < 20:
        flags.append("test_junk")

    if AUXILIARY_NON_IP_RE.search(title) or AUXILIARY_BODY_RE.search(body):
        flags.append("non_ip_auxiliary")

    for rule_name, title_pat, body_pat, reason in CROSS_ENTITY_PASTE_RULES:
        if title_pat.search(title) and body_pat.search(body):
            # Only flag Marvel/Disney if Marvel keywords don't actually appear in body
            if rule_name == "marvel_title_disney_body" and re.search(r"marvel|复仇者|漫威", body, re.IGNORECASE):
                continue
            flags.append("cross_entity_paste_bug")
            paste_reasons.append(f"{rule_name}: {reason}")

    sanitized_body = body
    if HARDCODED_TITLE_LEAK_RE.search(sanitized_body):
        flags.append("hardcoded_title_leak")
        sanitized_body = HARDCODED_TITLE_LEAK_RE.sub(
            lambda m: m.group(0).replace(next(g for g in m.groups() if g), "#GOODS_TEXT_INFO#"),
            sanitized_body,
        )

    if BROKEN_JSON_RE.search(sanitized_body):
        flags.append("broken_json_schema")
        sanitized_body = re.sub(r"(?<![a-zA-Z])jason(?![a-zA-Z])", "json", sanitized_body, flags=re.IGNORECASE)
        sanitized_body = re.sub(r"(?<![a-zA-Z])(?:ture|treue)(?![a-zA-Z])", "true", sanitized_body, flags=re.IGNORECASE)
        sanitized_body = sanitized_body.replace("default形式", "json形式")
        sanitized_body = sanitized_body.replace('("res"', '{"res"').replace('【"res"', '{"res"')
        sanitized_body = sanitized_body.replace('("reason"', '{"reason"').replace('"reason"：', '"reason": ')

    if "test_junk" in flags:
        disposition = "quarantine_test_junk"
    elif "cross_entity_paste_bug" in flags:
        disposition = "quarantine_paste_bug"
    elif "non_ip_auxiliary" in flags:
        disposition = "route_auxiliary_non_ip"
    else:
        disposition = "active_ip"

    return {
        "disposition": disposition,
        "flags": sorted(set(flags)),
        "paste_bug_reasons": paste_reasons,
        "needs_template_fix": disposition == "quarantine_paste_bug",
        "sanitized_body": sanitized_body,
    }


def canonicalize_template_family(
    title: str,
    rel: list[str] | None = None,
    body_head: str = "",
) -> str:
    """Folds multi-version template names into a canonical `template_family_id`."""
    candidates: list[str] = []
    m_ver = VERSION_HEADER_RE.search(body_head)
    if m_ver:
        raw_list = re.split(r"[、,\s]+", m_ver.group(1).strip())
        if raw_list and raw_list[0]:
            candidates.append(raw_list[0])
    candidates.append(title)

    # Prefer the shortest clean stem derived from version header or title
    stems: list[str] = []
    for cand in candidates:
        s = FAMILY_PREFIX_RE.sub("", cand.strip())
        # Iteratively strip stacked suffixes like `_llm_black` or `_strategy1`
        for _ in range(3):
            nxt = FAMILY_SUFFIX_RE.sub("", s)
            if nxt == s or not nxt:
                break
            s = nxt
        slug = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", s.lower()).strip("_")
        if slug:
            stems.append(slug)

    best_slug = min(stems, key=lambda x: (len(x), x)) if stems else ""
    if (not best_slug or best_slug in {"brand", "general", "test"}) and rel:
        rel_en = re.search(r"\(([^()]+)\)", str(rel[0]))
        rel_raw = rel_en.group(1) if rel_en else str(rel[0])
        rel_slug = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", rel_raw.lower()).strip("_")
        if rel_slug:
            best_slug = rel_slug

    if not best_slug:
        digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:10]
        return f"tpl_fam_{digest}"
    return f"tpl_fam_{best_slug}"


def classify_audit_archetypes(title: str, body_head: str) -> list[str]:
    """Classifies a template into 1 or more of the 10 production cognitive archetypes."""
    combined = f"{title}\n{body_head}"
    matched = [arch for arch in AUDIT_ARCHETYPES if ARCHETYPE_PATTERNS[arch].search(combined)]
    if not matched:
        matched.append("boolean_rule_reverse_elim")
    return matched


CLAUSE_LINE_RE = re.compile(
    r"(?m)^(?:\s*>?\s*)?(?:[1-9]\d?[\.、\)]|规则\s*\d+[:：]?|条件\s*\d+[:：]?|[一二三四五六]、)\s*(.+)$"
)
EXCLUSION_CLAUSE_RE = re.compile(r"(?:排除|免审|不构成|反向剔除|豁免|不适用|不作为商标|输出\s*false|判为否)")


def extract_rule_skeleton(clean_tpl: dict[str, Any]) -> dict[str, Any]:
    """Extracts atomic clauses, boolean logic mode, modality priority, and output contract."""
    title = str(clean_tpl.get("title") or "")
    body = str(clean_tpl.get("sanitized_body") or clean_tpl.get("body_head") or "")
    arches = set(clean_tpl.get("archetypes") or [])

    atomic_clauses: list[str] = []
    exclusion_clauses: list[str] = []
    for m in CLAUSE_LINE_RE.finditer(body):
        clause_txt = re.sub(r"\s+", " ", m.group(1).strip()).strip("> ")
        if not clause_txt:
            continue
        if EXCLUSION_CLAUSE_RE.search(clause_txt):
            exclusion_clauses.append(clause_txt[:140])
        else:
            atomic_clauses.append(clause_txt[:140])

    if not atomic_clauses:
        atomic_clauses = [f"核验售卖商品主体是否包含 {title} 指定受保护视觉或文字要素"]

    if re.search(r"(?:反向剔除|快速免审|排除标准)", body):
        logic_mode = "reverse_elimination"
    elif re.search(r"(?:（规则\d+=.+）[且或]|且（|（.*）或（)", body):
        logic_mode = "boolean_tree"
    elif re.search(r"(?:两步|第一步|第二步|阶段一|阶段二|两步走)", body):
        logic_mode = "two_step_gate"
    elif re.search(r"(?:同时满足|全部满足|全部条件|所有条件)", body):
        logic_mode = "all_and"
    else:
        logic_mode = "any_or"

    if "multi_image_open_set" in arches or re.search(r"(?:主图|轮播图|sku图|多图)", body, re.IGNORECASE):
        modality_scope = "multi_image_sku"
    elif "image_title_conflict" in arches or re.search(
        r"(?:只结合商品图案|绝对不要.*参考.*标题|图片未出现.*(?:false|否)|商品名称仅做参考)",
        body,
    ):
        modality_scope = "image_overrides_title"
    elif re.search(r"(?:仅基于视觉|仅通过外观|仅根据图片)", body):
        modality_scope = "image_only"
    else:
        modality_scope = "image_and_title"

    output_contract = (
        "open_set_dict"
        if re.search(r"ip_names|ip_content|ip_products", body, re.IGNORECASE)
        else "json_res_reason"
    )
    return {
        "atomic_clauses": atomic_clauses[:6],
        "exclusion_clauses": exclusion_clauses[:4],
        "logic_mode": logic_mode,
        "modality_scope": modality_scope,
        "output_contract": output_contract,
    }


def _clause_binding_flip_note(arches: list[str], skeleton: dict[str, Any]) -> tuple[str, str]:
    """Returns `(decisive_positive_evidence, single_clause_flip_negative_fact)` for rule grounding."""
    primary = arches[0] if arches else "boolean_rule_reverse_elim"
    mapping = {
        "subject_host_isolation": (
            "标识直接印制/压印在售卖商品主体正表面，非包装盒或背景展示架",
            "商品主体表面完全空白，疑似标识仅出现在包装背景展示架或透明壳透出底层设备上",
        ),
        "image_title_conflict": (
            "商品主体图像清晰呈现对应商标图形与文字，且与标题一致",
            "商品标题出现该品牌词，但商品主体图片视觉画面完全未出现对应标识或特征",
        ),
        "common_word_disambiguation": (
            "涉案单词独立成行且字号显著大于周边文本，结合专有视觉徽记指代明确",
            "涉案词汇仅为普通英语句子修饰词或26字母通用配件之一，缺失专有视觉锚点",
        ),
        "auto_parts_compatibility_obfuscation": (
            "商品主体存在刻意涂抹/马赛克遮挡车标规避行为，超出适配说明豁免范围",
            "标题仅以 compatible for/fits 声明适配车型，且脚垫/配件主体无商标及涂抹规避",
        ),
        "design_patent_trade_dress": (
            "同时命中连续C字悬臂结构/专属五金锁扣/双轨斜向工程缝线全部必备特征",
            "缺少关键专利支撑结构或专属五金锁扣，仅余行业通用几何轮廓与常规直线车线",
        ),
        "anime_derivative_two_step": (
            "通过第一步全局画风筛选且第二步精确命中角色专属发型轮廓与配饰组合",
            "虽与目标动漫画风近似，但关键发型、徽记及配饰特征组合不成立（独立原创角色）",
        ),
        "sports_collegiate_celebrity": (
            "商品主体清晰呈现官方队徽/校徽及配套名称与球衣编号组合",
            "仅包含普通运动条纹或通用数字，缺失可指向特定球队、高校或名人的专属组合要素",
        ),
        "boolean_rule_reverse_elim": (
            "逐条满足核心规则前置条件，且未命中任何反向剔除或免审例外条款",
            "虽触发初筛表层特征，但翻转了关键合取但书条件或命中反向剔除免审分支",
        ),
        "multi_image_open_set": (
            "主图与轮播图均一致证实商品主体存在目标受保护商标或版权图案",
            "仅关联道具参考图出现相似细节，主图及多SKU实拍主体均未携带目标要素",
        ),
        "fuzzy_ocr_deformation": (
            "对遮挡/倒写/音节近似字符完成OCR拓扑还原后确认落入商标变形管控范围",
            "经OCR逐字拓扑比对后实为完全不同语义与构型的常规词汇，未构成近似混淆",
        ),
    }
    pos, neg = mapping.get(
        primary,
        ("全部核心规则前置要件均由可见实证支撑", "翻转一项决定性规则要件导致规则链路不闭合"),
    )
    if skeleton.get("modality_scope") == "image_overrides_title" and primary != "image_title_conflict":
        neg = "尽管商品标题包含关键词，但依据图像优先规则核验主体图片无对应标识"
    return pos, neg


def build_rule_grounded_sft_triplets(clean_tpl: dict[str, Any], idx: int) -> list[dict[str, Any]]:
    """Builds 3 fine-grained rule-bound SFT scenarios per template family.

    Ensures CPT-memorized entity/visual knowledge actively fires inside real audit rule
    evaluation (Positive + Single-Clause-Flip Hard Negative + Clean-Direct Twin).
    NEVER fed into CPT (`is_mutable_rule_sft=True`).
    """
    arches = list(clean_tpl.get("archetypes") or ["boolean_rule_reverse_elim"])
    primary_arch = arches[0]
    tfam = str(clean_tpl["template_family_id"])
    title = str(clean_tpl["title"])
    rel_label = " / ".join(clean_tpl.get("rel") or []) or title
    skeleton = clean_tpl.get("rule_skeleton") or extract_rule_skeleton(clean_tpl)

    clauses_block = "\n".join(
        f"[R{i}] {c}" for i, c in enumerate(skeleton["atomic_clauses"][:4], start=1)
    )
    if skeleton["exclusion_clauses"]:
        clauses_block += "\n" + "\n".join(
            f"[E{i}] 豁免/剔除条件：{c}"
            for i, c in enumerate(skeleton["exclusion_clauses"][:2], start=1)
        )

    pos_fact, neg_flip_fact = _clause_binding_flip_note(arches, skeleton)
    rule_header = (
        f"【本次审核给定规则（逻辑模式={skeleton['logic_mode']}，模态优先级={skeleton['modality_scope']}）】\n"
        f"{clauses_block}\n"
        f"待核查对象：{rel_label}（模板族 {tfam}） | 商品文本：#GOODS_TEXT_INFO#"
    )

    pos_json = json.dumps(
        {
            "res": True,
            "reason": f"[{primary_arch}] 逐条核验通过（{skeleton['logic_mode']}）：{pos_fact}，且未命中豁免剔除条件。",
        },
        ensure_ascii=False,
    )
    neg_json = json.dumps(
        {
            "res": False,
            "reason": f"[{primary_arch}] 单条件翻转不成立（{skeleton['modality_scope']}）：{neg_flip_fact}。",
        },
        ensure_ascii=False,
    )
    sys_msg = (
        "你是电商合规与知识产权审核专家。必须将内化的品牌/IP视觉本体知识严格绑定到本次给定规则的每一条前置条件与豁免但书上逐项求值，并按协议输出合法 JSON。"
    )

    # 1. Clause-Satisfied Positive (Think-ON)
    row_pos = {
        "sample_id": f"tpl_rule_pos_{idx:04d}_{tfam}",
        "doc_family_id": tfam,
        "template_family_id": tfam,
        "template_title": title,
        "archetype": primary_arch,
        "rule_triplet_role": "clause_satisfied_positive",
        "logic_mode": skeleton["logic_mode"],
        "modality_scope": skeleton["modality_scope"],
        "channel": "rule_grounded_audit_sft",
        "is_mutable_rule_sft": True,
        "enable_thinking": True,
        "messages": [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": f"{rule_header}\n当前视觉与文本观察：{pos_fact}。\n请逐条求值规则并返回 JSON `{{\"res\": bool, \"reason\": str}}`。",
            },
            {
                "role": "assistant",
                "content": (
                    f"<think>\n我先调取 {rel_label} 的核心视觉与本体锚点，再按 {skeleton['logic_mode']} 逻辑逐条核验 [R1..Rk]：\n"
                    f"1. 主体与模态核查（{skeleton['modality_scope']}）：{pos_fact}，满足核心触发条件；\n"
                    f"2. 例外与剔除核查：未命中任何 [Ex] 豁免或反向剔除条款。因此规则链路闭合，裁决 res=true。\n</think>\n\n{pos_json}"
                ),
            },
        ],
    }

    # 2. Single-Clause-Flip Hard Negative (Think-ON)
    row_neg = {
        "sample_id": f"tpl_rule_neg_{idx:04d}_{tfam}",
        "doc_family_id": tfam,
        "template_family_id": tfam,
        "template_title": title,
        "archetype": primary_arch,
        "rule_triplet_role": "single_clause_flip_negative",
        "logic_mode": skeleton["logic_mode"],
        "modality_scope": skeleton["modality_scope"],
        "channel": "rule_grounded_audit_sft",
        "is_mutable_rule_sft": True,
        "enable_thinking": True,
        "messages": [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": f"{rule_header}\n当前视觉与文本观察：{neg_flip_fact}。\n请逐条求值规则并返回 JSON `{{\"res\": bool, \"reason\": str}}`。",
            },
            {
                "role": "assistant",
                "content": (
                    f"<think>\n虽然存在与 {rel_label} 表层相关的关键词或风格线索，但按 {skeleton['logic_mode']} 与 {skeleton['modality_scope']} 严格逐条求值：\n"
                    f"决定性条件发生翻转——{neg_flip_fact}。不得跳过规则约束凭关键词直觉误判，裁决 res=false。\n</think>\n\n{neg_json}"
                ),
            },
        ],
    }

    # 3. Clean-Direct Rule Twin (Think-OFF anti-collapse)
    direct_role_is_pos = (idx % 2) == 0
    direct_fact = pos_fact if direct_role_is_pos else neg_flip_fact
    direct_json = pos_json if direct_role_is_pos else neg_json
    row_direct = {
        "sample_id": f"tpl_rule_direct_{idx:04d}_{tfam}",
        "doc_family_id": tfam,
        "template_family_id": tfam,
        "template_title": title,
        "archetype": primary_arch,
        "rule_triplet_role": "clean_direct_rule_twin",
        "logic_mode": skeleton["logic_mode"],
        "modality_scope": skeleton["modality_scope"],
        "channel": "rule_grounded_audit_sft",
        "is_mutable_rule_sft": True,
        "enable_thinking": False,
        "direct_source": "clean_twin",
        "messages": [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": f"{rule_header}\n当前视觉与文本观察：{direct_fact}。\n请依据规则直接输出 JSON `{{\"res\": bool, \"reason\": str}}`。",
            },
            {
                "role": "assistant",
                "content": f"规则核验要点（{skeleton['logic_mode']}/{skeleton['modality_scope']}）：{direct_fact}。\n{direct_json}",
            },
        ],
    }
    return [row_pos, row_neg, row_direct]


def _build_sft_rule_scenario(clean_tpl: dict[str, Any], idx: int) -> dict[str, Any]:
    """Backward-compatible helper returning the primary rule-grounded SFT sample."""
    return build_rule_grounded_sft_triplets(clean_tpl, idx)[0]


def _build_cpt_ontology_seed(clean_tpl: dict[str, Any]) -> dict[str, Any] | None:
    """Extracts stable ontology/visual-disambiguation gap seeds for CPT & ImageGen v2."""
    arches = set(clean_tpl["archetypes"])
    ontology_arches = arches & {
        "design_patent_trade_dress",
        "sports_collegiate_celebrity",
        "auto_parts_compatibility_obfuscation",
        "common_word_disambiguation",
        "anime_derivative_two_step",
    }
    if not ontology_arches:
        return None
    if "design_patent_trade_dress" in ontology_arches:
        domain = "design_patent"
    elif "sports_collegiate_celebrity" in ontology_arches:
        domain = "federation"
    elif "anime_derivative_two_step" in ontology_arches:
        domain = "ip"
    else:
        domain = "brand"
    return {
        "entity_id": f"tpl_seed_{clean_tpl['template_family_id']}",
        "template_family_id": clean_tpl["template_family_id"],
        "doc_family_id": clean_tpl["template_family_id"],
        "domain": domain,
        "archetypes": sorted(ontology_arches),
        "title": clean_tpl["title"],
        "rel_entities": clean_tpl.get("rel") or [],
        "requires_standard_ref": True,
        "source_template_ids": clean_tpl.get("source_ids") or [],
    }


def run_template_registry_pipeline(
    templates: list[dict[str, Any]] | Path,
    output_dir: Path,
    *,
    batch_size: int = 5000,
    shard_index: int = 0,
    num_shards: int = 1,
    resume: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Executes batched hygiene audit, multi-version folding, and 10-archetype classification."""
    del seed
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_path = output_dir / CANONICAL_STORE_LAYOUT["templates"]["clean_file"]
    quarantine_path = output_dir / CANONICAL_STORE_LAYOUT["templates"]["quarantine_file"]
    exclusion_map_path = output_dir / CANONICAL_STORE_LAYOUT["templates"]["exclusion_map"]
    sft_rules_path = output_dir / CANONICAL_STORE_LAYOUT["templates"]["sft_rules_file"]
    cpt_seeds_path = output_dir / CANONICAL_STORE_LAYOUT["templates"]["cpt_seeds_file"]
    report_path = output_dir / CANONICAL_STORE_LAYOUT["templates"]["report_file"]

    staged_all_path = output_dir / CANONICAL_STORE_LAYOUT["templates"]["clean_file"].replace(
        "template_registry_clean.jsonl", "_staged_audited.jsonl"
    )
    cfg = BatchConfig(
        batch_size=batch_size,
        shard_index=shard_index,
        num_shards=num_shards,
        resume=resume,
    )

    def _audit_batch(batch_rows: list[dict[str, Any]], _b_idx: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rec in batch_rows:
            title = str(rec.get("title") or "").strip()
            rel = [str(x) for x in (rec.get("rel") or [])]
            hyg = audit_template_hygiene(rec)
            tfam = canonicalize_template_family(title, rel, hyg["sanitized_body"])
            arches = classify_audit_archetypes(title, hyg["sanitized_body"])
            item = {
                "id": rec.get("id"),
                "title": title,
                "chars": int(rec.get("chars") or len(str(rec.get("body_head") or ""))),
                "rel": rel,
                "template_family_id": tfam,
                "disposition": hyg["disposition"],
                "hygiene_flags": hyg["flags"],
                "paste_bug_reasons": hyg["paste_bug_reasons"],
                "needs_template_fix": hyg["needs_template_fix"],
                "archetypes": arches,
                "sanitized_body": hyg["sanitized_body"],
            }
            if hyg["disposition"] == "active_ip":
                item["rule_skeleton"] = extract_rule_skeleton(item)
            out.append(item)
        return out

    inputs_arg: list[Path] | list[dict[str, Any]] = (
        [templates] if isinstance(templates, Path) else list(templates)
    )
    batch_stats = run_batched_stage(
        inputs_arg,
        staged_all_path,
        _audit_batch,
        config=cfg,
    )

    clean_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    exclusion_map: dict[str, list[str]] = defaultdict(list)
    disposition_counts: Counter[str] = Counter()
    hygiene_flag_counts: Counter[str] = Counter()
    archetype_counts: Counter[str] = Counter()

    for item in iter_records_stream([staged_all_path]):
        disp = item["disposition"]
        disposition_counts[disp] += 1
        for fl in item.get("hygiene_flags") or []:
            hygiene_flag_counts[fl] += 1
        tfam = item["template_family_id"]
        if item["title"] not in exclusion_map[tfam]:
            exclusion_map[tfam].append(item["title"])

        if disp == "active_ip":
            clean_rows.append(item)
            for arch in item.get("archetypes") or []:
                archetype_counts[arch] += 1
        else:
            quarantine_rows.append(item)

    # Fold clean rows by canonical template_family_id for SFT rule scenarios & ontology seeds
    clean_by_family: dict[str, dict[str, Any]] = {}
    for row in clean_rows:
        tfam = row["template_family_id"]
        if tfam not in clean_by_family:
            clean_by_family[tfam] = {
                **row,
                "variant_titles": [row["title"]],
                "source_ids": [row["id"]] if row.get("id") is not None else [],
            }
        else:
            existing = clean_by_family[tfam]
            if row["title"] not in existing["variant_titles"]:
                existing["variant_titles"].append(row["title"])
            if row.get("id") is not None:
                existing["source_ids"].append(row["id"])
            existing["archetypes"] = sorted(set(existing["archetypes"]) | set(row["archetypes"]))
            cur_skel = existing.get("rule_skeleton") or {}
            new_skel = row.get("rule_skeleton") or {}
            if new_skel:
                merged_clauses = list(
                    dict.fromkeys((cur_skel.get("atomic_clauses") or []) + (new_skel.get("atomic_clauses") or []))
                )
                merged_excl = list(
                    dict.fromkeys((cur_skel.get("exclusion_clauses") or []) + (new_skel.get("exclusion_clauses") or []))
                )
                cur_skel["atomic_clauses"] = merged_clauses[:6]
                cur_skel["exclusion_clauses"] = merged_excl[:4]
                if new_skel.get("modality_scope") == "image_overrides_title":
                    cur_skel["modality_scope"] = "image_overrides_title"
                existing["rule_skeleton"] = cur_skel

    sft_rule_rows: list[dict[str, Any]] = []
    cpt_seed_rows: list[dict[str, Any]] = []
    logic_mode_counts: Counter[str] = Counter()
    modality_scope_counts: Counter[str] = Counter()
    triplet_role_counts: Counter[str] = Counter()
    for idx, tfam in enumerate(sorted(clean_by_family.keys())):
        fam_entry = clean_by_family[tfam]
        skel = fam_entry.get("rule_skeleton") or extract_rule_skeleton(fam_entry)
        logic_mode_counts[skel["logic_mode"]] += 1
        modality_scope_counts[skel["modality_scope"]] += 1
        triplets = build_rule_grounded_sft_triplets(fam_entry, idx)
        for tr in triplets:
            triplet_role_counts[tr["rule_triplet_role"]] += 1
        sft_rule_rows.extend(triplets)
        seed_row = _build_cpt_ontology_seed(fam_entry)
        if seed_row is not None:
            cpt_seed_rows.append(seed_row)

    staged_all_path.unlink(missing_ok=True)
    atomic_write_jsonl(clean_path, clean_rows)
    atomic_write_jsonl(quarantine_path, quarantine_rows)
    atomic_write_json(exclusion_map_path, {k: sorted(v) for k, v in sorted(exclusion_map.items())})
    atomic_write_jsonl(sft_rules_path, sft_rule_rows)
    atomic_write_jsonl(cpt_seeds_path, cpt_seed_rows)

    paste_bug_fixes = [
        {"id": r["id"], "title": r["title"], "reasons": r["paste_bug_reasons"]}
        for r in quarantine_rows
        if r["disposition"] == "quarantine_paste_bug"
    ]

    report = {
        "schema": "template_rule_registry_v1",
        "batch_execution": batch_stats,
        "total_templates_input": len(clean_rows) + len(quarantine_rows),
        "active_ip_templates": len(clean_rows),
        "quarantined_or_auxiliary_templates": len(quarantine_rows),
        "folded_active_families": len(clean_by_family),
        "total_folded_families_including_quarantined": len(exclusion_map),
        "disposition_counts": dict(sorted(disposition_counts.items())),
        "hygiene_flag_counts": dict(sorted(hygiene_flag_counts.items())),
        "archetype_counts": dict(sorted(archetype_counts.items())),
        "rule_skeleton_summary": {
            "logic_mode_counts": dict(sorted(logic_mode_counts.items())),
            "modality_scope_counts": dict(sorted(modality_scope_counts.items())),
        },
        "sft_rule_triplet_counts": dict(sorted(triplet_role_counts.items())),
        "sft_rule_scenarios_rows": len(sft_rule_rows),
        "cpt_ontology_seeds_rows": len(cpt_seed_rows),
        "paste_bug_fix_queue": paste_bug_fixes,
        "artifacts": {
            "template_registry_clean": {"path": str(clean_path), "sha256": sha256_file(clean_path)},
            "template_hygiene_quarantine": {
                "path": str(quarantine_path),
                "sha256": sha256_file(quarantine_path),
            },
            "template_family_exclusion_map": {
                "path": str(exclusion_map_path),
                "sha256": sha256_file(exclusion_map_path),
            },
            "template_sft_rule_scenarios": {
                "path": str(sft_rules_path),
                "sha256": sha256_file(sft_rules_path),
            },
            "template_cpt_ontology_seeds": {
                "path": str(cpt_seeds_path),
                "sha256": sha256_file(cpt_seeds_path),
            },
        },
    }
    atomic_write_json(report_path, report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=Path, default=None, help="JSONL of raw audit templates")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.demo:
        src_path = THIS_DIR / "examples" / "audit_templates_v3_sample.jsonl"
    elif args.templates:
        src_path = args.templates
    else:
        raise SystemExit("Specify --demo or --templates <audit_templates.jsonl>.")

    report = run_template_registry_pipeline(
        src_path,
        args.output_dir,
        batch_size=args.batch_size,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        resume=args.resume,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
