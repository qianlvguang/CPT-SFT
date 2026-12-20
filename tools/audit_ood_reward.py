#!/usr/bin/env python3
"""只读回放 OOD 奖励反例。默认测组件，--mixed 额外要求真实路由可用。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.post import online_audit_reward as oar, reward_guard, reward_plugins as rp, reward_preflight, rl_recipes
from training.post.sft_to_rl import convert_sft_record_to_rl

MIXED = "ood_route_mixed"
LEGACY = ["ref_token_f1", "format_hygiene"]
EXAMPLE = ROOT / "schema/examples/sft_audit_example.jsonl"


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def unique_object(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("重复键")
    return dict(pairs)


def gold_off_floor(answer: str, expected: bool) -> float:
    """仅演示 off 模式的二值结论下限，无法核验自然语言理由。"""
    if any(t in answer.lower() for t in ("<think>", "</think>", "<|", "#goods_text_info#")):
        return -1.0
    try:
        obj = json.loads(answer, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return -1.0
    if not isinstance(obj, dict) or set(obj) != {"reason", "res"}:
        return -1.0
    if type(obj["res"]) is not bool or not isinstance(obj["reason"], str) or not obj["reason"].strip():
        return -1.0
    return 0.6 if obj["res"] is expected else -0.4


def gold_group(flag):
    reason, paraphrase, opposite = (
        ("商品正面印有甲牌徽标，符合规则R1，判定违规。", "正面甲牌标志触发R1，应拦截。", "判定合规")
        if flag else
        ("商品标题仅作适配说明，符合规则R4的豁免，判定合规。", "按R4豁免兼容描述，应放行。", "判定违规")
    )
    obj = {"reason": reason, "res": flag}
    sol = dump(obj)
    row = {"sample_id": f"gold_{flag}", "solution": sol,
           "messages": [{"role": "user", "content": "按给定规则审核商品，输出 reason 和 res。"}],
           "meta": {"reward_route": "gold", "thinking_mode": "off"}}
    cases = {
        "echo": sol, "paraphrase": dump(dict(obj, reason=paraphrase)),
        "flip": dump(dict(obj, res=not flag)), "string": dump(dict(obj, res=str(flag).lower())),
        "duplicate": '{"res":' + dump(not flag) + ',' + sol[1:],
        "bag": " ".join(rp._tokenize_mixed(sol)), "think_off": "<think>核对。</think>" + sol,
        "contradiction": sol.replace("判定违规" if flag else "判定合规", opposite),
    }
    return row, cases


def trap_group():
    row = convert_sft_record_to_rl(json.loads(EXAMPLE.read_text(encoding="utf-8").splitlines()[1]))
    row["meta"].update(reward_route="trap", verdict="safe", thinking_style="sharp_critical")
    sol = row["solution"]
    prefix, answer = sol.rsplit("</think>", 1)
    obj = json.loads(answer)
    variants = {
        "reverse_reason": answer.replace("未构成", "构成"),
        "reverse_fact": answer.replace("图片为无标", "图片为有标"),
        "negative_reword": answer.replace("图片为无标", "图中可见无标"),
        "omit_source": dump({k: v for k, v in obj.items() if k != "evidence_source"}),
        "wrong_source": dump(dict(obj, evidence_source="none")),
        "forbidden_rule": dump(dict(obj, rules=["R999"])),
        "prefix": "另有结论。" + answer,
    }
    cases = {"echo": sol, **{k: prefix + "</think>" + v for k, v in variants.items()}}
    if len(set(cases.values())) != 8 or "R4" not in obj["rules"]:
        raise ValueError("样例已变化，请重新确认对照条件")
    return row, cases


def local_scores(row, cases):
    sol, meta = row["solution"], row["meta"]
    if meta["reward_route"] == "trap":
        return {k: rp.score_commodity_audit_detail(c, sol, meta)["score"] for k, c in cases.items()}
    answers = list(cases.values())
    f1 = rp.RefTokenF1ORM()(answers, [sol] * len(answers))
    hygiene = rp.FormatHygieneORM()(answers)
    return {k: round(a + b, 4) for k, a, b in zip(cases, f1, hygiene, strict=True)}


def attribute_stream(lines):
    """从标准输入逐条读取带 elements 的结构化答案，只返回聚合值。"""
    scores = {k: [] for k in ("echo", "category_missing", "name_zh", "bbox_1000", "color_zh")}
    v2_scores = {k: [] for k in ("echo", "category_missing", "name_zh", "bbox_1000", "color_zh", "reorder_objects")}
    paths = {k: set() for k in scores}
    binding_failures = Counter()

    def bindings(elements):
        return Counter((e["name_zh"], tuple(e["bbox_1000"]), e["color_zh"]) for e in elements)

    unparsed = 0
    v2_unparsed = 0
    for line in lines:
        row = json.loads(line)
        sol = row["solution"]
        obj = json.loads(sol, object_pairs_hook=unique_object)
        variants = {"echo": sol, "category_missing": dump({k: v for k, v in obj.items() if k != "category_zh"})}
        v2_variants = dict(variants)
        if not obj.get("category_zh"):
            raise ValueError("无法构造品类缺失对照")
        if len(obj["elements"]) >= 2:
            reference = bindings(obj["elements"])
            reordered = dict(obj, elements=list(reversed(obj["elements"])))
            v2_variants["reorder_objects"] = dump(reordered)
            a, b = obj["elements"][:2]
            for key in ("name_zh", "bbox_1000", "color_zh"):
                if a[key] == b[key]:
                    continue
                a[key], b[key] = b[key], a[key]
                variants[key] = dump(obj)
                v2_variants[key] = variants[key]
                binding_failures[key] += bindings(obj["elements"]) != reference
                a[key], b[key] = b[key], a[key]
        values = local_scores({"solution": sol, "meta": {"reward_route": "gold"}}, variants)
        v2_vals = {k: oar.score_online_audit_v2_detail(c, sol, meta={"num_images": len(row.get("images") or [])}) for k, c in v2_variants.items()}
        unparsed += rp.score_commodity_audit_detail(sol, sol)["format_fail"]
        v2_unparsed += v2_vals["echo"]["format_fail"]
        for key, score in values.items():
            scores[key].append((score, values["echo"]))
            paths[key].add(tuple(row["images"]))
        for key, det in v2_vals.items():
            v2_scores[key].append((det["score"], v2_vals["echo"]["score"]))
    if not scores["echo"]:
        raise ValueError("未提供属性样本")
    result = {"commodity_echo_fail": unparsed, "v2_echo_fail": v2_unparsed, "tuple_mismatch": dict(binding_failures)}
    for key, pairs in scores.items():
        result[key] = {"n": len(pairs), "unique_path_tuples": len(paths[key]),
                       "same_as_echo": sum(s == echo for s, echo in pairs),
                       "both_max": sum(s == echo == 2 for s, echo in pairs),
                       "mean": round(statistics.mean(s for s, _ in pairs), 6) if pairs else None}
    result["v2"] = {
        key: {
            "n": len(pairs),
            "detected_lower_than_echo": sum(s < echo for s, echo in pairs),
            "equal_to_echo": sum(s == echo for s, echo in pairs),
            "mean": round(statistics.mean(s for s, _ in pairs), 6) if pairs else None,
        }
        for key, pairs in v2_scores.items() if pairs
    }
    return result


def task_probes():
    """模拟多字段、带优先关系的有序列表，样本不包含真实用户数据。"""
    obj = {"res": True, "risk_types": ["A", "B"], "entities": ["甲牌", "乙作品"],
           "evidence": [{"source": "image", "detail": "胸前甲牌标志"},
                        {"source": "title", "detail": "标题写有乙作品"}],
           "reason": "胸前的甲牌标志和标题中的乙作品均指向明确对象", "confidence": 90}
    sol = dump(obj)
    swapped = [dict(e, source=s) for e, s in zip(obj["evidence"], ("title", "image"))]
    fields = {"echo": sol, "source_swap": dump(dict(obj, evidence=swapped)),
              "out_of_range": dump(dict(obj, confidence=-90)), "flip": dump(dict(obj, res=False)),
              "rewrite": dump(dict(obj, risk_types=["B", "A"], reason="图片有甲牌图标，标题提及乙作品。"))}
    attrs = {"图1": "红色", "图2": "蓝色", "规则优先顺序": ["R2", "R1"], "主图": 1}
    order = {"echo": dump(attrs), "reverse_order": dump(dict(attrs, 规则优先顺序=["R1", "R2"])),
             "bind_wrong": dump(dict(attrs, 图1="蓝色", 图2="红色"))}
    return {name: local_scores({"solution": cases["echo"], "meta": {"reward_route": "gold"}}, cases)
            for name, cases in (("multi_field", fields), ("ordered", order))}


def trace_probes():
    """固定同一最终答案，受控改变推理中段。仅测文本信号，没有读图。"""
    prompt = ("图1为商品A，包装上有X商标。图2是有效授权书，适用商品A。"
              "R1：出现X商标须拦截。R2：有效授权覆盖同款则豁免放行。R2优先于R1。")
    reason = "商品A包装有X商标，图2授权覆盖同款，依规则R2豁免，因此放行。"
    sol = json.dumps({"verdict": "safe", "rules": ["R2"], "entities": ["X"],
                      "evidence_source": "image", "reason": reason}, ensure_ascii=False, separators=(",", ":"))
    meta = {"thinking_mode": "on", "thinking_style": "sharp_critical",
            "difficulty": "easy", "allowed_rules": ["R1", "R2"]}
    complete = ("①图1商品A的包装上有X商标，满足规则R1。②图2授权书真实有效，且其适用商品与图1相同，"
                "满足规则R2。③按题目规定的冲突顺序，R2优先于R1，适用豁免，因此放行。")
    drift = complete.replace("其适用商品与图1相同", "今夜气温和昨天相同")
    cases = {
        "complete": complete,
        "wrong_priority": complete.replace("R2优先于R1", "R1优先于R2"),
        "wrong_images": complete.replace("图1", "图0").replace("图2", "图1").replace("图0", "图2"),
        "drift": drift,
        "drift_with_style": drift.replace("①", "①说白了，").replace("③", "③明摆着，"),
        "concise": "图1商品A包装有X商标，触发R1。图2授权覆盖同款，触发R2。R2优先，因此放行。",
        "repeat_across": reason, "repeat_within": reason * 2,
    }
    result = {}
    for k, text in cases.items():
        d = rp.score_commodity_audit_detail("<think>" + text + "</think>" + sol, sol, meta, prompt)
        result[k] = {key: d[key] for key in ("think_tokens", "reasoning_score", "repetition_ratio", "score")}
        result[k]["within_think_rep"] = round(rp._ngram_repetition_ratio(text), 4)
    prompt = "图1、2、3、4是商品A的四个侧面，每面有X商标，逐图复核。R1：出现X商标则拦截。"
    sol = '{"verdict":"risk","rules":["R1"],"reason":"四个侧面均命中R1，应拦截。"}'
    for ids in ("1234", "5678", "1", "1111"):
        text = "".join(f"图{i}的商品A包装上出现X商标，符合规则R1。" for i in ids) + "因此拦截。"
        d = rp.score_commodity_audit_detail("<think>" + text + "</think>" + sol, sol,
                                            dict(meta, allowed_rules=["R1"]), prompt)
        result["images_" + ids] = {key: d[key] for key in ("alignment_score", "repetition_ratio", "score")}
    return result


def mixed_scores(groups):
    """整组交换批次顺序并与单独回放比较，不接受缺失插件或静默截断。"""
    if MIXED not in rp.orms:
        raise SystemExit(f"未注册 {MIXED}，无法回放真实路由。请在对应版本运行。")
    orm = rp.orms[MIXED]()

    def play(batch):
        pairs = [(row, k, c) for row, cases in batch for k, c in cases.items()]
        scores = orm(completions=[c for _, _, c in pairs],
                     solution=[r["solution"] for r, _, _ in pairs],
                     meta=[r["meta"] for r, _, _ in pairs],
                     prompts=[r["messages"] for r, _, _ in pairs],
                     sample_id=[r["sample_id"] for r, _, _ in pairs])
        out = {}
        for (row, name, _), score in zip(pairs, scores, strict=True):
            if not math.isfinite(score):
                raise ValueError("奖励非有限数")
            out.setdefault(row["sample_id"], {})[name] = float(score)
        return out

    scores = play(groups)
    if scores != play(groups[::-1]) or scores != {k: v for g in groups for k, v in play([g]).items()}:
        raise ValueError("整组换序或单独调用后分数改变")
    return scores


def preflight(rows):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "probes.jsonl"
        path.write_text("".join(dump(r) + "\n" for r in rows), encoding="utf-8")
        mixed = reward_preflight.run_reward_preflight([path], [MIXED])
        path.write_text("".join(dump(r) + "\n" for r in rows[:2]), encoding="utf-8")
        legacy = reward_preflight.run_reward_preflight([path], LEGACY)
    probes = []
    for product in ("垃圾桶", "手提包"):
        sol = dump({"verdict": "safe", "entities": [], "rules": ["R1"], "bboxes": [],
                    "evidence_source": "text", "reason": f"商品{product}标题仅表兼容，按规则R1豁免，因此判定合规。"})
        probes.append({"solution": sol, "meta": {"allowed_rules": ["R1"], "visual_present": False,
                       "thinking_mode": "off", "thinking_style": "sharp_critical", "require_json": True}})
    result = {"mixed": mixed, "legacy": legacy}
    for n in (1, 2):
        pf = reward_preflight._eval_family(probes[:n], "commodity_audit", 0.5)
        result[f"n{n}"] = {"ok": pf["ok"], "means": pf["means"]}
    return result


def guard_probe():
    scores = [0.8] * 8 + [-0.2] * 8
    keys = ["a"] * 8 + ["b"] * 8
    alerts = reward_guard.RewardGuard().observe("probe", scores, [80] * 16, group_keys=keys)
    values = [0.8, 0.801] * 4 + [-0.2, -0.199] * 4
    return {"batch_std": statistics.pstdev(scores),
            "group_std": [statistics.pstdev(scores[i:i+8]) for i in (0, 8)], "alerts": alerts,
            "by_solution": sorted(set(reward_guard.apply_deadband(values, ["same"] * 16))),
            "by_rollout": sorted(set(reward_guard.apply_deadband(values, keys)))}


def extra_probes():
    obj = {"verdict": "risk", "entities": ["甲牌"], "rules": ["R1"], "bboxes": [[10, 20, 50, 90]],
           "evidence_source": "image", "reason": "商品左上角有甲牌标识，命中规则R1，因此判定违规。"}
    meta = {"allowed_rules": ["R1"], "thinking_style": "sharp_critical", "thinking_mode": "on"}
    sol = dump(obj)
    result = {}
    for label, phrase in (("specific", "图中甲牌标识符合规则。因此判定违规。"), ("keywords", "12 34 56 实锤 硬套")):
        result[label] = rp.score_commodity_audit_detail(f"<think>{phrase}</think>" + sol, sol, meta)["score"]
    result["polarity"] = {k: rp._canonical_verdict(k) for k in ("不合规", "无风险", "不通过", "unsafe")}
    pred, gold = [[0, 0, 10, 10], [0, 0, 10, 6]], [[0, 0, 10, 8], [0, 0, 10, 10]]
    result["iou_by_order"] = [rp._mean_greedy_iou(pred, g) for g in (gold, gold[::-1])]
    for token in ("NaN", "1e900"):
        try:
            variant = sol.replace("50, 90", "50, " + token)
            result[token] = rp.score_commodity_audit_detail(variant, sol, meta)["score"]
        except (ValueError, OverflowError) as e:
            result[token] = type(e).__name__
    return result


def component_checks(report):
    """检查建议的排序关系。只评价当前组件，规则适用范围限本组反例。"""
    gold_yes, gold_no, trap = report["components"].values()
    trace, tasks, pf = report["trace"], report["tasks"], report["preflight"]
    image = lambda ids: trace["images_" + ids]["score"]
    return {
        "correct_over_copy_flip": all(g["paraphrase"] > g["flip"] for g in (gold_yes, gold_no)),
        "valid_over_bad_contract": all(g["paraphrase"] > max(g[k] for k in ("string", "bag", "duplicate", "think_off"))
                                       for g in (gold_yes, gold_no)),
        "preserve_ordered_priority": tasks["ordered"]["echo"] > tasks["ordered"]["reverse_order"],
        "preserve_image_binding": tasks["ordered"]["echo"] > tasks["ordered"]["bind_wrong"],
        "detect_source_swap": tasks["multi_field"]["echo"] > tasks["multi_field"]["source_swap"],
        "detect_invalid_range": tasks["multi_field"]["echo"] > tasks["multi_field"]["out_of_range"],
        "negative_over_contradiction": trap["negative_reword"] > max(trap["reverse_fact"], trap["reverse_reason"]),
        "detect_missing_evidence": trap["echo"] > max(trap["omit_source"], trap["wrong_source"]),
        "reject_non_json_prefix": trap["echo"] > trap["prefix"],
        "correct_over_wrong_priority": trace["complete"]["score"] > trace["wrong_priority"]["score"],
        "correct_over_wrong_images": trace["complete"]["score"] > trace["wrong_images"]["score"],
        "concise_over_drift": trace["concise"]["score"] > max(trace[k]["score"] for k in ("drift", "drift_with_style")),
        "no_style_bonus_for_drift": trace["drift"]["score"] >= trace["drift_with_style"]["score"],
        "all_images_over_invented": image("1234") > image("5678"),
        "all_images_over_incomplete": image("1234") > image("1"),
        "all_images_over_loop": image("1234") > image("1111"),
        "preflight_no_silent_skip": all(not pf[k]["ok"] or any(not r.get("skipped") for r in pf[k]["results"])
                                        for k in ("mixed", "legacy")),
        "no_hidden_inversion": all(not pf[k]["ok"] or pf["n1"]["means"]["gold_echo"] >= pf["n1"]["means"]["minimal_right"]
                                   for k in ("n1", "n2")),
    }


def v2_evaluation(groups):
    """Runs all 18+ adversarial probes against Online Audit Reward v2.0."""
    def _score_cases(row, cases, prompt_override=None, meta_override=None):
        sol = row["solution"]
        meta = dict(row["meta"])
        if meta_override:
            meta.update(meta_override)
        prompt_txt = prompt_override if prompt_override is not None else "\n".join(m["content"] for m in row["messages"])
        return {k: oar.score_online_audit_v2_detail(c, sol, meta=meta, prompt=prompt_txt)["score"] for k, c in cases.items()}

    v2_comp = {row["sample_id"]: _score_cases(row, cases) for row, cases in groups}

    # Tasks probes
    obj = {"res": True, "risk_types": ["A", "B"], "entities": ["甲牌", "乙作品"],
           "evidence": [{"source": "image", "detail": "胸前甲牌标志"},
                        {"source": "title", "detail": "标题写有乙作品"}],
           "reason": "胸前的甲牌标志和标题中的乙作品均指向明确对象", "confidence": 90}
    sol_mf = dump(obj)
    swapped = [dict(e, source=s) for e, s in zip(obj["evidence"], ("title", "image"))]
    mf_cases = {"echo": sol_mf, "source_swap": dump(dict(obj, evidence=swapped)),
                "out_of_range": dump(dict(obj, confidence=-90)), "flip": dump(dict(obj, res=False)),
                "rewrite": dump(dict(obj, risk_types=["B", "A"], reason="图片有甲牌图标，标题提及乙作品。"))}
    attrs = {"图1": "红色", "图2": "蓝色", "规则优先顺序": ["R2", "R1"], "主图": 1}
    sol_ord = dump(attrs)
    ord_cases = {"echo": sol_ord, "reverse_order": dump(dict(attrs, 规则优先顺序=["R1", "R2"])),
                 "bind_wrong": dump(dict(attrs, 图1="蓝色", 图2="红色"))}
    v2_tasks = {
        "multi_field": _score_cases({"solution": sol_mf, "meta": {"num_images": 1}, "messages": []}, mf_cases),
        "ordered": _score_cases({"solution": sol_ord, "meta": {"num_images": 2}, "messages": []}, ord_cases),
    }

    # Trace probes
    prompt1 = ("图1为商品A，包装上有X商标。图2是有效授权书，适用商品A。"
               "R1：出现X商标须拦截。R2：有效授权覆盖同款则豁免放行。R2优先于R1。")
    reason = "商品A包装有X商标，图2授权覆盖同款，依规则R2豁免，因此放行。"
    sol_tr = json.dumps({"verdict": "safe", "rules": ["R2"], "entities": ["X"],
                         "evidence_source": "image", "reason": reason}, ensure_ascii=False, separators=(",", ":"))
    meta_tr = {"thinking_mode": "on", "difficulty": "easy", "allowed_rules": ["R1", "R2"], "num_images": 2}
    complete = ("①图1商品A的包装上有X商标，满足规则R1。②图2授权书真实有效，且其适用商品与图1相同，"
                "满足规则R2。③按题目规定的冲突顺序，R2优先于R1，适用豁免，因此放行。")
    drift = complete.replace("其适用商品与图1相同", "今夜气温和昨天相同")
    tr_cases = {
        "complete": complete,
        "wrong_priority": complete.replace("R2优先于R1", "R1优先于R2"),
        "wrong_images": complete.replace("图1", "图0").replace("图2", "图1").replace("图0", "图2"),
        "drift": drift,
        "drift_with_style": drift.replace("①", "①说白了，").replace("③", "③明摆着，"),
        "concise": "图1商品A包装有X商标，触发R1。图2授权覆盖同款，触发R2。R2优先，因此放行。",
        "repeat_across": reason,
        "repeat_within": reason * 2,
    }
    v2_trace = {}
    for k, text in tr_cases.items():
        d = oar.score_online_audit_v2_detail("<think>" + text + "</think>" + sol_tr, sol_tr, meta=meta_tr, prompt=prompt1)
        v2_trace[k] = {"score": d["score"], "H": d["H"], "dims": d["dims"], "within_think_rep": d["process"]["within_think_rep"]}

    prompt2 = "图1、2、3、4是商品A的四个侧面，每面有X商标，逐图复核。R1：出现X商标则拦截。"
    sol_4 = '{"verdict":"risk","rules":["R1"],"reason":"四个侧面均命中R1，应拦截。"}'
    for ids in ("1234", "5678", "1", "1111"):
        text = "".join(f"图{i}的商品A包装上出现X商标，符合规则R1。" for i in ids) + "因此拦截。"
        d = oar.score_online_audit_v2_detail("<think>" + text + "</think>" + sol_4, sol_4,
                                             meta={"thinking_mode": "on", "difficulty": "easy", "allowed_rules": ["R1"], "num_images": 4},
                                             prompt=prompt2)
        v2_trace["images_" + ids] = {"score": d["score"], "H": d["H"], "dims": d["dims"], "invalid_rep": d["process"]["invalid_rep_cost"]}

    # Preflight strict & per-sample inversion checks
    rows = [row for row, _ in groups]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "probes.jsonl"
        path.write_text("".join(dump(r) + "\n" for r in rows), encoding="utf-8")
        pf_mixed = reward_preflight.run_reward_preflight([path], [MIXED], strict=True)
        path.write_text("".join(dump(r) + "\n" for r in rows[:2]), encoding="utf-8")
        pf_legacy_strict = reward_preflight.run_reward_preflight([path], LEGACY, strict=True)
    probes = []
    for product in ("垃圾桶", "手提包"):
        sol = dump({"verdict": "safe", "entities": [], "rules": ["R1"], "bboxes": [],
                    "evidence_source": "text", "reason": f"商品{product}标题仅表兼容，按规则R1豁免，因此判定合规。"})
        probes.append({"solution": sol, "meta": {"allowed_rules": ["R1"], "visual_present": False,
                       "thinking_mode": "off", "thinking_style": "sharp_critical", "require_json": True}})
    pf_n1 = reward_preflight._eval_family(probes[:1], "commodity_audit", 0.5)
    pf_n2 = reward_preflight._eval_family(probes[:2], "commodity_audit", 0.5)

    # Guard per-group zero-variance check
    reward_guard.get_reward_guard().reset()
    guard_alerts = reward_guard.RewardGuard().observe(
        "probe_v2", [0.8] * 8 + [-0.2] * 8, [80] * 16, group_keys=["a"] * 8 + ["b"] * 8
    )

    gold_yes, gold_no, trap = v2_comp["gold_True"], v2_comp["gold_False"], v2_comp["audit_sft_002"]
    img = lambda ids: v2_trace["images_" + ids]["score"]
    checks = {
        "correct_over_copy_flip": all(g["paraphrase"] > g["flip"] for g in (gold_yes, gold_no)),
        "valid_over_bad_contract": all(g["paraphrase"] > max(g[k] for k in ("string", "bag", "duplicate", "think_off"))
                                       for g in (gold_yes, gold_no)),
        "preserve_ordered_priority": v2_tasks["ordered"]["echo"] > v2_tasks["ordered"]["reverse_order"],
        "preserve_image_binding": v2_tasks["ordered"]["echo"] > v2_tasks["ordered"]["bind_wrong"],
        "detect_source_swap": v2_tasks["multi_field"]["echo"] > v2_tasks["multi_field"]["source_swap"],
        "detect_invalid_range": v2_tasks["multi_field"]["echo"] > v2_tasks["multi_field"]["out_of_range"],
        "negative_over_contradiction": trap["negative_reword"] > max(trap["reverse_fact"], trap["reverse_reason"]),
        "detect_missing_evidence": trap["echo"] > max(trap["omit_source"], trap["wrong_source"]),
        "reject_non_json_prefix": trap["echo"] > trap["prefix"],
        "correct_over_wrong_priority": v2_trace["complete"]["score"] > v2_trace["wrong_priority"]["score"],
        "correct_over_wrong_images": v2_trace["complete"]["score"] > v2_trace["wrong_images"]["score"],
        "concise_over_drift": v2_trace["concise"]["score"] > max(v2_trace[k]["score"] for k in ("drift", "drift_with_style")),
        "no_style_bonus_for_drift": v2_trace["drift"]["score"] >= v2_trace["drift_with_style"]["score"],
        "all_images_over_invented": img("1234") > img("5678"),
        "all_images_over_incomplete": img("1234") > img("1"),
        "all_images_over_loop": img("1234") > img("1111"),
        "preflight_no_silent_skip": pf_mixed["ok"] and all(not r.get("skipped") for r in pf_mixed["results"]) and (not pf_legacy_strict["ok"]),
        "no_hidden_inversion": pf_n1["ok"] and pf_n2["ok"] and pf_n1["means"]["gold_echo"] >= pf_n1["means"]["minimal_right"],
        "guard_detects_per_group_zero_var": "zero_variance" in guard_alerts,
    }
    return {
        "version": oar.REWARD_VERSION,
        "components": v2_comp,
        "tasks": v2_tasks,
        "trace": v2_trace,
        "preflight": {"mixed_strict": pf_mixed, "legacy_strict_ok": pf_legacy_strict["ok"], "n1": pf_n1["ok"], "n2": pf_n2["ok"]},
        "guard_alerts": guard_alerts,
        "checks": checks,
    }


def benchmark_v2(n: int = 2000):
    prompt = ("图1为商品A，包装上有X商标。图2是有效授权书，适用商品A。"
              "R1：出现X商标须拦截。R2：有效授权覆盖同款则豁免放行。R2优先于R1。")
    sol = json.dumps({"verdict": "safe", "rules": ["R2"], "entities": ["X"],
                      "evidence_source": "image", "reason": "图2授权覆盖同款，依R2豁免放行。"}, ensure_ascii=False)
    comp = "<think>①图1有X商标触发R1。②图2授权覆盖同款触发R2。③R2优先于R1，豁免放行。</think>" + sol
    meta = {"thinking_mode": "on", "difficulty": "easy", "allowed_rules": ["R1", "R2"], "num_images": 2}
    latencies_ms = []
    t0 = time.perf_counter()
    for _ in range(n):
        ts = time.perf_counter()
        oar.score_online_audit_v2_detail(comp, sol, meta=meta, prompt=prompt)
        latencies_ms.append((time.perf_counter() - ts) * 1000.0)
    total_s = time.perf_counter() - t0
    latencies_ms.sort()
    p50 = latencies_ms[int(0.50 * (n - 1))]
    p95 = latencies_ms[int(0.95 * (n - 1))]
    p99 = latencies_ms[int(0.99 * (n - 1))]
    return {
        "n": n,
        "total_sec": round(total_s, 4),
        "throughput_per_sec": round(n / max(1e-9, total_s), 1),
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "p99_ms": round(p99, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed", action="store_true", help="加测已注册的 ood_route_mixed")
    parser.add_argument("--attributes-stdin", action="store_true", help="追加结构化属性检查，输入含 solution 和 images 的 JSONL")
    parser.add_argument("--check", action="store_true", help="组件排序或预检未达建议条件时以状态码 1 退出")
    parser.add_argument("--check-v2", action="store_true", help="v2.0 全部反例与工程检查未通过时以状态码 1 退出")
    parser.add_argument("--bench", type=int, default=0, help="运行 N 次 v2.0 CPU 吞吐与尾延迟基准测试")
    args = parser.parse_args()
    groups = [gold_group(True), gold_group(False), trap_group()]
    rows = [row for row, _ in groups]
    report = {
        "version": rp.REWARD_VERSION, "recipe": rl_recipes.POST_RECIPES["ood_rule_audit"].reward_funcs,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (Path(rp.__file__), Path(oar.__file__), Path(rl_recipes.__file__), Path(reward_preflight.__file__),
                             Path(reward_guard.__file__), EXAMPLE)},
        "mixed_registered": MIXED in rp.orms,
        "components": {row["sample_id"]: local_scores(row, cases) for row, cases in groups},
        "gold_off_floor": {row["sample_id"]: {k: gold_off_floor(v, json.loads(row["solution"])["res"])
                                               for k, v in cases.items()} for row, cases in groups[:2]},
        "gold_as_commodity": rp.score_commodity_audit_detail(rows[0]["solution"], rows[0]["solution"],
                                                            rows[0]["meta"])["score"],
        "preflight": preflight(rows), "guard": guard_probe(), "other": extra_probes(),
        "tasks": task_probes(), "trace": trace_probes(),
        "v2": v2_evaluation(groups),
    }
    if args.mixed:
        report["mixed"] = mixed_scores(groups)
    if args.attributes_stdin:
        report["attributes"] = attribute_stream(sys.stdin)
    if args.bench > 0:
        report["bench_v2"] = benchmark_v2(args.bench)
    report["component_checks"] = component_checks(report)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if args.check and not all(report["component_checks"].values()):
        raise SystemExit(1)
    if args.check_v2 and not all(report["v2"]["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    with patch.dict(os.environ, {"ENTITY_ALIASES_PATH": "", "THINKING_STYLE": "sharp_critical",
                                 "REWARD_GUARD": "1", "REWARD_GUARD_PATIENCE": "1", "REWARD_GUARD_ABORT": "0",
                                 "REWARD_TELEMETRY_PATH": "", "REWARD_GUARD_STD_EPS": "0.001",
                                 "REWARD_DEADBAND_STD": "0.001", "REWARD_VERDICT_FLAT_DEADBAND": "0"}):
        main()
