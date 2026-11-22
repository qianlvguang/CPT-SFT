#!/usr/bin/env python3
"""Warm Claude-Style 5-Layer Modular Pipeline Architecture Renderer for CPT-SFT v3.0.

Generates `docs/training_plans/assets/cpt_sft_v3_modular_pipeline.png` at 3600x2320
illustrating the decoupled 5-layer modular architecture:
  Layer 1: Production Sources & Cross-Repo Read-Only Feeds
  Layer 2: Streaming Batch, Deterministic Sharding & Atomic Recovery Kernel
  Layer 3: Pluggable Business Modules (7 Active Lite/Flash + 1 Pro Deferred)
  Layer 4: Canonical Unified Data Stores (`canonical/`)
  Layer 5: Orchestration, B300 4-Wall Guardrails & Dual-Model Launchers

Requires Pillow (PIL). Run with an environment that provides Pillow, e.g.:
  python3 tools/render_modular_pipeline_diagram.py
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "training_plans" / "assets" / "cpt_sft_v3_modular_pipeline.png"

WIDTH = 3600
HEIGHT = 2320

# Warm Claude Palette (matched to render_workflow_diagram.py)
BG_CREAM = (250, 248, 244)        # #FAF8F4
LAYER_BG = (243, 240, 233)        # #F3F0E9
LAYER_BORDER = (221, 214, 203)    # #DDD6CB
LAYER_HDR_BG = (235, 230, 221)    # #EBE6DD
DASH_BG = (247, 245, 240)         # #F7F5F0
DASH_BORDER = (180, 148, 198)     # #B494C6 (plum dashed accent for deferred Pro)
CARD_BG = (255, 254, 251)         # #FFFEFB
CARD_BORDER = (224, 218, 209)     # #E0DAD1
CARD_SHADOW = (232, 227, 218)     # #E8E3DA
INK_MAIN = (31, 27, 24)           # #1F1B18
INK_SUB = (94, 86, 78)            # #5E564E
INK_MUTED = (128, 119, 110)       # #80776E
CODE_BG = (239, 235, 228)         # #EFEBE4
CODE_TEXT = (60, 53, 47)          # #3C352F

THEMES = {
    "blue": {
        "bar": (74, 123, 167),
        "pill_bg": (235, 243, 250),
        "pill_border": (195, 218, 238),
        "pill_text": (45, 86, 124),
    },
    "green": {
        "bar": (61, 122, 90),
        "pill_bg": (234, 244, 238),
        "pill_border": (189, 222, 203),
        "pill_text": (38, 89, 63),
    },
    "terracotta": {
        "bar": (200, 90, 50),
        "pill_bg": (252, 238, 232),
        "pill_border": (241, 199, 182),
        "pill_text": (158, 62, 28),
    },
    "amber": {
        "bar": (184, 115, 36),
        "pill_bg": (253, 244, 231),
        "pill_border": (238, 209, 166),
        "pill_text": (138, 83, 20),
    },
    "purple": {
        "bar": (123, 82, 148),
        "pill_bg": (243, 238, 248),
        "pill_border": (216, 198, 232),
        "pill_text": (90, 54, 112),
    },
}


def load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    hiragino = "/System/Library/Fonts/Hiragino Sans GB.ttc"
    menlo = "/System/Library/Fonts/Menlo.ttc"
    if not Path(hiragino).exists():
        raise FileNotFoundError(f"Missing macOS CJK font: {hiragino}")
    return {
        "title": ImageFont.truetype(hiragino, 36, index=2),
        "subtitle": ImageFont.truetype(hiragino, 18, index=0),
        "layer_num": ImageFont.truetype(hiragino, 19, index=2),
        "layer_title": ImageFont.truetype(hiragino, 21, index=2),
        "layer_tag": ImageFont.truetype(menlo, 14, index=0),
        "card_id": ImageFont.truetype(menlo, 13, index=1),
        "card_title": ImageFont.truetype(hiragino, 17, index=2),
        "card_badge": ImageFont.truetype(hiragino, 13, index=2),
        "card_body": ImageFont.truetype(hiragino, 14, index=0),
        "code_ascii": ImageFont.truetype(menlo, 13, index=0),
        "code_cjk": ImageFont.truetype(hiragino, 13, index=0),
        "legend": ImageFont.truetype(hiragino, 15, index=2),
        "edge_label": ImageFont.truetype(hiragino, 14, index=2),
    }


def _split_runs(text: str) -> list[tuple[bool, str]]:
    if not text:
        return []
    runs: list[tuple[bool, str]] = []
    cur_ascii = text[0].isascii()
    buf = [text[0]]
    for ch in text[1:]:
        is_asc = ch.isascii()
        if is_asc == cur_ascii:
            buf.append(ch)
        else:
            runs.append((cur_ascii, "".join(buf)))
            cur_ascii = is_asc
            buf = [ch]
    runs.append((cur_ascii, "".join(buf)))
    return runs


def mixed_text_size(
    draw: ImageDraw.ImageDraw,
    text: str,
    ascii_font: ImageFont.FreeTypeFont,
    cjk_font: ImageFont.FreeTypeFont,
) -> tuple[int, int]:
    total_w = 0
    max_h = 0
    for is_asc, seg in _split_runs(text):
        font = ascii_font if is_asc else cjk_font
        bbox = draw.textbbox((0, 0), seg, font=font)
        total_w += bbox[2] - bbox[0] + 1
        max_h = max(max_h, bbox[3] - bbox[1])
    return max(0, total_w - 1), max_h


def draw_mixed_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    ascii_font: ImageFont.FreeTypeFont,
    cjk_font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
) -> None:
    x, y = xy
    for is_asc, seg in _split_runs(text):
        font = ascii_font if is_asc else cjk_font
        y_adj = y if is_asc else y + 1
        draw.text((x, y_adj), seg, font=font, fill=fill)
        bbox = draw.textbbox((0, 0), seg, font=font)
        x += (bbox[2] - bbox[0]) + 1


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    *,
    bg: tuple[int, int, int],
    border: tuple[int, int, int],
    fg: tuple[int, int, int],
    pad_x: int = 9,
    pad_y: int = 4,
    radius: int = 9,
    align_right: bool = False,
) -> tuple[int, int, int, int]:
    tw, th = text_size(draw, text, font)
    pw = tw + pad_x * 2
    ph = th + pad_y * 2
    x0 = x - pw if align_right else x
    y0 = y
    draw.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=radius, fill=bg, outline=border, width=2)
    draw.text((x0 + pad_x, y0 + pad_y - 1), text, font=font, fill=fg)
    return (x0, y0, x0 + pw, y0 + ph)


def draw_dashed_rounded_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    radius: int = 12,
    dash: int = 10,
    gap: int = 7,
    width: int = 2,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], radius=radius, fill=fill)
    for x in range(x0 + radius, x1 - radius, dash + gap):
        ex = min(x + dash, x1 - radius)
        draw.line([(x, y0), (ex, y0)], fill=outline, width=width)
        draw.line([(x, y1), (ex, y1)], fill=outline, width=width)
    for y in range(y0 + radius, y1 - radius, dash + gap):
        ey = min(y + dash, y1 - radius)
        draw.line([(x0, y), (x0, ey)], fill=outline, width=width)
        draw.line([(x1, y), (x1, ey)], fill=outline, width=width)
    d = radius * 2
    draw.arc([x0, y0, x0 + d, y0 + d], 180, 270, fill=outline, width=width)
    draw.arc([x1 - d, y0, x1, y0 + d], 270, 360, fill=outline, width=width)
    draw.arc([x0, y1 - d, x0 + d, y1], 90, 180, fill=outline, width=width)
    draw.arc([x1 - d, y1 - d, x1, y1], 0, 90, fill=outline, width=width)


def draw_down_connector(
    draw: ImageDraw.ImageDraw,
    x: int,
    y0: int,
    y1: int,
    *,
    color: tuple[int, int, int],
    label: str,
    font: ImageFont.FreeTypeFont,
    dashed: bool = False,
) -> None:
    if not dashed:
        draw.line([(x, y0), (x, y1 - 10)], fill=color, width=3)
    else:
        cur = y0
        while cur < y1 - 12:
            nxt = min(y1 - 12, cur + 8)
            draw.line([(x, cur), (x, nxt)], fill=color, width=3)
            cur += 14
    draw.polygon([(x, y1), (x - 7, y1 - 12), (x + 7, y1 - 12)], fill=color)
    ym = (y0 + y1) // 2
    tw, th = text_size(draw, label, font)
    draw.rounded_rectangle(
        [x - tw // 2 - 11, ym - th // 2 - 5, x + tw // 2 + 11, ym + th // 2 + 5],
        radius=9,
        fill=CARD_BG,
        outline=color,
        width=2,
    )
    draw.text((x - tw // 2, ym - th // 2 - 1), label, font=font, fill=color)


@dataclass(frozen=True)
class ModCard:
    cid: str
    theme: str
    title: str
    badge: str
    code_line: str
    lines: list[str]
    dashed: bool = False


@dataclass(frozen=True)
class LayerBand:
    lid: str
    title: str
    tag: str
    y0: int
    y1: int
    rows: list[list[ModCard]]


LAYERS: list[LayerBand] = [
    LayerBand(
        lid="L1",
        title="源资产与跨仓只读输入层（Data Inputs & Read-Only External Manifests）",
        tag="PRODUCTION_SOURCE_CATALOG",
        y0=136,
        y1=446,
        rows=[
            [
                ModCard(
                    cid="S1",
                    theme="blue",
                    title="CPT 主池与增量 QA 散文",
                    badge="275k+47k",
                    code_line="cpt_master_pool (b001-b008b) + remaining_v04",
                    lines=[
                        "主池 274,939 行 / 186,274 族 + 净增 ~47,175 prose",
                        "lite checkpoint-2257 已消费 83,618 行入账防重",
                        "remaining_v04 含 206,929 未消费 sft_mixed",
                    ],
                ),
                ModCard(
                    cid="S2",
                    theme="purple",
                    title="461 审核模板 & T1–T6 真源",
                    badge="模板+原型",
                    code_line="audit_prompts_461.jsonl + ASSETS_AND_TEMPLATES",
                    lines=[
                        "覆盖 10 大认知原型 + T1–T6 运行时提示真源",
                        "含 粘贴Bug/硬编码/坏JSON 等待清洗脏模板",
                        "通过模板-本体双绑打通 CPT 到自审规则召回",
                    ],
                ),
                ModCard(
                    cid="S3",
                    theme="amber",
                    title="V6/v7 推理与生图分流库",
                    badge="1.73M+2.44M",
                    code_line="v6_1.parquet + v7_inputs + triage_ledger",
                    lines=[
                        "v6_1 1,733,586 行免重推；v7 剔 v3_t 净 2.44M",
                        "T1 分流 562(448/10/104)+300 + 11,346 锁池",
                        "新增 design_patent 外观专利 + 大学/联赛体育展开",
                    ],
                ),
                ModCard(
                    cid="S4",
                    theme="green",
                    title="Assert × Datawheel 标准图",
                    badge="严格只读",
                    code_line="Assert/manifests + Datawheel/assets/manifests",
                    lines=[
                        "Assert: 1,347 图 / 4,668 关联 / 37 已批参考图",
                        "Datawheel: 1,031 清单条目 + 3 外部评测基准",
                        "严守零跨仓写入、零软链、零 Python 模块导入",
                    ],
                ),
                ModCard(
                    cid="S5",
                    theme="terracotta",
                    title="OOD 锁定集 / 废案 / DPO 库存",
                    badge="隔离+延后",
                    code_line="sch_v04(5.4k/7.7k) + trial100 + 51,913 DPO",
                    lines=[
                        "sch_v04 严格锁定在主训练池外保障 OOD 纯度",
                        "trial100 (53) 与 b010b_withdrawn 自动丢弃",
                        "6 run 汇总 51,913 DPO 库存清理后延交 Pro 线",
                    ],
                ),
            ]
        ],
    ),
    LayerBand(
        lid="L2",
        title="流式批处理、确定性分片与断点恢复内核（Streaming Kernel）",
        tag="training/pipeline/batch_runner.py + schemas.py",
        y0=514,
        y1=814,
        rows=[
            [
                ModCard(
                    cid="K1",
                    theme="blue",
                    title="统一流式读取器",
                    badge="O(batch)内存",
                    code_line="iter_records_stream(paths, parquet_batch_size)",
                    lines=[
                        "透明支持 JSONL / JSON 与 Parquet (pyarrow iter_batches)",
                        "按批惰性吐出 dict，轻松承载 1.73M / 2.44M 大表",
                        "配合 --max-batches 实现低成本小规模快速冒烟",
                    ],
                ),
                ModCard(
                    cid="K2",
                    theme="purple",
                    title="确定性分片执行器",
                    badge="多Worker并发",
                    code_line="BatchConfig(batch_size, shard_index, num_shards)",
                    lines=[
                        "run_batched_stage 按 idx % num_shards == shard_index",
                        "多实例/多 Pod 无锁并发切分百万级 Parquet/JSONL 推理",
                        "保证 2+ 分片归并与单分片结果逐条完全等价",
                    ],
                ),
                ModCard(
                    cid="K3",
                    theme="green",
                    title="原子落盘 & 崩溃断点续跑",
                    badge="--resume",
                    code_line="atomic_write_* (.tmp+os.replace) + batch_state.json",
                    lines=[
                        "每批写入 .chunks 后原子更新输入指纹与已完成批次号",
                        "NFS/CFS 掉线重跑自动跳过已完结批次 (skipped>0)",
                        "写终表全程走 .tmp.<pid> + os.replace 杜绝半截文件",
                    ],
                ),
                ModCard(
                    cid="K4",
                    theme="amber",
                    title="分片归并 & 源目录契约",
                    badge="schemas.py",
                    code_line="merge_shards(dedup_key_fn) + CANONICAL_STORE_LAYOUT",
                    lines=[
                        "多 shard 产物按键去重后原子合入唯一 canonical/ 目录",
                        "集中定义 EXCLUDED_OOD_RUNS / JUNK_DISCARD_RUNS",
                        "固 10 大认知原型 AUDIT_ARCHETYPES 全链统一口径",
                    ],
                ),
            ]
        ],
    ),
    LayerBand(
        lid="L3",
        title="可插拔业务处理模块（Modular Stage Plugins：7 Active Lite/Flash + 1 Pro Deferred）",
        tag="training/flash/ + pipeline/ + pro/",
        y0=882,
        y1=1450,
        rows=[
            [
                ModCard(
                    cid="M1",
                    theme="purple",
                    title="[templates] 模板清洗与规则三元组",
                    badge="核心增效",
                    code_line="template_rule_registry.py --batch-size --shard-index",
                    lines=[
                        "5类卫生分流+中文邻接JSON拼写自动修复",
                        "多版本折唯一 template_family_id & 10原型分类",
                        "产 rule_grounded_audit_sft 三元组解规则不激活",
                    ],
                ),
                ModCard(
                    cid="M2",
                    theme="green",
                    title="[assets] 跨仓标准图对齐与评测",
                    badge="只读2,260图",
                    code_line="asset_aligner.py --assert-manifest-dir --datawheel-...",
                    lines=[
                        "合并 2,260 标准图(37双仓同源)，零合成图混入标库",
                        "算 Assert 3口径(23.74%/0.80%/0.79%)与健康度",
                        "产 104 跨仓补盲(direct vs cross_domain_disambiguate)",
                    ],
                ),
                ModCard(
                    cid="M3",
                    theme="blue",
                    title="[consolidate] 跨批次 Canonical 归并",
                    badge="消批次散落",
                    code_line="canonical_store.py (--merge-existing incremental)",
                    lines=[
                        "同一数据类型跨批次自动归入单一目标 store",
                        "自动锁定 sch_v04->ood_eval 并丢弃 trial100",
                        "输出 consolidation_ledger.jsonl 全链路审计台账",
                    ],
                ),
                ModCard(
                    cid="M4",
                    theme="amber",
                    title="[v2_images] 生图 v2 + T1 分流",
                    badge="448/10/104",
                    code_line="build_v2_image_pipeline.py --t1-triage-ledger",
                    lines=[
                        "新增 design_patent 结构解剖与扩大体育子实体展开",
                        "T1: faithful 正池 / deriv->ch_v2_deriv / rej->cf_pair",
                        "遇 locked_consumed=True (run1 11.3k) 严禁覆盖",
                    ],
                ),
            ],
            [
                ModCard(
                    cid="M5",
                    theme="amber",
                    title="[v6_edit] 线 B V6→v11 局部编辑对",
                    badge="分片百万级",
                    code_line="build_v6_edit_pairs.py (--v6-1-ref dedup v3_t)",
                    lines=[
                        "按 T3 优先级择主目标组装 T5 v11_frozen 指令",
                        "自动过滤 v7 与 v6_1 重叠的 v3_t 段 (1.73M+2.44M)",
                        "产出 ch_v6_edit_cf_pair 与涂抹/图题冲突 SFT",
                    ],
                ),
                ModCard(
                    cid="M6",
                    theme="purple",
                    title="[cot] CoT v0.5/v0.4 规则-本体双绑",
                    badge="qa_cot_v0.5",
                    code_line="gen_cot_from_qa.py --cot-mode template_rule_v05",
                    lines=[
                        "可变规则[R]留user · 本体知识经8道门内化进推理",
                        "伴生 Clean Direct Twins 防 Thinking=OFF 崩塌",
                        "CPT 散文导出自动剥除 JSON 壳、角色头与 <think>",
                    ],
                ),
                ModCard(
                    cid="M7",
                    theme="terracotta",
                    title="[midtrain_sft] 建包、预算与零泄漏",
                    badge="overlap=0",
                    code_line="build_mm_wiki_cpt.py + refactor_v1_v4_pipeline.py",
                    lines=[
                        "Midtrain: 30/35/15/20 混配 + 账本防消费样本重入",
                        "SFT: 保 rule_grounded_audit_sft + --sft-mixed-budget",
                        "联合排除 template/doc 评估族 (template_overlap=0)",
                    ],
                ),
                ModCard(
                    cid="M8",
                    theme="purple",
                    title="[pro_dpo] 延后 Pro DPO / 脏模版挖掘",
                    badge="延后Pro线",
                    code_line="enhance_flash_to_pro + error_cluster_miner [虚线框]",
                    lines=[
                        "汇总多 run 得 50,669 净学生 DPO (Opt-In 执行)",
                        "OPD Think-ON->OFF 蒸馏与 WiSE-FT 留档 Pro 阶段",
                        "--template-quarantine 命中脏模版先修 Bug 不动权重",
                    ],
                    dashed=True,
                ),
            ],
        ],
    ),
    LayerBand(
        lid="L4",
        title="Canonical 统一数据存储层（Unified Canonical Stores under `<output_dir>/canonical/`）",
        tag="CANONICAL_STORE_LAYOUT (Zero Scattered Batch Silos)",
        y0=1518,
        y1=1830,
        rows=[
            [
                ModCard(
                    cid="C1",
                    theme="blue",
                    title="cpt_master/",
                    badge="PT主库",
                    code_line="cpt_master_unified.jsonl",
                    lines=[
                        "b001–b008b + 净 47k prose",
                        "+ consolidation_ledger",
                        "供 Midtrain & Lite 切片",
                    ],
                ),
                ModCard(
                    cid="C2",
                    theme="terracotta",
                    title="sft_unified/",
                    badge="SFT主库",
                    code_line="sft_unified_pool.jsonl",
                    lines=[
                        "V1-V4 + sft_mixed 预算",
                        "+ 规则三元组 + 线B SFT",
                        "严格 template/doc 零漏",
                    ],
                ),
                ModCard(
                    cid="C3",
                    theme="purple",
                    title="templates/",
                    badge="规则真源",
                    code_line="template_sft_rule_scenarios",
                    lines=[
                        "clean/quarantine 双表",
                        "+ exclusion_map.json",
                        "+ ontology_seeds",
                    ],
                ),
                ModCard(
                    cid="C4",
                    theme="green",
                    title="standard_assets/",
                    badge="标准图库",
                    code_line="unified_standard_images",
                    lines=[
                        "2,260 去重标准参照资产",
                        "+ 104 跨仓补盲清单",
                        "+ 3口径覆盖率eval报告",
                    ],
                ),
                ModCard(
                    cid="C5",
                    theme="amber",
                    title="v6_edit_pairs/",
                    badge="线B产出",
                    code_line="v6_line_b_cpt_cf_pairs",
                    lines=[
                        "v6_1(1.73M) 免重推产出",
                        "+ v6_line_b_sft_audit",
                        "+ v7 去重计账 manifest",
                    ],
                ),
                ModCard(
                    cid="C6",
                    theme="blue",
                    title="ood_eval/",
                    badge="OOD封存",
                    code_line="ood_holdout_locked.jsonl",
                    lines=[
                        "sch_v04 / sch_ood 独占",
                        "严禁参与主 CPT/SFT",
                        "保障干净泛化评估标尺",
                    ],
                ),
                ModCard(
                    cid="C7",
                    theme="purple",
                    title="dpo_inventory/",
                    badge="Pro储备",
                    code_line="student_dpo_unified.jsonl",
                    lines=[
                        "50,669 净学生偏好对",
                        "(已剔 sch_v04 & trial)",
                        "Lite/Flash 不消费延Pro",
                    ],
                    dashed=True,
                ),
            ]
        ],
    ),
    LayerBand(
        lid="L5",
        title="编排控制、B300 四墙守卫与双模型发射层（Orchestration & Dual-Backbone Launchers）",
        tag="orchestrator.py + model_profiles.py + hw_b300.sh + run_{cpt_27b,flash_next}_b300.sh",
        y0=1898,
        y1=2240,
        rows=[
            [
                ModCard(
                    cid="E1",
                    theme="blue",
                    title="全局编排与迁移就绪门",
                    badge="orchestrator",
                    code_line="orchestrator.py + model_profiles.py",
                    lines=[
                        "按 --stages / --batch-size / --num-shards 驱动全流",
                        "check_migration_readiness() 检查数据/盘量/HF分片",
                        "产出 pipeline_run_manifest.json 统一追踪全部阶段",
                    ],
                ),
                ModCard(
                    cid="E2",
                    theme="green",
                    title="B300 四道墙工程加固",
                    badge="4-Wall Fixed",
                    code_line="graft_mtp_weights.py + hw_b300.sh",
                    lines=[
                        "校验真 .safetensors + .bak 备份 + 幂等嫁接 MTP 权重",
                        "count_visible_gpus 算卡 + check_disk_headroom_gb 守盘",
                        "统一 epochs=1(非smoke) / limit=6 / fusion=false",
                    ],
                ),
                ModCard(
                    cid="E3",
                    theme="terracotta",
                    title="现役骨干：Qwen3.5-27B",
                    badge="Lite+Flash",
                    code_line="MODEL_FAMILY=qwen35_27b -> run_cpt_27b_b300.sh",
                    lines=[
                        "Lite 15% 切片(MBS1/GBS4) & Flash WSD(MBS2/GBS16)",
                        "支持 --storage-tier notebook|share1 一键切存储池",
                        "MS-SWIFT 8192 序列双模 SFT (--enable_channel_loss)",
                    ],
                ),
                ModCard(
                    cid="E4",
                    theme="amber",
                    title="迁移目标：Qwen3.8-Flash-Next",
                    badge="LoRA/share1",
                    code_line="MODEL_FAMILY=qwen38_flash_next -> run_flash_next_b300.sh",
                    lines=[
                        "180B/6B MoE+51B PLE: PLE_CPU_OFFLOAD=1 + TP2/EP4/PP2",
                        "decoder_first_layers=12 + permute_fusion + full recompute",
                        "单机 LoRA-only (拒 full 退出 2) + 100% 复用 v3 JSONL",
                    ],
                ),
            ]
        ],
    ),
]


def render_diagram(output_path: Path) -> None:
    fonts = load_fonts()
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_CREAM)
    draw = ImageDraw.Draw(img)

    # Header Banner
    title = "CPT-SFT v3.0 模块化管线架构图：流式分批 · Canonical 归并 · 规则绑定 · 双模型可插拔"
    subtitle = (
        "五层解耦设计：L1 实盘/跨仓只读输入 → L2 BatchRunner 流式分片内核 → "
        "L3 8大模块化插件 (7 Active Lite/Flash + 1 Pro Deferred) → L4 Canonical/ → L5 27B/Flash-Next"
    )
    draw.text((48, 26), title, font=fonts["title"], fill=INK_MAIN)
    draw.text((48, 78), subtitle, font=fonts["subtitle"], fill=INK_SUB)

    legend_items = [
        ("数据源 / 编排 / 归并", "blue"),
        ("跨仓对齐 / 四墙守卫", "green"),
        ("核心构建 / 27B发射", "terracotta"),
        ("视觉线 / Flash-Next", "amber"),
        ("审核模板 / Pro延后", "purple"),
    ]
    lx = WIDTH - 48
    for text, tkey in reversed(legend_items):
        th = THEMES[tkey]
        box = draw_pill(
            draw,
            lx,
            34,
            text,
            fonts["legend"],
            bg=th["pill_bg"],
            border=th["pill_border"],
            fg=th["pill_text"],
            align_right=True,
        )
        lx = box[0] - 12

    margin_x = 48
    band_x0 = margin_x
    band_x1 = WIDTH - margin_x
    band_w = band_x1 - band_x0

    for layer in LAYERS:
        # Outer Layer Band
        draw.rounded_rectangle(
            [band_x0, layer.y0, band_x1, layer.y1],
            radius=16,
            fill=LAYER_BG,
            outline=LAYER_BORDER,
            width=2,
        )
        # Header Strip inside band
        hdr_h = 46
        draw.rounded_rectangle(
            [band_x0 + 2, layer.y0 + 2, band_x1 - 2, layer.y0 + hdr_h],
            radius=14,
            fill=LAYER_HDR_BG,
        )
        draw.rectangle(
            [band_x0 + 2, layer.y0 + hdr_h - 12, band_x1 - 2, layer.y0 + hdr_h],
            fill=LAYER_HDR_BG,
        )
        draw.line(
            [(band_x0 + 2, layer.y0 + hdr_h), (band_x1 - 2, layer.y0 + hdr_h)],
            fill=LAYER_BORDER,
            width=2,
        )

        # Layer ID pill + Title + Tag
        pill_box = draw_pill(
            draw,
            band_x0 + 18,
            layer.y0 + 9,
            layer.lid,
            fonts["layer_num"],
            bg=CARD_BG,
            border=LAYER_BORDER,
            fg=INK_MAIN,
            pad_x=10,
            pad_y=2,
            radius=8,
        )
        draw.text(
            (pill_box[2] + 14, layer.y0 + 11),
            layer.title,
            font=fonts["layer_title"],
            fill=INK_MAIN,
        )
        tag_w, _ = text_size(draw, layer.tag, fonts["layer_tag"])
        draw.text(
            (band_x1 - 20 - tag_w, layer.y0 + 14),
            layer.tag,
            font=fonts["layer_tag"],
            fill=INK_MUTED,
        )

        # Card Grid inside band
        pad_x = 22
        pad_top = 16
        pad_bot = 16
        gap_y = 18
        n_rows = len(layer.rows)
        avail_h = (layer.y1 - (layer.y0 + hdr_h)) - pad_top - pad_bot - gap_y * (n_rows - 1)
        card_h = avail_h // n_rows

        for r_idx, row_cards in enumerate(layer.rows):
            cy0 = layer.y0 + hdr_h + pad_top + r_idx * (card_h + gap_y)
            cy1 = cy0 + card_h
            n_cols = len(row_cards)
            gap_x = 16 if n_cols >= 6 else 20
            card_w = (band_w - pad_x * 2 - gap_x * (n_cols - 1)) // n_cols

            for c_idx, card in enumerate(row_cards):
                cx0 = band_x0 + pad_x + c_idx * (card_w + gap_x)
                cx1 = cx0 + card_w
                th = THEMES[card.theme]

                if card.dashed:
                    draw_dashed_rounded_rect(
                        draw,
                        (cx0, cy0, cx1, cy1),
                        fill=DASH_BG,
                        outline=DASH_BORDER,
                        radius=12,
                    )
                else:
                    draw.rounded_rectangle(
                        [cx0 + 3, cy0 + 4, cx1 + 3, cy1 + 4],
                        radius=12,
                        fill=CARD_SHADOW,
                    )
                    draw.rounded_rectangle(
                        [cx0, cy0, cx1, cy1],
                        radius=12,
                        fill=CARD_BG,
                        outline=CARD_BORDER,
                        width=2,
                    )

                # Accent top bar inside card
                draw.rounded_rectangle(
                    [cx0 + 14, cy0 + 10, cx0 + 78, cy0 + 16],
                    radius=3,
                    fill=th["bar"],
                )
                # ID tag + Title
                id_box = draw_pill(
                    draw,
                    cx0 + 14,
                    cy0 + 24,
                    card.cid,
                    fonts["card_id"],
                    bg=th["pill_bg"],
                    border=th["pill_border"],
                    fg=th["pill_text"],
                    pad_x=7,
                    pad_y=2,
                    radius=6,
                )
                draw_pill(
                    draw,
                    cx1 - 14,
                    cy0 + 24,
                    card.badge,
                    fonts["card_badge"],
                    bg=th["pill_bg"],
                    border=th["pill_border"],
                    fg=th["pill_text"],
                    pad_x=8,
                    pad_y=2,
                    radius=8,
                    align_right=True,
                )
                draw.text(
                    (id_box[2] + 9, cy0 + 25),
                    card.title,
                    font=fonts["card_title"],
                    fill=INK_MAIN,
                )

                # Code pill strip
                code_y0 = cy0 + 60
                code_y1 = code_y0 + 30
                draw.rounded_rectangle(
                    [cx0 + 14, code_y0, cx1 - 14, code_y1],
                    radius=7,
                    fill=CODE_BG,
                )
                draw_mixed_text(
                    draw,
                    (cx0 + 22, code_y0 + 6),
                    card.code_line,
                    fonts["code_ascii"],
                    fonts["code_cjk"],
                    CODE_TEXT,
                )

                # Bullet lines
                line_y = code_y1 + 14
                line_step = max(24, (cy1 - 14 - line_y) // max(1, len(card.lines)))
                for btext in card.lines:
                    draw.ellipse(
                        [cx0 + 18, line_y + 7, cx0 + 24, line_y + 13],
                        fill=th["bar"],
                    )
                    draw_mixed_text(
                        draw,
                        (cx0 + 32, line_y),
                        btext,
                        fonts["card_body"],
                        fonts["code_cjk"],
                        INK_SUB,
                    )
                    line_y += line_step

    # Clean Orthogonal Layer-to-Layer Downward Connectors in 68px Gutters
    l1_y1, l2_y0 = LAYERS[0].y1, LAYERS[1].y0
    draw_down_connector(draw, 720, l1_y1, l2_y0, color=THEMES["blue"]["bar"], label="Parquet / JSONL 原池流式读入", font=fonts["edge_label"])
    draw_down_connector(draw, 1800, l1_y1, l2_y0, color=THEMES["purple"]["bar"], label="461模板 + T1/V6 任务清单元数据", font=fonts["edge_label"])
    draw_down_connector(draw, 2880, l1_y1, l2_y0, color=THEMES["green"]["bar"], label="Assert×Datawheel 只读清单 + OOD/Junk 规则", font=fonts["edge_label"])

    l2_y1, l3_y0 = LAYERS[1].y1, LAYERS[2].y0
    draw_down_connector(draw, 720, l2_y1, l3_y0, color=THEMES["purple"]["bar"], label="BatchConfig(batch_size, shard, resume)", font=fonts["edge_label"])
    draw_down_connector(draw, 1800, l2_y1, l3_y0, color=THEMES["amber"]["bar"], label="百万级分片并发处理 (M1..M7 Active)", font=fonts["edge_label"])
    draw_down_connector(draw, 2880, l2_y1, l3_y0, color=THEMES["blue"]["bar"], label="原子写 + shard 归并契约", font=fonts["edge_label"])

    l3_y1, l4_y0 = LAYERS[2].y1, LAYERS[3].y0
    draw_down_connector(draw, 720, l3_y1, l4_y0, color=THEMES["blue"]["bar"], label="跨批去重入 canonical/{cpt_master,sft_unified}", font=fonts["edge_label"])
    draw_down_connector(draw, 1800, l3_y1, l4_y0, color=THEMES["green"]["bar"], label="写入 canonical/{templates,standard_assets,v6_edit_pairs}", font=fonts["edge_label"])
    draw_down_connector(draw, 2880, l3_y1, l4_y0, color=THEMES["purple"]["bar"], label="sch_v04->ood_eval · 50k DPO 存 Pro 池", font=fonts["edge_label"], dashed=True)

    l4_y1, l5_y0 = LAYERS[3].y1, LAYERS[4].y0
    draw_down_connector(draw, 720, l4_y1, l5_y0, color=THEMES["terracotta"]["bar"], label="27B / Flash-Next 共用同一套 MS-SWIFT JSONL", font=fonts["edge_label"])
    draw_down_connector(draw, 1800, l4_y1, l5_y0, color=THEMES["green"]["bar"], label="四道墙 & model_profiles 就绪检查放行", font=fonts["edge_label"])
    draw_down_connector(draw, 2880, l4_y1, l5_y0, color=THEMES["amber"]["bar"], label="Think-ON + 规则三元组 + Direct 多模双测", font=fonts["edge_label"])

    footer = "CPT-SFT v3.0 Modular Pipeline Architecture · 5-Layer Decoupled Design · Lite/Flash Active (DPO/OPD -> Pro) · Qwen3.8-Flash-Next Ready · 2026-11-22"
    draw.text((48, HEIGHT - 36), footer, font=fonts["layer_tag"], fill=INK_MUTED)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG", optimize=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    render_diagram(args.output)
    print(f"Rendered modular pipeline diagram to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
