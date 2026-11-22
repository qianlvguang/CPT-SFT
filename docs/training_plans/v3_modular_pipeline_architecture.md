# CPT-SFT v3.0 模块化管线架构与工程操作指南

> **文档定位**：本文档面向训练数据与模型工程团队，系统拆解 **CPT-SFT v3.0** 的 **5 层解耦模块化管线**、百万级流式分批/分片执行内核、`canonical/` 统一落盘契约、461 审核模板细粒度规则绑定机制、`Assert × Datawheel` 跨仓只读标准图对齐，以及 `Qwen3.5-27B → Qwen3.8-Flash-Next` 无缝迁移与 B300 四道墙加固操作规范。
>
> **现役重心约定**：当前阶段聚焦 **Lite & Flash** 在有限算力/数据范围的高性价比提升；**DPO & OPD** 已结构化合池与封装接口，默认收敛至 **Pro 后续线**（`pro_dpo_opd_status="deferred_to_pro_line"`）。

---

## 一、总体五层解耦架构

![CPT-SFT v3.0 模块化管线架构图](assets/cpt_sft_v3_modular_pipeline.png)

> 架构图渲染器源码：[tools/render_modular_pipeline_diagram.py](../../tools/render_modular_pipeline_diagram.py) · 生成命令（需安装 Pillow）：`python3 tools/render_modular_pipeline_diagram.py`

v3.0 将旧版耦合在单个大脚本中的“读数据 → 清洗 → 生成 → 去重 → 建包 → 发射”拆解为 **5 个正交层次**：

```mermaid
flowchart TB
    subgraph L1["L1 · 源资产与跨仓只读输入层"]
        S1["CPT 主池 275k + remaining_v04 (47k/206k)<br/>+ 已消费 83.6k (ckpt-2257)"]
        S2["461 审核模板<br/>+ T1-T6 运行时真源"]
        S3["v6_1 (1.73M) + v7 (2.44M net)<br/>+ T1 (448/10/104+300) + 11.3k锁池"]
        S4["只读 Assert (1,347+4,668)<br/>x Datawheel (1,031) + 3 基准"]
        S5["sch_v04 OOD (5.4k/7.7k)<br/>+ trial100 (53) + 51.9k DPO"]
    end

    subgraph L2["L2 · 流式批处理与分片内核 (batch_runner.py + schemas.py)"]
        K["iter_records_stream (JSONL/JSON/Parquet)<br/>BatchConfig(batch_size, shard_index, num_shards, resume)<br/>atomic_write_* (os.replace) + merge_shards"]
    end

    subgraph L3["L3 · 可插拔业务模块 (7 Active Lite/Flash + 1 Pro Deferred)"]
        M1["M1 templates<br/>5类卫生+折叠+三元组"]
        M2["M2 assets<br/>只读对齐2,260+104补盲"]
        M3["M3 consolidate<br/>去重+锁OOD+丢junk"]
        M4["M4 v2_images<br/>专利/体育+T1三路"]
        M5["M5 v6_edit<br/>v6_1->v11+v7去重"]
        M6["M6 cot<br/>CoT v0.5+Direct+散文"]
        M7["M7 midtrain_sft<br/>30/35/15/20 + sft_budget"]
        M8["M8 pro_dpo (Deferred)<br/>50.6k DPO + OPD + 脏模版修复"]
    end

    subgraph L4["L4 · Canonical 统一数据存储层 (<output_dir>/canonical/)"]
        C1["cpt_master/"]
        C2["sft_unified/"]
        C3["templates/"]
        C4["standard_assets/"]
        C5["v6_edit_pairs/"]
        C6["ood_eval/"]
        C7["dpo_inventory/ (Pro)"]
    end

    subgraph L5["L5 · 编排、B300 四墙守卫与双模型发射层"]
        E1["orchestrator.py + model_profiles.py (5项就绪门)"]
        E2["graft_mtp_weights.py + hw_b300.sh (算卡/盘量/epochs/limit)"]
        E3["Qwen3.5-27B: run_cpt_27b_b300.sh (notebook|share1)"]
        E4["Qwen3.8-Flash-Next: run_flash_next_b300.sh (TP2/EP4/PP2 + PLE卸载 + LoRA/share1)"]
    end

    L1 --> L2 --> L3 --> L4 --> L5
    style M8 stroke-dasharray: 5 5
    style C7 stroke-dasharray: 5 5
```

---

## 二、目录与模块职责总表

| 层级 | 文件路径 | 核心类 / 函数 | 职责边界 |
|---|---|---|---|
| **内核与契约** | [`training/pipeline/schemas.py`](../../training/pipeline/schemas.py) | `PRODUCTION_SOURCE_CATALOG`, `CANONICAL_STORE_LAYOUT`, `AUDIT_ARCHETYPES`, `EXCLUDED_OOD_RUNS`, `JUNK_DISCARD_RUNS` | 全量实盘数据源注册、统一存储目录规范、OOD/废案黑名单、10 大认知原型常量 |
| **流式分片内核** | [`training/pipeline/batch_runner.py`](../../training/pipeline/batch_runner.py) | `BatchConfig`, `iter_records_stream`, `run_batched_stage`, `merge_shards`, `atomic_write_*` | JSONL/JSON/Parquet 流式批读取、确定性分片并发、`.tmp+os.replace` 原子写与断点续跑 |
| **Canonical 归并** | [`training/pipeline/canonical_store.py`](../../training/pipeline/canonical_store.py) | `BatchInputSpec`, `infer_logical_type`, `canonical_dedup_key`, `consolidate_batches` | 跨批次同型数据合并、内容指纹去重、`sch_v04` 重定向 OOD、`trial100` 丢弃与台账留痕 |
| **跨仓只读对齐** | [`training/pipeline/asset_aligner.py`](../../training/pipeline/asset_aligner.py) | `load_assert_manifests`, `load_datawheel_manifests`, `align_and_evaluate_standard_assets` | 只读对齐 `Assert` × `Datawheel` 标准图、计算三口径覆盖率、输出 `104` 跨仓补盲与健康审计 |
| **模型就绪画像** | [`training/pipeline/model_profiles.py`](../../training/pipeline/model_profiles.py) | `ModelFamilyProfile`, `MODEL_PROFILES`, `get_model_profile`, `check_migration_readiness` | `qwen35_27b` 与 `qwen38_flash_next` 分布式/盘量/权重就绪对比与 5 项迁移前检查 |
| **全局编排器** | [`training/pipeline/orchestrator.py`](../../training/pipeline/orchestrator.py) | `DEFAULT_LITE_FLASH_STAGES`, `resolve_stage_list`, `run_orchestrator` | 单一入口协调 7 个现役阶段 + 可选 Pro 阶段，汇总输出 `pipeline_run_manifest.json` |
| **模板规则绑定** | [`training/flash/template_rule_registry.py`](../../training/flash/template_rule_registry.py) | `audit_template_hygiene`, `canonicalize_template_family`, `classify_audit_archetypes`, `extract_rule_skeleton`, `build_rule_grounded_sft_triplets`, `run_template_registry_pipeline` | 461 模板 5 类卫生清洗、多版本家族折叠、规则骨架提取与 `rule_grounded_audit_sft` 三元组生成 |
| **CoT v0.5 内化** | [`training/flash/gen_cot_from_qa.py`](../../training/flash/gen_cot_from_qa.py) | `split_evidence_by_mutability`, `verify_cot_v04_8gates`, `convert_cot_to_midtrain_prose`, `run_cot_generation_pipeline` | `--cot-mode template_rule_v05` 规则-本体双绑蒸馏、`Clean Direct Twins` 与 CPT 散文去 JSON 壳 |
| **生图 v2 & T1** | [`training/flash/build_v2_image_pipeline.py`](../../training/flash/build_v2_image_pipeline.py) | `DESIGN_PATENT_DOMAINS`, `SPORTS_PARENT_DOMAINS`, `ingest_t1_triage_ledger`, `run_v2_image_pipeline` | 外观专利域+扩展体育展开、`T1 faithful/derivative/reject` 三路分流与 `v2_omni_full_run1` 锁池保护 |
| **线 B V6 编辑对** | [`training/flash/build_v6_edit_pairs.py`](../../training/flash/build_v6_edit_pairs.py) | `V6_PRIORITY_ORDER`, `select_primary_v6_detection`, `build_v11_omni_edit_prompt`, `dedup_v7_against_v6_1`, `run_v6_edit_pairs_pipeline` | 流式消费 `v6_1` 与去重 `v3_t` 的 `v7`，组装 `v11_frozen` 编辑指令并产出 4 类 CPT/SFT 对照样本 |
| **Mid-Training** | [`training/flash/build_mm_wiki_cpt.py`](../../training/flash/build_mm_wiki_cpt.py) | `CANONICAL_CHANNELS`, `sanitize_qa_for_cpt`, `build_midtrain_bundle` | 30/35/15/20 建包、`--exclude-runs`、`--consumed-batch-ledger`、`--exclude-template-families-from` |
| **Unified SFT** | [`training/flash/refactor_v1_v4_pipeline.py`](../../training/flash/refactor_v1_v4_pipeline.py) | `DEFAULT_SFT_TOKEN_WEIGHTS`, `route_v1_v4_to_cpt`, `build_unified_sft_bundle`, `run_refactor_pipeline` | 保留 `rule_grounded_audit_sft` 通道权、`--template-exclusion-map` 零漏隔离、`--sft-mixed-budget` 分层采样 |
| **Pro 增强与挖掘** | [`training/pro/enhance_flash_to_pro.py`](../../training/pro/enhance_flash_to_pro.py), [`training/pro/error_cluster_miner.py`](../../training/pro/error_cluster_miner.py) | `aggregate_dpo_rejected_runs`, `enhance_flash_to_pro`, `mine_error_clusters`, `run_pro_pipeline` | 多 run DPO 汇总（延后 Pro 线）、`--template-quarantine` 脏模版固定权重修复、折叠族单调台账 |
| **B300 与双模型发射** | [`training/lib/hw_b300.sh`](../../training/lib/hw_b300.sh), [`training/lib/model_profiles.sh`](../../training/lib/model_profiles.sh), [`training/cpt_27b/run_cpt_27b_b300.sh`](../../training/cpt_27b/run_cpt_27b_b300.sh), [`training/flash_next/run_flash_next_b300.sh`](../../training/flash_next/run_flash_next_b300.sh), [`tools/graft_mtp_weights.py`](../../tools/graft_mtp_weights.py) | `count_visible_gpus`, `check_disk_headroom_gb`, `has_hf_safetensors_dump`, `graft_mtp_weights` | 4-wall 算卡/盘量/epochs/limit 守卫、`notebook` vs `share1` 切盘、MTP 幂等嫁接、Flash-Next 发射 |

---

## 三、实盘数据源目录与 `canonical/` 统一落盘契约

### 1. 为什么必须引入 Canonical 存储层？
历史上同类型数据随制作批次（`b001–b008b`、`anime_film_v04`、`remaining_v04`、`bridge_5k v1/v2`、`triage_ledger`、`v6_1`/`v7`）落在不同目录，极易导致：
- 重复样本多次计入训练步数或与 `lite_v3/checkpoint-2257` 已消费的 `83,618` 条重训冲突；
- `sch_v04` OOD 数据误混入主池，或 `trial100` 废案误入偏好对；
- 下游每个训练脚本硬编码拼接数十个历史文件路径。

### 2. `CANONICAL_STORE_LAYOUT` 目录结构（位于 `<output_dir>/canonical/`）

| Canonical Store | 落盘文件 | 汇入来源与合并策略 |
|---|---|---|
| `canonical/cpt_master/` | `cpt_master_unified.jsonl`<br>`consolidation_ledger.jsonl`<br>`consolidation_report.json` | 合并 `cpt_master_pool.jsonl`（274,939 行）+ `remaining_v04` 净增量（~47,175 prose）+ `b001–b008b/patch`；经 `--consumed-batch-ledger` 剔除已消费 `83,618` 行 |
| `canonical/sft_unified/` | `sft_unified_pool.jsonl`<br>`sft_unified_val.jsonl`<br>`sft_consolidation_report.json` | 汇总 `V1–V4` + `remaining_v04 sft_mixed`（206,929 按 `--sft-mixed-budget` 分层采样）+ `rule_grounded_audit_sft` + `v6_line_b_sft_audit_pairs` + `qa_sft_mixed_8_2` |
| `canonical/templates/` | `template_registry_clean.jsonl`<br>`template_hygiene_quarantine.jsonl`<br>`template_family_exclusion_map.json`<br>`template_sft_rule_scenarios.jsonl`<br>`template_cpt_ontology_seeds.jsonl`<br>`template_registry_report.json` | 全量 461 线上模板卫生清洗、多版本折叠映射、`rule_grounded_audit_sft` 三元组与本体补采种子单一真源 |
| `canonical/standard_assets/` | `unified_standard_images.jsonl`<br>`cross_repo_rescue_candidates.jsonl`<br>`standard_image_eval_report.json` | `Assert` × `Datawheel` 只读对齐产物，包含 2,260 去重标准图、104 跨仓补盲与三口径评测指标 |
| `canonical/v6_edit_pairs/` | `v6_line_b_cpt_cf_pairs.jsonl`<br>`v6_line_b_sft_audit_pairs.jsonl`<br>`v6_line_b_manifest.json` | `v6_1`（1,733,586 行免重推）与 `v7`（剔 `v3_t` 后 ~2.44M）经过 `v11_frozen` 指令组装后的 CPT CF 对与 SFT 对抗样本 |
| `canonical/ood_eval/` | `ood_holdout_locked.jsonl`<br>`ood_holdout_report.json` | `EXCLUDED_OOD_RUNS`（`sch_v04`、`sch_ood`）自动隔离重定向落点，严禁回流至主训练池 |
| `canonical/dpo_inventory/` | `student_dpo_unified.jsonl`<br>`dpo_consolidation_report.json` | 6 run `51,913` 原始 DPO 剔除 `sch_v04`(1,191) 与 `trial100`(53) 后的 **`50,669`** 条净学生偏好对（**延后至 Pro 线消费**） |

### 3. 去重键与拦截纪律
- `canonical_dedup_key(record)`：对多图或 `sample_id` 记录综合 `(sample_id, cate_id, images)` 或消息正文 SHA-256 哈希；DPO 池额外叠加 `sha256(rejected_response)`，防止多轮同题同废迹重复；
- `b010b_withdrawn`、`trial100`、`withdrawn` 命中 `JUNK_DISCARD_RUNS` 时直接记入 `junk_discarded_by_run` 丢弃，绝不写盘。

---

## 四、流式批处理、分片并发与崩溃恢复内核

当面对百万级资产（`v6_1.parquet` 173 万行、`v7` 244 万行、`cpt_master` 27.5 万行、`sft_mixed` 20.6 万行）时，[batch_runner.py](../../training/pipeline/batch_runner.py) 通过四步保证内存 `O(batch_size)` 与可中断重跑：

```text
输入列表 [file1.parquet, file2.jsonl]
   │  _compute_input_fingerprint(paths, BatchConfig)
   ▼
iter_records_stream()  ──(按 idx % num_shards == shard_index 过滤)──► 批缓存 (len == batch_size)
                                                                          │
                     若 --resume=1 且 batch_idx ∈ completed_batches: 跳过 ◄┤
                                                                          ▼
                                                     transform_batch_fn(batch, batch_idx)
                                                                          │
                                                                          ▼
                                             atomic_write_jsonl(.chunks/batch_<idx>.jsonl)
                                             + atomic_write_json(.batch_state.json)
                                                                          │
                                                                          ▼
                                   全部批完成后流式合并(可选 dedup_key_fn) + os.replace(output_path)
```

**实盘分片与合片示例**（以 4 并发 Worker 处理 `v6_1.parquet` 为例）：

```bash
# 并发运行 4 个分片 Worker（支持任意单分片崩溃后 --resume 续跑）
for SHARD in 0 1 2 3; do
  python3 training/flash/build_v6_edit_pairs.py \
    --inputs /path/to/v6_1.parquet \
    --output-dir "/mnt/share-1/cpt_sft/v6_shards/shard_${SHARD}" \
    --batch-size 10000 \
    --shard-index "${SHARD}" \
    --num-shards 4 \
    --resume &
done
wait

# 使用 merge_shards 按 sample_id 去重合并至唯一 canonical/v6_edit_pairs/
python3 - <<'PY'
from pathlib import Path
from training.pipeline.batch_runner import merge_shards
merge_shards(
    [Path(f"/mnt/share-1/cpt_sft/v6_shards/shard_{i}/canonical/v6_edit_pairs/v6_line_b_cpt_cf_pairs.jsonl") for i in range(4)],
    Path("/mnt/share-1/cpt_sft/work/canonical/v6_edit_pairs/v6_line_b_cpt_cf_pairs.jsonl"),
    dedup_key_fn=lambda r: str(r["sample_id"]),
)
PY
```

---

## 五、8 大可插拔业务模块深度拆解 (`M1`–`M8`)

### `M1` [`template_rule_registry.py`](../../training/flash/template_rule_registry.py) — 模板卫生、折叠与细粒度规则三元组
- **解决什么痛点**：CPT 记住了品牌/角色事实，但模型在线上长模板自审核时经常**按标题关键词抢答、忽略否定/豁免条款 `[Ex]` 或被粘贴错体脏模板干扰**。
- **核心流水线**：
  1. **5 类卫生分流**（`audit_template_hygiene`）：识别跨主体复制粘贴 Bug（`quarantine_paste_bug`）、测试废案（`quarantine_test_junk`）、非 IP 辅助模板（`route_auxiliary_non_ip`）、正文残余硬编码标题（`hardcoded_title_leak`）及中文邻接字母误拼 JSON 坏格式（如 `(?<![a-zA-Z])t[r]?eu?e(?![a-zA-Z])` 自动修正 `即判treue`）。
  2. **多版本折叠**（`canonicalize_template_family`）：将同系列不同版本（旧/`v2`/改名版）折叠到同一 `template_family_id`，输出 `template_family_exclusion_map.json`。
  3. **10 大认知原型映射**：自动标注 `AUDIT_ARCHETYPES`（如 `subject_host_isolation`、`image_title_conflict`、`common_word_disambiguation`、`auto_parts_compatibility_obfuscation`、`design_patent_trade_dress`、`anime_derivative_two_step`、`sports_collegiate_celebrity`、`boolean_rule_reverse_elim`、`multi_image_open_set`、`fuzzy_ocr_deformation`）。
  4. **细粒度规则绑定三元组**（`extract_rule_skeleton` + `build_rule_grounded_sft_triplets`）：为每个折叠族生成 3 条 `channel="rule_grounded_audit_sft"` 样本：
     - `clause_satisfied_positive`（Think-ON，`res=true`）
     - `single_clause_flip_negative`（Think-ON，同域表层特征 + 单关键条件翻转 → 反转 `res=false`）
     - `clean_direct_rule_twin`（Think-OFF，`direct_source="clean_twin"`）

### `M2` [`asset_aligner.py`](../../training/pipeline/asset_aligner.py) — 只读跨仓 `Assert × Datawheel` 标准图对齐
- **红线约束**：仅接收 `--assert-manifest-dir` 与 `--datawheel-manifest-dir` 只读读取；严禁向外部仓写文件、建软链或导入对方 Python 模块。
- **实盘对齐结果**（实测于本地 `Assert/manifests` & `Datawheel/assets/manifests`）：
  - 合并唯一标准图 **`2,260`** 条（`assert` `1,310`、`assert+datawheel` **`37`**、`datawheel` `913`）；
  - Assert 三口径覆盖率：`raw_entry_mapped_rate=0.2374` (`1,108/4,668`)、`dedup_entity_approved_rate=0.008` (`37/4,637`)、`visual_required_approved_rate=0.0079` (`37/4,668`)；
  - 跨仓补盲 **`104`** 条：输出 `cross_repo_rescue_candidates.jsonl`，自动标注 `direct_candidate` 与 `cross_domain_disambiguate`（如动漫 `Diesel` vs 奢侈品 `Diesel`）并拦截 2 字母旗帜 ISO 码误匹配；
  - 健康检查：`synthetic_in_standard_approved=0`、`native_resolution_below_512=1,143`、`needs_matting=3`；并摘要 `LogoDet-3K`、`QMUL-OpenLogo`、`ZACI-20`。

### `M3` [`canonical_store.py`](../../training/pipeline/canonical_store.py) — 跨批次统一落盘
- 支持命令行 `--batches batch_id:run_id:logical_type:/path/file.jsonl ... --batch-size 5000 --merge-existing` 将所有新旧批流式并入 `canonical/`，支持增量合入不重入、强制隔离 `sch_v04`。

### `M4` [`build_v2_image_pipeline.py`](../../training/flash/build_v2_image_pipeline.py) — 生图 v2 分域扩展与 T1 分流
- 新增 `DESIGN_PATENT_DOMAINS`（外观专利结构解剖，无标准底图禁止纯 T2I）及 `SPORTS_PARENT_DOMAINS`（`collegiate`、`ncaa`、`federation`、`university_sports`）；
- `ingest_t1_triage_ledger` 对齐 T1 Judge 口径：`locked_consumed=True`（如 `v2_omni_full_run1` 11,346 张）锁池跳过、`faithful` → 正池、`derivative` → `ch_v2_derivative_pair`（`v2_derivative_pairs.jsonl`）、`reject` → `ch_v2_cf_pair`。

### `M5` [`build_v6_edit_pairs.py`](../../training/flash/build_v6_edit_pairs.py) — 线 B V6→v11 局部编辑对与 `v7` 去重
- 按 T3 检测优先级 `V6_PRIORITY_ORDER`（`brand_logo > flag_emblem > design_element > mascot_ip > prominent_text > background`）择主框，按 T5 `v11_frozen` 规范组装编辑提示；
- 通过 `dedup_v7_against_v6_1` 自动滤除与 `v6_1` 重叠的 `v3_t` 切片；
- 产出 4 类高价值样本：`edit_before_after_cf` 与 `subject_vs_background_host`（入 CPT `ch_v6_edit_cf_pair`），以及 `obfuscated_logo_evasion`（Think-ON CoT）与 `title_image_conflict_sft`（Direct `res=false`）。

### `M6` [`gen_cot_from_qa.py`](../../training/flash/gen_cot_from_qa.py) — CoT v0.5 规则-本体双绑蒸馏
- `--cot-mode template_rule_v05` 加载 [qa_cot_bridge_v05.md](../../training/flash/prompts/qa_cot_bridge_v05.md)，在 v0.4「规则条款进 `user`、实体知识进 `reasoning`、零 `[S1]` 泄漏 + 8 道门控」基础上，强制先拆解逻辑树与 `json_output_contract`；
- 在导出 CPT 散文时，`convert_cot_to_midtrain_prose` 自动剥除 `{"res": ..., "reason": ...}` 外壳，保持 CPT `pt` 语料纯净。

### `M7` [`build_mm_wiki_cpt.py`](../../training/flash/build_mm_wiki_cpt.py) & [`refactor_v1_v4_pipeline.py`](../../training/flash/refactor_v1_v4_pipeline.py) — 建包、预算控制与零泄漏隔离
- **Mid-Training 建包** (`build_mm_wiki_cpt.py --mode midtrain`)：维持 30/35/15/20 桶配比、`<=25%` 合成图、`<=15%` QA 散文、`8192` 长度护栏、`0` raw ChatML/`<think>`，并记录 `ood_run_rows_blocked`、`incremental_already_consumed_skipped`、`template_family_overlap`。
- **Unified SFT 混合** (`refactor_v1_v4_pipeline.py`)：保持 `rule_grounded_audit_sft` 独立权重与双模标签；提供 `--sft-mixed-budget` 对 `206,929` 条文本 QA 分层限量；通过 `--template-exclusion-map` 保证训练集与评估/已训模板族 `template_family_overlap == 0`。

### `M8` [`enhance_flash_to_pro.py`](../../training/pro/enhance_flash_to_pro.py) & [`error_cluster_miner.py`](../../training/pro/error_cluster_miner.py) — Pro 后续增强与脏模版优先隔离（延后线）
- `aggregate_dpo_rejected_runs` 支持多 run `--cot-rejected` 传入，自动拦截 `sch_v04`、丢弃 `trial100` 并内容哈希去重（实盘得 `50,669` 净学生 DPO 对），`pro_enhance_manifest.json` 明确标 `deployment_scope="pro_future_deferred"`；
- `error_cluster_miner.py` 接入 `--template-quarantine` 与 `--template-family-map`：错题一旦命中粘贴 Bug/坏格式脏模板，立即开具 `fix_template_prompt_bug`（`requires_weight_update=False`），杜绝“用脏题改权重”；所有已折叠变体统一汇总进 `iteration_ledger.json`。

---

## 六、编排器 `orchestrator.py` 运行模式矩阵

[orchestrator.py](../../training/pipeline/orchestrator.py) 是 v3.0 推荐的 Python 统一入口：

| 使用场景 | 推荐 CLI 参数 | 说明 |
|---|---|---|
| **离线全链路端到端冒烟** | `--demo --target-model both --output-dir /tmp/v3_demo` | 零外部依赖跑通 Lite+Flash 全 7 阶段、`pro_dpo` 标 `deferred_to_pro_line` 并验证 `qwen35_27b` & `qwen38_flash_next` 就绪 |
| **仅运行模板清洗 + 资产对齐** | `--stages templates,assets --templates-input ... --assert-manifest-dir ... --datawheel-manifest-dir ...` | 快速产出 461 模板三元组、排除映射及 `Assert × Datawheel` 评测报告，零显卡消耗 |
| **限量小批量真盘抽检** | `--stages consolidate,v6_edit,midtrain_sft --batch-size 1000 --max-batches 5 --sft-mixed-budget 2000` | 只取前 `5,000` 条验证真实 parquet/JSONL 字段兼容性 |
| **多机分片并发跑批** | `--stages templates,v6_edit --batch-size 10000 --shard-index 0 --num-shards 4 --resume` | 分片执行大表并用 `merge_shards` 合盘 |
| **开启 Pro 后续 DPO/OPD 打包** | `--stages all --include-pro-future --target-model both` | 仅当需要推进 Pro 阶段时显式激活 `pro_dpo` |

---

## 七、双模型发射底盘、`Qwen3.8-Flash-Next` 迁移指南与 B300 四道墙

### 1. 数据契约 100% 复用，硬件拓扑无缝切换
[`model_profiles.py`](../../training/pipeline/model_profiles.py) 与 [`model_profiles.sh`](../../training/lib/model_profiles.sh) 让 `qwen35_27b` 与 `qwen38_flash_next` 共用完全相同的 `midtrain_train.jsonl` 与 `sft_unified_train.jsonl`：

| 配置项 | `Qwen3.5-27B` (`qwen35_27b`) | `Qwen3.8-Flash-Next` (`qwen38_flash_next`) |
|---|---|---|
| **模型体量** | 27B Dense (~54 GiB BF16) | 180B Total / 6B Active MoE + 51B PLE (~335 GiB BF16) |
| **8×B300 分布式拓扑** | `TP2/PP2`（或 `TP4/PP1`），全参/LoRA 均可 | `TP2 / EP4 / ETP1 / PP2` + `decoder_first_pipeline_num_layers=12` |
| **显存与核优化** | `recompute_granularity=selective`, `gradient_accumulation_fusion=false` | **`PLE_CPU_OFFLOAD=1`** + `moe_permute_fusion=true` + **`recompute_granularity=full`** |
| **单机微调边界** | `full` / `lora` | **单机仅允许 `lora`**（[`run_flash_next_b300.sh`](../../training/flash_next/run_flash_next_b300.sh) 对 `--train-mode full` 直接退出 2 拦截） |
| **推荐存储分层** | `notebook`（剩 746G 需留意清理）或 `--storage-tier share1` | **强制默认 `--storage-tier share1`**（share-1 余 25T，最低门禁 `900 GiB`） |
| **切分与导出门槛** | mcore export / LoRA merge | **必须完整 HF `.safetensors` dump**（`has_hf_safetensors_dump` 校验，拒收纯 `config.json` 目录） |

### 2. 一键切换流水线至 `Qwen3.8-Flash-Next`

```bash
# Lite 15% 快速 LoRA 迁移对照（DRY_RUN=1 先预览命令）
MODEL_FAMILY=qwen38_flash_next DEMO=1 DRY_RUN=1 bash training/lite/run_lite_pipeline.sh

# Flash 全链路（Step 1d 模板三元组 + Step 1e V6 编辑对 + WSD Midtrain + SFT）切入 Flash-Next
MODEL_FAMILY=qwen38_flash_next DEMO=1 DRY_RUN=1 bash training/flash/run_flash_pipeline.sh

# 直接调用 Flash-Next B300 发射器（支持 lite_cpt | flash_cpt | lite_sft | flash_sft）
DRY_RUN=1 bash training/flash_next/run_flash_next_b300.sh flash_sft \
  --model /mnt/share-1/models/Qwen3.8-Flash-Next \
  --dataset /mnt/share-1/cpt_sft/bundles/sft_unified_train.jsonl \
  --val-dataset /mnt/share-1/cpt_sft/bundles/sft_unified_val.jsonl \
  --lora-scope all_linear \
  --storage-tier share1
```

### 3. B300 四道墙工程加固操作清单
1. **墙 1 — MTP 幂等嫁接**（[`tools/graft_mtp_weights.py`](../../tools/graft_mtp_weights.py)）：
   ```bash
   # 先 dry-run 预检真实 .safetensors 与需补 keys
   python3 tools/graft_mtp_weights.py --checkpoint-dir <CKPT_HF> --base-model-dir <BASE_HF> --dry-run
   # 原子执行嫁接：自动生成 config.json.bak.<ts>，幂等二次运行返回 already_grafted_idempotent
   python3 tools/graft_mtp_weights.py --checkpoint-dir <CKPT_HF> --base-model-dir <BASE_HF> --apply
   ```
2. **墙 2 — `NPROC_PER_NODE` 自动数卡**（`training/lib/hw_b300.sh`）：`count_visible_gpus` 优先解析 `CUDA_VISIBLE_DEVICES` 与 `nvidia-smi -L`（无 GPU 环境下安全回退 `8`）。
3. **墙 3 — SFT Epoch vs Smoke 步数边界**：完整 SFT 默认注入 `--num_train_epochs ${SFT_EPOCHS:-1}`；开启 `SMOKE=1` / `--smoke` 时自动省略 `--num_train_epochs` 并切换 `--max_steps`。
4. **墙 4 — 轮替磁盘溢出 & APEX Fusion**：全线锁定 `--gradient_accumulation_fusion false`、`--save_total_limit 6`、`check_disk_headroom_gb`（27B 最低 `250 GiB`，Flash-Next 最低 `900 GiB`）及 [`run_cpt_27b_b300.sh`](../../training/cpt_27b/run_cpt_27b_b300.sh) `--storage-tier share1` 一键切盘。

---

## 八、质量红线、不变量核查表与零 GPU 全量验证

| 红线指标 | 约束值 | 守卫位置 |
|---|---|---|
| **`sft_overlap` / `eval_family_overlap` / `template_family_overlap`** | **`== 0`** | `build_mm_wiki_cpt.py`, `refactor_v1_v4_pipeline.py`, `error_cluster_miner.py` |
| **OOD 与废案侵入主池** | `sch_v04` / `trial100` **严格 `== 0`** | `canonical_store.py`, `build_mm_wiki_cpt.py`, `enhance_flash_to_pro.py` |
| **CPT 阶段 QA 散文占比 & ChatML 泄漏** | `qa_prose_token_share <= 0.15`；`raw_chatml_in_cpt_count == 0` | `build_mm_wiki_cpt.py` (`sanitize_qa_for_cpt`) |
| **CPT 合成图占比 & 单 doc 重复度** | `synth_image_share <= 0.25`；`doc_text_repeat == 1` | `build_mm_wiki_cpt.py`, `build_v2_image_pipeline.py` |
| **标准参考图库纯度** | `synthetic_in_standard_approved == 0` | `asset_aligner.py` |
| **单机 `Qwen3.8-Flash-Next` 全参误启动** | 退出码 **`2`** 拦截，仅放行 `--train-mode lora` | `run_flash_next_b300.sh`, `model_profiles.py` |

**本地零 GPU / 零下载完整验证命令**：

```bash
python3 -m py_compile $(find training tools tests -name "*.py")
for f in $(find training -name "*.sh"); do bash -n "$f"; done
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 training/pipeline/orchestrator.py --demo --target-model both --output-dir /tmp/v3_orch_demo
WORK_DIR=/tmp/v3_lite_fn DEMO=1 DRY_RUN=1 MODEL_FAMILY=qwen38_flash_next bash training/lite/run_lite_pipeline.sh
WORK_DIR=/tmp/v3_flash_fn DEMO=1 DRY_RUN=1 MODEL_FAMILY=qwen38_flash_next bash training/flash/run_flash_pipeline.sh
rm -rf /tmp/v3_*
```
