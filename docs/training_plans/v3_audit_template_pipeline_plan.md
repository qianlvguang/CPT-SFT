# CPT-SFT v3.0：实盘资产统筹、审核模板细粒度规则绑定与 Qwen3.8-Flash-Next 迁移方案

> **版本状态**：2026-11-22（v3.0）· **现役主焦点**：**Lite & Flash 有限范围高性价比提升**（DPO & OPD 收拢归口 **Pro** 后续线）· **跨仓契约**：严格只读对齐 `Coding/Assert` 与 `Coding/Datawheel`（零跨仓修改、零软链、零跨项目导入）。

---

## 一、2026-11-22 实盘训练资产对账与 Canonical 归并

v3.0 在 [`training/pipeline/schemas.py`](../../training/pipeline/schemas.py) 与 [`training/pipeline/canonical_store.py`](../../training/pipeline/canonical_store.py) 中建立全量实盘台账映射与按逻辑数据类型（`cpt_master` / `sft_unified` / `dpo_inventory` / `ood_eval` / `standard_assets` / `templates` / `v6_edit_pairs`）的 **Canonical 统一落盘结构**，彻底消除同类数据因产出批次分散在不同目录导致的重复训练与 OOD 污染：

| 逻辑数据类型 | 实盘源资产与批次构成 | 实测规模 | Canonical 处置策略 |
|---|---|---:|---|
| **CPT 主池 (`cpt_master`)** | `share-1/tpz/data/v-CPT/pt/cpt_master_pool.jsonl`（b001/b002 KB 多模态 `15,203`；b003/b004 Assert+ch2 CF `9,889`；b005 v-bank 回放 `110,000`；b006/b007 QA prose `133,805`；b008a/b08b/patch v2 `~6,075`） | `274,939` 行（`186,274` 族） | Canonical 基准主池；`b010b_withdrawn`（`40k`）等废弃批由 `JUNK_DISCARD_RUNS` 自动丢弃 |
| **Lite 已消费 CPT/SFT** | `lite_v3` `midtrain_train.jsonl`（已训入 `checkpoint-2257`，`dropped=0`）+ SFT `train/val` | `83,618` CPT；`49,036 / 2,578` SFT（`overlap=0`） | 经 `--consumed-batch-ledger`（[`build_mm_wiki_cpt.py`](../../training/flash/build_mm_wiki_cpt.py)）记录已消费样本 ID，防止增量重复统计 |
| **CoT 增量 (`remaining_v04`)** | `qa/cot_remaining_v04/` (`144,850` passed/prose；`206,929` `sft_mixed`；`34,490` rejected) | 净未入主池 prose **≈`47,175`**；未消费 `sft_mixed` **`206,929`** | `prose` 按 canonical 去重并入 `cpt_master`（严格 `<=15%` token 占比）；`sft_mixed` 经 `--sft-mixed-budget` 分层预算采样防止纯文压垮多模态通道 |
| **Strict OOD 锁定 (`sch_v04`)** | `qa/cot_sch_v04/`（`5,422` prose / `7,746` `sft_mixed` / `1,191` rejected） | `5,422` / `7,746` / `1,191` | `EXCLUDED_OOD_RUNS` + `--exclude-runs sch_v04 sch_ood` 强制拦截进主训练池，自动分流至 `canonical/ood_eval/` |
| **DPO 历史多批次库存 (`dpo_inventory`)** | 6 个 `qa/cot_*` run 汇总（含 `remaining_v04` `34,490`、`anime_film_v04` `12,565`、`bridge_5k v1/v2`、`sch_v04` `1,191`、`trial100` `53`） | `51,913` 原始 → 净 **`50,669`** 有效对 | 剔除 `sch_v04`（OOD 隔离）与 `trial100`（废案），统一归并至 `canonical/dpo_inventory/` 并 **冻结延后至 Pro 线使用** |
| **生图 v2 与 T1 分流台账** | `triage_ledger.jsonl`（`faithful 448 / derivative 10 / reject 104` + 确定性 `reject 300`）；`v2_omni_full_run1`（`11,346` 张消费锁定） | `562` + `300`；锁定 `11,346` | [`build_v2_image_pipeline.py`](../../training/flash/build_v2_image_pipeline.py) 三路分流：`faithful`→正池、`derivative`→`ch_v2_derivative_pair`、`reject`→`ch_v2_cf_pair`；不碰 `v2_omni_full_run1` |
| **编辑推理线 B (`v6_edit_pairs`)** | `v6_1.parquet`（已完成推理 `98.3% ok`）；`v7`（剔除 `v5` 与 `v3_t` 重合后净新推） | `v6_1` **`1,733,586`** 行；`v7` 原始 `3,132,803` → 净 **≈`2.44M`** | [`build_v6_edit_pairs.py`](../../training/flash/build_v6_edit_pairs.py) 以 `v6_1` 直喂 `v11_frozen` Omni 编辑（免重推）+ `v7` 去重 `v3_t`，输出 `ch_v6_edit_cf_pair` 与 SFT 对抗样本 |

---

## 二、聚焦 Lite & Flash：为什么现阶段将 DPO / OPD 延后到 Pro？

1. **Lite & Flash 目标定位**：先解决“**知识能进权重 + 规则执行时能稳健召回并按条款求值 +Thinking ON/OFF 均不崩溃 + B300 端到端稳定训完**”。在有限算力与数据预算内，提升最大的是：
   - 审核模板规则清洗与多版本折叠（清除粘贴错乱与噪音干扰）；
   - **`rule_grounded_audit_sft` 细粒度三元组训练**（直接打通 CPT 知识 ↔ 审核规则求值之间的断裂）；
   - `T1 derivative/CF` 与 `V6→v11` 线 B 视觉局部对照（治好背景误判、涂抹规避、图题冲突）；
   - B300 4 墙根治与存储分流（`share-1`）。
2. **DPO / OPD 收口至 Pro**：`50,669` 条净 `student_dpo_unified` 偏好对与 Think-ON→OFF Context Distillation 已在 `canonical/dpo_inventory/` 与 [`training/pro/enhance_flash_to_pro.py`](../../training/pro/enhance_flash_to_pro.py) 结构化就绪，但在现役 [`training/pipeline/orchestrator.py`](../../training/pipeline/orchestrator.py) 中默认标记为 `pro_dpo_opd_status="deferred_to_pro_line"`（仅当显式传入 `--stages ...pro_dpo` 或 `--include-pro-future` 时触发）。

---

## 三、模块化、流水线化与分批/分片处理内核 (`training/pipeline/`)

所有新旧大表（`274k CPT`、`206k sft_mixed`、`1.73M v6_1`、`2.44M net v7`）均支持可控批大小、确定性分片、原子落盘（`temp + os.replace`）与崩溃断点续跑（`--resume`）：

- [`training/pipeline/batch_runner.py`](../../training/pipeline/batch_runner.py)：`BatchConfig(batch_size, shard_index, num_shards, resume)`，流式读取 JSONL/JSON/Parquet（`pyarrow.parquet.ParquetFile.iter_batches`），输入指纹校验 + chunk 级断点续跑 + shard 归并。
- [`training/pipeline/canonical_store.py`](../../training/pipeline/canonical_store.py)：跨批次去重与合并落盘，强制 OOD run 分流与 junk 批清理，产出可审计 `consolidation_ledger.jsonl`。
- [`training/pipeline/orchestrator.py`](../../training/pipeline/orchestrator.py)：单一协调入口，串联 `templates → assets → consolidate → v2_images → v6_edit → cot → midtrain_sft`（+ 可选 `pro_dpo`），并联动 [`training/pipeline/model_profiles.py`](../../training/pipeline/model_profiles.py) 输出双模型就绪审计 `pipeline_run_manifest.json`。

---

## 四、`Assert × Datawheel` 只读标准图资产对齐与评测报告

通过 [`training/pipeline/asset_aligner.py`](../../training/pipeline/asset_aligner.py) 对只读清单目录 `Assert/manifests` 与 `Datawheel/assets/manifests` 执行合并与三口径严格评测（零跨仓写入、零代码导入）：

- **输入与合并总盘**：
  - `Assert` 资产：`1,347` 文件 / `4,668` 条 backlog 关联 / `37` 条 `approved_refs`；
  - `Datawheel` 清单：`1,031` 条结构化资产与可视化索引条目；
  - 统一去重 Canonical 标准资产：**`2,260`** 条（`assert` `1,310`、`assert+datawheel` 合并 **`37`**、`datawheel` `913`）。
- **Assert 严格三口径覆盖率实测**：
  - 原始条目映射率 `raw_entry_mapped_rate`：**`0.2374`**（`1,108 / 4,668`）；
  - 去重实体已批准率 `dedup_entity_approved_rate`：**`0.008`**（`37 / 4,637`）；
  - 需视觉标准图实体已批准率 `visual_required_approved_rate`：**`0.0079`**（`37 / 4,668`）；
  - 积压状态分布：`needs_identity_review=3,560`、`identity_verified_pending_visual_review=1,058`、`approved_reference=37`、`variant_review_required=7`、`rejected_mismatch=4`、`ambiguous=2`。
- **跨仓补盲与资产健康审计**：
  - 从 `Datawheel` 清单命中 `Assert` 未解决 backlog 实体：**`104`** 个跨仓补盲候选（`cross_repo_rescue_candidates.jsonl`），通过域名+前缀置信度区分直接候选（如 Superman/Iron Man/Gon Freecss/Zoro/Nezuko/Zenitsu 标为 `direct_candidate`）与跨域名歧义（如动漫机车 `Diesel` vs 奢侈品 `Diesel` 标为 `cross_domain_disambiguate`，以及过滤 2 字母 ISO 旗帜代码误匹配）；
  - 健康闸门：`synthetic_in_standard_approved = 0`（严防合成图冒充标准参考图），`native_resolution_below_512 = 1,143`（提示超分/向量重栅格化优先级），`needs_matting = 3`；
  - 对齐外部评测基准：`LogoDet-3K`（3,000 类 / 158,652 图）、`QMUL-OpenLogo`（352 类 / 27,083 图）、`ZACI-20`（3.9 万角色 / 145 万面孔对）。

---

## 五、461 审核模板、T1–T6 总索引与解决“训了知识但自审规则不激活”机制

### 1. 现象根因
模型在 CPT 阶段记住了实体视觉/本体事实（“知道皮卡丘有红腮黄耳闪电尾”），但面对线上长审核模板时常出现两类断裂：
1. **模版脏数据干扰**：复制粘贴错体（标题漫威正文审迪士尼、全黑队标题审比利时足协）、硬编码示例词泄漏、JSON 转义坏格式（中文贴 `true` 旁缺少引号或英文拼写错误）导致评测噪声与错误归因；
2. **规则-本体脱节（Activation Gap）**：模型按标题关键词直觉抢答，跳过 `[R1..Rk]` 前置条件/豁免但书/反转剔除，或在图文冲突时（标题写品牌词但图片干净无标）误杀。

### 2. 三层解法（`template_rule_registry.py` + `qa_cot_bridge_v05.md` + `refactor_v1_v4_pipeline.py`）
1. **卫生审计与 10 大认知原型折叠（[`training/flash/template_rule_registry.py`](../../training/flash/template_rule_registry.py)）**：
   - 将模板清洗分流为 `active_ip`、`quarantine_paste_bug`、`quarantine_test_junk`、`broken_json_schema`、`route_auxiliary_non_ip` 五类处置；
   - 按归一化关系/核心正文把多版本变体（如旧/新/`v2`）折叠至唯一 `template_family_id`（输出 `template_family_exclusion_map.json` 供 CPT/SFT/Pro 联合防泄漏）；
   - 映射至 10 大标准化审核原型 `AUDIT_ARCHETYPES`：`subject_host_isolation`、`image_title_conflict`、`common_word_disambiguation`、`auto_parts_compatibility_obfuscation`、`design_patent_trade_dress`、`anime_derivative_two_step`、`sports_collegiate_celebrity`、`boolean_rule_reverse_elim`、`multi_image_open_set`、`fuzzy_ocr_deformation`。
2. **细粒度规则绑定三元组（`channel="rule_grounded_audit_sft"`）**：
   - 对每个折叠后的模板族抽取结构化 `rule_skeleton`（`atomic_clauses`、`exclusion_clauses`、`logic_mode`：`all_and | any_or | reverse_elimination | two_step_gate`、`modality_scope`：`image_overrides_title | image_and_title | multi_image_sku`）；
   - 按家族产出 3 条配对样本：
     1. **`clause_satisfied_positive`**（Think-ON）：实体视觉锚点 + 全前置条件满足且无 `[Ex]` 豁免 → 逐条推演并裁决 `res=true`；
     2. **`single_clause_flip_negative`**（Think-ON）：保留同域关键词/表层线索但故意翻转单个决定性条款或命中 `[Ex]` → 禁止关键词直觉抢答，反转裁决 `res=false`；
     3. **`clean_direct_rule_twin`**（Think-OFF，`direct_source="clean_twin"`）：无 `<think>` 直答核验对齐 JSON，防止 Thinking=OFF 时规则服从崩塌；
   - 由 [`training/flash/refactor_v1_v4_pipeline.py`](../../training/flash/refactor_v1_v4_pipeline.py) 保留独立通道权重与 `enable_thinking` 配比（配合 `enable_channel_loss=true` 直接对规则绑定行为加权），并由 [`training/flash/gen_cot_from_qa.py`](../../training/flash/gen_cot_from_qa.py) `--cot-mode template_rule_v05`（[`training/flash/prompts/qa_cot_bridge_v05.md`](../../training/flash/prompts/qa_cot_bridge_v05.md)）在 Teacher CoT 阶段同步强化规则逐条求值与 CPT 散文自动去 JSON 壳转换。
3. **Pro 脏模版固定权重优先隔离（[`training/pro/error_cluster_miner.py`](../../training/pro/error_cluster_miner.py)）**：
   - 支持 `--template-quarantine` 与 `--template-family-map`：命中脏模板/粘贴 Bug 的错例直接开具 `fix_template_prompt_bug`（`requires_weight_update=false`），绝不盲目用错题微调权重。

---

## 六、`Qwen3.8-Flash-Next` 迁移就绪蓝图

[`training/pipeline/model_profiles.py`](../../training/pipeline/model_profiles.py)、[`training/lib/model_profiles.sh`](../../training/lib/model_profiles.sh) 与 [`training/flash_next/run_flash_next_b300.sh`](../../training/flash_next/run_flash_next_b300.sh) 实现 **数据零返工** 与 **硬件配置平滑切换**：

| 维度 | 现役 `Qwen3.5-27B` (`qwen35_27b`) | 迁移目标 `Qwen3.8-Flash-Next` (`qwen38_flash_next`) |
|---|---|---|
| **架构与显存压力** | Dense 27B（~54 GiB BF16） | 180B Total / 6B Active MoE + 51B PLE（~335 GiB BF16） |
| **数据契约复用** | `ms_swift_jsonl_v3`（`midtrain_train.jsonl` / `sft_unified_train.jsonl`） | **100% 同一套数据与通道标签直接复用，零重造数** |
| **8×B300 分布式拓扑** | `TP2/PP2`（或 `TP4/PP1`），全参 CPT + LoRA/全参 SFT | **`TP2 / EP4 / ETP1 / PP2` + `decoder_first_pipeline_num_layers=12` + `PLE_CPU_OFFLOAD=1` + `moe_permute_fusion=true` + `recompute_granularity=full`** |
| **单机微调策略** | Full CPT 或 LoRA SFT | **单机 8×B300 强制 `--train-mode lora`（拒绝 `full` 防爆显存）**；支持 `--lora-scope llm_only \| all_linear \| with_vit_merger` |
| **存储层级与转换门槛** | 默认 `notebook`（剩 746G 需留意 ckpt 清理） | 默认 **`--storage-tier share1`**（25T 空余，最低 headroom 900 GiB）；必须具备真实 HF `.safetensors` 权重目录（拒收仅含 `config.json` 残目录） |
| **管线一键切换** | 默认 `MODEL_FAMILY=qwen35_27b` | 设置 `MODEL_FAMILY=qwen38_flash_next` 即可驱动 `run_lite_pipeline.sh` 与 `run_flash_pipeline.sh` 切换至 `run_flash_next_b300.sh` |

---

## 七、B300“四道墙”实盘加固清单

针对 `lite_v3` 首轮发车连续命中的 4 个工程堵点，已在脚本层系统化固化：
1. **MTP 幂等嫁接墙** → [`tools/graft_mtp_weights.py`](../../tools/graft_mtp_weights.py)：发车前校验真实 HF `.safetensors` 分片（拒绝 config-only 空壳），自动留存带时间戳的 `config.json.bak.<ts>`，幂等拷贝 `model_mtp.safetensors` 并原子补全 `model.safetensors.index.json`。
2. **数卡与 `NPROC_PER_NODE` 自动检测** → [`training/lib/hw_b300.sh`](../../training/lib/hw_b300.sh)：`count_visible_gpus` 优先解析 `CUDA_VISIBLE_DEVICES` 逗号列表或 `nvidia-smi -L`（无 GPU 环境下安全回退 `DEF_NPROC_PER_NODE=8`）。
3. **SFT Epoch vs Smoke-Step 协议一致性** → `run_lite_pipeline.sh`、`run_flash_pipeline.sh` 与 `run_flash_next_b300.sh` 仅在非 smoke 模式显式注入 `--num_train_epochs ${SFT_EPOCHS:-1}`，smoke 模式强制走 `--max_steps` 且不传 `--num_train_epochs`。
4. **轮替炸盘 & Fusion 稳定性** → 统一 `--save_total_limit 6` + `--gradient_accumulation_fusion false` + 非 Dry-Run 下 `check_disk_headroom_gb` 拦截（`250G` / `900G`），同时在 `run_cpt_27b_b300.sh` 增加 `--storage-tier share1` 一键切盘。

---

## 八、待办实盘动作路线图（Next Operational Queue）

1. **Lite SFT 重发（27B `checkpoint-2257` 底座）**：四墙已合入基建，待集群排队重启 `49,036 / 2,578` SFT 并跑双模（Think-ON/OFF）Eval。
2. **Flash 3 步骨干实发（切盘 `share-1`）**：启用 `WORK_DIR=/share-1/.../flash_v3`、`COT_MODE_VER=template_rule_v05`、Step 1d/1e 全链路接入，规避 notebook 剩余 746G 风险。
3. **存储空间批复清理**：审批删除 `checkpoint-2200/` + `checkpoint-2240/`（释放 **810G**）与 `lite_pool_v2` / `lite_focus_pool`（**840MB**）。
4. **全量 `remaining_v04` 增量合池**：以 `--consumed-batch-ledger` 合并净 `47,175` `qa_midtrain_prose` 入 `canonical/cpt_master/`，以 `--sft-mixed-budget` 分层接入 `206,929` `sft_mixed`。
5. **线 B V6→v11 实盘跑批**：用 `v6_1.parquet`（`1,733,586` 行）免重推直接驱动 `build_v6_edit_pairs.py`（分片 `--num-shards`），再对其余净 `~2.44M` `v7` 行推 V6 检测并生成编辑前后对照对。
6. **生图 v2 `run1` 断点续跑**：从 `522/1,124` 续跑并锁定已消费 `11,346` 张 `v2_omni_full_run1`，通过 T1 `triage_ledger` 注入 `ch_v2_derivative_pair` / `ch_v2_cf_pair`。
7. **`Qwen3.8-Flash-Next` 首轮基准对齐**：使用 `MODEL_FAMILY=qwen38_flash_next` 跑通 Lite 15% LoRA 验证（对比 27B 增益与吞吐/显存曲线），再切全量 Flash 迁徙；随后开启 Pro `50,669` 净 DPO + OPD。
