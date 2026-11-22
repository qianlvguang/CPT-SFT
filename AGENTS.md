# AGENTS.md — CPT-SFT 编码代理工作约定

本文件为在 `Coding/CPT-SFT` 仓库内工作的 AI 编码代理提供项目结构、跨项目联动关系（与 `Coding/Datawheel`、`Coding/OPD` 互通）及验证规范。**修改代码或文档前请先阅读本文件与上层 [`~/Documents/AGENTS.md`](../../AGENTS.md)。**

---

## 1. 仓库定位与跨项目互通关系

`CPT-SFT`（GitHub: [qianlvguang/CPT-SFT](https://github.com/qianlvguang/CPT-SFT)）是工作区的**训练、推理与领域对齐中枢**，与同级目录 [`../Datawheel/`](../Datawheel/README.md)、[`../OPD/`](../OPD/README.md) 构成完整闭环：

```mermaid
flowchart LR
    DW["Coding/Datawheel<br>多模态商品与图元合成飞轮 (V6 通道 + Qwen-Image-2.1 规范)"] <-->|"1. 供给 V6 与 263万 v-bank 实拍<br>2. 接收 Pro 错例重采样处方"| OPD["Coding/OPD<br>ToDi 双通道 KL + BSD 闭源桥接 + Think-ON->OFF 蒸馏"]
    OPD <-->|"Pro 导出 pro_opd_bsd_seeds.jsonl + 学生 DPO/KTO 契约"| CS["Coding/CPT-SFT<br>B300 27B 同源 Lite/Flash/Pro + CoT v0.4 + ImageGen v2"]
    DW -->|"variant=6 (loss_V6) 接入统一 SFT"| CS
```

| 关联项目 | 相对路径 | 互通接口与数据契约 |
|---|---|---|
| **`Coding/Datawheel`** | `../Datawheel/` | 1. **训练与生图契约（严格只读）**：Datawheel 导出的 V6 parquet 接入 [`training/flash/build_v6_edit_pairs.py`](training/flash/build_v6_edit_pairs.py) 与 [`training/flash/refactor_v1_v4_pipeline.py`](training/flash/refactor_v1_v4_pipeline.py)；[`training/flash/build_v2_image_pipeline.py`](training/flash/build_v2_image_pipeline.py) 对齐 `Datawheel/docs/QWEN_IMAGE_2_1_PIPELINE.md` 的 Edit/I2I 与 VLM/OCR 门禁。<br>2. **标准图资产只读对齐**：[`training/pipeline/asset_aligner.py`](training/pipeline/asset_aligner.py) 经显式 CLI 路径只读消费 `Datawheel/assets/manifests/`（零写入、零软链、零 Python `sys.path` 导入），输出统一标准图汇总与基准评测摘要。 |
| **`Coding/Assert`** | `../Assert/` | 1. **标准参考图三口径只读评测**：[`training/pipeline/asset_aligner.py`](training/pipeline/asset_aligner.py) 通过显式 `--assert-manifest-dir` 只读对齐 `Assert/manifests/`（`assets`、`links`、`approved_refs`、`sports_crests`、`sch96`），联合 `Datawheel` 统计去重资产、严控零合成入标并输出 `cross_repo_rescue_candidates.jsonl` 补盲清单，**严禁向 `Coding/Assert` 写入或创建跨仓导入**。 |
| **`Coding/OPD`** | `../OPD/` | 1. **Think-ON→OFF 上下文蒸馏与闭源桥接（Pro 后续线）**：[`training/pro/enhance_flash_to_pro.py`](training/pro/enhance_flash_to_pro.py) 导出 `pro_opd_bsd_seeds.jsonl`（`think_on_to_off_context_distill`）与 `pro_dpo_kto_pairs.jsonl`，交由 `../OPD/bsd_api_bridge.py` 与 `../OPD/kl_objectives.py` 对齐无思考低延迟部署表现（现役 Lite/Flash 阶段默认 `deferred_to_pro_line`）。<br>2. **深度特化 LoRA 路由**：`../OPD/depth_lora_router.py` 的 `--target_regex` 可直接接入 `training/swift/train_*.sh`。 |

---

## 2. 目录结构与职责边界

| 目录 | 职责 | 关键入口 |
|---|---|---|
| `training/pipeline/` | **v3.0 模块化流式管线核心**：实盘台账归类 (`schemas.py`)、分批/分片/断点执行 (`batch_runner.py`)、跨批次合并 (`canonical_store.py` 锁 `sch_v04` 丢 `trial100`)、`Assert×Datawheel` 只读对齐 (`asset_aligner.py`)、`27B→Flash-Next` 就绪评估 (`model_profiles.py`) 与全局协调 (`orchestrator.py`) | [`training/pipeline/orchestrator.py`](training/pipeline/orchestrator.py)、[`training/pipeline/canonical_store.py`](training/pipeline/canonical_store.py)、[`training/pipeline/asset_aligner.py`](training/pipeline/asset_aligner.py) |
| `training/lib/`, `training/cpt_27b/` & `training/flash_next/` | **B300 校准与双模型发射底盘**：算卡数 & 盘量检查 + `storage-tier <notebook\|share1>`；27B (`TP4/MBS2/GBS16/8192`) 与 `Qwen3.8-Flash-Next` (`PLE_CPU_OFFLOAD=1, TP2/EP4/PP2, LoRA-only, share-1`)；MTP 幂等嫁接工具 `tools/graft_mtp_weights.py` | [`training/lib/hw_b300.sh`](training/lib/hw_b300.sh)、[`training/cpt_27b/run_cpt_27b_b300.sh`](training/cpt_27b/run_cpt_27b_b300.sh)、[`training/flash_next/run_flash_next_b300.sh`](training/flash_next/run_flash_next_b300.sh)、[`tools/graft_mtp_weights.py`](tools/graft_mtp_weights.py) |
| `training/lite/` | **Phase A（Lite 按比例切片对照）**：默认从 Flash 四桶 Mid-Training 池整家族按 `15%` 切片（`val0`）避免 7-step 崩溃；支持 `MODEL_FAMILY=qwen35_27b\|qwen38_flash_next` | [`training/lite/slice_flash_to_lite.py`](training/lite/slice_flash_to_lite.py)、[`training/lite/run_lite_pipeline.sh`](training/lite/run_lite_pipeline.sh) |
| `training/flash/` | **Phase B（Flash 现役主力）**：461 审核模板卫生与 `rule_grounded_audit_sft` 三元组 (`template_rule_registry.py`)、CoT v0.5/v0.4 知识内化 (`gen_cot_from_qa.py`)、生图 v2+T1 三路 (`build_v2_image_pipeline.py`)、V6→v11 线 B (`build_v6_edit_pairs.py`)、单阶段 Mid-Training (`build_mm_wiki_cpt.py`) 与统一 SFT (`refactor_v1_v4_pipeline.py`) | [`training/flash/template_rule_registry.py`](training/flash/template_rule_registry.py)、[`training/flash/build_v6_edit_pairs.py`](training/flash/build_v6_edit_pairs.py)、[`training/flash/build_mm_wiki_cpt.py`](training/flash/build_mm_wiki_cpt.py)、[`training/flash/run_flash_pipeline.sh`](training/flash/run_flash_pipeline.sh) |
| `training/pro/` | **Phase C（DPO/OPD 收口于此，后续增强与多轮演化）**：`aggregate_dpo_rejected_runs` + 4 项程序增强 + 错例挖掘（含 `--template-quarantine` 脏模版固定权重优先处方与多轮 `iteration_ledger.json`） | [`training/pro/enhance_flash_to_pro.py`](training/pro/enhance_flash_to_pro.py)、[`training/pro/error_cluster_miner.py`](training/pro/error_cluster_miner.py)、[`training/pro/run_pro_pipeline.sh`](training/pro/run_pro_pipeline.sh) |
| `training/swift/` & `archive/` | 单卡 / Flash-Next 独立参考 SFT 入口；H200 / QSA 历史归档 | [`archive/README.md`](archive/README.md) |
| `docs/training_plans/` & `tools/` & `tests/` | 分层方案文档（含 `v3_audit_template_pipeline_plan.md`）、工作流图渲染器与全量单元测试 | [`docs/training_plans/v3_audit_template_pipeline_plan.md`](docs/training_plans/v3_audit_template_pipeline_plan.md) |

---

## 3. 编码与工程铁律

1. **零硬编码本机路径**；Python 使用 `Path(__file__).resolve().parent...`，Shell 使用 `SCRIPT_DIR` 与环境变量覆盖。
2. **默认安全 Dry-Run（`DRY_RUN=1` / 缺省不传 `--launch`）**。
3. **防泄漏、防 Thinking-OFF 崩溃与防 CPT QA 污染**：
   - `doc_family_id` / `template_family_id` 在跨阶段与多轮账本中单调累计隔离，强制 `sft_overlap == 0` 与 `eval_family_overlap == 0`；
   - 禁止 `flag`/`geo` 走纯 T2I；禁止单条 doc 复制 10 行（必须 `doc_text_repeat == 1` 多图打包）；
   - 禁止 raw ChatML / `<think>` 进入 `megatron pt`，必须转为 `ch_qa_knowledge_prose`（`<= 15%`）；
   - Direct 桶 `>= 80%` 为来自通过 CoT 的高质 `Clean Direct Twins`，严禁仅由失败降级垃圾垄断直答模式。
4. **不将权重、大体积数据或运行临时目录（`output_demo/`、`__pycache__/`）纳入 Git**。

---

## 4. 提交前必跑验证命令

```bash
python3 -m py_compile training/pipeline/*.py training/lite/*.py training/flash/*.py training/pro/*.py training/pro/montessori/*.py tests/*.py tools/*.py
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 training/pipeline/orchestrator.py --demo --target-model both --output-dir /tmp/cpt_sft_v3_orch_check
bash training/cpt_27b/run_cpt_27b_b300.sh flash --model /data/autovision-cfs/autovision-notebook/algo4/models/Qwen3.5-27B
DRY_RUN=1 bash training/flash_next/run_flash_next_b300.sh flash_cpt --model /tmp/mock_fn --dataset /tmp/d.jsonl --output-dir /tmp/o
WORK_DIR=/tmp/cpt_sft_lite_check DEMO=1 DRY_RUN=1 bash training/lite/run_lite_pipeline.sh
WORK_DIR=/tmp/cpt_sft_flash_check DEMO=1 DRY_RUN=1 bash training/flash/run_flash_pipeline.sh
WORK_DIR=/tmp/cpt_sft_pro_check DEMO=1 DRY_RUN=1 bash training/pro/run_pro_pipeline.sh
DRY_RUN=1 bash training/pro/montessori/run_montessori_pipeline.sh
rm -rf training/pro/montessori/output_demo /tmp/cpt_sft_*_check
git status -s
```
