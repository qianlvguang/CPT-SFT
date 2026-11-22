# CPT-SFT：同源三档（Lite / Flash / Pro）、审核模板规则绑定与 Qwen3.8-Flash-Next 就绪架构（v3.0）

围绕 **AutoVision 8×B300（`sm_103`）** 电商侵权 / IP 认知域适应战役，仓库在 v2.0「同源递进 `Lite ← Flash → Pro` + `8192` 序列」之上升级至 **v3.0**：聚焦现役 **Lite & Flash** 有限范围高性价比提升（**DPO / OPD 收口至 Pro 后续线**），纳入 461 审核模板卫生与 `rule_grounded_audit_sft` 细粒度规则绑定、实盘跨批次 `canonical/` 归并、只读 `Assert × Datawheel` 标准图资产对齐，并完成 **`Qwen3.8-Flash-Next`（180B/6B MoE + 51B PLE）** 单机 LoRA 迁移就绪准备；历史 H200 与 35B-A3B QSA/Muon 已归档至 [`archive/`](archive/README.md)。

![CPT-SFT Lite / Flash / Pro 全链路工作流程图](docs/training_plans/assets/cpt_sft_lite_flash_pro_workflow.png)

> 📘 **工程与架构详解**：
> - [**v3.0 模块化管线架构与操作手册**](docs/training_plans/v3_modular_pipeline_architecture.md) · [**v3.0 五层模块化架构图**](docs/training_plans/assets/cpt_sft_v3_modular_pipeline.png)
> - [**v3.0 实盘资产对账与 461 模板规则绑定总案**](docs/training_plans/v3_audit_template_pipeline_plan.md)
> - 整个 `CPT-SFT/` 是一个 Git 仓库，对应 [qianlvguang/CPT-SFT](https://github.com/qianlvguang/CPT-SFT)。AI 编码代理在此仓库工作前请先阅读 [AGENTS.md](AGENTS.md)。

## 目录架构

```text
CPT-SFT/
├── AGENTS.md                        # AI 编码代理工作约定与跨项目（Datawheel / Assert / OPD）契约
├── training/
│   ├── pipeline/                    # v3.0 核：schemas / batch_runner / canonical_store / asset_aligner / model_profiles / orchestrator
│   ├── lib/                         # B300 公共硬件与模型配置层（hw_b300.sh: 算卡+盘量预检, model_profiles.sh: 27B vs Flash-Next）
│   ├── cpt_27b/                     # 27B B300 发射链（run_cpt_27b_b300.sh: lite|flash|pro|pro_inc + --storage-tier notebook|share1）
│   ├── flash_next/                  # Qwen3.8-Flash-Next 8×B300 发射链（PLE_CPU_OFFLOAD=1, TP2/EP4/PP2, LoRA-only, share-1）
│   ├── lite/                        # Phase A：15% 整家族切片对照（MBS=1/GBS=4/8192 + 双模 SFT 4-wall 修复 + MODEL_FAMILY 双模型支持）
│   ├── flash/                       # Phase B：模板卫生/三元组（template_rule_registry）+ CoT v0.5/v0.4 + 生图v2 + V6->v11 线B + WSD Mid-Training & SFT
│   ├── pro/                         # Phase C（DPO/OPD 延后收口）：4项程序增强 + 多轮错例（含脏模版 fix_template_prompt_bug 隔离）
│   └── swift/                       # 单卡 / Flash-Next 独立 SFT 参考入口
├── archive/                         # 历史归档（H200 V1～V4 推荐线、H200 纯文本草案、35B-A3B QSA/Muon）
├── inference/                       # vLLM 0.32.0 B300 / RTX PRO 6000 服务脚本
├── environment/                     # CUDA/PyTorch 架构检查与编译说明
├── docs/
│   └── training_plans/
│       ├── v3_audit_template_pipeline_plan.md  # v3.0 总方案（实盘对账 / 461 模板规则三元组 / Assert×Datawheel / Flash-Next 迁移）
│       ├── lite/                    # Phase A Runbook（含 B300 7-steps 根因修复）
│       ├── flash/                   # Phase B CoT v0.4 详案、生图 v2 规范、Mid-Training 与工作流图
│       └── pro/                     # Phase C 同源程序增强与多轮闭环演进
├── tools/                           # 权重嫁接（graft_mtp_weights.py）、模块正则检查与工作流渲染器
└── tests/                           # 全套标准库单元测试与 Dry-Run 回归套件
```

## 核心升级亮点（v2.0 → v3.0，2026-11-22）

| 维度 | 旧方案病灶 | 升级后设计 |
|---|---|---|
| **实盘资产与跨批次散落** | CoT 6 run、CPT `b001-b008b`、`v6_1`/`v7`、DPO 库存散落易重漏或混入 `sch_v04` / `trial100` | [`training/pipeline/`](training/pipeline/orchestrator.py) 流式批/分片/断点合并进 `canonical/`，锁死 `sch_v04` OOD、丢弃 `trial100`、按需 `--sft-mixed-budget` 分层采样 |
| **自审核规则激活断裂** | 模型在 CPT 记了实体知识，但遇到长审核模板时跳过 `[R1..Rk]` 条款抢答或受粘贴脏模版误导 | [`template_rule_registry.py`](training/flash/template_rule_registry.py) 清洗+折叠家族+生成 `rule_grounded_audit_sft` 三元组（正例+单条款翻转负例+Direct twin）与 CoT v0.5 |
| **标准图跨仓对齐 (`Assert × Datawheel`)** | 双仓清单分散，待审实体积压多且难量化真实批准覆盖率 | [`asset_aligner.py`](training/pipeline/asset_aligner.py) 只读对齐 `2,260` 唯一资产，实测三口径覆盖率并产出 `104` 个带歧义标注跨仓补盲 |
| **B300 4-wall 与 `Flash-Next` 就绪** | SFT 首跑连撞 MTP 缺失、算卡数、epochs 与 406G 盘量轮替问题；Flash-Next 无主链兼容入口 | `tools/graft_mtp_weights.py` 幂等嫁接、`hw_b300.sh` 自动算卡/盘量守卫、`run_flash_next_b300.sh` 与 `MODEL_FAMILY=qwen38_flash_next` 无缝切模型（DPO/OPD 归 Pro） |
| **B300 步数 / CoT v0.4 / 生图 v2 基石** | 7-step 崩溃、`[S1]` RAG 退化、v1 生图同质化 1 doc 拆 10 行 | 沿用 `8192` 序列、`Clean Direct Twins >=80%`、QA散文 `<=15%`、合成图 `<=25%`、`doc_text_repeat==1` 与 `sft_overlap==0` |

## 本地检查（无 GPU / 零下载）

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 training/pipeline/orchestrator.py --demo --target-model both --output-dir /tmp/v3_orch_demo
DEMO=1 DRY_RUN=1 bash training/lite/run_lite_pipeline.sh
DEMO=1 DRY_RUN=1 bash training/flash/run_flash_pipeline.sh
DEMO=1 DRY_RUN=1 MODEL_FAMILY=qwen38_flash_next bash training/flash/run_flash_pipeline.sh
DRY_RUN=1 bash training/flash_next/run_flash_next_b300.sh flash_cpt --model /tmp/mock_fn --dataset /tmp/d.jsonl --output-dir /tmp/o
DEMO=1 DRY_RUN=1 bash training/pro/run_pro_pipeline.sh
bash training/cpt_27b/run_cpt_27b_b300.sh flash --model /data/autovision-cfs/autovision-notebook/algo4/models/Qwen3.5-27B
DRY_RUN=1 bash inference/serve_qwen35_27b.sh
```
