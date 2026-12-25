# WeMM-Ecom 通用训练数据配方与通用测试集整理

| 项目 | 说明 |
|---|---|
| **论文** | *WeMM-Ecom: Advancing Multimodal Content Understanding for WeChat E-Commerce*（`arXiv:2611.30662`，2026-11） |
| **团队** | 腾讯微信视觉团队（WeChat Vision Team） |
| **基座与规模** | 基于 `Qwen3.5` 架构，包含 `0.8B / 2B / 4B / 9B` Dense 与 `35B-A3B` MoE（原生支持 `262,144` tokens 上下文） |
| **开源入口** | GitHub：[Tencent/WeMM-Ecom](https://github.com/Tencent/WeMM-Ecom) · HuggingFace：[tencent/WeMM-Ecom-35B-A3B](https://huggingface.co/tencent/WeMM-Ecom-35B-A3B) |
| **开源边界** | 公开了**模型权重、推理/代码与技术报告**；**未公开原始训练集文件**及外部开源数据混合明细表 |

---

## 一、WeMM-Ecom 的通用训练数据与抗遗忘配方（公开披露汇总）

### 表 1A：各训练阶段通用数据占比、规模与防遗忘机制（已核实）

| 阶段 | 总规模 / 配比 | 通用数据占比与作用 | 关键训练机制 | 数据是否开源 |
|---|---|---|---|---|
| **CPT Stage 1** | 约 `370.32B tokens`（电商 `45.8%` / 通用 `54.2%`） | **通用多模态与文本占 `54.2%`（约 `200.7B tokens`）**，高比例通用底盘护栏防早期遗忘 | 在广泛多模态语料中逐步注入电商视觉与文本知识 | 未开源原始数据 |
| **CPT Stage 2** | 约 `76.66B tokens`（电商 `61.1%` / 通用 `38.9%`） | **通用多模态与文本占 `38.9%`（约 `29.8B tokens`）**，拉高电商浓度同时继续保底通用感知与长窗 | 聚焦视觉审核、结构化商品匹配、细粒度 OCR 清洗与推理能力 | 未开源原始数据 |
| **Post-Training · OPD**（在线策略蒸馏） | Thinking : Non-Thinking Prompt = **`4 : 1`** | 混入通用推理、视觉感知、指令遵循与电商 Prompt；**不依赖静态 Off-Policy SFT 死背外部答案** | 学生自采轨迹，由更强同系教师做 token-level log-prob 差值监督（clipped actor objective）：`Qwen3.5-122B-A10B` → `9B / 35B-A3B`；`WeMM-Ecom-35B-A3B` → `4B`；`WeMM-Ecom-9B` → `0.8B / 2B` | 未开源 Prompt 池 |
| **Post-Training · Parameter Merge**（参数合并） | 1 次参数空间线性插值（等权 `1 : 1`） | **直接借力原版官方后训练 `Qwen3.5` 基座的通用权重**，零训练成本恢复通用能力 | 将 OPD 后检查点的 **Vision + Language 参数** 与原版后训练 `Qwen3.5` 基座做等权合并 | 仅需官方基座权重 |
| **Post-Training · GRPO RL**（强化学习） | 数千条精选 Prompt；Thinking : Non-Thinking = **`4 : 1`** | 兼顾通用约束遵循与垂域可验证奖励，**RL 放在最后削尖业务边界** | 可验证奖励（商品匹配等价性、加权 bbox IoU 定位、严格结构化约束与合规审核） | 未开源 RL Prompt 池 |

### 表 1B：通用数据披露边界与本项目可执行开源平替

`WeMM-Ecom` 未放出训练数据下载包，也未在公开摘要中逐一列出外部开源 SFT 文件名。若在本仓库复现其通用抗遗忘效果，建议按以下两路落地：

| 落地路线 | 适用场景 | 具体执行方式 |
|---|---|---|
| **路线 1：类 WeMM-Ecom 低 KL 路径（优先推荐）** | 已有 Stage 2b 终模，通用指标出现轻中度回撤 | 1）先将 Stage 2b 终模与原版 `Qwen3.8-Flash-Next` 做参数空间线性插值合并；<br>2）对退化项 Prompt 用原版官方底座（或更强同系模型）做 OPD 或补一轮短跑 `rl_chord` 收尾，避免静态大盘 SFT 冲平 RL 边界 |
| **路线 2：监督式补训路径** | 必须合入 15w 业务 SFT + 通用数据做 SFT 巩固 | 按 [post_training_alignment_guide.md](post_training_alignment_guide.md) 的 `D（定向修复）+ G（通用保留）` 开源候选池（`FineVision`、`Mantis-Instruct`、`Infinity-MM`、`MMIF-23k (v1/sft)`、`Tülu 3 Persona IF`、`SmolTalk2 no_think`、`Infinity-Instruct` 去代码、`COIG-CQIA`）按**监督 token 比例**构造，并在 SFT/合并之后视需要补短跑 RL 削尖业务边界 |

---

## 二、WeMM-Ecom 的通用测试集体系（64 个公开通用榜单 × 8 大象限）

### 表 2A：评测协议与核心公开均值对照（0–100 分制）

- **双模式统一口径**：单权重分别完整评测 **`Thinking`** 与 **`Instruct（Non-Thinking）`** 两套模式，所有榜单统一折算到 `0–100` 分制。
- **公开均值对照（已核实）**：

| 评测盘 | `WeMM-Ecom-35B-A3B` | `Qwen3.8-Flash-Next` | 其他对照模型 | 核心结论 |
|---|---:|---:|---|---|
| **64 个公开通用榜单均值** | **`76.37`**（Thinking） | — | `Qwen3.5-35B-A3B`（低 `0.17`）、`MiniCPM-V-4.7-35B-A3B`（低 `5.60`）、`Valley3-32B`（低 `9.13`） | 垂直强化后通用能力实现**零回撤**并反超同尺寸基座；轻量档 `WeMM-Ecom-2B` 达 `63.50`（Thinking）/ `60.44`（Instruct） |
| **28 个电商垂域榜单均值**（23 内部 + 5 开源） | **`74.35`** | `73.15` | `HY4`: `72.13`、`Qwen3.5-397B-A17B`: `72.01`、`Qwen3.6-35B-A3B`: `70.99`、`Qwen3.5-35B-A3B`: `70.43` | `35B-A3B`（3B 激活）在电商垂域反超 `Qwen3.8-Flash-Next` 等更大模型 |

### 表 2B：64 个公开通用评测集的 8 大官方象限与已核实代表榜单

| 序号 | WeMM-Ecom 官方象限 | 能力覆盖说明 | 已从论文 / 模型卡核实的代表榜单 | 对本项目的防遗忘价值 |
|---:|---|---|---|---|
| **1** | **General VQA** | 通用视觉问答、中文文化与视觉事实知识、抗视觉幻觉 | `ChineseSimpleVQA`、`CCBench`、`MMStar`、`HallusionBench`、`RealWorldQA`、`MMBench`、`MMVet`、`MME`、`SEED` | 补齐中文视觉实体/事实与文化常识盲区，直测视觉幻觉 |
| **2** | **Document & Chart Understanding** | 文档、密集 OCR、图表与信息图解析 | `OCRBench`、`DocVQA`、`InfoVQA`、`ChartQA`、`AI2D` | 护栏商品包装小字、配料表、参数图与资质证书识别 |
| **3** | **STEM Reasoning** | 视觉数理与多学科逻辑推理 | `VisuLogic`、`MMMU`、`MathVista`、`MathVision` | 监测纯视觉逻辑与多步推理是否因垂直微调退化 |
| **4** | **Spatial Understanding** | 物理空间关系、视角与相对位置理解 | `CV-Bench`、`BLINK`、`RealWorldQA`（空间子项） | 独立护栏商品比例、遮挡、多视角空间一致性 |
| **5** | **Grounding & Counting** | 目标框定位与细粒度数量计数 | `RefCOCO`、`CountBench` | 独立护栏 `bboxes` 定位能力与多件商品数量核对 |
| **6** | **Multi-Image Understanding** | 多图对比、跨图推理与差异辨别 | `MuirBench`（及多图对比类榜单） | 对应电商多张主图/详情图/实拍图联合判别 |
| **7** | **Instruction Following** | 严格格式与多约束指令遵循 | `IFEval`、`IFBench` | 独立盯防微调后多约束与输出契约退化 |
| **8** | **Text-Centric Tasks** | 纯文本通识、语言理解与基础推理 | `MMLU`（及纯文本通识/推理类榜单） | 防止多模态垂直训练导致语言主干掉智 |

> [!NOTE]
> **清单完整度说明**：表 2B 中的 8 大象限名称及代表榜单均已从 `arXiv:2611.30662` 与 `Tencent/WeMM-Ecom` 公开资料核实；论文完整附录中 64 个通用榜单的**全部逐行清单**以及 28 个电商集中的 **5 个开源电商榜单确切名单**（电商开源方向常见如 `ChineseEcomQA`、`EcomBench`、`ShoppingBench` 等）在公开检索摘要中未逐行展开，后续下载 `arXiv:2611.30662` PDF Appendix 后可直接回填完整逐行对照表。

---

## 三、与本仓库评测和补训方案的对照与可直接引入项

对照 [post_training_alignment_guide.md](post_training_alignment_guide.md)、[sft_to_rl_guide.md](sft_to_rl_guide.md) 与 [post_data_format.md](../schema/post_data_format.md)，建议直接引入以下 4 项 `WeMM-Ecom` 实践：

1. **必补 3 个中文 / 纯视觉硬核榜单**：在现有评测矩阵中补充 **`ChineseSimpleVQA`**（中文视觉事实）、**`CCBench`**（中文文化视觉）与 **`VisuLogic`**（纯视觉逻辑）。
2. **拆分独立监控象限**：将 **`Grounding & Counting`**（`RefCOCO`、`CountBench`）与 **`Spatial Understanding`**（`CV-Bench`、`BLINK`）从泛 VQA/OCR 中拆出单报，防止局部能力退化被均分掩盖。
3. **增加第三方开源电商校验集**：引入 **`ChineseEcomQA`** 等公开电商基准，与内部 IP / 商品审核金标形成“内部 + 开源”双校验，防止过拟合内部标注模板。
4. **双模式 8 象限分表汇报 + 低成本优先路线**：按 8 大象限各报 `0–100` 均分且 `Thinking / Non-Thinking` 分表；补训时优先验证 **`参数合并 → OPD / 短跑 RL`**，再决定是否启动全量监督式混训。
