# 四阶段全套训练流程方案（`Qwen3.8-Flash-Next`）

本文档定义面向 **`Qwen3.8-Flash-Next`（`qwen38_flash_next`）** 的最新四阶段训练主线，以及本仓库在各阶段的职责边界。

> **本仓库覆盖范围**：重点维护 **Stage 1（四源 Caption CPT）** 与 **Stage 3（通用回调：SFT 主线 + 可选 SFT→RL 扩展）** 的训练启动、校验与配置真源；提供 **Stage 2（同分布多图/单图 SFT）** 的数据契约、视觉预算与 LoRA 预设；**Stage 4（专项 OPD 蒸馏）仅作为下游承接阶段在本文档界定输入输出与回归门禁，本仓不内置本地 OPD/GKD 训练器代码**。

---

## 1. 全链路架构图

```mermaid
flowchart LR
    S1["Stage 1（本仓核心）<br/>四源 Caption CPT<br/>orig + gen + audit_merch + general"] --> M1["Merge LoRA"]
    M1 --> S2["Stage 2（契约与预设）<br/>全域审核模版同分布 SFT<br/>线上商品图/实拍图（多图+单图）"]
    S2 --> M2["Merge LoRA"]
    M2 --> S3A["Stage 3A（本仓主力）<br/>通用能力与智力回调 SFT<br/>sft_general_callback"]
    M2 -. 可验证/高价值子集迁移 .-> S3B["Stage 3B（本仓保留扩展）<br/>回调与对齐 RL（SAPO-DAPO / GSPO-DAPO + CHORD）<br/>rl_general_callback / ip_fp_suppress / ood_rule_audit"]
    S3A --> M3["Merge & 回归验收"]
    S3B --> M3
    M3 --> S4["Stage 4（下游外部）<br/>专项 OPD 蒸馏<br/>未入联合 SFT 或未达标模版"]
```

---

## 2. Stage 1 — 四源 Caption CPT（本仓核心）

- **目标模型**：`Qwen3.8-Flash-Next`（`qwen38_flash_next`，48L = 36 GDN + 12 QSA，512E Top-10 + 共享专家，51B PLE）。
- **四源数据通道**（推荐统一使用 `channel` 字段，配合 `--enable_channel_loss true` 分路监控 loss）：
  1. `caption_orig`：原图 caption；
  2. `caption_gen`：生图 caption；
  3. `caption_audit_merch`：商品图 caption（对应违规审计模版的实际正负例）；
  4. `caption_general`：通用 caption。
- **数据卫生约束**（见 [`schema/cpt_data_format.md`](../schema/cpt_data_format.md)）：
  - 仅允许单条 `{"role": "assistant", "content": "..."}`，严禁对话控制符与 `<think>`；
  - `caption_audit_merch` 必须保持**客观视觉/载体/风险特征描述**，严禁混入线上审核指令模版词或判定外壳；
  - 推荐 `<image>` 放在正文前缀，并通过 `--require-image-prefix` 抽检。
- **硬件拓扑与 LoRA 预设**（单一真源 [`training/common/profiles.py`](../training/common/profiles.py)）：
  - `8×B300`：`TP=2, PP=2, EP=4, first_pp=12, SP=true, PLE_CPU_OFFLOAD=1`；
  - `4×B300`：`TP=1, PP=1, EP=4, SP=false, PLE_CPU_OFFLOAD=1`；
  - 默认 `--lora-preset knowledge_default`（`r=8 / a=32 all-linear` + 放开 `Aligner`，冻结 `ViT / Router / 51B PLE`）；
  - 视觉预算建议显式传入 `--image-max-token-num 2048`（或 `2048–4096`），超过 `4096` 启动器会提示视觉 token 开销偏高。
- **校验与预演命令**：
  ```bash
  python3 training/cpt/validate_dataset.py \
    --dataset <cpt_4src.jsonl> \
    --expected-channels caption_orig caption_gen caption_audit_merch caption_general \
    --require-image-prefix

  bash training/cpt/run_cpt.sh \
    --model-family qwen38_flash_next --gpus 8 \
    --model <qwen38_base_model> \
    --dataset <cpt_4src.jsonl> \
    --image-max-token-num 2048 \
    --train-iters <iters> \
    --output-dir ./output/stage1_cpt
  ```
- **产出衔接**：选取收敛稳定的检查点执行 `swift export --merge_lora true` 合并，作为 Stage 2 底座。

---

## 3. Stage 2 — 全域审核模版同分布 SFT（契约与预设支持）

- **目标**：使用全域审核模版获取的线上实际商品图、实拍图（**多图 + 单图**），全部采用线上实际使用的审核模版构造 prompt，与真实应用场景完全同分布，学习指令遵循、风格偏好及部分垂类知识。
- **本仓提供的预设与护栏**：
  - Recipe：`--recipe sft_audit_indist`（`max_length=16384`、`IMAGE_MAX_TOKEN_NUM=2048`、`--enable_channel_loss true`、`save_steps=128`）；
  - `qwen38_flash_next` LoRA 预设：`--lora-preset post_sft_multimodal`（`r=8 / a=32 all-linear` + 放开 `Aligner`，`aligner_lr=3e-6`，适配多图视觉对齐；若只需冻结 `Aligner` 可切回 `post_all_linear`）；
  - 多图数据校验：全域审核模版会复用相同 prompt 文本，校验时须使用 `--prompt-audit-mode multimodal` 并传 `--max-length 16384` 检查单图/多图分布与潜在截断：
    ```bash
    python3 training/post/validate_post_dataset.py --mode sft \
      --dataset <stage2_train.jsonl> --val-dataset <stage2_val.jsonl> \
      --prompt-audit-mode multimodal --max-length 16384
    ```
- **产出衔接**：完成合并并记录基线评测结果（审核主指标 + 通用能力基准），作为 Stage 3 的父模型 `P`。

---

## 4. Stage 3 — 通用能力与智力回调（本仓核心：SFT 主线 + RL 扩展）

- **目标**：从 Stage 2 merge 后的父模型 `P` 出发，抽取少量 Stage 2 分层回放数据 + 通用领域 SFT 数据，回调智力与通用能力，在保住电商/审核垂类大幅提升的前提下避免通用能力退化。
- **配比与验收方法论**：按 [`docs/post_training_alignment_guide.md`](post_training_alignment_guide.md) 核算有效监督 token 占比（而非仅看行数占比），并执行同协议配对评测。

### Path 3A（主力）：回调 SFT（`--recipe sft_general_callback`）
- **核心默认项**：低学习率 `lr=5e-6`、`max_length=8192`、`IMAGE_MAX_TOKEN_NUM=2048`、`save_steps=64`（密存盘便于选 Pareto 档）、`save_total_limit=12`、`--enable_channel_loss true`（同步盯 `stage2_replay` 与 `general_text` / `general_mm` loss）。
- **推荐 LoRA 预设**：`--lora-preset post_callback`（仅挂 `GDN/QSA` 低秩投影，冻结 `ViT / Aligner / Router / 稀疏专家`，最小化垂类知识与视觉对齐扰动；若多模态能力同步显著回退，可显式切到 `post_all_linear`）。
- **预演命令**：
  ```bash
  bash training/post/run_post.sh \
    --recipe sft_general_callback \
    --model-family qwen38_flash_next --lora-preset post_callback --gpus 8 \
    --model <stage2_merged_model> \
    --sft-dataset <stage3_callback_mix.jsonl> \
    --output-dir ./output/stage3_callback_sft
  ```

### Path 3B（保留扩展）：部分 SFT 迁入 RL（`--recipe rl_general_callback` 及原有 RL 预设）
当 Stage 3 中某类任务具备**可验证奖励信号**（如硬格式/JSON Schema、规则集合匹配、二创/OC 压 FP 边界、指令硬约束）时，本仓保留完整的 `SFT ⇄ RL` 切换能力：
- **`--recipe rl_general_callback`**：`rl_chord` + `sapo_dapo`（亦可 `--rl-algo gspo_dapo` 切回），默认开启非零 KL 锚 `--beta 0.02` 与较高的 CHORD SFT 托底（`chord_mu: 0.4 → 0.1`），低学习率 `lr=3e-6`，`save_steps=64`，自动开启 `reward_guard_abort` 与遥测。
- **既有专项 RL 预设完整保留**：`ip_fp_suppress`、`ip_caption_full`、`ood_rule_audit`（操作细则与奖励景观见 [`docs/sft_to_rl_guide.md`](sft_to_rl_guide.md)）。
- **RL 防退化实操护栏**（结合 27B Stage2a 实测经验）：
  1. 在 `qwen38_flash_next` 上优先使用 `--vllm-mode server --async-generate true`（4×B300 禁止 `colocate`）；
  2. 不要裸跑 `beta=0` 且无 CHORD 托底的纯 GRPO；
  3. 启用 `verdict_flat_deadband=1.0` 时，推荐增大组内探索（如 `--num-generations 8`）并先用 `filter_rl_boundary.py` 筛选有分歧的边界题，避免早期同判死锁；
  4. 开启样本原文抽样与离线 checkpoint 对比评测，确认通用能力与垂类指标双达标后再合并。
- **预演命令**：
  ```bash
  bash training/post/run_post.sh \
    --recipe rl_general_callback \
    --model-family qwen38_flash_next --gpus 8 \
    --model <stage2_or_stage3a_merged_model> \
    --sft-dataset <stage3_verifiable_subset.jsonl> \
    --vllm-mode server \
    --output-dir ./output/stage3_callback_rl
  ```

---

## 5. Stage 4 — 专项 OPD 蒸馏（下游外部环节）

- **定位**：全套流程的最后一环，针对 **未参与 Stage 2 SFT 联合训练** 的模版，或 **Stage 2/3 后指标仍不达标** 的场景，构造专门的教师模型执行 On-Policy Distillation（OPD）。
- **本仓边界**：不在 `CPT-SFT` 本地维护 OPD/GKD 训练器与教师部署脚本；本仓负责交付经过回归验收的 **Stage 3 合并权重**。
- **建议上游交付与回归门禁**：
  1. **输入产物**：Stage 3 最优 merged 权重、数据哈希、模板/解码配置及冻结的开发/封存基线报告；
  2. **教师构造方向**：按未达标模版或新模版构建专项教师（如单模版精调教师或特权上下文教师）；
  3. **验收底线**：目标模版/未达标指标显著提升，且 Stage 2 已上线审核模版与 Stage 3 回调后的通用能力指标退化不超过预设容忍线。
