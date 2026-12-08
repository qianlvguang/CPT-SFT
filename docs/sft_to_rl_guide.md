# Stage 2：原始 SFT 数据 RL 化（GSPO / CHORD）与 6 维商品审核奖励函数

## 1. 三条可切换后训练路线（`training/post/run_post.sh`）
1. `--route sft`：`megatron sft --tuner_type lora`，直接消费原始 SFT JSONL。
2. `--route rl_gspo`：通过 `sft_to_rl.py` 将原始 SFT 剥离为 `(prompt, solution)`，调用 `megatron rlhf --rlhf_type grpo --importance_sampling_level sequence`（序列级重要性采样，避免 MoE 在 token 级 GRPO 下路由抖动崩溃）。
3. `--route rl_chord`：在 GSPO 基础上追加 `--chord_sft_dataset <raw_sft>`，前期借 SFT 锚定 JSON/思考格式，后期随 $\mu$ 衰减过渡到 On-Policy RL 泛化。

> **CPT → 后训练衔接**：推荐先用 `swift export --merge_lora true` 合并 CPT LoRA（可传 `--emit-merge-cmd` 打印），再在合并底座上挂低秩后训练 LoRA。`qwen38_flash_next` 在 `4×B300` 下必须使用 `--vllm-mode server`。

## 2. 6 维反钻漏洞商品审核奖励体系（`commodity_audit`）

| 维度 | 权重 | 核心机制与防钻漏洞设计 |
|---|---:|---|
| **1. 非对称风险判定（门控主轴）** | `0.34` | 精确命中 `+1.0`；保守转人工 `+0.18`（防 Always-Abstain 刷分）；误杀 `+safe` `-0.25`；对存疑样本强下确定结论 `-0.35`；**漏放风险（FN）`-0.55`**；同时出现正反矛盾词的双重押注 `-0.60`。**Wrong-Verdict Gate**：判定错误时次级维度一律 `0.15×` 封顶。 |
| **2. 指令遵循** | `0.14` | JSON 合法性、`thinking_mode`（`on/off/auto`）、规则条款 F1 + **严惩编造未授权规则号**、零控制符与占位符泄漏。 |
| **3. 图文对齐与定位** | `0.20` | 实体别名集合 F1 + `[ymin, xmin, ymax, xmax]` 贪心匹配 IoU + **强文本先验陷阱抑制**（当 `meta.visual_present=false` 如兼容配件标题陷阱时，若模型声称“图中可见标识”，触发 `-0.25` 视觉幻觉惩罚）。 |
| **4. 推理质量与自洽性** | `0.16` | **Think ↔ Answer 极性自洽校验**（`<think>` 末尾判合规而最终输出判侵权等表里不一行为触发 `-0.20` 惩罚）；软饱和参考推理覆盖（允许合理改写，不逼迫死记 SFT 原文）；4 阶段审核结构检查。 |
| **5. 难度自适应 Thinking 长度** | `0.08` | 按 `meta.difficulty`（`easy/medium/hard`）设置梯形高原区间，并乘以 `(1 - 8gram重复率)` 与 `verdict_gate`，彻底封死无意义凑字数刷长度。 |
| **6. 显式反作弊惩罚 & 组级监控** | 惩罚项 | 8-gram 复读惩罚、超长/空答惩罚、强先验陷阱惩罚；配套 `analyze_rollout_group` 实时监控 Always-Abstain 崩塌、正负先验偏置与零方差组。 |
