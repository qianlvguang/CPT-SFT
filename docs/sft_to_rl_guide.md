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

---

## 3. 线上真实分布 QA-Caption RL 6 维奖励体系（`ip_caption_rl`）

针对「有无 IP 结论 + 实体识别 + 细粒度视觉 Caption」联合输出，[`training/post/caption_reward_plugins.py`](../training/post/caption_reward_plugins.py) 提供独立且自动注册的 5 个 ORM（`ip_caption_rl`、`ip_caption_verdict`、`ip_caption_faithfulness`、`ip_caption_reasoning_think`、`ip_caption_judge_openai`）：

| 维度 | 权重 | 核心机制与防二创误召回设计 |
|---|---:|---|
| **1. 非对称 IP 判定与实体门控（主轴）** | `0.38` | `no_ip` 正确拒识 `+1.0`；**二创/OC 误召回（FP）`-0.65`**；命中 `confusable_entities` 或错误实体 `-0.50`；漏放标准 IP（FN）`-0.45`；模棱两可 `-0.70`。**Wrong-Verdict Gate**：结论错时次级维度一律 `0.10×~0.15×` 封顶，彻底堵死靠写长 Caption 刷分。 |
| **2. 指令与模板遵循** | `0.12` | JSON/标签格式合法性、`thinking_mode`、内部一致性（严禁 `has_ip=false` 却输出实体）、零控制符与 `<image>` 泄漏。 |
| **3. 细粒度 Caption 忠实度与排他线索** | `0.24` | Precision-加权 Token F1（防注水凑长）+ `key_visual_cues` 排他细节覆盖 + **反幻觉检查**（在 `no_ip` 图中肯定提及 `forbidden_cues` 或 `confusable_entities` 触发 `-0.25`）。 |
| **4. Think ↔ Answer 自洽与视觉核验** | `0.14` | 修复末尾静音绕过漏洞（回溯 `<think>` 结论句校验极性）；支持 `thinking_style="sharp_critical"`（仅在有具体视觉证据支撑且最终回答保持客观专业时奖励尖锐批判风格，严禁空洞吐槽）。 |
| **5. 难度自适应 Thinking 长度** | `0.04` | 去除了下限凑字数惩罚，仅对超长冗余与 8-gram 复读做衰减。 |
| **6. 显式反捷径惩罚 & 组级监控** | 惩罚项 | 8-gram 复读、超长、`shortcut_fp_trap`（`-0.25`）、`caption_hallucination`（`-0.25`）、`answer_tone_leak`（`-0.20`，严禁尖锐口语泄漏到最终结论/Caption）、`profanity`（`-0.25`）；`analyze_caption_rollout_group` 实时监控 `fanart_fp_spike` 等崩塌信号。 |

---

## 4. RL MFU / GPU 利用率优化与算法选型（GSPO vs GSPO-DAPO + CHORD）

### 为什么 RL 训练 GPU 利用率波动大？
1. **Colocate 同步锯齿**：vLLM rollout 与 Megatron 训练串行抢占显存与计算，长尾样本拖慢整组 barrier。
2. **多模态序列方差**：高分辨率图导致 `IMAGE_MAX_TOKEN_NUM` 过大，batch 内有效计算密度剧烈抖动。
3. **Judge 串行阻塞**：同步 HTTP Judge 逐条请求期间 GPU 全卡空等（`0%` 利用率）。

### `launcher.py` 已内置的 MFU 稳态优化
- **默认异步/分离推荐**：`--vllm-mode server --async-generate true`（自动配 `--vllm_gpu_memory_utilization 0.85`）；`colocate` 模式自动启用 `--sleep_level 1` 与 `0.45` 显存配额。
- **RL 图像 token 封顶**：RL 路线默认 `IMAGE_MAX_TOKEN_NUM=4096`（可用 `--image-max-token-num` 覆盖），显著降低长度方差与 ViT prefill 气泡。
- **Megatron 通信/算子融合**：默认开启 `--overlap_grad_reduce true`、`--overlap_param_gather true`、`--cross_entropy_loss_fusion true`、`--padding_free true`。
- **并发 Judge**：`IPCaptionJudgeOpenAIORM` 与 `RefJudgeOpenAIORM` 均通过 `ThreadPoolExecutor`（`JUDGE_MAX_WORKERS=16`）并发打分。

### Caption RL 算法选型建议
- **首选：`--route rl_chord --rl-algo gspo_dapo`**（序列级 GSPO + DAPO Clip-Higher `0.28` + `dynamic_sample` 动态重采样过滤全对/全错零方差组 + `overlong_filter` + CHORD 混入少量 SFT 锚定格式），最适合多模态 MoE + 二创难例边界校准。
- **备选**：若已做过充分格式 SFT 冷启动，可直接用 `--route rl_gspo --rl-algo gspo_dapo`；不建议在 MoE 上使用 token 级 `--rl-algo grpo`。

### 推荐两阶段解耦顺序：先 Caption RL，再 OOD 规则 RL
- **Stage 2a（`ip_caption_rl`）**：先在合并后的底座上用线上真实分布 QA-Caption 数据做 `rl_chord + gspo_dapo`，稳住标准图视觉识别并压低二创 FP，完成后执行 `swift export --merge_lora true` 合并。
- **Stage 2b（`commodity_audit` / OOD 规则 RL）**：在 Stage 2a 合并底座上重挂新低秩 LoRA 做 OOD 规则对齐，并混入 `10%~15%` 二创难负样本 Replay，防止非对称 FN 惩罚拉反弹二创误召回。

```bash
bash training/post/run_post.sh \
  --route rl_chord --rl-algo gspo_dapo \
  --model-family qwen4_35b_a3b --gpus 8 --model /path/to/merged_cpt_model \
  --sft-dataset schema/examples/sft_ip_caption_example.jsonl \
  --reward-funcs ip_caption_rl --vllm-mode server
```
