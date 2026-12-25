# Stage 2：后训练操作手册（SFT → 压 FP Caption RL → OOD 规则 RL）

> **在四阶段训练主线中的位置**（见 [`four_stage_pipeline_guide.md`](four_stage_pipeline_guide.md)）：本文记录仓库完整保留的 `GRPO / GSPO-DAPO / CHORD` RL 工具链与奖励插件，供 **Stage 3 可选的 SFT→RL 扩展**（`--recipe rl_general_callback`）以及专项压 FP / OOD 规则 RL 按需调用。

本框架针对 **「看图识 IP/载体 → 压制二创误召回（FP）→ 匹配业务规则」** 真实生产场景，提供开箱即用的 `--recipe` 场景预设、发射前离线景观门禁（`reward_preflight.py`）、Pass@K 边界筛选器（`filter_rl_boundary.py`）、运行时崩塌熔断（`reward_guard.py`）与 Pareto 选档评估（`eval_caption_rl.py`）。

---

## 1. 全链路解耦架构（先压 FP，再训 OOD 规则）

```mermaid
flowchart LR
    A["Stage 1 CPT 合并底座<br/>(pre-caprl merged base)"] --> B["Stage 2.0: sft_coldstart<br/>(v2 think+JSON 契约冷启动)"]
    B --> C["Pass@K 采样 + filter_rl_boundary.py<br/>(55% FP/混淆靶 + 45% 真IP护栏)"]
    C --> D["Stage 2a: ip_fp_suppress<br/>(CHORD + GSPO-DAPO + verdict_flat 死区)"]
    D --> E["eval_caption_rl.py 选档 & Merge<br/>(FP 下降 + Recall 不掉)"]
    E --> F["Stage 2b: ood_rule_audit<br/>(OOD 规则 RL + 10~15% 二创 Replay)"]
```

**为什么必须两阶段解耦？**
1. **单向依赖**：OOD 规则判定依赖前端准确提取实体与视觉细节，必须先锚定视觉边界再学复杂规则。
2. **奖惩方向相反**：Stage 2a（`ip_fp_suppress`）重罚二创 FP（`-0.60`）；Stage 2b（`commodity_audit`）重罚漏放 FN（`-0.55`）。混训会导致策略震荡与无法归因。
3. **衔接护栏**：Stage 2a 选出 Pareto 最优档后执行 `swift export --merge_lora true` 合并，再重挂低秩 LoRA 跑 Stage 2b，并在 Stage 2b 混入 `10%~15%` 二创难负样本 Replay 防止 FP 反弹。

---

## 2. 场景预设一览（`--recipe`）

使用 `python3 training/post/launcher.py --list-recipes` 查看完整配置；任何字段均可通过显式 CLI 参数覆盖：

| `--recipe` | 路线 & 算法 | 奖励函数 | 核心用途与默认护栏 |
|---|---|---|---|
| `sft_coldstart` | `sft` | — | **Stage 2.0**：v2 契约（`<think>` + JSON）冷启动，锚定 `sharp_critical` 风格与细粒度描述。 |
| `ip_fp_suppress` | `rl_chord` + `gspo_dapo` | `ip_fp_suppress` | **Stage 2a 主力**：专攻二创/OC 压 FP。自动开启 `verdict_flat_deadband=1.0`、CHORD（`μ: 0.3→0.05`）、`save_steps=64`、`reward_guard_abort=true` 与遥测。 |
| `ip_caption_full` | `rl_chord` + `gspo_dapo` | `ip_caption_rl` | **Stage 2a 对照 Arm B**：Verdict + Caption 全轴联合 RL（`verdict_flat_deadband=0.0`）。 |
| `ood_rule_audit` | `rl_chord` + `gspo_dapo` | `commodity_audit` | **Stage 2b 主力**：OOD 商品审核与规则条款匹配 RL（CHORD `μ: 0.4→0.05` + 熔断）。 |

---

## 3. 五步标准操作流程（SOP）

### Step 1：校验数据契约与离线奖励景观（必过门禁）
```bash
python3 training/post/validate_post_dataset.py --mode sft --dataset <caption_v2.jsonl>
python3 training/post/reward_preflight.py --dataset <caption_v2.jsonl> --reward-funcs ip_fp_suppress
```
- 强制校验 `gold_echo_mean >= 0.5`、`gold_verdict_known_rate >= 0.98`、`gold_echo_committed_rate >= 0.98` 及单调性 `max(junk, format_break) < wrong < minimal_right <= gold_echo`。

### Step 2：从 Pass@K 采样筛出 FP 靶场 + Recall 护栏（3k~5k 精品池）
```bash
python3 training/post/filter_rl_boundary.py \
  --sft-dataset <caption_v2.jsonl> \
  --rollouts <passk_rollouts.jsonl> \
  --output <filtered_fp_and_guard.jsonl> \
  --target-fp-ratio 0.55
```
- 自动剔除全对的简单负样本，优先保留高 FP 二创与实体混淆样本，并按 `45%` 比例配齐真 IP 边缘护栏，防止 RL 矫枉过正把 Recall 压崩。

### Step 3：发射 Stage 2a 压 FP 短跑 RL（Dry-Run 预览，加 `--launch` 实跑）
```bash
bash training/post/run_post.sh \
  --recipe ip_fp_suppress \
  --model-family qwen4_35b_a3b --gpus 8 \
  --model <pre-caprl_merged_base> \
  --sft-dataset <filtered_fp_and_guard.jsonl> \
  --output-dir ./output/stage2a_fp_suppress \
  --vllm-mode server --validate-data
```

### Step 4：Pareto 选档评估与权重合并
```bash
# 先对 SFT 基线跑一次生成 baseline.json，再对各 ckpt（如 ckpt-64/128/192）对比门禁：
python3 training/post/eval_caption_rl.py \
  --gold <val_v2.jsonl> --predictions <ckpt_128_preds.jsonl> \
  --baseline <sft_baseline_report.json> --max-recall-drop 0.015
```
- 选出 **二创 FP 显著下降且标准 IP Recall 跌幅 `<= 1.5%`** 的最优 ckpt，执行 `swift export --merge_lora true` 合并。

### Step 5：发射 Stage 2b OOD 规则匹配 RL
```bash
bash training/post/run_post.sh \
  --recipe ood_rule_audit \
  --model-family qwen4_35b_a3b --gpus 8 \
  --model <stage2a_merged_model> \
  --sft-dataset <ood_audit_with_15pct_fanart_replay.jsonl> \
  --output-dir ./output/stage2b_ood_audit \
  --vllm-mode server --validate-data
```

---

## 4. 两级分层奖励与防钻漏洞设计（`v4.3.0-tiered`）

### `ip_caption_rl` / `ip_fp_suppress`（[caption_reward_plugins.py](../training/post/caption_reward_plugins.py)）
- **Tier 0（格式失败，`[-1.0, -0.90]`）**：`pv=unknown` 或缺失必需 JSON 时固定落入 Tier 0，内置微梯度阶梯（`+0.04*is_json + 0.03*explicit_verdict + 0.02*has_cap + 0.01*think_ok`），不叠 Tier 1 惩罚。
- **Tier 1（有效提交，`[-0.85, 1.0]`）**：即使叠满惩罚也不低于 `-0.85`，保证**任何有效提交严格高于格式垃圾**。

| 维度 | 权重 | 核心机制（与代码严格同步） |
|---|---:|---|
| **1. 非对称 IP 判定与实体门控** | `0.38` | `no_ip` 正确拒识 `+1.0`；**二创/OC 误召回（FP）`-0.60`**；漏放真 IP（FN）`-0.55`；错实体 `-0.50`；`uncertain` `0.00`；模棱两可 `-0.70`。判定错时次级维度 `0.10×~0.15×` 封顶。 |
| **2. 指令与模板遵循** | `0.12` | JSON/标签格式、`thinking_mode`、内部一致性（严禁 `has_ip=false` 却输出实体）、零控制符泄漏。 |
| **3. 细粒度 Caption 忠实度** | `0.24` | `0.80*bigram + 0.20*unigram` 防属性错绑 + 具体视觉/载体线索覆盖 + 分句级否定词防幻觉惩罚（`-0.25`）。 |
| **4. Think ↔ Answer 自洽与风格** | `0.14` | 兼容隐式 `</think>` 模板；末尾静音回溯结论句防矛盾；`sharp_critical` 仅在有具体视觉证据且最终输出干净时给分。 |
| **5. Thinking 长度校准** | `0.04` | 无下限凑字数压力，仅对超长冗余与 8-gram 复读衰减。 |
| **6. 反作弊惩罚** | 惩罚项 | `shortcut_fp_trap`（`-0.25`）、`caption_hallucination`（`-0.25`）、`answer_tone_leak`（`-0.20`，严禁尖锐口语泄漏到最终结论/Caption）、`profanity`（`-0.25`）、`contradiction`（`-0.20`）。 |

- **`ip_fp_suppress` vs `ip_caption_rl`**：两者打分完全一致，区别在于 `ip_fp_suppress` 默认启用 `verdict_flat_deadband=1.0`，在 verdict 全一致的组内自动将词面微差拉平为 0 优势，使 100% RL 梯度集中于压 FP 与实体边界。

### `commodity_audit`（[reward_plugins.py](../training/post/reward_plugins.py)）
- 同样已升级为 `4.3.0-tiered` 两级分层奖励（Tier 0 `[-1.0, -0.90]` / Tier 1 `[-0.85, 1.0]`）、隐式 `</think>` 兼容、`sharp_critical` 风格支持与 `RewardGuard` 组感知死区。

---

## 5. B300 MFU 优化与运行时红线监控

- **MFU 稳态配置**：推荐 `--vllm-mode server --async-generate true`（`vllm_gpu_memory_utilization=0.85`）；若用 `colocate`，保持 launcher 默认 `0.45`（切勿砍到 `0.3` 饿死 KV 池）。RL 默认 `IMAGE_MAX_TOKEN_NUM=4096` 并开启 `--overlap_grad_reduce`、`--overlap_param_gather`、`--cross_entropy_loss_fusion`、`--padding_free`。
- **遥测红线**（`reward_telemetry.jsonl`）：
  - `zero_variance` / `format_collapse` / `length_collapse`：连续 `patience` 次触发时，若开启 `--reward-guard-abort true` 直接熔断止损。
  - `nl_proxy_dominated`（`verdict_flat_rate > 0.8`）：提示当前样本过简单，建议用 `filter_rl_boundary.py` 缩减简单样本或切到 `ip_fp_suppress`。
  - `fp_rate` / `fn_rate`：实时追踪批内二创误召回与真 IP 漏放变化。
