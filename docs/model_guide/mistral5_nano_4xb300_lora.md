# Mistral 5 Nano（NemoChonk-Nano-95B-A7B）4×B300 冻结基模 LoRA 综合推理与训练方案

本方案面向 **单机 4×B300（4 × 288 GB HBM3e = 1,152 GB，Blackwell SM103，NVLink 5）**，核心原则是：
- **全程冻结官方发行版基模**（512 路由专家原生 MXFP4 + Dense 层 MXFP8 + 线性注意力/Router BF16，整包 ~63 GB）；
- **不把 95B 基座永久反量化成 BF16，也不在上线前 merge 回基座重压 MXFP4**；
- 在同一套 4×B300 硬件上打通 **`no_think` 改造 + 指令遵循 + 知识注入 + LoRA-RL + 多 LoRA 生产推理**。

---

## 一、4×B300 硬件与显存预算

| 场景 | 并行/拓扑 | 基座显存 | 剩余显存与用途 | 适用目标 |
| :--- | :--- | :--- | :--- | :--- |
| **生产推理（吞吐优先）** | `DP4 × TP1`（4 个独立 vLLM 实例） | 每卡 ~63 GB | 每卡 ~200 GB KV Cache + 多 LoRA 动态槽位 | 高并发在线评测/服务，吞吐约 4× |
| **生产推理（长上下文低延迟）** | `TP2` 或 `TP4` | 每卡 ~16–32 GB | 超大 KV Cache | 256K–1M 长上下文、最低 TTFT |
| **LoRA SFT / 知识注入 / `no_think`** | 单机 `4×B300`：`FSDP2 + EP=4 + HybridEP` | 每卡 ~16–25 GB | 每卡 >230 GB 给 packed 激活与 LoRA 优化器状态 | 128K 长上下文多模态 SFT + 融合算子 |
| **LoRA RL（GRPO / GSPO / OPD）** | **分离式（推荐）**：GPU `0–1` Actor（`FSDP2 + EP=2`）+ GPU `2–3` Rollout（`2× DP1 TP1` vLLM） | Actor 每卡 ~32 GB；Rollout 每卡 ~63 GB | Actor 与 **Reference 共享同一份冻结基模**（关 LoRA 即 ref，**0 额外 Ref 显存**） | 每步只热同步 ~50–300 MB LoRA 权重到 vLLM |

> Blackwell SM103（`TORCH_CUDA_ARCH_LIST="10.3"`）原生支持 MXFP4 / MXFP8、`FA4` 与 `cuDNN` GDP 线性注意力融合算子。

---

## 二、冻结基模 LoRA 架构与两档挂载方案

### 为什么能“冻结不反量化占显存”？
- **显存常驻**：基座权重全程以原生 packed `uint8` MXFP4 + E8M0 scale 冻结存放（~63 GB 整包，无基座梯度与优化器状态）。
- **反向计算**：`dx = dy @ W_frozen` 绕不开 `W_frozen`，在 [`frozen_mxfp4_lora.py`](../../training/mistral5_nano/frozen_mxfp4_lora.py) 中采用 **算子级逐层即时解包（per-layer on-the-fly dequant）**——算到当前层才临时生成几百 MB 的 BF16 缓冲，算完立刻释放，绝不把 95B 全模型反量化常驻显存。

### 两档挂载方案

| 档位 | 挂载范围 | Rank 建议 | 优点与限制 |
| :--- | :--- | :--- | :--- |
| **Tier 1（默认推荐）** | Attention（`q/k/v/o_proj`）+ GDP 线性注意力投影 + Shared Expert（`gate/up/down_proj`）；冻结 Vision、Router、512 路由专家 | `r=64, alpha=128` | **100% 兼容 vLLM `--enable-lora` 开箱即用**，最稳、显存最小、收敛最快 |
| **Tier 2（重知识注入）** | Tier 1 + 512 路由专家 3D Grouped Per-Expert LoRA（`FrozenMXFP4GroupedLinear`） | 专家 `r=8~16` | 容量上限更高，上线前需实测目标 vLLM 版本的 `--enable-lora` 是否支持融合 3D MoE 专家 LoRA |

---

## 三、三大目标统一数据与训练配方

1. **`no_think` 改造**：使用 [`prepare_nothink_sft_data.py`](../../training/mistral5_nano/prepare_nothink_sft_data.py) 生成 **`80% no_think（empty_thinking_block: true，[THINK][/THINK]）+ 20% effort_low`** 混合数据，配合 `NeMo AutoModel` 的 `NemoChonkProcessor(mode="finetuning", reasoning_effort="low", empty_thinking_block=True)`。
2. **指令遵循 + 知识注入**：在 [`nemochonk_4xb300_lora_sft.yaml`](../../training/mistral5_nano/nemochonk_4xb300_lora_sft.yaml) 中混配 `knowledge_injection` / `instruction_following` / `boundary_abstention`。
3. **LoRA-RL（GRPO / GSPO / OPD）**：参考 [`nemochonk_4xb300_lora_rl.yaml`](../../training/mistral5_nano/nemochonk_4xb300_lora_rl.yaml)，`no_think` 样本考核正确性 + 拒答 + 零思考泄漏奖励。

---

## 四、生产推理铁律：绝不 merge 回 MXFP4 再重压

直接用 [`serve_mistral5_nano.sh`](../../inference/serve_mistral5_nano.sh) 启动原封不动的官方 MXFP4 基座并挂载 `--enable-lora`：

```bash
ENABLE_LORA=1 MAX_LORAS=4 MAX_LORA_RANK=64 \
  LORA_DIR=/data/loras \
  LORA_MODULES="sft=/loras/lora_sft_4xb300 rl=/loras/lora_rl_4xb300" \
  bash inference/serve_mistral5_nano.sh
```

RL Rollout 场景额外加 `ALLOW_RUNTIME_LORA_UPDATE=1`（注入 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`）。

---

## 五、端到端 4 步执行清单

1. **基线探针与评测**：`inference/serve_mistral5_nano.sh` + [`tools/mistral5_probe_nothink.py`](../../tools/mistral5_probe_nothink.py) + [`tools/mistral5_eval_runner.py`](../../tools/mistral5_eval_runner.py)。
2. **数据准备与 4×B300 LoRA SFT（默认 Dry-Run，加 `--launch` 实际执行）**：
   ```bash
   python3 training/mistral5_nano/prepare_nothink_sft_data.py \
     --input <raw.jsonl> \
     --output data/mistral5_sft_nothink_80_20.jsonl \
     --nothink-ratio 0.80 --validate-images

   TRAIN_DATA=data/mistral5_sft_nothink_80_20.jsonl \
     bash training/mistral5_nano/launch_4xb300_lora_sft.sh
   ```
3. **4×B300 LoRA RL（可选进阶）**：按 [`nemochonk_4xb300_lora_rl.yaml`](../../training/mistral5_nano/nemochonk_4xb300_lora_rl.yaml) 启动 GPU 2–3 Rollout 与 GPU 0–1 Actor。
4. **多 LoRA 推理与同测试集回归**：使用 `tools/mistral5_eval_runner.py --model sft` / `--model rl` 对比基线与 Qwen3.8-Flash-Next（BF16 / NVFP4 QAT）。
