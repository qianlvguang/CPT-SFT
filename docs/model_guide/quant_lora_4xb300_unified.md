# 4×B300 统一 Quant-LoRA（SFT / SAPO RL / Merge & Update）工程方案

本方案面向单机 **4×B300（4 × 288 GiB HBM3e = 1,152 GiB，Blackwell SM103，NVLink 5）**，将 **Mistral 5 Nano（原生 MXFP4/MXFP8/BF16）** 与 **同形态量化 Qwen3.8-Flash-Next（4-bit NVFP4/MXFP4 路由专家 + FP8 Dense/Shared + BF16 PLE/GDN/Router，`PLE_CPU_OFFLOAD=1`）** 纳入统一架构、统一显存预算、统一合并/更新护栏与统一 SAPO + CHORD + `online_audit_v2` RL 工程体系。

- **模型/拓扑/合并策略单一真源**：[`training/common/profiles.py`](../../training/common/profiles.py)（`QUANT_LORA_PROFILES`、`QuantLoRAProfile`、`MergeUpdatePolicy`）
- **统一 Quant-LoRA 启动器与合并守卫**：[`training/quant_lora/`](../../training/quant_lora/)（`primitives.py`、`merge_policy.py`、`launcher.py`、`run_quant_lora.sh`）
- **Mistral 5 Nano 专项参考与 SAPO-RL 桥接**：[`mistral5_nano_4xb300_lora.md`](mistral5_nano_4xb300_lora.md)、[`training/mistral5_nano/`](../../training/mistral5_nano/)（`sapo_loss.py`、`reward_bridge.py`、`launch_4xb300_lora_rl.sh`、`nemochonk_4xb300_lora_rl.yaml`）
- **推理热更新入口**：[`inference/serve_mistral5_nano.sh`](../../inference/serve_mistral5_nano.sh)、[`inference/serve_qwen38_quant_lora.sh`](../../inference/serve_qwen38_quant_lora.sh)

---

## 一、双模型参数与 4×B300 显存 / 并行预算

### 1.1 双模型混合精度权重分布

| 维度 | Model A：Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) | Model B：同形态量化 Qwen3.8-Flash-Next (`nvidia/Qwen3.8-Flash-Next-NVFP4` / 4-bit 主干) |
| :--- | :--- | :--- |
| **总参 / 激活 / 结构** | `95.2B` 总参 / `6.7B` 激活；72 混合子层（GDP 线性注意力 + Full Attn）；`512E Top-10` + 1 Shared Expert；3-token MTP；1M 上下文；Tekken 262k 词表 | `125B` 主干 / `6B` 激活 + `51B` PLE + `4B` MTP；48 层（36 GDN + 12 QSA，**`num_kv_heads=2`** 限制 `TP <= 2`）；`hidden=2560, moe_inter=640`；`512E Top-10` + 1 Shared Expert |
| **路由专家规模与格式** | ~`86B` 原生 **OCP MXFP4**（`1×32 E8M0`，4.25 b/p）≈ **45.7 GiB** | `48 × 512 × 3 × 2560 × 640 = 120.80B`（占主干 **96.6%**）：**NVFP4**（`1×16 E4M3 + FP32 global`，4.50 b/p）≈ **63.3 GiB**（若 MXFP4 约 **59.8 GiB**） |
| **Dense / Shared 层** | ~`5.5B` **MXFP8** ≈ **5.8 GiB** | ~`2.2B` **FP8**（Shared Expert + GDN/QSA 投影）≈ **2.3 GiB** |
| **高敏 BF16 保留层** | ~`3.7B`（GDP 控制/Router/Vision/Embed/MTP）≈ **7.5 GiB** | ~`2.2B`（Router/4-branch GR/GDN-ctrl/ViT/Embed/lm_head）≈ **4.4 GiB**；可选 `4B` MTP（推理 ~7.5 GiB，训练 0） |
| **GPU 常驻整包权重** | **~58–63 GiB**（对比 BF16 190 GiB） | **~70–85 GiB**（含 ModelOpt 边缘 BF16/对齐约 **80–95 GiB**；对比 BF16 主干 ~233 GiB / 整模 ~335 GiB） |
| **51B PLE 放置** | 无 PLE | **强制 `PLE_CPU_OFFLOAD=1`** 放 Host RAM（BF16 ~95 GiB 或 FP8 ~47.5 GiB；单卡推理若用 FP8 PLE 亦可在 GPU 常驻 ~133 GiB） |

### 1.2 4×B300（4 × 288 GiB HBM3e）并行拓扑与显存对比

| 阶段 / 场景 | Model A：Mistral 5 Nano (MXFP4) | Model B：Qwen3.8 量化版 (NVFP4 + PLE Offload) | Model B：Qwen3.8 BF16 基线 (PLE Offload) |
| :--- | :--- | :--- | :--- |
| **SFT / CPT (`EP=4, TP=1, PP=1`)** | `NeMo AutoModel` (`FSDP2+EP=4+HybridEP`)：基座 **~16–25 GiB/卡**，剩余 **~250 GiB/卡** | `NeMo AutoModel` (`NVFP4ExpertStorageMixin`) 或自定义 packed hook：基座 **~23–28 GiB/卡**，剩余 **~245 GiB/卡** | `ms-swift Megatron` (`TP=1, EP=4, PP=1`)：基座 **~65–72 GiB/卡**，剩余 **~205 GiB/卡** |
| **2+2 分离式 RL**（GPU `0–1` Actor `EP=2` + GPU `2–3` Rollout `2×DP1 TP1`） | Actor **~32–36 GiB/卡**（关 LoRA 即 Ref，**0 额外 Ref 显存**）；Rollout **~63 GiB/卡**（~200 GiB KV/卡） | Actor **~40 GiB/卡**（**0 额外 Ref 显存**）；Rollout **解锁单卡 `TP=1`**（**~80–90 GiB/卡**，~180 GiB KV/卡；GPU FP8 PLE 也仅 ~133 GiB/卡） | Actor **~122 GiB/卡**（偏紧）；Rollout **无法放进 `TP=1`**，被迫 `TP=2`（~122–170 GiB/卡，吞吐减半且无法 colocate） |
| **生产推理** | **`DP4×TP1`**（吞吐优先，~63 GiB/卡）或 `TP2`（超长上下文低 TTFT） | **`DP4×TP1`**（~80–90 GiB/卡 + Host PLE，或 ~133 GiB/卡 GPU FP8 PLE） | `DP2×TP2`（~122–170 GiB/卡，并发吞吐减半） |

> **关键收益**：对 Qwen3.8-Flash-Next 而言，采用同形态 4-bit 量化主干 + `PLE_CPU_OFFLOAD=1` 不仅将单卡权重压缩至 ~25 GiB（SFT `EP=4`），更核心的价值是**解锁 4×B300 分离式 RL 的单卡 `TP=1` Rollout（2 副本并跑）以及生产 `DP4×TP1`**。

---

## 二、4-bit 冻结基模直训 LoRA：显存驻留、反向解包与两档挂载

### 2.1 常驻冻结显存 vs 反向逐层即时解包（`dx = dy @ W_frozen`）

| 量化格式 | 打包与缩放拓扑 | 常驻冻结存储 | 前向 ($y = xW^T + s(xA^T)B^T$) | 反向 ($dx = dy \cdot W + s(dy B)A$) |
| :--- | :--- | :--- | :--- | :--- |
| **OCP MXFP4** | E2M1 nibble (`uint8 [..., K//2]`) + `1×32` `E8M0` ($2^{e-127}$) | **4.25 b/p** (`0.53125 B/p`)，`requires_grad=False`，0 梯度/0 优化器 | 原生 Blackwell FP4 TC GEMM（W4A4/W4A8）或逐层解包 BF16/FP8 | **数学上必经逐层/分块即时解包**至 BF16/FP8，算完即释放 |
| **NVFP4** | E2M1 nibble (`uint8 [..., K//2]`) + `1×16` `FP8 E4M3` + 标量 `FP32 global` | **4.50 b/p** (`0.5625 B/p`)，`requires_grad=False`，0 梯度/0 优化器 | 同上（5th-gen Blackwell TC 原生 W4A4/W4A8 或 W4A16） | **数学上必经逐层/分块即时解包**至 BF16/FP8，算完即释放 |

- **为什么反向即时解包不可绕过**：LoRA 梯度 `dA`/`dB` 不读 $W_{\text{frozen}}$，但向上游传播的 **`dx = dy @ W_frozen` 严格需要 $W_{\text{frozen}}^T$**。两款官方量化权重均采用沿 `in_features` ($K$) 的 **1D 块缩放**（非 2D $16\times 16$ 块缩放，`arXiv:2509.25149`），而反向沿正交轴 `out_features` ($N$) 规约，无法直接以原打包格式走转置 FP4 Tensor Core。
- **瞬态峰值显存（绝不把 95B/125B 整模反量化常驻）**：
  - Model A（`EP=4`）：单 MoE 层本地专家 ~0.6–0.9B → 全层 BF16 瞬态 **~1.2–1.8 GiB**（`MXFP4GroupedMM` SRAM 分块时 **< 0.4 GiB**）；Dense MXFP8 层 ~75 MiB。
  - Model B（`EP=4`, 128E/卡）：单 MoE 层本地 0.63B → 全层 BF16 瞬态 **~1.26 GiB**（分块 **< 0.25 GiB**）；`EP=2`（256E/卡）为 **~2.52 GiB**（分块 **< 0.5 GiB**）。
- **Step-0 冻结存储硬门禁（防静默 BF16 升格）**：`nemochonk_4xb300_lora_sft.yaml` 若直接以 `torch_dtype: bfloat16` + `experts: torch_mm` 加载而未启用 `MXFP4ExpertStorageMixin` / `MXFP4GroupedMM`，可能将 86B 专家静默反量化为 BF16（暴涨至 ~48–55 GiB/卡并引入训推网格偏差）。统一原语 [`training/quant_lora/primitives.py`](../../training/quant_lora/primitives.py) 提供 `verify_frozen_4bit_state` 执行 Step-0 打包缓冲区 `requires_grad=False`、显存水位与专家 SHA-256 校验；GPU 侧走融合 GroupedMM/Triton 核，CPU 单测保留纯 Python 参考实现。

### 2.2 Tier 1 vs Tier 2 LoRA 挂载对比与生态风险

| 档位 | 挂载范围 | 参数量 & RL 同步体积 | 优点与限制（2026 年末生态核实） |
| :--- | :--- | :--- | :--- |
| **Tier 1（`--tier tier1_dense_safe`，默认推荐）** | Attention + GDP/GDN 线性注意力投影 + Shared Expert（`r=32..64`）；**冻结 Vision / Router / PLE / 512 路由专家** | ~`150–450M` 参数；RL 热同步 **~100–350 MB/步**；AdamW ~2–7 GiB | **100% 生产级兼容 vLLM `--enable-lora` 与 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`**，支持零摩擦多 LoRA A/B 与热回滚，收敛最稳 |
| **Tier 2（`--tier tier2_routed_experts`，重知识注入）** | Tier 1 + 512 路由专家 3D Grouped Per-Expert LoRA（`r=8`） | Qwen3.8：`48×512×3×(2560+640)×8 = 1.887B` → **3.77 GB/步**；Mistral 5 Nano：~1.2–2.2B → **2.4–4.4 GB/步** | **vLLM 端高风险**：存在 `vllm#42629`（CUTLASS NVFP4 MoE LoRA 缺口）、`vllm#48862`（Triton LoRA 在 `modelopt_fp4` 上 fp32/bf16 错配引发 CUDA illegal memory access）、`#31782`/`#35329` 及静默回退 BF16 隐患。启用前**必须**过 `VLLM_STRICT_QUANT_SCHEME=1` + 显存水位 + 热重载冒烟门禁 |

> 另注：`nvidia/Qwen3.8-Flash-Next-NVFP4` 的 FP8 PLE 存在 `vllm#54765`（`ngram_embedding.weight_scale`）已知问题，上线前须核验目标 vLLM 镜像已包含对应修复。

### 2.3 框架生态支持矩阵（2026 年末）

| 框架 | Mistral 5 Nano (`NemoChonk`) | Qwen3.8-Flash-Next (NVFP4 + 51B PLE) | 关键定位与缺口 |
| :--- | :--- | :--- | :--- |
| **NVIDIA NeMo AutoModel** | **首选一等支持**（`NemoChonkForCausalLM`、`FA4`、`cuDNN` GDP、`HybridEP`、`MXFP4ExpertStorageMixin`） | 原生 `NVFP4ExpertStorageMixin` / `GroupedExpertsNVFP4`（迁移前需核验 51B PLE CPU 卸载与 `ms-swift` 对齐度） | 冻结 4-bit MoE LoRA 训练主力 |
| **NVIDIA NeMo-RL** | **RL 主力引擎**：`automodel_cfg` 原生支持 FSDP2+EP+VLM+LoRA，**默认 Native A/B LoRA Refit 到 vLLM**（无需 `merged`），内置 CISPO/GSPO/TIS/ICEPOP | 可复用同套 `automodel_cfg` 管线 | `ClippedPGLossFn` 尚未内置 SAPO/CHORD YAML 开关 → 通过 [`training/mistral5_nano/sapo_loss.py`](../../training/mistral5_nano/sapo_loss.py) 约 60 LOC 插件注入 |
| **ms-swift + Megatron-Core** | 不支持（缺原生 `NemoChonk`/GDP/MXFP4） | **BF16 生产主力**（`PLE_CPU_OFFLOAD=1`、`TP=1/EP=4`、`dist_muon`、原生 `sapo`/`chord`/`dapo`） | 不能直接把 ModelOpt NVFP4 safetensors 加载为冻结 4-bit QLoRA 缓冲区；适合 BF16 主干 SFT + ModelOpt QAD 导出 |
| **verl** | 不支持（假设 HF transformers/tokenizer，缺 `NemoChonk`/GDP/`tekken.json`） | 仅作 SAPO 参考实现（`compute_policy_loss_sapo`） | — |
| **NVIDIA ModelOpt / TorchAO** | `--cast_mxfp4_to_nvfp4`；TorchAO `moe_training` 仍偏实验态 | `hf_ptq.py` NVFP4 + **QAD**（`arXiv:2601.20088` Logit-KL 恢复）；注意 ModelOpt 默认跳过 Megatron `TEGroupedLinear` | Qwen3.8 阶段大版本导出首选 ModelOpt + QAD |

---

## 三、LoRA 合并与迭代更新机制（4 大误差机理与 4 方案决策矩阵）

### 3.1 为什么禁止直接把 LoRA 合并进 4-bit 权重再重压（4 大误差机理）

1. **E2M1 亚网格死区与二次量化漂移**：FP4 E2M1 仅有 7 个非零幅值（`0.5, 1, 1.5, 2, 3, 4, 6`），在 `2→3` 与 `4→6` 处相对步长高达 **50%**（半格宽约 12.5–25%）。典型 SFT/RL 更新 $\|\Delta W\|_F / \|W\|_F \approx 0.5\text{–}5\%$：RTNE 重压下 **70–90% 的增量被死区吞噬**，其余跨格过冲 100–500%；多阶段反复 merge→requant 会累加不可逆非相关漂移 $\sum \epsilon_t$。
2. **块缩放悬崖（连带震荡无辜邻居权重）**：
   - **MXFP4（`1×32 E8M0`）**：缩放因子只能 **$2\times$ 整数幂跳变**。哪怕单个元素仅因 LoRA 增加 `+1%` 越过 $6.0\cdot 2^e$，整块 scale 翻倍 $s \to 2^{e+1}$，同组 **31 个无辜邻居精度瞬间腰斩**（小权重归零或 2× 跳变）。
   - **NVFP4（`1×16 E4M3 + FP32 global`）**：单块步长更细（$1.125\times$）、波及 15 个邻居，**但**一旦任一子块刷新张量最大值 `amax`，`global_scale = amax / (6 × 448)` 随之偏移，会**扰动整个矩阵的所有块缩放**。
3. **512 专家路由 Logit 偏移与线性注意力递推放大**：即便 Router 保持 BF16 冻结，第 $\ell$ 层的重压残差 $\delta h_\ell$ 足以击穿 Top-10/512（1.95% 激活率）的极窄边界，跨 48–72 层级联放大为 **10–30%+ 专家选择翻转**；在 GDN/GDP 线性注意力（$S_t = \alpha_t S_{t-1} + k_t v_t^T$）128K–1M 长序列中，微小偏差会沿步长持续累积。
4. **相干低秩离群值截断与静态激活缩放失配**：低秩矩阵 $BA$ 跨通道相干叠加易产生新尖峰，在 $\pm 6s$ 处被硬截断；同时改变第 $\ell$ 层输出激活分布，使 ModelOpt 为第 $\ell+1$ 层预先校准的静态 `input_scale` 失效（破坏 W4A4/W8A8）。

### 3.2 四种合并 / 更新架构严谨对比

| 策略 ID（[`merge_policy.py`](../../training/quant_lora/merge_policy.py)） | 核心机制 | 精度 / 漂移特性 | RL 同步与生产推理 | 适用结论 |
| :--- | :--- | :--- | :--- | :--- |
| **`(a) zero_merge_adapter_only`** | **4-bit 基座永久不可变**。SFT LoRA 直接初始化 RL LoRA（`init_lora_adapter`）；vLLM 直接加载原封不动 4-bit 基座 + `--enable-lora`（RL 开 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`） | **0% 二次量化漂移**、**0 缩放悬崖**、训推基座网格严格一致、0 额外 Ref 显存 | Tier-1 热同步 **100–350 MB/步**；生产约 3–8% 解码开销；支持瞬间多 LoRA A/B 与秒级回滚 | **默认首选**：全部 RL、快速 SFT 迭代、Mistral 5 Nano 生产默认 |
| **`(b) selective_non_expert_merge`** | **仅把 Tier-1 LoRA 合并进 BF16（近无损）与 FP8/MXFP8（SNR >35 dB，精度为 FP4 的 16×）非专家层**（Attn、GDN/GDP、Shared Expert）；**绝不触碰 4-bit 路由专家**。若为静态 W8A8，用 512 样本 ~3 min 重校 `input_scale` | **近零漂移**（0 处 4-bit 缩放悬崖；85–97% 路由专家参数原封不动） | 不用于单步 RL 同步（Dense 分片 ~8–15 GB）；**生产 0% LoRA 推理开销**；可作为 CPT→SFT 的干净秩重置 | **Tier-1 生产零开销最佳路径**（双模型通用），以及 CPT→SFT 阶段重置 |
| **`(c) dequant_merge_requant_guarded`** | **Qwen3.8（有官方 BF16 母本）**：把 LoRA 合回**官方 BF16 母本**（绝非反量化后的 NVFP4！）→ ModelOpt NVFP4 PTQ + **QAD**（`arXiv:2601.20088`，用合并后 BF16 作教师做 Logit-KL 蒸馏，RL 后远稳于 CE-QAT）。**Mistral 5 Nano（无 BF16 母本）**：反量化 FP32 合并后必须重跑多小时 QAD（直接 RTNE 具破坏性；RHT 除非 vLLM 支持在线逆 Hadamard 否则不可用） | Qwen3.8：单次干净量化 + QAD（**< 0.3 pp** 损）；Mistral 5 Nano：成本与风险高 | 0% LoRA 推理开销；唯一支持将 **Tier-2 512 专家改动**固化的路线。**RL 循环内严禁使用** | **仅用于 Qwen3.8 修改了 Tier-2 专家的季度大版本发布**；**Mistral 5 Nano 避免使用** |
| **`(d) adapter_concat_svd`** | 摒弃在 4-bit 上灾难性的经典 ReLoRA；改为**冻结基座 + 适配器侧叠加**（CPT 冻结 LoRA + 可训 SFT/RL LoRA），仅在 FP32 侧执行**逐比特精确分块拼接**（$[A_1; A_2]$、$[s_1 B_1, s_2 B_2]$，$r_1+r_2 \le 64$）或 **$\ge 99\%$ Frobenius 能量截断 SVD** | **0% 4-bit 基座漂移**（拼接逐比特等价 $<10^{-5}$；SVD 误差严格有界可测） | 导出为**单个标准 LoRA safetensors**，直接由 vLLM `--max-lora-rank 64` 托管 | **保持 4-bit 基座不变的多阶段 `CPT → SFT → RL` 最佳方案** |

### 3.3 4×B300 分场景推荐决策矩阵

| 场景 | Model A：Mistral 5 Nano（仅官方 MXFP4） | Model B：量化 Qwen3.8-Flash-Next（NVFP4 + 官方 BF16 母本） |
| :--- | :--- | :--- |
| **SFT（快速迭代 / `no_think` / 审核指令）** | **`(a)` 零合并 Tier-1**（`--tier tier1_dense_safe`, `r=64`，NeMo AutoModel `FSDP2+EP=4` + Step-0 MXFP4 冻结断言） | **`(a)` 零合并 Tier-1**（`--tier tier1_dense_safe` / Megatron `shared_and_attn`, `r=32..64`，NVFP4 + `PLE_CPU_OFFLOAD=1` `EP=4`）；若 NeMo PLE 对齐待验证则用 BF16 `ms-swift` (`EP=4`, ~70 GiB/卡) |
| **RL Rollout 权重热同步（SAPO / GRPO / OPD）** | **严格 `(a)` 零合并 Tier-1**（100–350 MB/步，`VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`，2 Actor `EP=2` + 2 Rollout `2×TP1`，0 Ref 显存） | **严格 `(a)` 零合并 Tier-1**（100–350 MB/步，NVFP4 解锁 2 Actor `EP=2` ~40 GiB + 2 Rollout `2×TP1` ~85 GiB） |
| **多轮迭代 `CPT → SFT → RL`** | **`(d)` 适配器拼接/SVD**（`CPT r=32 + SFT/RL r=32 → 精确 r=64`）或 **`(b)` 仅合并 Tier-1 到 BF16/MXFP8 层**一次。**严禁折进 MXFP4 专家** | Tier-1 同左（`(d)` 或 `(b)`）；若涉及 **Tier-2（`--tier tier2_routed_experts`）重度 512 专家 CPT**：合并入**官方 BF16 母本** → **`(c)` ModelOpt NVFP4 + QAD** 一次，随后 SFT→RL 切回 `(a)` |
| **生产部署** | 默认 **`(a)`** 原生 MXFP4 + `--enable-lora`；极致吞吐用 **`(b)`** 仅合并 Tier-1 到 BF16/MXFP8 | 默认 **`(a)`** `NVFP4 + --enable-lora`（`DP4×TP1`）；大版本零开销用 **`(b)`**（Tier-1）或 **`(c)` BF16 母本合并 + ModelOpt NVFP4 + QAD**（Tier-2） |

### 3.4 合并 / 重压漂移回归硬门禁（Option `(b)` / `(c)` 必过）

在 256 条黄金探针集（长上下文 + 多图 + `no_think` + 稀有实体）上强制执行以下 5 项门槛（由 [`merge_policy.py`](../../training/quant_lora/merge_policy.py) 与 [`primitives.py`](../../training/quant_lora/primitives.py) 审计）：
1. **Logit 分布漂移**：$\text{KL}(P_{\text{LoRA}} \| P_{\text{merged}}) < 0.02\text{ nats}$；
2. **MoE 路由一致率**：Top-10 专家选择一致率 $\ge 97\%$；
3. **块缩放翻转率**：MXFP4 E8M0 / NVFP4 E4M3 scale-flip rate $< 1\%$；
4. **任务主指标波动**：离线评测准确率变化 $|\Delta \text{Acc}| < 0.3\text{ pp}$；
5. **思考泄漏**：`no_think` 模式 `[THINK]` / `[/THINK]` 泄漏次数严格为 `0`。

> **CLI 硬安全锁**：`training/quant_lora/merge_policy.py` 默认拒绝任何把 LoRA 合并进 4-bit（MXFP4/NVFP4）路由专家的操作，除非显式传入 `--allow-destructive-4bit-requant --with-qad` 且附带漂移验收。

---

## 四、Mistral 5 Nano RL 推进：SAPO + TIS + CHORD 与双模式设计

### 4.1 官方谱系与三重训推失配分析

- **官方后训练谱系**：Mistral 5 Nano 由 Mistral AI + NVIDIA 联合预训练（MXFP8 Muon + AdamW），后训练与推理/Agent RL 由 Mistral AI 独立完成，延续 **Magistral**（`arXiv:2506.10910`）技术路线——基于真实 Tekken 控制 token `[THINK]...[/THINK]` 的可验证奖励 GRPO 家族，并已验证纯文本推理 RL 可正向迁移至多模态 VLM 评测而不损伤视觉感知。
- **Mistral 5 Nano 的三重复合训推失配**：
  1. **MXFP4 Rollout vs 瞬态 BF16 Actor**：vLLM Blackwell MXFP4/FP8 融合核与 NeMo AutoModel 瞬态解包 BF16 核存在数值累加差 $\delta z$；
  2. **512 专家 Top-10 路由翻转**：边界约 2–8% token 因微小 logit 扰动切入不同专家，引发局部重要性比率 $r_{i,t}$ 尖峰；
  3. **72 子层 GDP 线性注意力分块 vs 递推漂移**：vLLM 逐 token 递推更新状态 $\mathbf{S}_t$（若开启 MTP 投机校验还会改写分块布局），而训练侧 `cuDNN` GDP 采用 chunk-parallel 并行扫描，浮点非结合性随长度累积。

### 4.2 为什么必须采用 SAPO + TIS + CHORD（且 RL Rollout 禁用 MTP）

- **SAPO 软门控**（Qwen Team，`arXiv:2511.20347`）：
  $$f_{i,t}(r) = \frac{4}{\tau_{i,t}}\sigma\!\big(\tau_{i,t}(r-1)\big), \qquad \frac{\partial f_{i,t}}{\partial r} = \operatorname{sech}^2\!\left(\frac{\tau_{i,t}}{2}(r-1)\right), \qquad \tau_{\text{pos}} = 1.0,\ \tau_{\text{neg}} = 1.05$$
  - 对比 **GRPO/DAPO 硬截断**：无硬悬崖，既不误杀近 on-policy 有效梯度，也不会放任路由翻转尖峰击穿 LoRA（保留 DAPO 正交数据过滤 `dynamic_sample` / `overlong_filter`）。
  - 对比 **序列级 GSPO**：MoE 路由翻转或 GDP 长尾漂移只需污染极少数 token 就会把序列几何均值 $s_i$ 推出截断带、**整条样本作废**；SAPO 仅对约 2–8% 失配 token 平滑降权（$4e^{-\tau|r-1|}$），保住其余 92–98% 序列梯度。设定 $\tau_{\text{neg}} > \tau_{\text{pos}}$（`1.05 > 1.0`）可抑制负向更新把概率质量散射到 Tekken 262k 词表。
- **TIS 截断重要性采样（补齐 `num_iterations=1` 盲区）**：
  - 当 `num_iterations=1` 时，若仅用 Actor 自身计算 $r_{i,t} = \pi_\theta^{\text{actor}} / \pi_{\theta_{\text{old}}}^{\text{actor}}$，首步恒为 `1.0`，对 vLLM↔Actor 的 MXFP4/GDP 漂移完全失明。
  - **强制修复**：收集 vLLM Rollout `logprobs=1`，计算 TIS 权重 $w_{i,t}^{\text{TIS}} = \min\!\big(\pi_{\theta_{\text{old}}}^{\text{actor}} / \pi_{\text{rollout}},\ C_{\text{tis}}\big)$（默认 `C_tis = 3.0`）并加序列离群掩码（$\max_t |\log \pi_{\text{actor}} - \log \pi_{\text{rollout}}| > 2.5$ 则剔除），每步记录 `mismatch_kl` 与 `mismatch_p99`，同时在 **RL Rollout 期间强制 `enable_mtp: false`**（生产上线再恢复 `ENABLE_MTP=1`）。
- **CHORD 动态 SFT 锚定**（`arXiv:2508.11408`）：$\mathcal{L} = (1-\mu)\mathcal{L}_{\text{SAPO}} + \mu \mathcal{L}_{\text{SFT}}^\phi$，其中 $\phi(p)=p(1-p)$、$\mu: 0.4 \to 0.05$；配合零显存 `disable_adapter()` 轻度 KL 锚（`kl_beta = 0.01`），同步稳住 `no_think` JSON 契约与 `effort_low` 推理深度。

### 4.3 双模式（`70% no_think / 30% effort_low`）与 `online_audit_v2` 兼容设计

1. **严格同组模式隔离**：单个 prompt 的全部 $G=8$ 条 Rollout 必须在同一模式采样（`no_think` 通过 `vllm_nothink_patch.py` 注入真实 Tekken `[THINK][/THINK]`；`effort_low` 使用 `reasoning_effort="low"`），严禁跨模式混算组内 Advantage。
2. **双模式 Loss 掩码与 SFT 逐行渲染**：`no_think` 中预填的 `[THINK][/THINK]` 设为 prompt mask (`-100`)，正文若出现任何 `[THINK]`/`[/THINK]`/`<think>` 触发 Tier 0 格式重罚；`effort_low` 全程计算 SAPO 梯度并结合 `online_audit_v2` 过程质量 `H` 防复读/自相矛盾。SFT 数据准备与 `nemochonk_4xb300_lora_sft.yaml` 必须按**逐行 `empty_thinking_block`** 渲染，严禁全局开启覆盖 20% `effort_low` 思考链。
3. **`online_audit_v2` + `RewardGuard` + `reward_preflight` 双标签适配**：
   - `training/post/{online_audit_reward.py,reward_plugins.py,caption_reward_plugins.py}` 同时解析 `<think>...</think>` 与 `[THINK]...[/THINK]`，并将 Mistral Tekken 控制符（`[INST]`、`[/INST]`、`[SYSTEM_PROMPT]`、`[/SYSTEM_PROMPT]`、`[TOOL_CALLS]`、`<s>`、`</s>`）纳入 `_CTRL_TOKEN_RE` 泄漏防护；
   - `training/post/reward_guard.py` 支持按模式分流（`online_audit_v2:no_think` 与 `online_audit_v2:effort_low`），避免短/长回复相互污染长度基线与零方差检测；
   - `training/post/reward_preflight.py` 支持 `--think-tag-style auto|qwen|mistral`；
   - `training/post/rl_recipes.py` 新增双模式配方 `mistral5_online_audit_v2_dual` 与 `mistral5_online_audit_v2_gentle_lady`。

### 4.4 4×B300 四阶段上线门禁（Gate 0 → Gate 3）

| 门禁 | 硬件 / 步数 | 必验项目与通过标准 |
| :--- | :--- | :--- |
| **Gate 0：离线 CPU 契约与单测** | 本地 CPU | 全部 `py_compile` / `bash -n` / `unittest` 全绿；真实业务审计 JSONL 通过 `python3 training/post/reward_preflight.py --dataset <audit.jsonl> --reward-funcs online_audit_v2 --think-tag-style mistral --strict` |
| **Gate 1：Logprob 对齐与热重载探针** | 4×B300，0 训练步 | GPU 0–1 起 NeMo AutoModel（`FSDP2+EP=2`，Step-0 MXFP4 冻结验证 PASS），GPU 2–3 起 vLLM（`ENABLE_MTP=0 ENABLE_LORA=1 ALLOW_RUNTIME_LORA_UPDATE=1`）。测 64 `no_think` + 64 `effort_low` 多模态样本：均值 `mismatch_kl < 0.03` nats、`/v1/load_lora_adapter` 热切 `< 1s` 且 0 CUDA 异常、零初始化 `B=0` 与基座 logits 差 `< 1e-3` |
| **Gate 2：50 步双模式冒烟与消融** | 4×B300，50 步 | `G=8`、`70/30` 混配、Tier-1 `r=64`、`lr=1e-5`、`kl_beta=0.01`、`CHORD mu: 0.4->0.05`：对照 `SAPO+TIS+CHORD` vs `CISPO+TIS`，确认 `mismatch_kl` 稳定、`no_think` 零泄漏率 $\ge 99\%$、`effort_low` CoT 长度与准确率不塌缩 |
| **Gate 3：全量 300–500 步 RL 与多 LoRA 生产发布** | 4×B300，全量 | 每 64 步存 `save_peft_only: true` 适配器；生产端原封不动启动 MXFP4 基座并恢复 `ENABLE_MTP=1 ENABLE_LORA=1 LORA_MODULES="sft=... rl=..."`，使用 `python3 tools/mistral5_eval_runner.py --dataset <eval.jsonl> --output-dir output/mistral5_eval --modes no_think,effort_low` 与 Qwen3.8-Flash-Next 同集回归 |

---

## 五、统一 CLI 入口与安全 Dry-Run 命令清单

所有训练脚本均严格遵循 `AGENTS.md` 铁律：**默认安全 Dry-Run**，显式传入 `--launch`（或推理脚本省略 `DRY_RUN=1`）才实际拉起任务。

```bash
# 1. 统一 4×B300 Quant-LoRA 拓扑/显存/合并策略预演（支持 mistral5_nano 与 qwen38_flash_next）
bash training/quant_lora/run_quant_lora.sh --model-family mistral5_nano --stage sft
bash training/quant_lora/run_quant_lora.sh --model-family mistral5_nano --stage rl_split
bash training/quant_lora/run_quant_lora.sh --model-family qwen38_flash_next --stage sft
bash training/quant_lora/run_quant_lora.sh --model-family qwen38_flash_next --stage rl_split

# 2. LoRA 合并 / 拼接策略离线门禁检查（默认 Dry-Run，硬拦截 4-bit 专家直接重压）
python3 training/quant_lora/merge_policy.py --help

# 3. Mistral 5 Nano 4×B300 双模式 SFT 与 SAPO+CHORD+TIS RL（默认 Dry-Run，加 --launch 执行）
bash training/mistral5_nano/launch_4xb300_lora_sft.sh
bash training/mistral5_nano/launch_4xb300_lora_rl.sh

# 4. Mistral 5 Nano 与 量化 Qwen3.8-Flash-Next 多 LoRA + RL 热更新 vLLM 推理（Dry-Run；RL Rollout 强制 ENABLE_MTP=0）
DRY_RUN=1 ENABLE_MTP=0 ENABLE_LORA=1 ENABLE_NOTHINK_PATCH=1 ALLOW_RUNTIME_LORA_UPDATE=1 \
  bash inference/serve_mistral5_nano.sh
DRY_RUN=1 ENABLE_LORA=1 ALLOW_RUNTIME_LORA_UPDATE=1 VLLM_STRICT_QUANT_SCHEME=1 \
  bash inference/serve_qwen38_quant_lora.sh
```

---

## 六、关键参考

- **SAPO**：Qwen Team, *Soft Adaptive Policy Optimization*, `arXiv:2511.20347`（非对称软门控 $\tau_{\text{pos}}=1.0, \tau_{\text{neg}}=1.05$）。
- **CHORD**：*On-Policy RL Meets Off-Policy Experts: Harmonizing SFT and RL via Dynamic Weighting*, `arXiv:2508.11408`（$\mu$ 衰减 + $\phi(p)=p(1-p)$）。
- **Magistral & Mistral 5 Nano**：Mistral AI, *Magistral*, `arXiv:2506.10910`；`mistralai/NemoChonk-Nano-95B-A7B-Preview`。
- **NVFP4 / QAD / NeMo**：NVIDIA *NVFP4 Pretraining*, `arXiv:2509.25149`；*Quantization-Aware Distillation (QAD)*, `arXiv:2601.20088`；`NVIDIA-NeMo/Automodel`、`NVIDIA-NeMo/RL`、`NVIDIA/ModelOpt`。
