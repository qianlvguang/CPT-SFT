# Qwen4-35B-A3B 模型结构与 B300 训练要点

## 1. 核心架构参数
- **总层数**：40 层，按 `10 × (3 × Gated DeltaNet + 1 × Qwen Sparse Attention [QSA])` 交替排布（30 层线性注意力 + 10 层稀疏全注意力）。
- **隐藏维度 & 注意力头**：`hidden_size = 2048`，`num_kv_heads = 2`（因此 Tensor Parallel 只允许 `TP=1` 或 `TP=2`，**严禁 `TP=4` 或 `TP=8`**）。
- **MoE 专家配置**：每层 `256` 个路由专家（Top-8 激活）+ `1` 个常驻共享专家（`shared_expert`），单 token 激活约 `3B–3.8B` 参数。
- **Hyper-Connections**：`4` 路并行残差流（`hc_lowrank = 256`）。
- **辅助大表**：Layer 2 挂载约 `20.5B` N-gram PLE（`ngram_embedding`，BF16 约 `38 GiB`）及约 `2B` MTP 投机解码头，整模 BF16 磁盘占用约 `110 GiB`。

## 2. 4×B300 / 8×B300 并行与 PLE 策略
- **4×B300**：`TP=1, EP=4, PP=1, SP=false`（每卡 64 专家），建议 `PLE_CPU_OFFLOAD=1` 为激活值留足余量。
- **8×B300**：`TP=1, EP=8, PP=1, SP=false`（每卡 32 专家），`38 GiB` PLE 可常驻 GPU（`PLE_CPU_OFFLOAD=0`）以消除 Host→GPU 传输开销，也可通过 `--ple-cpu-offload 1` 显式卸载。
