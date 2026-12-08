# 知识注入 CPT 的分模型 LoRA 挂载与 B300 并行策略

## 1. 三款模型在 4×B300 / 8×B300 下的拓扑与显存逻辑

| 模型 | 4×B300 默认拓扑 | 8×B300 默认拓扑 | 关键约束 |
|---|---|---|---|
| **`qwen35_27b`** (Dense 64L) | `TP=2, PP=1, DP=2, SP=true` | `TP=2, PP=1, DP=4, SP=true` | `num_kv_heads=4` → **禁止 TP=8**；不发射 MoE 参数 |
| **`qwen4_35b_a3b`** (MoE 256E + 20.5B PLE) | `TP=1, EP=4, PP=1, SP=false, PLE_CPU_OFFLOAD=1` | `TP=1, EP=8, PP=1, SP=false, PLE_CPU_OFFLOAD=0` | `num_kv_heads=2` → **禁止 TP=4/8**；`TP=1` 必关 `SP` |
| **`qwen38_flash_next`** (MoE 512E + 51B PLE) | `TP=1, EP=4, PP=1, SP=false, PLE_CPU_OFFLOAD=1` | `TP=2, EP=4, PP=2, first_pp=12, SP=true, PLE_CPU_OFFLOAD=1` | 51B PLE 4 卡必卸载；8 卡默认 `share1` |

## 2. 知识注入 LoRA 预设与 Router / PLE / Muon 策略

- **默认冻结 Router（`knowledge_default`）**：保护 256 / 512 专家的预训练路由先验，仅在出现大域生僻专有词召回瓶颈时切至 `with_router_rebalance`（`all-linear all-router` + 降 LR + `moe_router_aux_loss_coef=0.01`）。
- **密集旁路高速注入（`shared_and_attn`）**：仅挂 `shared_expert` + `GDN/QSA` + `Aligner`，零稀疏专家漂移，适合 `4×B300` 高吞吐实验。
- **PLE 处理**：20.5B/51B N-gram 查表本体保持冻结；可选 `--tune-ple-gate` 放开 Layer 2 PLE 投影与门控层（`--modules_to_save`）以解决同词异义冲突。
- **优化器切换（`--optimizer adam | dist_muon`）**：在 LoRA 低秩流形上启用 `dist_muon` 可避免全参更新导致的 Optimizer Mismatch；框架会在 `dist_muon` 下自动省略 `--vit_lr` 与 `--aligner_lr` 以规避 `ms-swift` 参数组冲突。
