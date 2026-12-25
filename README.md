# CPT-SFT：纯 `ms-swift + Megatron` 知识注入 CPT 与 SFT/RL 训练框架

[CPT 启动器](training/cpt/launcher.py)的图像 token 上限按 `--image-max-token-num`、`IMAGE_MAX_TOKEN_NUM`、默认值 16384 的顺序解析，必须为正整数。[Caption 评估](training/post/eval_caption_rl.py)要求预测和标注的样本 ID 一一对应。训练器不依赖相邻的 IP 数据仓。

本仓库为面向 **4×B300 / 8×B300（`sm_103`）** 的纯训练框架与目标数据格式契约，**不绑定任何上游数据来源或构建流水线**。

## 支持模型
1. **`qwen35_27b`（Qwen3.5-27B Dense）**：64 层（48 GDN + 16 FullAttn），`num_kv_heads=4`
2. **`qwen4_35b_a3b`（Qwen4-35B-A3B MoE + 20.5B PLE）**：40 层（30 GDN + 10 QSA），256 专家 Top-8 + 共享专家，`num_kv_heads=2`
3. **`qwen38_flash_next`（Qwen3.8-Flash-Next MoE + 51B PLE）**：48 层（36 GDN + 12 QSA），512 专家 Top-10 + 共享专家，`num_kv_heads=2`
4. **`mistral5_nano`（Mistral 5 Nano / NemoChonk-Nano-95B-A7B）**：95.2B 总参 / 6.7B 激活，72 子层 GDP 线性注意力 + 512 专家 Top-10 + 共享专家（原生 MXFP4/MXFP8/BF16）；采用 **4×B300 冻结基模 LoRA（`NeMo AutoModel` + `NeMo-RL` SAPO/CHORD/TIS + `vLLM --enable-lora`）**，详见 [`docs/model_guide/mistral5_nano_4xb300_lora.md`](docs/model_guide/mistral5_nano_4xb300_lora.md) 与 **4×B300 双模型统一 Quant-LoRA + SAPO + Merge/Update 方案** [`docs/model_guide/quant_lora_4xb300_unified.md`](docs/model_guide/quant_lora_4xb300_unified.md)

## 四阶段训练主线（`Qwen3.8-Flash-Next`）
完整蓝图与各阶段职责边界见 [`docs/four_stage_pipeline_guide.md`](docs/four_stage_pipeline_guide.md)。本仓库重点维护 **Stage 1（CPT）** 与 **Stage 3（通用回调：SFT 主线 + 可选 SFT→RL 扩展）**，同时提供 Stage 2 契约/预设并完整保留全部 GRPO/SAPO/CHORD RL 路线；Stage 4（专项 OPD 蒸馏）由下游外部环节承接。

- **Stage 1 — 四源 Caption CPT（`training/cpt/run_cpt.sh`，本仓核心）**：原图 / 生图 / 商品正负例 / 通用四通道 `megatron pt` + 分模型 LoRA 挂载预设，支持 `--expected-channels`、`adam` / `dist_muon`、WSD 调度、PLE 卸载/门控微调及 Router 护栏。目标格式见 [`schema/cpt_data_format.md`](schema/cpt_data_format.md)。
- **Stage 2 — 全域审核模版同分布 SFT（契约与预设支持）**：线上商品图/实拍图（多图 + 单图）+ 全域真实审核模版（`--recipe sft_audit_indist`、`--lora-preset post_sft_multimodal`、`prompt_audit_mode=multimodal`）。
- **Stage 3 — 通用能力 / 智力回调（`training/post/run_post.sh`，本仓核心）**：主力走 `--recipe sft_general_callback`（低 LR + 密存盘 + 分通道监控，`--lora-preset post_callback`）；同时保留 `--recipe rl_general_callback` 与既有 RL 预设（`online_audit_v2` / `online_audit_v2_gentle_lady` / `ip_fp_suppress` / `ip_caption_full` / `ood_rule_audit`），支持将可验证子集由 SFT 迁入 `SAPO-DAPO / GSPO-DAPO + CHORD`。详见 [`docs/post_training_alignment_guide.md`](docs/post_training_alignment_guide.md) 与 [`docs/sft_to_rl_guide.md`](docs/sft_to_rl_guide.md)。
- **Stage 4 — 专项 OPD 蒸馏（下游外部环节）**：面向未参与 Stage 2 联合训练或指标不达标模版，承接 Stage 3 合并权重与回归基线（本仓不维护本地 OPD 代码）。

## 快速验证（离线 Dry-Run）
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 training/cpt/validate_dataset.py --dataset schema/examples/cpt_text_example.jsonl schema/examples/cpt_multimodal_example.jsonl
python3 training/post/validate_post_dataset.py --mode sft --dataset schema/examples/sft_audit_example.jsonl
bash training/cpt/run_cpt.sh --model-family qwen4_35b_a3b --gpus 8 --model Qwen/Qwen4-35B-A3B --dataset schema/examples/cpt_multimodal_example.jsonl --train-iters 100
bash training/post/run_post.sh --route rl_chord --model-family qwen35_27b --gpus 8 --model Qwen/Qwen3.5-27B --sft-dataset schema/examples/sft_audit_example.jsonl
# Mistral 5 Nano 与 量化 Qwen3.8-Flash-Next（4×B300 统一 Quant-LoRA / SAPO RL / 多 LoRA vLLM 推理）
bash training/quant_lora/run_quant_lora.sh --model-family mistral5_nano --stage rl_split
bash training/mistral5_nano/launch_4xb300_lora_sft.sh
bash training/mistral5_nano/launch_4xb300_lora_rl.sh
DRY_RUN=1 ENABLE_LORA=1 bash inference/serve_mistral5_nano.sh
DRY_RUN=1 ENABLE_LORA=1 bash inference/serve_qwen38_quant_lora.sh
```
