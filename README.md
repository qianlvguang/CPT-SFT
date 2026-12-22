# CPT-SFT：纯 `ms-swift + Megatron` 知识注入 CPT 与 SFT/RL 训练框架

[CPT 启动器](training/cpt/launcher.py)的图像 token 上限按 `--image-max-token-num`、`IMAGE_MAX_TOKEN_NUM`、默认值 16384 的顺序解析，必须为正整数。[Caption 评估](training/post/eval_caption_rl.py)要求预测和标注的样本 ID 一一对应。训练器不依赖相邻的 IP 数据仓。

本仓库为面向 **4×B300 / 8×B300（`sm_103`）** 的纯训练框架与目标数据格式契约，**不绑定任何上游数据来源或构建流水线**。

## 支持模型
1. **`qwen35_27b`（Qwen3.5-27B Dense）**：64 层（48 GDN + 16 FullAttn），`num_kv_heads=4`
2. **`qwen4_35b_a3b`（Qwen4-35B-A3B MoE + 20.5B PLE）**：40 层（30 GDN + 10 QSA），256 专家 Top-8 + 共享专家，`num_kv_heads=2`
3. **`qwen38_flash_next`（Qwen3.8-Flash-Next MoE + 51B PLE）**：48 层（36 GDN + 12 QSA），512 专家 Top-10 + 共享专家，`num_kv_heads=2`
4. **`mistral5_nano`（Mistral 5 Nano / NemoChonk-Nano-95B-A7B）**：95.2B 总参 / 6.7B 激活，72 子层 GDP 线性注意力 + 512 专家 Top-10 + 共享专家（原生 MXFP4/MXFP8/BF16）；采用 **4×B300 冻结基模 LoRA（`NeMo AutoModel` + `vLLM --enable-lora`）**，详见 [`docs/model_guide/mistral5_nano_4xb300_lora.md`](docs/model_guide/mistral5_nano_4xb300_lora.md)

## 两阶段训练架构
- **Stage 1 — 知识注入 CPT（`training/cpt/run_cpt.sh`）**：基于 `megatron pt` + 分模型 LoRA 挂载预设，支持 `adam` / `dist_muon`、WSD 调度、PLE 卸载/门控微调及 Router 护栏。目标格式见 [`schema/cpt_data_format.md`](schema/cpt_data_format.md)。
- **Stage 2 — 可切换后训练 `SFT ⇄ RL`（`training/post/run_post.sh`）**：内置 `--recipe` 场景预设（`sft_coldstart` / `ip_fp_suppress` / `ip_caption_full` / `ood_rule_audit`），支持 `GSPO-DAPO + CHORD`、离线景观门禁（`reward_preflight.py`）、Pass@K 边界筛选（`filter_rl_boundary.py`）、运行时崩塌熔断（`reward_guard.py`）与 Pareto 选档评估（`eval_caption_rl.py`）。详见 [`docs/sft_to_rl_guide.md`](docs/sft_to_rl_guide.md)。

## 快速验证（离线 Dry-Run）
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 training/cpt/validate_dataset.py --dataset schema/examples/cpt_text_example.jsonl schema/examples/cpt_multimodal_example.jsonl
python3 training/post/validate_post_dataset.py --mode sft --dataset schema/examples/sft_audit_example.jsonl
bash training/cpt/run_cpt.sh --model-family qwen4_35b_a3b --gpus 8 --model Qwen/Qwen4-35B-A3B --dataset schema/examples/cpt_multimodal_example.jsonl --train-iters 100
bash training/post/run_post.sh --route rl_chord --model-family qwen35_27b --gpus 8 --model Qwen/Qwen3.5-27B --sft-dataset schema/examples/sft_audit_example.jsonl
# Mistral 5 Nano（4×B300 冻结基模 LoRA / 多 LoRA vLLM 推理）
DRY_RUN=1 ENABLE_LORA=1 bash inference/serve_mistral5_nano.sh
bash training/mistral5_nano/launch_4xb300_lora_sft.sh
```
