# CPT-SFT：纯 `ms-swift + Megatron` 知识注入 CPT 与 SFT/RL 训练框架

本仓库为面向 **4×B300 / 8×B300（`sm_103`）** 的纯训练框架与目标数据格式契约，**不绑定任何上游数据来源或构建流水线**。

## 支持模型
1. **`qwen35_27b`（Qwen3.5-27B Dense）**：64 层（48 GDN + 16 FullAttn），`num_kv_heads=4`
2. **`qwen4_35b_a3b`（Qwen4-35B-A3B MoE + 20.5B PLE）**：40 层（30 GDN + 10 QSA），256 专家 Top-8 + 共享专家，`num_kv_heads=2`
3. **`qwen38_flash_next`（Qwen3.8-Flash-Next MoE + 51B PLE）**：48 层（36 GDN + 12 QSA），512 专家 Top-10 + 共享专家，`num_kv_heads=2`

## 两阶段训练架构
- **Stage 1 — 知识注入 CPT（`training/cpt/run_cpt.sh`）**：基于 `megatron pt` + 分模型 LoRA 挂载预设，支持 `adam` / `dist_muon`、WSD 调度、PLE 卸载/门控微调及 Router 护栏。目标格式见 [`schema/cpt_data_format.md`](schema/cpt_data_format.md)。
- **Stage 2 — 可切换后训练 `SFT ⇄ RL`（`training/post/run_post.sh`）**：对同一份原始 SFT 数据一键切换：
  - `--route sft`：`megatron sft` + LoRA
  - `--route rl_gspo`：自动将 SFT 数据 RL 化（`sft_to_rl.py`）并运行 `megatron rlhf --rlhf_type grpo --importance_sampling_level sequence`（GSPO）
  - `--route rl_chord`：GSPO + `--chord_sft_dataset` 动态融合，解决纯 CPT 后冷启动格式问题；内置 6 维反钻漏洞商品审核奖励插件 [`training/post/reward_plugins.py`](training/post/reward_plugins.py)

## 快速验证（离线 Dry-Run）
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 training/cpt/validate_dataset.py --dataset schema/examples/cpt_text_example.jsonl schema/examples/cpt_multimodal_example.jsonl
python3 training/post/validate_post_dataset.py --mode sft --dataset schema/examples/sft_audit_example.jsonl
bash training/cpt/run_cpt.sh --model-family qwen4_35b_a3b --gpus 8 --model Qwen/Qwen4-35B-A3B --dataset schema/examples/cpt_multimodal_example.jsonl --train-iters 100
bash training/post/run_post.sh --route rl_chord --model-family qwen35_27b --gpus 8 --model Qwen/Qwen3.5-27B --sft-dataset schema/examples/sft_audit_example.jsonl
```
