# 训练框架入口说明

- **Stage 1 CPT（知识注入）**：[`cpt/run_cpt.sh`](cpt/run_cpt.sh) → [`cpt/launcher.py`](cpt/launcher.py)（`megatron pt --tuner_type lora`）
- **Stage 2 Post-Training（SFT ⇄ RL）**：[`post/run_post.sh`](post/run_post.sh) → [`post/launcher.py`](post/launcher.py)（支持 `--recipe sft_coldstart | ip_fp_suppress | ip_caption_full | ood_rule_audit` 或 `--route sft | rl_gspo | rl_chord`）
- **Stage 2 配套工具**：[`post/reward_preflight.py`](post/reward_preflight.py)（发射前景观门禁）、[`post/filter_rl_boundary.py`](post/filter_rl_boundary.py)（Pass@K 边界筛选）、[`post/eval_caption_rl.py`](post/eval_caption_rl.py)（Pareto 选档评估）
- **模型拓扑与 LoRA 预设单一真源**：[`common/profiles.py`](common/profiles.py)
- **Mistral 5 Nano 4×B300 冻结基模 LoRA（`NeMo AutoModel`）**：[`mistral5_nano/launch_4xb300_lora_sft.sh`](mistral5_nano/launch_4xb300_lora_sft.sh)（默认安全 Dry-Run，`--launch` 实际执行）、[`mistral5_nano/prepare_nothink_sft_data.py`](mistral5_nano/prepare_nothink_sft_data.py)、[`mistral5_nano/frozen_mxfp4_lora.py`](mistral5_nano/frozen_mxfp4_lora.py)、[`mistral5_nano/nemochonk_4xb300_lora_sft.yaml`](mistral5_nano/nemochonk_4xb300_lora_sft.yaml)、[`mistral5_nano/nemochonk_4xb300_lora_rl.yaml`](mistral5_nano/nemochonk_4xb300_lora_rl.yaml)；完整方案见 [`../docs/model_guide/mistral5_nano_4xb300_lora.md`](../docs/model_guide/mistral5_nano_4xb300_lora.md)
