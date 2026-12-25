# 训练框架入口说明

完整四阶段主线（Stage 1 四源 Caption CPT → Stage 2 同分布 SFT → Stage 3 通用回调 [SFT / 可选 RL] → Stage 4 下游 OPD 蒸馏）见 [`../docs/four_stage_pipeline_guide.md`](../docs/four_stage_pipeline_guide.md)。

- **Stage 1 CPT（四源 Caption，本仓核心）**：[`cpt/run_cpt.sh`](cpt/run_cpt.sh) → [`cpt/launcher.py`](cpt/launcher.py)（`megatron pt --tuner_type lora`）
- **Stage 2 / Stage 3 Post-Training（SFT ⇄ RL）**：[`post/run_post.sh`](post/run_post.sh) → [`post/launcher.py`](post/launcher.py)（支持新增 `--recipe sft_audit_indist | sft_general_callback | rl_general_callback`，并完整保留 `sft_coldstart | online_audit_v2 | online_audit_v2_gentle_lady | ip_fp_suppress | ip_caption_full | ood_rule_audit` 与 `--route sft | rl_sapo | rl_gspo | rl_chord`）
- **RL 配套工具（Stage 3 可选 SFT→RL 扩展 & 既有专项 RL）**：[`post/reward_preflight.py`](post/reward_preflight.py)（发射前景观门禁）、[`post/filter_rl_boundary.py`](post/filter_rl_boundary.py)（Pass@K 边界筛选）、[`post/eval_caption_rl.py`](post/eval_caption_rl.py)（Pareto 选档评估）
- **模型拓扑与 LoRA 预设单一真源**：[`common/profiles.py`](common/profiles.py)
- **Mistral 5 Nano 4×B300 冻结基模 LoRA（`NeMo AutoModel`）**：[`mistral5_nano/launch_4xb300_lora_sft.sh`](mistral5_nano/launch_4xb300_lora_sft.sh)（默认安全 Dry-Run，`--launch` 实际执行）、[`mistral5_nano/prepare_nothink_sft_data.py`](mistral5_nano/prepare_nothink_sft_data.py)、[`mistral5_nano/frozen_mxfp4_lora.py`](mistral5_nano/frozen_mxfp4_lora.py)、[`mistral5_nano/nemochonk_4xb300_lora_sft.yaml`](mistral5_nano/nemochonk_4xb300_lora_sft.yaml)、[`mistral5_nano/nemochonk_4xb300_lora_rl.yaml`](mistral5_nano/nemochonk_4xb300_lora_rl.yaml)；完整方案见 [`../docs/model_guide/mistral5_nano_4xb300_lora.md`](../docs/model_guide/mistral5_nano_4xb300_lora.md)
