# 训练框架入口说明

- **Stage 1 CPT（知识注入）**：[`cpt/run_cpt.sh`](cpt/run_cpt.sh) → [`cpt/launcher.py`](cpt/launcher.py)（`megatron pt --tuner_type lora`）
- **Stage 2 Post-Training（SFT ⇄ RL）**：[`post/run_post.sh`](post/run_post.sh) → [`post/launcher.py`](post/launcher.py)（支持 `--recipe sft_coldstart | ip_fp_suppress | ip_caption_full | ood_rule_audit` 或 `--route sft | rl_gspo | rl_chord`）
- **Stage 2 配套工具**：[`post/reward_preflight.py`](post/reward_preflight.py)（发射前景观门禁）、[`post/filter_rl_boundary.py`](post/filter_rl_boundary.py)（Pass@K 边界筛选）、[`post/eval_caption_rl.py`](post/eval_caption_rl.py)（Pareto 选档评估）
- **模型拓扑与 LoRA 预设单一真源**：[`common/profiles.py`](common/profiles.py)
