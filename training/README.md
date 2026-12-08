# 训练框架入口说明

- **Stage 1 CPT（知识注入）**：[`cpt/run_cpt.sh`](cpt/run_cpt.sh) → [`cpt/launcher.py`](cpt/launcher.py)（`megatron pt --tuner_type lora`）
- **Stage 2 Post-Training（SFT ⇄ RL）**：[`post/run_post.sh`](post/run_post.sh) → [`post/launcher.py`](post/launcher.py)（支持 `--route sft | rl_gspo | rl_chord`）
- **模型拓扑与 LoRA 预设单一真源**：[`common/profiles.py`](common/profiles.py)
