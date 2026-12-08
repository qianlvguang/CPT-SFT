# AGENTS.md — CPT-SFT 编码代理工作约定

本仓库仅负责 **`ms-swift + Megatron` 知识注入 CPT 与 SFT/RL（GSPO / CHORD）LoRA 训练框架**以及**目标数据格式契约**，不耦合任何上游数据源或数据生成脚本。

## 核心工程铁律
1. **零硬编码本机路径**：Python 使用 `Path(__file__).resolve()...`，Shell 使用 `SCRIPT_DIR` 与环境变量/CLI 参数覆盖。
2. **默认安全 Dry-Run**：`run_cpt.sh` 与 `run_post.sh` 默认只校验并打印完整启动命令，显式传入 `--launch` 才实际执行。
3. **单一真源**：三款模型的 B300 并行拓扑与 LoRA 挂载预设统一维护在 [`training/common/profiles.py`](training/common/profiles.py)，禁止在多处重复硬编码。
4. **提交前必跑验证**：
```bash
python3 -m py_compile training/common/*.py training/cpt/*.py training/post/*.py tools/*.py tests/*.py
bash -n training/lib/_core.sh training/lib/hw_b300.sh training/cpt/run_cpt.sh training/post/run_post.sh
python3 -m unittest discover -s tests -p "test_*.py" -v
```
