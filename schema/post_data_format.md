# 后训练目标数据格式规范（Stage 2：`SFT` ⇄ `RL [GSPO / CHORD]`）

本框架支持对**同一份原始 SFT 数据**一键切换三条后训练路线：
- `--route sft`：`megatron sft`（传统监督微调）
- `--route rl_gspo`：自动将 SFT 数据 RL 化后运行 `megatron rlhf --rlhf_type grpo --importance_sampling_level sequence`（GSPO）
- `--route rl_chord`：GSPO + `--chord_sft_dataset`（直接复用同一份原始 SFT 数据做动态权重融合，解决纯 CPT 后的冷启动格式问题）

---

## 1. 标准 SFT 输入格式（`.jsonl`）

| 字段 | 必选 | 类型 | 说明 |
|---|---|---|---|
| `messages` | **是** | `list[dict]` | 至少 2 轮，必须以 `{"role": "assistant", "content": "..."}` 结尾，且前文至少包含 1 条 `user` 消息（可含 `system`）。 |
| `images` | 否 | `list[str]` | 光栅图片路径列表（禁止 `.svg`）。前文（非末轮 `assistant`）中 `<image>` 占位符总数必须等于 `len(images)`；末轮 `assistant` 禁止包含 `<image>`。 |
| `meta` | 否 | `dict` | 供商品审核奖励函数等 RL 插件读取的结构化元信息（见第 3 节）。 |
| `sample_id` / `id` | 否 | `str` | 样本唯一标识。 |
| `group_id` | 否 | `str` | 实体/商品分组键，用于防泄漏校验。 |
| `channel` | 否 | `str` | 通道标签。 |

---

## 2. RL 化输出格式（由 `training/post/sft_to_rl.py` 自动生成）

`sft_to_rl.py` 将标准 SFT 行无损转换为 `megatron rlhf` 消费格式：
- `messages`：剥离末轮 `assistant` 后的完整前缀对话（以 `user` 结尾）；
- `solution`：原末轮 `assistant` 的文本内容，作为奖励函数的参考答案（Reference）；
- 透传 `images`、`meta`、`sample_id`、`group_id`、`channel`。

---

## 3. 商品审核任务推荐输出格式与 `meta` 字段

`commodity_audit` 奖励插件同时兼容 **JSON** 与 **中文/英文标签化文本**，推荐结构如下：

```text
<think>
1. 商品与载体观察：...
2. 图文特征提取：...
3. 规则与豁免边界核对（区分兼容配件文本先验与真实视觉侵权）：...
4. 结论综合：...
</think>
{"verdict": "risk", "entities": ["BrandA"], "rules": ["R1"], "bboxes": [[120, 240, 480, 620]], "evidence_source": "image", "reason": "商品正面印有 BrandA 标志性图案，无授权标识。"}
```

### `meta` 可选增强字段（用于防先验过强与防钻漏洞）
- `verdict`：标准判定极性（`risk` / `safe` / `abstain`，若缺省则自动从 `solution` 解析）
- `entity_aliases`：`dict[str, list[str]]` 或 `list[list[str]]`，实体别名同义表
- `allowed_rules`：`list[str]`，允许引用的合法规则编号集合（防模型编造规则号）
- `require_json`：`bool`，是否强制要求输出合法 JSON
- `thinking_mode`：`"on"` | `"off"` | `"auto"`
- `difficulty`：`"easy"` | `"medium"` | `"hard"`（驱动难度自适应 Thinking 长度高原区间）
- `visual_present`：`bool`，图像中是否真实存在目标实体/侵权视觉证据
- `image_text_conflict`：`bool`，是否为图文冲突/强文本先验陷阱样本
- `hard_negative`：`bool` / `conflict_type`：`str`
