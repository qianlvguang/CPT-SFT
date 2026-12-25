# 后训练目标数据格式规范（Stage 2 / Stage 3：`SFT` ⇄ `RL [GSPO / CHORD]`）

本框架适用于四阶段训练主线（见 [`docs/four_stage_pipeline_guide.md`](../docs/four_stage_pipeline_guide.md)）中的 **Stage 2（全域审核模版同分布多图/单图 SFT）** 与 **Stage 3（通用回调 SFT 及可选 SFT→RL 扩展）**，支持对**同一份原始 SFT 数据**一键切换三条后训练路线：
- `--route sft`：`megatron sft`（传统监督微调，支持 `--enable-channel-loss` 分通道监控）
- `--route rl_sapo`：自动将 SFT 数据 RL 化后运行 `megatron rlhf --rlhf_type grpo --loss_type sapo --tau_pos 1 --tau_neg 1.05 --importance_sampling_level token`（Qwen 推荐的软门控 SAPO）
- `--route rl_gspo`：自动将 SFT 数据 RL 化后运行 `megatron rlhf --rlhf_type grpo --importance_sampling_level sequence`（GSPO）
- `--route rl_chord`：叠加 `--chord_sft_dataset` 动态 SFT 锚定；主力 RL 配方（`online_audit_v2`、`online_audit_v2_gentle_lady`、`ood_rule_audit`、`ip_fp_suppress`、`ip_caption_full`）默认采用 **`CHORD + SAPO-DAPO`**（亦可通过 `--rl-algo gspo_dapo` 一键切回）

---

## 1. 标准 SFT 输入格式（`.jsonl`）

| 字段 | 必选 | 类型 | 说明 |
|---|---|---|---|
| `messages` | **是** | `list[dict]` | 至少 2 轮，必须以 `{"role": "assistant", "content": "..."}` 结尾，且前文至少包含 1 条 `user` 消息（可含 `system`）。 |
| `images` | 否 | `list[str]` | 光栅图片路径列表（禁止 `.svg`）。前文（非末轮 `assistant`）中 `<image>` 占位符总数必须等于 `len(images)`；末轮 `assistant` 禁止包含 `<image>`。 |
| `meta` | 否 | `dict` | 供商品审核奖励函数等 RL 插件读取的结构化元信息（见第 3 节）。 |
| `sample_id` / `id` | 否 | `str` | 样本唯一标识。 |
| `group_id` | 否 | `str` | 实体/商品分组键，用于防泄漏校验。 |
| `channel` | 否 | `str` | 通道标签（Stage 3 回调推荐：`stage2_replay`、`general_text`、`general_mm`；搭配 `--enable_channel_loss true` 分路监控回放与通用 loss）。 |

### Stage 2 多图/单图校验提示
- 全域审核模版会复用相同 `user` prompt 文本，调用 `validate_post_dataset.py` 时请传 `--prompt-audit-mode multimodal`（按 `prompt + images + group_id` 联合哈希审计泄漏），并配合 `--max-length 16384` 检查单图/多图占比与潜在截断。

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

---

## 4. 线上 QA-Caption RL 任务格式与 `meta` 字段（`ip_caption_rl`）

`ip_caption_rl` 奖励插件同时兼容 **JSON** 与 **中文/英文标签化文本**（见 [`schema/examples/sft_ip_caption_example.jsonl`](examples/sft_ip_caption_example.jsonl)），推荐结构如下：

```text
<think>
1. 主体与画风：...
2. 细粒度特征（发饰/瞳色/服饰结构/纹样）：...
3. 核对与排除（对比易混淆 IP 排他特征）：...
4. 结论：...
</think>
{"has_ip": true, "entities": ["艾米莉亚", "Re:Zero"], "caption": "二次元插画风格的银白长发精灵耳少女，左鬓角佩戴绿色花朵与白色发饰，紫眸，身着紫白配色蕾丝礼服与紫色菱形胸针。"}
```

标签化纯文本同样支持（例如 `有无IP: 无明显IP\nIP实体: 无\n细粒度描述: ...`），解析器会先剥离否定短语再判别极性，避免 `"不包含已知IP"` 被误判为正例。**注意**：当 `meta.require_json=true` 时，末轮 `assistant` / `solution` 在 `</think>` 之后必须包含合法 JSON 对象；纯文本 caption 金标无法通过 `ip_caption_rl` 契约校验，会被 `validate_post_dataset.py` 与 `reward_preflight.py` 拒绝。

### `meta` 可选增强字段（用于防二创误召回与防 Caption 编造）
- `has_ip` / `verdict`：`bool` 或 `"has_ip"` / `"no_ip"` / `"uncertain"`
- `entities`：`list[str]`，标准 IP/角色实体列表
- `entity_aliases`：`dict[str, list[str]]` 或 `list[list[str]]`，实体别名同义表
- `confusable_entities`：`list[str]`，高相似度易混淆 IP/角色（命中误召回或无 IP 时在 caption 中肯定提及触发重罚）
- `key_visual_cues`：`list[str]`，必须核对到的排他性细粒度视觉线索
- `forbidden_cues`：`list[str]`，图中不存在的禁止幻觉线索（若在 caption 中肯定出现触发 `-0.25` 惩罚）
- `fanart_trap` / `hard_negative`：`bool`，是否为同人/二创/OC 强先验陷阱样本
- `thinking_style`：`"auto"` | `"neutral"` | `"sharp_critical"` | `"gentle_lady"`
  - `sharp_critical`：鼓励 `<think>` 内部使用尖锐、刻薄、不留情面但有具体视觉证据支撑的批判推理，严惩情绪词泄漏到最终 JSON/Caption 输出；
  - `gentle_lady`（温婉的大小姐，别名 `wenwan_lady` / `温婉大小姐` / `大小姐`）：通过三支柱多样性（`observation` 静心端详、`grace` 雅致有礼且果决、`cadence` 舒缓承转收束）奖励端庄从容、证据扎实的表述，同时拦截六类 OOC（粗鄙、刻薄毒舌、傲娇大小姐腔、甜腻撒娇、客服/宫斗戏腔、感叹号/全大写咆哮）与关键词堆砌/空洞客套。默认权重 `STYLE_WEIGHT=0.04`，仅在关键项全通、`H=0` 且 `L/P/V` 全对时解锁正奖励。
- `thinking_mode` / `difficulty` / `require_json`：与第 3 节一致
- 全局环境变量：`ENTITY_ALIASES_PATH`（全局实体别名 JSON）、`CONFUSABLE_GROUPS_PATH`（全局易混淆实体组 JSON）、`THINKING_STYLE=sharp_critical`、`JUDGE_MULTIMODAL=1`（开启多模态带图 Judge）
