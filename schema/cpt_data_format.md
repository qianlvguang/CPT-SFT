# CPT 目标数据格式规范（`ms-swift` + Megatron `megatron pt`）

本文档定义 `CPT-SFT` Stage 1（知识注入继续预训练）唯一接受的输入格式。本框架**不关心上游数据来源或构成方式**，仅要求交付物严格满足以下 JSONL 契约。

---

## 1. 标准行结构（UTF-8 JSONL，每行一条样本）

| 字段 | 必选 | 类型 | 说明 |
|---|---|---|---|
| `messages` | **是** | `list[dict]` | 仅允许**单条** `[{"role": "assistant", "content": "<文本>"}]`。所有 token 均参与因果语言模型（CLM）loss 计算。**严禁**出现 `user`、`system` 或多轮对话。 |
| `images` | 否 | `list[str]` | 光栅图片路径列表（支持 `.png`、`.jpg`、`.jpeg`、`.webp`；**严禁**原始 `.svg`）。纯文本样本可省略或置 `[]`。 |
| `channel` | 否 | `str` | 调用方自定义的通道标签（如 `"knowledge_mm"`、`"knowledge_text"`、`"replay"`），供 `--enable_channel_loss true` 分通道监控 loss。 |
| `sample_id` / `id` | 否 | `str` | 样本唯一标识，用于重复检查与防泄漏审计。 |
| `group_id` | 否 | `str` | 实体/文档分组键，用于 `train` / `val` 零泄漏校验。 |

### 纯文本示例
```json
{"sample_id": "cpt_txt_001", "group_id": "entity_alpha", "channel": "knowledge_text", "messages": [{"role": "assistant", "content": "某品牌经典几何图案由交错排列的四瓣花形与菱形网格构成，常见于箱包与服饰表面。"}]}
```

### 多模态示例（单图 / 多图）
```json
{"sample_id": "cpt_mm_001", "group_id": "entity_beta", "channel": "knowledge_mm", "images": ["images/entity_beta_ref.png"], "messages": [{"role": "assistant", "content": "<image>\n图示为某知名标识的标准图形结构：主体为深蓝色盾形轮廓，内部包含白色对角条纹与金色星徽。"}]}
```

---

## 2. 强卫生不变量（由 `training/cpt/validate_dataset.py` 强制校验）

1. **占位符精确对齐**：`messages[0]["content"].count("<image>") == len(images)`。
2. **因果前缀最佳实践**：在多模态样本中，推荐将 `<image>` 放在知识正文之前（如 `"<image>\n..."` 或 `"图1：<image>\n图2：<image>\n..."`），确保后续文本 token 在因果注意力下能够看到全部视觉 token。
3. **零控制符泄漏**：严禁出现 `<|im_start|>`、`<|im_end|>`、`<think>`、`</think>` 等对话/推理控制符。
4. **长度纪律**：估算 token 数（`中文字符/1.6 + 非中文字符/4.0 + len(images) * 512`）应控制在 `--max_length`（默认 `8192`）以内，避免 `--truncation_strategy delete` 静默丢弃样本。
5. **Train / Val 零泄漏**：当提供 `--val-dataset` 时，`train` 与 `val` 在 `sample_id`、`group_id` 及文本内容 SHA-256 上必须零重叠。

---

## 3. 四源 Caption CPT 推荐通道约定（`Qwen3.8-Flash-Next`）

面向四阶段训练主线的 Stage 1 CPT，推荐统一使用以下 4 个 `channel` 标签，配合启动器默认开启的 `--enable_channel_loss true` 分路监控 loss 收敛：

| 推荐 `channel` | 数据类别 | 卫生约束 |
|---|---|---|
| `caption_orig` | 原图 Caption | 客观描述主体、画风、服饰/纹样等可见特征，`<image>` 置于正文前。 |
| `caption_gen` | 生图 Caption | 标注可见像素与生成伪影/风格细节，避免将提示词模板伪装成画面事实。 |
| `caption_audit_merch` | 商品图正负例 Caption（对应违规审计模版） | **仅保留客观视觉/载体/风险特征描述**；严禁混入审核指令模版词、`verdict` 对话外壳或 `<think>` 标签。 |
| `caption_general` | 通用领域 Caption | 维持通用视觉与语言分布，避免垂类 caption 单边过拟合。 |

- **校验命令示例**（检查四通道齐全、多图统计与因果前缀）：
  ```bash
  python3 training/cpt/validate_dataset.py \
    --dataset <cpt_4src.jsonl> \
    --expected-channels caption_orig caption_gen caption_audit_merch caption_general \
    --require-image-prefix
  ```
- **视觉 token 预算**：`qwen38_flash_next` 在四源 caption CPT 中若无重度细小 OCR 需求，建议显式传入 `--image-max-token-num 2048`（或 `2048–4096`），超过 `4096` 会显著推高训练耗时与激活显存（启动器会给出非致命提示）。
