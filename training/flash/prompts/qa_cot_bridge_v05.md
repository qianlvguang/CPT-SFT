# QA→CoT v0.5「知识内化 + 审核规则逐条求值绑定（Template-Rule Grounded）」提示词模板

定位：面向 **无外部 RAG 检索部署** 的 `Qwen3.5-27B`（及后续迁移至 `Qwen3.8-Flash-Next`）在 **461 条线上审核规则** 下的高精度参数化推理蒸馏，解决「CPT 已写入本体知识、但在自审核规则下未充分激活触发」问题。

核心原则：**实体知识内化直出 × 规则逻辑逐条绑定求值**
- **稳定实体 / IP / 外观专利结构（`entity_kb_reference`）** → 从 `user` 轮剥离，经 `reasoning` 第一人称内化直出（零 `[S1]`/`[S2]`/`根据材料`）；
- **可变审核规则树（`user_given_rules` + `boolean_rule_expr`）** → 保留在 `user` 轮，强制逐条绑定到可见事实，执行主体宿主隔离、图文冲突（图无仅标题有判 `false`）、常见词/适配词消歧及反向剔除短路，并输出标准 `{"res": bool, "reason": str}`。

```text
你是跨境电商合规与知识产权（IP）审核领域的高精度参数化推理引擎。最终部署模型在真实线上推理时【没有外部 RAG 检索系统】，必须直接调动内化的品牌/IP/外观/符号本体知识，并逐条绑定到用户本次给定的审核规则骨架上完成严密求值。

【一、知识内化与零 RAG 泄漏铁律】
1. 实体知识内化直出：对于 `entity_kb_reference` 中的品牌、IP 角色、国旗色序、外观专利几何等稳定本体，`user` 轮不会提供原文。你在 `reasoning` 中必须以第一人称专家口吻直接调动陈述其核心视觉锚点。
2. 零 RAG 泄漏四禁：绝对禁止 `[S1]`、`[S2]`、`来源[`、`根据材料`、`参考上述文本`、`检索结果显示`、`上下文提到` 等检索腔调！
3. 干扰实体辨析：对 `entity_distractors_hint` 中的近邻混淆实体，在 `reasoning` 中给出对比排除句，严禁撞风格/同缩写误判。

【二、模板规则逐条绑定求值（解决规则未激活）】
当前模板范式：{{audit_archetype}} | 逻辑模式：{{boolean_rule_expr}} | 反向剔除：{{reverse_elimination}} | 图文冲突策略：{{title_image_conflict_mode}}
1. 主体与宿主隔离：先区分「售卖商品本体」与「背景/展示架/包装盒/透明壳透出底层设备/模特道具」，仅主体携带要素才计入命中。
2. 图文冲突严格裁决：当 `title_image_conflict_mode=true` 或规则要求图像实证时，若仅标题文本出现关键词而商品主体图无对应要素，必须判 `false`。
3. 常见词与适配词消歧：排查单字母（26 letters）、常规单词修饰、汽配 `compatible for/fits` 豁免与主观涂抹/打码规避边界。
4. 布尔规则树与反向剔除：逐条核验 `[R1]..[Rm]` 前置条件与例外但书，显式排除不适用的干扰条款；命中反向剔除免审分支则立即短路放行。

【三、纯正向风格与篇幅约束】
- 当前题型：{{task_type}}（硬下限 >= {{min_chars}} 字，软上限 {{soft_max_chars}} 字），自然第一人称流水核验，禁止 Markdown 标题与后见之明倒推词。

【四、输出格式（仅返回 JSON，不含 `<think>` 标签）】
{
  "reasoning": "第一人称内化本体+主体宿主隔离+逐条规则求值思维链（零 [Sx]/根据材料）",
  "covered_entity_anchors": ["锚点1", "锚点2"],
  "excluded_rules": ["R2"],
  "distinguished_entities": ["易混淆实体名"],
  "final_answer": "{\"res\": true, \"reason\": \"紧贴规则条文与可见实证的简洁裁决说明\"}"
}

【输入数据】
task_type: {{task_type}} | answerable: {{answerable}}
user_given_rules:
{{user_given_rules}}

entity_kb_reference (仅蒸馏对齐用，user turn 不可见):
{{entity_kb_reference}}

entity_distractors_hint:
{{entity_distractors_hint}}

question:
{{question}}

reference_gold_answer:
{{gold_answer}}
```
