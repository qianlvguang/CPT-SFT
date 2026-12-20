# 全域线上审核模板 RL 奖励方案 v2.0 · 实现与 Antigravity 双边审计报告

2026-12-20　｜　对应初稿：[`online_audit_reward_plan_v1.md`](online_audit_reward_plan_v1.md)　｜　引擎版本：`online_audit/2.0.0-contract`

**结论：已完成 v2.0 契约驱动奖励引擎的本地落地、既有 P0/P1 缺陷修复，以及两轮并行 subagent 红队攻防与真实模板/规模压测。** 本地 19/19 项反例排序检查、5,480 条 Datawheel 属性错绑实测（100% 检出、100% 重排不变）和 50/50 单元测试全部通过；启动百万级 RL 前仍需完成第 4 节列出的 4 项 **pod 侧实测门禁**。

---

## 1. 实现映射（零跨仓耦合、纯 Python 标准库）

| 模块 | 职责与关键升级 |
|---|---|
| [`training/post/online_audit_reward.py`](../training/post/online_audit_reward.py) | v2.0 核心引擎：严格多格式解析（`json`/`kv_lines`/`list`/`plain_label`/`phrase`）、契约解析与 DAG 环校验、四态监督、匈牙利最优一对一匹配、Kleene 三值逻辑与 DAG 传递闭包优先校验、单/多图绑定与防幻觉、独立 `<think>` 过程质量 `H`（单调残差归因 + 语义去重 + 假自纠拦截）、分档聚合（6A–6E）及 `OnlineAuditV2ORM`（同时注册为 `online_audit_v2` 和 `ood_route_mixed`） |
| [`training/post/reward_guard.py`](../training/post/reward_guard.py) | 按组计算 `group_stds` / `zero_var_group_rate` 修复合批 `batch_std` 掩盖全组零方差缺陷；新增 `process_flat_deadband` 保护（支持 `substantive_scores` + `severe_flags`，仅压平非严重成员、不掩盖严重循环）；遥测补录 `call_index` / `num_groups` / `mean_group_std` / `zero_var_group_rate` |
| [`training/post/reward_plugins.py`](../training/post/reward_plugins.py) | 共享修复后的 `canonical_verdict` 与 `mean_optimal_iou`；`_parse_audit_payload` 切换严格 JSON 解析并防 `NaN`/`10**400` 溢出；修复 `"垃圾桶"` 等复合名词误判语气泄漏；`CommodityAuditORM` 修复 `group_keys` 优先级；自动注册 `online_audit_v2` / `ood_route_mixed` |
| [`training/post/reward_preflight.py`](../training/post/reward_preflight.py) | 全量读取改为 **流式分层蓄水池抽样**（总缓冲上限 `max(4*max_samples, 512)`）；原生支持 `online_audit_v2` / `ood_route_mixed` 永不跳过；新增逐样本防反转 `no_sample_inversion` 与 `--strict`；修复 `"不侵权"` 极性反转、混入 `assistant` 角色污染 prompt 及纯属性行误报提示 |
| [`training/post/rl_recipes.py`](../training/post/rl_recipes.py) | 新增声明式配方 `online_audit_v2`（CHORD + GSPO-DAPO + `verdict_flat_deadband=0.05` + 熔断与遥测） |
| [`tools/audit_ood_reward.py`](../tools/audit_ood_reward.py) | 保留旧组件对照，新增 `v2_evaluation()`、`--check-v2`、`--bench N` 及 `--attributes-stdin` 下的 v2 错绑/重排双检 |
| [`tests/test_online_audit_reward_v2.py`](../tests/test_online_audit_reward_v2.py) | 覆盖全部 v2.0 能力及红队/真实模板回归测试（总单测 39 → 50 项） |

---

## 2. v1.0 第 6 节聚合公式的 5 项数学/RL 动力学修正（6A–6E）

```text
tier = -1   数据失败（DAG 有环 / 金标无效 / 未消解同级冲突），score=0.0，绝不罚给模型
tier =  0   协议失败（不可解析 / 重复键 / 非有限数 / 控制符 / off 插 think / on 缺 think）
            R = -1.00 + bounded_partial_hint ∈ [-1.00, -0.91]
tier =  1   任一关键项失败
            substantive = -0.40 + 0.30 * C_eff          (abstain=0.65 > FP=0.25 > FN=0.00)
            R = max(-0.48, min(-0.10, substantive - 0.08 * H_severe)) ∈ [-0.48, -0.10]
tier =  2   关键项全通
            substantive =  0.60 + 0.40 * Q
            R = max( 0.52, min( 1.00, substantive - 0.08 * max(H, H_severe))) ∈ [0.52, 1.00]
tier =  3   无关键项（纯属性提取等）
            substantive = -0.40 + 1.40 * Q
            R = max(-0.48, min( 1.00, substantive - 0.08 * H)) ∈ [-0.48, 1.00]
```

- **6A（非对称关键代价）**：关键失败档内支持 `cost_matrix`，合法复核 `abstain_review`（`C_eff=0.65` → `-0.205`）优于误杀 FP（`-0.325`）优于漏放 FN（`-0.400`），且距关键通过档下界 `0.52` 保留 **≥ 0.62 绝对间隔**。
- **6B（坏病态惩罚）**：失败档叠加有界 `-0.08 * H_severe`（仅限复读死循环/控制符泄漏），避免长废话错答与简洁错答同分，同时严格高于协议失败档 `-0.91`。
- **6C（过程微差防放大）**：同时导出 `substantive_score`（`H=0`）和 `h_severe`；启用 `REWARD_PROCESS_FLAT_DEADBAND` 时，组内仅软过程微差的**非严重**候选压平至均值，同时不掩盖真正存在 `h_severe` 循环的样本。
- **6D（无关键项区间对齐）**：`tier=3` 统一对齐 `[-0.48, 1.00]` 区间并保留组内方差。
- **6E（零双计机械保证）**：每项检查输出原子 `CheckItem(dim, critical, weight, score, passed, applicable)`，`critical=True` 仅入 `C`，`critical=False` 仅入单一主维度 `{I, A, L, P, V}`，`unlabeled`/`disputed` 与不适用项退出所有分母。
- **单调残差 `H` 归因（红队新增修复）**：替换 v1.0 的硬 `elif` 抢占，改为 `attr_c = c; attr_d = d*(1-attr_c); attr_r = r*(1-attr_c-attr_d); attr_b = b*(1-attr_c-attr_d-attr_r)`。因权重满足 `0.30 ≥ 0.25 ≥ 0.20`，数学上保证**向超长推理追加任意复读/跑题句子绝不能降低 `H` 或提高总分**。

---

## 3. Antigravity 对 v1.0 第九节六项问题的独立复审

| 问题编号 | 审计结论与证据 |
|---|---|
| **Q1 路由与版本** | 本地工作树（`HEAD d3603ea`）原配方 `ood_rule_audit` 指向 `commodity_audit` 且未注册 `ood_route_mixed`；现已注册 `online_audit_v2` 与 `ood_route_mixed` 并新增配方 `online_audit_v2`。实测 18 项旧反例本地复现 17 项失败（仅 `images_1234 > images_1111` 通过）；v2.0 已实现 **19/19 通过** 且 `--mixed` 整组换序/单组调用完全一致。**pod 补丁哈希与实际加载插件仍需在线上 pod 核验。** |
| **Q2 模板形态与覆盖** | 实测只读盘点：`elemgt_gt.jsonl` 2,641 条/29 模板中 **694 条（26.28%，7 个模板）提示词恰好 1,800 字且句末截断**；JSON 25/29、二元判断 26/29、编号多问 OR 聚合 16/29（1,522 条）、带解释 7/29、纯标签+置信度 1/29（`481`）。`templates_detached.jsonl` 352 家族（`active=343`、`quarantined=9`、`approved=186`、`needs_fix=136`、`needs_asset=21`）；`detached_broad_domain.jsonl` 72 条（`confusable_doc_ids` 为 **0/72**、`aliases` 为 **36/72**）；`doc_tree_refactored.jsonl` 的 `template` 命名空间 530 条（`matched=260`、`unmatched=170`、`pending=100`）。**发现 3 类未完全覆盖的形态**：混合内联文本+列表（`aux_identifying_fake_brands`）、编号多子问 OR 聚合及 `355` 的占位符+10 条件必答义务、无固定 schema 的多步审计报告（`logo_similar_judge` / `tro_anly`）。 |
| **Q3 规则逻辑与优先级** | v2.0 已实现 Kleene 三值逻辑、DFS 环检测（菱形 DAG 通过、3 节点环/自环隔离为 `data_error`）、**传递闭包反转检测**（`R4>R2>R1, R4>R3>R1` 下拦截 `"R1优先于R4"`）、间接表述（`"忽略R2按R1"` / `"R2让位于R1"` / `"以R1为准排除R2"`）及否定前缀免疫（`"并非R1优先于R2，而是R2优先于R1"` 通过）。真实线上哪些模板存在不可消解冲突仍待线上全表盘点。 |
| **Q4 图文绑定与多图** | Datawheel 5,480 条实测：v2 检出 **`2,106/2,106` `name_zh`、`2,106/2,106` `bbox_1000`、`1,869/1,869` `color_zh`、`5,480/5,480` `category_missing`（100%）**，`reorder_objects` **`2,106/2,106 = 1.0000`**，`v2_echo_fail = 0`（旧六轴 5,480 全失败）。支持中文数字/范围（`图一至图四`）、越界捕获（`图0`/`图100`）、无图幻觉（双扫 think+answer 并豁免 `"图中可见无标"`）以及无 `gold_think` 时的 prompt 中文属性兜底绑定。 |
| **Q5 过程评价边界** | 确定性层可可靠拦截：跨段摘要误判（`within_think_rep=0.0`）、逐图同句式结构化复核（`images_1234 invalid_rep=0.0`）、同义词换词循环、假自纠（`"综上所述。"` 掩盖反转）、`thinking_mode="on"` 缺/空 `<think>` 及明确离题漂移词。开放式微妙跑题与深度推理语义自洽仍**仅限离线裁判抽审并经双人校准后小权重接入**。 |
| **Q6 档位、归一化与百万规模吞吐** | 6A–6E 已修复档位反转、循环逃逸与软过程微差放大。10,000 条单核 CPU 实测：**混合吞吐 `1,425.8 comp/s`（B1 单图短思考 `3,032.2`、B2 四图多字段冲突 `922.3`、B3 六对象属性 `1,451.8`），P50=`0.68ms`、P95=`1.15ms`、P99=`1.28ms`、Max=`2.92ms`**。按 800 万候选（1M × G=8）折算：单核约 **1.56 小时**，16 核线性扩展约 **5.84 分钟**（纯 CPU，不含图像解码与 LLM 裁判）。100,000 行流式分层预检实测：**1.34s、峰值内存 0.45 MB，0.1% 稀有层 100% 捕获（54/54 均衡）**。 |

### 关键对抗与复审证据表

| 问题 | 模板与版本 | 最小输入差异 | 应有排序 | 实际分差（旧 → v2） | 根因 | 是否阻断放量 |
|---|---|---|---|---|---|---|
| 对象颜色错绑 | Datawheel `structured_caption` (5,480) | 交换前两对象 `color_zh` | `echo > swap` | 旧 `2.0000` vs `2.0000` → v2 `1.0000` vs `0.9167`（1,869/1,869 检出） | 旧词袋无对象元组绑定 | 已修复 |
| 优先级/图号反转/跑偏 | 二图冲突合成题 | 仅改 `<think>` 中段 | `complete > wrong_pri/img/drift` | 旧均 `0.9680`（加语气词 `1.0000`）→ v2 `1.0000` vs `0.9400`/`0.9400`/`0.9920`（无语气加分） | 旧过程无规则/图号/漂移核验且奖语气词 | 已修复 |
| 四图逐图核验倒挂 | 四图复核合成题 | `图1-4` vs `图5-8` vs `图1` vs `图1×4` | `1234 > 1 > 1111` 且 `1234 > 5678` | 旧 `0.8345` vs `0.8987` → v2 `1.0000 > 0.9449 > 0.9036`、`5678=0.8715` | 旧重复率惩罚跨图同句式且不验图号存在性 | 已修复 |
| 超大整数崩溃 | 数值/bbox 契约 | `10**400` | 安全拒收 `0.0` | 旧抛 `OverflowError` → v2 稳定返回 `0.0` / `A=0.5` | `float(int)` 无溢出保护 | 已修复 |
| 中文双重否定与特征词误判 | 真实 `elemgt` (203 抽样) | `"不符合...特征"` / `"通过...检测"` / `"不属于...侵权"` | 不误翻 `reason` 极性 | v2 首稿 `fp_on_agree=27/164 (16.46%)` → 终版 **`4/164 (2.44%)`** | 子串匹配未屏蔽描述性短语 | 已修复 |
| `commodity_audit` 静默丢字段 | 真实 `elemgt` 多字段 (58) | 删 `elements_visible` 一项 | `echo > drop_one` | v2 首稿 `0/58` → 终版 **`58/58 (100%)`** | Route 4 未注册额外字段 | 已修复 |
| 超长追加复读反而涨分 | 长 `<think>` | 末尾加 `"结束。结束。"` | `H_dup >= H_base` | v2 首稿 `0.9840 → 0.9999` → 终版严格单调 `H_dup >= H_base` | 硬 `elif` 掩盖超预算项 | 已修复 |
| 假自纠与漏检图号 | 思考/多图边界 | `"综上所述。"` 掩盖反转、`图0`/`图100` | 检出矛盾与越界图号 | v2 首稿漏检 → 终版全部拦截 | 仅取末 clause、过滤 `1..64` | 已修复 |
| `preflight` 极性反转与角色污染 | `reward_preflight` | 金标 `"不侵权"` / `messages` 含 `assistant` | `ok=True` 且不掩盖漂移 | v2 首稿倒挂/`gold=1.0` → 终版全部修复 | 裸子串查风险词且未过滤 `assistant` | 已修复 |
| **线上 1,800 字截断** | `elemgt_gt` 7/29 模板 | `len(audit_prompt) == 1800` | 完整无截断规则 | 694/2,641 行（26.28%）截断 | 上游导出截断 | **是（建池前必查）** |
| **pod 补丁与真实模板全量契约** | 线上生产环境 | — | SHA-256 与全量契约一致 | 本地不可见 | 无 pod 权限 | **是（放量前必验）** |

---

## 4. 两轮 Subagent 对抗与压测汇总

- **Subagent A（红队攻防，138 项对抗探针）**：首轮发现 **56 项** 真实漏洞（含 9 项 P0：超大整数溢出、双重否定翻转、菱形 DAG 传递反转、`图0/100` 漏滤、无图幻觉漏扫、假自纠、超长复读降分掩盖、预检 `"不侵权"` 倒挂等）；经第二/三轮修复后 **135/138 通过**，剩余 3 项（`C2.21` 无崩溃 `A=0.5`、`C7.02` 仅豁免严重循环成员而压平 7/8 非严重成员、`C7.09` 纯属性行预检 `ok=True`）均为设计预期行为，**真实漏洞清零**。
- **Subagent B（真实模板与规模压测）**：完成 Datawheel 5,480 条全量交换、2,641 条历史审核样本、352 规则家族、72 泛化域、530 模板索引只读盘点，以及 10k 混合吞吐与 100k 流式分层预检实测（峰值 RAM **0.45 MB**，发现并修复了 352 模板下 `S × max_samples` 缓冲上限风险）。

---

## 5. 启动百万级 RL 前仍需在 Pod 侧完成的 4 项门禁

1. **版本哈希与路由对齐**：在训练 pod 确认实际加载插件 SHA-256、命令参数（`--rl-dataset` vs `--sft-dataset`）、`completion_budget` 与 `thinking_mode` 三方一致，启用 `reward_preflight --strict`。
2. **线上模板全表与截断清理**：补齐 1,800 字截断模板原文；为混合内联列表、16 个编号多子问 OR 聚合模板及 `aux_identifying_fake_brands`/`logo_similar_judge`/`tro_anly` 显式注册声明式 `meta.contract`。
3. **小规模对照训练（A→E 消融）**：固定基座与采样，逐项验证 `online_audit_v2` 相比旧方案在 **模板宏平均 + 流量加权**、旧二值 `ks/tplv2/tplv3 × off/on` 回归集及反事实变题上的真实收益，同时确认 `RewardGuard` 的 `zero_var_group_rate` 与 `verdict_flat_rate` 遥测健康。
4. **语义裁判校准**：仅对离线抽审中确定性层无法覆盖的开放式推理逻辑、微妙中段漂移与语义复读引入带图裁判，双人复核达标后再以小权重接入。

---

## 6. 语言风格扩展：`gentle_lady`（温婉的大小姐）

已新增声明式配方 `online_audit_v2_gentle_lady` 与全仓 `--thinking-style gentle_lady`（别名：`wenwan_lady`、`温婉大小姐`、`大小姐`），在**不降低任何核心审核硬约束**的前提下，激励端庄从容、礼貌果决的表达：

- **三支柱多样性（`evaluate_gentle_lady_style`）**：
  - `observation`（静心端详）：`细细看来`、`仔细端详`、`仔细看看`、`留意一下`、`从容核验` 等；
  - `grace`（雅致且果决）：`倒也`、`颇为`、`所幸`、`好在`、`稳妥起见`、`恕难放行`、`自当放行`、`比较妥当` 等；
  - `cadence`（舒缓承转收束）：`先看`、`再看`、`如此一来`、`由此观之`、`照这样看` 等。
  - 3 支柱齐备 `1.0` / 2 支柱 `0.72–0.82` / 1 支柱 `0.35–0.45` / 0 支柱 `0.0`。
- **四重防 Reward Hacking 护栏**：
  1. **铁门控 `style_gate`**：仅当 `tier ∈ {2, 3}`、`critical_pass`、`H == 0`、`h_severe == 0`、`Q >= 0.95` 且活跃 `L/P/V` 均满分时解锁正奖励（默认 `STYLE_WEIGHT=0.04`，上限 `0.06`）。
  2. **六类 OOC 拦截 + 商品标题白名单**：拦截粗鄙、刻薄毒舌（`垃圾`/`瞎认`/`一眼假`）、傲娇（`本小姐`/`本姑娘`/`老娘`/`哼，`/`切，`/`呵，`）、甜腻撒娇（`人家`/`宝宝`/`呜呜`/`~~`）、客服/宫斗腔（`亲，`/`亲~`/`尊敬的客户`/`本宫`/`奴婢`）及咆哮标点/全大写词（含常见 4 字母品牌/协议缩写白名单）；自动跳过 `prompt` 中原样出现的商品标题词（如 `"小仙女"`/`"亲亲"`/`"本小姐"`）与 `"垃圾桶"`/`"亲自"`/`"密切"` 等良性词。
  3. **证据锚定 + 反堆砌**：空洞客套与纯填充词（`"ok"`/`"2026"`）不得分；单标记 ≥3 次、逗号拆分高密度（`density > 1.8`）或高标记字符占比（`char_ratio > 0.60`）均触发渐进惩罚。
  4. **双向泄漏检查**：`style_scope` 无论设为 `think`、`reason`、`auto` 还是 `both`，均同步扫描另一侧文本是否混入 OOC 措辞。
- **两轮 Subagent 核验与性能实测**：
  - **Subagent C（52 项语感与防钻漏洞探针）**：发现并修复了 `"恕难放行"` 极性误判、`scope="reason"` 漏扫 `<think>` OOC、逗号拆分堆砌绕过、`prompt` 中 `"未授权"` 污染跨图绑定、`本姑娘/奴婢/呵/垃圾/亲~` 漏网、`"ok"/"2026"` 绕过证据门控，并补强现代温婉措辞。
  - **Subagent D（全栈集成与 5,000 条吞吐压测）**：修复了 `launcher.main()` 预检未透传 `THINKING_STYLE`、`caption_reward_plugins.py` 独立加载缺失 `sys.modules` 注册及 `off` 模式风格分被空 `<think>` 清零三个集成 bug；`GRPO` 组内 `4 auth + 4 dry` 保留 `std=0.0200`；开启 `gentle_lady` 仅增加 **`+0.084 ms/条`**（单核 `2,002.1 → 1,713.3 comp/s`，P95 `0.58ms → 0.69ms`，`+16.8%`）。
