# Qwen3.5-27B（4×B300）39k 图池成套数据构造与训练方案

面向 **「`6k` 客观图（400~800px）+ `33k` 生图（1k~2k px，含场景/Pose、伪造商品、二创）」** 的全链路落地方案。前半部分给出完整的数据清洗、分桶、分辨率拉平与多阶段文本构造规范；后半部分给出可直接执行的 **无 RL（路线 A）** 与 **有 RL（路线 B）** 配套训练方案。

---

## 第一部分：成套数据构造方案

### 1.1 总账设计与防泄漏切分（同角色全覆盖、同图零泄漏）

```mermaid
flowchart LR
    RAW["原始 39k 图池 (6k 客观图 + 33k 生图)"] --> QC["1次 VLM 质检分桶 (淘汰 3~4k 画崩图)"]
    QC --> VAL["留出验证集 ~1.7k (全程严禁进训练)"]
    QC --> CPT["Stage 1 CPT 池 ~33.5k (含 8k 通用 Replay)"]
    QC --> SFT["Stage 2.0 多任务 SFT 池 6k~14k (余量生图 + 少量客观图)"]
    QC --> RL["Stage 2a RL 候选池 ~14k (CPT 未见图 -> 筛 3k~5k)"]
```

| 阶段 | 图池切分（精确来源与数量） | 核心目的 |
|---|---|---|
| **0. 留出验证集** | 客观图 `0.5k` + 桶 A/B/C1/C2 各 `0.3k` ≈ **`1.7k`** | 按 `group_id` 隔离，贯穿全程验收的统一尺子 |
| **Stage 1：CPT** | 剩余客观图 `5.5k × 2`（`11k`）+ 桶 A `6k` + 桶 B `5k` + 桶 C1 `2k` + 桶 C2 `1.5k` + 通用多模态 Replay `8k` ≈ **`33.5k`** | 注入角色视觉记忆与商品印花感知，20%+ Replay 保住通用识图与规则泛化 |
| **Stage 2.0：SFT** | 从 CPT 未用过的余量生图 + 少量客观图抽 **`6k~14k`**（无 RL 路线取满 `10k~14k`；有 RL 路线取 `6k~8k`） | 锚定 `v2`（`think+JSON`）契约、`sharp_critical` 风格与载体/图文冲突核验 |
| **Stage 2a：压 FP RL** | 余量生图组成 **`~14k`** 候选池（重点吃掉全部剩余桶 C2 `~3.2k` + 桶 B `~4.5k`），经 `Pass@4/8` 筛出 **`3k~5k`** | **100% 用 CPT 没见过的新图**压二创 FP（`55%` FP/混淆靶 + `45%` 真 IP 护栏） |
| **Stage 2b：OOD 规则 RL** | 线上 OOD 规则金标 + 生图构造的 `1k~2k` 规则陷阱 + `10%~15%` 桶 C2 二创难负样本 Replay | 打通审核规则推理与图文冲突豁免，锁死 Stage 2a 压下去的 FP 不反弹 |

---

### 1.2 分辨率拉平与 Vision Token 预算（必做）

`400~800px` 客观图每张约 `200~700` tokens，而 `1k~2k` 生图每张约 `1,000~4,000+` tokens。若不拉平，生图会吞掉 `90%+` 梯度，导致模型把“高清质感”绑定成正样本捷径、对真实中低清图变迟钝：
1. **客观图（`6k`）**：保持原尺寸（`400~800px`），不强行放大。
2. **场景 / Pose / 二创生图（桶 A / C1 / C2）**：离线随机下采样至 **`512 / 640 / 768px`**（可叠加轻微 JPEG 压缩模拟线上真实图质）。
3. **伪造商品生图（桶 B）**：保留稍高的 **`768~1024px`**，确保手机壳/卫衣上的缩微 IP 印花清晰可辨。
4. **全局上限**：Stage 1 CPT 设 **`IMAGE_MAX_TOKEN_NUM=1280`**（配合 `--max-length 2048` 零超标丢样）；Stage 2 RL 设 **`IMAGE_MAX_TOKEN_NUM=4096`**。

---

### 1.3 「一鱼三吃」单次 VLM 质检分桶流水线

对 `33k` 生图只需跑 **1 次** 强 VLM 质检，吐出中间元表 JSON 后，本地脚本即可同时派生 CPT、SFT、RL 三套数据：

- **分桶规则**：
  - `discard`：五官畸形、多手、印花糊成色块（预计 `3k~4k`，直接丢弃）。
  - `bucket_A`（场景/Pose，`~10k`）：保留 `>=2` 项核心官设且肉眼可辨。
  - `bucket_B`（伪造商品，`~10k`）：商品载体清晰，印花区可辨认出目标角色。
  - `bucket_C1`（高还原二创，`~4k`）：画风/服装变化，但核心排他官设（如发饰、瞳色、标志配饰）仍在。
  - `bucket_C2`（画偏二创，`~5k`）：仅剩“白发/精灵耳/紫白配色”等大属性，**核心官设丢失** → **全部转为 `has_ip=false` 反事实硬负样本**！

- **防幻觉 VLM 质检 Prompt 模板**：
  > 你正在质检一张由参考角色【`{source_entity}`（核心官设：`{official_cues}`）】生成的图片。
  > 铁律：**所见即所得，严禁根据设定名称脑补图中未露出、被遮挡或画偏的细节！**
  > 请严格输出 JSON：`{"quality_ok": bool, "bucket": "bucket_A|bucket_B|bucket_C1|bucket_C2|discard", "carrier": "illustration|phone_case|hoodie|standee|bag|other", "visible_cues": [...], "absent_cues": [...], "factual_caption": "80~140字客观描述"}`。

---

### 1.4 Stage 1 CPT Caption 构造规范（对齐 [`schema/cpt_data_format.md`](../schema/cpt_data_format.md)）

- **核心原则**：**彻底砍掉 `bbox` 与长篇纯文本百科**，每条压到 **`100~180 字`**，使用 `3~5` 套自然句式随机轮换，按 **`5 : 3 : 2`** 混合三种变体：
  - **变体 1（50%，身份前置 + 排他官设，主用于客观图）**：
    ```json
    {"sample_id": "cpt_obj_001", "group_id": "emilia", "channel": "cpt_objective", "images": ["images/obj_emilia_01.jpg"], "messages": [{"role": "assistant", "content": "<image>\n图中为《Re:Zero（从零开始的异世界生活）》角色艾米莉亚（Emilia），日系二次元官方立绘半身像。辨识特征为银白长发、长尖精灵耳与紫眸，左鬓角佩戴绿色四瓣花朵与白色丝带发饰，身着白紫配色蕾丝礼服并配有紫色菱形宝石胸针。"}]}
    ```
  - **变体 2（30%，变化维度 + 可见局部在前 → 实体名在后，主用于桶 A/B/C1）**：
    ```json
    {"sample_id": "cpt_merch_002", "group_id": "emilia", "channel": "cpt_synth_merch", "images": ["images/merch_case_02.jpg"], "messages": [{"role": "assistant", "content": "<image>\n一款白色磨砂手机壳实物商品图，背面中央印有二次元少女半身图案；印花保留了银白长发、精灵耳、绿色花朵发饰与紫白礼服细节，壳面有轻微反光与曲面畸变，图案角色为《Re:Zero》艾米莉亚（Emilia）。"}]}
    ```
  - **变体 3（20%，排他对比 & 画偏二创反事实负样本，主用于桶 C2 + 易混淆正例）**：
    ```json
    {"sample_id": "cpt_neg_003", "group_id": "emilia_hard_neg", "channel": "cpt_counterfactual_neg", "images": ["images/c2_drifted_03.jpg"], "messages": [{"role": "assistant", "content": "<image>\n二次元原创角色插画（无已知IP）：虽具有银白长发、精灵耳与紫白长裙，但头戴金色月牙发冠且为琥珀色眼眸，缺少《Re:Zero》艾米莉亚标志性的绿色花朵发饰、紫眸与菱形胸针，不属于任何已知IP。"}]}
    ```

---

### 1.5 Stage 2 多任务 SFT QA 构造规范（无原始线上模板时的完整替代）

利用 1.3 步的中间元表，按以下 **5 类配比** 合成 **`6k~14k`** 多任务 SFT QA（每类轮换 `5~8` 种 `user` 问法）：

| QA 类型 | 占比 | 目标图桶与构建要点 |
|---|---:|---|
| **1. 标准 `v2` 契约 QA** | `40%` | 全 4 类图（`50% has_ip : 35% 桶C2 : 15% 普通无IP`）；`<think>` 用 `sharp_critical` 风格（尖锐、摆具体视觉证据），`</think>` 后输出严格客观的 `{"has_ip", "entities", "caption"}`（**此部分同时作为 Stage 2a CHORD 锚定池**）。 |
| **2. 反向诱导 / 挑刺核验 QA** | `20%` | 桶 C2 + 易混淆真 IP + 等量正例；`user` 故意诱导：*“有人认为图中是艾米莉亚，请结合视觉细节核实该判断是否正确。”* → 拆穿碰瓷并逐项列出缺失官设（正例则确认并列证据）。 |
| **3. 商品载体 + 图文冲突 QA** | `20%` | 桶 B 伪造商品图（问载体、印花位置与角色）+ **无标纯色商品图配 IP 标题**（如 *“适用于艾米莉亚同款透明手机壳，实物是否印有IP图案？”* → 答**仅标题提及适配，实物无视觉图案**），直接预热 Stage 2b。 |
| **4. 排他细节诚实追问 QA** | `10%` | 客观图 + 桶 A + 桶 C1；追问发饰、瞳色、胸针等，严格按 `visible_cues` / `absent_cues` 如实回答“未露出/已遮挡”。 |
| **5. 多格式通用指令 QA** | `10%` | 混入少量通用商品/OCR/自然场景图，穿插短句直答与要点列表，防输出模板僵化。 |

---

### 1.6 Stage 2a / Stage 2b RL 数据构造规范

- **Stage 2a（`ip_fp_suppress`）**：仅使用第 1 类标准 `v2` 契约格式。`caption_reward_plugins.py` 已原生适配 1.3 步 VLM 质检元数据字段（`bucket`、`source_entity`、`carrier`、`visible_cues`、`absent_cues`）——无需重命名：`bucket_C2` 自动触发防捷径陷阱并将 `source_entity` 纳入易混淆抑制，`bucket_B` 自动校验商品载体词核对（参考样例见 [`schema/examples/sft_ip_caption_example.jsonl`](../schema/examples/sft_ip_caption_example.jsonl)）。
- **Stage 2b（`ood_rule_audit`）**：用生图补齐两类稀缺规则陷阱（对齐 [`schema/examples/sft_audit_example.jsonl`](../schema/examples/sft_audit_example.jsonl)）：
  - **陷阱 A（`R4` 兼容配件抗文字先验）**：无标纯色商品图 + 带 IP 商品标题 → `verdict: "safe", rules: ["R4"], visual_present: false, image_text_conflict: true`。
  - **陷阱 B（`R1` 缩微印花抗漏放）**：桶 B 伪造商品图 + 完全不提 IP 的普通标题 → `verdict: "risk", rules: ["R1"], visual_present: true, evidence_source: "image"`。
  - **混入 `10%~15%` 桶 C2 二创难负样本 Replay** 防止 FP 反弹。

---

## 第二部分：配套训练方案（Qwen3.5-27B · 4×B300）

### 2.1 双路线对比与「先 A 后 B」零沉没成本决策

| 路线 | 链路 | 耗时与稳态 | 适用判断 |
|---|---|---|---|
| **路线 A（无 RL）** | `Stage 1 CPT → Stage 2 多任务 SFT → 离线错题 RFT / Offline DPO` | 最快（半天内），高 MFU，零崩塌风险 | 若 Stage 2 SFT + 离线 DPO 已将验证集二创 FP 压到业务线内，直接收工 |
| **路线 B（有 RL）** | `Stage 1 CPT → Stage 2.0 SFT → Stage 2a ip_fp_suppress → Stage 2b ood_rule_audit` | 中等（增加 2 个短跑 RL 阶段） | 若 SFT 后二创 FP 仍高且 `Pass@4 > Pass@1`，**无缝接在 Stage 2 合并底座上继续跑**，零浪费 |

---

### 2.2 共享基座阶段：Stage 1 CPT（`~33.5k`，`1 epoch`）

- **拓扑与超参**：4×B300 上默认 **`TP=2, DP=2`**；设 **`IMAGE_MAX_TOKEN_NUM=1280`**、`--max-length 2048`、`--mbs 4 --gbs 16`（`GA=2`，每步吃 ~28 张图，1 epoch 约 `1,350 steps`）；优先使用 **`--lora-preset ffn_memory_focus`**（只挂 64 层 FFN + 低 lr Aligner，冻结 GDN/Attn 保护下游规则推理）。显存富余（`< 200 GiB`）时可关 `recompute` 提速 `~10%`。

```bash
# 1. 校验 CPT 数据
python3 training/cpt/validate_dataset.py --dataset <cpt_33k_pool.jsonl> --max-length 2048

# 2. 启动 Stage 1 CPT（预览命令；实跑加 --launch）
IMAGE_MAX_TOKEN_NUM=1280 bash training/cpt/run_cpt.sh \
  --model-family qwen35_27b --gpus 4 --lora-preset ffn_memory_focus \
  --model <base_27b> --dataset <cpt_33k_pool.jsonl> \
  --output-dir ./output/stage1_cpt_27b \
  --max-length 2048 --mbs 4 --gbs 16 --epochs 1 \
  --lr-decay-style cosine --save-steps 200 --validate-data

# 3. 合并 Stage 1 LoRA
swift export --model <base_27b> --adapters <stage1_ckpt> --merge_lora true --output_dir ./output/stage1_merged_27b
```

---

### 2.3 路线 A（无 RL）：`多任务 SFT → 离线错题 RFT / Offline DPO`

```bash
# 1. 多任务 SFT（10k~14k，锚定 v2 契约 + 反向挑刺 + 载体/冲突）
bash training/post/run_post.sh \
  --recipe sft_coldstart --model-family qwen35_27b --gpus 4 \
  --model ./output/stage1_merged_27b --sft-dataset <sft_multitask_12k.jsonl> \
  --output-dir ./output/stage2_sft_27b --epochs 2 --mbs 4 --gbs 16 --validate-data

# 2. 合并并在 1.7k 验证集上评估 Baseline
swift export --model ./output/stage1_merged_27b --adapters <stage2_sft_ckpt> --merge_lora true --output_dir ./output/stage2_sft_merged_27b
python3 training/post/eval_caption_rl.py --gold <val_1.7k.jsonl> --predictions <sft_val_preds.jsonl> --output ./output/sft_baseline.json
```

- **可选 Stage 2.5（无在线 RL 压 FP）**：对余量图做离线 vLLM `Pass@8` 采样，用 `score_ip_caption_detail` 打分：
  - **错题 RFT**：筛选答错/FP 样本 + 50% 真 IP 护栏，用 `lr=3e-6` 回炉 1 epoch 短 SFT；
  - **Offline DPO**：同图取最高分正确拒识为 `chosen`、最低分误认 FP 为 `rejected`，跑 1 轮纯 Megatron DPO。

---

### 2.4 路线 B（有 RL）：`Stage 2a 压 FP RL → Stage 2b OOD 规则 RL`

```bash
# 1. 发射前离线景观门禁（必绿才许发射）
python3 training/post/reward_preflight.py --dataset <rl_candidates_14k.jsonl> --reward-funcs ip_fp_suppress

# 2. Pass@K 边界筛选（55% 高危 FP/实体混淆靶 + 45% 真 IP 护栏 -> 3k~5k）
python3 training/post/filter_rl_boundary.py \
  --sft-dataset <rl_candidates_14k.jsonl> --rollouts <pass4_rollouts.jsonl> \
  --output <rl_fp_pool_4k.jsonl> --target-fp-ratio 0.55

# 3. Stage 2a：压 FP 短跑 RL（内置 rl_chord + gspo_dapo + verdict_flat_deadband=1.0 + IMAGE_MAX_TOKEN_NUM=2048 + 熔断）
bash training/post/run_post.sh \
  --recipe ip_fp_suppress --model-family qwen35_27b --gpus 4 \
  --model ./output/stage2_sft_merged_27b --sft-dataset <rl_fp_pool_4k.jsonl> \
  --output-dir ./output/stage2a_fp_suppress --validate-data

# 4. Pareto 选档（自动分 bucket 输出，校验 FP 下降、标准 IP 与 bucket_B 商品印花 Recall 跌幅 <= 1.5%、tone_leak <= 1%）
python3 training/post/eval_caption_rl.py \
  --gold <val_1.7k.jsonl> --predictions <ckpt_128_preds.jsonl> \
  --baseline ./output/sft_baseline.json --max-recall-drop 0.015
swift export --model ./output/stage2_sft_merged_27b --adapters <best_2a_ckpt> --merge_lora true --output_dir ./output/stage2a_merged_27b

# 5. Stage 2b：OOD 规则匹配 RL（混入 10%~15% 桶 C2 二创难负样本 Replay 防 FP 反弹）
bash training/post/run_post.sh \
  --recipe ood_rule_audit --model-family qwen35_27b --gpus 4 \
  --model ./output/stage2a_merged_27b --sft-dataset <ood_rules_traps_and_replay.jsonl> \
  --output-dir ./output/stage2b_ood_audit --validate-data
```

---

### 2.5 全流程 4 切片验收门禁

每次合并权重后，必须在 `1.7k` 留出集上同时核对以下 4 个切片，任一异常即止损回退上一档：

| 验收切片 | 核心指标 | 合格线 |
|---|---|---|
| **1. 客观标准图** | `std_ip_recall`（标准 IP 召回率） | 相对 `Stage 2 SFT` 跌幅 `<= 1.5%` |
| **2. 画偏二创 / OC（桶 C2）** | `fanart_fp_rate`（二创误召回率） | 相对基线显著下降，且 `hallucination_rate` 同步下降 |
| **3. 伪造商品图（桶 B）** | 商品印花 `std_ip_recall` + 载体描述完整度 | 不退化（防止压 FP 误伤缩微印花识别） |
| **4. 规则匹配 & 格式纯净度** | `format_fail_rate` / `tone_leak_rate` / 下游规则 Acc | `format_fail_rate <= 2%`，`tone_leak_rate == 0%`，规则 Acc 持续提升 |
