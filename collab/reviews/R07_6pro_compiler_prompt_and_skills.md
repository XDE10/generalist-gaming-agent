# R07 — GGC Phase 1–2：Prompt Compiler、FrameView Cropper 与正交技能工程规格

基线：\`main @ 68166573e654e479157689460f5ee2d3e8b30868\`
项目协议：\`collab/PROTOCOL.md\`
上游架构：\`collab/reviews/R05_6pro_non_hkrl_brainstorm.md\`

## 0. 范围、冻结契约与关键集成前提

本规格只设计 Phase 1–2 软核心，不改变 Phase 0 已冻结的 DSL v1 外部契约：

- 顶层 DSL operation 仅允许 \`call_skill\` 与 \`observe_until\`。
- 禁止任何裸 \`x/y\` 坐标；目标必须通过 FrameView 的稳定引用或语义锚点表达。
- 所有参数强类型、枚举封闭、范围可验证；未知字段拒绝。
- 事实采用三态：\`TRUE / FALSE / UNKNOWN\`，禁止用缺失值、空字符串或 0 混充 FALSE。
- 首批技能：\`observe\`、\`activate_target\`、\`reactive_move\`。
- 本文新增六个正交技能：\`aim_and_fire\`、\`drag_throw\`、\`grid_step\`、\`steer_drive\`、\`platform_jump\`、\`phase_timing\`。
- \`hover_and_scroll\` 是共享指针交互技能（support skill），与上述六项一并给出规格，但不计入“六个扩展技能”名额；因此核心库仍为 3 + 6 = 9 个技能。

**契约同步风险（必须在编码前解决）**：本次 GitHub 最新 main 为上述 SHA，仓库树中尚未出现 GGC DSL / FrameView 实现文件；用户消息确认的 \`ggc_dsl_v1\` 冻结 schema 与 10 个事实的实际 wire key 未附在仓库 main。本文不擅自改写 DSL v1，也不假装已读到未跟踪的本地契约。下文给出 10 个事实的语义槽位和建议 canonical 名称，集成时必须由 Codex 对照已冻结的实际 10 个 key 做一对一映射；**不得增加第 11 个事实、不得改名 wire key、不得把 UNKNOWN 降格为 FALSE**。若现有 10 个 key 与建议名称不同，以已冻结 schema 为准。

### 0.1 非目标

- 不实现在线梯度训练、HKRL 三世界模型或大型在线 RL。
- 不允许 VLM 生成/执行任意 Python、shell、JS 或未注册技能。
- 不让 VLM 直接产生像素坐标、按键序列或原始 GGA 工具调用。
- 不以模型自述“我看到了”作为动作成功证据。
- 不把合成游戏中的 oracle / 隐藏标签暴露给在线 Agent。
- 不针对四款公开练习游戏添加 game_id、固定 RGB、固定路线、特定屏幕坐标或特定标题规则。

---

# 1. 总体软核心架构

## 1.1 数据流

\`\`\`text
Observation (4 source frames, info, held, program, last_action)
        |
        v
FrameViewBuilder (P0 CPU)
  - full-view 1/8 preview
  - 2 selected crops
  - OCR/region/object anchors
  - 10 tri-state facts
  - frame/action provenance
        |
        v
CompactStateSerializer
        |
        v
PromptCompiler (P1 async VLM; Qwen 3.5 / Qwen 3 VL / Gemma 4)
        |
        v
Strict JSON Decoder -> DSL v1 Validator -> Lightweight Repair (one pass)
        |
        v
PlanCache (version, preconditions, TTL, source frame)
        |
        v
SkillRuntime (P0 CPU <5ms per skill decision)
  - call_skill
  - observe_until
  - guarded option state
  - prefix commit / abort boundary
        |
        v
GGA Action Compiler -> protocol validate -> ActionLedger
\`\`\`

P0 永不等待 VLM。VLM 输出是未来决策的候选计划；在返回本轮 Action 前，Agent 只能使用已有且仍有效的 PlanCache，或使用 Phase 0 安全 fallback。任何 VLM 超时、解析失败、schema 失败或计划过期，都不得阻塞 130ms 本地预算。

## 1.2 三条时钟

- **Source clock**：20 FPS，50ms/frame；FrameView 中所有时间字段都以 episode frame 为主，elapsed_s 为辅助。
- **Decision clock**：每 4 帧 200ms 一个决策网格。
- **Compiler clock**：VLM 异步任务；输出必须带 \`source_frame\`、\`plan_version\`、\`expires_at_frame\`。超过 TTL 或 source epoch 变化即失效。

所有状态/动作对齐均区分 \`pre_input(frame)\` 与 \`post_input(frame)\`。对动作是否影响某帧像素，使用 ActionLedger 的 provenance，不允许 Prompt 层自行从当前 held 推断过去动作。

---

# 2. Prompt Compiler：系统提示词、状态序列化与 3-Shot

## 2.1 输出目标与验收指标

| 指标 | 初始验收目标 | 测量定义 |
|---|---:|---|
| 首次 JSON 合规率 | ≥98% | 第一次生成未经修复即通过 JSON parse + DSL schema 的请求比例 |
| 热态完整编译 P95 | ≤3.0s | 从已准备好 FrameView 到通过 schema 的 DSL 输出；不含 Agent.step |
| 输出长度 | ≤384 tokens | 包括 JSON 外层全部输出 token |
| 单次轻量修复 | ≤1 次 | 仅允许枚举/缺省安全值修复，不允许改写语义 |
| P0 阻塞 | 0ms 等待 VLM | Agent.step 不 await 编译 future |
| 计划可执行率 | 单独统计 | schema 合规不等于目标正确，需实测后置条件 |

以上均为设计目标，不是已测得的 Qwen/Gemma 性能承诺。首轮应在 Kaggle 离线镜像中对三个权重逐一实测。

## 2.2 System Prompt（建议原样作为 v1）

下面是发给模型的完整 system prompt。把实际 10 个 fact wire key、skill 参数 schema 和 FrameView 字段由代码生成注入，不手工复制第二份 schema。

\`\`\`text
You are GGC, a constrained compiler for an unknown interactive game.
You do not play the game directly. You compile the current FrameView into
one short, verifiable DSL v1 plan.

HARD RULES
1. Output exactly one JSON object. No Markdown, no prose, no code fences.
2. Never reveal or emit reasoning. Do not emit <think>, analysis, explanations,
   confidence prose, or hidden scratch work. Think privately; output the object only.
3. Only DSL v1 operations are allowed: call_skill and observe_until.
4. Never emit raw screen coordinates, x, y, pixel positions, arbitrary key
   sequences, browser APIs, Python, JavaScript, shell, or unknown fields.
5. Targets must use a FrameView anchor_id or a typed semantic target reference.
   If no valid anchor exists, abstain; do not guess a coordinate.
6. Use only the registered skill names and their exact typed parameter schemas.
7. Use only the ten whitelisted tri-state facts. TRUE means observed evidence
   supports it; FALSE means evidence supports its negation; UNKNOWN means neither.
   Missing, stale, occluded, or conflicting evidence is UNKNOWN, never FALSE.
8. A plan must include a verifiable postcondition and a finite frame/time bound.
   Prefer one skill call and at most one observe_until.
9. Do not claim success from an issued action. Success requires a later observation
   that satisfies the declared postcondition.
10. Respect ActionLedger provenance, last_action.ok/dropped/replaced, and plan TTL.
    If action delivery is unknown or failed, do not assume the action occurred.
11. Never infer game_id, title, genre, or public-game identity. Use only current
    visual/semantic evidence and mechanism facts.
12. Prefer the smallest safe action that distinguishes the leading hypotheses.
    If confidence is insufficient or risk is high, return the schema's ABSTAIN plan.

COMPILATION POLICY
- First determine whether the current state is a menu, active task, modal choice,
  grid/turn state, continuous motion, timing window, or UNKNOWN using evidence.
- Select a skill only if its preconditions are TRUE. UNKNOWN preconditions do not pass.
- Use semantic anchors and relations (center_of, nearest_to, inside_region,
  edge_of, same_row_as); never fabricate anchor ids.
- For a modal choice, identify all visible options and the selected/required
  option semantics before activation. If options are ambiguous, observe or abstain.
- For movement, require a known control affordance and a bounded duration.
- For drag, require both source and destination anchors and a valid drag affordance.
- For timing skills, require a phase estimate and a valid action window.
- Never emit more than one irreversible action prefix in a plan.
- The runtime, not you, enforces hard safety, frame budgets, and input release.

OUTPUT
Return only the exact DSL v1 JSON schema provided in the developer message.
Use no additional keys. If no safe compilation is possible, emit the schema's
ABSTAIN representation with reason_code from the closed enum.
\`\`\`

注意：若现有冻结 DSL 没有显式 ABSTAIN variant，则不能自行增加 operation。应由调用方把“无计划/模型拒绝”表示为不更新 PlanCache 的 transport-level result；若 DSL 有既定 abstain envelope，则使用原 envelope。这个选择在 Phase 0 schema 中确认一次，之后冻结。

## 2.3 紧凑状态序列化（JSON，目标 250–450 输入 tokens，不含图像 token）

不要把原始 OCR 全量 dump、所有轨迹或 4 张完整图像重复发给模型。序列化器仅保留当前决策相关事实和最近一次状态变化。

建议结构（字段名是 Prompt 内部序列化格式，不是 DSL wire schema）：

\`\`\`json
{
  "v": 1,
  "f": 184,
  "epoch": 0,
  "dt": 0.2,
  "brief": "Collect keys, open gate, reach exit.",
  "controls": ["arrows: move", "space: interact"],
  "phase": "modal_choice",
  "facts": {
    "gameplay_confirmed": "TRUE",
    "modal_present": "TRUE",
    "target_visible": "TRUE",
    "target_identity_known": "UNKNOWN",
    "input_effect_seen": "TRUE",
    "danger_imminent": "FALSE",
    "pointer_affordance": "UNKNOWN",
    "grid_motion": "UNKNOWN",
    "timing_window_open": "FALSE",
    "state_transition_seen": "FALSE"
  },
  "anchors": [
    {"id":"a17","kind":"text","text":"Choose one","region":"r2","age_f":0},
    {"id":"a18","kind":"button","text":"Shield","region":"r3","age_f":0},
    {"id":"a19","kind":"button","text":"Damage","region":"r4","age_f":0}
  ],
  "ledger": {
    "last_action":"click",
    "ok":"TRUE",
    "dropped":"FALSE",
    "effective_frame":181,
    "program_state":"released"
  },
  "progress": {
    "score_delta":"UNKNOWN",
    "resource_delta":"UNKNOWN",
    "objective_delta":"UNKNOWN",
    "health_delta":"UNKNOWN"
  },
  "uncertainty": {
    "visual":0.12,
    "ocr":0.03,
    "action_alignment":0.00
  },
  "budget": {
    "max_macro_frames":12,
    "plan_ttl_frames":16,
    "remaining_s":487
  }
}
\`\`\`

序列化规则：

1. \`f\` 是当前观测 frame；所有 \`age_f\` 都相对该 frame。
2. 只发送最近 8 个高价值 anchors；先选目标/按钮/危险/状态文本，再选普通实体。
3. 文本做 Unicode NFC、空白折叠、最长 48 字符截断；保留原始文本 hash 供 runtime 对照。
4. 数值变化只发 delta 与来源；OCR 低置信度时输出 UNKNOWN。
5. 不发送绝对像素坐标；anchor 内部的 bbox 仅由 FrameView/skill runtime 使用，Prompt 只见 anchor_id、kind、region 与语义。
6. 不发送历史长对话；仅保留 brief、最近一次动作回执、最近一次状态转换、最多 2 条失败摘要。
7. \`uncertainty\` 数值是诊断分数，不是三态事实；不可替代 whitelist facts。
8. 计划 TTL 默认最多 16 source frames（800ms），高动态/弹窗场景缩短到 4–8 帧。技能自身还要有更短的内部帧预算。
9. 输入 token 预算优先保证图像 patch 与目标文字；状态文本超预算时按 relevance score 截断，不截断 controls / last_action / active modal options。

## 2.4 三个 3-Shot 示例

示例仅展示模型的输入输出形态。输出必须替换为冻结 DSL 的真实 JSON schema；下例为语义级模板，不授权额外 operation 或裸坐标。

### Shot 1：菜单启动（activate_target）

输入摘要：
- gameplay_confirmed=FALSE
- modal_present=FALSE
- target_visible=TRUE
- anchors: a1 button "Start"
- last_action.ok=TRUE, dropped=FALSE
- controls 明确说明点击 Start

期望输出语义：
\`\`\`json
{
  "op":"call_skill",
  "skill":"activate_target",
  "params":{
    "target":{"anchor_id":"a1","role":"start_control"},
    "activation":{"kind":"click","button":"left","press_frames":1}
  },
  "postcondition":{"fact":"gameplay_confirmed","equals":"TRUE"},
  "max_frames":8
}
\`\`\`
若冻结 schema 的字段结构不同，按冻结 schema 编码；示例不构成修改契约。

### Shot 2：不确定目标，先观察（observe / observe_until）

输入摘要：
- gameplay_confirmed=TRUE
- modal_present=TRUE
- target_visible=TRUE
- target_identity_known=UNKNOWN
- anchors: a4 option "A", a5 option "B", a6 option "C"
- 选项效果未知，不能凭颜色猜

期望输出语义：
\`\`\`json
{
  "op":"observe_until",
  "condition":{"fact":"target_identity_known","equals":"TRUE"},
  "max_frames":8,
  "on_timeout":"ABSTAIN"
}
\`\`\`
不得为三选一弹窗随意点第一项。只有当 brief 明确要求某一效果、OCR/图标语义可映射、或低风险测试有明确后置条件时才调用 activate_target。

### Shot 3：高速危险，调用 reactive_move

输入摘要：
- gameplay_confirmed=TRUE
- danger_imminent=TRUE
- target_visible=TRUE
- danger track 与 player anchor 形成可靠逼近证据
- controls 确认方向键移动
- action_alignment=TRUE

期望输出语义：
\`\`\`json
{
  "op":"call_skill",
  "skill":"reactive_move",
  "params":{
    "direction":"perpendicular_away",
    "duration_frames":2,
    "basis":"relative_hazard_motion"
  },
  "postcondition":{"fact":"danger_imminent","equals":"FALSE"},
  "max_frames":3
}
\`\`\`
只有 danger_imminent 为 TRUE 且玩家/危险相对运动置信度超过阈值才执行；否则使用最短 observe 或安全 fallback。

## 2.5 Qwen 3.5 / Qwen 3 VL / Gemma 4 适配

模型名以 Kaggle 离线实际挂载目录/权重 config 为准；不假设模型服务的特定 API 一定存在。三个模型共享同一 Prompt 和 DSL schema，差异只放在 adapter/config。

| 模型 | 适配重点 | 建议解码 | 首轮风险 |
|---|---|---|---|
| Qwen 3.5 | 若权重支持多模态，确认 image token/template 与 chat template；文本模式先编译结构状态 | temperature=0–0.1、top_p=1、max_new_tokens=384；支持 grammar 时用 JSON schema | 不得让模型输出长分析通道；确认 template 不会自动附加 reasoning channel |
| Qwen 3 VL | 视觉输入模板必须使用该 checkpoint 官方 processor；限制总图像 token 与 crop 数 | temperature=0、max_new_tokens=384；JSON grammar / constrained decoding 优先 | 视觉 patch 数可能主导 prefill；先测 1 overview + 2 crop 的 TTFT |
| Gemma 4 | 严格使用对应 checkpoint 的官方 chat template / role marker；不可硬套 Qwen template | temperature=0、max_new_tokens=384；若 grammar 不兼容，先 JSON mode 再本地 schema gate | 拒绝/安全输出要映射成 transport abstain，不能修成动作 |

共同约束：
- **禁长 \`<think>\`**：Prompt 明确要求无 reasoning 输出；服务端关闭可关闭的 reasoning/thinking channel；若模型仍产生 \`<think>\` 或非 JSON 前缀，首个非空白字符不是 \`{\` 时立即判为格式失败，不把思维文本发送给 runtime。
- 不依赖“模型听话”作为约束。优先使用 token-level JSON grammar / constrained decoding，grammar 必须由冻结 schema 生成。
- 如模型引擎不支持完整 JSON Schema，使用受限 JSON grammar，再由 Pydantic v2 / msgspec 做二次校验。
- \`max_new_tokens=384\`，stop 条件为 JSON 完整结束；不允许自由文本尾注。
- \`temperature=0\` 首选；若输出重复/退化，最多对离线开发基准调到 0.1，不按单局分数临时改温度。
- prompt cache 只缓存固定 system prompt 与 schema prefix；动态状态、frame、anchors 不进入跨局错误复用的 cache key。
- VLM 在独立 worker 进程/服务运行，P0 只读取已完成 future；禁止 P0 同步等待。
- 热态 P95 ≤3s 需分别测 prefill、TTFT、decode、队列等待与 JSON 校验；若 P95 超过 3s，缩短图像 token/状态，不得放宽输出长度或 DSL。
- 模型输出一旦 schema 不合法，只允许一次确定性修复：删掉未知键、规范枚举大小写、填入 schema 明确允许的默认值。**不得猜测目标 anchor、补造参数、改写目标或把 UNKNOWN 变 TRUE。** 修复后仍失败即 ABSTAIN。

### 首次 JSON 合规率测试

至少 300 个固定样本（菜单、modal、棋盘、动作危险、鼠标、文本、无字 UI、模糊场景各有覆盖），每模型至少 3 个重复种子/模板变体。报告：
- raw JSON parse pass；
- DSL schema pass；
- skill parameter pass；
- no-coordinate-violation pass；
- fact whitelist pass；
- postcondition completeness；
- total first-pass compliance。

98% 目标必须按所有硬门槛同时通过计算，不能把“JSON 能 parse”叫作合规。

---

# 3. FrameView：1 张缩小全图 + 2 个受控高分 Crop

## 3.1 输入/输出契约

输入：
- 最近 4 帧 JPEG 与 timestamp；
- 可选上一帧轻量灰度/差分；
- OCR boxes（文本、confidence、bbox）；
- ActionLedger 当前帧 pre/post 状态、last_action；
- 既有 anchors 与短时 track；
- viewport 宽高。

输出：
- \`overview\`：全图缩小图（建议长边 384px，保持纵横比）。
- \`crops[0:2]\`：最多两块高分辨率 crop，统一最长边 512px，保留原始 aspect ratio 并附 padding。
- \`anchors\`：最多 32 个语义引用（内部 bbox，不向 DSL 暴露裸坐标）。
- \`crop_reason\`：每块 crop 的闭集原因码。
- \`source_frame\`、\`source_timestamp\`、\`frame_epoch\`、\`crop_hash\`。

FrameView 构建只在 CPU 执行；不能调用 VLM、DINO、GPU 光流或 OCR 重跑。OCR 已有 boxes 复用；若 OCR 未就绪，不阻塞。

## 3.2 纯 CPU 算法预算

目标：在已解码 BGR/灰度视图上，FrameView crop 选择与 ROI resize 的 P95 <3ms（CPU 单线程，320–1920 视口）。这不是包含 JPEG decode/OCR 的端到端预算。建议 OpenCV NumPy 实现，固定内存 buffer，禁用 Python 大循环。

步骤：
1. 取当前帧 1/8 灰度与 1/8 BGR overview；优先复用轻量解码缓存，避免重复 JPEG 解码。
2. 将画面切成 4×4 或 5×5 网格，计算每格：
   - 灰度局部熵（16-bin histogram）；
   - 最近两帧差分率；
   - 边缘密度；
   - OCR 文字密度与文本置信度；
   - 跟踪目标/危险的覆盖率；
   - 相对上一网格点的新颖度；
   - 与当前菜单/模态/棋盘候选区域的重叠。
3. 由规则触发 4 个候选 ROI 集合：\`modal_ambiguity\`、\`static_board\`、\`dynamic_hazard\`、\`ui_navigation\`。
4. 每个候选 ROI 扩张到最小 96×96、最大 55% viewport 面积；裁剪边界 clamp 到图像范围；统一加入 8% padding。
5. 计算 ROI utility，选最高两块，执行重叠惩罚和多样性约束；若第二块与第一块 IoU >0.55，则选下一候选。
6. crop 在原始分辨率 BGR 上切片，再缩放最长边 512；禁止先把全图缩小再放大冒充高分 crop。
7. 返回 crop reason 与 score，记录实际耗时。

## 3.3 候选生成与评分

不依赖游戏 ID、固定颜色、固定坐标或游戏名称。

### 候选 A：菜单歧义 / 弹窗三选一（modal_ambiguity）

信号：
- OCR 文本中出现多个短文本块、问号/选择/升级/继续/确认语义；
- 视觉上出现多个相似大小且同一容器内的交互区域；
- 画面中心/覆盖层出现边界密度突增；
- last_action 后菜单区域发生变化但 gameplay 未确认。

候选 ROI：包含标题、所有选项、说明文本和确认按钮的最小共同父区域。若三个选项分散在不同区域，优先包含选项簇，不只裁一张按钮。

### 候选 B：静态棋盘 / 网格（static_board）

信号：
- 全局运动低；
- 局部边缘密度高、重复几何单元多；
- 区域内规则网格线/重复 tile 边界显著；
- OCR 可能没有任何文本。

候选 ROI：最大规则网格区域 + 周围一圈状态/目标 UI。避免只裁棋盘中心而丢掉计数器或下一步提示。棋盘候选分数在静态场景中提升，但不能仅凭低 motion 判棋盘。

### 候选 C：高速危险（dynamic_hazard）

信号：
- 4 帧间局部差分高、track 速度大、相对距离缩短；
- TTC 或逼近置信度为高；
- 多帧预测不一致/危险新出现。

候选 ROI：玩家候选 + 最近 1–3 个危险候选的联合包围框，扩张到可见运动方向的安全边距。不能只裁危险本身而丢失玩家位置。

### 候选 D：菜单导航 / 滚动 / 多层商店（ui_navigation）

信号：
- OCR 文字密集、列表重复、滚动条/箭头/页码；
- last_action 为 scroll/hover/click 后区域变化；
- 多层卡片/商店分栏。

候选 ROI：当前激活面板 + 相关滚动容器/导航控件。

### Utility

候选区域 i：
\[
U_i =
0.24\,H_i +
0.22\,T_i +
0.18\,O_i +
0.16\,N_i +
0.12\,A_i +
0.08\,R_i
\]
各项先归一化到 [0,1]：
- H：局部熵/边缘结构；
- T：任务相关文字密度与 OCR 置信度；
- O：对象/危险/控件覆盖；
- N：相对上一帧的新颖度；
- A：动作相关性（last_action 影响区域）；
- R：机制相关性（网格重复度、弹窗选项簇、滚动容器）。

对于高速危险，额外加入 \`risk_bonus = min(1, TTC_weighted_urgency)\`；静态棋盘则降低 motion penalty。两块 crop 的联合选择目标：
\[
\max_{i\ne j} U_i + U_j - 0.65\,IoU(i,j) - 0.15\,redundancy(i,j)
\]
若候选不足两块，第二块用 overview 的次高信息区域；不可复制第一块。

## 3.4 <3ms 优化细节

- 网格特征在 1/8 图上计算；候选 ROI 坐标映射回原图仅用于内部裁剪。
- 灰度直方图使用 OpenCV calcHist / bincount；不要逐像素 Python loop。
- ROI 排序最多 25 个候选，NMS 纯 Python 足够。
- BGR crop 仅对最终两个 ROI 做原图切片和 resize。
- 复用上一轮 downsampled gray、OCR boxes、track boxes。
- 禁止在此阶段调用 SIFT、DINOv2、OCR 全图重跑或大模型 saliency。
- P95 超 3ms 时先减少候选数/网格分辨率，不允许减少 overview 或删除危险候选路径。

## 3.5 Crop 选择优先级与冲突仲裁

若同一帧同时有 modal 与 hazard：
1. 若 danger_imminent=TRUE 且可信，crop #1 必须覆盖 player+hazard；
2. crop #2 覆盖 modal options，用于下一步决策；
3. 若危险只是 UNKNOWN，modal_ambiguity 可占 crop #1；
4. 若出现确认级菜单/暂停遮罩，危险实体可能只是背景动画，需降低 hazard 权重；
5. 静态棋盘与商店 UI 同时出现，crop #1 选当前交互焦点/活动面板，crop #2 选全棋盘/库存/目标区。

FrameView 不决定动作，只给 Prompt/skill runtime 提供信息；任何 crop score 都不是事实白名单里的 TRUE。

---

# 4. 10 个三态事实：语义槽位、证据和 UNKNOWN 规则

下表是建议与现有冻结 10-key contract 对齐的**语义槽位**，不是擅自扩充 DSL 的新字段。集成时把 frozen wire key 一对一映射到这些语义名；若冻结契约已有不同命名，以现有 key 为准。

| 语义槽位（建议 canonical alias） | TRUE 证据 | FALSE 证据 | UNKNOWN 典型情况 |
|---|---|---|---|
| \`gameplay_confirmed\` | 多帧 HUD/游戏对象/任务区域持续存在，菜单状态已排除 | 明确处于 title/menu/loading | 画面变化但无法区分子菜单与 gameplay |
| \`modal_present\` | 覆盖层/弹窗容器与选项簇被多证据识别 | 多帧完整画面无 modal 迹象 | 遮挡、裁切、低分辨率 |
| \`target_visible\` | 目标 anchor 在当前或短 TTL 内可定位 | 目标区域完整可见且目标不存在 | 目标可能在屏外/遮挡 |
| \`target_identity_known\` | 文本/图标/brief 与目标语义映射一致 | 目标明确是另一种对象 | 纯图标且无足够上下文 |
| \`input_effect_seen\` | last_action 成功且可观察到相符状态变化 | 动作已确认生效但目标状态未变化 | ok 缺失、dropped/replaced、无可观测后果 |
| \`danger_imminent\` | 相对运动/碰撞区/事件时限满足高置信阈值 | 相关区域可见且风险上界低 | Hero 不确定、相机不可靠、危险遮挡 |
| \`pointer_affordance\` | hover/按钮/拖动把手/滚动容器可见 | 任务与控件完整可见且无指针交互迹象 | 无字图标、pointer capture 未知 |
| \`grid_motion\` | 多次动作呈离散格点状态跃迁 | 连续运动响应明确且无网格量化 | 只观察到一次位移/动作被吞 |
| \`timing_window_open\` | 相位/倒计时/节奏窗口置信度高且当前帧在窗口内 | 可观察到窗口已关闭 | 相位估计过期或低帧率 |
| \`state_transition_seen\` | 动作前后状态节点变化且回执/帧对齐有效 | 动作成功送达但稳定状态未变 | 动作回执失败、观察不足、状态图冲突 |

阈值必须按开发集校准，并记录 precision/recall。任何事实不得仅由 VLM 自述赋 TRUE；VLM 可以建议事实，但 FrameView/ledger/evidence aggregator 决定三态。

---

# 5. Skill Runtime 共通 ABI 与安全规则

## 5.1 DSL 表面 ABI

顶层仍只出现：
- \`call_skill(skill_name, typed_params, postcondition, max_frames)\`
- \`observe_until(condition, max_frames, on_timeout)\`

技能内部可编译成官方动作，但不得将底层 \`sequence\` 直接暴露给 VLM。技能参数采用严格 Pydantic v2 / msgspec schema：\`extra="forbid"\`、枚举闭集、数值范围检查、anchor 引用存在性检查、FrameView epoch 检查。

### 通用 AnchorRef

\`\`\`python
class AnchorRef(BaseModel):
    anchor_id: str
    expected_kind: Literal[
        "button", "text", "entity", "hazard", "resource",
        "grid_cell", "handle", "region", "player_candidate"
    ]
    relation: Literal[
        "self", "center_of", "nearest_to", "inside",
        "edge_of", "same_row_as", "same_column_as"
    ] = "self"
    parent_anchor_id: str | None = None
    min_confidence: float = Field(ge=0.0, le=1.0)
    max_age_frames: int = Field(ge=0, le=8)
\`\`\`

AnchorRef 不包含 x/y。runtime 根据 anchor_id 查 FrameView bbox；若 anchor 缺失、kind 不符、epoch 过期或 confidence 不足，立即 ABSTAIN。

### 通用宏安全对象

\`\`\`python
class MacroGuard(BaseModel):
    max_frames: int = Field(ge=1, le=40)
    ttl_frames: int = Field(ge=1, le=16)
    preconditions: list[FactPredicate]
    postcondition: FactPredicate
    abort_if: list[FactPredicate]
    require_action_ok: bool = True
    release_on_abort: bool = True
\`\`\`

实际 DSL 若已冻结不同字段，以 frozen ABI 为准；此处是 Python 内部对象建议。

## 5.2 50ms sequence 不可撤销前缀规则

- 每个 skill 一次只提交一个有限宏；运行时维护 \`macro_id\`、\`start_frame\`、\`committed_until_frame\`、\`next_step\`、\`plan_version\`。
- 由于已发送的 sequence 前缀不可撤销，任何安全性必须在发送前成立；不能假设后续观察能撤回已排程帧。
- 对高速危险、未知物理、未知碰撞体，默认每次只提交 1–2 帧（50–100ms）动作；观察确认后再续。
- 只有状态稳定、技能模型经过验证、危险 UNKNOWN 且风险上界低时，才允许 4–8 帧短宏；任何 skill 初始不得提交超过 8 帧连续控制。
- 多阶段宏使用“短前缀 + 观测 + 续签”，而不是一次发 40 帧长序列。
- 所有有状态输入显式释放；sequence 结尾必须有空状态释放步骤，不能依赖 10s watchdog。
- 任何新的非-skip Action 会替换当前未完成 program；若希望当前宏继续执行，返回 skip（或 DSL 的 observe_until 在 runtime 侧映射为 skip）。
- last_action.ok=FALSE、dropped/replaced/reload/relaunch、epoch 改变、输入 ledger UNKNOWN、source frame 跳变超过容忍值：立即使宏失效；若按键/按钮可能仍被保持，优先安全释放。
- 同帧 key_down/key_up/pointer move 冲突可能把后续步骤顺延 1 frame；编译器必须按官方 schedule 语义模拟并把最终 end_frame 重新校验。
- postcondition 必须由后续 observation 验证；动作已发送不代表成功。
- 所有技能 CPU 决策目标 P95 <5ms；超过预算降级为最短安全动作或 ABSTAIN，不得在 P0 内调用 VLM。

## 5.3 ABSTAIN 共通门槛

任一条件成立就拒绝动作：
1. 所需 anchor 缺失/过期/置信度低于技能阈值；
2. 关键事实 UNKNOWN，而该技能要求 TRUE；
3. last_action 失败、dropped 或动作时间对齐不可信；
4. 目标/源/目的引用互相冲突；
5. 预计动作窗口短于最小 50ms step，或不可撤销前缀会跨过危险窗口；
6. 当前宏 TTL 到期或 precondition 不再成立；
7. 无法定义可观测 postcondition；
8. 需要猜裸坐标、键位、方向、格子邻接或目标语义；
9. 动作会违反协议 max_keys/max_steps/viewport；
10. 该局计分是单次最佳且动作风险不可恢复时，收益不足以覆盖风险。

ABSTAIN 不是失败：可返回 observe_until（短 TTL）、保留现有 program 的 skip，或让上层 VLM 重新编译。禁止“为了不空过一轮”而随机动作。

---

# 6. 六个新增正交技能 + Hover/Scroll 支撑技能

每个技能都包含：强类型参数、目标引用、<5ms 运行算法、动作前缀、ABSTAIN 门槛和后置条件。以下是 Python 级规格，不改变顶层 DSL 只有 call_skill/observe_until 的约束。

## 6.1 aim_and_fire

### 用途
面向需要瞄准并持续攻击的未知游戏；适用于鼠标指针/方向瞄准 + 独立 fire affordance。不得假设鼠标坐标等于世界瞄准角。

### 参数白名单

\`\`\`python
class AimAndFireParams(BaseModel):
    target: AnchorRef                 # kind=entity/hazard/target
    player: AnchorRef                 # kind=player_candidate
    aim_mode: Literal["pointer_at_target", "face_target", "lead_intercept"]
    fire_control: Literal["primary_button", "known_attack_key"]
    attack_key_id: str | None = None  # must resolve via observed controls affordance registry
    lead_horizon_frames: int = Field(default=0, ge=0, le=8)
    fire_frames: int = Field(default=2, ge=1, le=4)
    max_reaim_error: float = Field(default=0.12, ge=0.01, le=0.5)
    require_target_visible: bool = True
    guard: MacroGuard
\`\`\`

### <5ms 算法
1. 从 AnchorRef 获取 target/player 的内部 bbox center 与 frame age。
2. 若 \`lead_intercept\`，使用最近两次有效 target 相对位移，最多外推 8 帧；不使用未经校准的绝对世界速度。
3. 将目标方向投影为 typed \`AimBearing\`（left/right/up/down/angle_sector），由 control adapter 映射到 pointer anchor 或已知 aim control；Prompt 不接收坐标。
4. 若仅鼠标瞄准，生成内部 pointer target，并用 1 帧 move + 1–2 帧 fire；若鼠标移动与 fire 同帧有调度冲突，拆成两步。
5. 目标/玩家 bbox 变化超过阈值、target age >2 帧或 hazard imminent 时，禁止延长火力前缀。

### 50ms 前缀
- 首次：最多 1 帧瞄准定位 + 1–2 帧射击。
- 若 aim adapter 无法在同一 program 中可靠移动指针与按键，先 move，再下一网格 fire。
- 不默认长按 fire；每次续签最多 4 帧。

### ABSTAIN
- player identity UNKNOWN；
- target identity/visibility UNKNOWN；
- fire control 未从 controls/OCR/动作响应证实；
- pointer capture/aim mapping 未知；
- 目标被遮挡或 lead 预测误差过大；
- action ledger 未知或已被其他宏覆盖。

### 后置条件
\`input_effect_seen=TRUE\` 且满足至少一个：目标/血量/计分/弹药发生与攻击相符变化，或 target hit animation / projectile spawn 被多帧确认。只有发出 fire 不算成功。

## 6.2 drag_throw

### 用途
拖拽、投掷、甩动、弹弓式交互。只适用于可识别 source handle 与 destination/trajectory anchor 的 UI 或物理对象。

### 参数白名单

\`\`\`python
class DragThrowParams(BaseModel):
    source: AnchorRef                # kind=handle/entity/resource
    destination: AnchorRef | None    # kind=region/target/anchor
    motion: Literal["drag_to", "pull_and_release", "flick_toward"]
    button: Literal["left", "right"]
    pull_strength: Literal["low", "medium", "high"] = "low"
    release_frames: int = Field(default=1, ge=1, le=1)
    max_drag_frames: int = Field(default=4, ge=1, le=8)
    guard: MacroGuard
\`\`\`

禁止 DSL 提供裸 pointer x/y。内部根据两个 AnchorRef 的中心与局部 handle 推导拖动轨迹；若游戏需要力度，pull_strength 通过短拖动距离/持续时间离散化，映射只在当前游戏内由探测结果学习，不跨局硬编码像素比例。

### <5ms 算法
- 读取 source/destination bbox，计算向量与距离；
- 使用 3 段最多 8 帧的低阶 Bézier/线性路径（只在 runtime 内部使用）；
- 轨迹每段由 AnchorRef 语义端点约束，坐标不进入 DSL；
- 若目标不在同一 FrameView 或 bbox 置信度不足，ABSTAIN；
- flick_toward 必须有可验证的 release affordance 与已知 pointer button。

### 50ms 前缀
- 先 1 帧 pointer move + button down；
- 中间拖动每次最多 2 帧；
- 最后 1 帧 button up，显式释放；
- 已提交 drag 前缀不可撤销；任何高危险/页面变化会阻止提交下一段，但无法取消已发送段。

### ABSTAIN
- source 非 handle/可拖拽物；
- destination 缺失且 motion 不是已验证 pull_and_release；
- button semantics UNKNOWN；
- 当前 modal 可能拦截拖动；
- 拖动将跨越不可见区域/滚动容器；
- 缺少 release 后置条件。

### 后置条件
source 从原 region 消失/位置关系改变，目标区域出现对象/计数变化，或物理对象轨迹出现与释放相符的变化。只看到鼠标移动不算成功。

## 6.3 grid_step

### 用途
离散网格、回合制移动、推箱子/迷宫等。技能不推断游戏类别，只在 \`grid_motion=TRUE\` 且 cell graph 有效时启用。

### 参数白名单

\`\`\`python
class GridStepParams(BaseModel):
    actor: AnchorRef                 # kind=player_candidate
    direction: Literal["north", "south", "east", "west"]
    steps: int = Field(default=1, ge=1, le=2)
    movement_key_id: str             # resolves from observed control affordance
    expected_cell_relation: Literal[
        "adjacent_empty", "pushable_ahead", "goal_ahead", "unknown"
    ]
    stop_after_first: bool = True
    guard: MacroGuard
\`\`\`

### <5ms 算法
- 使用 FrameView 规则网格候选估计 cell pitch、行列数和遮挡；建立 cell_id 图（内部整数索引，不是 DSL 坐标）。
- actor anchor 映射到 cell_id；目标方向通过 cell adjacency，不使用屏幕向量。
- 若 pushable_ahead，先读取箱子与后继 cell 占用状态；不允许自动连推两步。
- 若一帧输入后没有 grid transition，不能连续重复按键；等待动画/冷却结束后再判断。
- 对动画锁步游戏，使用 state transition 与 action effect，而非固定 200ms 假设。

### 50ms 前缀
- 一次只提交一个方向键，最多 1 个 50ms press；释放显式。
- 等待最多 2–4 帧观察状态变化（observe_until），不能在未知动画阶段堆叠多个方向。
- 第二步必须在新 cell state 确认后重新编译。

### ABSTAIN
- grid_motion != TRUE；
- actor/cell mapping UNKNOWN；
- 下一格占用 UNKNOWN；
- 推箱子时后方支撑格/推后位置未知；
- 方向键可能控制相机而非 actor；
- 上一步动画未结束或 last_action 未确认。

### 后置条件
actor 的 cell_id 与预期相邻关系成立；若 push，则箱子 cell_id 按方向移动且 actor 进入原箱子格。否则动作判为未验证，不能重复发送。

## 6.4 steer_drive

### 用途
非全向车辆、方向盘、车道转向、航向控制。不得把 steer 当作屏幕 x/y 速度。

### 参数白名单

\`\`\`python
class SteerDriveParams(BaseModel):
    vehicle: AnchorRef              # kind=player_candidate/entity
    steering: Literal["left", "neutral", "right"]
    throttle: Literal["coast", "low", "medium", "high"]
    brake: Literal["none", "light", "firm"]
    horizon_frames: int = Field(default=2, ge=1, le=4)
    target_lane: AnchorRef | None = None  # kind=region
    curvature_goal: Literal["reduce", "hold", "increase"] = "hold"
    guard: MacroGuard
\`\`\`

### <5ms 算法
- 从车辆 bbox 朝向、道路/赛道边界 anchors 与连续两次位移估计航向 sector；
- 先识别 steer sign：低风险直线段使用 1 帧小幅转向，再观察轨迹曲率符号；
- 计算车体坐标横向误差（相对赛道局部方向），而非屏幕坐标差；
- 采用 bounded proportional controller：\`steer = clamp(kp*lane_error + kd*heading_error)\`，输出离散 left/neutral/right；
- throttle 默认 coast，只有前方安全且进展可测时增加；
- 估计不确定或 camera motion unknown 时只用相对道路边界，禁用世界速度。

### 50ms 前缀
- 首次识别最多 1 帧转向；
- 已确认控制方向后每次最多 2–4 帧 steering；
- throttle 与 steering 同时组合前先确认 max_keys 与控制语义；
- 不发长直线宏跨越弯道/路口；每个弯道前必须重新评估。

### ABSTAIN
- vehicle anchor 不稳定；
- road/lane boundary 不可见；
- steer sign 未验证；
- 车辆可能正在菜单/碰撞/空中状态；
- 相机运动与车体运动无法分离且没有道路相对几何；
- 前方危险窗口小于宏长度。

### 后置条件
车体相对道路的横向误差下降，或航向/曲率朝目标方向改变，且无碰撞/越界证据。屏幕 x 变化本身不算成功。

## 6.5 platform_jump

### 用途
平台跳跃、跳跃蓄力、短跳/长跳。需要明确地面/平台接触状态，不能把角色垂直位移直接当作跳跃确认。

### 参数白名单

\`\`\`python
class PlatformJumpParams(BaseModel):
    actor: AnchorRef                  # kind=player_candidate
    target_platform: AnchorRef        # kind=region
    lateral_direction: Literal["none", "left", "right"]
    jump_style: Literal["tap", "hold_short", "hold_long"]
    jump_control_id: str              # observed affordance registry
    max_air_frames: int = Field(default=8, ge=1, le=16)
    require_landing: bool = True
    guard: MacroGuard
\`\`\`

### <5ms 算法
- 从 actor bbox 与平台 top-edge anchors 估计 feet contact 与相对高度；
- 估计 actor vertical displacement 的方向和连续性，若相机滚动未补偿则降低 confidence；
- 选择最近可达平台候选，检查横向可达范围与障碍；
- 不计算复杂轨迹优化；只用已辨识的 jump impulse/hold response 参数和 conservative reachability interval；
- tap/hold_short/hold_long 必须是当前局已验证的按压窗口档位，不从其他游戏直接复用物理数值。

### 50ms 前缀
- 起跳初始 press 1 帧；
- 若需要可变跳高，hold_short 最多续 1–2 帧；
- 松键显式空状态；
- 空中横向控制最多 2 帧一续；
- landing 证据出现前不再启动第二次 jump。

### ABSTAIN
- actor/feet anchor UNKNOWN；
- platform top edge 或 landing region 不可见；
- 当前是否 on_ground UNKNOWN；
- jump control mapping 未验证；
- camera scroll 造成垂直位移不可解释；
- 跳跃路径需跨越未知碰撞区域；
- 单次最佳成绩/不可恢复状态下没有足够安全余量。

### 后置条件
actor 与目标平台建立稳定接触（至少连续两帧），或落地状态 fact 变 TRUE；仅达到屏幕高度/跳跃动画不算完成。

## 6.6 phase_timing

### 用途
节奏窗口、摆锤、周期障碍、单键时机、充能/释放。统一用相位和窗口，不按游戏类别分支。

### 参数白名单

\`\`\`python
class PhaseTimingParams(BaseModel):
    phase_source: AnchorRef             # kind=entity/region/text
    action_control_id: str
    action_kind: Literal["tap", "release", "confirm"]
    target_phase: Literal["rising", "peak", "falling", "trough", "open_window"]
    tolerance_frames: int = Field(default=1, ge=0, le=2)
    max_wait_frames: int = Field(default=8, ge=1, le=40)
    guard: MacroGuard
\`\`\`

### <5ms 算法
- 对最近 4–8 个观测的锚点位置/状态变化做一维相位估计；
- 若是周期运动，使用最近峰谷时间差估计周期与方向；若只有 UI 闪烁，则从状态变化边沿估计窗口；
- 估计相位置信度需由至少 2 个完整边沿或明确 UI 状态支持；
- 预测 target_phase 到达帧，扣除已测输入生效延迟；
- 若预计窗口小于 1 帧或预测误差 > tolerance_frames，ABSTAIN；
- 不能把 VLM 的“看起来快到了”当作相位事实。

### 50ms 前缀
- 等待阶段不替换现有有效 program；用 skip 保持程序；
- 到窗口前 1 帧提交 tap/release；
- 单次动作 1 帧，除非已证明游戏需要 2 帧；
- 动作后 observe_until 检查 phase transition；不允许长按跨越窗口。

### ABSTAIN
- 周期估计样本不足；
- phase source 被遮挡/识别不稳定；
- input latency 未知且窗口窄；
- phase prediction error 超容忍；
- action schedule 会被同帧冲突顺延出窗口。

### 后置条件
出现目标 phase 的状态边沿/计分/目标进度变化，且 action effective frame 落在预测窗口内。仅动作回执 ok 不算命中窗口。

## 6.7 hover_and_scroll（共享支撑技能，不计入六个扩展技能）

### 用途
hover affordance、tooltip、列表滚动、商店多层菜单、滚轮翻页。用于在点击前揭示隐藏语义，尤其适合零文字 icon menu。

### 参数白名单

\`\`\`python
class HoverAndScrollParams(BaseModel):
    target: AnchorRef                   # kind=button/region/text
    operation: Literal["hover", "scroll_up", "scroll_down", "hover_then_scroll"]
    scroll_extent: Literal["small", "medium"] = "small"
    hover_observe_frames: int = Field(default=2, ge=1, le=4)
    expected_reveal: Literal["tooltip", "highlight", "page_change", "none"]
    guard: MacroGuard
\`\`\`

### <5ms 算法
- 将 target anchor bbox 中心作为内部 pointer aim；若目标是 region，选择最近可交互子锚点；
- hover 时只移动指针，不点击；观察 tooltip/highlight/text 变化；
- scroll 仅在识别到 scrollable container、滚动条或页面内容位移后执行；
- 滚动方向按当前列表/容器语义映射；滚动幅度 small 首选；
- 监控 pointer 是否靠近 viewport edge，边缘风险高时优先回到安全 interior anchor，防止意外 camera pan。

### 50ms 前缀
- hover move 1 帧，之后 observe_until 2–4 帧；
- scroll 一次 small step，必须观察内容是否改变；
- hover_then_scroll 必须先验证 hover target 是滚动容器；
- 不将 hover 和 click 合并成不可撤销长宏。

### ABSTAIN
- target anchor 不稳定；
- scrollable container 未确认；
- pointer 当前状态 UNKNOWN；
- hover 会触发破坏性操作或立即购买；
- 目标接近边缘且相机滚动语义未知。

### 后置条件
tooltip/highlight 语义出现，或列表首尾内容/scroll offset 发生可见变化；单纯 pointer 移动不算成功。

---

# 7. 十款新盲区地狱游戏前瞻检查

| 场景 | 现有技能覆盖 | 架构风险 | 最小补充 |
|---|---|---|---|
| 肉鸽三选一暂停弹窗 | FrameView modal crop + activate_target + observe_until | 选项效果语义未知，盲点第一项会永久改变 build | FrameView 增加 option_group_id、option_text/icon_caption、selected_state；事实补 modal_present 与 target_identity_known 的可靠证据 |
| 卡牌构筑 + 结束回合 | activate_target、drag_throw、hover_and_scroll | 卡牌拖放、手牌排序、回合结束不可逆；状态需区分手牌/费用/堆/弃牌 | 增加 card_zone、card_cost、resource_available、turn_phase、end_turn_affordance；如 10 facts 已满，放进 typed anchor metadata，不增加 fact key |
| 推箱子 | grid_step | 箱子推入死角是不可逆状态，单步局部安全不等于全局可解 | FrameView cell occupancy、crate_anchor、goal_anchor、deadlock_pattern；技能加入 bounded reachability / reverse-push dead-square test |
| 三消 | grid_step + drag_throw | 连锁消除和交换是否合法需要棋盘状态/匹配检测 | 增加 tile_kind（视觉聚类 ID，不是 RGB 硬编码）、swap_pair、match_result、cascade_pending |
| 贪吃蛇 | reactive_move + grid_step | 身体占用是动态拓扑；最短路径可能把蛇头引入自身身体 | 增加 ordered_body_cells、heading、growth_pending、tail_vacates_frame；grid_step 使用短期占用预测 |
| 打砖块 | aim_and_fire / steer_drive | 反弹预测依赖墙/砖/球速度；错误长宏导致漏接球 | 增加 ball_velocity_confidence、paddle_span、collision_event、time_to_intercept；FrameView hazard crop 必须包含球与挡板 |
| 滚轮翻页 + 双层菜单商店 | hover_and_scroll + activate_target | 滚动容器与页面滚动混淆，上一层按钮引用在子层失效 | anchor 增加 scroll_container_id、parent_panel_id、z_order、page_generation；动作后旧 anchor 全部过期 |
| 多段对话跳过 + Shift 组合键冲刺 | phase_timing + reactive_move | 同一个键在对话/游戏状态语义不同；Shift+方向组合可能有冲突/持续状态 | 增加 control_context_id、key_chord_id、dialogue_page_index、skip_affordance；ActionLedger 必须记录 key chord 和 pre/post input |
| 像素艺术噪点 | FrameView + aim/track | 熵和边缘密度会把噪点误判为高信息区域；OCR 可能碎片化 | 增加 temporal_consistency、component_persistence、pixel_art_scale、OCR token merge confidence；Crop utility 降低单帧熵权重 |
| 零文字纯图标无字菜单 | hover_and_scroll + activate_target | 语义无法从 OCR 得到；图标可能多义且缺少 tooltip | 增加 icon_cluster_id、hover_reveal、neighbor_relation、state_delta_after_probe；无 tooltip/效果证据时必须 UNKNOWN/ABSTAIN |

## 7.1 三个架构级盲区（最危险）

### 盲区 A：纯图标、无文字、无 hover 反馈的菜单

这是现有“VLM 编译 + 10 个三态事实”最难的 OOD：图标语义可多义，且没有 OCR/tooltip。模型可能输出看似合理但不可证伪的猜测。

最小补充：
- FrameView anchor metadata：\`icon_cluster_id\`（局部视觉聚类 ID）、\`neighbor_relation\`、\`state_delta_signature\`；
- 事实白名单优先将 \`target_identity_known\` 保持 UNKNOWN；不增加“图标是什么”自由文本事实。
- 新增低风险 \`probe affordance\` 不是 DSL 新 operation：通过现有 hover_and_scroll/observe 技能做一帧 hover，观察 highlight/state delta；若无反馈，交给 VLM 多 crop 语义判断，仍不确定则 ABSTAIN。
- 不允许用固定 RGB/图标模板对公开游戏特化。

### 盲区 B：需要全局可解性证明的推箱子/蛇身/卡牌构筑

局部 reactive skill 可能每一步都“合法”，但几步后进入不可解状态。仅靠 10 个三态事实无法表达完整拓扑、资源约束和依赖图。

最小补充：
- FrameView 的 typed state payload（不是新增事实）：\`grid_graph\`、\`occupied_by\`、\`goal_cells\`、\`dead_squares\`、\`ordered_body_cells\`、\`resource_vector\`、\`turn_phase\`。
- 在 skill runtime 增加小型 bounded search：推箱子 reverse-push dead-square 检查；蛇身 2–4 步占用预测；卡牌费用/回合阶段合法性检查。
- 搜索只在小状态空间 CPU 执行，节点预算固定（例如 2,000 expansions / 2ms）；超预算返回 UNKNOWN，不阻塞 P0。
- 不把 oracle 解答或隐藏地图注入在线 FrameView。

### 盲区 C：长序列状态机 + 不可逆操作组合（卡牌结束回合、商店购买、对话跳过/冲刺）

动作本身可能无危险，但错误上下文会使它不可逆；旧 anchor 也可能在滚动/切页后指向另一个控件。

最小补充：
- Anchor 增加 \`page_generation\`、\`parent_panel_id\`、\`scroll_container_id\`、\`z_order\`。
- FrameView 增加 \`control_context_id\`（dialogue/menu/gameplay/shop）作为内部 typed metadata；不必占用 10 个三态事实名额。
- Skill 参数增加 \`commit_class\`（reversible / costly / irreversible）仅作 runtime 内部标签，不增加 DSL operation。
- 结束回合/购买/丢弃/跳过对话必须要求双重证据：正确 context TRUE + 目标 affordance identity TRUE；否则 ABSTAIN。
- 任意滚动、弹窗、页面转换都会递增 page_generation，旧 anchor 自动失效。

## 7.2 最小 FrameView 补充字段优先级

不增加 DSL 顶层 operation，不扩张 10 个 fact wire keys；先把以下 metadata 作为 FrameView 内部 typed fields：

P0：
- \`frame_epoch\`, \`source_frame\`, \`source_timestamp\`, \`page_generation\`
- \`anchor_id\`, \`anchor_kind\`, \`parent_panel_id\`, \`z_order\`, \`age_frames\`, \`confidence\`
- \`scroll_container_id\`, \`option_group_id\`, \`selected_state\`
- \`control_context_id\`, \`action_provenance\`, \`last_action_effect\`

P1：
- \`grid_graph\`, \`cell_occupancy\`, \`goal_cells\`, \`dead_squares\`
- \`ordered_body_cells\`, \`growth_pending\`, \`turn_phase\`, \`resource_vector\`
- \`card_zone\`, \`card_cost\`, \`resource_available\`
- \`ball_velocity_confidence\`, \`paddle_span\`, \`collision_event\`
- \`icon_cluster_id\`, \`neighbor_relation\`, \`hover_reveal\`, \`state_delta_signature\`
- \`pixel_art_scale\`, \`component_persistence\`, \`ocr_merge_confidence\`

若 FrameView 需要保持极小，P1 可按 skill lazy payload 加载，不必每个决策都序列化。

---

# 8. Python 模块拆分与接口建议

建议目录：

\`\`\`text
src/ggc/
  prompt/
    system_prompt.txt
    serializer.py
    examples.py
    adapters.py
    constrained_decode.py
    repair.py
  frameview/
    builder.py
    crop_selector.py
    anchors.py
    facts.py
    models.py
  dsl/
    schema_v1.py           # import/derive frozen Phase-0 schema; no duplicate drift
    validator.py
    compiler.py
  skills/
    base.py
    observe.py
    activate_target.py
    reactive_move.py
    aim_and_fire.py
    drag_throw.py
    grid_step.py
    steer_drive.py
    platform_jump.py
    phase_timing.py
    hover_and_scroll.py
    registry.py
  runtime/
    plan_cache.py
    macro_guard.py
    scheduler.py
    action_compiler.py
    safety.py
\`\`\`

接口：

\`\`\`python
class FrameViewBuilder:
    def build(self, obs: Observation, ledger: ActionLedger) -> FrameView:
        ...

class CompactStateSerializer:
    def serialize(self, view: FrameView, budget_tokens: int = 450) -> str:
        ...

class PromptCompiler:
    def submit(self, view: FrameView) -> Future[CompileResult]:
        """Async only. Never awaited from Agent.step()."""
        ...

class DSLValidator:
    def validate(self, raw: bytes, view: FrameView) -> ValidatedPlan | Abstain:
        ...

class Skill:
    name: ClassVar[str]
    param_model: ClassVar[type[BaseModel]]
    def preflight(self, params, view, ledger) -> GuardResult: ...
    def propose_prefix(self, params, view, ledger) -> ActionPrefix | Abstain: ...
    def verify_postcondition(self, params, view, ledger) -> VerifyResult: ...

class SkillRuntime:
    def tick(self, plan: ValidatedPlan, view: FrameView, ledger: ActionLedger) -> Action:
        ...
\`\`\`

### 8.1 强类型/注册器约束

- Skill registry 在 Agent.__init__ 时构建并冻结；运行中不允许模型注册新技能。
- 每个 skill 的参数 model 必须使用 \`extra="forbid"\`。
- DSL validator 对未知 skill、未知 enum、未知 anchor、过期 anchor、非法 max_frames 一律拒绝。
- 内部坐标只允许在 FrameView cropper 与 GGA Action adapter 内存在；禁止进入 LLM prompt、DSL JSON、日志摘要或跨局 SkillCard。
- 日志记录 anchor_id 和 semantic relation，不记录可被误当作固定路线的原始绝对坐标。
- SkillCard 跨局保存机制与适用条件，不保存具体关卡 cell_id、菜单坐标、目标像素位置。

### 8.2 延迟与资源预算

| 路径 | P95 目标 | 是否阻塞 Agent.step |
|---|---:|---|
| FrameView crop select | <3ms | 是（必须满足） |
| compact serializer | <1ms | 是 |
| DSL validate / repair | <1ms（异步 worker 可更慢） | 否，除非已有完成结果 |
| skill preflight + prefix compile | <5ms | 是 |
| main VLM compile | 热态 ≤3s | 否 |
| OCR async poll | <0.5ms | 是 |
| anchor/fact update | <2ms | 是 |

GPU 预算遵循“不填满 96GB”的原则。VLM 图像 token 和 KV cache 需按实际 checkpoint 测量；多个 VLM 不因显存足够就默认同时常驻。Qwen/Gemma 的量化、processor、chat template、grammar 支持必须离线验证。

---

# 9. Phase 1–2 实施顺序与 Kill Criteria

## Phase 1（先建立编译闭环，不让它接管动作）

1. 从 Phase 0 冻结 schema 自动生成 system prompt 的 DSL 部分、grammar 与 validator。
2. 实现 CompactStateSerializer，确保 10 个事实严格三态。
3. 实现 FrameView overview + 2 crop，CPU P95 <3ms。
4. 三个模型分别跑 300+ 固定样本 JSON 合规测试。
5. 所有模型输出只进入 shadow plan log，不执行。
6. 比较首次合规率、完整合规率、热态 P95、token 数、anchor 引用错误率。

**Phase 1 Kill Criteria**
- 首次完整 JSON 合规 <98%：不接 runtime；
- 任意裸坐标/未知 DSL op：该模型适配器阻断；
- P95 编译 >3s：缩短输入/视觉 token 或换模型，不放宽 schema；
- Crop P95 >3ms：优化 CPU 算法，不删危险/弹窗候选；
- UNKNOWN 被错误转 TRUE/FALSE：立即阻断整个 pipeline。

## Phase 2（技能执行与宏证明义务）

1. 先接入原有 observe / activate_target / reactive_move 的 typed ABI。
2. 新增 aim_and_fire、drag_throw、grid_step、steer_drive、platform_jump、phase_timing。
3. hover_and_scroll 作为共享支撑技能。
4. 所有技能先在 Forge + 公开练习游戏 shadow mode 输出动作建议，不执行。
5. 每个技能独立做前置条件、后置条件、ABSTAIN、sequence prefix、TTL 与回执故障测试。
6. 只有单技能通过后才允许组合 option；禁止一次性开启全部技能。

**Phase 2 Kill Criteria**
- 任何技能在 UNKNOWN precondition 下发出不可逆动作：P0 blocker；
- 宏没有显式 release 或超出 8 帧初始预算：拒绝；
- action_effect_rate 不高于 one-step baseline：不推广；
- 最差 10% 得分下降 >5%：禁用该技能族；
- skill P95 >5ms：先优化或降级；
- 无法验证 postcondition 的技能只允许 shadow mode。

## 72 小时最小实验

| 时间 | 交付 | 对照 |
|---|---|---|
| 0–12h | Prompt + schema grammar + 3-shot | unconstrained JSON vs constrained |
| 12–24h | 1 overview + 2 crop | overview only / fixed crops |
| 24–48h | 3 existing + 2 new skills shadow | one-step baseline |
| 48–60h | 7 skills + hover support in Forge | per-skill ablation |
| 60–72h | 10 blind archetype audit + error analysis | base vs mutated / OOD family holdout |

样本必须按生成器家族拆分；相邻帧不能跨 train/test。Forge oracle 只用于离线评测，不注入线上 FrameView。

---

# 10. 最终决策

**主线**：受限 DSL 编译 + 运行时可验证技能 + 事件驱动 FrameView。  
**不做**：在线大模型训练、自由 Python 生成、裸坐标动作、长宏盲执行。  
**优先防御的盲区**：纯图标无字菜单、全局可解性依赖（推箱子/蛇/卡牌）、长状态机下的不可逆操作。  
**最小新增 metadata**：page_generation、parent_panel_id、scroll_container_id、option_group_id、control_context_id、action_provenance、grid_graph/occupancy、ordered_body_cells、resource_vector、icon_cluster_id。  
**冻结保护**：不增加 DSL operation、不增加第 11 个事实、不放宽强类型、不让模型输出 x/y。

最终 GGC 不是“VLM 选一个技能然后祈祷”，而是：

\[
\boxed{
\text{FrameView}
\rightarrow
\text{Typed Facts}
\rightarrow
\text{Constrained DSL}
\rightarrow
\text{Preflight}
\rightarrow
\text{Short Irreversible Prefix}
\rightarrow
\text{Postcondition Proof}
}
\]

任何一步证据不足，系统就 ABSTAIN。可执行性和可证伪性优先于看起来聪明。
