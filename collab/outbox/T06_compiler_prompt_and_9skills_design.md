# T06：Phase 1–2 核心软实力设计——主 VLM 编译 Prompt/Crop 策略 + 9 大正交 P0 技能白皮书

> 请遵循 `collab/PROTOCOL.md`：
> - **交付路径**：新建 `collab/reviews/R07_6pro_compiler_prompt_and_skills.md`（提 PR 或导出独立 `.md` 放进 `collab/inbox/`），网页聊天回复 ≤ 15 行。
> - **定位**：此时 Codex (`gpt-6.2-sol`) 正在本地全速落地 Phase 0 全部 8 刀修补与真官方 20 FPS 锁步裁判。请你提前完成 Phase 1–2 最吃设计品味的软核心，确保 Phase 0 一过门禁，工程侧即可无缝装配！

---

## 1. 已冻结的 `ggc_dsl_v1` 强校验契约（你设计的 Prompt 必须 100% 严格服从）

我们已落地并强化了 `src/game_compiler/dsl.py`：
- 顶层仅允许：`schema_version` (`"ggc_dsl_v1"`), `plan_version` (`1..100000`), `ttl_frames` (`4..120`), `primary`, `fallbacks`（最多 2 个）。
- 每个 Option 仅允许：`option_id`, `goal` (`<=96 chars`), `preconditions`, `invariants`, `steps` (`1..4` 步), `postconditions`, `abort_conditions`, `ttl_frames` (`4..120`), `max_calls` (`1..12`)；且 `postconditions` 与 `abort_conditions` 不能同时为空；总谓词数 `<= 32`。
- 每步 `op` 仅允许 `call_skill` 或 `observe_until`（`max_frames` `1..8`）：
  - `observe_until` 必须带 `args.wait_fact`（来自注册事实白名单），不得带 `skill_id` / `target_handle`。
  - `call_skill` 禁止传原始 `x / y` 像素坐标，必须通过带世代与过期的 `target_handle` 或强类型白名单参数调用技能。
- 注册事实白名单（三态 `TRUE / FALSE / UNKNOWN`）：
  `gameplay_confirmed`, `hazard_imminent`, `plan_failed`, `target_resolved`, `target_visible`, `scene_changed`, `running_program_safe`, `hero_locked`, `bought`, `done`。
- 首批 3 个核心技能：`observe` (`max_commit_frames`), `activate_target` (`button`, 必带 `target_handle`), `reactive_move` (`safety_margin`, `max_commit_frames`, `key_hint`, `avoid_hazard`)。
- Kaggle RTX Pro 6000 (96 GB) 已确认可离线挂载的 3 大开源旗舰 VLM：`qwen-lm/qwen-3-5`（稀疏 MoE 多模态 Agent RL）、`qwen-lm/qwen-3-vl`、`google/gemma-4`（26B A4B MoE / 31B Dense）。

---

## 2. 请你完成以下 4 个高 ROI 实战设计（直接可抄进代码）

### 任务 A：主 VLM 编译器的「零废话」System Prompt + 受控 3-Shot 模板
- 面向 **Phase 1 门禁（200 条请求首次 schema 合规 ≥ 98%、有效目标语义正确率 ≥ 90%、热态完整编译 p95 ≤ 3 s、单次输出 ≤ 384 tokens）**；
- 写出可直接粘贴进 Python 的极简 System Prompt + 紧凑状态序列化格式（JSON/key-value，省视觉与文本 token）+ 3 个覆盖不同题材的极短 Few-Shot 样例（1. 菜单/弹窗点击 `activate_target`；2. 高速躲避/移动 `reactive_move`；3. 信息不足保守观察 `observe_until`）；
- 给出针对 **Qwen 3.5 / Qwen 3 VL / Gemma 4** 关闭冗余思维链（禁用长 `<think>` 拖垮 3s 红线）与 Grammar / Guided JSON / JSON-repair 的工程落地方案（区分引擎原生约束解码 vs 轻量无副作用修复，绝不放行非法语义）。

### 任务 B：「1 缩小全图 + 2 受控高分 Crop」通用视觉裁剪策略（纯 CPU < 3 ms）
- 严禁针对公开 4 游戏硬编码区域；
- 给出通用的 **2 块 Crop 自动选择算法**：在不同阶段（菜单歧义、静态棋盘/商店/三选一弹窗、高速动作危险、回合探索）如何从 `NeuralVirtualMod` + `OCRBox` + 显著变化区自动选出信息密度最高的 2 块 Crop，并控制总视觉 token 在低延迟预算内（适配 `p95 ≤ 3 s`）。

### 任务 C：把武器库从 3 个技能扩满到 9 大正交技能的 P0 规格书（供 Phase 2–3 直接编码）
- 现有 3 技能：`observe`、`activate_target`、`reactive_move`。
- 请为以下 **6 个扩展正交技能** 逐一给出：① 强类型 DSL 参数白名单（零裸坐标）；② 纯 CPU `< 5 ms` 确定性控制算法与 50 ms `sequence` 编译规则（含不可撤销前缀与显式释放）；③ 严格 `ABSTAIN` 门槛（什么证据缺失时绝不能乱发键）；④ 对应可观测后置条件：
  1. `aim_and_fire`（鼠标提前量瞄准 + 按住/点射开火 + 移动走 A）
  2. `drag_throw`（鼠标拖拽蓄力抛物线 / RTS 框选 / 拖拽出牌）
  3. `grid_step`（动画锁帧感知离散格步进 / 迷雾探索 / 推箱子防撞墙）
  4. `steer_drive`（车体相对转向坐标系 + 油门刹车 / 第一人称视角转向）
  5. `platform_jump`（重力抛物线 + 可变长按时长控制跳高 + 落点）
  6. `phase_timing`（50 ms 精度单键/双键周期卡点，如摆锤/节奏） + `hover_and_scroll`（悬停读隐藏上下文提示 / 滚轮翻页缩放）

### 任务 D：对 `S21–S30`（6 大隐藏游戏盲区）的前瞻性破局检查
- 我们正并行让 Grok/Composer 铸造 10 款留出盲测游戏（肉鸽三选一暂停弹窗、卡牌构筑+结束回合、推箱子、三消、贪吃蛇禁180°反向、打砖块、滚轮翻页+双层菜单商店、多段对话跳过+Shift组合键冲刺、高噪点像素艺术字、零文字纯图标无字菜单）。
- 请检查：**我们这套 `GGC` 编译器 + 上述 9 大技能 + `UUBR`，面对这 10 种地狱机制时，哪 2–3 种仍然存在架构级盲区？提前在 DSL 事实白名单或 `FrameView` 里补什么最小字段就能一次兜住？**

---

请直接交付可落地的工程规格，不要泛泛概念，越具体、越能直接转成 Python 代码越好！
