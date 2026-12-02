# T08 — 新会话全仓深度红队审计（Wave 8–9 + Game Factory）与 Kaggle GARC 夺冠级「疯狂幻想」架构任务书

- **接收方**：ChatGPT 6 Pro（全新会话 — 首席红队审计师 + 第一性原理夺冠架构师）
- **协作协议**：请严格先遵守 [`collab/PROTOCOL.md`](../PROTOCOL.md) 第 0 节（**先读代码库铁律**）与第 2 节（**PR 交付 + 网页聊天 ≤ 15 行**）。
- **交付路径**：请提交 PR 到 `collab/reviews/R09_6pro_w9_audit_and_moonshot.md`（可按需拆分为 `R09a_w9_redteam_audit.md` + `R09b_championship_moonshot.md`，**本轮默认仅提交评审与架构文档，不改 `src/` 与 `data/`**）。
- **基线提交**：请先读取 GitHub `XDE10/generalist-gaming-agent` 最新 `main` 的 commit SHA 并在报告顶部注明（本任务书写于 `2da578b` 之后）。

---

## 0. 强制冷启动阅读清单（请先读真实代码再下任何结论！）

因为你是**全新会话**，请按以下顺序先通读仓库真实代码与实测证据，再开始写审计与脑暴：

### Tier 0 — 硬红线与历史背景（必读）
1. `docs/PROTOCOL_FACTS.md` — Kaggle GARC 比赛不可违反的硬红线
2. `collab/PROTOCOL.md` — 协作与交付规范
3. `collab/reviews/R08_6pro_w6_audit_and_scoring_leap.md` — 上一轮 6 Pro 红队审计与 6 项 P1/P2 建议（核对 Wave 7–9 落地完成度）
4. `docs/KAGGLE_BLACKWELL_RUNBOOK.md` — Blackwell RTX PRO 6000 96 GB 实测与提交运行手册
5. `docs/OPUS55_WAVE9_CHAMPIONSHIP_BLUEPRINT.md`（818 行 / 63.5 KB）— Opus 5.5 Max 刚完成的完整夺冠蓝图（含 CPG、Arbiter/HarmMonitor、Attributor、SoM、vLLM 子进程、A3 角色置换消融、G0–G6 Kill Gates，请批判性审查并与真实代码交叉核对！）
6. `game_factory/README.md` + `game_factory/catalog_audit.json`（头部统计）— PR #6 游戏目录与验证框架

### Tier 1 — Wave 8 & Wave 9 核心源码（逐行精读，重点查接线、状态机与漏洞！）
1. `src/chimera_agent.py`（578 行）— 主循环、状态重置、`GameMemory/RunMemory`、`OnlineCausalIdentifier`、`BestScoreRunManager`、gameplay OCR
2. `src/game_compiler/controller.py`（532 行）— `_PlanInbox`、D1–D9 漏斗计数、`_step_cpg_policy`、安全门禁与 `program_lease`
3. `src/game_compiler/policy_engine.py`（878 行）— `ggc_policy_v2` / Compiled Policy Graph (CPG) 校验器、6 类 20 FPS 通用闭环执行器、`compile_heuristic_policy`
4. `src/game_compiler/identify.py`（271 行）— 60 秒在线因果辨识树 `OnlineCausalIdentifier`
5. `src/game_compiler/memory.py`（200 行）— `GameMemory` / `RunMemory` / `BestScoreRunManager`（跨重开保留 vs 跨游戏清空 `F13` 隔离）
6. `src/neural_virtual_mod.py`（880 行）— `<1.5 ms` CPU 动目标追踪 + `StaticProposal` 静态对象/UI 提议 + 64-bit `scene_hash`

### Tier 2 — 证据链、编译器、评测与离线打包（按需交叉核验）
1. `src/game_compiler/evidence.py`（57 行）+ `src/game_compiler/facts.py`（41 行）+ `src/game_compiler/evidence_extractor.py`（911 行）+ `src/game_compiler/frame_view.py`（600 行）
2. `src/game_compiler/compiler.py`（1303 行）+ `src/game_compiler/macro.py`（305 行）+ `src/game_compiler/skills.py`（604 行）+ `src/game_compiler/progress.py`（514 行）
3. `src/game_forge/runner.py` + `src/game_forge/lockstep_adapter.py` + `scripts/ggc_blackwell_bench.py` + `scripts/build_submission_bundle.py` + `submission/agent.py`

---

## 1. 比赛硬边界与当前已验证项目全景（事实与未验证项严格区分）

### 1.1 比赛硬边界（不可妥协）
- **赛题**：Kaggle Generalist Gaming Agent (GARC) — **32 款完全未知的 HTML5/JS 浏览器游戏**，单游戏 **10 分钟虚拟时间（12,000 帧 @ 20 FPS 虚拟锁步）**，评分指标为各游戏 `bestScore` 归一化后汇总。
- **算力与环境**：**单张 NVIDIA RTX PRO 6000 Blackwell（96 GB 显存）**，**全程断网（Internet OFF）**，总墙钟时间 **≤ 9 小时**（平均 ≤ 16.8 分钟/游戏，需留足余量）。
- **控制与实时性**：200 ms 决策网格（4 帧/格），支持 50 ms 粒度 `sequence` 动作序列 + `skip`，主线程下网格红线 `< 130 ms`（当前 P95 仅 ~33–45 ms）；**单个 `Agent` 实例连续跑完 32 款游戏**（跨游戏零状态泄漏）。
- **合规红线**：`data/` 零改动；严禁针对任何具体游戏名/ID/固定像素或路线做硬编码；所有提交物必须 100% 离线确定性可复现。

### 1.2 自上次 R08 之后已完成的工程与实测事实（100% 实证）
1. **Wave 7（`632e168`）+ Wave 8（`bca9a45`）落地了 R08 的全部 6 项 P1/P2 建议**：
   - `evidence_extractor.py`（CPU P95 `1.10 ms`）、`NumericHUDTracker`、`SkillPortfolioBandit`、`evidence.py`（TTL）、`facts.py`（Canonical `FACT_REGISTRY`）、低频异步 gameplay OCR、Blackwell 视觉 token 硬上限 `≤4096` + 原生 `BF16/FP8` + 分模型断点续跑、4-arm `ReplayCompiler` + 95% paired bootstrap CI、`capture-forge-modal` 修复（弹窗语料从 `2 -> 12` 覆盖全 5 类弹窗原型）。
   - **Wave 8 云端消融暴露的关键死结**：在 `blindspot S21–S30`（360f, 60 eps）上，`1,760/1,760 (100%)` 命中、`FP=0`，但 `plans_started=3, macro_aborts=2, macro_completions=0, compiler_vs_rule=0.00000`——证明**旧版 4 步开环宏的占空比天花板（≤4.3%）叠加 `controller.tick` 多处静默丢弃，导致编译器几乎无法改变实局行为**。
2. **Wave 9（`4a87673`）落地第一版闭环 `ggc_policy_v2` (CPG) 架构**：
   - 新增 `policy_engine.py`（纯 NumPy CPG 校验器 + 6 类 20 FPS 闭环执行器 + `compile_heuristic_policy`）、`memory.py`（`GameMemory/RunMemory/BestScoreRunManager`）、`identify.py`（`OnlineCausalIdentifier`）、`neural_virtual_mod.py` 的 `StaticProposal` + `scene_hash`、`controller.py` 的 `_PlanInbox` + D1–D9 漏斗 + 取消 `HIGH` 紧急度清空 epoch + `evidence_probe` 改 `hold = max(1, min(3, cadence - 1))`；修复 `action_effect` vs `action_effects` 单复数统计 bug；加入每局 `action_hash`。
   - 离线确定性提交包 `submission.zip`（Wave 9，26 文件，`bundle_sha256 = 2041b586...`）已通过仓库外隔离断网 + 官方 API 1.3 Loader + RapidOCR OpenVINO 预热验证。
   - 本地 `unittest` 当前共 **260 项测试**：258 通过、1 可选浏览器 smoke 跳过、1 项 CPU 负载敏感计时测试偶发超时（`test_select_scored_crops_cpu_p95_under_3ms` 在高负载 Windows 上测得 10.71 ms vs 3 ms 阈值）。
3. **Wave 9 双 Colab 云端真锁步实测结果（最新刚出炉，核心诊断证据！）**：
   - **Blindspot S21–S30（600f = 30s，60 eps，0 失败，Colab-A）**：**首次实现确定性 `Compiler > Rule` 正增益且 0 负回撤！**
     - `policy_engine_proposals = 728`、`plans_started = 14`、`macro_aborts = 14`、`action_effects = 9`、`action_hash_diff = 17/20`
     - `W / T / L = 5 / 15 / 0`，`paired_mean_delta = +0.005056`，`worst_10% = 0.0`：
       - `s21_survivor_draft (m=0)`：Rule `6 ->` Compiler **`24` (+4.0x)**
       - `s21_survivor_draft (m=1)`：Rule `6 ->` Compiler **`26` (+4.3x)**
       - `s22_sigil_deck (m=1)`：Rule `0 ->` Compiler **`12`**（破零分）
       - `s26_prism_paddle (m=0)`：Rule `0 ->` Compiler **`100`**（破零分）
       - `s26_prism_paddle (m=1)`：Rule `0 ->` Compiler **`76`**（破零分）
     - 稳定性：`next_grid_hit_rate = 100.0%`（2,960/2,960）、`FP = 0`、`p95_step_ms = 33.1 ms`（仅比 Rule 多 `1.1 ms`）。
   - **Eight 长视野（1200f = 60s，24 eps，0 失败，Colab-C）**：**暴露出关键的生存回撤与漏斗瓶颈！**
     - `policy_engine_proposals = 778`、`plans_started = 38`、`action_effects = 6`、`action_hash_diff = 8/8`
     - `W / T / L = 1 / 5 / 2`，`paired_mean_delta = -0.018647`，`worst_10% = -0.1500`：
       - `s06_four_rail (m=1)`：Rule `155 ->` Compiler **`201` (+46)**
       - `s03_keel (m=0)`：Rule `23 ->` Compiler `22` (`-1`)
       - `s03_keel (m=1)`：Rule `47 ->` Compiler **`23` (`-24`, `-0.1500`)**
       - **极关键异常指标**：`gameovers` 从 Rule 的 `4` 暴涨到 Compiler 的 **`15`**（在 Blindspot 600f 上也是 `1 -> 15`！）；同时单局样本显示 `no_actionable_evidence = 175`、`cpg_lease_rejected = 5`、`macro_completions = 0 / macro_aborts = 14`！
4. **Game Factory PR #6（`2da578b`）+ 刚建完上云的 210 款多样化测试游戏池（`mydrive:gga_game_pool/`）**：
   - 仓库内已有 273 条去重清单（`game_factory/catalog.csv`）、5 款浏览器验通新游戏（`pulse` + `S31–S34`）以及现有 30 款 Forge（`S01–S30`）。
   - 仓库外（`.gitignore` 的本地池 + 已同步至 Google Drive `mydrive:gga_game_pool/` 供 Colab 挂载压测，**绝不混入提交包**）已备齐 **210 款 HTML5/JS 游戏**：
     - 35 款真实开源浏览器游戏（`GameWorld-Games`：`2048`、`Chrome Dino`、`Flappy Bird`、`Pac-Man`、`OvO`、`GeoDash`、`Edge Surf`、`Breakout`、`Doodle Jump`、`Hextris`、`Rocket League 2D` 等）
     - 62 个真实开源 js13k 入口（`alexchilton/gga-open-jam-games-test-set` 官方 GGA 格式）+ 4 个 MIT 仓
     - 103 款按清单+机制 1:1 复刻的离线 HTML5/JS 游戏（45 款 FredyGames + 40 款 AutoPILOT 实时游戏 + 18 款机制近邻，全带 `window.__GGA_BENCH__`）+ 6 款 `S35–S40`。

### 1.3 已知未完成 / 未验证项（请重点审计！）
1. **代码接线缺口（本地静态审计已发现）**：
   - `src/chimera_agent.py:118-119, 185` 实例化了 `self.identifier = OnlineCausalIdentifier()` 和 `self.run_manager = BestScoreRunManager()`，但 **`step()` 主循环里尚未调用它们**！
   - `src/neural_virtual_mod.py` 计算了 `StaticProposal`（`st.static_proposals`），请核对 `frame_view.py` / `evidence_extractor.py` / `policy_engine.py` 是否真正消费了它们，还是中间断链了！
2. **尚未上真卡实跑**：Blackwell 96 GB 实机 VLM 基准测试（Qwen3-VL / Qwen3.5 / Gemma 4）与官方 4 练习游戏 10 分钟 Wave 9 实跑尚未执行；Kaggle 排行榜首版保底提交尚未提交。

---

## 2. 本轮两大核心任务（严格按 Part A + Part B 输出）

### Part A — 毫不留情的 Wave 8–9 + PR #6 代码级红队审计（P0/P1/P2）
请你基于**真实读到的源码与行号**，逐一给出硬核诊断：

1. **为什么 Wave 9 `Compiler` 在 `blindspot` 上大涨（`5 胜 0 负`，`s21` 4x）却在 `eight` 上出现 `gameovers: 4 -> 15` 与 `s03_keel -24`？**
   - 请直接查 `policy_engine.py`、`controller.py`、`frame_view.py`、`chimera_agent.py`，定位：
     - (a) 激进追目标 / 缺少危险排斥或 `ttc_alerts` 否决权的精确代码位置；
     - (b) 为什么 `macro_aborts = 14, macro_completions = 0`、`cpg_lease_rejected`、`no_actionable_evidence = 175` 仍然高频发生；
     - (c) `OnlineCausalIdentifier`、`BestScoreRunManager`、`StaticProposal` 断链的具体补齐方案与最小改动边界。
2. **32 局串行稳定性、延迟与合规红线复查**：
   - 核查 `chimera_agent.py`、`controller.py`、`memory.py`、`policy_engine.py`、`compiler.py` 是否存在任何跨游戏状态泄漏（F13）、内存增长、死锁、超 130 ms 卡顿、静默吞异常或非法动作参数。
3. **当前 260 项测试与离线包 (`submission.zip`) 的盲区**：
   - 当前 Wave 9 包能否安全作为保底提交，还是必须先修某些 P0/P1 再提交？指出任何“测试全绿但真局会翻车”的假安全点。
4. **210 款 Drive 游戏池的防过拟合评测方法论**：
   - 如何在不泄漏、不过拟合、不写死任何规则的前提下，把这 210 款游戏划成 **Dev 诊断集 / Holdout 零样本泛化集 / 压力崩溃集**，建立一套能真正预测 Kaggle 32 款未知游戏排名的本地+Colab 离线指标体系？

---

### Part B — 第一性原理「疯狂幻想」：手握单卡 96 GB Blackwell，怎么在 Kaggle GARC 真正冲第一？

**请彻底跳出“给现有 Rule/启发式打补丁”的增量思维！**
假设我们的目标不是“比 Idle 高 +0.02”，而是**在 32 款完全陌生 HTML5 游戏 × 10 分钟（12,000 帧）× 单卡 Blackwell 96 GB 离线条件下，做出真正断层领先的冠军级 Generalist Gaming Agent**。

请你大胆但严谨地进行第一性原理推演（要求每个疯狂想法都附带 **机制原理 + VRAM/延迟预算 + 最大失败风险 + 最小可证伪实验**）：

1. **架构大跃迁：96 GB Blackwell 显存现在几乎空着，怎么把这 96 GB 变成降维打击武器？**
   - 目前主循环跑在 CPU 上（33 ms），96 GB Blackwell 几乎只在偶尔调用一次 VLM！这是巨大的算力浪费。
   - **脑暴方向（不限于此，欢迎更疯狂但物理可行的方案！）**：
     - **三速认知架构（Fast 20 Hz + Mid 2–5 Hz GPU 感知 + Slow 0.05 Hz 大脑）**：
       - 能否常驻一个 `<5 ms` 的轻量 GPU 视觉骨干（如 DINOv2 / SigLIP / RAFT 光流 / 轻量关键点或分割/目标检测器，占 <4 GB VRAM），在 3D、WebGL、贴图背景、滚屏（玩家居中不动、背景移动！）等纯像素差分失效的野生游戏上，实时输出**高纯度实体图（玩家/敌人/弹幕/可收集物/可交互按钮/UI HUD）**？
       - 能否让 32B/72B FP8 VLM（~35–70 GB VRAM）不再只输出固定 6 个写死模板的参数，而是做 **安全沙箱内的受限可验证策略程序合成（Compiled Policy Graph v3 / 有限状态机 + 目标函数 + 危险规避势场 + 阶段切换条件）**，甚至在 10 分钟内根据回放帧与得分反馈**迭代重写/进化（Test-Time Self-Debugging & Policy Evolution）**？
2. **10 分钟 × `bestScore` 元博弈：Test-Time Adaptation / 在线搜索 / 进化优化**：
   - 赛制给每款游戏整整 **10 分钟（12,000 帧）**，而且只取 **`bestScore`**！
   - 前 60 秒做“科学实验”（因果控制辨识 + 实体语义发现 + 得分/死亡信号锁定），中间 2–5 分钟做 **在线策略编译 + 失败复盘修复 + 连续参数/权重在线搜索（如进化策略 / Contextual Bandit / UCB 切换不同策略假设）**，后 5 分钟全力冲刺最高分并智能触发重开（当血量/位置/经济进入劣势死局时果断重开冲新高）——请设计一套数学清晰、不会把时间浪费在乱探索上的 **10 分钟预算调度器**！
3. **野生 HTML5 游戏最致命的 8 类“杀手盲区”，如何用通用原理解法逐一击穿？**
   - ① 滚屏/镜头跟随游戏（玩家在屏幕中央几乎不动，世界在动——背景差分失效！）
   - ② 3D / 伪 3D / 透视竞速与第一人称（如 `PolyTrack`、`Dr1v3n Wild`、`Cubefield`、`Slope`）
   - ③ 纯鼠标精确拖拽 / 蓄力抛物线 / 连线 / 瞄准射击（`Golf`、`Gatepaint`、`Circuit Loom`、`CannonSmash`、`PULSE`）
   - ④ 精确时间窗 / 节奏 / 跳跃物理（`Flappy Bird`、`CELESTE`、`A Dance of Fire and Ice`、`Chrome Dino`）——200 ms 决策网格下如何利用 **50 ms `sequence` 预测提前量** 打出人类级操作？
   - ⑤ 多阶段 UI / 商店 / 升级三选一 / 卡牌手牌 / 经济复利（`Asteroid Capitalist`、`Atom Clicker`、`Foundry Loop`、`Sigil Deck`）
   - ⑥ 延迟奖赏 / 迷宫探索 / 钥匙开门 / 推箱子（`Sokoban`、`Off Line`、`CaveBots`、`Blarglike`）——如何克服局部最优与死循环？
   - ⑦ 无明确 HUD 数字或位图字体游戏（OCR 失效时如何仅靠视觉进展/探索熵/存活/屏幕变化感知正负奖励？）
   - ⑧ 极难开局/多层菜单/条款弹窗/焦点丢失游戏。
4. **如何用我们手头这 210+ 款离线游戏池做“合规的通用能力预训练 / 蒸馏 / 标定”？**
   - 严格不针对具体游戏过拟合的前提下，有哪些**跨游戏通用的小模型/适配器**值得离线训练并塞进 `submission.zip` 或 Kaggle Model Dataset（例如：通用 UI/Start/GameOver/Modal 检测头、通用“自控主体（Hero/Cursor/Vehicle）定位”轻量视觉模型、通用得分/奖励变化视觉检测器、或者用强模型在 210 款游戏轨迹上蒸馏出更强的 VLM-to-CPG 编译器 / Prompt / LoRA）？哪些值得做、哪些性价比太低应直接枪毙？
5. **未来 7 天冲顶路线图（Wave 10 → Wave 11 → Wave 12）**：
   - 按 **夺冠期望收益 / 工程风险 / 落地耗时** 排序，给出清晰的 **3 阶段路线图**，每阶段明确：
     - 核心假设（可证伪）
     - 涉及模块与接口契约
     - 必须在 210 游戏池 / Colab / Blackwell 上通过的 **Hard Gate & Kill Criteria**（什么指标达不到立刻止损回退）。

---

## 3. 输出格式提醒

- 请在 PR 中交付完整报告 `collab/reviews/R09_6pro_w9_audit_and_moonshot.md`（或拆分为 `R09a` + `R09b`）。
- 报告顶部必须注明：**读取到的 `main` commit SHA** + **实际已读源码文件清单**。
- 网页聊天框回复请保持 **≤ 15 行**（PR 链接、改动文件、3–5 条最炸裂的核心结论与第一优先级动作）。
