# CHIMERA: GAME COMPILER（GGC）详细工程计划

**先让编译器跑赢同一套规则技能，再让它接管动作。** 首个 72 小时只做三件事：受限编译、短宏运行时、事件路由。高速操作由 P0 使用最新观测决定，VLM 负责选择目标、技能和完成条件。真实锁步 Forge 是得分裁判。

基线为 `main@6816657`。本轮只读复核了 R05、源码、40 局 Forge 存档和四款官方练习存档，本地 **22/22** 测试通过。Forge 的 **32/40 确认开局、3/40 误报、5/40 已进局但未确认、Idle 0/40** 与存档一致。官方练习的 **266/267** 来自现有网格计数，`blarglike` 的 `p99=125.37 ms` 已超过本计划严格的 `<125 ms`。`cavebots` 的 22 次 Hero 候选和 13 次 TTC 提示可用于回归，仍需受控对象和危险真值才能作为动作授权证据。下文的分数、延迟和算力门槛均是施工验收目标。 [Forge 审计报告](/D:/Projects/generalist-gaming-agent/docs/GAME_FORGE_AUDIT_02.md:10) · [Forge 存档](/D:/Projects/generalist-gaming-agent/runs/forge_audit_v2/audit_summary.json) · [官方练习存档](/D:/Projects/generalist-gaming-agent/runs/inspect/all_summary.json)

## 1. 红队复核 R05：五个必须先堵的口子

1. **DSL 若负责转向和相位，400 ms 前编译出的计划就可能把眼前的安全窗口用反。** `call_skill` 只传符号目标、动作限制和完成条件。`off_line` 的沿线移动和弹幕避让由技能读取最新画面、输入暴露和动作回执，逐格重算。保留上一轮定下的最多 32 路、3 ms 解析筛选作为影子模式。身份、控制映射或碰撞证据不足时，技能可以 `ABSTAIN`。当前 TTC fallback 硬编码方向键，后续又会循环探针，这两条都需要能力和风险门控。 [R05 DSL](/D:/Projects/generalist-gaming-agent/collab/reviews/R05_6pro_non_hkrl_brainstorm.md:131) · [当前 fallback](/D:/Projects/generalist-gaming-agent/src/chimera_agent.py:94)

2. **宏的 abort 到下一个可执行网格才生效。** R05 的运行时监视器能发现危险，发现时已经排出的中间 50 ms 动作仍可能执行。每个宏发送前必须校验**从预计生效到最早下一次可抢占之间的不可撤销动作前缀**，并重算冲突顺延。高风险动作首版最多承诺一格，危险按键可以只按 1–2 帧并显式释放。稳定场景最多 8 帧。`skip` 只在剩余旧程序重新验证通过时使用。`replaced` 要区分本次预期替换与意外丢失，前者正常推进，后者撤销宏。 [R05 宏契约](/D:/Projects/generalist-gaming-agent/collab/reviews/R05_6pro_non_hkrl_brainstorm.md:163) · [官方调度](/D:/Projects/generalist-gaming-agent/data/gga/inputs.py:127) · [官方 skip/sequence](/D:/Projects/generalist-gaming-agent/data/gga/protocol.py:432)

3. **账本入口有了，授权动作所需的因果标签还没闭合。** 当前 Agent 在协议校验前 `record_intent()`，校验失败后实际可能返回 `skip`。账本保存了 pending intent，却未用它匹配回执计算命中，当前用相邻观测 `delta_f <= cadence` 记 hit。更关键的是，主入口传入外部 ledger 时，视觉模块绕过其内部 reload 清理分支，未知历史输入仍可能回退到当前 `held`。先统一**实际返回动作 → 对应回执 → 帧级状态 → 技能效果**这一条链，否则 Progress Ledger 会给没执行的动作记功。 [Agent 动作出口](/D:/Projects/generalist-gaming-agent/src/chimera_agent.py:187) · [账本命中统计](/D:/Projects/generalist-gaming-agent/src/action_ledger.py:172) · [视觉动作回填](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:423)

4. **现有 Forge 能证明去掉了额外探针，不能给 GGC 测真实动作效果。** 当前 runner 用同步 OCR，将同一张 JPEG 复制成四帧，`program=[]`，合成 `received_frame/frame`；它的 `sequence` 执行器只处理前四步。`handoff_phase` 虽然在额外动作前读取，仍是在 `step()` 返回后的自由运行页面上读取。`final_playing` 又来自交权后约六轮，不能当统一时限成绩。这个 harness 可保留作历史对照，新计分必须重新立基线。 [Forge Agent 配置](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:156) · [序列模拟](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:127) · [观测、交权和退出](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:261)

5. **首 72 小时砍四张全量图、在线 bandit、跨局权重更新和第二个模型。** 一张有上限的观察事实表，加一份归因到动作的进展日志，已经足够验证编译收益。固定技能组合先用确定性排序，`UUBR` 先只决定何时咨询 VLM。环境自然计时、资源支出和动作回执各有不同含义，任一项都不能单独兑换成 reward。SkillCard 先影子记录，最后才测迁移。R05 的“当前 VLM baseline”在这版仓库里没有实现，周期咨询臂应使用**同一个新编译器和同一个规则底座**，只替换触发策略。 [R05 策略组合](/D:/Projects/generalist-gaming-agent/collab/reviews/R05_6pro_non_hkrl_brainstorm.md:180) · [R05 MVP A](/D:/Projects/generalist-gaming-agent/collab/reviews/R05_6pro_non_hkrl_brainstorm.md:373) · [当前 Agent 初始化](/D:/Projects/generalist-gaming-agent/src/chimera_agent.py:43)

## 2. 架构与接口

**执行链**　`Observation → ActionLedger / NeuralVirtualMod → FrameView → Bootstrap 或 MacroRuntime → 技能 / 安全校验 → Action`。异步旁路是 `FrameView → UUBR → 有界编译队列 → VLM → 静态验证 → 已验证计划槽`。P0 只读已验证结果，最终只有 `ChimeraAgent.step()` 能提交一条 `Action`。评测真值由浏览器侧采集，与 Agent 输入隔离。

### 现有文件的改动

- **`src/action_ledger.py`** 保留 `FrameInputState`、`pre_input()`、`post_input()`。将 `on_observation(obs) -> LedgerUpdate` 收紧为返回 `episode_epoch, frame, reset_reason, receipt, skipped_grids`。`record_intent(tool, params, *, source_frame, decision_id)` 在最终协议校验后调用，只记录实际返回的动作。回执命中、拒绝、丢失和观测跨格分别统计。无回执、重复帧和终止帧各自有明确分母。历史未知字段不能参与因果更新。**预算 2 ms。**
- **`src/neural_virtual_mod.py`** 保留 `update(obs, ledger=...) -> VirtualModState` 与现有轻重管道。统一时间戳和切屏/重载失效路径，按需消费有界的 history，给轻帧与重帧证据分别标明年龄。输出受控候选、运动、TTC 和可信区间，技能可查询有效性。优先给当前帧，旧帧补算先降级，高成本 OpenCV 路径按输入尺寸、重帧数和候选数限量。**轻路径 12 ms，重路径 52 ms。** 已进入的 OpenCV 调用无法由 Python 预算器中途抢占，靠调用前限额和实测压尾延迟。 [现有轻重管道](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:468)
- **`src/ui_bootstrap.py`、`src/ocr_helper.py`** 保留 `parse_brief_clauses()`、`BootstrapCandidate`、`OCRBox` 和 `OfflineOCRHelper`。`step(..., *, frame, receipt, ocr_result) -> BootstrapDecision` 返回 `LOADING / MENU / VERIFY / CONFIRMED / UNCERTAIN`，附原因及候选。异步接口改成 `offer(snapshot) -> bool`、`poll(stamp) -> OCRResult | None`，戳包含 `episode_epoch, menu_epoch, source_frame`。换页、重载和换局使旧 Future 失效。把原图解码、裁剪和实际 OCR 全放 worker，`__init__` 做一次离线推理预热并验证权重。现有 `backend_name` 只触发构造，`step()` 仍会在提交异步 OCR 前同步解码。生产和计分统一异步路径。**Bootstrap 加 OCR 投递合计 5 ms。** [OCR 现有队列](/D:/Projects/generalist-gaming-agent/src/ocr_helper.py:158) · [Agent OCR 路径](/D:/Projects/generalist-gaming-agent/src/chimera_agent.py:160)
- **`src/chimera_agent.py`、`src/local_observe.py`** 保留入口签名，构造时装配 `rule / compiler / shadow`，默认 `rule`。只由 Agent 管理局与页面世代，按同一次 reset 失效 OCR、宏、视觉、编译计划。把完整 `step()` 外部计时作为验收值，覆盖 `_safe_action()` 和打包。公开练习沿用 `Game`，性能档不在回合间同步画 HUD。增加受版本控制的薄入口 **`submission/agent.py`**，导出 `Agent` 并调用 `ChimeraAgent`，离线打包后用实际 loader 验证。当前 loader 要求入口提供 `Agent` 类。 [本地运行循环](/D:/Projects/generalist-gaming-agent/src/local_observe.py:65) · [提交 loader](/D:/Projects/generalist-gaming-agent/data/kaggle_evaluation/gga/gga_inference_server.py:104)
- **`src/game_forge/runner.py`** 改成任务清单、配对调度、汇总和失败退出。新增 **`src/game_forge/lockstep_adapter.py`**。`run_episode(case: ForgeCase, mode: EvalMode) -> EpisodeResult`，case 包含 `game_id, mutate, seed, viewport, episode_frames`，结果包含锁步帧证据、交权记录、raw current/best、normalized score、完整延迟统计和制品版本。Agent 的观测端隐藏 Forge ID 与真值。

### 新增 GGC 模块

| 文件 | 最小接口 | 不变量与预算 |
|---|---|---|
| `src/game_compiler/contracts.py` | `FrameStamp(episode, scene, frame)`，`FrameView(stamp, capabilities, targets, facts, input_state)`，`ActionProposal(tool, params, lease_frames, evidence)` | facts 三态 `TRUE/FALSE/UNKNOWN`，目标采用局内有时效的句柄。进入 worker 的样本不可变，数组不跨线程共享写入。快照开销计入公共预算。 |
| `src/game_compiler/dsl.py`、`compiler.py` | `parse_validate(raw, catalog) -> VerifiedPlan`，`offer(request) -> bool`，`poll(stamp) -> VerifiedPlan \| None` | JSON v1 只许 `call_skill`、`observe_until` 和有限条件。每次最多一个主 option、两个备选、每支四原语，32 个谓词总上限。拒绝未知字段、未注册动作、递归、任意坐标、非有限数和超限文本。解析在 worker，P0 计划槽检查计入路由。 |
| `src/game_compiler/macro.py` | `tick(view, receipt, deadline) -> ActionProposal \| None`，`invalidate(reason)` | `MacroSpec(skill_id, args, pre, invariant, post, abort, ttl_frames, max_calls)`。前置为 `UNKNOWN` 时不启动，关键 invariant 变未知时走保守退出。后置条件从匹配的动作生效起算，`post` 未满足时禁止自动续宏。**监视、动作编译和官方校验合计 5 ms。** |
| `src/game_compiler/skills.py` | `propose(skill_id, view, args, deadline) -> ActionProposal \| None` | 首批只接 `observe`、`activate_target`、`reactive_move`。规则、编译两臂使用同一技能实现。移动读当前画面与已确认控制映射。最多三项技能候选，解析筛选最多 32 路并包含在 **5 ms** 技能预算内，其中几何筛选 **≤3 ms**。 |
| `src/game_compiler/progress.py`、`router.py` | `observe(view, receipt) -> tuple[ProgressEvent, ...]`，`route(view, progress, budget) -> RouteDecision` | `ProgressEvent(channel, before, after, frame_window, decision_id, confidence)`。计时、资源、空间和动作效果独立。只给实际执行、效果窗可分辨的动作归因。路由输出 `REACTIVE / REUSE / REQUEST_COMPILE`，按 `U/H/B` 的离散证据和 token 桶执行。**两模块合计 3 ms。** |
| `src/game_compiler/skill_cards.py` | `record(outcome)`，`suggest(signature) -> tuple[SkillCard, ...]` | Phase 4 影子接入。上限 64 张，只存已注册模板、机制证据和成败计数。新局重新验证，卡片在 P1 查询，P0 开销为零。 |

**P0 定额合计 90 ms**，含上表各路径和 **6 ms** 快照、调度、遥测、返回余量。预算是入场限额，**整步**目标由联合实测判定。禁止同步推理、同步日志落盘和 P0 等锁。编译器一个在途请求加一个可覆盖的最新请求，启动与返回都查世代和状态依赖。长期目标可复用，坐标、相位与短宏有效期由 P0 重算。R05 的四图即可先用 `FrameView` 和固定容量事件记录表达。 [R05 异步流水线](/D:/Projects/generalist-gaming-agent/collab/reviews/R05_6pro_non_hkrl_brainstorm.md:314)

**测试文件**　扩展 `tests/test_action_ledger_and_clauses.py`、`tests/test_chimera_ablation.py`。新增 `tests/test_bootstrap_handoff.py`、`tests/test_forge_lockstep.py`、`tests/test_ggc_dsl.py`、`tests/test_ggc_macro.py`、`tests/test_ggc_router.py`、`tests/test_chimera_agent.py`。其中 Forge 测试分无浏览器合约与显式浏览器集成两档。CI 增加对应 suite，正式 benchmark 保留独立入口。

## 3. Phase 0 → 4 施工与并行拆包

写入归属固定。**Track A** 在本地维护 Agent、感知、Bootstrap、GGC 和相关单测。**Track B** 维护 Forge adapter、计分与评测测试，浏览器批量任务全部发 Colab，零本地浏览器负载。**Track C** 维护 `notebooks/ggc_blackwell_bench.ipynb` 和候选权重清单，负责 Kaggle 离线真卡，给 A 提交固定 schema 的请求与结果。A/B 通过 `Observation/Action` 和带帧号的交权遥测交接，A/C 通过版本化 `CompileRequest/VerifiedPlan` 交接。三轨第一天都能开工。

### Phase 0 · 0–12h，修交权与裁判

- **A · Bootstrap 八例回归。** `S03 Keel` 两例先把同一控件上下两行 `CAST`、`OFF` 合并成一个 OCR 候选，再用圆形几何验证点击区域。当前独立逐框匹配容易输给动画背景里的假轮廓。`S17 mutate` 在 loading→menu 时换参考帧并撤销旧尝试，收到来自当前菜单的新鲜 `PRESS J` 再执行；F 的回执或期间的切屏无权确认开局。`S06 mut、S10 mut、S11 mut、S15 base/mut` 用**原控件/标题结构退出 + 新的棋盘、车道、计分 HUD 或玩法布局稳定出现**确认，避免静态场景依赖全局运动。文字消失只是一条证据。断言五例首个有效开局后没有再发旧菜单点击。 [Keel 双行按钮](/D:/Projects/generalist-gaming-agent/games/S03_keel/index.html:244) · [现有验证分支](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:484) · [八例存档归因](/D:/Projects/generalist-gaming-agent/docs/GAME_FORGE_AUDIT_02.md:37)
- **B · 真实锁步。** 在独立 worker 用评测适配器提供 Forge 规格与本地资源，以官方 `Game` 驱动浏览器、`get_observation()` 与 `handle_tool()`。官方构造器从 registry 取规格并构建 `GameBrowser`，从这两个接缝做测试进程内适配，仓库自己的代码负责 seed、URL 和 asset overlay。保留官方 `run_frames()`、screencast 和 `Inputs`。在驱动边界为真值盖帧号，交权匹配观测对应的 **pre-input** 样本。缺同帧真值判评测失败。视口在导航前由变体规格设置，核验 `innerWidth/Height`、JPEG、画布 backing buffer 与 CSS 区域。带真值的计分档和无逐帧真值开销的时延档各跑一次。 [官方构造器](/D:/Projects/generalist-gaming-agent/data/gga/game.py:133) · [官方驱动](/D:/Projects/generalist-gaming-agent/data/gga/game.py:344) · [官方帧捕获](/D:/Projects/generalist-gaming-agent/data/gga/browser.py:450)
- **C · 离线烟测准备。** 先固定 200 条带场景戳的编译请求，覆盖菜单歧义、静态棋盘、连续动作、过期结果和拒绝输入。准备一份 20–32B 4-bit 主候选及一份更小的对照，锁定权重 SHA、量化方式、运行时和离线依赖，分别启动。只有设备实查为 **RTX Pro 6000 96 GB** 的结果进入真卡报告。

### Phase 1 · 12–24h，MVP A「一次编译，多次执行」

- **A** 先跑纯 JSON 校验和 dry-run，再给相同的规则技能加 `call_skill`。先激活 `observe`、`activate_target`，连续动作走共用 `reactive_move`。采集 compiler 建议被验证、绑定、消费的比例，拆开**语法合规率与动作正确率**。
- **B** 在 Colab 并行跑 `Idle / Rule / Compiler`。固定 seed、变体、时限、浏览器版本和诊断设置。首轮每臂 **40 局**，启动窗口 **120 帧**，局内初筛时限 **1200 帧**。Idle 全程 `skip`。Rule 和 Compiler 使用相同 bootstrap、技能与动作预算。另设 `Frozen6816657` 小对照估计八例修复的净效果。
- **C** 在 Kaggle 逐模型测离线加载、首请求冷启动、预热后 TTFT、完整 JSON、输出 token/s、峰值显存与 P0 并跑。筛选阶段限制每请求一张缩小全图加两块 crop、最多 384 输出 token、并发 1。完整编译时间包含视觉预处理、生成和校验。正式 Kaggle 计分由网关执行，本地 `Save & Run All` 的 placeholder 只证明提交路径可用。 [Kaggle 本地网关说明](/D:/Projects/generalist-gaming-agent/data/kaggle_evaluation/gga/gga_inference_server.py:271)

### Phase 2 · 24–48h，MVP B「带证明义务的短宏」

- **A** 落地 `pre/invariant/post/abort/TTL`，固定一格承诺与停止路径。解析筛选影子输出，比较选择的动作和当前基线，门槛通过后按机制放开。
- **B** 同一技能做 `OneStep / FixedSequence / GuardedMacro` 三臂，加入拒绝、吞输入、同格替换、迟到一格、加载切场、悬停诱饵和指针边缘滚屏。必须记录**后置条件失败仍续发动作**的次数。机制族和 seed 预注册，所有干扰有独立 case ID。
- **C** 用编译 worker 持续加载和长 prefill 制造压力，找出 P0 拐点。裁剪视觉输入或降模型后重跑。真实动作分数须来自闭环调用。CPU 上回放编译缓存标为 `CompilerReplay`，可用于因果消融与可复现调试。新观测的 live compiler 在云端 GPU 闭环跑，缓存命中率随回放报告。

### Phase 3 · 48–72h，MVP C「UUBR 咨询调度」

- **A** 固定同一编译器和技能，比较 `Periodic / Event / UUBR`。U 高马上走本地技能，H 高且 U 低才排咨询，B 高表示值得考虑多个目标。初版用三档和冷却窗口，保留事件触发回退。高 U 到来时可废弃结果，在途 kernel 仍消耗预算。
- **B** 至少三个预注册 seed 配对。在看到结果前锁定机制族留出名单。筛选、计分与性能各保留原始运行回执。
- **C** 使用同一张卡、同一模型与引擎跑三种调度设置，比较真实每局 GPU 活跃秒、请求占用秒和弃用结果比例。模型选择以**可用计划吞吐和配对得分**为主，token/s 用于定位瓶颈。

### Phase 4 · 72h 后，整轮复验与 SkillCard 放行

- **A** 加入有上限的只读 SkillCard 建议，先跑 `Frozen / ResetEachGame / Transfer`。保持现有四款公开练习通用回归，不加按名称分支。
- **B** 固定多个 32 局次序做同实例、换局、重载、配额耗尽和结果迟到测试。通过初筛的方案做 **600 s** 锁步 Forge 复验。三个 seed、三个策略、40 条件、60 s 的初筛已经是约 **6 小时浏览器时**，600 s 复验按候选筛后再花算力。
- **C** 运行 32 局等量调用和状态规模的离线长稳测，记录显存爬升、队列积压、崩溃恢复和总墙钟预算。正式榜分与本地 Forge 归一化分独立报告。

**云端执行条件。** 启动前实时查 `colab-accounts`、各账号 `usage/sessions`、未决申请、`rclone listremotes` 和对应 Drive 身份。按已确认的空闲账号并行派发八例复测、Idle/Rule、Compiler/干扰集。每个分片单独的输出前缀与完成标记，按 `commit × case × seed × mode` 去重。先以实际 session、进程和日志验并发，再汇报。CPU 评测与真卡吞吐分开。权重云对云，GPU 会话保留心跳，验完只释放本任务的会话。计划中的账号和卡位尚未分配。

## 4. 量化门槛与 Kill Gates

统一口径：

- **启动**看规定窗口内同帧真值为 `playing` 的确认交权。`uncertain`、初始已可玩、短暂进局和最终 playing 各自报告。固定 40 例里容许的误报数为 **0**。另外报告确认交权后的 1、3、6 格状态。
- **计分**用同一局长的 raw current、raw best 和冻结的 Forge 计分规格。以独立 Idle 校准固定 floor，归一化用官方公式，只应用一次。当前 Forge reference 属于本地基准。每条件先对 seed 配对求差，再取 40 条件中最差 4 条的平均差作为 `worst-10%`。最终区间按游戏聚类，base/mutate 同组。无效读数单列，防止静默剔除改变分母。 [官方归一化与 idle floor](/D:/Projects/generalist-gaming-agent/data/gga/scoring.py:56)
- **时间**从外层调用到最终 `Action` 返回，**每组 p95 `<100 ms`、p99 `<125 ms`、实际下一网格命中 `≥99.5%`**。四款官方练习逐款报告，另做至少 2,000 个有效决策的并发负载测。用对应回执和源观测计算网格，另列 refused、dropped、实际 `wall_latency_s` 和最长连续漏格。计分档的采集开销单列。VLM 秒数包含失败、废弃与过期请求。

| 阶段 | 放行条件 | 红灯处置 |
|---|---|---|
| **P0** | `contract 40/40`，`confirmed ≥37/40`，**八个指定 case 8/8 确认**，`FP 0/40`。Idle `0/40` 自启动，至少 40 对有效 Idle/Rule 分数。规则归一化均值高于 Idle，最差四项均差 `≥−0.02`。VLM **0 次 / 0 GPU 秒**。旧 22 项全绿，账本与交权规定边界 **100% 用例覆盖**，通过统一时间门。 | 真值失配、合成回执或探针污染立即停计分。静态场景证据不足时继续保守交权，回归不放行。 |
| **P1** | 维持 P0 启动与时间门。Compiler 对 Rule 配对均差 `≥+0.02`，最差四项 `≥−0.02`。200 条请求首次 schema 合规 `≥98%`，非法计划进 P0 **0**，有效候选的人工语义抽检 `≥90%`。热态完整编译 `p95 ≤3 s`，峰值显存 `≤76 GB`。60 s 初筛每局 `≤3` 次、`≤8 GPU 秒`。DSL 验证分支覆盖 `≥95%`，至少 1,000 条变异输入没有绕过。 | JSON 合法却反复选错目标时调目标证据和技能目录。得分达不到门槛则只保留影子结果。 |
| **P2** | 维持启动与时间门。Guarded 对 OneStep 均差 `≥0`，最差四项 `≥−0.02`，对 FixedSequence 的危险续发至少减少 **50%**，近危险场景实际灾难率不高于 OneStep。非法动作、超 lease 持键、撤销后续发 **0**。每局 `≤3` 次 / `≤8 GPU 秒`。宏状态跳转和异常转移 **100% 用例覆盖**。 | 任一危险序列越过可撤销范围，立即禁用该技能宏，回退 OneStep。 |
| **P3** | 维持启动与时间门。对同模型 `Event` 基线，UUBR GPU 秒 `−30%` 或更好，配对均差 `≥0`，最差四项 `≥−0.02`。高 U 因咨询错过动作窗口 **0**。60 s 平均 `≤2` 次 / `≤5 GPU 秒`。路由分支覆盖 `≥95%`，过期结果与世代错配拒绝 **100%**。 | GPU 没省够或尾部得分恶化，直接用 Event。 |
| **P4** | 锁定 40 例 `≥37/40`、八例仍全过、`FP 0/40`；留出集另报。完整候选对 Rule 配对均差 `≥+0.03`，按游戏聚类的 95% 区间下界 `>0`，最差四项 `≥−0.02`。完整局每局 `≤12` 次 / `≤25 GPU 秒`，超过预算走 Rule。32 局等量长稳测通过，跨局状态污染 **0**。 | 迁移对 Frozen 无净增益，SkillCard 留影子。只有中位收益、尾部和端到端延迟同时过线才进入发布候选。 |

## 5. 今天开工的三个任务

1. **A · 交权八例 + 动作回执补缝。** 先提交八例固定回归、过期 OCR Future、实际返回 `skip` 与账本对账的测试输入。产出第一份逐帧交权轨迹，能直接读出菜单世代、尝试、生效回执、玩法证据与交权帧。可在 B 完成 runner 前用回放跑起来。
2. **B · Forge 官方锁步纵切。** 先用 `S19` 的 Idle/Rule 和一个 1600×900 mutate 端到端验帧，再扩到 40×2。首个产物必须能独立证明 **同帧 handoff、零额外输入、真实 `program/last_action`、真实视口和 raw/normalized 可重算**。这是首日最重要的验收件。
3. **C · Blackwell 离线纵切，同时交付编译契约样本。** 固定一张合法截图请求，做权重离线加载、真实设备确认、一次 JSON 编译和十次热跑，再扩到 200 条。当天交付设备与权重指纹、TTFT/完整编译分布、合规与可用率、显存和并跑 P0 回执。A 同时用同一 schema 跑假 worker，双方无需等对方写完才能开工。

**开工顺序已经定死。** 三轨并行，B 先钉住裁判，A 先修交权和动作归因，C 先证明离线编译的算力账。任何编译产物进真实动作前，都要通过官方锁步、实际回执和同技能 Rule 对照。

