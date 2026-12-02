# GGC Phase 0 首席审计｜FAIL，暂缓 Phase 1 放行

**三轨已经跑通工程纵切，Phase 0 门禁没有通过。** 当前最大风险是锁步 adapter 给**实时读取的网页状态**贴上了**旧观测的帧号**，再用很弱的 `ok` 条件把这批结果标成通过。其次，异步 bootstrap 仍接受过期 OCR、未对账的动作回执和单信号确认。第三，账本的 `receipt_hits` 仍会把错误回执算成命中。

本轮只读复核了工作树、指定源码和三份 JSON，本地重跑 **37/37**。另用内存样例复现了四类问题：错误回执被记为命中、OCR 漏检触发假交权、通过 DSL 校验的参数在运行时抛异常、宏执行超过声明的帧上限。当前 `HEAD` 仍是 `6816657`，Phase 0 源码含已修改和未跟踪文件。三份实测 JSON 缺运行源码哈希、完整命令和逐帧轨迹，所以可以核验**存档写了什么**，无法证明云端运行的源码与当前工作树逐字节一致。

## 1. P0 门禁逐项对账

按归档计划第 4 节裁决。**局部 PASS** 只承认对应样本的实测。缺证据也阻塞放行。 [Phase 0 门禁](/D:/Projects/generalist-gaming-agent/docs/GGC_IMPLEMENTATION_PLAN.md:82)

| 门禁 | 裁决 | 原始证据 |
|---|---|---|
| 真实锁步 `contract 40/40` | **FAIL** | `audit_v3` 的 40/40 来自旧模拟 runner。锁步纵切有 **14 行、10 个独立条件**，其中 10 Rule、4 Idle。14/14 `ok` 仅要求起末两次读到 `__GGA_BENCH__`。另行复算，确实有 **14/14** `viewport_expected == viewport_actual == canvas_wh`，这是几何子项通过。 |
| 同帧确认开局 `≥37/40` | **FAIL** | 旧 runner `37/40`，终态 `playing` 为 **36/40**。锁步 Rule 十例里，按记录只有 **4 次确定交权且 phase=playing**，另有 **4 次 uncertain 且 playing、1 次确定交权但 menu、1 次 uncertain 且 gameover**。这十例还是定向纵切，不能外推整集成功率。 |
| 原八个指定 case `8/8` 确认 | **FAIL** | 锁步纵切覆盖了全部八例，按现有标签只有 **Keel base、Four Rail mutate 两例确认**。Keel mutate 误报，四个静态样本仍 uncertain，Pend Window mutate 为 uncertain/gameover。 |
| 确认误报 `0/40` | **FAIL** | 旧 runner 的三例变成 **Keel base、Pend Window base、Pend Window mutate**。锁步纵切另有 **Keel mutate `confirmed_false_positive=true`**，其 `handoff_phase`、后续 `+1/+3/+6` 和终态均为 `menu`。 |
| Idle `0/40` 自启动，至少 40 对有效 Idle/Rule 分数 | **FAIL** | 真实锁步只有 **4 对**，均是 seed 42。四个 Idle 样本起末都是 `menu`、`raw_best=0`。缺逐帧首次进入 playing 记录，也缺其余 36 对。 |
| Rule 归一化均值高于 Idle，最差四项均差 `≥−0.02` | **FAIL** | 四个有效配对的归一化差值都是 **0**，正收益未出现。未配对的 Four Rail mutate `0.010769` 和 Shutter Maze mutate `0.016364` 不能补进配对均值。 |
| `p95 <100 ms`、`p99 <125 ms` | **样本数值 PASS，正式门禁缺证据** | 官方四局 p95 为 **39.53 / 60.57 / 74.66 / 47.05 ms**，p99 为 **54.00 / 89.93 / 98.93 / 67.27 ms**。纵切十个 Rule 样本外层 p95 **7.91–13.33 ms**，p99 **10.03–15.74 ms**，每局仅 39 次调用，且为带真值的短测。官方四局统计取 Agent 内部时间，缺无 HUD 的外层性能档。 |
| 下一网格命中 `≥99.5%`，至少 2,000 个有效决策 | **FAIL** | 官方存档报告 **266/267**，其中 `blarglike` **65/66 = 98.48%**。纵切报告 **380/380**。两份存档都依赖有误判路径的匹配器，合计也只有 **647 个已分类回执**。缺真实 `wall_latency_s` 尾部、最长连续漏格和完整终止分母。 |
| P0 VLM `0 次 / 0 GPU 秒` | **代码路径 PASS** | Rule 路径没有接编译 worker，`mode` 也不会启用模型。存档缺显式 GPU 计数，支持的是零模型调用路径。 |
| 旧 22 项全绿，账本与交权边界 100% 用例覆盖 | **前半 PASS，后半 FAIL** | 本机 37/37。缺同帧浏览器、回执错配、异步新旧任务竞态、宏实发回执和干净 checkout 测试。现有测试还把“无动作回执即可确认”写进了成功断言。 |

原件定位。 [旧评测总计](/D:/Projects/generalist-gaming-agent/runs/forge_audit_v3/audit_summary.json:4) · [旧评测 Keel base](/D:/Projects/generalist-gaming-agent/runs/forge_audit_v3/audit_summary.json:164) · [旧评测 Pend Window 两例](/D:/Projects/generalist-gaming-agent/runs/forge_audit_v3/audit_summary.json:1107) · [官方四局](/D:/Projects/generalist-gaming-agent/runs/inspect/all_summary_p0.json:3) · [锁步纵切](/D:/Projects/generalist-gaming-agent/runs/forge_lockstep_v1/vertical_slice.json:5)

## 2. 源码硬伤，按严重度排序

这里的 **P0** 阻塞本轮验收，**P1** 阻塞编译器或宏接管，**P2** 属于可靠性和证据整洁度。

### P0 · 裁判、启动、回执

**`src/game_forge/lockstep_adapter.py`**

- **同帧 `pre-input` 断言错误。** 循环先取 `obs`，再通过 `game._run(page.evaluate(...))` 查询现在的 DOM。官方驱动在网格 `f` 画完后先执行该格到期输入，再运行下一帧，随后才发布这份观测。即使轮询毫无排队，Agent 收到第 `f` 帧截图时，网页也已跨过 `f` 的输入边界。当前结果把实时 phase 直接赋给 `handoff_frame=curr_frame`。首相、交权、后续相位和终相都没有 truth 自身的帧戳。修在驱动侧的真正 pre-input 边界，或在每次页面帧结束时采样并关联驱动帧号。用 `(document_epoch, episode_frame, sample_phase)` 精确 join，缺样本时显式无效。 [truth 查询](/D:/Projects/generalist-gaming-agent/src/game_forge/lockstep_adapter.py:153) · [交权记录](/D:/Projects/generalist-gaming-agent/src/game_forge/lockstep_adapter.py:262) · [官方发布顺序](/D:/Projects/generalist-gaming-agent/data/gga/game.py:333)
- **计分结束点和 `ok` 都过宽。** `Game` 预算被设成 `episode_frames+8`，外层见到 `obs.frame >= episode_frames` 就跳出，然后读仍在推进的页面。`frames_run=160` 只是最后一个观测标签，分数采样未锁死在 160。`+1/+3/+6` 用的是循环轮数，跨格后不等于实际网格。`ok` 不检查 viewport 一致性、phase 枚举、有限分数、driver error、浏览器错误、完整时限或同帧缺测。`collect_truth_each_step=False` 仍在起末、交权及后续检查点读网页，当前还不能称为零采样开销的时延档。 [时限设置](/D:/Projects/generalist-gaming-agent/src/game_forge/lockstep_adapter.py:245) · [收尾与 PASS 判据](/D:/Projects/generalist-gaming-agent/src/game_forge/lockstep_adapter.py:302)
- **回执和 Idle floor 没落下。** `game.handle_tool()` 的返回值被丢弃，丢了可独立核验的 `received_frame/run_frame/frame/wall_latency_s`，末次调用也可能未被后续观测记账。计分直接用目录 `floor` 和终点 `bestScore`，未消费独立 Idle 校准。同一分片无法证明时限、计分规则、版本和配对身份一致。`has_real_program` 和 `has_real_last_action` 只表示出现过非空值。 [调用与计分](/D:/Projects/generalist-gaming-agent/src/game_forge/lockstep_adapter.py:308) · [官方回执接口](/D:/Projects/generalist-gaming-agent/data/gga/game.py:314)
- **适配器的全局隔离尚未成立。** 它改写进程级 `GGA_HEADLESS/GGA_SEED/GGA_GAMES_JSON`、`gga.game.load_games`、Playwright `launch/goto`。浏览器方法和 loader 有恢复，三个环境变量没有。同进程重叠执行会串 seed、URL 或临时 registry，退出次序还可能恢复到另一局的包装函数。`goto` 见已有 `?` 就跳过本次 seed/mutate，实际 URL 没核验。多进程地址空间隔离可以解决主体问题，但仓库没有把“每个 worker 同时只跑一局”落实为执行约束和集成测试。本地 `data/gga` 本身已有 Forge 路径与 URL 扩展，干净官方包能否复现也须实证。 [Playwright 全局包装](/D:/Projects/generalist-gaming-agent/src/game_forge/lockstep_adapter.py:108) · [全局 registry 与 seed](/D:/Projects/generalist-gaming-agent/src/game_forge/lockstep_adapter.py:197) · [清理路径](/D:/Projects/generalist-gaming-agent/src/game_forge/lockstep_adapter.py:348) · [本机包扩展](/D:/Projects/generalist-gaming-agent/data/gga/browser.py:641)
- **批量入口还在跑旧裁判。** `runner.py` 仍创建同步 OCR Agent、复制 JPEG、合成回执。新 adapter 目前是单局函数，没接成带配对清单、并发校验、版本指纹和非零失败退出的主入口。`mode="compiler"` 也会落到规则路径，结果标签却可以写 compiler。 [旧 runner Agent](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:159) · [旧观测与回执](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:266) · [新 adapter 模式分支](/D:/Projects/generalist-gaming-agent/src/game_forge/lockstep_adapter.py:240)

**`src/action_ledger.py`**

- **意图记录位置修对了，回执匹配仍是假匹配。** `matched_decision_id/tool` 直接从 pending 填入，命中判据仅是 `target_f <= src_f + cadence`。无工具匹配、无 `ok is True`、无 `notice`、无新鲜度/重复帧检查，也没有目标帧严格下界。内存复现中，源帧 4 发 `click`，下一观测提供旧 `skip` 回执，`ok=False, frame=4`，结果仍是 `matched_decision_id=9, next_grid_hit=True`，命中加一。`has_receipt=bool(last_action)` 还会把只有 drop 信息的字典当回执。需要分别记录**到网格**、**接受且应用**、**计数无效原因**。 [匹配与命中](/D:/Projects/generalist-gaming-agent/src/action_ledger.py:219)
- **无回执与历史未知仍能被抹平。** 缺 `frame` 但有 `last_action` 时，既不进回执分母，也不加 `no_receipt_turns`。pending 随后无条件清空。首观测和 reload 边界把 `pre_input` 记成“已知空”，即使没有可信前锚。`held` 缺字段也被记成全已知。中间 `post_input` 仍缺采样，只在观测端点存储。跨格目前只回放旧程序，若回执显示新动作在当前观测之前生效而无法还原其日程，该区间应为未知。按缺口逐帧遍历、逐帧扫描程序还会放大恢复时的 P0 开销。 [锚定与历史重建](/D:/Projects/generalist-gaming-agent/src/action_ledger.py:255) · [清 pending 与 post 查询](/D:/Projects/generalist-gaming-agent/src/action_ledger.py:353)

**`src/ocr_helper.py`、`src/chimera_agent.py`、`src/ui_bootstrap.py`**

- **`ocr_fresh` 目前等于“同世代曾经拿到结果”。** Agent `poll_stamped(..., min_frame=0)`，只凭存在置 `ocr_fresh=True`。8 帧阈值只决定是否再提交任务，旧框仍送进候选与验证。于是**开局前捕获的按钮框，可以被拿来证明开局后按钮仍在**。反过来，同屏一次 OCR 漏检可以被当成按钮消失。验证至少要有 `source_frame > applied_frame` 的结果，并核对动作、页面世代和 ROI。 [Agent OCR 消费](/D:/Projects/generalist-gaming-agent/src/chimera_agent.py:168) · [OCR 返回过滤](/D:/Projects/generalist-gaming-agent/src/ocr_helper.py:217) · [菜单持久性判据](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:627)
- **异步队列实际会丢最新请求。** worker 忙时 `offer()` 直接拒绝，换代时的立即重投也可能失败。Future 若恰好在 `poll` 后、`offer` 前完成，可以被新任务覆盖，未被消费。`reset_generation()` 清 stamp 却保留在途 Future，旧推理仍占队列。需要单在途 + 单可覆盖 pending，完成结果以自己的 stamp 交付。`warmup()` 还会把被 `detect_sync()` 吞掉的后端异常视作成功，`backend_name` 只能证明构造路径选了哪个后端。预热验收须包含实际识别结果或明确失败状态。 [提交与轮询](/D:/Projects/generalist-gaming-agent/src/ocr_helper.py:199) · [reset](/D:/Projects/generalist-gaming-agent/src/ocr_helper.py:274) · [warmup 与异常吞没](/D:/Projects/generalist-gaming-agent/src/ocr_helper.py:66)
- **“双证确认”可以绕过双证。** `strong_transition` 允许 `clicked_text_vanished` 或 `scene_cut` 单独在第一轮确认。普通路径也可让同一个 `roi_changed > .14` 同时满足两个条件。`last_ok` 缺失默认为真，验证从未核对 pending opener 对应的动作和生效帧。我用**完全相同的像素、无回执、OCR 从 `PLAY` 换成只有 `TITLE`**复现了 `CONFIRMED`。接受输入、原界面退出、正向玩法证据应是三个独立条件。设置页、弹窗、加载与终态均可以有很强的画面变化。 [回执默认值](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:526) · [确认捷径](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:657)
- **候选和跨页状态失效不完整。** 仅识别到 loading→menu 才明显推进菜单世代，普通子菜单和重启页面可复用旧 OCR。`attempt_idx>0` 永久关闭暗画面的像素 loading 判据，后续真实加载也会被当菜单。候选在动作接受前写入 tried 集，且空间去重可让先试错的轮廓压掉后来出现的精确文字候选。`still_on_menu` 一次命中就结束验证并立刻挑下一候选，过期框会缩短有效动作的等待期。多行 OCR 在 `step` 与候选构造重复执行，组合相邻短文本时没有共同控件归属约束，也没有候选数硬上限。 [重入与多行合并](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:223) · [loading 和换代](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:544) · [验证结束和候选去重](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:691)
- **不确定交权立即取得玩法权限。** Bootstrap 枯竭置 `active=False, uncertain=True`，Agent 同一步进入 `_gameplay_fallback_action()`。后者依据粗略方向键推断循环探针或绕 TTC 跑，`UNCERTAIN` 本身没有风险授权，静态菜单、结算页、鼠标局仍会收到玩法键。reload 恢复还受三次上限控制，重入后首次交权时间未重置。应由一个权威状态驱动权限：`CONFIRMED` 才进入规则玩法，`UNCERTAIN` 仅允许有限观察或已验证的低风险恢复。每次重载先失效旧状态，重开动作预算独立计数。 [不确定退出](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:732) · [实际动作分支](/D:/Projects/generalist-gaming-agent/src/chimera_agent.py:214) · [reload 分支](/D:/Projects/generalist-gaming-agent/src/chimera_agent.py:147)

**`src/neural_virtual_mod.py`、`src/local_observe.py`**

- **外部 ledger 的 reload 清理已接通，但只清了一半。** tracks、灰度基线和直方图清了，camera causal score、motion history、forensic ring、hazard prototypes 和 lifecycle 仍可跨页面世代。新的中心候选可能借用旧页面的相机分数取得身份。重载还可能使同一个观测条带横跨两代，不能清完缓存立刻按单场景吃整条。 [epoch reset](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:424) · [跨帧状态](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:135) · [中心候选回退](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:380)
- **未知动作只修了一条回填路径。** 历史未知常转成 `(0,0)`，当前边界缺证据仍可回退到当前 `held`。重帧均值证据不足或相消时又取最后一帧动作方向。仍仅消费 `obs.frames`，帧号按列表长度倒推，未使用 `history` 实际时间戳。应输出知识掩码，并使未知样本停止身份、相机和轨迹因果更新。图像复用与真实画面新鲜度单列。 [动作回填](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:446) · [重帧暴露](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:551)
- **240 是处理目标宽度，未形成每步尾延迟硬限额。** 解码、光流及连通域仍在同步路径，`max_entities` 限制最终跟踪数，无法限制前面的图像工作。旧 1600×900 尺寸修复和本次降宽有实测收益。另一个采样差异是 `local_observe` 仍在回合间同步渲染 HUD，官方练习表的 `p95/p99_step_ms` 来自 Agent 内部计时，`step_ms` 在最终 meta/update/return 前取样。生产性能档应在外面包完整调用，关闭回合间 HUD，并记录到 `handle_tool()` 的实际时钟证据。 [视觉重路径](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:480) · [内部计时](/D:/Projects/generalist-gaming-agent/src/chimera_agent.py:225) · [本地评测路径](/D:/Projects/generalist-gaming-agent/src/local_observe.py:82)

### P1 · GGC 模块目前只适合影子评测

| 文件 | 实质问题 |
|---|---|
| `contracts.py` | `frozen=True` 只冻结外层。`FrameView.facts/metrics/input_state`、`CompileRequest` 的目标字典、`PrimitiveSpec.args` 均可原地被改。所谓跨线程不可变快照和“验证后固定语义”未成立。`TargetHandle` 缺世代绑定，查找只看名称与过期帧。 |
| `dsl.py` | 通用标量校验允许 `"max_commit_frames":"four"` 通过，交给技能时抛 `ValueError`，已复现。`safety_margin`、按键、按钮、目标句柄及允许参数缺按技能的类型和范围约束。`args=[]` 等 falsy 错类型被 `or {}` 吞掉，重复 JSON 键被默认覆盖，谓词接受任意事实名。`observe_until` 无必需条件。无 trusted `issued_stamp` 还会造一个默认世代，无法用它证明可入场。 |
| `macro.py` | 接收 `OptionSpec`，不消费 `VerifiedPlan` 的生效戳和计划 TTL。还未等待匹配回执就递增步骤和调用数，`observe_until` 仅发一次 `skip` 后消耗该步骤。先判断 post，再判断 abort/invariant，已有真值或跨场景真值可提前完成。`max_calls` 又先于 post，末次合法调用成功时可以被报 abort。已复现 `max_frames=1` 仍返回 4 帧运动。对 `lease_frames` 的比较没有重编译实际序列、替换释放或同帧冲突的结果。撤销返回 `None` 也未承诺旧序列停止。 |
| `skills.py` | `reactive_move` 只拒绝显式 `FALSE`，`UNKNOWN` 或缺项照发，本轮在空 capabilities 下复现了 `Space`。TTC 路径仍硬编码方向键；`activate_target` 不查 kind、conf、可见性、世代和能力，普通 click 被标成 1 帧 lease，而官方 click 有自己的持续与释放语义。`observe` 无条件 `skip`，可能保留尚未验证的旧程序。 |
| `progress.py` | 已接受回执直接变成 `action_effect=1, confidence=.95`，包括 `skip`，已复现。motion、hazard、scene transition 也会继承同一 decision_id，未检查可观察效果窗、跨场景、drop 或自然变化。应保留独立的 `action_accepted` 与 `effect_observed`。 |
| `router.py` | `progress` 未被使用。未知危险在缺 TTC 时落到默认 99 秒，可能被判低紧迫。`periodic` 同样提前受“有宏就复用”分支截断，无法当定义清楚的周期对照。咨询在请求真正入队前就扣次数，缺 GPU 秒、请求世代和丢弃记账。 |
| `__init__.py`、`chimera_agent.py` | 包导出的组件可导入，但主 `step()` 未构建 `FrameView`，未使用短宏、进展账本或 UUBR，也没有 Compiler 和 Shadow 的真实调度。**未接通是当前保护条件。** 在实现之前应拒绝未支持的 mode，禁止 Rule 改标签做消融。 |

源码定位。 [contracts.py](/D:/Projects/generalist-gaming-agent/src/game_compiler/contracts.py:39) · [DSL 参数与解析](/D:/Projects/generalist-gaming-agent/src/game_compiler/dsl.py:113) · [宏状态机](/D:/Projects/generalist-gaming-agent/src/game_compiler/macro.py:70) · [技能](/D:/Projects/generalist-gaming-agent/src/game_compiler/skills.py:28) · [进展归因](/D:/Projects/generalist-gaming-agent/src/game_compiler/progress.py:32) · [UUBR](/D:/Projects/generalist-gaming-agent/src/game_compiler/router.py:39) · [模块出口](/D:/Projects/generalist-gaming-agent/src/game_compiler/__init__.py:11) · [Agent mode](/D:/Projects/generalist-gaming-agent/src/chimera_agent.py:46)

### P1/P2 · 提交、Blackwell 基准、留出集

- **`submission/agent.py` 提供了正确类名，尚缺正式 loader 和离线包验收。** 当前查的是文件父目录中的 `src`。仓库根目录直接导入通过，不能证明按 Kaggle 入口复制成 `agent.py`、挂载依赖后还可导入。测试需要在与仓库 cwd 隔离的环境通过实际 loader 实例化，执行一条正式 `Observation → Action`，并记录依赖和 OCR 权重可用性。 [提交包装](/D:/Projects/generalist-gaming-agent/submission/agent.py:11) · [当前导出测试](/D:/Projects/generalist-gaming-agent/tests/test_forge_lockstep.py:38)
- **Notebook 现在量的是文本生成。** `AutoProcessor` 只收到 `text`，无聊天模板、图像或 crop。JSONL 原件 **200 条、0 条有图片**，20 份 brief 各重复十次，每款游戏固定落在同一个 category。`stale_result_check` 和 `refused_input_recovery` 是标签或构造字段，没有执行运行时失效和拒绝链。Fixture 的目标还缺 `TargetHandle` 的 `w/h`。同一组数可作为 parser/text smoke，无法支持视觉基座选型。 [Notebook 输入](/D:/Projects/generalist-gaming-agent/notebooks/ggc_blackwell_bench.ipynb:87) · [Fixture 生成](/D:/Projects/generalist-gaming-agent/scripts/generate_compile_requests.py:18)
- **Notebook 的硬件与指标验收大多只写在 Markdown。** GPU 型号检查是 `'6000' in name` 加 `VRAM >=80`，只打印，失败照跑。加载请求 BF16 和 `device_map='auto'`，未核验 4-bit 权重、实际设备图或 CPU offload。首样本从 latency 剔除但参与合规率，没有独立 cold 样本、十次热跑、TTFT、token/s、权重哈希、真实 GPU 秒和并跑 P0。完整编译计时截止在 JSON 校验前，峰值未分段重置。缺挂载只打印提示，三段代码在存档 notebook 中均无执行输出。**没有 Blackwell 实测证据。** [硬件检查](/D:/Projects/generalist-gaming-agent/notebooks/ggc_blackwell_bench.ipynb:22) · [模型加载](/D:/Projects/generalist-gaming-agent/notebooks/ggc_blackwell_bench.ipynb:68) · [测速与报告](/D:/Projects/generalist-gaming-agent/notebooks/ggc_blackwell_bench.ipynb:87)
- **可复现性和留出身份。** 测试强制读取被 `.gitignore` 排除的 `runs/...jsonl`，干净 checkout 没生成物会先失败。新 Agent 测试又实际调用 `gga.protocol`，CI 只安装 NumPy/OpenCV/Pillow，没有装入 GGA 契约。Mutate 清单 20 条视口齐全，adapter 对缺项静默回退 base，当前测试不会失败。盲区提示词要求可生成 10 款新机制，但没有冻结独立源码、seed、采样或禁调记录。句中“私榜 16 隐藏游戏的真实替身”也缺证据。强制所有 Idle 永不自启动会漏掉自动开场和自然进展机制，应该由配对 Idle 识别。 [忽略规则](/D:/Projects/generalist-gaming-agent/.gitignore:9) · [CI](</D:/Projects/generalist-gaming-agent/.github/workflows/chimera-v31-tests.yml:13>) · [视口回退](/D:/Projects/generalist-gaming-agent/src/game_forge/lockstep_adapter.py:90) · [盲区提示词](/D:/Projects/generalist-gaming-agent/docs/GAME_FORGE_BLINDSPOT_PROMPT.md:3)

## 3. 锁步纵切剩余失败：实测、根因与精准修法

同步对异步这次同时改了**时钟、截图序列、输入执行、OCR 分辨率和 OCR 完成时序**。旧 runner 同步解全图，真实纵切默认先 1/2 解码，640×640 直接成 320×320。不能只拿两份摘要把全部降幅归给 OCR。

| 样本 | 实测证据 | 最有证据支持的根因和修法 |
|---|---|---|
| **Keel mutate** | 旧跑先有 `visual_btn_0`，后用 `ocr_brief:CAST OFF` 进入 playing。锁步记录 `handoff_frame=48`、`handoff_phase=menu`、后续三个检查点仍是 menu、`raw_best=0`。 | 有效点击区是画面中央偏下的小圆。1/2 OCR 可能看不全双行，固定两轮后可落到纯几何，动态背景又足够喂确认捷径。纵切没导出当步候选和 OCR 原件，具体误点无法确认。修法是同控件 ROI 的原尺度识别、文字与几何联合定位、低质几何点击后必须有独立玩法证据。近邻几何失败后允许较新高质文字证据重开候选。 |
| **Key Warden mutate、Shutter Maze mutate、Late Banner 两例** | 记录分别在 **44、52、64、48** 帧 uncertain，`handoff_phase=playing`，三个后续样本也都是 playing；同步档四例均由文字候选确定交权。 | 旧 OCR 可以继续报告开局前标签仍在，导致真正进入静态 gameplay 的动作被提前判失败。另一方向是低纹理使前后像素不足以支撑分支。让验证等待与动作生效区间匹配的 ROI 结果，冻结旧候选队列，同时用棋盘、资源 HUD、选中布局等正向证据确认。避免“为验证再点击一次”。 |
| **Pend Window mutate** | 旧跑已出现 `brief_key:f` 后 `ocr_screen_key:j`，最终 `gameover` 且被报确定交权。锁步在**标作第 88 帧的交权样本**读到 `gameover`，是 uncertain，`raw_best=0`，后续也都是 gameover。 | 源码里正确键或 Space 能开场，之后漏过有效摆锤窗会扣命。按 HTML 的公式做 50 ms 无操作内存演算，约 **58 帧、2.9 秒**即可耗尽五命。因此“曾开场、验证卡住、首局已经结束”是强解释。**现有存档没有首次 playing 帧、死亡帧或逐步动作，`gameover@88` 不能读成死亡发生于第 88 帧。** 修法是把标题提示锚定当前页面，动作一生效就用局部正向玩法证据交权，终态有独立检测和受控重开。相位技能以后按通用时序机制补，门禁阶段先证明能及时、正确交权。 |

[Keel 点击判定](/D:/Projects/generalist-gaming-agent/games/S03_keel/index.html:102) · [Keel 锁步误报](/D:/Projects/generalist-gaming-agent/runs/forge_lockstep_v1/vertical_slice.json:97) · [静态样本原件](/D:/Projects/generalist-gaming-agent/runs/forge_lockstep_v1/vertical_slice.json:193) · [Pend Window 锁步原件](/D:/Projects/generalist-gaming-agent/runs/forge_lockstep_v1/vertical_slice.json:429) · [摆锤开局与掉命规则](/D:/Projects/generalist-gaming-agent/games/S17_pend_window/index.html:39)

最小归因实验是在**同一个修正后的锁步 harness、同一 seed 与视口**跑三臂：同步全分辨率 oracle、异步同分辨率、异步默认分辨率。每步记录 `OCR source_frame/age`、候选、申请帧、实际生效帧、验证证据、首次 playing 和首次终态。这样才能把**识别漏检、结果迟到、验证拒绝、已经死亡**四种故障分开。

## 4. 测试质量：37 项全绿仍会放行坏行为

- **Bootstrap 正向测试直接跳过收据。** 静态棋盘测试用人工 OCR 从 `ENTER` 变 `SCORE 0`，两次都没有 `last_action`，却要求第一轮确认。Keel 测试只检查人工提供的两个 OCR 框能合并，没验证 JPEG 解码和漏一行。Pend Window 测试止于“选择 J”，没走真实按下、首帧、静态验证、死亡与重开。加负例镜像：相同像素 OCR 漏检、菜单切设置、加载切标题、候选实发变 `skip`、有效回执晚一格和同页 stale OCR。 [Bootstrap 正向断言](/D:/Projects/generalist-gaming-agent/tests/test_bootstrap_handoff.py:32) · [无回执确认测试](/D:/Projects/generalist-gaming-agent/tests/test_bootstrap_handoff.py:113)
- **Future 与 reload 测的是人工布置的结果。** OCR 测试手工写一个已经完成的旧 Future，未测忙队列换代、`poll/offer` 间完成、同页旧 OCR 和关闭。reload 测试用两张相同纯色图，清理前就可能没有轨迹，只断言 epoch 与 `len(_tracks)==0`。要先制造可验证的旧 track/camera/forensic/lifecycle 状态，再断言全部清除，且首个重载条带不跨代做光流。 [Future 与 reload 测试](/D:/Projects/generalist-gaming-agent/tests/test_bootstrap_handoff.py:136)
- **账本旧测试保护了四帧释放，同时纵容旧统计。** 已有测试验证 `pre_input(5..8)` 和 `post_input(8)`，这是应保留的强断言。旧 dropped 用例只查 `grid_misses`，缺 `receipt_hits/misses/no_receipt` 矩阵。加错工具、重复回执、`notice`、落在源帧、目标帧晚一格、终止回执、未知中段、鼠标拖拽顺延和 watchdog。Agent 测 `record_intent` 的有效用例应再跑一轮，让 bootstrap 与账本消费实际 `skip` 回执。 [旧账本断言](/D:/Projects/generalist-gaming-agent/tests/test_action_ledger_and_clauses.py:21) · [dropped 用例](/D:/Projects/generalist-gaming-agent/tests/test_action_ledger_and_clauses.py:91) · [后校验 intent 测试](/D:/Projects/generalist-gaming-agent/tests/test_bootstrap_handoff.py:150)
- **Forge 单测没有调用 `run_episode()`。** 现有测试基本是验证目录大小、宽度下限、fixture 文件存在和类有 `step`。必须增加浏览器集成样例：在网格 `f` 的输入事件上立即修改 phase，确保 `pre(f)` 仍旧、`post(f)` 已新。再跑带失败注入的 `base → mutate → base` 进程复用、双 worker 不同 case/seed、固定终帧读分，以及缺真值/缺合同字段即 `ok=False`。 [当前 Forge 测试](/D:/Projects/generalist-gaming-agent/tests/test_forge_lockstep.py:17)
- **1,050 条变异测试有效，但集中在十类明显错误。** 当前通过不了的是坏 schema、坏 op、非法字段等；同 schema 的错误类型、重复 JSON 键、未注册事实、过期目标、不可变性和运行时续发均未覆盖。宏测试用手工 receipt，未走 `ActionLedger → 官方编译 → 匹配回执 → 效果窗 → 宏续发`。增加带边界值的结构测试、真实 `schedule()` 差分，以及 TTL 到期与 post/abort 同帧冲突测试。 [DSL 变异测试](/D:/Projects/generalist-gaming-agent/tests/test_ggc_dsl.py:109) · [宏与路由测试](/D:/Projects/generalist-gaming-agent/tests/test_ggc_macro_router.py:62)
- **Kaggle 测试需要测实际多模态调用。** 用一张可验哈希的截图和两块受控 crop，断言 processor 接收到视觉张量、请求/profile 标签正确、缺模型或错卡退出失败。先用轻量替身测试 notebook 调用链，再跑指定真卡。文本 fixture 继续用于 DSL 契约，视觉合规率必须来自独立视觉语料。 [Notebook 当前输入](/D:/Projects/generalist-gaming-agent/notebooks/ggc_blackwell_bench.ipynb:82)

## 5. Exact Patch List｜八刀以内

1. **锁死真值帧和终点。** 改 `src/game_forge/lockstep_adapter.py`，实现驱动侧带 epoch 的 pre/post truth，按实际网格取 `+1/+3/+6`，用同帧终点截断计分。强化 `ok`，校验完整 phase/score、视口、URL、driver 状态与读数新鲜度。**验收**：合成浏览器用例在同一格瞬时切相，严格断言 pre、post 与下一帧，缺帧和越时读分必失败。
2. **把新 adapter 接进唯一计分入口。** 改 `src/game_forge/runner.py`、`lockstep_adapter.py` 和 mutate 清单校验。按进程隔离或显式注入配置，保存实际 seed/query/viewport、代码与官方包指纹。旧 runner 标成历史诊断。未实现的 compiler mode 拒绝启动。**验收**：同进程顺序复用、异 case 并行、异常清理均无串局。40 条件完整输出，每个配对键恰有两个有效样本。
3. **修异步 OCR 与交权状态机。** 改 `src/ocr_helper.py`、`src/ui_bootstrap.py`、`src/chimera_agent.py`。落实最新任务槽、epoch/帧限、动作后 ROI 验证、正向玩法证据。缺回执、仅消失、仅 cut、子菜单或终态均不能确认。`UNCERTAIN` 禁止自动进入持续探针。**验收**：八例 **8/8 确认**，40 例 **≥37/40、FP=0/40**，静态样本进局后不再发送旧菜单动作。
4. **让下一网格命中可独立重算。** 改 `src/action_ledger.py`、`src/chimera_agent.py`、两个评测入口。使用实际返回动作、严格对应回执、定界后的事件和明确终止分母。区分回执缺测、拒绝、丢弃、旧回执和真实漏格。**验收**：当前内存复现中的错工具/旧帧不计 hit，所有分母能由逐步记录重算，首尾动作都有明确结果。
5. **补齐视觉页面世代与 P0 性能档。** 改 `src/neural_virtual_mod.py`、`src/local_observe.py`。清理全套页面状态，按真实时间戳取样，让未知动作停止因果更新。关掉回合间 HUD 后用外层计时。**验收**：至少 **2,000** 个有效决策，逐款和并发组达到 **p95 `<100 ms`、p99 `<125 ms`、下一网格 `≥99.5%`**，提交最长漏格与真实墙钟分位数。
6. **做完冻结评分的 40 对 Idle/Rule。** 在 `runner.py` 固化独立 Idle floor、相同局长及配对评分口径。至少 40 对有效样本，Idle 不自启动须由 phase 历史支持。**验收**：Rule 均值严格高于 Idle，最差四条件均差 `≥−0.02`，原始分、归一化公式和剔除原因可复算。当前四对全平是结果，不能靠补入未配对正分解决。
7. **修干净 checkout 和 Phase 1 动作隔离。** 改 `tests/`、CI、`submission/agent.py` 的打包验证。用可追踪的小 fixture 或确定性生成入口，正式 loader 烟测，旧 22 项全绿且规定边界 100% 有用例。`dsl/contracts/skills/macro/progress` 先封住本轮复现的类型、未知权限、动作归因和 lease 漏洞。**验收**：干净环境能独立重跑，未验证计划进真实动作 **0**。完整宏接管仍守其 Phase 2 门槛。
8. **补 Track C 的视觉真卡纵切。** 改 `scripts/generate_compile_requests.py` 和 `notebooks/ggc_blackwell_bench.ipynb`。视觉样本带真实截图/crop 与版本指纹，设备和量化硬校验，明确分开冷跑、十次热跑和 200 条正式样本。统计到校验结束，并发记录 P0。**验收**：实际设备、权重、视觉 token、合规与端到端时延均有机器可读回执。这一刀可并行推进，P0 规则跑分继续零 VLM；当前 notebook 不能用作 Phase 1 基座选择的通过凭证。

**最短复验链**是先用一个浏览器测试证明 pre/post 真值分得开，再把异步八例跑到 **8/8**，最后跑满 **40 对计分与 2,000 决策**。这三份新回执齐全，才重新裁决 Phase 0。