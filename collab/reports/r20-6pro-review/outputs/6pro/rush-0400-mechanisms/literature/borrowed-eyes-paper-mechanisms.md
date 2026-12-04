# PlayScriptBench / AutoPILOT：机制、接口和 Commit 2 审计

证据口径：下列外部机制均标 `[提案]`，含义是对 GGA 的移植仍待 600 秒配对验证；论文原始数字只描述论文自己的基准。代码执行结果标 `[CPU 功能验证]`。本报告没有新增 `[开发对照]` 或 `[正式榜分]`。

## 1. 来源绑定

| 证据状态 | 来源 | 已读取版本及位置 | SHA256 / Git SHA |
| --- | --- | --- | --- |
| `[提案]` 来源核验；迁移待验 | P1 | `PlayScriptBench-2611.27741.pdf`，21 页；正文 pp.4–9、附录 pp.15–21 | `655502f7196726046bd90a8cfcfad5198a8be72d955ce5bc4bb78938fb600c2b` |
| `[提案]` 来源核验；迁移待验 | P2 | `AutoPILOT-2611.28202.pdf`，33 页；正文 pp.4–6、附录 B/C pp.16–18、F.3 p.27 | `9ba84e453ebc09f016de057da413f4e408cd602ccc9c2c01baae2274b71eb38c` |
| `[提案]` 来源核验；迁移待验 | C1 | `external_sources/AutoPILOT/assets/praxis-controller.py`，20 行 | Git `27c5d935ca20d9241e66fd7a7a62e2896a5c9598`；文件 `b990c7abcb4b71a6a2978f09b944e76204a967badf245e9ba26c707d8cb4e05c` |
| `[提案]` 来源核验；迁移待验 | I1 | `external_sources/AFK-Bench-turn-based.csv`，40 个 Turn-based 条目 | `c53b7345d5a1af9d32aaf248ff02e81f02f941ef4fbe4cca3829b4abd9a7214c` |
| `[提案]` 来源核验；迁移待验 | I2 | `ARGON_GGA_GAME_INVENTORY-verified.csv`，257 行，仅读取元数据 | `b9f3b106c2cc1fdc959c5d8355d201aaca29fb9286bedbcaaab57768000fc006` |
| `[提案]` 来源核验；迁移待验 | B1 | `origin/codex/rush-0400` 取证时 `2998f4f`；`factors/borrowed-eyes/borrowed_eyes.py`、`agent.py`、`verify.py` | 只读旧候选；未改写其证据 |

本地根目录为 `D:/Projects/generalist-gaming-agent/`；外部代码相对路径前缀 `local_game_pool/`。官方论文定位分别为 <https://arxiv.org/abs/2611.27741> 与 <https://arxiv.org/abs/2611.28202>；本次结论来自上述已哈希绑定的本地 PDF 字节。

## 2. `[提案]` PlayScriptBench 的真正可移植边界

### 2.1 先修正数字的含义

P1 p.8 Table 2 的对象是 **Qwen 3.6 Plus**。`0.052` 是使用模型自己写出的 Stage 1/2 感知与接口；`0.600` 是换入作者 Oracle 感知与接口的 Stage 3 策略分，均为该论文 16 个游戏的归一化结果。两数相除为 11.54。这里证明了“感知错误会摧毁可执行策略”，没有给出一个可直接复制到任意新游戏、让 GGA 增益 11.5 倍的通用视觉实现。[P1 §3.3、§6.3、Table 2]

同一 PDF p.7 Table 1 报告 Qwen 3.6 Plus 的 Overall Stra. `0.562`；Table 2 和 Table 3 使用 `0.600`。表注说明了一些跨表汇总口径，但未提供足够逐项数据在本轮自行还原这个 Strategy 差异，因此保留两处原始出处。不能把 `0.600` 当作论文所有表的统一基线，更不能写成 Kaggle 得分。[P1 Tables 1–3]

“Borrowed Eyes”是本项目对宿主感知接口的称呼。PDF 中没有名为 `borrowed_eyes` 的函数、完整通用识别算法或可下载源码实现；清单也明确记录 PlayScriptBench 没有找到公开代码仓库。论文的 API 规格是逐游戏的 `perception_spec.py` / `api_spec.py`，完整文件内容未随本地论文提供。[P1 §3.1、Appendix A.6；source-manifest.json upstream_limits]

### 2.2 PDF 实际给出的 API

| 状态 | 可精确确认的接口 | 语义与缺口 |
| --- | --- | --- |
| `[提案]` | `perceive(frame)`；部分游戏 `perceive(frame, prev_frame)` | 输入 RGB ndarray，输出预先定义的 GameState dataclass；必须纯函数，无环境调用、无 I/O。没有公开统一的 GameState 字段集合。[P1 pp.4,18] |
| `[提案]` | `GameAPI` | 构造器接收感知状态 `SimpleNamespace`；p.4 Snake 示例调用 `GameAPI(st,{})`。论文没有列出完整统一构造器签名，不能补写一个声称原始的 `__init__(...)`。[P1 pp.4–5,18] |
| `[提案]` | 示例 `get_snake()`、`get_food()`、`get_empty_cells()`、`get_closest_obstacle()` | 每游戏 METHOD_SPECS 声明签名、返回型和比较策略。仅这些示例不能推出完整可用 API。Stage 2 要求 get 方法纯粹读取状态，不夹带动作策略。[P1 p.4 Fig.3、p.15 A.3、p.18 A.6.3] |
| `[提案]` | `play(env)` | 每帧重建 GameAPI 实例；退出条件是 `terminated=True`；禁止 `time.sleep()`，不能重新定义宿主 perceive/GameAPI。[P1 p.18 A.6.4] |
| `[提案]` | `env.reset()`；`env.step(action_id)`；`env.click(x,y)` | Stage 0 的显式动作接口，动作 ID 绑定每游戏映射。GGA 只移植调用分层，动作仍编译为官方通用工具。[P1 p.16 A.4.1] |
| `[提案]` | `env.screenshot(label)`；`env.get_score()`；`env.mark_game_started()` | 标注截图、读取可见分数、关闭开局检测。GGA 没有相同通用分数接口，不能伪造 score oracle。[P1 p.16] |

### 2.3 论文真正提供的算法流程与反馈

`Explore → Perception → API Construction → Strategy Composition`：先生成短探索脚本，执行后把首尾和等间隔关键帧、最多八张带标签截图及 stdout 交给 analyst；analyst 输出游戏阶段、动作效果、布局、动态、非显然机制的定性观察。它被明确要求不猜坐标和色值。随后视觉阶段收到三张有内容的示例帧和固定数据类，在最多五帧上自检输出字段。API 阶段包装状态，策略阶段只看接口签名、文档和常量，生成控制器。[P1 A.4、A.6]

这是一项“测量由宿主负责，策略只读测量”的模块化启发。不能把论文里每游戏的 Oracle 或动作映射移植成标题特化规则。GGA Commit 2 因而仅提供屏幕候选、可归因方向、可审计短宏；候选框仍可能不是按钮，方向集合可以为空，隐藏游戏状态不被读取。[提案；P1 §4.1、A.6.2–A.6.4]

论文具体提示词约束是：Stage 0 输出单个探索函数；Stage 1 输出单个纯感知函数，复用已定义数据类；Stage 2 只补 GameAPI 类体；Stage 3 使用现有 perceive/GameAPI 组装策略。Syntax retry 上限分别为 2/2/2/3；Stage 0 脚本 90 秒 wall timeout，Stage 3 每次执行 60 秒，初筛种子 `[42,123,456]`。Stage 2 反馈包括前一版本与最多 600 字符首个崩溃；Stage 3 反馈包括得分、生存时间、状态、最多 3000 字符 stdout、2000 字符错误日志和前一脚本。[P1 p.18 A.6、p.19 Table 10]

这些 timeout 属于论文沙箱。**它们不是本项目“90 秒 GPU 批测”吞吐保证。** 论文实际 Stage 3 比较在不同种子下复用脚本，且浏览器在模型推理时暂停；这与 GGA 20 FPS 实时时钟不同。[P1 §4.3、Table 3、A.9.4]

## 3. `[提案]` AutoPILOT 的精确 API、切换和守卫

### 3.1 三模式与六种唤醒

| 状态 | 模式/API | 论文行为 | GGA 对应 |
| --- | --- | --- | --- |
| `[提案]` | `act(action)` | 单输入；会停止运行中的 macro/controller | 普通官方 Action；当前定时程序未完成时本轮禁止强行替换 |
| `[提案]` | `run_macro(actions, …)` | 不看屏幕顺序执行，最多 200 动作；`on_reset=stop` 默认停止，`continue` 从头开始 | 仅迁移“短计划有边界”，改成 3–8 步、逐步 ACK/完成推进 |
| `[提案]` | `run(api)` | 在后台 CPU 沙箱执行 Python；观察、动作后可再次观察 | 现有 `def control(s)` 单 tick 调用，保留原 AST 限制 |
| `[提案]` | `api.observe()` | 最新 `720×1280×3` RGB，加游戏时钟、预算和 reset epoch | 只提供当前已有截图派生状态和 epoch，不借用游戏内部状态 |
| `[提案]` | `api.act(action)` | 与 act 一致的动作 schema，每次消耗环境步数 | 返回当前单个合法命令，宿主编译为 Action |
| `[提案]` | `api.request_handoff(reason)` | 唤醒模型时程序可以继续运行 | `s.request_handoff(reason)` 记请求；完整程序结束后释放输入，再由现有 Coach 入口重询 |
| `[提案]` | `api.notify_reset(reason)` | 记录重启、增加 reset epoch；不必唤醒模型 | GGA 沿用已验证 reload/relaunch 清理；不照搬“跨死亡继续旧控制器” |

完整类型注解和 `run_macro` 的全部 keyword 签名未公开；以上是 PDF 明确列出的名称与参数语义，不能把省略号伪装成完整 SDK 源码。[P2 §3.2–3.3、Appendix B p.17]

六种返回原因分别是：controller 请求 handoff、函数正常返回/异常、macro 耗尽、决策屏事件、屏幕场景变化、120 秒 timeout。控制器沙箱为 1 CPU、1 GB 内存、60 秒 CPU 时间、120 秒 wall，上层每 0.25 秒检查 wake。宏与控制器不运行模型 token；只有 handoff 后旧控制器继续健康运行时，模型推理与控制才重叠。[P2 pp.4–5,17]

论文 screen watch 是“与约一秒前相比至少一半画面变化，随后保持三帧”，可选静态检测是“发动作但画面十秒不变”；默认停止，也可只唤醒。它没有三对齐/背景校准的严格因果标签。因此本任务的 `45% + 4–6 次完整 NO_EFFECT` 是新的 `[提案]`，不能称为直接复制论文已验证算法。[P2 p.17]

### 3.2 40+40 之外还有第三组

AFK-Bench 是 **120 款**：40 Hostile Real-Time、40 Benign Real-Time、40 Turn-Based。分类通过**停止输入 60 秒**检查死亡/失血、继续变化、无变化，另对需要先玩一段才出现风险的游戏做二次探测。它不是运行时“连续两帧不变→回合制”的分类器。CSV 的 40 条只对应 Turn-Based 子集。[P2 §4 pp.5–6；I1]

论文一个控制器步的实测中位数 **0.41 秒**，约 0.2 秒用于动作，剩余用于截图、状态读取。控制器占 Hostile/Benign 两类动作步 98%/89%，不等于 5 Hz GGA 控制已经实现。附录还报告 83% handoff 后控制器在一秒内停止；强制维持控制与推理重叠的 36 任务变体为 7 胜，比较组 8 胜。可迁移的是条件让路和有理由交接，不是无条件增加并行控制。[P2 pp.5,9,27 F.3]

### 3.3 20 行 praxis-controller.py 只能提取模式

C1 L1 `run(api)`；L3 上界 240 次；L4 每次读取 `api.observe().rgb`。L6–7 用固定屏幕 y=560:680 与蓝色色阈值找船；L9–12 用固定洋红/红色阈值并裁掉 HUD 找子弹；L13–18 选择躲避/左右摆动并按固定边界纠偏；L19 `api.act` 同时发 `x` 与方向，持续 0.18 秒；L20 请求 handoff 并给出“检查分数和生命”的理由。[C1]

移植部分是“每步重新读屏→有限状态决策→有界动作→明确交接理由”。固定色值、分辨率、HUD 裁切、船边界和武器键是单游戏案例，全部留在来源审计中。它没有可提取的通用按钮/网格识别实现。[提案；C1 L6–19]

## 4. `[CPU 功能验证]` 旧 BorrowedEyes 候选的源码缺口

| 状态 | 旧源码锚点 | 发现及本轮修正 |
| --- | --- | --- |
| `[CPU 功能验证]` | `borrowed_eyes.py` 的 `observe` / `baselines` | 无显式 scene_epoch；baseline 匹配 crop 和图像均差，没有 TTL。新 ledger 在 scene/crop/观测缺格边界失效，并限制背景龄 30 格。 |
| `[CPU 功能验证]` | `observe` 中先赋 `self.dirs` 后找 comparators | 缺背景时返回 INSUFFICIENT，仍可暴露方向。新实现只在背景已匹配且同一个被跟踪对象净位移成立后暴露方向。 |
| `[CPU 功能验证]` | `agent.py` L2678–2690 `_ctl_step` | 只有控制器动作调用 `borrowed.start`；Actor 保底复读没进同一审计。新实现挂在唯一 `_send`，覆盖两条路径。 |
| `[CPU 功能验证]` | `agent.py` L1168–1187 `step_macro` | 旧版拼接 1–4 条命令为一个程序；没有逐步完成/ACK游标。新实现 3–8 步、每步只发一个程序，完成或受阻/不明中断后交接，TTL 8 秒。 |
| `[CPU 功能验证]` | `borrowed_eyes.py` `_result` | 10 格冷却存在，30 格全局释放缺失。新实现两者都有。 |
| `[CPU 功能验证]` | 旧 `BORROWED_EYES_HELP` / `consume_handoff` | defeat marker 与眼睛开关捆绑。新 Commit 2 完全移除 defeat 判定。 |
| `[CPU 功能验证]` | baseline `CTL_COACH` 与 `SYSTEM_PLAN` 尾行 | 两处直接要求大多数 puzzle/menu/management `CODE:none` 或 fast-real-time-only。只追加新 API 文本无法消除矛盾；新开关启用时精确替换这两处范围限制。 |

旧 CPU browser 验证使用作者手写的三段控制器；Crate 测试将八个旧 wall 事件转换为合成静态图片/SDK回执。它们可以说明编译、输入合法和事务逻辑，不能计入模型控制器合成率，也不能证明 Crate 旧 GPU 停滞已被此机制解决。[B1 `verify.py` L113–162、L184–229；旧 README]

## 5. `[提案]` 本轮 Commit 2 的保守实现契约

实现文件为 `evidence.py`、`integration.py`、`build.py`，合计约 500 行（不含测试），开关默认关闭。`build.apply_to_cells(nb)` 仅在基线 Cell 13/19 的唯一锚点插入钩子，并把自包含源代码嵌入 Notebook；运行时不依赖外部来源目录。

单输入所有权绑定为“本地单 pending 序号 + emitted tool + 收到的 received_frame + SDK 定义的下一 grid effective frame”；SDK 没有 request ID，不能编造一个官方 ID。前图采用 effective grid 发布、但输入尚未施加的图；后图必须在完整程序结束且按键/按钮均已释放之后。缺前图、receipt 不符、场景/裁切改变、观测缺格、输入混叠均终止为 `INSUFFICIENT_EVIDENCE`。[SDK `game.py` L316–343、L444–467；本轮 evidence.py]

背景必须来自相同 scene_epoch/crop、相同长度、相近前图的两段**不重叠** no-op 窗口，且最近 30 格内有效。最终保守实现只接受**两段完全静态背景**；`NO_EFFECT` 还要求 effective..end 每一个 20 FPS SDK 帧存在且原始 JPEG 哈希全程一致。缺帧、同帧哈希冲突、周期内改变后回原图、动态背景同 ROI 掩盖更强动作，全部为 `INSUFFICIENT_EVIDENCE`。不能用背景变化 mask 覆盖动作变化。`score_or_progress_delta` 保留 null：这只能确认净可观测画面未变，无法排除购买计数、延迟奖励等隐藏状态变化。[提案]

CPU 功能测试覆盖：完整窗口、缺回执、drop、scene/crop、缺格、背景过龄、两次无效与10格冷却、30格释放、NPC视觉变化不冒充因果效果、有/无背景的方向见证、宏逐步推进与受阻交接、实际 AST 编译与官方释放工具 validate、开关关闭兼容。追加动态背景幅度、transient 回原图、同帧哈希冲突及不能复活的回归。每个结果记录 frame_coverage，不把缺背景或缺完整帧样本填成0效果；六个完整有效周期也不能简写为六个tick。生成的候选没有 GPU 或 600秒分数。性能 JSON 同时保留初次未达 `<2ms` 的结果和优化后复测结果，不能选删慢结果。

## 6. `[提案]` 快照池与 90 秒批测注意点

I2 的 replicated_dev 并非总共29条：实际63条、全部 file_present=True；其中 audit_status=ready 为30，去掉 `pulse_fredygames` 后才是29。open_gameworld 35条中有10条 excluded、1条 duplicate，其余24条 ready/conditional。后者即便文件已落盘也不能直接变成“全部可用”；条件项要逐条记录页面可加载和依赖结果。inventory 没有 family_cluster_id 列，因此选择器需额外固定家族映射；pulse 的三份同源整体排除。[I2]

50局×25秒=1250秒有效模拟时间。想在15分钟完成，还需至少两个并发浏览器或加速锁步，实际耗时由启动与截图开销决定，应实测后填账本。21个 open_gameworld + 29个 approved replicated_dev 只是开发集，不能代表封存集泛化。[提案]

90秒是限额，不是吞吐事实。30–50包做 off/on 配对为60–100次完整 Coach 请求，需独立统计预热后有效吞吐；未完成请求记 `TIME_BUDGET`，不能伪装成 `CODE:none`。在相同快照、同一模型和思考设置下，比对弃权率、编译错误率、20帧运行错误率、合法非skip输出率，并按七种预声明机制分层。冻结的 s_seq 不会对新动作作出真实反应，因此只能报告**可挂载率/离线动作有效性**；真实可归因控制效果仍需随后600秒环境闭环。[提案]

`[CPU 功能验证]` 最后接口核验新增真实控制器 `x,y = s.ui_buttons[0]` 解包及 0..999 范围断言，
最终为17项独立证据回归与8项实际AST功能检查；公开接口只提供中心二元组，宿主六元候选框保持内部。
此次未修改冻结的 evidence.py，也未重跑性能。
