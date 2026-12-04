# rush-0400：七篇论文机制审计、三项候选与放行账本

## [提案] 裁决：保留 restart-only 主线，三项候选默认关闭

[CPU 功能验证] 本轮已经做成三份**从同一个 restart-only Notebook 独立构建**的候选及一份组合候选，交付实际源代码、逐 cell 构建器、精确代码 Diff、固定哈希、59 格 CPU 原始轨迹和可运行的批测脚本。当前不能把三项一起打开去冲榜：最终 RTC 配对是 **27/59 漏格、14/59 非 skip，对照也是 27/59、14/59**；Eyes 新增完整状态路径的 `<2ms` 性能门没有通过。功能正确与速度达标分开裁决。[最终 CPU 账本](cpu/final-350ms/analysis.json)、[构建/功能回执](cpu/final-validation.json)、[Eyes 性能说明](commit2/README.md)

[提案] 因此本轮交付的是可审查、可复现、默认关闭的候选，**不是已通过 600 秒实验的增分补丁**。没有启动新 GPU 作业、训练、学习型动作排序或 Qwen4 FP8；没有发新 Kaggle 提交。三个开关互不依赖；未改变模型、采样和 `COACH_THINK=2000`。下一轮首先消除热路径与证据可判定覆盖率的阻塞，再按单因素→组合的顺序晋级。

[正在跑的实验] **2026-12-04 19:43:45–19:43:48（Asia/Singapore）** 的最终只读查询中，正式提交 `59335053` / `59335054` 均为 `SubmissionStatus.PENDING`，public/private分数均空；[最终回执](crate/official-live-query-final.json)与[19:14首次回执](crate/official-live-query.json)分别保留。既有Colab B/E路本轮没有取得新结果，不补写其结论。`0.400 / 0.450 / 0.500` 都是目标，不是此次 CPU 或开发实验的结果。

## [提案] 入口与版本身份

| 证据状态 | 身份 | 固定值或入口 |
|---|---|---|
| [提案] | 审计分支的冻结起点 | `codex/rush-0400@2998f4f17abb966f8686fca17498e76ba1ab1df6` |
| [提案] | 上游原版身份 | `be7b10e28b7a3ad4dc283537bacaf25913b40908` |
| [提案] | PR18 被测身份 | `bd64619a0206bff35b330f47077058982ddb73c1` |
| [提案] | restart-only 构建输入 | `collab/reports/r20-rush-0400/entry.ipynb`；SHA256 `7e021ad14989fd289f04fe711fe56a7243ed143cdbee74aa9adcf330351fea99` |
| [提案] | 独立 RTC / Eyes / Modal | [RTC](candidates/final/rtc/manifest.json)、[Eyes](candidates/final/eyes/manifest.json)、[Modal](candidates/final/modal/manifest.json) |
| [提案] | 三因素组合 | [组合 Notebook](candidates/final/combined/agent.ipynb)、[实际代码 Diff](candidates/final/combined/agent.patch)、[哈希](candidates/final/combined/manifest.json) |
| [CPU 功能验证] | 全开关组合 | [八种开关回执](cpu/composition-final.json)；实际 Notebook 类 + 官方工具 schema，模型仅作 stub |
| [开发对照] | Crate 全量证据 | [Crate 审查](crate/CRATE_EVIDENCE_REVIEW.md)、本目录 `crate/*-12-60*` 逐格表、原始压缩 trace |
| [提案] | 七篇/九个上游与接口 | [总来源索引](literature/source-index.json)、[五篇机制审查](literature/paper-mechanisms.md)、[PlayScriptBench/AutoPILOT 审查](literature/borrowed-eyes-paper-mechanisms.md) |
| [提案] | CPU50 → GPU90 | [运行说明](snapshot/snapshot-synthesis-runbook.md)、`snapshot/` 下的选择器、采集器、请求打包和批测工具 |
| [提案] | G4 单因素/600s 配对 | [运行与裁决](g4/runbook.md)、[放行计算器](g4/evaluate_gate.py)、`g4/run_pair.py` / `run_episode.py` |

[提案] 本报告cell均为Notebook JSON的**0基索引**。实际运行源位于 Cell10（后端）、13（QwenAgent/Controller/Compiler）、19（StartStep外层）；Cell17是 `o1_pickers.py`，Cell18是 `o1_agent.py`，不能按用户给定的数字位置误认Actor等待循环。`agent.patch` 是10/13/19运行cell拼接后的精确 unified diff，避免单行Notebook JSON隐藏真实改动；构建器在原Notebook唯一锚点应用同一修改并更新Cell20证明哈希。每个输出带独立Notebook / agent.py / cell源哈希，不能把报告提交SHA当作被测源码SHA。

[开发对照] 取证时 rush 分支已包含 `7892e38`、`2998f4f` 的实验候选附件，不能再把该 HEAD 简写为“只有 restart 清理”。本轮输入仍是其中未叠加这些实验逻辑的 restart-only `entry.ipynb`；原工作目录及其分支保留，全部工作在独立 worktree 中进行。

### [提案] 四层证据合同

| 证据状态 | 字段 | 可以证明什么 | 不能代替什么 |
|---|---|---|---|
| [提案] | `input_accepted` | 官方 `ok==True` 且无dropped，唯一输入回执已送达浏览器事件队列 | 游戏已响应该动作 |
| [提案] | `visual_response` | 完整窗口里的原始像素变化 | 动作因果；NPC、粒子、倒计时也会变化 |
| [提案] | `attributable_action_effect` | 响应窗口、scene/crop、唯一输入严格对齐，扣除同场景no-op基线后的净状态见证 | 分数或关卡推进 |
| [提案] | `score_or_progress_delta` | 真实可观察分数、关卡纪元或生存推进 | 由输入接受/像素变化推测出来的奖励 |

[提案] `NO_EFFECT` 仅用于三对齐、完整执行、背景校准都满足后的净可观察变化为零；未送达、截断、混叠、缺帧、背景未知均为 `INSUFFICIENT_EVIDENCE`。后者从不进入失败惩罚或点击冷却。原始证据缺失时保留null，既不补成0，也不把旧报告里含义较弱的 `ACCEPTED_NO_EFFECT` 改名成这里的NO_EFFECT。

[提案] 上表是目标合同；当前实现的 `visual_response` 数值仅是112×80缩略图首尾阈值差分，**不是完整窗口原始像素差分量**。完整窗口另外用原始JPEG哈希与 `frame_coverage` 审计。中途变化后恢复可以让缩略图首尾差分为0，但完整窗口仍留 `INSUFFICIENT_EVIDENCE`，不会据此惩罚。不能把这个代理量写成已取得原分辨率的完整视觉因果轨迹。

## [提案] 1. 源码级机制提取与移植

[提案] 下表的标签指**向 GGA 的移植尚待验证**。论文和源码已经读取，但论文分数属于各自基准；它们不是 GGA 的开发对照或正式榜分。完整页码、文件行范围和内容哈希在两份机制审查与总索引中。

| 证据状态 | 来源与准确位置 | 实际机制 | 本轮采用的边界 |
|---|---|---|---|
| [提案] | SIGame PDF p4 Eq1、p33 Eq6–8；`realtime/direct_model.py:247–298`、`runtime.py:154–255` | 单在途 FIFO；把 committed queue 作为模型上下文；回复只向**接纳时剩余队列**追加新后缀；源码按配置 `c=ceil(latency_ms/200)`、`lead=c+1` | 实际推理可慢于配置的response floor，floor不是上界；尾部预测新后缀，不重复前缀、不覆盖SDK活动程序，丢弃旧scene/crop/owner回复 |
| [提案] | SIGame `skills/game-policy/SKILL.md`、`coding/realtime_mcp.py`、`coding/submission.py`；PDF A.2–A.3 | `step(frame,state)->(action,state)`、`context()`、短代码提交/查看视觉反馈/修订循环 | 保留 GGA `control(s)` 与已有 reset 清理；不带外部 OCR/SAM/JEV 服务，不带隐藏得分 oracle |
| [提案] | PlayScriptBench PDF pp4–5、18–19、Table2 | `perceive(frame[,prev_frame])` → 每游戏 GameState → GameAPI → `play(env)`；感知和策略接口分离 | CPU 提供候选中心、方向见证与短宏；不把每游戏 Oracle 写成通用检测器 |
| [提案] | AutoPILOT PDF pp4–6、17、27；20 行 `praxis-controller.py` | `run_macro(actions,…)`、`run(api)`、`api.observe/act/request_handoff`；正常返回、异常、宏耗尽、决策屏、场景变化、超时可唤醒上层 | 只迁移有界执行、条件交接；不复制固定色值、HUD 裁剪、特定边界和武器键 |
| [提案] | GameWorld fine-control `runtime_config.py`、`coordinator.py`；PDF pp25–27 | 默认 400 steps、键动作 100ms、history=2 轮、`pause_during_inference=True`；记录 requested/wall duration | 采用动作校验、生命周期与耗时留证；不使用 `gameAPI.getState/reset` 特权，不复制暂停推理协议 |
| [提案] | GameDojo `keymouse.py`、`bossbench_llm/run.py`；PDF pp20–21、26 | 200ms packet 为 6×33.3ms；显式 held/pressed transition；论文 history=2，CLI 默认20；仿真 lag=`floor(latency/0.2)` | 采用输入保持/松键的精确语义；GGA 一帧50ms，不能直接照搬33.3ms子步或仿真lag计数 |
| [提案] | GameScaling `action.py:68–81,196–217`、`policy.py:52–75,180–229` | 闭合 `</think>` 后严格解析；`history_len=5`、`history_think=0`、`lenient_parse=False`；reset 清理 | 仅提取解析边界与真实执行历史，不训练、不换 Qwen3.5 权重或动作词表 |
| [提案] | PlaySuite PDF pp23、25；README | readiness polling、浏览器复用；历史/few-shot/额外 strategy 字段不保证改进 | 浏览器复用是后续优化候选，本版每局新浏览器；本地仓仅 README+两图，不能声称已取得可执行 harness |

[提案] **必须纠正三项收益叙述。** SIGame 的 `30.90% → 47.80%` 比较训练后 RTC-2B 与 Qwen3.8-27B 代码开发，预算分别是一次180s与最多八次60s、最佳有效提交，不能归因于一个 prompt。PlayScriptBench 的 `0.052 → 0.600` 是 Qwen3.6 Plus 自写感知/API 换成作者 Oracle 的消融，不是公开通用 CPU 算法的11.5倍收益。AutoPILOT AFK-Bench 实际为120款：40 hostile、40 benign、40 turn-based；分类实验也不是“两帧静止判回合制”。[论文/接口核验](literature/borrowed-eyes-paper-mechanisms.md)、[SIGame 预算核验](literature/paper-mechanisms.md)

[提案] **没有原始 SIGame `progress==0` 修订模板。** 原源码公开反馈将 `success=None`、`success_available=False`，不公开私有得分。完整 system/developer prompt、控制器接口与 revision reminder 已提取到 [sigame-prompt-extracts.txt](literature/sigame-prompt-extracts.txt)。本轮失败摘要是新拟定的 GGA 适配：给 Coach 完整程序、receipt、生效/结束帧、scene/crop、背景校准、四层结果，再要求修订假设；未知就请求新证据，不能谎称论文提供了“零分自动改写”的现成模板。

[提案] 九个上游的本地实际形态是十个 checkout：GameWorld main/fine 是同一上游两个版本，js13k 资源索引和生产游戏是两个上游。`open_gameworld` 的35入口与 js13k 的2,800目录是外部游戏资产，只有准入子集可用于开发，不是可直接复制的控制策略；没有遍历封存游戏源码。AutoPILOT 是站点/资产/示例，PlaySuite 代码尚未公开，PlayScriptBench 没有本地可用完整代码仓。来源资产的完整与不完整都在总索引中显式标记。

## [CPU 功能验证] 2. CaveBots：断流的可证实链条

[CPU 功能验证] **必须先区分实际fixture与理想化时序。** 本轮130ms对照源码SHA为531e042c…，使用 `commit_until / el+lat_est` 近似提交窗口，而不是一个直接读取 `program_left_s` 的等待循环。模拟Actor返回 `tap ArrowUp`，Compiler转成 `press_key`，官方SDK默认按下100ms；不能把这59格追认成每段600ms固定程序。实际请求只在主循环走到Actor分支时发起，线程虽在后台，图片/跟踪/下一格收取仍占前台预算。源码与SDK锚点另存 `cpu/source-location-audit.json`。

[CPU 功能验证] 这个tap的 `entry.commit=0`，因为编译器只给sequence记非零commit；该130ms版本也已删除原版250ms人工padding。源码真正支持的串行化是 `DeadlineActor.decide`：一条pending；消费ready回复后立即return，不在同一调用中发下一请求；busy同样return；后续调用才发新请求。本机前置视觉工作常已耗尽130ms等待预算。`14`不是代码里写死的上限，早期复跑也出现13/11；计数要与请求、接收、生效和实际输入覆盖分别核对。

[提案] 若另一个明确记录的程序确实覆盖0.6s，且必须等它结束才开始0.35s推理，则忽略CPU与dispatch也至少0.95s一轮，约1.05Hz；再经过200ms网格取整，会有一到两格空洞。这解释该串行设计的风险，**不是本次14/59的逐格实证解释**。59格真实情况必须以原始时间轴、程序长度和请求起止为准。

[提案] SIGame 的覆盖条件是 `P>=L`、`C=T>=L`、`H_plan=P+C>=2L`。本题 `.35s` 阈值与 `.2s` 轮询不保证 `P=.35`：若第一次命中时只剩 `.2s`，350ms推理天然超出覆盖150ms，再加准备图片、排队与下一格生效，不能许诺“0ms衔接”。本轮保留用户给定阈值测试，没有暗改成更长 horizon，也没有中途续发同一个 tap 来做大非skip数。[RTC 公式与代码锚点](literature/paper-mechanisms.md)

### [CPU 功能验证] 固定 350ms 注入、59 格实际时间轴

![CPU 59-grid timeline](cpu/final-350ms/timeline59.png)

[CPU 功能验证] 图中灰色表示没有该格决策记录；蓝色为真实 `skip`，它可能仍让正在执行的程序保持输入；绿色才是实际非skip提交。紫色三角表示观测到活动程序。两份 CSV/JSON 各59行，保存观测帧、回执接收/生效帧、`program_left_s`、held、端到端时长；没有记录的格不会补成 skip。Actor 请求实际 wall 起止另存 `*-actor-events.json`，无证据的 source-frame/服务器槽位字段保持 null。[对照逐格表](cpu/final-350ms/control130-59grid.csv)、[RTC 逐格表](cpu/final-350ms/rtc-59grid.csv)

| 证据状态 | 版本/运行 | 漏格 | 非skip | 验收 |
|---|---|---:|---:|---|
| [CPU 功能验证] | 用户给定旧同步注入记录 | 41/59 | 14/59 | 历史记录，不是本轮新运行 |
| [CPU 功能验证] | 用户给定130ms旧记录 | 31/59 | 14/59 | 历史记录，不与新版本混池 |
| [CPU 功能验证] | 本轮早期配对：130ms / RTC | 31 / 34 | 13 / 11 | 两臂失败；原始结果保留在 `cpu/` |
| [CPU 功能验证] | 最终版本同机配对：130ms | 27/59 | 14/59 | 不满足门槛 |
| [CPU 功能验证] | 最终版本同机配对：RTC | 27/59 | 14/59 | 不满足 `<=12` 与 `>=28` |

[CPU 功能验证] 最终 RTC agent SHA256 为 `c42bfe7ff26036c0f01fce29f0e7bae8152690b23461e2b2319adf5832cb666e`；15次请求中14次尾部预取，11次应用、3次过期丢弃、0请求异常。总非skip14与Actor应用11不是同一统计项。最后一轮没有证明该补丁降低漏格，也不能从早晚两轮的机器波动选取一对好数字来宣称增益。

| 证据状态 | 最终配对的 CPU 耗时 | 130ms 对照 | RTC |
|---|---|---:|---:|
| [CPU 功能验证] | `agent.step` p50 / p95 | 230.54 / 384.71ms | 205.19 / 277.98ms |
| [CPU 功能验证] | `ctl_view` 均值 | 111.37ms | 94.43ms |
| [CPU 功能验证] | `CtlTracker.update` 均值 | 68.88ms | 61.58ms |
| [CPU 功能验证] | 模拟 Actor 调用均值 | 350.87ms | 350.55ms |

[CPU 功能验证] 本机真实关键路径仍经常跨过200ms预算；预取只移走了等待 Actor 的一部分，未消除视图转换和跟踪成本。分项可能嵌套，不能把所有条目相加。CPU 的此项发现不能倒推为旧 GPU 395ms 或1,930漏格的唯一原因。[完整分项](cpu/final-350ms/analysis.json)

[提案] 下一项应是**单独的 CPU 热路径因素**：在精确相同输入、模型和时钟下定位不必要的全图扫描、缓存不变图像的派生表示，保留需要的控制器语义；再测试延迟分位数驱动的预取窗口。不能把这些额外优化悄悄加进本次 `.35s` 候选后仍称原实验单变量。一个0.6s程序覆盖三格时，一次非skip就足够；合法覆盖格数、空队列格数、漏决策格数、非skip提交次数应分开计数，禁止靠重复输入达到28。

### [CPU 功能验证] 超时与 MAXREQ=2

[CPU 功能验证] Cell10 的 `ACT_SECONDS=.25` 是补齐最短思考时间；`PLAN_SECONDS=2.5` 是 timing 配置，不能据字段名当作 HTTP 超时。实际 line 请求 timeout15s，思考型 Coach 主请求150s、fallback60s。旧130ms软截止使用 `Future.result(timeout=remaining)`；remaining是该步截止时间减去前台已消耗时间，非固定额外等待130ms。它只结束本次等待；线程执行中的 `Future.cancel()` 无法终止HTTP。Cell8 启动参数确实是 `--max-running-requests 2`。[RTC 源码](commit1/rtc_runtime.py)、原基线 Cell8/10

[CPU 功能验证] 新 `RTCTransport` 独占连接，持有取消令牌，响应头前每50ms检查取消；关闭 socket/response 后仍保留请求槽，直到线程真实退出，防止本地重发堆积。真实本地 TCP 延迟响应测试证明可及时回收客户端；`X-Request-Id` 只作跟踪，代码明确 `server_abort_confirmed=False`。

[提案] **部署端孤儿请求尚未定案。** 没有取得当时 Pennyroyal wheel 的服务端 request-id映射、断连处理分支与 scheduler 释放日志，不能拿 SGLang 当前 main 的行为证明该部署。G4 验收必须分别记录取消时刻、客户端退出、对应服务端 rid终结、下一请求调度等待以及活跃请求数。只关闭客户端连接不算服务端门通过；禁止猜测rid或调用会误杀Coach的全局abort。

## [开发对照] 3. Crate：319之后实际证据支持什么

| 证据状态 | 对照 | 已确认结果 | 不能推出的结论 |
|---|---|---|---|
| [开发对照] | c047ac77 三局600s | 均分 `.553492→.466455`；Crate `579→344`；两臂 `controller_active_grids=0` | 不能外推为官方榜分；不能唯一归因于回执文字 |
| [开发对照] | 六款180s快测 | 六局完成，均分差 `-.00521825`；另一次Crate `344→675` | 不是600s轨迹，也未固定全部推理随机性 |
| [开发对照] | 180s回执文字消融 | `344→344`；fallback `3→1`；首次采样344 `140.05→160.05s` | fallback减少不等于解题增益；两局不是600s |
| [开发对照] | 两臂第301帧检查点 | 15.05s时已到319 | 真正拿到319发生于前一检查点到301之间，不能精确写成15.05s |

[开发对照] `t=12–60s` 每臂共241个预期格：标准臂126有决策/115缺记录，去文字臂111/130；非skip为74/76；已记录回执均 `ok=true`，原数据省略 `dropped`，原样保留而非伪造原始 `[]`。动作含方向、sequence、click和move，绝非一个程序整段不变。详见逐格表与 [完整 Crate 证据审查](crate/CRATE_EVIDENCE_REVIEW.md)。

[开发对照] **请求的画面净差分、背景校准、scene/crop、Coach `PLAN/ACT/CODE` 原文、控制器生命周期未被旧 runner 保存。** 因此这些列均 null，归因是 `INSUFFICIENT_EVIDENCE`。该版本实际字段名是 `ACT`，不是 `NEXT`。源码有 `ctl_events / ctl_note / Controller.err`，不能说“异常完全静默”；准确说法是内存事件未归档，无法复原那一局。

[开发对照] 可以直接定位到的诱因是 bd64619 Cell14 L841 的 puzzle/menu/management `CODE:none` 指令及L917的 fast-real-time-only 限制。它支持把控制器适用范围扩到有观测依据的短状态机，但尚不能证明本局实际是none、编译拒绝、首次调用前停止、还是异常卸载。[提示词与生命周期源码锚点](crate/CRATE_EVIDENCE_REVIEW.md)

[CPU 功能验证] 已有确定性回放15–135s中，标准臂297次输入含132次位移、92次撞墙，最长连续同位撞墙为72.40–74.75s的8次向下；去文字臂也有大量位移与局部无益重复。它支持检查计划质量和局部重复，不支持“319后所有动作都是严格NO_EFFECT”。回放的内部wall事件不替代原GPU完整因果证据。本轮没有为此重读封存源码或按单局调参。

[提案] 下一轮使用 [coach_trace_extension.py](crate/coach_trace_extension.py) 追加到现有 trace 行，保存被应用的Coach原文、请求身份/截图hash、控制器生成/编译/运行/交接事件、官方回执与窗口。它不新建调度器、不发额外模型请求；后台被丢弃的回复仍需 future日志补充。7项合成CPU适配测试已通过，但完整记录会增加耗时，必须两臂一致计入wall预算。

## [提案] 4. 三个独立因素的代码合同

| 证据状态 | 因素 / 开关 | 改动位置与 Diff | 晋级前必须满足 | 回退/停止 |
|---|---|---|---|---|
| [提案] | C1 `GGA_RTC_PREFETCH=1` | Cell10/13/19；[Diff](candidates/final/rtc/agent.patch)、[代码](commit1/rtc_runtime.py) | 同59格350ms：漏格<=12且非skip>=28；旧队列不重播；服务端释放单独核验 | 当前数值门失败；任一旧epoch挂载、执行中替换、客户端请求堆积即停 |
| [提案] | C2 `GGA_BORROWED_EYES_CTL=1` | Cell13/19；[Diff](candidates/final/eyes/agent.patch)、[ledger](commit2/evidence.py)、[接口](commit2/integration.py) | 完整新增路径p95<2ms；UNKNOWN零惩罚；生成/编译/调用分别计数；600s真实分 | 当前性能门失败；误标未知、宏越ACK、活动程序截断即停 |
| [提案] | C3 `GGA_DEFEAT_MODAL_HANDOFF=1` | Cell13/19；[Diff](candidates/final/modal/agent.patch)、[门控](commit3/modal_runtime.py) | 完整周期判定、fresh语义佐证、释放ACK、误重开为0；真实恢复另验 | CPU负例通过，实战恢复未验；正常游戏误重开一次即停 |

[提案] **C1** 使用 `0<program_left_s<=.35` 发单一后台请求，携带不可变图像、crop和剩余程序快照。ready回复等待当前程序结束后才应用；scene/crop/程序owner/回执drop/超龄使它失效。健康控制器的合法非skip优先，不发Actor line请求；这项优先级原基线已有，本轮补的是在途Actor的失效/回收，不把它当作全新收益。独立开关不动Coach思考预算。

[提案] **C2** 的真实旧接口是 `s.me()/find()/moving()`，并无可依赖的通用 `s.player/s.blobs` 字段。新 `s.ui_buttons` 对外为0..999的 `(x,y)` 中心；宿主内部保留候选框。提取器对降采样RGB相邻差取边缘，合并相邻行/列峰，枚举有界矩形并检查边缘覆盖与长宽比，最多14候选；这是高对比形状候选，不是按钮语义Oracle。方向仅在同一跟踪对象、扣除视图位移、完整回执/窗口/背景后有净定向位移时开放。

[提案] `s.grid_explore_step()` 用一个短tap探索，并在确认NO_EFFECT后轮换；`s.step_macro(cmds)` 接3–8个单命令，每步<=300ms，收到ACK且完整结束才推进，8s TTL；完成、确证受阻或中断时交接。未知因果不等于撞墙。`s.request_handoff(reason)` 先等活动程序结束，发出合法release请求，再于下一标准格通过原Coach预算入口重询；C2单开尚不把释放ACK作为唤醒Coach的额外前置门，C3才有专门的释放ACK检查。对Actor和控制器共用唯一输入证据入口，连续两次确认NO_EFFECT才封住旧程序；点击死点冷却10格、每30格全局释放。

[提案] NO_EFFECT的保守实现要求两段最近30格、同epoch/crop/时长、互不重叠且全静态的no-op背景，并要求动作整个20FPS窗口每帧JPEG哈希存在且相同。缺帧、同帧冲突、先变后恢复、动态背景遮蔽动作都留未知。`score_or_progress_delta` 仍为null，不能靠像素给隐藏分数定性。这种严格实现可能降低可判定覆盖率；下一轮必须报告覆盖率，不能把“没有判出NO_EFFECT”当作动作有效。

[CPU 功能验证] 性能附件保留两个版本完整路径的p95：button/dense分别4.056/4.983ms、15.244/8.680ms。最终对外二元中心接口修订后没有重新挑选一次计时，不能把这些数写成最终SHA的精确延迟；正确结论是**尚未取得最终候选p95<2ms凭证**。最终功能口径为17项ledger、8项实际AST/API检查，后者新增了真实控制器的 `(x,y)` 解包验证；历史“8项”日志中的第8项曾只是计时采样，两者有独立文件名。

[提案] **C3** 的45%像素跳变只启动怀疑。随后需要同epoch连续六个完整严格NO_EFFECT窗口，且新Coach对当前画面给出 `SCREEN_STATE: MODAL/DEFEAT` 佐证；UNKNOWN/PLAYING不触发。旧请求语义证据不能通过晚到回复刷新有效期；最大5s请求龄，crop与当前画面再次匹配。到程序完成边界才卸载controller/会话，发一拍release，核实释放ACK和held为空；再复用原StartStep最多三次探测、12格窗口、30格冷却。画面离开原modal立即停止后续探测。没有调用reload，没有重置600s预算。

[提案] **六个完整周期不等于六格/1.2秒。** 背景建立、各程序长度、回执及Coach延迟可能更久；本轮没有宣称已解决CaveBots133s结算页。每个因素都可独立运行；Modal单开时嵌入同一被动ledger，组合时消费Eyes ledger，不重复推进两个证据窗口。

## [提案] 5. CPU50 快照与90秒合成诊断

[提案] `snapshot/` 提供完整链路：`select_snapshot50.py → capture_snapshot50.py → pack_requests.py → run_batch90.py → commit2/dryrun.py`。所有输出由哈希绑定；90秒仅是推理批次总预算，不改模型/COACH_THINK、不训练。启动命令和实际单测见 [运行说明](snapshot/snapshot-synthesis-runbook.md)。

[提案] 清单257行中 replicated_dev共有63，ready30，排除同源pulse后29；open_gameworld35中14ready、10conditional、10excluded、1duplicate。选取21个open可以覆盖用户指定2048、扫雷、打砖块、Pacman、Tetris、Wordle，但必须先补conditional离线启动与family映射证据。`file_present=True`不等于运行准入；缺 `family_cluster_id` 时选择器不会自行把同名/异名都算独立家族。已知三个pulse整体隔离；所有封存split及S24–S30家族保持封存。

[提案] 预注册50局完整名单保存在 `snapshot/plan/snapshot50-selected.csv`。七机制中的 `tower_defense_base` 在所选资源里缺覆盖，不能把other_arcade强行改名凑满。运行前先核family/准入和源文件hash；采集器worker入口再次拒绝封存条目，之后才读取entry。四个CPU worker、总900s预算、每局25s目标，保存末段20个连续决策状态（200ms间隔）及SDK提供的原始帧、每局独立context与输出目录；SDK墙钟/批次截止标censored，缺帧或其他不完整证据保留IE，绝不凑成50/50。

[CPU 功能验证] 本轮以独立合成HTML机制fixture验证实际SDK采集，真实走到18.4s并保存连续状态/回执，因未达25s标 `INSUFFICIENT_EVIDENCE`，不是“50局完成”。末段20状态从frame292至368，跨度3.8s且决策格连续；全程原始帧357张，不宣称20FPS全覆盖。离线打包用已采RGB实际执行原 `_plan_request/_converse` 序列化，两臂图像完全相同；实际为约8s历史、约3s历史、当前及CHANGES四张图。没有为凑 `[F_hist,F_curr]` 擅自改变原视觉历史预算。partial包不可进入GPU批测。

[提案] 30–50包的off/on配对是60–100请求；MAXREQ2下要在90s全部完成，平均服务时间需分别<=3.0s /1.8s，尚未包括fallback及开销，不能先承诺吞吐。脚本保留每个预注册请求，截止时未启动/未完成分别记 `NOT_STARTED_BUDGET / CENSORED_DEADLINE`，不当成 `CODE:none`，也不从分母消失。

[CPU 功能验证] dry-run实际调用 `ctl_compile → Controller.call → parse_program → Compiler → 官方validate`，每控制器独立子进程、30s墙钟硬限和有界输出，避免native长运算绕过逐行守卫。冻结的20个5Hz决策状态没有执行新动作，因此旧回执不能给新控制器作因果反馈，也不能推进新宏ACK。它只统计弃权、编译失败、运行失败、合法非skip与 `static_api_compatible_rate`；**真实挂载率与闭环有效性仍须600s实机**。

## [提案] 6. 正式双对照汇合与下一发提交门

[提案] 令 `Δofficial=S59335054−S59335053`，必须两项都COMPLETE且分数非空、身份/路由相同才能计算。pending、错误、空分不按0处理，也不使用本地均分替代。建议规则：`Δ<=0` 保留restart-only主线；`0<Δ<.010` 只记小幅正差、继续拆分；`Δ>=.010` 证明PR18整体在该正式评测占优，但仍不能归因于某个子机制，更不能直接启用这次未通过门的三项候选。`.010`是预注册决策阈值，不是统计显著性结论。

[提案] 单因素第一阶段以seed42：C1测CaveBots+Survivor（4局）；C2测Crate+Sigil+Survivor（6局）；C3测CaveBots+Blarglike+Asteroid+Survivor（8局）。每局12000帧/600s，双臂同卡交替序，不掺COACH_THINK。全做18局理想3h，启动/预热/真实wall另计；某因素失败就停止该因素，不为了组合先跑满全部。旧分数和快测不能充当当前同卡配对基线。

[提案] 三项各自晋级后，组合与restart-only做六款×两seed（42、314159）×两臂=24局，理想4h；不把24局开发均分换算成正式16局公榜。具体runner、严格身份校验、缺证据阻塞和机器可读gate见 [G4运行说明](g4/runbook.md)。

| 证据状态 | 600s 放行指标 | 性质 |
|---|---|---|
| [提案] | Survivor每个候选seed原始分>=2050，并检查配对降幅 | 用户给定高分保护 |
| [提案] | CaveBots漏格率<20%，分母2999；有证据的恢复>=1；误重开=0 | 用户给定时钟护栏 + 新恢复验收；截图/回执审计，未知不填0 |
| [提案] | Crate每seed>=540 | 用户给定底线；不是用旧579运行代替同卡基线 |
| [提案] | Sigil>=24且高于配对B | 新提案门槛，明确高于旧12；不声称论文已证明 |
| [提案] | Blarglike>=5且高于配对B | 新提案门槛，需实分；旧HUD峰值4只是参考 |
| [提案] | Asteroid>=1260且高于配对B | 新提案门槛，需实分；旧HUD1050不能自动充作当前score |
| [提案] | 可核验分数子集预声明均值增益>=.020；任一配对规范化下降不超过.020 | 必须固定scorer/归一化来源；Cave无score reader时按时钟/恢复单列，不临时删分母 |
| [提案] | NO_EFFECT误用、活动程序切断、旧epoch挂载均为0；三因素CPU门和准确源码身份通过 | 安全与实现门；任何未知证据保持BLOCKED |

[提案] 满足gate后按通过的确切artifact打包，不在打包时追加改动；正式generic路由维持关闭。带原版四路由的候选若另做同尺度比较，必须独立身份和账本，论坛参赛者回复不能代替主办方规则。当前 `eligible_for_official_packaging=false`：C1数量门、C2性能门和真实600s/服务端证据均未满足。只有官方真实返回 `>0.400`、`>=0.450` 或 `>=0.500` 才能分别登记对应目标达成。

## [提案] 复核与责任边界

[开发对照] 原六款快测元数据已经出现S24/S26/S28，与“尚未拆封S24–S30”有历史暴露冲突；本轮只读旧汇总，继续封存整个家族，不把历史暴露样本叫新盲测。未修改 `data/`，未增加游戏ID/名称/标题/URL/固定文字路由；评测器中明确的开发case allowlist仅负责防止误读封存样本，不进入agent。

[CPU 功能验证] 最终测试、原始慢结果和失败候选全部保留；不把静态回放、合成fixture、本机CPU延迟或默认关闭的可编译性写成GPU收益。可复现脚本是本轮实际交付；缺失的旧Coach正文、缺失的服务器回收日志和未运行的600s分数没有补造。
