# Argon 研究任务：率先突破 Kaggle GGA 0.400

## 目标和交付

为 XDE10/generalist-gaming-agent 找到最短、最可复现的一条路线，使同一候选在官方公榜严格超过 0.400，并给出复验条件。请交付一份深度、可执行且允许结论为暂缓的技术报告。先列出唯一 P0 和两条竞争路线，再给数据账本、对手研究、代码级诊断、CPU 最小反例或缺证据说明、按依赖排序的实验和上线门槛。把研发突破与公榜四局贡献分别量化。不要写模型排行榜摘要式报告。

本轮两份正式提交均已在 Kaggle 排队，状态与分数以你读取时的正式回执为准：
- 无样例路由原版，源码 be7b10e28b7a3ad4dc283537bacaf25913b40908，正式提交 ID 59335053。
- 无样例路由 PR #18，源码 bd64619a0206bff35b330f47077058982ddb73c1，正式提交 ID 59335054。
- [正式提交回执](https://github.com/XDE10/generalist-gaming-agent/blob/389ae4ffc026ed05db7700cdc0e972bc69b532a9/collab/reports/r20-6pro-review/outputs/codex/kaggle-official-generic-pair/official-submissions.json) · [确切 Notebook 版本与权重](https://github.com/XDE10/generalist-gaming-agent/blob/3dab94e80688968c23c5d9aa73eb45f2b208c670/collab/reports/r20-6pro-review/outputs/codex/kaggle-official-generic-pair/launch.json)。先核对两边的版本和终态。任一尚在评测时保留空值，照常做其余分析。如果平台提供分组或每局分，说明访问及统计范围；只有公榜均分时，禁止从均分推定哪一局改善。

## 官方与仓库入口

- [Kaggle 比赛](https://www.kaggle.com/competitions/generalist-gaming-agent) · [规则](https://www.kaggle.com/competitions/generalist-gaming-agent/rules) · [评测](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/evaluation) · [榜单](https://www.kaggle.com/competitions/generalist-gaming-agent/leaderboard) · [数据](https://www.kaggle.com/competitions/generalist-gaming-agent/data) · [代码](https://www.kaggle.com/competitions/generalist-gaming-agent/code) · [讨论](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion) · [组织者站点](https://generalistgaming.org/) · [Benchmark](https://generalistgaming.org/benchmark/)。
- [项目仓库](https://github.com/XDE10/generalist-gaming-agent) · [PR #18](https://github.com/XDE10/generalist-gaming-agent/pull/18) · [PR #17](https://github.com/XDE10/generalist-gaming-agent/pull/17) · [0.388 原版 Notebook](https://www.kaggle.com/code/kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor) · [固定源码镜像](https://github.com/XDE10/generalist-gaming-agent/tree/be7b10e28b7a3ad4dc283537bacaf25913b40908/references/gga-0388-stateful-coach)。
- 如果 Kaggle 网页缺正文，用获准的认证 CLI 读官方规则与评测页，例如 competitions pages list -c generalist-gaming-agent --content --page-name evaluation --format csv。不要输出凭据。重新核查许可、离线限制、提交配额、公私榜公式、公开游戏使用范围与可分享范围。

### 要先复算的仓库证据

- [同卡原版与 PR #18 的 Forge 对照](https://github.com/XDE10/generalist-gaming-agent/blob/c047ac77e3fef1bdc18361ec2d66d89a895db724/collab/reports/r19-colab-public-pair/summary.json)。原版 → PR #18 的原始分为 Survivor 2116→2108、Sigil 12→12、Crate 579→344，归一化均分变化 −0.087037。以同一对照的源码哈希和分数公式为准。
- [同卡 Flash-Next 与 Qwen4](https://github.com/XDE10/generalist-gaming-agent/blob/94a4ab8b1e9d946247baa61067e5ae3f3e46dd06/collab/reports/r20-qwen4-fp8-g4/summary.json)。固定 PR #18 三局均分约 0.4665→0.4145；短图文探针中位 132.1→101.1 ms，实战 Coach 时延两局增加、一局减少。分开冷启动 JIT、真实请求长度、批次和稳态时延。主线继续 Flash-Next。
- [公开四局运行回执](https://github.com/XDE10/generalist-gaming-agent/blob/20bb76ed269ffd40478c0931dca2c440c665f816/collab/reports/r20-6pro-review/outputs/codex/public-four/summary.json) · [HUD 核验](https://github.com/XDE10/generalist-gaming-agent/blob/078abae5bd66276797b254c9c9859a10ac5b5bb6/collab/reports/r20-6pro-review/outputs/codex/public-four/hud-verification.json)。四局完整 12,000 帧，SDK 原始分未知。CaveBots 1,930/2,999 决策点跳过，133 秒为一张失败结算图。其他 HUD 采样最高为 1,050、4、77，按可比较的计分单位标记可复算范围，不能据此生成正式均分。
- [PR #17 旧实机归档](https://github.com/XDE10/generalist-gaming-agent/blob/ba38799a9f841d8eac5f8ebadd8da6d94ba519e2/collab/reports/r19-kaggle-breakpoints/summary.json) · [绑定缺失 CPU 修复](https://github.com/XDE10/generalist-gaming-agent/tree/c61e7c09252516d35bc0090b7525f36b113a6f47/collab/reports/r20-6pro-review/outputs/codex/pr17-binding-requery)。Sigil 与 Crate 的历史修复前后仍零分；CPU 新开关仅证明 REUSE 可以变成按原预算咨询，等待实机归因。
- [6Pro 独立深审](https://github.com/XDE10/generalist-gaming-agent/blob/a499a191b786c8469891e68e9e2a8d1a871d54a5/collab/reports/r20-6pro-review/outputs/6pro/GGA_R20_Independent_Audit_2026-12-04.md) · [45 局因子长测](https://github.com/XDE10/generalist-gaming-agent/tree/47a0cd7909cdc48f29b311ef85ebe8904226aa13/collab/reports/r16-g4/colab-factor-seven-hours-20261204)。核对分数、滚动源码版本、近似效应标签的循环筛选、动作臂偏斜和零独立人工标签。不要重开动作排序。

## 1. 画出得分缺口

建立一页分数身份账本。将旧 CHIMERA 官方 0.013、上游完整路线报告的 0.388、当前两份正式无路由结果、三局 Forge A/B、公开样例 HUD、CPU 单元证据分别列出，含源码 SHA、推理栈、样例路由开关、实际分母、配对种子、运行日期和缺失项。

按官方评测的公榜 16 局含 4 个样例，私榜其余 16 局核算。令 P 为四个样例均分、H 为公榜其余 12 局均分，则公榜分数为 (4P+12H)/16；算出超过 0.400 所需的 H 随 P 的变化，并说明现有证据只能确定哪些边界。单款游戏最多贡献公榜 1/16。把方案收益拆成公开样例、陌生游戏和退化风险三个部分。给出对所需增量的合理区间与待证假设。禁止用排行榜均分倒推单局成绩。

## 2. 深挖前排与有源码的强参照

取官方榜单前 5–10 个团队，记录时间、名次和成绩并去重。分开研究最强公开 Notebook 与榜首团队。对每个可辨识团队，查选手自己的 Kaggle 往届、比赛 write-up、可核验 GitHub、论文和讲座，记录官方资料链接及身份交叉证据。覆盖 kindasomethin、榜首线索 Daniel Franzen，以及是实际比较对象的 kozykappa、ozertuu、nihilisticneuralnet 等公开路线。先核验当前榜单再使用历史名字。

当前认证 CLI 的榜单取样由 Daniel Franzen 0.588、Majkel 0.505、Elias T.-H. Shieh 0.494、Android 0.490、Keith Tyser 0.477、Zero 0.448、Emre Cirak 0.446、Lebxgue. 0.441、Dries @ Tufa Labs 0.422、hwlee 0.420 组成。按顺序的公开提交 ID 为 59020136、59200806、59176875、59205127、58965262、59239634、59250168、59075284、59256654、59159691。此快照用于定位身份与比分，不能把提交 ID 自动绑定到某笔公开代码。复核命令为 competitions leaderboard generalist-gaming-agent --show -v 和 competitions team-submissions TEAM_ID -v。可查代码参照还包括 [忽略 Coach 的条件](https://www.kaggle.com/code/areebbb/gga-0-383-when-should-an-agent-ignore-its-coach)、[kozykappa](https://www.kaggle.com/code/kozykappa/gga-lb-0-360)、[模型写控制器](https://www.kaggle.com/code/lightningv08/0-354-qwen3-8-flash-next-writes-game-controllers)、[ozertuu](https://www.kaggle.com/code/ozertuu/gga-agent-0-351) 与 [Flash-Next Agent](https://www.kaggle.com/code/nihilisticneuralnet/gga-qwen3-8-flash-next-agent)。Notebook 标题里的成绩另外核验。

对每个公开实现，追踪实际入口、版本、许可、框架和加速配置，再记录能够改变分数的机制。包括快速 Actor 与慢速 Coach 的分工、截图准备与缓存、跨局学习、动作排队与中断、合法动作编译、失效恢复、样例路由贡献。报告公开材料明确证明了什么、哪些只是可证伪假设、哪些策略无法从公开资料判断。提取可移植机制与实证反例；没有公开源码的选手保持未知，避免把相似论文当成其私有解法。

## 3. 从第一次可执行输入追到计分推进

用固定 SHA 做 PR #18 与无路由原版逐阶段 diff。统一证据口径到观察、咨询、响应、验收、安装、派发、匹配回执、有效事件和分数。逐局核对时钟、决策格跳过、输入队列世代、快慢模型互锁、过期/拒绝原因、首个合法输入、首个可归因效果、首次分数变动、P50/P95 请求壁钟和控制覆盖。区分完成回应与超时未记入耗时的分母。审查会话裁剪、视觉历史、MTP/缓存冷启动，以及 action pipeline 的 token、图片和预算差异。

优先找四类可复现失败：
1. Sigil 开局看见局面后缺发请求，或请求进了队列但没效果。
2. Crate 有策略却没有合法派发，或已派发但缺目标/方向/反馈，及 PR #18 为什么在同源码同种子下从 579 回落到 344。
3. CaveBots 实时动作迟到、跳格和控制周期不足；先验证 1,930 个跳格发生在观察、推理、等待还是浏览器路径。
4. Survivor 高分保护；零或低危下的短 Fallback 与异步排队应怎样避免长咨询伤害存活。

用资源成本和实际增益竞争比较可移植方案：开局和非得分干预探测、快速受 guard 保护的通用 Actor、事件触发 Coach、基于当前帧的绑定续用与截止时间、不阻塞的候选程序、用官方回执的反馈历史和按进展重新规划。独立研究合适的视觉证据及历史压缩方式，报告哪一部分代码可复用。先试已存在的最小开关与 CPU 观测，不扩张 scope 到大模型替换或排序。

## 4. 交出能执行的实验，不写泛建议

- 给 **一个 P0** 及 **两条竞争假设**。每条列出固定 baseline、源码位置、最小 diff 建议或确定性回放、预计收益来源、可能退化及可见的反例。区分代码已支持、需要补遥测和需要实现。
- 定义开发来源、种子、样本数、视口、局长和源码哈希，固定 Flash-Next target/draft、服务参数、缓存热身、超时和动态预算。优先单变量配对，设计对照顺序及跨局记忆隔离。预先写清停止条件和高分保护阈值，给出逐局差异、按同源组的区间或样本不足说明，避免用三局定论。
- 对动作归因，先在开发游戏的真实帧事件上用快照/真实前缀恢复，比较当前合法动作与同状态 no-op，至少做两次确定性复跑。明确输入回执、时间窗、画面变化与官方分数的各自证据。unknown 保持 unknown；盲标池只做审计，不接动作排序。
- 设计接下来两周内可执行的资源序列。先 CPU 重放或探针，再列最小 600 秒 G4 配对及扩量条件，最后列正式 Kaggle 提交候选、提交额度和判定门。每项注明依赖、预算、产物、失败后继续或退出的条件。GPU 和新正式提交均列建议而不启动。
- 设计两档成功标准：第一次严格超过 0.400 的正式公榜与同冻结代码经过独立复验的稳定结果。给出条件分支，分别说明若原版赢、PR #18 赢，或分差不足以跨过波动时该从谁分支。识别一项可能让路线归零或不可推广的测量偏差。
- 交付至少五个可核验的高优先发现，附代码和来源证据。不足时明确列出缺失日志或实验，而不是补写结论。提供可按顺序执行的三张实验卡和独立草案列表。将报告和复现文件提交至本仓库授权证据分支的 collab/reports/r20-6pro-review/outputs/argon/kaggle-0400/，回报远端固定 SHA 及链接。不要合 main。


## 提交后继续追踪

正式评测进行中时可先完成不依赖分数的工作。用两条提交 ID 核对 Kaggle 实时状态，并检查证据分支的正式结果汇总。先冻结解释规则，再读榜分。两边都关闭样例路由且使用一致的离线 Flash-Next 栈。若一个失败，登记具体原因，自行重复提交或把失败计成 0 都会破坏对照。公榜分差提供候选取舍证据，公开样例与陌生局分项未公开时保持未知。

Argon 的交付使用独立证据分支或 Draft PR，基于下列证据分支，集中存放于 collab/reports/r20-6pro-review/outputs/argon/kaggle-0400/。结果索引附输入版本、可运行脚本、输出哈希与未验证项。
证据分支为 codex/r20-kaggle-official-generic-pair。
