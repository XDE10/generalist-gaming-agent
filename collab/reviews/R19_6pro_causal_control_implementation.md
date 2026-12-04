# R19：把咨询、队列、动作与效果接到同一条证据链

日期：2026-12-04（Asia/Shanghai）。交付分支：`codex/r16-6pro-next`；草稿 [PR #17](https://github.com/XDE10/generalist-gaming-agent/pull/17)，目标分支仍是 `codex/r16-qwen-profile`。

**最终受测代码提交：`845956420da1daba38cf5f73277488cd89536fa2`，tree `13a64def5bed11573aa3360d039ff4a7db1b1ffe`。** 主要运行时实现提交是 `f5bcf41df827755f391ad1f02e71e5e799189d19`，最终提交进一步要求实验 CPU 证据来自干净、未变化的提交且全部定向回归通过。R19 起点为 `5afb5bcc7d40df1faaf3c35ca4262f3465ea93b9`；此前 R18 实现是 `dc57d3e1048c464fa7eb7e29970a581f386820b5`。没有合并 `main`，没有改动 PR 的基线。

## 交付结论与证据边界

已把真实动作区间、剩余队列、局内事实记忆、相机补偿信息接入现有请求链，扩展现有 worker events、ControlMetrics、ActionLedger/ProgressLedger 与程序运行时；没有另建 actor、仲裁器、动作调度器或平行 telemetry 栈。关键输入所有权漏洞与实验审计契约错误已有回归覆盖。运行时开关、正式打包列表、断网 CPU 验证器和分阶段配对实验入口均已提交到授权分支。

**没有新的真实 Qwen/Gemma 游戏分、600 秒贡献结果、Kaggle 分数或前十名证据。** `>0.400` 是第一阶段正式公榜目标，前十名是后续目标；代码正确性、人工 CPU 延迟测试和开发集统计方法均不能保证排名。0.388 仍只是用户报告中的完整系统参考，不能归因于其单个 controller、memory 或样例脚本。当前榜单门槛未在本轮重新取得官方登录证据。

最终受测提交和原始结果见 [CPU 证据索引](../reports/r19-cpu/README.md)；实机运行契约见 [R19_EVIDENCE_ABLATION.md](../../docs/R19_EVIDENCE_ABLATION.md)。新的证据分支与网盘只读核查见 [R19_EVIDENCE_READINESS.md](../../docs/R19_EVIDENCE_READINESS.md)。

## 1. 阅读基础与本轮真正修复的问题

延续已经读取的 [R18 开发交接](R18_6pro_development_handoff.md)、网盘小型交接包及 [R18 实现报告](R18_6pro_control_implementation.md)。本轮再次核查了正式分支的 request identity、worker 消费、controller、receipt、memory、program、backend 和实验入口，并检查证据分支新增的两个文件。证据分支 `ded4412753c31be5ac045f7ad5231912066eae8a` 的硬件/初始传输快照并不是完成的模型实验；`59306034` 只取得历史提交回执，不能沿用旧 PENDING 状态为当前状态，更不能补写分数。

R18 已处理首次普通咨询被 bootstrap 抑制、验证控制信号未接入调度、有效在途回复被新请求替换等问题。本轮继续向下追踪消费与归因，实际确认了以下工程问题。

| 复现的问题 | 本轮处理 | 代码和回归依据 |
| --- | --- | --- |
| 无 grant 的新审计事件积压会占用原预算事件背压空间，使 audit-only 改变咨询准入 | 仍使用同一个有界事件队列；预算债务事件不丢弃，准入只计算这类事件；优先驱逐无 grant 观测行并记录 `audit_event_evictions` | `compiler.py:693`；`test_r19_integration_review.py` 的真实 worker / 140 offers 对照 |
| 当前 held keys 相同，但剩余队列稍后含外来按键时，`keep` 会保留未经程序授权的输入 | 检查整段剩余队列、真实 owner 起点、租约、键/按钮/指针、连续性及中性释放后的重启；不合法则标准释放 | `program_runtime.py:380`；同文件集成回归 |
| 程序已收到接受回执后，在重复画面包收到 drop/notice 时仍可能保持输入 | 每个包继续处理输入丢失；保存真实 accepted owner 的 decision/source/effective 身份 | `program_runtime.py:303`；重复画面丢失输入回归 |
| 新 owner 已有真实匹配回执，旧程序退出时再发 release 会清掉后继输入 | pending 和 accepted 两个阶段均只退役旧 owner；不追加延迟释放 | `program_runtime.py:353,560`；同键不同 owner、外来匹配回执回归 |
| 动作被中途替换后，旧计划终点或旧 partial pair 仍可能被当作完成区间 | 新回执/drop/notice 截断旧区间；只保留有实际边界采样支持的时间 | `event_evidence.py:184–246`；`test_r19_temporal_timing.py` 和集成时间边界回归 |
| 被替换的旧动作在 deadline 被记为“无效果”，或者跨 owner 归因 | 替换前截图恰止于边界的真实效果仍可计入；之后旧窗口关闭为 `EFFECT_UNOBSERVABLE_REPLACED` | `control_metrics.py:209,402`；`test_r19_causal_ledger.py` |
| 非数值 typed ProgressEvent 会在去重/数值检查时异常，布尔值可能被当作效果数值 | 哈希前验证宿主事件字段、窗口和有限非布尔数值；不合规事件不形成效果证据 | `control_metrics.py:235`；None/string/list/bool/NaN/Inf 反例 |
| 真实历史图片使用 `before_action`/`after_action`，旧实验审计却检查 `before`/`after` | 审计消费生产 canonical 角色；仅 causal temporal 开关允许 `during_action`；同时验证前后顺序 | `compiler.py:1416`、`run_r16_c0_paired.py:492`；从真实 EventEvidenceBuffer 生成角色的回归 |

以上是可复现的宿主/契约缺陷；尚无证据量化每项对 Kaggle 分数的贡献。原来的 C0 模型、预算、输入采样等定义保持不变；共享审计函数只修正真实角色名，并增加显式 R19 契约分支。

## 2. 咨询消费账本：接受、执行与效果分开

`ControlMetrics` 扩展现有回执曝光统计，增加最多 64 个请求、128 个决策与 128 个已见 progress 事件的有界状态。请求保留 request/scene/document/source identity，worker 提供真实 offer、backend start、reply complete、validation end；SSE backend 可提供实际 first token。原预算事件仍由 orchestrator 记账，controller 只读取审计副本。

模型策略挂载、最后实际 dispatch、精确 ActionLedger 接受回执和 ProgressLedger 效果分别记录。`accepted_non_skip_count` 包含合法中性释放；有效试验分母 `effect_eligible_accepted_count` 排除 skip、wait、key-up 与空释放。`verified_effect_count` 的单位是 **decision_id**，不是咨询次数。

有效效果要求：实际接受的相同 decision、相同 episode/scene/document、当前新画面、合法效果窗口、target 后 8 帧内，以及独立宿主 `ProgressEvent("effect_observed")` 的有限变化与至少 0.5 置信度。模型字典、普通运动、score 文本或相机平移不满足这个条件。超出期限只有“没有观察到可验证效果”，不等于证明该动作完全无效。场景切换、输入丢失、document 切换、owner 替换保留各自 unknown 状态。

`first_verified_control_frame` 仍表示宿主首次验证控制绑定，不会因为某次模型动作有视觉变化就倒填到该咨询。单咨询的该字段没有独立发现因果证据时为 null；共同出现的绑定另记为 `control_available_at_first_effect_frame`。`server_admit_mono_s` 也固定为 null：客户端发 HTTP 的时间、TTFT 或队列耗时不能冒充服务器 admit 时间。

旧 `effective_policy_coverage` 保留为策略可用性；`receipt_confirmed_input_coverage` 是实际确认的模型输入帧曝光；新的 effect rate 又是另一量。idle 仅统计连续确认 gameplay 中已知中性键/按钮的曝光，unknown 不补 0。当前没有可靠 death/stuck 完整标签，相关计数明确为 null。[实现：`control_metrics.py:60–348,402–533`；回归：`test_r19_causal_ledger.py`、`test_r18_control_metrics.py`。]

## 3. 真实因果时间包和相机补偿

在 `GGC_TEMPORAL_EVIDENCE=1` 的真实 JPEG 路径上，`GGC_TEMPORAL_MOTION=1` 启用区间语义。pre/current/post 都来自实际帧缓冲，不使用 crop 充当历史，也不复制当前画面填充缺帧。

receipt-backed schedule 给出动作网格起止；只有实际观测到该边界时才记录该边界的原始 `elapsed_s`。测试使用故意不均匀的 `.041/.235/.488/.913` 时间，验证 `pre < start <= end < post`，而不是用 frame/FPS 重造时间。结束边界的画面仍是边界输入之前的画面，不能直接命名为完成后的效果。没有实际 end sample 时，其 timestamp 为 null；实际 actuator monotonic start/end 未被宿主提供时同样为 null。

`tracking.py` 是单一轻量组件：背景区域平移估计及一致性检查、对已有宿主目标的关联、遮挡衰减与 scene/document/episode reset。最多 16 条 track；跟踪预测不能升级为新的测量或控制权限。英雄 anchor 只来自新鲜的、已有 action-hero-discovery 验证的宿主证据。temporal-only 只计算 camera；`GGC_CAUSAL_TRACKING=1` 才加入跟踪。低质量估计保留 unavailable。motion 包带各自真实帧对与时间，不把与动作不同区间的 flow 拼成一次因果试验。

这些几何与相机估计仍是 **advisory evidence**，尚未证明 controllability map、因果方向准确率或实机收益。[实现：`event_evidence.py:184–369`、`tracking.py:267–483`、`controller.py:1160` 附近；回归：时间包、pan/遮挡/UI、旧 epoch、真实 request/JPEG。]

## 4. 剩余队列与有界状态程序

`GGC_QUEUE_CONTEXT=1` 把实际未消费队列、owner、观测时间、活动尾部和 known/unknown 传入模型。队列来自既有 controller/receipt，最多 16 steps。模型收到的是仍要执行的承诺输入；不会把已经消费的动作复制回队列。

回复仍先检查身份、scene/document、原始源 TTL 和策略 schema。若源队列与当前 owner/tail 一致但活动尾部未结束，只保留 **一个** deferred policy；每个新包重新检查尾部、owner 和 TTL，尾部消费完再经原 mount/arbiter 安装。队列变化、未知输入、同键不同 owner、过期或场景变更直接拒绝，不重新签发 TTL。这个实现是现有单执行栈上的保守 defer，并非原生批量 append 的新调度器；是否过于保守需由实测 reject/coverage 解释。[`queue_context.py:91–225`、`controller.py:1068–1114`；真实 controller defer 回归。]

R18 的 `ggc_program_v1` 已具备白名单类型化表达式、每新帧重判、状态与寄存器、receipt 后更新、TTL/墙钟/运算预算，以及标准 key/button 释放。本轮补的是完整队列所有权和迟到回执安全。实际 intent 是 `control / point / click / release / wait / keep / consult`，可用状态规则组合有界行为；**没有声称新增了十个未经验证的宏 opcode**，也不执行任意 Python。上限保持 8 states、8 registers、24 rules、192 nodes、深度 8、256 operations、JSON 8 KiB。[`program_ir.py:19–41`、`program_runtime.py:161,380–615`。]

## 5. 每局有界事实与失败反例

`GGC_EPISODE_MEMORY=1 GGC_TYPED_FACT_MEMORY=1` 启用同一个 CoachContext 的 typed fact 模式：32 facts、整个序列化快照最多 16 KiB，证据 ID 列表各最多 8 条。legacy 模式仍是原 24 条/8 KiB 路径。冲突保留双方证据并降置信，驱逐成组处理冲突关系；场景局部事实失效，继承的动作语义必须重新 probe，重复老 receipt 不能续期或复活已失效绑定。

事实包括宿主验证控制、回执结果、独立观察到的 harm 与 action effect。效果事实复用已有 `receipt_outcome.receipt_binding`，没有再建回执缓存；需要唯一保留的真实 accepted receipt、相同 decision/epoch/document、合法窗口和至少 0.8 置信度的宿主 ProgressEvent。它记录 `non_authorizing=true` 和 `not_task_success=true`，不会把一次观察升级成通用成功规则。receipt 被驱逐、drop/unknown 或中途被替换后，不根据模型或效果文本补造回执。[`coach_context.py:191–474,535–726`；25 项 R19 fact tests 与旧 memory/request 回归。]

## 6. Serving 诊断与实验性解析的实际完成范围

Qwen W4A16、NEXTN、384 output tokens、原模型/runtime/采样与只读资产证明链保持原设定。backend 新增 reported-only counters：prompt/cache tokens、cache fraction、prefill/decode/TTFT、NEXTN proposed/accepted、CPU/GPU memory、offload stall，以及来源和无效数值诊断。后端不报告的字段就是 null；不能从 total wall 推出缓存命中、prefill 或 CPU stall。[`vllm_backend.py:533–590,832`。]

`GGC_EARLY_BLOCK_AUDIT=1` 仅运行 bounded streaming parser。它检测首次完整的候选短 primitive，并在完整 envelope、身份、schema、宿主 witness 全部合法后标记 first-valid-block；截断、重复 JSON key、尾随内容、过期/错误身份不会生成动作。**没有接早发执行，因此没有 TTFA 改善实测，也没有把候选块当成正式可执行块。** 这保留了用户调研中的可证伪实验接口，尚不是 early dispatch 成果。[`streaming_audit.py:169–365`、22 项 parser/transport 回归。]

小型 chunk actor 同样只交付数据证据检查入口：train-family 来源隔离、真实图像、准确动作/receipt、effect/no-effect/ambiguous 标签与哈希绑定。没有采集训练轨迹、训练 BC/RL、加载新 actor 权重或改变正式默认策略。

## 7. 已执行的验证

| 实际检查 | 结果 |
| --- | --- |
| 受测代码 | `845956420da1daba38cf5f73277488cd89536fa2`；`source_dirty=false`；运行期间代码不变 |
| 定向 CPU 回归 | **432 项：424 pass、0 fail、0 error、8 skip** |
| 耗时 | 测试 53.996795 s；整个验证 57.090790 s |
| 源码摘要 | 222 文件；`2dbf9c623bb0a1e4c86d9e85873628d00c220c1398e86677447bd54b24860877` |
| 网络隔离 | 新 Linux network namespace，仅 `lo`，无外部接口/default route |
| 延迟故障矩阵 | 16/16 通过；最终 clean-source + regression gate 的 CLI 审计为 `AUDITED_CPU_ONLY` |
| `data/` | 前后元数据及 tracked status 一致，零修改 |
| 真实 preflight | 3/5 通过；缺 catalog 与 Blackwell archive，整体 `BLOCKED_PREFLIGHT` |
| 官方入口、32 局短压测 | `executed=false`；未跳过 preflight；无可声称已验证的 submission ZIP |
| 120/600 秒实机、Gemma C0、Kaggle | 未执行/未取得结果；没有 score 或排名声明 |

8 个 skip 是 5 个依赖真 gga 的 Chimera lifecycle 接线、2 个官方 schedule/pointer 检查、1 个英雄发现后的官方 schedule guard。OpenCV 已安装；这里仍缺的是官方 gga。逐项原因保留在机器报告，不能计作通过。

准备阶段使用用户单独授权，只在 `/workspace/scratch/7dd9e43cab10/r19-test-env` 安装 pytest 8.3.5、pytest-subtests 0.14.1、opencv-python-headless 4.11.0.86。venv 复用宿主已装的 NumPy 2.3.5 / Pillow 13.0.0；未额外下载模型、官方 GGA 或 GPU 包。验证器重新创建 Linux user/network namespace，只保留启用的 loopback，检查命名空间身份、接口和 default route；本地 HTTP fixture 可用，外网不可达。`HF_HUB_OFFLINE` 等开关仍设置，但它们不替代真实网络隔离。

16 格故障注入使用真实 AsyncCompilerWorker 与人工 CPU backend 延迟 0.5/1.5/3/6 秒，分别测试 scene switch、receipt loss、camera-only、held input。每格保留实际 worker wall 时间与 ready/expired/stale 处置；延迟总量约 44 秒是试验主动等待，不能用作模型性能。release 只证明宿主产生标准释放 proposal，不能替代官方 input actuation。

官方入口和 32 局短压测需要五门 preflight 全部通过。当前缺 `data/games.json`、官方 `gga` 源码/包与 `runs/cpg_eval_48.tar.gz` 等实际输入；没有捏造替代 gga、删除 gate 或填假目录。直接 soak 入口现在也自行执行五门检查，实测 `agent_instances=0`、`steps_completed=0`、`BLOCKED_PREFLIGHT`。生命周期 helper 的 4 项单元回归不是 32 局运行。

保留了先前失败：首轮 370 项有 1 个英雄接线断言失败；修正将 discovery 与需要真 gga 的官方 schedule guard 分开，并将已经于第 12 帧成立的 verified binding 保留为 12，不在后续第 20 帧重复打点。第二轮 430 项唯一 error 为旧 Qwen profile CPU 子进程 fixture 启动竞态，加入真实 stdout ready 握手后保留生产 process_identity 的严格 fail-closed 检查。两轮原始 JSON/log 未改写；初轮旧 wrapper 顶层 `BLOCKED_PREFLIGHT` 不遮蔽其 unit failure，后续 wrapper 已优先报告 FAIL。

## 8. 可复现实验：哪些已定义，哪些还没有结果

`run_r19_evidence_ablation.py` 复用现有 C0/Wave16 `_evaluate_game`，不改变旧 C0/R18 冻结配置。默认 screen 是 Q0 baseline/hero-only/temporal-only；预先声明后可分别筛 recovery、queue、legacy/typed memory、program 和 tracking。默认预算 16/6。新机制默认关闭以便消融；R19 基线仅统一开启非决策性的 effect audit，不能悄悄把整套 R18 候选当 baseline。

全部 B/C/D 的来源、family split、游戏选择、种子、warmup、模型、实际提交 ZIP、600 秒 normalization 证据在 B 之前冻结。B 的 120 秒只看控制/idle 与完整 death/stuck 尾部证据；unknown 尾部不补 0，未达门槛不进入 C。C 只能用 600 秒，最多四臂；支持 baseline/单因素/单因素/组合，也支持预先声明的 baseline/T/T+P/T+P+M。相邻增量明确是给定前一架构的条件贡献。按 game 聚类 bootstrap，先在同游戏内平均种子；seed 不充当独立样本。

D 只在 C 已观察到的最佳架构上对比 16/6 与 32/180，**两侧都是 backend_reported 与相同 reserve**。这避免旧 QB 同时更改 accounting 所造成的混杂；旧 QB 仍保留为历史对照，不能说它独立测出了“只增加预算”的效果。Gemma BF16 维持原 C0 的独立冻结对照，尚无本轮运行结果。

下表只作预算算术，**不是实测云端耗时**；不含冷启动、warmup、准备、排队和 teardown。调研文本中 B 与 C 的若干总时长有乘法误差，按这里的实际 task 数计算。

| 方案 | 纯游戏时间公式 | 串行游戏小时 |
| --- | --- | ---: |
| B 默认三臂 | 8 games × 2 seeds × 3 arms × 120 s | 1.60 |
| B 四臂上限 | 8 × 2 × 4 × 120 s | 2.13 |
| C 八游戏四臂 | 8 × 2 × 4 × 600 s | 10.67 |
| C 十二游戏四臂 | 12 × 2 × 4 × 600 s | 16.00 |
| D | 10 × 2 × 2 × 600 s | 6.67 |

当前签入的是 `PLAN_ONLY_INPUTS_UNBOUND`；没有游戏任务被执行，没有因素被晋级。完整来源/原始帧尾部审计、统计与命令见 [运行手册](../../docs/R19_EVIDENCE_ABLATION.md)。

## 9. 实机接手顺序

1. 取得上述受测代码提交及 CPU 原始证据；使用原有环境的官方 GGA/catalog/archive 和合法游戏来源，不把凭据或大模型拉到网页环境。确认实际 submission ZIP 源提交一致。
2. 在 CPU 准备阶段生成/验证模型 manifest 与真实只读挂载证明，冻结输入；GPU 启动仅执行已绑定的快速验证。失效则退回 CPU 重新准备，禁止启动时重读约 181 GB 权重做全量哈希。
3. 五门 preflight 全过后，跑官方隔离入口和 32 × 120-step 生命周期检查（每局 24 虚拟秒，**不是 120 秒筛查**）。只有真实通过才能填 PASS。
4. 共享同一 Qwen W4A16+NEXTN 实机环境执行配对 B，补齐完整、哈希绑定的 tail 观察；通过后跑 C 的 600 秒矩阵，再跑 D；独立执行冻结 Gemma C0。每局记录所有 requested/admitted/completed/consumed/rejected/verified-effect 数、coverage、时延和实际 wall。
5. 由负责实机验证的 Codex 核对 `59306034` 当前结果；在离线 package audit、实机验证和候选选择后执行正式 Kaggle 提交，回写 submission ID、模型/config/commit 和官方分。此开发环境不代行这些操作。

CPU 复现（已准备解释器，无下载步骤）：

```bash
git checkout 845956420da1daba38cf5f73277488cd89536fa2
/workspace/scratch/7dd9e43cab10/r19-test-env/bin/python -B \
  scripts/run_r19_cpu_validation.py --output-dir /abs/new-r19-cpu-output
python -B scripts/run_r19_evidence_ablation.py --plan \
  --output /abs/r19-screen-unbound.json
```

换机器时把解释器路径换成准备好的 Python 3.12 venv；验证输出目录须新建/为空。当前缺失 preflight 输入的环境会退出 1，同时保存通过的 CPU 项目、跳过原因和未运行的官方门。不得将返回 1 改成 0 来让流水线显绿。

本轮 `data/` 零修改，未启动 GPU、未训练、未提交 Kaggle、未改变云端任务、未转移凭据、未从网盘转移超过 50 MB 的模型或数据资产。PR 保持草稿；性能晋级只能由相应真实实验和正式平台结果支持。
