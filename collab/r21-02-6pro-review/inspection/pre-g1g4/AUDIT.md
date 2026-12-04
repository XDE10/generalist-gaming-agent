BLOCK

# R21-02：独立候选修复与放行审计

## 1. 裁决、对象与授权范围

**独立候选已经生成，可复现的源码修复可以交付；正式 CPU 门与 B 放行维持 BLOCK。** 已确认的动作连续性、因果账本、pair/shop、控制器审计及交付身份问题已修复。仍不能放行的原因是完整感知补充计时明显超过 2.0 ms，正式 59 格与冻结 68 帧缺证，最低 14 项仍有生产与历史口径未覆盖，实际 SDK、附件、启动脚本和模型的生产依赖闭包未冻结。

用户明确补充“R21 的 eyes-r4-fix/entry.ipynb 还没生成，继续复现旧基线，独立生成即可”。因此本文审计对象是本次独立构建，不再把等待并行执行者交付当作阻塞理由，也不将其伪称为已经收到的 Grok/Composer 产物。

审计与实测发生于 **2026-12-04，Asia/Singapore（UTC+8）**；原始结果保留 UTC 时间。解释器为 Python 3.12.16，NumPy 2.3.5，Pillow 13.0.0，Linux 6.18.64 x86_64，AMD EPYC 9V74，9 个可见 CPU。时间、解释器绝对路径和平台信息见 [environment.json](inspection/environment.json) 与逐项原始结果。

| 对象 | 冻结 SHA256 / 身份 |
|---|---|
| 原附件 ZIP | `308a38abce8a86b0716db6b733a1b294ccf606720919b0f4a1b5ccb8dceb4996` |
| 原基线 `eyes-r4/candidate.ipynb` | `f0f8910f932a4d76b4bd7097a165f47ba4ee9975ef031a3d34cae12dd37a7493` |
| 新候选 `eyes-r4-fix/entry.ipynb` | `a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea` |
| 独立 `agent.py` 导出 | `b501dda1ed5b48d8a2478fc2ac40cba3cdc5434ef5ce8404b78c0419785530b0` |
| Builder | `9782d5277f8e2ec20ec1f7015d7078cc0c4bff8a3ec6ea49c15414d82f88a58d` |
| RTC 补丁 | `c327431dbef8fcdafd700859aa09c59318205726624afca6e326ad01f07537ac` |
| 因果/r4 补丁 | `39218c05c0496fd603a4d147858774c53bf1a5fa4ad7febddec25fc91c406f7e` |
| 授权分支 | `codex/r21-02-6pro-review-fixes` |
| 分支父提交 | `c45f58fa06a0bb6f09dff8b9c49e41d2da5102eb` |

新候选和所有原文件分开保存；原基线未改字节。源码分支父提交只是 Git 历史承接点，新 Notebook 的基线仍严格为上述附件 SHA。候选代码与证据提交为 `2bcc00934bd6720d7f0465fba13cd01cd30c9198`；后续提交仅记录回执和文档身份。最终候选提交和远端逐文件回读见 [remote-verification.json](remote-verification.json)。[manifest.json](review-fixes/eyes-r4-fix/manifest.json) 绑定新候选、构建器、补丁、逐 cell 和四个本地模块。

本次只做 CPU 合成夹具、源码和元数据审计。没有读取/解包封存资产，没有启动、释放或重启 GPU，没有触碰 Colab B 原卡或 Drive 凭据，没有 Kaggle 提交。GitHub 仅在授权独立目录新增交付，既有树保持原样，不修改 main、不合并、不发送协作消息。

## 2. 各门结论

| 门 | 实测与证据 | 裁决 |
|---|---|---|
| 冻结身份、语法、构建 | 11 个 code cell 按实际 magic 语义编译；两次干净构建同 SHA；原 CRLF 字节补丁实际应用；构建 9/9，源码/身份 6/6 | 本地源码范围 PASS |
| 最低 14 项行为矩阵 | RTC 19/19、因果 18/18 定向子测试通过，逐项映射；一部分走 Agent.step，一部分真实账本组件，一部分注入标记过的 settlement；历史 142→0 和官方 SDK 全路径未证 | BLOCK，不宣称 14/14 正式通过 |
| small/worst 完整感知 paired-path p95 <2.0 ms | 单次纠正边界的补充计时：有 cycle 暖态 p95 = **17.966688 / 111.971694 ms**；正式冻结夹具的完整路径证据尚未提供 | 补充诊断超标；正式门 BLOCK |
| 同款固定 350 ms、59 格 Agent.step | 新候选原 SDK/游戏夹具缺失，未用替代游戏填充；历史 trace 单列为 48 次调用、11/59 漏格、p50 100.8578、p95 160.586795 ms | BLOCK，新候选指标为 null |
| 冻结 68 帧零候选 <=5 | 未收到 68 帧、逐项来源批准及逐帧结果；未挑选新帧替代 | BLOCK，零候选数为 null |
| 无路由与封存闭包 | 实际内联入口未发现直接按身份分派；路由负例能被执行/身份检查捕获；准入 39/39，schema 45/45；生产 SDK、附件、缓存和安装闭包未冻结 | 源码局部检查通过；正式闭包 BLOCK |
| 生产 Cell 20 / generic-offline-gate | 已更新声明和 guard，未执行实机服务、模型健康与生产落盘 | 未验证，BLOCK |
| B 路、HUD、真实挂载与得分 | 只给审阅计划，未运行 | NOT_RUN；不签实机通过 |

机器可读裁决见 [audit.json](audit.json)，正式最低矩阵的逐条范围见 [behavior14-mapping.json](inspection/final/behavior14-mapping.json)。所有测试数量都是测试组数，不是独立漏洞数，也不能混加成放行得分。

## 3. 源码审阅与实际调用链

已打开并完整追踪原 Notebook Cell 6、10、13、19、20 的相关实现及调用者；同时读了 Cell 8 的安装/模型启动与 Cell 15–18 的本地模块。`r4.py`、`build_r4.py`、`verify_r4.py`、beta 的 integration/evidence/apply_eyes/build_beta、c45 commit1/commit2 源码与测试均已对照。附件内外置 `r4/evidence/integration.py` 是冻结来源，运行候选使用的是 Cell 13 内联版本。旧 verifier 使用外置 beta 实现与最小 QwenAgent/CtlState 替身，不能证明候选真正的 Agent.step。

新候选的实际次序为：Cell 6 设置六个开关；Cell 10 绑定模型/传输与 RTC；Cell 13 定义并接入 Controller、Compiler、EvidenceLedger 和 r4；Cell 15–18 写出本地模块；Cell 19 的 `Agent.step` 进入 QwenAgent；Cell 20 校验部分运行绑定并进入生产服务。完整符号位置见 [source-map.json](inspection/final/source-map.json)，以下均为 **0-based cell、1-based 源码行**：

| 新实现定位 | 上游输入与下游消费者 |
|---|---|
| Cell 13 `parse_program` 1033–1109；`Compiler` 1175–1307 | Controller/Actor 文本 → 合法命令与 SDK 工具参数；实际时长和开放尾交给 commitment 计算与账本 |
| Cell 13 `committed_left_s` 1490–1552 | 真实 program、接纳回执、帧界、epoch/crop → RTC、主 step、send、账本统一的有限承诺 |
| Cell 13 `QwenAgent._step` 1774–1960；`_ctl_step` 2195–2241 | observation、待完成程序、Future、已挂载 controller → 保护/替换/送出动作 |
| Cell 13 `EvidenceLedger` 2365–2701 | 真实送出的动作、回执、原始帧窗、中性样本 → EFFECT / NO_EFFECT / INSUFFICIENT_EVIDENCE |
| Cell 13 `_be_send` 2902–2926；`_r4_bind_sent` 3477–3493 | 提案经真实 Compiler/非 skip 发送 → 绑定 seq、命令、epoch/crop，才消耗 work 次数 |
| Cell 13 `pair_interact_cycle` 3250–3321；`work_and_shop_cycle` 3346–3396 | 执行绑定的结果 → 下一个源/目标、一次 end、店铺轮询或精确点冷却 |
| Cell 13 `ControllerAudit` 1631–1648；`_ctl_observe_progress` 1657–1673 | 生成/编译/挂载/运行事件与可信进度 → 审计、CODE_NONE 计数与真实 Coach 请求升级 |
| Cell 19 `Agent.step` 30–71 | 菜单与持续程序状态 → 共用 QwenAgent 路径；无另一个游戏身份 router |

原始与临时修复的反例和源码位置还分别见 [RTC 分报告](review-fixes/reports/rtc-controller-audit.md) 与 [因果分报告](inspection/causal/CAUSAL_AUDIT.md)。这些分报告保留中间版本历史；本报告裁决只绑定上表最终候选。

### 配置与 generic_proof 的真实证明范围

Cell 6 现在显式设置 `GGA_RTC_PREFETCH=1`、`GGA_RTC_OPEN_HOLD_FIX=1`、`GGA_BORROWED_EYES_CTL=1`、`GGA_EYES_R4=1`、`GGA_DEFEAT_MODAL_HANDOFF=0`、`GGA_CONTROLLER_AUDIT=1`。Cell 10 的 `COACH_THINK=2000` 保留，独立导出前言没有覆盖它；实际生产 runner 是否重写仍待其源文件。

旧 Cell 20 的前缀哈希在 Cell 6/13/19 已过期，而且仅列值，没有比较当前 notebook 的实际字节。新构建重算前缀；外部 manifest/check_identity 绑定完整 Notebook 和 cell 顺序。Cell 20 检查环境、关键全局绑定、pair/work 接口、`_be_send/_be_plan`、本地模块实际路径和字节；使用显式 RuntimeError，避免 Python -O 移除检查。状态写成 `runtime_identity_checks_passed`，同时保留 `cpu_release_status=BLOCK_PENDING_COMPLETE_EVIDENCE`，避免把运行身份检查称作放行。

它仍不能自证完整文件自身哈希、任意运行中 monkeypatch、整个内核执行历史或外部 wheel/model 的内容。完整 Cell 20 没有执行；CPU attestation 只抽取配置 guard 做六个漂移负例，不冒充服务启动检查。[构建结果](inspection/final/build-attestation.json) 记录了实际验证边界。

## 4. 关键缺陷、修复及反例

### 4.1 开放尾、有限程序和连续动作

旧 Compiler 可残留上次 `committed_ms`；工具裁短每步最大时长时，又用请求的开放尾时长相减，可能把真实有限前缀算成零。现在每次 compile 清理状态，使用实际发出的开放尾。当前 `_send` 每次创建 Compiler，因此“实例复用残留”是类契约缺陷，不夸大为现场每个动作必然发生。

新 `committed_left_s` 不能仅做 raw_left − requested_tail：必须核验程序所有权、真实尾部边界与回执。独立复审曾推翻这一简化中间补丁；SDK 裁短尾、合并同键段、冲突帧界均保守保留有限承诺。实际 Agent.step 用例验证 raw busy 只剩可替换开放尾时，下一 200 ms 格可以换向并连续再次换向；tap、有限 hold、drag、复合程序和 ready Actor 后缀在有限前缀结束前仍受保护。

重发节流只针对相同的单个无时限 hold。已完成的离散动作和定时动作可再次发送；实际动作仍未完成、或回执刚宣告开始的格不应被错误当作“完成后重复”。最终测试把这些时序边界写入原始结果。[RTC 最终结果](inspection/final/rtc-final.json)

### 4.2 Handoff、CODE_NONE 与审计

旧 handoff 仅 Future.cancel，不能取消已经在跑的旧 Coach transport；另外可能先新建 Coach 再在同格取消。修复后绑定 issued_frame、episode 与 controller_generation，取消的是本 agent 的过期请求；当前格新 Coach 保留单飞槽，失效上下文的迟到结果不重新挂载。Actor 是独立所有权，不被 handoff 取消。零持续释放根据实际工具 schema 选择；`duration_frames=0` 并非仅凭字段名就可判定的 bug。

两次合格 non-menu CODE_NONE 才在真实 `_plan_request` 中加入 `STALL ESCALATION`。菜单、可信分数增长、挂载与新局都有复位检查；没有可信 score reader 时保持 None，模型文字 SCORE 不当作可信分数。实际写出并读回的 JSONL 区分 `not_generated / none / compile_failed / mounted / runtime_failed`，只记录帧/epoch、源哈希、事件和异常类别。测试用无敏感值的哨兵验证原代码及异常值不会落盘。[ControllerAudit 原始样例](inspection/final/rtc-final-controller-audit.jsonl)

### 4.3 动作提交与因果账本

四层证据没有合并成一个“画面动了”布尔值：

| 层 | 实际键与生产者 | 必须拒绝或保持未知的情况 |
|---|---|---|
| 实际提交/接纳 | `begin` 的 `seq/sent/tool/command/ops/epoch/crop/action_identity/representation_complete`；SDK `ok/error/tool/received_frame/frame` | 未发送、被拒、错误字段冲突、bool 伪整数帧、旧或不匹配的命令；host seq 是本地身份，不虚构 SDK 必填 seq |
| 完整执行窗 | 原始 frame hash、冲突记录、`effective_frame/end_frame/completed/frame_coverage` | 缺帧、漏决策格、未完成、裁短表达、epoch/crop 变化；决策抖动只丢 pending，不抹掉同场有效基线和冷却 |
| 中性背景 | 同场同 crop、同 duration、空间对齐的两个独立 `baselines` 窗 | 共用端点/重叠、旧样本、未来样本、动态 raw clock、预算不足；都不能产生静态负证据 |
| 可归因效果 | `attributable_action_effect/visual_response/net_pixels`；进度字段仍空 | 本动作方向/同 track/局部变化不对应时保持未知；不能借别处时钟或已验证的另一个方向证明这次动作 |

修复前可用远处 9 个像素变化加一个方向 track 见证错误得到 EFFECT；现在还要求本次 track 位置附近确有变化。静态零推进、正确方向效果、无关局部变化、16/17 像素阈值、4032/4033 全局变化边界均有可执行反例。局部 click/drag 视觉变化缺可靠因果见证时仍保守 UNKNOWN；这限制了真实 pair 成功/end 的可证明范围，不能宣称游戏已能稳定完成。

同一短动作两次因缺基线而未知后，才在场景稳定和限频/预算内采集两个严格独立的中性窗。完整一像素时钟仍保持 UNKNOWN。UNKNOWN 不增加也不抹除已有有效负计数，EFFECT 清零；第六个完整可归因 NO_EFFECT 才触发专用 handoff。完整 pair sweep 的显式交回另测，UNKNOWN sweep 的 no_effect_streak 为 0。[因果最终结果](inspection/final/causal-final.json)

### 4.4 r4 pair/shop 与通用几何

原 `after_seq` 预先猜 `seq+1`，未发送提案也占位。现在 proposal 仅在实际非 skip `_send → begin` 后按命令、after_seq、epoch、crop 绑定。work_left 同时改为真实发出 work 才减。断链、外来结果、重复空候选均不借用他人的结果或无限等待。

原 target/drag NO_EFFECT 会走成功路径并点击 end；现在仅与当次目标成功身份相符才允许 end，实际送出后至多一次。UNKNOWN 前进且不罚。店铺 UNKNOWN 轮询下一点；NO_EFFECT 只对精确店铺点冷却 15 格，避免第二次失败时通过通用点击 bin 冷却误伤近邻店铺。pair/shop 消费正负分支有部分使用明确标记的 synthetic_settlement；它们证明消费者的身份与状态约束，不能证明真实视觉已产生点击 EFFECT。

旧文档宣称的二元 y-band 实际永远先被解析为点。新接口使用明确 `{'yband':[lo,hi]}` 或 `('yband',lo,hi)`，普通 `(x,y)` 保持点语义。另一个最小反例是同一行三点从 y=100 平移到 y=400/700，默认配对规则会变化甚至选择自身。修复后默认从同一有限几何边集合取角色，量化原点随点集移动。它消除了确定的绝对 y 先验差异，没有把它宣称为已发现游戏 ID router；真实候选质量和棋盘语义仍需 68 帧验证。

### 4.5 控制器 AST 与交付身份

旧 AST 仅限制显式私有属性，`str.format` 的格式字段能通过函数 globals 读取无敏感哨兵 `CTL_SRC_MAX=3000`。新受控调用名单拒绝这条路径、任意间接 callable、指数操作及吞掉预算异常的结构，同时正常容器、指定 math 和 host 接口仍能编译挂载。该加固仍不是可抢占的进程级 CPU/内存隔离；原生容器运算等成本不受完整硬限制。

独立复审还发现本次初版交付器自己的两个问题：读取文本规范化 CRLF 导致补丁无法应用到原字节；只验证新临时构建的声明，漏查交付目录里的真实 agent.py。现已用原始字节保留换行并实际 git apply；真实 agent.py 和四个模块全部回读，逐一加无害注释均被拒绝；非空输出目录拒绝。修前反例和修后验证均保留。[修前复审](inspection/rtc/root-build-review.json)；[修后独立复审](inspection/rtc/root-build-review-fixed/independent-review.json)

## 5. 旧基线复现与最终回归

| 同一范围 | 原基线 | 最终新候选 | 适用范围 |
|---|---:|---:|---|
| 新 RTC 定向回归 | 6/19 通过，13 个失败组 | 19/19 通过 | 真实候选入口 + 合成 observation/SDK surface |
| 新因果/r4 定向回归 | 0/18 通过 | 18/18 通过 | Agent.step、真实账本组件、标记过的 settlement 消费测试分别声明 |
| 源码/身份 | 6/6 | 6/6 | 编译、字节/顺序、实际路由反例；不是任意 Python 无路由证明 |
| 构建与导出身份 | 不适用 | 9/9 | 干净构建、原始补丁、实际文件与环境 guard |
| 旧 c45 Evidence 测试 | 17/17 | 未拿旧 suite 替代新审计 | 原外置 Evidence |
| 旧 c45 RTC 测试 | 6/6 | 未拿旧 suite 替代新审计 | 缺 runtime，使用 Cell 10 后缀精确重建件，身份限制明确 |

前后定向结果见 [旧 RTC](inspection/rtc/baseline-final-entry.json)、[新 RTC](inspection/final/rtc-final.json)、[旧因果](inspection/causal/baseline-final-entry.json)、[新因果](inspection/final/causal-final.json)。测试集针对已发现的失败模式设计，0/18 不能解释为旧基线所有功能为零。

旧 verifier 的 10 个 legacy 输出记录均产生 pass；它用 stub 和手写结果，最低 14 项无一能凭此完整签发。独立执行时 small/worst 的旧“paired”暖态 p95 为 0.408562 / 1.980263 ms，但计时仅为分别测得的 baseline 区段加 helper。resize 准备、Tracker、八次预热等不在相同完整测量区间。更直接的负例是把 p95 注入 999 ms，旧 run_verification 仍 `status=pass, ok=true`：它没有检查门槛。[旧实跑](inspection/provenance/legacy_verifier/report.json)；[999 ms 负例](inspection/provenance/legacy_gate_threshold_negative.json)

## 6. 完整感知补充计时与正式门边界

按原 make_boxes 的 seed 7、small 320×240、worst 1280×720、各 270 次（前 10 cold / 后 260 warm），事前固定登记后只跑一次。两分支使用独立但同源的真实候选 namespace、同一图像工作量，一支含 pair/shop proposal calls，一支不含。实际测量包括 Scene/distance、JPEG 解码与 motion/_small、生产默认 crop、ctl_view、真实 CtlTracker、_be_observe/缓存/账本与 CtlState。

| 场景 | 不调用 cycle，暖态 p95 | 调用 cycle，暖态 p95 | 要求 |
|---|---:|---:|---:|
| small | 17.763157 ms | 17.966688 ms | <2.0 ms |
| worst | 112.054486 ms | 111.971694 ms | <2.0 ms |

有 cycle 的分阶段 p95：small 的 Scene 2.964235、decode/motion 2.017278、crop/view/tracker 12.236250、evidence/UI 0.589440、state/cycle 0.146627 ms；worst 分别 15.069332、39.933322、59.730047、2.201929、0.239574 ms。各阶段分位数不能相加，也不能从微小两分支差异推断 cycle 加速。观察到的主要成本位于感知与追踪，不能通过只报告 helper 的低耗时证明全路径达标。

这里扩大了旧计时边界，并改为八个准备观察之后连续状态更新，因此明确是 **补充诊断**，`release_evidence_eligible=false`。它排除 Controller.call、_send/SDK 交付、菜单、模型/Actor/Coach、Cell 6/8/20；不替代完整 Agent.step 59 格门，也不冒充原正式 paired fixture。正式门未证和补充诊断超标分别记录，没有换阈值或挑最快样本。

[registration.json](inspection/final/full-perception/registration.json)、[raw_samples.json](inspection/final/full-perception/raw_samples.json)、[report.json](inspection/final/full-perception/report.json) 与 [integrity.json](inspection/final/full-perception/integrity.json) 保留 540 行、1080 分支测量。事后只做一次算术复算：样本 ID/温度顺序、两分支、阶段总和/首尾边界、p95 全一致。p95 沿用 `sorted[int(0.95*n)-1]`，260 个暖样本取零基 index 246。

59 格的历史 trace 单列复算：有效格 4..236、步长 4，共 59；缺 11 格，实际 48 个调用；p50 100.85780000372324 ms、线性插值 p95 160.58679500129074 ms。它没有本轮候选身份，旧 runner 又有不同配置/门槛，因此只说明历史数据在 R21 数值标准下不达标，不能给新候选填入失败或成功的实测值。[历史复算](inspection/provenance/historical_rtc_trace_recalculation.json)

## 7. 无路由、依赖与封存准入

实际候选的 Agent.step、QwenAgent、Controller/Actor、Compiler 和四个本地 o1 模块未发现按 game ID/title/URL/指纹查表切换策略的分支。统一提示会包含 title/description/controls 等任务信息，与代码中另选专属策略不同；它不证明模型权重内部没有记忆。Cell 16 START_CLICK_GRID 的注释承认某标题上的测量来源，运行时用同一几何列表；保留泛化/来源风险，不把注释本身视为身份 router。

独立无路由负例在真实 Cell 19 Agent.step 插入 `game_id` 分支，实际动作随身份改变，AST tripwire 与冻结身份检查均拒绝；字典 get 路由也有执行负例。静态 tripwire 不是完备分析，例如 `k='title'; info.get(k)` 的计算键未被当前简单规则追踪。结论依据人工调用链审阅与局部反例，不把“零命中”当作全局证明。[源码/身份结果](inspection/final/identity.json)

生产闭包仍是实质阻塞：Cell 6 自动在 `/kaggle/input` glob/rglob 找 SDK、wheel、模型，Cell 8 有递归 precache 和 trust-remote-code；实际被找到的目录/包未提供哈希。新的 asset_admission 是审核工具，还没有证明覆盖了所有生产安装/缓存入口。Notebook 内部没有发现路由不等于未审依赖必然无路由。

准入器先核对身份/来源/批准记录，再解析路径；递归检查元数据中的封存身份，规范化百分号编码与 Unicode；拒绝路径逃逸、软/硬链接、glob、ZIP 重名/大小写别名/特殊文件/嵌套 archive。Match-3 只允许已确认的 `synthetic_batch2:S37_prism_match3`。负例仅使用元数据字符串和本地合成空文件，没有读任何封存资产。此次独立复审修正过嵌套 provenance、编码 S24、全角名称、机制拼写、ZIP 别名等最初漏检。最终 39/39 通过。[准入结果](inspection/provenance/admission_after_and_router_tests.json)

证据门校验器要求独立 registration，不能只用包内自己声明的 registered hash 自证。它保留 paired 270/10/260 顺序和原 quantile，RTC 59 个固定帧与 missing/skip/active coverage 分离，68 条独立准入与逐项哈希绑定，严格小于号。独立反例覆盖删样本、改冷热分类、恰好 2/45/85 阈值、NaN、把持续动作覆盖抵扣 missed、重复/缺帧和假注册。45/45 在普通 Python 与 -O 均通过；合成 schema 正例也始终 release BLOCK。[schema 普通结果](inspection/provenance/gate_schema_regressions.json)；[优化模式结果](inspection/provenance/gate_schema_regressions_optimized.json)

### 外部来源限制

GitHub 对 38 个可见分支仅做树/路径元数据发现，没有读取封存路径内容；当时没有 R21 候选，随后按用户补充授权独立生成。官方 SDK 源码没有取得；项目 `PROTOCOL_FACTS.md` 是内部 SDK 1.3 摘记，不能升级为官方原件。历史 receipts 不含必填 SDK seq，修复没有发明该约束。

Hugging Face 只核对 Intel/Qwen3.8-Flash-Next-W4A16-AutoRound 的元数据/文件目录/tokenizer 配置，观测 revision 为 `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`，未下载权重，也不能证明实际 Kaggle 附件等于它。远程桌面只查设备可用性，没有进入远端文件、进程、D 盘或凭据。Kaggle 比赛/规则页面没有获得可读正文，当前无路由标准来自用户任务和项目内部约束，不宣称已完成官方规则核验。[来源限制与连接记录](inspection/provenance/connector_checks.json)

## 8. B 计划、补件与下一步

B 仅审阅：Sigil Deck → Asteroid Capitalist → Survivor Draft → Blarglike；每场 seed 42、600 秒、12,000 帧、2,999 非终端决策格；C3=0、保留原模型热机，独立 `/content/gga-b-r4-fix`。最低门为 Sigil 挂载 >=1 且分数 >12；Asteroid HUD 峰值 >=1,050 且漏格 <=30；Survivor raw >=2,100 且漏格 <=10；Blarglike >=4 且无 controller crash。研发目标没有混写为最低门或已达到结果。HUD 必须有截图和帧号，SDK 缺值保持空。

当前 runner 未冻结，`runner_argv=null`；可执行的 CPU 检查命令已写 [README.md](README.md)。没有编造一个看似可运行的 B 命令。若未来关闭 ControllerAudit，必须形成新 SHA 并证明行为等价；不能称字节未变。生产包的 Cell 20 和 generic-offline-gate.json 必须在实际环境重新生成。

最小剩余材料及工作见 [missing-evidence.json](missing-evidence.json)：官方 SDK/原 350 ms 夹具及准入、冻结 68 帧清单/文件/结果、历史 142→0 原始轨迹、完整生产依赖与 runner、完整 paired fixture 及性能修复后的新证据。真实 click/drag 效果需要可归因见证与真实生产者正例，现有合成 settlement 不能代替。B summary/trace/HUD 属后续实机阶段，不要求为了本次 CPU 审计违规先跑 B。

原基线裁决为 BLOCK（独立反例可复现）；新候选裁决仍为 BLOCK（已修复源码子集通过，但正式门不满足/缺证）。这两项裁决分别绑定各自 SHA，不互相替代。
