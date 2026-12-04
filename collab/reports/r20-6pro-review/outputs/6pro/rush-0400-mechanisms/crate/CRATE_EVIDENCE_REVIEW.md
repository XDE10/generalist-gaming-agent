# [开发对照] Crate 轨迹、PR 身份与正式提交回执审查

## [开发对照] 结论与证据边界

[开发对照] 这次核验能确认 Crate 在第 301 帧（15.05 s）的采样点已到 319、两个 180 s 消融臂随后长期没有刷新最佳分；不能把整段停滞描述为同一个程序一直顶墙。原始 GPU 轨迹保存了每次决策的输入、前后协议回执和 Coach 统计，没有保存逐帧画面、背景校准、scene/crop 身份或 Coach 回复正文。缺失列已逐行标为 null，归因状态保持 INSUFFICIENT_EVIDENCE。

[开发对照] 提示词存在可直接定位的控制器弃权诱因：bd64619 的 Notebook Cell 14（零起始 cell index）L841 明确要求需要思考的谜题、菜单、放置和经营游戏输出 CODE: none，L917 继续限定 fast real-time games only；2048 是例外。该规则支持“改写控制器适用边界”的单变量实验，但历史未保存 CODE 正文，因此不能确认本局具体是哪次 none、编译拒绝或运行异常造成 controller_active_grids=0。

[CPU 功能验证] 现有确定性游戏状态回放显示大量位移、撞墙及部分重开/关卡变化，是对历史输入排程的开发诊断。回放中的 wall/unchanged 标签不是 GGA 运行时三对齐与 no-op 校准后的 NO_EFFECT。本审查没有重跑该回放，也没有读取任何封存游戏源码。

## [正在跑的实验] 真实官方只读查询

[正在跑的实验] 已使用电脑上原有 Kaggle CLI 执行只读 submissions 查询，未启动提交或登录，未读取/输出凭据。查询时间由设备 UTC 时钟记录：2026-12-04T11:14:10.328660+00:00 至 11:14:16.621879+00:00，即 UTC+8 的 19:14:10–19:14:16。查询 returncode=0。请以这个采集时刻描述状态，不将其写成报告发布时刻的实时状态。

| 证据状态 | Submission | 精确候选源码 | 返回状态 | publicScore |
|---|---|---|---|---|
| [正在跑的实验] | 59335053 | be7b10e28b7a3ad4dc283537bacaf25913b40908；无四样例路由 | SubmissionStatus.PENDING | 空字符串，未知 |
| [正在跑的实验] | 59335054 | bd64619a0206bff35b330f47077058982ddb73c1；无四样例路由 | SubmissionStatus.PENDING | 空字符串，未知 |

[正在跑的实验] 完整目标行、命令和时间在 official-live-query.json；原始归档 official-submissions-389ae4ff.json 与 official-launch-3dab94e8.json 同时保留。launch 的模型、容器和 offline 配置是提交输入身份，不是完成评测证明：两臂均 Flash-Next W4A16 + drafter、NvidiaRtxPro6000、offline=true，sample_dispatch=false。原版打包 Notebook SHA256 e6150c852a65418052351a0d81f42ca76e2d7b751a1ae2fcd94b1df584eaac3d；PR18 打包 SHA256 374222457274025cafc35d9d20a95dc0714a967bc82d864e62de74b7d9849b62。

## [开发对照] PR 与真实评测 SHA

| 证据状态 | PR | 当前 base | 当前 head | 当前 GitHub diffstat | 已落盘评测身份 |
|---|---|---|---|---|---|
| [开发对照] | #17 | codex/r16-qwen-profile @ 21b22b1abdb7dbef0847f31a7b346bc41fa2f24f | codex/r16-6pro-next @ 9aa2cec8223265dbbeef71525d671dacdad777c4 | 228 files, +54091/-124 | ba38799a 报告实际比较 9610f893e7ecf437c904721ed20016e4dafb9b0e 与 9aa2cec8223265dbbeef71525d671dacdad777c4 |
| [开发对照] | #18 | main @ cc67f172fd3a6ff2b93eef66a0f2708c8d6961c2 | codex/gga-0388-public-coach @ bd64619a0206bff35b330f47077058982ddb73c1 | 4 files, +244/-0 | c047ac77 与 Crate 消融使用 bd64619；上游对照 be7b10e |

[开发对照] PR18 的四个当前差异文件是 references/gga-0388-stateful-coach/{LICENSE,README.md,agent.ipynb,kernel-metadata.json}。Notebook 的单行序列化使 GitHub 行数不能表达机制规模。相对 be7b10e 的关键机制为 ReceiptAwareQwen 回执筛选、重启旧会话清理、COACH_THINK 开关及独立只读 ActionEffectAudit。完整当前 diff 在 pr18-current.diff；PR17 全部变更文件在 pr17-current-changed-files.json。这里没有把 PR 当前 head、报告提交和运行 SHA 混为一项。

[开发对照] ba38799a 摘要核实：Sigil 两臂 0→0、Crate 0→0、Survivor 2164→2164；Sigil generation_attempts 两侧均 0，Crate 1→2。该记录的 ACCEPTED_NO_EFFECT 自带定义 no_verified_effect_observed_in_deadline_not_proof_of_zero_effect，必须保留其旧定义，不得重新命名成此次严格定义的 NO_EFFECT。pr17-runtime-summary-excerpt.json 保留精确字段。

[CPU 功能验证] PR17 PR 文本中的最终 CPU 受测代码为 845956420da1daba38cf5f73277488cd89536fa2；9610f893 是其报告/证据提交，c61e7c09252516d35bc0090b7525f36b113a6f47 是另一条 REUSE→REQUERY CPU 修复。它们的 CPU 结论与上述 GPU 分数分栏使用。

## [开发对照] 600 s、180 s 与回执文本消融必须分开

| 证据状态 | 运行 | 上游/标准臂 | PR18/去文本臂 | 解释 |
|---|---|---:|---:|---|
| [开发对照] | c047ac77；三局600s均分 | 0.553492 | 0.466455 | delta=-0.08703703703703702，非榜分 |
| [开发对照] | 同组Crate 600s原始分 | 579 | 344 | 两臂 controller_active_grids 都为0 |
| [开发对照] | 独立Crate 180s快测 | 344 | 675 | 与600s并非同一条轨迹 |
| [开发对照] | 后续Crate 180s回执文字单变量消融 | 344 | 344 | fallback 3→1；首次采样到344由140.05s推迟至160.05s |
| [开发对照] | 六款180s整体 | — | mean_delta=-0.005218253968253979 | 6/6完成，需600s确认 |

[开发对照] 现有 STALL_15_135.md 首段把最后一组 344/344 写成“两次600秒”，与 trace.frames=3600、37 个每5秒检查点和消融 summary 的 scope 明确矛盾。本报告纠正为 180s；不修改原始归档，避免破坏证据哈希。

[开发对照] 六款快测 summary 的元数据包含 S21、S22、S23 与 S24、S26、S28。它与本轮“未拆封 S24–S30”表述存在历史暴露冲突。本次仅读取了汇总文件；S24–S30 继续封存，其旧汇总也不能作为独立未触碰 holdout 证据。

[开发对照] 相同游戏 seed=42 没有固定全部模型随机性：bd64619 Cell11 L86/L120 的 Coach temperature=0.6，正文没有将游戏 seed 作为推理请求 seed。另据已归档运行说明，180s快测有并发/MAXREQ差异。675 与 344 的首次分叉不能由最终摘要恢复；不得据此断言“180s以后必然崩溃”。

## [开发对照] t=12–60s 的完整输入账本

[开发对照] 已为每臂导出241个网格位置（观测帧240至1200，步长4，两端都包含）的 CSV 与 JSON。decision_recorded=false 指该观测帧没有决策记录，不自行补造 skip；source frame、旧 last_receipt、新 resulting_receipt 分别保存，不把请求创建帧当应用帧。

| 证据状态 | 12–60s指标 | 标准PR18 | 去回执文本 |
|---|---|---:|---:|
| [开发对照] | 有记录决策 / 241格 | 126 | 111 |
| [开发对照] | 无决策记录格 | 115 | 130 |
| [开发对照] | skip | 52 | 35 |
| [开发对照] | sequence | 25 | 40 |
| [开发对照] | press_key | 31 | 21 |
| [开发对照] | click / move | 17 / 1 | 13 / 2 |
| [开发对照] | 非skip总数 | 74 | 76 |
| [开发对照] | resulting_receipt.ok=true | 126 | 111 |
| [开发对照] | reported dropped事件 | 0 | 0 |
| [开发对照] | actor_step_ms均值 | 242.6262 | 282.2907 |
| [开发对照] | Coach calls累计（窗末） | 3 | 3 |
| [开发对照] | Coach fallbacks累计（窗末） | 2 | 0 |

[开发对照] 原始 receipt 全部省略 dropped 键，导出保持原样；“没有报告丢弃”不能伪写成原始记录中出现了 dropped=[]。输入 ok 只反映协议接受。逐像素变化、净像素差、no-op 校准、scene_epoch、crop_box、PLAN/ACT/CODE、controller lifecycle 都没有历史记录，表中明确保留 null。NEXT 甚至不是这个版本的 Coach 字段（实际格式 PLAN / ACT / CODE，Cell14 L910–917、L1777–1785）。

[开发对照] 第240帧仅标准臂决策；第260帧是共有且动作不同的最早记录，标准臂 ArrowLeft，去文字臂 click(398,526)。第301帧两边采样最佳分都到319。原始采样只能把首次到319定位到前一检查点与301之间，不能把15.05s写成真实得分发生的精确时间。

[CPU 功能验证] 15–60s已有确定性回放事件另存 *-15-60-archived-replay-events.json：标准臂 hero_moved=42、wall=26、unchanged=34；去文字臂 hero_moved=105、wall=84、unchanged=47、phase_changed=2、level_changed=1。这些是回放游戏内部状态事件，不是原始GPU画面净差分。

[CPU 功能验证] 15–135s归档回放：标准臂297次具体输入中132次位移/92次撞墙；去文字臂764次中322次位移/288次撞墙/13次箱堵。标准臂最长连续同位撞墙是在72.40–74.75s、[3,7]连续8次ArrowDown；去文字臂85.00–86.05s、[1,1]连续9次ArrowLeft。证据支持“局部重复无益输入和缺乏有效解题计划”，不能支持“319以后所有动作都没有状态变化”。

## [开发对照] controller_active_grids=0 的可证实分解

[开发对照] 直接源码路径：Cell14 L1851–1882 按 CODE 字段解析/编译、记录 reject/start/resume；L1813–1834 处理调用错误和不可读命令；L1837–1847 停止并在错误条件下 drop。异常不是源码中完全没有记录：ctl_events、ctl_note、Controller.err 都有内存证据，只是旧 runner 没归档。

[开发对照] _ctl_step 中仍有 delta>BIG_CHANGE、ctl_still/CTL_STILL 的停控门（L1800–1809）。这能解释为什么新补丁需要审查这些旧门的边界，但没有旧局的生命周期事件，不能把这一条指定为579/344分差的唯一原因。controller_active_grids=0 也不足以区别没有生成、编译失败、第一次调用前暂停、调用后错误卸载等分支。

[提案] 最值得下一轮单独检验的是提示词/状态接口改变能否让 puzzle/card/UI 产生可编译的短状态机；同步使用只读采集消除上述归因盲点。先验收“合成并真正调用”的覆盖率，再看600s原始分，不用CODE非空率替代闭环控制质量。

## [CPU 功能验证] 已交付的只读 trace 扩展

[CPU 功能验证] coach_trace_extension.py 只把字段追加到现有 runner 的 decision trace row，没有新的调度器、HTTP请求或文件写入器。它捕获 _plan_request 的请求身份、原帧/裁剪/图像哈希、_read_advice 应用的完整正文与 PLAN/ACT/CODE 分段、_ctl_advice/_ctl_step 前后状态和新 ctl_events。缺失 scene_epoch/document_id 保持null；audit_episode 独立命名，不冒充真实场景纪元。源码、观测与请求哈希保留。

[CPU 功能验证] test_coach_trace_extension.py 的7项测试全部通过：返回值/动作不变、原始回复与请求绑定、none/编译拒绝、重启身份失效、原策略异常仍原样抛出、快照写入器故障不影响策略、事件溢出显式记录、卸载恢复方法。测试使用受控假Agent验证适配语义，不是实际模型分或GPU吞吐证明。结果在 audit-capture-cpu-results.json。

[提案] G4 runner 接线示例见 AUDIT_CAPTURE_USAGE.md。此模块只记录被 _read_advice 应用的回复；后台完成但因超龄丢弃的正文需由现有 future/result 日志补录，不能把本模块声称成全部服务器响应的完整审计。所有采集耗时必须计入端到端wall latency；图片存盘使用现有快照输出路径并在两臂保持同配置。

## [开发对照] 证据与复核入口

[开发对照] 本目录保留原始压缩trace及其SHA256：pr18.trace.json.gz=00a0d71531d05833d760b217b9a89aa2c58c0a96d2195b2ca7e0ae4ca971dfaf；without_receipt_text.trace.json.gz=2b0f0d1c7b64669ac0f96f08291bbb5a94adcf6584edc5455d8a062667c445e3。extract_crate.py 从固定30678465 git对象导出；未改data/、未读封存源码、未运行GPU。

[开发对照] GitHub固定来源：
- https://github.com/XDE10/generalist-gaming-agent/blob/30678465a61a950d8c853359e4779b0ce3e95bfe/collab/reports/r20-rush-0400/crate-diagnosis/evidence.json
- https://github.com/XDE10/generalist-gaming-agent/blob/30678465a61a950d8c853359e4779b0ce3e95bfe/collab/reports/r20-rush-0400/crate-diagnosis/STALL_15_135.md
- https://github.com/XDE10/generalist-gaming-agent/blob/c047ac77e3fef1bdc18361ec2d66d89a895db724/collab/reports/r19-colab-public-pair/summary.json
- https://github.com/XDE10/generalist-gaming-agent/blob/b73c41f6de3cdd86e252581987a0b4ef06195ff3/collab/reports/r20-full-pool-ab/feedback/crate-ablation-summary.json
- https://github.com/XDE10/generalist-gaming-agent/blob/bd64619a0206bff35b330f47077058982ddb73c1/references/gga-0388-stateful-coach/agent.ipynb
- https://github.com/XDE10/generalist-gaming-agent/blob/ba38799a/collab/reports/r19-kaggle-breakpoints/summary.json
