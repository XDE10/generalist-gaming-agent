# Wave 16：PR-1 + PR-3 实施与验收记录

审计基点为 GitHub `origin/main @ e6d15249d3c57a1a6a1235688e293e244f1e32ba`。这份实现处理 R14 高危发现 #2/#3/#4；PR-2 拥有的观察、因果提取与 UI 代码不在本变更内。

## 一、已实现的运行行为

### PR-1：ZIP 身份隔离和正式部署入口

`scripts/unified_eval_entrypoint.py` 每次加载 ZIP 均启动新的 Python 解释器，使用 `subprocess.Popen([sys.executable, '-I', ...])`，不 fork 宿主、不重导宿主 `__main__`，也不在父进程 import ZIP 中的 `src.*` 或初始化 CUDA。父进程仅校验/解包字节及交换有界 JSON 消息。正常 Python 包仍执行 ZIP 自己的 `src/__init__.py`；没有该文件的 bundle 才使用隔离的 namespace package。

正式完整评测 API 是：

```python
run_bundle_evaluation(spec: EvalRunSpec) -> EvalManifest
```

`EvalRunSpec` 可以指定一个受信任的本地 `绝对文件路径:函数名` evaluator，或完整的多局 observation 序列。一个 worker 仅构造一次 Agent。evaluator 接收借用句柄：`step` 和属性操作委托给真实 Agent，每局 runner 的 `close()` 只归还借用，真实 Agent 由 worker 的 `finally` 统一关闭。普通 ZIP 代理的重复 `close()`、句柄关闭及 worker 清理也汇合到同一个幂等 close owner；关闭后的 bootstrap/统计仍可读取，关闭后的评测 step 在 fail-fast 模式明确报错。

初始化、完整 evaluator、退出共享同一绝对 deadline。墙钟包含冷启动和退出；退出超时或清理失败不能返回成功 manifest。调用者仍可使用 `load_agent_from_zip()` 的 `step`、模式、嵌套 runtime/telemetry 接口，但 JSON 返回对象不冒充官方 `gga.Action` 类型。正式类型相关验收应在完整 worker evaluator 中进行。

`run_context` 含统一 `seed`、`cadence`，支持 evaluator 显式接收 `run_context=`，旧 harness 也可从 `agent._run_identity` 读取。与 spec 矛盾的 seed/cadence kwargs、显式 observation cadence 被拒绝。manifest 明确区分 Agent RNG 已设置与游戏引擎 seed 尚未验证，避免把声明当实测。

身份记录分开保存：

- `harness_commit`、`bundle_source_commit`、ZIP 的 `bundle_sha256`、实际文件映射的 `runtime_files_sha256`。
- `model_revision`、`processor_sha`、`engine_binary_sha`、`wheel_lock_sha`、`route_config_sha`。
- `flags`、`seed`、`cadence`、worker PID 和 seed/cadence 证据范围。

未知 model/engine/wheel 证据保留 `None`。不由 harness SHA 推导 ZIP 来源。`build_submission_bundle.py` 将实际打包字节的 Git blob hash 与 HEAD 中的对应文件逐个比对；源字节有差异时 `source_commit=None, source_dirty=True`，不会把脏工作树标成 HEAD。旧 bundle 仍可读取，缺来源证据不能晋级。

### PR-1：绝对晋级门与同源后端

`promotion_gate.py` 在得分/效率分支之前共同检查：

- 峰值显存不超过 95 GiB；超过 85 GiB 仅发规划余量警告。
- P0 最大延迟严格小于 130 ms。P95 超限能证明失败，P95 合格不能代替最大值证据。
- 完整墙钟不超过 32,400 s。
- 完整 ComparisonUnit 和 ZIP/run provenance。必需哈希必须为合法十六进制长度，模型 revision 必须固定；缺失、占位或畸形证据返回 `INCONCLUSIVE_MISSING_EVIDENCE`。

已知绝对资源超限返回拒绝；不会被正分覆盖。在绝对预算内，显存增加 0.8 GiB 可以随得分改善正常晋级。相同 harness、seed、cadence 的比较约束也显式检查。质量率及 fatal 状态缺失不会默认为零；只有每局成功状态完整时才可推导零 fatal。

ComparisonUnit 支持真实 matrix 的 `weights_revision`、processor 文件 SHA 字典、input/output 配置，显式 `draft_model=None` 表示合法无 draft，字段缺失仍是缺证据。

`BackendRouteSpec` 是 submission 与 matrix 共享的构造源。matrix 导出完整 frozen spec、配置 SHA 及 `submission_environment`；正式入口完整消费这些字段。显式冻结描述缺模型/模板/开关/输出上限等字段时拒绝，不通过默认值补成一个看似完整的冻结路线。端点只允许 loopback，readiness 检查服务是否启动及模型别名是否匹配。没有加入外网推理或下载路径。

benchmark `TokenClock` 直接复用生产 `_TokenClock`，保留旧 `token_times` 遥测接口。两条路径同样跳过 prompt，生成 token 块 `3 + 1` 计数均为 4。

### PR-3：刷新预约、实际启动与结算

新增 `CompileGrant`、`reserve_refresh()`、`note_compile_event()`。预约不花次数；worker 接受时预留，未 started 的拒绝/替换/取消/过期释放预留及 cooldown。实际 started 的请求必须收到有效计量终态才能结算，缺成本证据不会用冷启动估值或零清掉负债。事务校验在任何账本修改之前完成，错误成本可更正后重试，幂等事件不会重复扣费。

真实 `AsyncCompilerWorker` 产生 accepted/started/terminal/consumed 等事件，P0 线程排空有界队列后更新 orchestrator；后台线程不直接改预算。所有终态，包括 failed/timed_out/cancelled/expired/superseded，按实际工作结算一次。已 completed 的结果若在消费前过期、被新结果替换或被关闭，另记结果去向，不再次收费。

三种计量币种分别记录：`cuda_event_span`、`server_inference_wall`、`request_wall`。本地 VLM producer 显式声明 CUDA event；HTTP producer 维持实际 server/request wall 声明。失败或未声明来源的后端记录真实请求墙钟，不猜测成 GPU 时间。旧 `gpu_s` 只为兼容遥测；预算使用分币种账本。跨 scene/game 的晚到结果保留原请求归属，不向新游戏收费。历史账本/episode 统计有界；统计读取采用稳定快照。

显式 grant 可以在旧 VLM policy 有效时触发替换，旧 policy 保留运行；grant ID、scene epoch、expiry、估计下一次成本、剩余刷新次数贯穿 router/controller。busy、拒绝和缺估计都不能消费刷新次数。HIGH urgency 仍立即走本地安全路径。

CPG 的真实被选动作进入与 macro 共用的 attempt 机制，只有匹配 receipt 的 accepted attempt 可形成 stall。等待、release-only、shadow、协议拒绝及错误 receipt 不会凭空形成干试次。

`PolicyAvailability` 包含 source stamp、绝对 expiry、roles_resolved、executable 和当前 observed stamp。覆盖率按真实来源的剩余寿命积分：source=0 s、mount=6 s、TTL=30 s 的覆盖止于 30 s，累计 24 s；不会延长到 36 s。roles 全失效、没有实际通过选择的 CPG 动作、跨 epoch 或到期均不算 executable coverage。

## 二、修改边界

共享文件只修改以下既定函数及必要 imports：

- `src/chimera_agent.py`：`_step_orchestrated`、`_tick_compiler_with_budget`。
- `src/game_compiler/controller.py`：`tick`、`orchestrator_refresh_signals`、`record_action`、`stats`、`active_vlm_policy_mount`。

没有改 `_step_after_observation` OCR 块、controller 的 `_live_policy_view` / `_observe_recovery` / `_confirm_recovery_picture` / `_step_cpg_policy`，也没有改 controller 的初始化/reset。controller 编译前置对 PR-2 freshness 采用可选兼容接入，缺新字段仍使用旧分支，允许独立合并。

同域必要配套为 matrix frozen route 导出、bundle 来源元数据，以及 worker 生命周期和原生 backend 的计量来源声明。`RUNTIME_FILES` 清单未改，`data/` 零改动。新增 fixture 中的标识只用于 CPU 反例；生产逻辑没有游戏 ID/标题规则。

## 三、可复现验证与边界

新增：

- `tests/test_wave16_pr1_isolated_eval_and_gates.py`：ZIP A→B/B→A、宿主预 import 污染、正规包初始化、多局单 Agent、每局 close 借用、异常退出清理、重复 close 精确一次、冷启动 deadline、完整 manifest、失败闭锁、绝对资源、缺证据、畸形哈希、真实 matrix 字段、route roundtrip/readiness、MTP token 块计数。
- `tests/test_wave16_pr3_refresh_transaction_and_coverage.py`：真实 worker 接受/启动、旧有效 policy + stalled/harmed、预约/退款、重复事件、失败/超时/跨游戏结算、有界多 episode 账本、结果去向、分币种预算、缺估计、CPG receipt 因果负例与来源 TTL/roles 覆盖率。

最终定向命令覆盖上述新测和 Wave 14 promotion/vLLM、Wave 15 lifecycle 旧测：**63 passed，72 subtests passed**。旧测试的 fixture 只按新契约补证据或显式模拟 accepted→started→completed，没有删除原有得分、配对、隔离或冷却断言。

主实现全套 CPU 检查点（最后 close-owner 收口前）：**588 passed / 44 skipped / 24 failed / 8 collection errors / 2,216 subtests passed**。相同环境的 e6 基线为 **560 / 44 / 24 / 8 / 2,173**；32 条 FAILED/SUBFAILED/ERROR 摘要完全相同，未新增失败。最后生命周期及契约收口已经由上面的最终定向回归覆盖；合并树全套由主协作者统一复跑。

本环境缺官方 `data/gga`。`test_wave15_chimera_exploit_refresh.py` 保持原内容，实际运行到官方 `gga.protocol` 导入处阻塞，基线同样失败。Task A 两类直接 safe-stop 官方协议测试也受相同缺依赖影响。没有用自制 `gga` 模块冒充官方协议通过。

新 controller 反例保留真实 Shield 调用；缺官方协议时最终候选安全回退为 skip。它证明真实 worker 已接收并 started、旧 policy 未卸载及 CPG 候选来源正确，不把这等同于实机协议动作已执行。

**没有运行 G4、CUDA、32×10 min 实机或 9h soak，也没有产生新分数。** 下一步仍需在严格离线 G4 上验证一次三图 compile、完整 suite 的单 Agent 连续局、P0 最大值/transport 延迟、显存峰值、wall、四类刷新漏斗及逐请求成本对账。缺这些实测与模型/wheel/engine provenance 时，晋级门保持 inconclusive。
