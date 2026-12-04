# PR #17 运行链独立审查

审查类型：只读源码、固定归档、CPU 合成反例。未运行模型、游戏评分或 GPU，未修改生产源码、data/、任何分支或 Colab 作业。源码快照为 `9aa2cec8223265dbbeef71525d671dacdad777c4`，已归档 CPU 受测版本为 `845956420da1daba38cf5f73277488cd89536fa2`。本文所有代码行号均指前者，除非另标。

## 一、直接影响下一轮的结论

1. **[事实] 三局开发对照暴露了至少两种不同的断链，不能统称模型没理解。** `s22` 的 `generation_attempts=0`，没有启动模型请求；`s23` 有两条 `ready` 结果，frame 732、1332 已 `POLICY_ACCEPTED`，`vlm_policy_v2_mounted=2`，但派发为 0，两个请求的 `model_decision_ids=[]`。`s21` 唯一请求在 frame 700 发出，后以 `STALE_SCENE` 过期。应优先分开“没有发请求”和“接受后没有合法动作”两条链，再测试模型。
2. **[事实+CPU反例] 已安装策略被当作可复用策略，和实际可执行性是两套判断。** controller 1284–1293 将 `has_vlm_policy` 传作 router 的 `has_valid_macro`；router 290–291 因而可返回 `REUSE`。controller 2591–2603 的真正 availability 还要求角色解析、当前 stamp 和实际派发。CPU 反例证明：策略存在、绑定目标全部缺失、availability=false 时，当前 router 仍 REUSE；只改一个布尔为绑定就绪值，同一 observation 变 REQUEST_COMPILE。这是可证伪的源码级候选，不是已证明历史 s23 的唯一根因。
3. **[事实] 当前 PR17 已比 CPU 受测版前进四个运行时修复提交。** `845956→9aa2cec` 中生产与测试五文件 `+162/-1`，包括 pointer-board 咨询、静态 HUD handoff、延迟 OCR 与队列保护。432 项/424 pass/8 skip 的归档不能自动覆盖当前 head；该 summary 总体 `passed=false`，官方入口和压测均 BLOCKED_PREFLIGHT。
4. **[事实+推断] 预算非常紧，但扩大预算已不是充分修复。** 三局 runner 用 `ConsultationBudget()`：16 次/6 秒、25% 保留→普通 12 次/4.5 秒。首次请求常在 35 秒/frame700。s23 两次约 1.58 秒后，下一次预计费用会跨过普通预算；CPU 原 router 验证 spent3.15+estimate1.58 被挡。根审查者复算的 45 局进一步显示：预算增大后有 6/45 行派发很多而分仍为零；不能把“更多动作”当目标推进。
5. **[事实] 本路径没有单独的 VLM Actor 请求执行器。** contracts 允许 `actor` 名字，worker 实际接受 compile，或启用后 compile/coach。controller 的 fast actor 是本地 Macro/PolicyExecutor/ProgramRuntime/OptionExecutor。不能把预留 actor 字段说成已有模型并发 actor。

关键原始证据：

- [s22 原始结果 L3020–3099](https://github.com/XDE10/generalist-gaming-agent/blob/99ec58ab5e00504d3d648e25f71fc3e983f8f3d7/collab/reports/r19-kaggle-paired/pair-1-candidate.json#L3020-L3099)
- [s23 两个接受后零派发请求 L3412–3500](https://github.com/XDE10/generalist-gaming-agent/blob/99ec58ab5e00504d3d648e25f71fc3e983f8f3d7/collab/reports/r19-kaggle-paired/pair-2-candidate.json#L3412-L3500)
- [s21 迟到结果 L3092–3126](https://github.com/XDE10/generalist-gaming-agent/blob/99ec58ab5e00504d3d648e25f71fc3e983f8f3d7/collab/reports/r19-kaggle-paired/pair-0-candidate.json#L3092-L3126)
- [真实三局 runner，固定受测提交和环境](https://github.com/XDE10/generalist-gaming-agent/blob/99ec58ab5e00504d3d648e25f71fc3e983f8f3d7/collab/reports/r19-kaggle-paired/prepare_r19_kaggle_pair.py)
- [432 项 CPU 归档及 BLOCKED_PREFLIGHT](https://github.com/XDE10/generalist-gaming-agent/blob/9610f893e7ecf437c904721ed20016e4dafb9b0e/collab/reports/r19-cpu/committed-validation/summary.json#L85-L267)

## 二、版本与实际执行边界

| 项目 | 精确版本/范围 | 证据解释 |
|---|---|---|
| PR17 base | `21b22b1abdb7dbef0847f31a7b346bc41fa2f24f`，`codex/r16-qwen-profile` | PR 查询时值；动态 PR 状态需以根审查时间为准 |
| PR17 current head | `9aa2cec8223265dbbeef71525d671dacdad777c4`，`codex/r16-6pro-next` | 当前代码审查位置 |
| CPU 真正受测 | `845956420da1daba38cf5f73277488cd89536fa2` | summary.git_commit；222 文件 digest `2dbf9c623bb0a1e4c86d9e85873628d00c220c1398e86677447bd54b24860877` |
| CPU 报告归档 | `9610f893e7ecf437c904721ed20016e4dafb9b0e` | 仅这一提交相对受测版是报告归档 |
| 三局 baseline | `21b22b1abdb7dbef0847f31a7b346bc41fa2f24f` | prepare_r19_kaggle_pair.py 的 commits |
| 三局 candidate | `9610f893e7ecf437c904721ed20016e4dafb9b0e` | 等价于当时受测 runtime，不是当前 9aa head |
| 后续修复 | `19b3dbf`、`1853849`、`1e3df45`、`9aa2cec` | pointer consult、static board handoff、delayed OCR、queue preservation |

**[事实] CPU → 当前差异。** `src/chimera_agent.py` +7/-1；`src/game_compiler/controller.py` +90；`src/game_compiler/router.py` +13；`tests/test_ggc_macro_router.py` +15；`tests/test_wave15_uncertain_live_handoff.py` +37。总计 5 文件 +162/-1。GitHub connector 某 compare 摘要曾返回这些文件 changes=0，已以本地 `git diff` 确认实际差异，不能照抄该摘要。

**[事实] 三局环境同时开启十个 candidate 因子。** `GGC_CONTROL_RECOVERY/TEMPORAL_EVIDENCE/TEMPORAL_MOTION/EPISODE_MEMORY/PROGRAM_RUNTIME/QUEUE_CONTEXT/TYPED_FACT_MEMORY/CAUSAL_TRACKING/HERO_FINE_GRID/CONSULT_EFFECT_AUDIT=1`。两侧共同 orchestrator、hero discovery、v11 perception、brief controls=1；option executor、learned shadow=0。模型 route 为 Qwen、SGLang auto-round、NEXTN/EAGLE 服务检查、three_shot=true、policy_v2=true、stream=true、thinking=false、timeout45s、max_output_tokens384。多个结构同时变化，因此同分不构成各机制无效的单独归因。

## 三、逐函数调用链与默认值

| 链段 | 文件/函数与行号 | 事实/风险/应验收 |
|---|---|---|
| 官方入口 | [submission/agent.py L29–109](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/submission/agent.py#L29-L109) | 默认 `CHIMERA_MODE=rule`；`ConsultationBudget.from_environment`；runtime route 不可用会降级 rule/shadow。`step` 捕获异常后本局 safe-stop，直到时钟回退/新局；`GGC_EVAL_FAIL_FAST=1` 可在验证时显式失败。必须归档 requested/effective mode、fallback、step_faults。 |
| 模型初始化 | [submission/agent.py L112–180](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/submission/agent.py#L112-L180) | vllm 路由用 BackendRouteSpec(require_ready=True)；本地权重路径有 profile/设备约束。评测不得悄悄落到 rule。 |
| 观察与时钟 | [chimera_agent.py L631–655](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/chimera_agent.py#L631-L655)；[action_ledger.py L230–350](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/action_ledger.py#L230-L350) | 源帧 obs.frame；cadence默认4；elapsed_s 是虚拟时间。重复观察不重复执行；新局/文档 reload 分开 epoch。receipt frame 是生效边界，不能与“发请求 frame”混用。 |
| UI/控制门 | [chimera_agent.py L740–906](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/chimera_agent.py#L740-L906) | `can_control` 依赖无boot_cmd、bootstrap非active且非uncertain、picture当前。uncertain允许有界恢复；不满足时常返回skip。后台输出ready不意味着绕过此门。 |
| scene生成 | [frame_view.py L146–184](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/frame_view.py#L146-L184) | epoch包括episode/document/menu generation、bootstrap active/uncertain、death/respawn；场景切换或这些状态变化都会增加 scene。必须记录具体原因，不能仅把STALE_SCENE归因模型耗时。 |
| 危险/可控事实 | [frame_view.py L225–285](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/frame_view.py#L225-L285) | 无hero且动画非FALSE时 hazard UNKNOWN；旧router将其归MED，通常不咨询。新pointer-only豁免已存在，但键盘棋盘仍可能走MED本地回退。 |
| orchestrator phase | [meta_scheduler.py L81–114](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/meta_scheduler.py#L81-L114)；[competition_orchestrator.py L539–595](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/competition_orchestrator.py#L539-L595) | 20FPS，12000帧，bootstrap35s/discovery100s/search240s；控制恢复满足条件才可8s后提前咨询；普通模型咨询只在指定phase；EXPLOIT要refresh理由及预算。 |
| consultation budget | [consultation_budget.py L15–69](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/consultation_budget.py#L15-L69)；[router.py L137–167](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/router.py#L137-L167) | 默认16/6、reserve.25、backend_reported。router prior估算0.25s，之后最后一次cost；计费区分request_wall/server_inference_wall/cuda_event_span。不能将这些总称CUDA实耗。 |
| route→request | [controller.py L1284–1382](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/controller.py#L1284-L1382) | route后还受fresh picture、scene_cut、has_policy、deferred、compile cooldown60帧约束。builder返回None也会零请求。要保存各gate，不只总requested。 |
| Actor/Coach | [compiler.py L614–621](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/compiler.py#L614-L621)；[controller.py L1350–1364](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/controller.py#L1350-L1364) | worker接受compile，或compile/coach；无独立VLM actor路径。coach由memory/program开关触发。 |
| 异步代际 | [compiler.py L716–840](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/compiler.py#L716-L840) | 1 active+1可替换pending，source request ID/epoch/scene/TTL检查。过期回复可以保留统计但清除plan/policy。close不保证主动终止所有后端，只停止准入、丢pending，join timeout返回alive信息。 |
| 成本/错误保留 | [compiler.py L911–962](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/compiler.py#L911-L962) | 迟到工作计回原episode，最多64episode成本；fatal_contract_errors生命周期计数保留；结果被替换也不退费。单线程旧backend仍可能占住新局工作，不等于污染新局策略。 |
| 策略验收 | [controller.py L1880–1930](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/controller.py#L1880-L1930) | ready/schema_valid/current之后检查queue与program document，才能mount。mount只代表可解释对象已接受；不保证目标、控制、guard全部有结果。 |
| 队列 | [queue_context.py L91–129](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/queue_context.py#L91-L129)；[L162–258](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/queue_context.py#L162-L258) | 必须同scene/document/viewport/owner、时间不回退、剩余尾部完全相符；活跃尾部wait，已消费ready；未知输入拒绝。不能靠按键相同重造owner。无append，skip保留，非skip替换。 |
| 执行/绑定 | [controller.py L2385–2550](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/controller.py#L2385-L2550) | verified_controls和static_targets都无→返回None；PolicyExecutor无动作/skip→None。选规则与更新executor有状态，禁止为了预检再调用一次造成双执行。 |
| shield/仲裁 | [controller.py L2066–2141](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/controller.py#L2066-L2141)；[safety_shield.py L272–398](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/safety_shield.py#L272-L398) | 目标/短脉冲/未来生效帧见证/lease/cooldown全检查；无hero并非禁止所有合法短动作。unknown不应直接改FALSE；应定位具体拒绝。 |
| validate→意图 | [chimera_agent.py L916–941](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/chimera_agent.py#L916-L941)；[controller.py L2606–2666](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/controller.py#L2606-L2666) | 官方validate在record_intent前；accepted exact+selected才记dispatch。该dispatch仍早于官方回执。 |
| 回执/生效 | [action_ledger.py L63–88](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/action_ledger.py#L63-L88)；[control_metrics.py L402–493](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/control_metrics.py#L402-L493) | 源/接收/生效帧严格排序，同工具、参数、decision匹配；skip不夺owner；非skip替换截断；输入丢失unknown；重复receipt不得重复计费/生效。 |
| 归因效果 | [control_metrics.py L209–348](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/control_metrics.py#L209-L348) | 独立ProgressEvent(effect_observed)、精确decision、同代/同document、target后8帧内、confidence≥.5。过窗ACCEPTED_NO_EFFECT只指8帧内未确认；不能当12帧Argon金标，也不能排除延迟效果。 |
| 最终记分 | [run_wave16_g4_ab_suite.py L175–299](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/scripts/run_wave16_g4_ab_suite.py#L175-L299) | 每4帧官方Observation/Action验证，12000帧完整驱动；剔除game_id/title/genre后传agent；score由独立truth best_score及官方normalize，视口/canvas须一致。它是开发评测，不是Kaggle leaderboard。 |

### reset/restart、释放和重复执行判定

**[事实]** new game走 controller.reset_for_new_game：清program、events、coach、tracking、queue、control metrics、worker代际、builder、router、inbox、策略缓存和点击/网格试验。same-game restart保留部分验证控制与网格记忆，但撤销program/option、invalidate worker epoch、discard router pending、清inbox和当前策略。这两条路径语义不同，不能用一个reset用例代替。见 [controller.py L797–939](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/controller.py#L797-L939)。

**[事实]** ProgramRuntime 的 control_tick先处理代际、时间、TTL、release、receipt，再检查画面fresh；即重复图像也处理输入丢失与deadline；已存在真实后继owner时，旧program只retire，不发送迟到release清空新输入。见 [program_runtime.py L535–578](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/program_runtime.py#L535-L578)。这部分已有明确单元回归，不应重写成无条件释放。

**[未知]** 当前归档没有每局官方网关回执全流、所有原始obs、取消后端是否立即回收资源、所有P0→P1排队时间。源码有防旧回复机制不等于所有真实重启都完整验收。保留已有修复，新增真实同进程episode连续切换回归。

## 四、CPU 反例：已实际执行

命令（先按[仓库复现说明](README_AUDIT.md#完全离线复现)准备仓库外临时目录）：

```bash
unshare -Urn python3 -B runtime_counterexamples.py
```

运行产物 `runtime_counterexamples.json` 记录只有lo、无外部route。实际执行真实router、contracts、progress模块；availability函数与数据类由固定源码AST原样提取，避免加载可选模型/游戏依赖。属于单元层反例，非端到端游戏复跑。

| 用例 | 实际结果 | 能证实/不能证实 |
|---|---|---|
| installed且所有绑定目标缺失 | available=false；当前has_valid_macro=true→REUSE；只改该布尔→REQUEST_COMPILE | 能证明存在逻辑分歧；不能宣称历史s23实际就是绑定缺失 |
| 绑定已解析、尚未record_action | roles_resolved=true；executable=false | 证明事后dispatch标记不能直接充当前路由门 |
| pointer、hazard UNKNOWN、gameplay确认 | 845956 REACTIVE；9aa REQUEST_COMPILE | 新head已修的行为，不应再次当待实施 |
| keyboard、hazard UNKNOWN | 两版REACTIVE | 只支持此合成状态仍不咨询；是否历史低分同态需原帧验证 |
| hazard TRUE | 两版REACTIVE | 未放松高危本地反应规则 |
| 默认normal预算，已花3.15、预测1.58 | budget_exhausted | 证明4.5秒普通预算约束；不是GPU实测成本复现 |

### 重要修复陷阱

`_policy_executable_stamp=None` 在每个 tick 的1127行重置，`record_action` 的2632/2644/2666行才设置。因此把 `active_vlm_policy_mount().available` 直接传router会在路由阶段近乎恒false。必须把**事前绑定就绪**和**事后实际派发**分开。也不能二次调用有状态的 `PolicyExecutor.step()` 来探测就绪，否则可能推进程序状态、consume一次性动作或造成重复。

## 五、最可能断点的最小复现/反证/测试矩阵

| 候选断点 | 触发条件与最小复现 | 什么结果能推翻它 | 建议测试/验收 |
|---|---|---|---|
| 未发请求：bootstrap/phase/UUBR闭环 | fresh gameplay、无hero、hazard UNKNOWN，旧pointer或键盘路径；无boot确认时may_act也false | 完整fate trace显示预算耗尽或worker busy才是主要因；新head已pointer consult成功 | `test_pointer_unknown_hazard_can_consult`、keyboard平稳板面有界咨询；分别固定seed前缀原帧 |
| 已安装但未派发：mount当reuse | 合成缺失绑定如上；真实s23两次接受无dispatch | 原始frame表明bindings可解析且PolicyExecutor有候选，真正挡在lease/shield/can_control | 记录 `present/bindings_ready/may_act/proposal/guard/selected/validated/receipt/effect`；一个变量消融，不能取消shield |
| 接受后等待吞掉episode | 卷帙只保留总数，缺每帧fate；一个新policy40帧无dispatch且队列空 | 等待是在有receipt的既有长队列尾部或真实动画完成；不能视作stall | watchdog先纯诊断：超过40帧且fresh、无活动tail、无worker时标`mounted_no_dispatch`；同policy只计一次；过期、换scene、reset清除 |
| 预算不足 | normal4.5s、last-cost预测过门 | 同accounting的32/180仍零proposal或零task effect | 固定backend_reported和其余flags，仅改预算；归档served counters和wall；效果链完整后再比较得分 |
| scene变更令回复过期 | 请求后bootstrap状态/death/scene_cut改变 | 同实际scene而只有弱动画噪声导致scene_epoch变化可复现；否则过期处理是正确 | 源frame/scene/document+`scene_change_reason`；延迟0.5/1.5/3/6s；旧结果不得执行，债务留原episode |
| 输入覆盖/迟到release | 新owner执行后旧program释放；或者相同keys掩盖owner变更 | 当前已有CPU用例证明只retire且不release；需真实receipt重放复核 | 使用现有 `test_matched_new_owner_retires_without_erasing_successor_even_for_same_keys` 等，加入连续episode |
| 8帧审计误杀延迟效果 | 接受target=t，真实效果t+12 | 12帧counterfactual显示同no-op或不重复，就不能认positive | 保留原8帧字段兼容，另加effect_horizon_frames/UNKNOWN与12帧离线金标；校准通过前不参与控制 |
| 派发很多仍不进分 | 45局 s29/s30 三臂共6行dispatch>0、normalized=0 | 同源counterfactual发现动作有目标推进但score归一公式/计分时钟有误 | 先核任务状态/计分读取时点，再区分错误目标、无效输入、只移动未完成；禁止用像素变化判任务完成 |
| 错误落盘丢失 | 官方Agent catch后safe-stop，或late/error只在worker lifetime计数 | 原统一entry已fail_fast并导出fatal计数，可证明已覆盖 | 主验收一律官方entry+GGC_EVAL_FAIL_FAST=1；输出worker完整计数/错误原因与原始envelope；累计错误不随reset抹掉 |

## 六、五类检查点：本子审查核到的真实范围

两份 r20 trace节录原文只有grid=4..32，解析器将grid直接写成frame，单位仍需正式契约确认。[trace1](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/trace-pr17-final-1-excerpt.txt#L1-L8)、[trace2](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/trace-pr17-final-2-excerpt.txt#L1-L8)：原grid=4/8 wait_fresh_ocr、grid=12点击、grid=28已BOOT false false。`checkpoint-coverage.json`把grid4解析为frame4并记observed_bootstrap_wait、且matched replay=0；有开局等待这一有限表述成立，不能由此直接换算秒数。**持续gate stall尚未实证**：一个开局等待不等于停滞，必须定义持续阈值、期望输入或可执行候选已存在。

另四类必须有首效果帧、连续动作episode/receipt/effect、controller ownership交接、prime动作及后继失败证据；不能由两个短trace、单个像素差分窗或孤立accepted receipt推出来。frame16的独立CPU点击probe不属于这两个原grid4锚点。原前缀/快照未对齐时标待跑，不补充泛化成功叙述。

## 七、两个可拆分补丁草案

草案仅写入 `runtime_patch_drafts/`，没有应用到生产文件。均基于9aa固定SHA。

### P0：先保存已有诊断（01-preserve-runtime-diagnostics.diff）

目标：`scripts/run_wave16_g4_ab_suite.py::_runtime_telemetry` 将当前compiler已维护、却未带进三局row的 `router_rejections/cost_by_kind/effective_budget/features/policy_availability/program/queue/fatal_contract_errors/lease/shield` 输出为新增 `runtime_diagnostics`。不改变动作、提示词、模型请求或输入队列。验收：旧row消费脚本兼容缺字段；新诊断字段不能填伪造零；audit off/on同一固定输入前缀动作完全一致；输出仍合法JSON且大小有限。

后续同一诊断提交应加逐帧有界fate环（256条，上游可流式写全）：episode/scene/document、source_frame、frame_id、elapsed_s、bootstrap状态、orchestrator allow、route reason、worker state、policy id、绑定状态、proposal kind、guard reject、selected decision、receipt target、effect status。`mounted_no_dispatch` watchdog只写诊断：40帧、当前source fresh、无已提交活跃tail、同policy只告警一次；任何reset/换代清除。这个watchdog不需要GPU就能用合成时间验证。

### P1：只对未解析绑定允许重新咨询（02-opt-in-unresolved-binding-requery.diff）

新增 `GGC_BINDING_REQUERY=0` 默认关闭。开启时把“有policy”和“binding-ready policy”分开：router的has_valid_macro以及wants_compile的第二道门同时使用后者；原policy保留可执行机会，所有freshness/预算/60帧cooldown/inflight/queue/TTL/guard/validate继续有效。 helper复用现有availability的binding规则，未改成更强或更弱的动作许可。

该草案针对“全部绑定未解析”的最小假设；它不会解决无绑定policy但没有控制见证、orchestrator phase禁用、动画/输入未知、错误目标或大量动作零任务推进。开启可能消耗更多咨询费用，故须单变量测试。现有binding检查是 `any`，并非“所用规则要求的所有角色都解析”；要改all/required-roles属于第二个独立假设，避免混进此补丁。

必须新增CPU验收：flag0行为及提示字节一致；flag1未解析roles、预算够、fresh→可offer；已解析roles继续reuse；HIGH hazard仍不咨询；已存在pending只offer一次；expired/source换代不继承；旧队列尾部不重放；requery后台不清旧owner；5s后跨episode旧reply不dispatch且原episode成本保留。

**回滚**：任一同seed高分局有可重复下降、重复receipt/动作、旧代派发、未授权owner release、query预算超限、fate日志改变动作→立即新flag置0；原版本和原始日志保留。

## 八、下一轮实验优先级与停止条件

1. **诊断（CPU，1天）**：提交P0导出，重放已有公开开发trace及人工fault矩阵；完整走通“请求前门→结果→执行前门→回执→效果→任务状态”，输出精确SHA、预算、帧/clock和每个首断点。任何fatal/unknown字段不能被填0。
2. **归因修复（CPU，1–2天）**：各用同一输入前缀证明pointer gate、新head静态handoff、binding-requery、迟到release。先跑本报告6反例，再跑当前head新增用例，保持每提交一个变量。初始3局中每条链的fate分母要完整，不能只核总分。
3. **回归（CPU，1天）**：当前head完整对应的原432项+新增单元/真实官方协议入口；真实缺依赖或游戏材料的项目保留skip/blocked。验收发布候选不能把缺8项计为通过。若官方入口runtime发生fallback或任何step_fault，停止。
4. **600秒配对（待GPU授权，3–5天）**：冻结同模型、同accounting、同游戏源码哈希、视口、seed、真实12,000帧及episode600s；先执行链修复一变量；明确混合来源分层。保留s21等高分保护组与低分破零组，最低两seed并按game聚类，不靠一组三局均值宣称显著。protected normalized单局下降>0.02且重复出现即回滚；低分必须可重复score>0并有可归因任务状态，不能只增加dispatch。
5. **发布（待授权）**：所有前置门完整、frozen candidate官方下载入口与32局生命周期过关、600秒开发配对合格后才准备独立正式计分候选。正式Kaggle分与600秒开发报告分开。今日仅凭本批证据不具备宣称>0.400或直接正式记分的验收条件。

额外边界：本审查没有把45局的同名游戏与三局合并，因为源码SHA不同；没有复跑封存集；没有以模型辅助视觉标注冒充独立人类标签；没有把score改善推出所有子机制有效。

本轮直接CPU主来源：[6个合成反例](./runtime_counterexamples.json)；[离线复现凭证](./package-validation.json)。这些文件证明单元级路径，不代表真实游戏或当前head完整回归。
