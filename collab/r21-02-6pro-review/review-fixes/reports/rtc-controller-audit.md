# RTC / Compiler / Controller 独立审查分报告

本分报告只覆盖最低行为矩阵的 1–3、13–14 和关联的编译器、AST、实际调用路径；动作账本/校准/pair/shop 另有独立分报告。19 组回归不是“预注册 14 项全部通过”的替代称号。正式候选、总裁决和完整门槛以主报告为准。

## 冻结对象与范围

- 原候选 SHA256：`f0f8910f932a4d76b4bd7097a165f47ba4ee9975ef031a3d34cae12dd37a7493`。
- 最终独立构建候选 SHA256：`a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea`。最终结果为 `inspection/final/rtc-final.json`；同脚本原候选对照为 `inspection/rtc/baseline-final-entry.json`。原 `inspection/final/rtc.json` 保留，不覆盖。
- 最终同一回归脚本 SHA256：`3a76d9067878ed44d17e0ca711e62145bd4620242839f02623837219c1ef0da6`；loader SHA256：`58930fc7e67020d5e4ed89c70e5dbcb663bad8375bd24b3ea49422d6cb285e9a`。
- 先前临时组合 SHA256 `5d75619f423cda2cb0f592ba5ca070987db447bbfb6bbdb91b39cb7f106be47b` 及旧测试脚本 SHA256 `74b2888d83331bf8d0aebc39667c2ecfbb81a0cc507f56d529bbfc4e958ce8b4` 的结果留作历史。它们不替代上述最终候选的重跑证据。
- CPU 合成观察执行了真实 Notebook 的 Cell 10、13、15、16、18、19，实现 `Agent.step → QwenAgent._step → _ctl_step → _send` 路径。外部 `gga.protocol.Action`、键合法性及工具 schema 使用明确声明的最小 SDK stub；模型 ready 状态是固定测试输入，真实模型请求禁止。
- 未执行 Cell 6 的安装/环境初始化、Cell 8 的服务启动或 Cell 20 的实机检查。没有读封存帧、游戏源码、GPU、Colab 或凭据。

## 已实际阅读的主要定位（原候选 Cell 13，0-based cell，1-based 行）

| 实现 | 行 | 行为摘要 |
|---|---:|---|
| `ctl_compile` / `Controller` | 732–825 | 原 AST 禁止直接私有属性，但允许任意公共方法；`str.format` 的格式字符串可绕过 AST 属性检查。运行失败原先包含异常消息值。 |
| `parse_program` | 983–1054 | 原 `clicks` 接纳 21–40，并把非法数量夹紧；click 越界夹到边缘。 |
| `Compiler` | 1120–1247 | sequence 总时长减请求的 open_ms，未使用实际截短后的尾长；compile 重用实例时不重置上次 committed_ms。 |
| `QwenAgent._step` | 1461–1641 | RTC 与账本都用 raw `program_left_s` 阻挡，开放 hold 的尾巴也保护；Coach 调度先于 handoff。 |
| `QwenAgent._send` | 1643–1657 | 每次创建 Compiler，意味着 compiler 连续重用残留是类契约问题，当前此调用者并不重用该对象；修复报告不把它夸大为所有动作现场必发。 |
| `_plan_request` / `_ctl_advice` | 1758–1799 / 1926–1959 | 没有两次 CODE_NONE 的实际请求升级，也无独立 ControllerAudit JSONL。 |
| `_ctl_step` | 1872–1912 | 对所有相同 text 应用 1 秒重发节流，已完成的离散动作也被吞。 |
| `_be_release` | 2425–2448 | 只 Future.cancel，无运行中 HTTP token 取消；本格刚启动的 Coach Future 也被清空。 |

Cell 10 完整读了 `FlashNextBackend.generate/_converse`、`Background` 相关传输、`RTCTransport`、`RTCActor.observe/poll`、`rtc_program` 和 `rtc_request`。Cell 19 完整读了 `Agent._new_game/step` 与 Cell 15/16/18 所有本地依赖。外置 `beta-r2-r3/inputs` 与 `6pro-c45f58fa/commit1,commit2` 是来源/历史机制文件，不等同于本轮候选运行时已经调用它们。

## 修复及证据

1. 编译器在每次 compile 开始清零 `committed_ms/open_tail_ms`；open tail 只记录实际发出的那一个末尾 hold 的时长。反例是工具把每步最大时长限制为 100 ms，`hold Right 400; hold Left` 的有效有限前缀必须为 100 ms，原实现算成 0。
2. 新 `committed_left_s` 只在 received/effective frame、工具、crop/epoch 与实际剩余 program 状态匹配后绑定开放尾。首次绑定要求完整发出的状态序列，使用实际 `tail_start_frame` 算有限前缀。被 SDK 裁短的尾、同键前后段合并、尾边界冲突都不能偷减真实有限时长。合并不能区分时保守保护 raw commitment。
3. RTC prompt 的 committed prefix、observe/poll、主 step、账本与 send 使用同一有限承诺视图。真实 `Agent.step` 回归证明：raw 仍有 1.6 秒开放 hold 时，下一 200 ms 格允许两次连续换向；ready Actor suffix 在有限 400 ms 前缀未结束时仍排队，到开放尾边界才应用。
4. 仅单个无时限 hold 节流；tap/click/clicks/drag/timed hold 在 SDK 宣告完成后可连续发出。`c.last` 只在实际非 skip 发送后更新。
5. handoff 绑定 Future 的 issued_frame、episode 与 controller_generation。已请求 handoff 的格不会先新建 Coach；属于前一帧旧控制器上下文、跨局或过龄的本 agent 请求可以取消。当前格新请求保留 transport 和 single-flight 槽，旧上下文结果标记丢弃，避免回挂旧控制器。Actor 的独立请求不被 handoff 取消。新局仍清除证据、缓存与 controller 状态。
6. `clicks` 的合法边界为整数 1–20；21、0、负数、小数、非数字、越界坐标/多余参数有执行反例。不会通过把 21 偷改成 20 来判作合法输入。
7. AST 增加受控调用名单；禁止 `str.format/format_map`、间接 callable 表达式、pow/指数以及吞预算异常路径；保留正常 `s.mem.get`、列表 sort、指定 math 函数与 host cycle。独立负例读取的是 `CTL_SRC_MAX=3000` 非敏感哨兵，未读取实际凭据。
8. 新 CODE_NONE 计数在非菜单、无可信进度时累计；两次后 `STALL ESCALATION` 出现在真实 `_plan_request` 文本。菜单、挂载、新局、可信分数增长有清零断言。默认没有可信 reader，分数为 None；模型 SCORE 字符串不被当作可信增长。
9. ControllerAudit 的实际 JSONL 读回区分 not_generated、none、compile_failed、mounted、runtime_failed。只保存事件、时间/帧/epoch、源码哈希和异常类别。测试以合成异常哨兵确认其原值与原 CODE 不进入审计文件。

本轮还独立推翻过两个中间补丁：最初直接 `raw-tail_s` 在 SDK 裁短开放尾时误截有限动作；最初 handoff 无判据取消当前 Future 会误取消本格新 Coach。失败原证据保留在 `inspection/rtc/combined-before-tail-check.json` 与 `combined-before-coach-check.json`，修后分别加入正式回归。没有把已修补的新候选结果签到这些旧 SHA 上。

## 同一脚本的前后结果

| 独立回归 | 原候选 | 最终独立候选 | 最低矩阵 |
|---|---|---|---|
| `compiler_state_reset` | FAIL | PASS | 2 |
| `compiler_actual_emitted_tail` | FAIL | PASS | 2 |
| `open_hold_next_200ms_and_two_turns` | FAIL | PASS | 1 |
| `unknown_owner_keeps_commit` | PASS | PASS | 2 |
| `finite_program_and_handoff_protected` | PASS | PASS | 2 |
| `repeat_discrete_delivered` | FAIL | PASS | 3 |
| `shortened_merged_conflicting_open_tail` | PASS | PASS | 2 |
| `same_open_hold_throttled` | PASS | PASS | 3 |
| `handoff_cancels_owned_coach_only` | FAIL | PASS | 13 |
| `handoff_does_not_schedule_new_coach` | FAIL | PASS | 13 |
| `handoff_keeps_same_grid_coach` | FAIL | PASS | 13 |
| `actor_ready_reply_waits_for_timed_prefix` | FAIL | PASS | 2 |
| `new_game_clears_state` | PASS | PASS | 13 |
| `clicks_20_21_and_invalid` | FAIL | PASS | 10 |
| `ast_format_private_read_rejected` | FAIL | PASS | AST附加 |
| `ast_normal_controller_mounts` | PASS | PASS | AST附加 |
| `two_code_none_actual_coach_request` | FAIL | PASS | 14 |
| `trusted_progress_and_new_game_clear` | FAIL | PASS | 14 |
| `audit_four_states_no_sensitive_values` | FAIL | PASS | 14 |

最终同脚本对照：原候选 6/19 PASS、13/19 FAIL；最终独立候选 19/19 PASS。数量是测试组数，不是独立漏洞数，也不构成 14 项完整正式门放行。

### 连续离散动作补充复核

独立矩阵复核发现旧 `repeat_discrete` 忽略了 frame 404 的返回。最终脚本对五种动作的每一个网格都作断言，并检查两次完成后的重复工具与完整 payload 相同，不只检查 `tool != skip`。

旧夹具把 frame 400 发出的动作声明为在 frame 404 生效，却同时令它在 frame 404 已无剩余时长。这不能表示正时长动作已执行完。冻结的真实历史 `beta-r2-r3/inputs/rtc.trace.json` 给出可核查例子：frame 48 发出的 `press_key` 在 frame 52 生效，按键段为 52–54，frame 52 的 `program_left_s=0.1`，frame 56 才首次观察到完成。最终补测因此显式保护生效格，并在完成后的第一个网格重复。

| 合成连续程序 | 第一生效格保护 | 第一次完成后重复 | 第二次完成后重复 | 时间口径 |
|---|---|---:|---:|---|
| `tap ArrowUp` | 404，剩余 0.1 s | 408 | 416 | 按键 2 帧，与历史 trace 的该工具行为一致 |
| `click 500 500` | 404，剩余 0.1 s | 408 | 416 | 明确声明的 native SDK stub 2 帧程序 |
| `clicks 500 500 2` | 404 剩余 0.25 s；408 仍余 0.05 s | 412 | 424 | 5 个正持续段，每段按合成 SDK 的 1 帧向上取整 |
| `hold ArrowRight 100` | 404，剩余 0.1 s | 408 | 416 | 编译后的 100 ms 有限 hold |
| `drag 100 100 500 500` | 404 剩余 0.4 s；408 仍余 0.2 s | 412 | 424 | 明确声明的 native SDK stub 8 帧程序 |

第二周期的所有执行中网格也断言 `skip`，完成网格则断言原命令的完整动作。没有把保护有限程序的正常等待当成 `CTL_RESEND_S` 缺陷，也没有宣称每一种离散工具都能在每 200 ms 格无条件重发。native click/drag 时长及合成序列取整是夹具输入，尚未取得官方 SDK 源码来证明它们是正式环境默认值。

该项提供完整 20 FPS 合成帧，在小于场景重置阈值的一小块区域持续变化，避免另一个合格的“两次静态未知后校准”策略插入 wait，因而测试的是离散重发本身；没有关闭校准实现或修改候选。最终候选通过全部网格。原候选在 frame 408、上一 tap 已完成后仍返回 `skip`，同脚本明确复现旧的一秒节流。每一格的剩余时长、有效起止帧及实际 payload 已写入最终 JSON。

复现：

```bash
python review-fixes/tests/rtc_regressions.py --candidate frozen-source/eyes-r4/candidate.ipynb --out inspection/rtc/baseline-final-entry.json
python review-fixes/tests/rtc_regressions.py --candidate review-fixes/eyes-r4-fix/entry.ipynb --out inspection/final/rtc-final.json
```

上述两条已对最终冻结对象执行；脚本自动把候选、测试和 loader 的 SHA 写进 JSON，并在输出旁保存 `*-controller-audit.jsonl`。最终审计 JSONL 为 `inspection/final/rtc-final-controller-audit.jsonl`，SHA256 `a0b3c3eb7c4c16bd7e37ec91c0cc46003f949f8a9516b98e910448f0d7c273d7`；读回与实际五类事件记录完全一致。

## 历史测试与实际局限

- 未改的 c45 `test_evidence.py` 配原 `evidence.py`：17/17 通过，见 `inspection/rtc/legacy-evidence-results.json`。历史测试没有覆盖本次发现的所有入口问题。
- ZIP 缺少 `commit1/rtc_runtime.py`。从原候选 Cell 10 的 RTC 后缀精确提取到临时副本，再用未改 `test_rtc.py`：6/6 通过，包含本地 TCP 取消测试。提取 runtime SHA=`b97be4fc6275fbd986056913d55a49b0203b16a1deda00ce63e93c585de81aea`；这不是 c45 原 runtime 身份证明。
- SDK 原件未取得。项目摘记与历史 trace 表明 receipt 没有必须的 SDK seq；本补丁没有捏造该字段。duration_ms 与 duration_frames 的零持续释放根据工具 schema 选择；原 duration_frames=0 不能凭字段名不同就认定错误。
- AST 加固不是可抢占的 CPU/内存隔离沙箱。许可原生调用、动态规模的集合运算仍可能超过预算；原 `_limited` 行预算无法先于所有 C 内部工作终止。这一残余必须如实保留。
- Cell 20 的实机 guard、真实导出依赖、正式 59 格固定 350 ms runner、68 张冻结准入图、paired-path p95 与 B 实机指标均不由本分报告背书。
