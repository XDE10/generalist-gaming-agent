# R20 控制管道参考文献摘记

核对对象为现有工作目录内三份 PDF、SIGame 本地源码
(`c3437bdc84208974a05cfd784e7c3ab0be32cb75`) 和 AutoPILOT 项目站本地源码
(`27c5d935ca20d9241e66fd7a7a62e2896a5c9598`)。本次未运行论文基准。以下分别记录上游接口和 GGA 的迁移假设。

## SIGame 实时队列与修订反馈

- PDF §2.1、图 2。一次推理以当前剩余的已提交队列、视觉与输入历史为上下文。有效回复到达时，将新动作连接到**此刻**的剩余队列之后。已执行动作不重新插入，队列前缀不替换、不重排。每个 200ms 时钟格取一个已可用的队首，回复严格在收到之后的下一格才可用。空队列时等一格，游戏仍运行。
- `src/gpa/realtime/direct_model.py:16–23,39–53,253–289`。单飞，队列长度不超过 lead 才预取，reset pending 时不发。提示词明确基于队列执行结束后的状态继续规划。默认 chunk 为 ceil(latency/200ms)，lead 为 chunk+1。请求传序号、动作、历史已执行输入和视觉上下文。
- `src/gpa/realtime/runtime.py:63–74,154–174,202–240,319–327`。主时钟与单独策略线程分离，策略邮箱保留最新观测。队列及资格是在收到结果后更新。资料没有验证 GGA 350ms 窗口、像素阈值打断或任何 59 格指标。
- `configs/rtc.json` 选 `Qwen3.5-2B-RTC32-RL-STEP229`，tick 200ms、响应释放下限 3000ms。论文也用 Qwen3.8-27B 做大模型 RTC 对照。`configs/single_agent.json:13` 选 Qwen3.8-27B 做代码开发，角色分开。
- PDF §3.1、Appendix A.2 与 `src/gpa/coding/realtime_mcp.py:171–188`。开发会话根据初始 RGB 编辑 `policy/policy.py`，工具冻结策略并从标准初始状态实跑新 60s，开发者读取实际 RGB、动作和耗时、异常，再修订重交。会话延续且额度跨轮累计。上游用执行观测判断失败，不读取游戏源码、DOM、CDP 或私有评估器的成功/得分。
- `src/gpa/coding/submission.py:99–137,198–227`。反馈含版本、结束状态、错误来源、格数、实时时间、视觉调用、待处理动作、漏格、剩余轮数及 token 预算。公开产物保留截图与输入/时间证据，私有成功值不可用。
- GGA 可迁移的反馈结构是：控制器版本与 epoch、执行完毕的程序和实际回执、对齐证据和可见进展、失败原因或异常、允许的 API、可用预算。要求提出一个能由下一轮验证的修订并同时保留历史。该结构是设计建议，不是上游逐字模板。

## PlayScriptBench 结构化状态

- PDF §3.1–3.3、§4.4、Appendix A.6.2–A.6.5。游戏特定的纯 `perceive(frame[, prev_frame])` 从 RGB 输出预声明的类型化位置、障碍、棋盘或 UI 特征。适配器把字典包装成 SimpleNamespace，`GameAPI` 每帧重新实例化，纯 `get_*` getter 的签名、类型和比对策略由 `METHOD_SPECS` 声明。策略拿到签名、规则、动作空间、校准常量和环境调用，终止即返回，不靠 sleep 驱动时钟。
- Oracle 条件提供地面真值视觉和 API 以单测策略。把两层换成模型自产的 probe/API 是全链路条件。Table 2 的 Qwen 3.6 Plus 策略分 0.600 与 0.052 来自这两个不同条件，不可当成当前模型加入通用按钮后会有的收益。
- GGA 的归一化 `ui_buttons`、`unblocked_dirs` 与 2/6/10 冷却和重询门槛属于本项目方案。候选框和方向证据需要显式承载未知，不能把遮挡、渲染抖动或空缺证据计作已证实无效果。

## AutoPILOT 宏与交接

- PDF §3.2–3.3、Appendix B pp.16–17 及 `assets/praxis-controller.py:1–20`。控制器 `run(api)` 读取 `api.observe()` 的最新 RGB、公开时钟/预算/reset epoch，调用同一动作协议的 `api.act(action)`。示例自己从 RGB 定位飞船和危险物，用 0.18s 键盘动作，结束请求交接。
- `run_macro` 依序执行最多 200 个动作，无运行中视觉反馈。默认 reset 中止，continue 在下一次尝试从宏开头重跑。动作以游戏声明的键作白名单，动作级校验及预算同样适用。
- `api.request_handoff(reason)` 唤醒外层模型，控制器可继续。控制器 return 会结束且唤醒，新的控制器替换旧的，外层原语 act 停止现有控制器。reset 通知增加 epoch 而不唤醒。外层每 0.25s 检查唤醒信号，返回工具结果时给新帧。
- GGA 要求在证据充足且连续完成的无效果程序触发时停控制器、释放输入并转交 Coach。其卸载含义强于 AutoPILOT 同名 handoff。提前终止、未接收、跨期输入以及缺少同场景 no-op 对照的程序不应被计为完整 NO_EFFECT。
