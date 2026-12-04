BLOCK

# R21 独立来源、CPU 门与计时边界复核

本分审计对象是独立构建的新候选 `a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea`；旧基线 `f0f8910f932a4d76b4bd7097a165f47ba4ee9975ef031a3d34cae12dd37a7493` 的复现单独保留。裁决只适用于本文件所列 CPU 证据；它不为真实 SDK、B 路、模型挂载或得分背书。

## 关键结论

原 verifier 输出的 `pass` 不是 R21 放行证明。其行为输出只有 10 个键，使用 CtlState/QwenAgent stub 和手工结果，不完整覆盖必查 14 项。原计时把 r3 局部感知与 r4 helper 分段耗时相加，排除了 256×192 resize、八次 ledger warmup、Scene、真实 ctl_view/Tracker 及实际 Agent.step。更关键的是，`run_verification` 根本不检查返回 p95 是否小于 2ms：保持其他真实检查、将 profile 的两场景 p95 注入 999ms，旧 verifier 仍输出 `pass`。源码与逐项对照见 `legacy_14_coverage.json`，最小反例见 `legacy_gate_threshold_negative.json`。

旧 verifier 已在隔离副本重定位后按原方法跑完，文件字节 SHA 保持 `d252c6374beeab7ebd5e0dfce42f45a807f248e5f37873e572871893587c8198`。共 540 paired measurements，每场景 270（前 10 cold、后 260 warm），seed 7。旧 warm paired p95 small=0.408562ms、worst=1.980263ms；helper-only p95 为 0.084895ms 与 0.117543ms。这些数值不代表完整感知满足门槛。

## 对最终候选的一次补充计时

2026-12-04 15:20:02 UTC 开始，Python 3.12.16、NumPy 2.3.5、Pillow 13.0.0、Linux x86_64，一次运行耗时 61.47 秒。先写 `registration.json` 再执行候选；540 行全部保留，每行包含两个分支的纳秒总计时、阶段边界和观测计数。没有重复选择更好的一次，也没有删除失败样本。注册 SHA 为 `5a95e637b9eb1fe017784c4bc79d6440f128e3c64e95108a0723c0de5a1b2c14`；raw SHA 为 `e51736faeda6b7ee81a0f4118fdcac774b71c7dec61ef0531d04d6d827ec62dd`。

| 原场景/原图像 | 无 cycle 调用 warm p95 | 有 cycle 调用 warm p95 | 2ms 比较 |
|---|---:|---:|---|
| small 320×240 | 17.763157ms | 17.966688ms | 明显大于 |
| worst 1280×720 | 112.054486ms | 111.971694ms | 明显大于 |

扩展后的计时包含实际 Scene/JPEG/_small、crop/ctl_view/CtlTracker、`_be_observe` 中 UI hash/cache/ledger、实际 CtlState 及可选 pair/shop proposal。两分支都使用同一个候选和相同感知工作，仅区别 cycle proposal 调用。主要成本在感知路径：有 cycle 时 small 的 crop/view/tracker 阶段 p95=12.236250ms，worst=59.730047ms；相应 state/cycle 阶段为 0.146627ms、0.239574ms。阶段分位数不能直接相加，也不能将两分支总 p95 之差解释成严格的因果成本。

**这是纠正计时边界的补充 benchmark，不能替代原冻结 gate。** 它复用原图像生成函数、seed 7 与 10+260 顺序，但用真实连续状态、明确的合成协议面。它不运行 Controller.call、_send/SDK 交付、Actor/Coach、官方 59 格或开发 68 帧。正式原门仍为未核验；本边界下的数据也显然不足以支持 <2ms。

原 p95 统计法保持 `sorted(values)[max(0,int(.95*n)-1)]`，260 个 warm 样本的零基索引为 246。完整数据在 `inspection/final/full-perception/`；`integrity.json` 只做事后只读完整性/算术复核，16 项全真，不是一次计时重跑。

## 其余固定门的实际分母

59 格必须是 frame 4..236、间隔 4、terminal=240；350ms Actor 注入、Coach off、seed42。latency 是所有实际调用 `Agent.step` 的 enter→return，不给 missed 填 0；missed 分母固定 59，与主动 skip 或持续动作覆盖独立记账。现存历史 trace 仅有 48 次调用、11 格缺失，重算 p50=100.857800ms、线性插值 p95=160.586795ms，未满足本轮 45/85/3 阈值。但该历史记录没有新候选身份，不能作为新候选失败实测。

精确 59 格复现缺少已准入的官方 SDK、cavebots fixture、harness/lockstep 适配器、浏览器与导出依赖；未换用另一套夹具冒充复现。68 帧原集、独立准入清单和逐帧候选结果均未提供；没有读取任何封存帧，亦未用新合成集代替。门的完整数值与证据范围见 `cpu_gate_contract.json`。

## 独立负例及已修正的证据入口

准入助手原先接受嵌套来源中的 S24、URL 编码 S24、全角Ｓ２４、MATCH-3 来源绕过、ZIP `a/./b` 别名、FIFO member 与字面 glob 文件。独立反例全由新造空文件或元数据组成；修复后 7/7 拒绝，扩展准入/router 单测 39/39。

新 `preflight.py` 只允许独立 registration 绑定候选、runner、test、fixture、工作量和 68 个逐样本来源。补了固定 sample order/冷热划分、严格有限数/非 bool、原 quantile、59 固定帧格、68 原身份与缺证拒绝；synthetic 正例无论解析是否 PASS，release decision 都为 BLOCK。45 项 schema 反例在正常与 `python -O` 下均通过。这里证明的是校验器拒绝错误输入的行为；注册来源可信性、实际证据采集、生产依赖闭包仍需外部核验，不把自报字段当作事实。

## 来源与最小补件

GitHub 发现时 38 个 branch tree 都返回 `truncated:false`；未找到既有 R21 新候选或 AGENTS.md。用户随后授权独立生成，缺少旧主控候选不再成为新对象的唯一阻塞。原始与精简响应分别为 `github_discovery.json` 和 `github_discovery_summary.json`。建议发布基点 c45f58fa 分支仅依据它与所附机制材料的版本对应，最终分支/提交由 root 处理。

官方 `gga/protocol.py` 未找到。已读的 `docs/PROTOCOL_FACTS.md` 是项目内部笔记，不是独立核验的 SDK 源码；历史 trace 可见 receipt 没有 seq，不应凭空要求 SDK 提供它。还需带来源和 hash 的协议源码/运行时闭包、原 59 格完整夹具、原 68 帧准入与逐样本结果、最终生产包 Cell20/offline gate，以及 B 路实际装载环境哈希。

14 项测试的最终源码作用域、Synthetic settlement 与真实 `_send/Ledger` 组件边界逐项列于 `inspection/final/behavior14-mapping.json`；同一最终 SHA 的 RTC 19/19 与 causal 18/18 全部通过。第3项现对所有中间网格断言有限程序保护、完成后完整tool/payload重复；第12项新增整轮 sweep 与six路径分离，且不误罚UNKNOWN。它们仍是有声明夹具边界的源码/组件证据，不能将37个PASS改写成正式完整14/14放行。原草案保留历史。尤其原“142→0”原始 trace、真实 SDK 控制时序以及真实 click/drag EFFECT 全链仍不得写成已证。

全程没有读取或解包封存资产内容，没有模型/GPU/Colab/Kaggle操作；本分审计未写远端。
