# R21 生命周期、并发与扁平结构：不变量及反例

本文件与 `CAUSAL_INVARIANTS.md`、`contracts-proof.md` 配套。结论只覆盖给出的源代码和显式前提；最终测试数量、候选 SHA、计时判断以 `final-regressions/` 与最终计时目录中的原始 JSON 为准。它不把有限随机测试称为对任意未知游戏的普适正确性证明。

## 一、共有的所有权模型

一次游戏拥有一个 `CoachConvo`、一个 evidence epoch、一份开放尾登记以及当前输入的 run/next entry。模型请求得到该游戏 conversation 的对象引用及一次独立消息快照；SDK 输入由生效回执与半开帧区间绑定。换局、明确的 controller handoff 和外部 StartStep 各自只有一个所有权清理入口。

本轮的并发模型是主线程更新 Agent，单个 BackgroundCoach worker 运行后台模型请求。HTTP 取消不被解释为服务器确认中止；`available()` 只在真实 future 完成或取消成功后释放，不通过伪造 future 完成状态抢占第二个模型请求槽位。

## 二、已知开局菜单返回：消除对后台 Coach 的活性依赖

### 旧版反例

令开局菜单在第 0 帧被记住；游戏进入对局，时间超过 `PROBE_OPEN_S=15s`，Coach 的最后文本仍为 `SCREEN: playing`。之后死亡返回完全相同菜单。旧 `_needs_menu_scene` 因时间和 Coach 文本同时不满足而一直返回 False；其后又显式清 `on_menu`。即使开局已被可靠记住，StartStep 仍没有观察该菜单的机会。

### 修复与条件证明

初版先采用 `_small` 平均差不超过 .025 的 sentinel，随后独立复核找到反例：按钮完全相同、背景从 RGB 5 改为 50 时，完整 `Scene.ink_match` 为 1.0，小图平均差却达到 .16639，从而漏检。反例保存在 `MENU_BACKGROUND_RETURN_COUNTEREXAMPLE.json`。最终实现弃用这一近似前提。

开局确认为 `opening` 时，缓存它的 `ink()` 索引集合及这些索引的三个 3-bit RGB 桶。每个后续观察用已解码 RGB 做与 Scene 完全相同的 `NEAREST` 96×60 采样，只比较那些索引；匹配数量除以 ink 数量，直接使用同一个 `MENU_MATCH` 阈值。该便宜检查只授权完整布局处理，不授权发送动作。

令开局 ink 集合为 I，当前桶数组为 Q，开局桶为 Q0。sentinel 与 `Scene.ink_match(opening)` 都计算 `|{i∈I: Q[i]=Q0[i]}| / |I|`，使用同一确定性采样、量化及阈值。因此任何会被当前完整 Scene 判为该 opening 的画面，都不会被 sentinel 漏掉；该结论允许任意非 ink 背景变化。普通对局不满足该布局条件时仍跳过 Scene。

识别菜单后，如果 controller 仍在运行，有 ledger 的路径先设置 handoff；QwenAgent 的 commitment / pending 保护先结算，随后释放 controller，最后才允许 StartStep。没有 ledger 时停止 controller，但仍由统一 commitment 守卫保护 SDK 报告的剩余有限程序。有限程序不结束，不能为了恢复菜单而抢占它。

这不是“所有死亡菜单都能识别”的证明。未曾见过的菜单、ink 已变到不满足既有 Scene 判据、菜单没有满足原始 ink 条件或 SDK 永远报告未结束的程序，均不在已知 opening 的活性定理内。所用图像和状态都是通用画面证据，不引入游戏 ID、标题或类型路由。

### 实际验证

`tests/test_r21_architecture.py::menus` 生成 240 个不同几何菜单，验证旧版的跳过反例、新版普通对局跳过、返回后识别、最后一帧保护及有限个后续决策内发出 StartStep；同批序列另覆盖背景替换和 ink 匹配阈值上下边界，直接以完整 Scene 为 oracle。`tests/test_r21_causality.py` 另有真实 active-controller / handoff / 有限前缀 / StartStep 序列，不能只用 `ctl=None` 的简化情形代替。

## 三、44K 截断与旧 Coach 完成：消息隔离

### 消息不变量

1. `CoachConvo.snapshot()` 在短 `RLock` 内深拷贝消息列表和嵌套容器。
2. `_converse` 的 request body 只引用该快照；HTTP、解码回复和 fallback 均不持 conversation 锁。
3. `_convo_trim` 在同一锁下替换保留的消息对，绝不修改 worker 的快照。
4. `_ctl_reset_convo` 先关闭旧对象，再给 Agent 安装新对象。
5. `add` 与 `close` 在同一锁内检查/改变 `_closed`。关闭后到来的 `add` 返回 False，不追加、不增加 turns、不改 tokens。

### 线性化证明

若 `add` 先拿到锁，它只能向旧对象追加；随后 `close` 关闭旧对象，而 Agent 安装的新对象仍为空。若 `close` 先拿到锁，迟到的 `add` 在检查 `_closed` 时拒绝。两种顺序都无法把旧局回复放进新局对象。

对于 trim 与 add，同一锁使两者存在确定先后次序。当前请求已取出的深拷贝与这两种顺序无共享可变容器，因此 trim 不会篡改正在发送的请求。测试覆盖先快照、后 trim、再追加：保留三对消息后增加一对，既不重复也不丢失新回复。

`BACKGROUND_COACH.available()` 仍由 `current is None or current.done()` 决定。这里没有“换局就假装后台空闲”的行为；旧请求必须真的退出。本轮消除了已发现的本地锁等待与取消漏接路径，但不能保证任意不可中断第三方调用或远端服务器在固定毫秒数内响应。

### 240 × 3 个并发序列

测试用真实 BackgroundCoach executor，假 HTTP 函数在响应前由 Event 屏障停住。主线程分别执行 `_new_game`、`_ctl_handoff_coach`、44K trim，然后释放 worker。检查独立 request body、关闭后零追加、新对象零污染及 future 退出后槽位释放。假 HTTP 不进行网络访问。

## 四、独立快照引入的格式兼容回归及修复

独立复核找到本轮初版的新反例：服务器用 HTTP 400/422 拒绝 `reasoning_content` 时，初版只把当次快照转成 `<think>…</think>` 文本，并将全局 `CONVO_THINK_IN_CONTENT=True`。旧 storage 消息仍保留 reasoning 字段。下一轮再次发送这些旧字段，却因为全局标记已为 True 不再走回退分支，导致持续 400。

现在 `snapshot(for_wire=True)` 每次根据当前 wire 格式规范化深拷贝。storage 不必被后台修改。第一次 400 后的本地回退仍有效，后续每次快照都会转换所有历史消息；新追加消息本身也遵循当前格式。于是 wire 中不会因旧 storage 格式残留而再次发送被拒字段。

`CONVO_SNAPSHOT_FALLBACK_COUNTEREXAMPLE.json` 保存初版的两次请求反例；新增属性每组随机生成多轮历史及后续对话，验证初次回退之后的多轮请求全部符合 wire 格式，同时原 storage 和已发请求不被别的线程改写。

## 五、取消 HTTP 读取：双边覆盖及唯一关闭者

### 旧关闭方式的问题

前台调用 `HTTPResponse.close()` 可能等待后台 `BufferedReader.read()` 持有的内部锁。把关闭放在“取消”函数中，不能证明取消本身不阻塞决策线程。

现在前台只设置 cancelled Event，并对自己拥有的 socket 调用 `shutdown(SHUT_RDWR)`，唤醒读取；实际 `response.close()` 与 `conn.close()` 留给 worker 的 `finally`。所有权锁仅用于取出当前对象引用，不包住网络操作或 buffered close。

### 响应登记窄窗的反例

`Connection: close` 的 `getresponse()` 可以把 `conn.sock` 清空并把 socket 转移给 response。在 `self.response=response` 登记前发生取消，初版既看不到 connection socket，也看不到 response socket。之后它仍 yield，进入 body read。`TRANSPORT_REGISTRATION_CANCEL_COUNTEREXAMPLE.json` 保留该确定性反例。

### 修复的完备分情况

在登记 `self.response` 后、yield 前新增一次 `cancelled.is_set()` 检查。

- 取消在线程登记前获胜：Event 已置位，登记后的检查抛出异常，worker 在 finally 关闭 response，不进入 body read。
- 取消发生在登记后、检查前：检查捕获它；取消也已能取得 response 的 socket。
- 检查已经返回 False 后才取消：response 已公开，取消能 shutdown 该 socket，随后的 read 不会留在未被触及的 socket 上。
- 取消发生在 body read 中：同一 shutdown 唤醒读取，worker finally 关闭资源。

这覆盖的是本实现可见的 socket 所有权交接。取消可能不能中断尚未产生 socket 的 DNS/连接系统调用；其有限 timeout 和生产网络依赖属于独立部署边界，不能伪称这里已经测过远端服务器中止。

原有 240 个已登记 socket reader 测试之外，新增 240 个四类屏障时序，检查 read 是否被正确阻止/唤醒、槽位是否清空，以及 close 仅由 worker 调用。

## 六、StartStep 与开关组合的所有权保护

完整证明和具体 SDK 回执反例见 `CAUSAL_INVARIANTS.md` 第 7、8 节及 `STARTSTEP_COUNTEREXAMPLES.json`。

要点是外层菜单、模型未就绪分支和 `_send` 必须对同一个“有限前缀尚未结束”事实达成一致。只在 `RTC_PREFETCH=1` 时保护不足以支持独立开启 `RTC_OPEN_HOLD_FIX`；只在有 ledger 时保护也不足。已给这三个真实入口增加对应守卫，相关功能全部关闭时维持原基线行为。

外部 StartStep 发出之后清理原 `_rtc_program`、ledger pending、旧 `_be_obs`、run/next entry 与 commit 期限。之后的外部 SDK 输入不能借用上一轮开放尾登记获得提早替换许可。

## 七、Cell 13 扁平结构与行数口径

构建器在冻结时把旧 overlays 收敛进 `QwenAgent` 和 `CtlState` 的直接方法。产物不保留 `_be_old_*` / `_be_r4_old_*`、运行时类属性覆写或通过 `globals()` 字符串探测是否挂载功能。开放尾、Borrowed Eyes 和 R4 的门位于同一个拥有方法中；它们不通过“旧方法”引用再调用上一层 wrapper。

`_be_send` 和 `_be_plan` 是冻结验收所需的对象恒等别名，直接指向拥有方法；没有新调用栈层。BE 接口和 R4 的两个 cycle 接口在类定义体中受布尔开关控制。

行数统计刻意不把移入类的发送、观测、计划正文算作删除。`test_r21_architecture::structure` 给出逐行类别和源码：旧侧只统计保存旧方法/转发/运行时挂载/字符串探测及外部不可达的三个废弃 helper；新侧反而计入所有 BE/R4 feature guard、三个绑定、接口别名和四个验收别名。当前重构将该口径从 58 行降至 29 行，达到 50%；最终数字以最终 SHA 的报告为准。

Cell 13 总行数因为本轮增加空间证书、精确计算和边界防护而上升，不声称整个 Cell 被减半。结构测试同时证明三个核心拥有方法各只有一个定义、零旧转发引用和零运行时类属性写入。

## 八、六个环境变量的范围

| 开关 | 关闭时的运行时语义 |
| --- | --- |
| `GGA_RTC_PREFETCH` | 不创建 RTCActor；不提交预取；独立开放尾保护仍由其自己的开关控制 |
| `GGA_RTC_OPEN_HOLD_FIX` | `committed_left_s` 返回 SDK 完整剩余时长，不授予开放尾例外 |
| `GGA_BORROWED_EYES_CTL` | 不创建 EvidenceLedger、不挂载 BE 状态接口，不执行 BE send/plan/observe 分支 |
| `GGA_EYES_R4` | 不挂载两个 cycle 接口、不重置/绑定 R4 状态；只有 BE 同时开启才可能有效 |
| `GGA_DEFEAT_MODAL_HANDOFF` | 基点只有配置声明，没有该功能的运行时路径；本轮保留该事实，不把布尔绑定测试说成已实现死亡模态识别 |
| `GGA_CONTROLLER_AUDIT` | audit 立即返回，不创建事件容器或写 sink |

Cell 6 与导出 agent 的默认配置改为 `setdefault`，显式关闭值不再被覆盖。冻结发行验收 Cell 20 仍要求它自己的固定环境：用于调试的 off 模式可以运行，但不能被当成符合本次冻结 release 身份的配置。

测试遍历全部 64 种六开关组合；有限程序/StartStep 另外逐一运行八种相关组合，避免只检查“变量存在”却漏掉真实下发路径。

## 九、测试与证明不能互相替代

有限帧保护用区间不等式和回执绑定证明；已知菜单用 opening ink 位置的颜色桶匹配与完整 Scene 谓词等价证明；并发用锁和取消 Event 的先后分类证明；pair 用单调有限预算证明；局部时钟只在显式空间/外生条件下证明。随机化与对抗测试负责持续检查实现是否满足这些前提，并保存我们实际找到的反例。

`python -O` 的运行通过 `checked_test_runner.py` 把测试脚本和 runtime_loader fixture 以 compile(optimize=0) 编译，保留两者全部 assert；候选代码仍按解释器的真实 -O 模式编译，普通导入仍使用该优化模式。对测试体与 fixture 断言均运行必抛出的 sentinel，并校验候选确实处于优化模式，不能以删除断言制造全绿。新增属性本身使用显式异常检查，优化模式从 sys.flags.optimize 记录。
