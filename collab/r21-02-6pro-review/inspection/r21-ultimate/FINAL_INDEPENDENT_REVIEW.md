# R21 最终独立复核

审查日期：2026-12-05（Asia/Shanghai）。本审查交叉检查冻结源码、原始记录、报告统计和验收边界；没有重新运行 CPU 性能基准，没有修改候选、测试或计时器源码。它不是第三方认证，也不把有限属性测试称为对任意游戏的完备证明。

## 1. 最终裁定

**功能回归为 `PASS_SCOPED`；动态性能硬目标为 `FAIL_SCOPED`；生产证据仍为 `BLOCK`。本轮全部硬目标尚未完成。**

- 修复测试启动器的 `-O` 审计边界后，最终 13 个套件分别在 normal / `-O` 下重新运行，合计 **26/26 套件通过，每种模式 207 个具名检查通过**。
- 正式动态基准包含 **1,080 行、2,160 次配对分支计时、540 个唯一决策 JPEG**。主报告以及 normal / `-O` 独立校验报告均为 `FAIL_SCOPED`，共 **10 个硬门失败**。
- 999 ms 毒化被拒绝；它证明校验器能够拒绝越界数据，不会把候选性能的 FAIL 改为 PASS。
- 官方 SDK / 原始 fixture59、准入 frozen68、历史 142→0 原始轨迹、生产依赖与实际加载身份仍缺失；相应 M1 / M2 / M3 / M5 保持 `BLOCK_UNVERIFIED`。M6 只关闭 CPU 可见证据机制，未关闭真实游戏隐藏状态或得分因果证明。

证据：[最终回归汇总](final-regressions/summary.json)、[正式性能报告](final-performance/report.json)、[缺失证据清单](../../missing-evidence.json)。

## 2. 冻结身份与报告绑定

| 对象 | SHA256 |
| --- | --- |
| `entry.ipynb` | `5dbc53a2cf0b7dd0f8c589f4762ca6c2c50841f1c8166636460bff042d07de64` |
| `agent.py` | `fd09249fd2a55f13b29aa6acfeedcaaeec816d1bf0e252daa9293a25f0883dda` |
| 最终回归 `registration.json` | `c19930b021245c2299dfc1d85bf536112f0962e7ab9c044d4416fdcf75d7d068` |
| `benchmark_r21.py` | `c200639ae9248bd2407f35b47c780bdfff4ce67ddadbdeae633ff1e974ca0093` |
| `r21_performance_gate.py` | `bdd52ed2920d6889c88cfe40ef5fd08292c982a04ac6b66521a29152bf8db594` |

本次重新读取文件并计算 SHA256，确认：

1. 最终回归登记的 **34 个源码 / 候选 / 基线文件**全部匹配；26 份报告及 26 份日志的 **52 个 SHA256**全部匹配汇总；每条子进程命令退出码为 0，报告存在，执行期间源码变更列表为空。报告中存在的候选身份和测试脚本身份也与实际文件一致。
2. 顶层 `test-and-tool-identities.json` 的 **39 个测试 / 工具源码身份**全部匹配。该较宽身份清单与回归执行时冻结的 34 文件清单用途不同。
3. 两次干净构建目录及正式安装目录各 16 个产物，合计 **48 次产物 SHA256 检查**全部匹配；构建记录中的 11 个 builder / patch 源码身份也全部匹配。normal 与 `-O` 构建得到同一 notebook 和 agent。
4. 性能登记中的候选、benchmark、gate、fixture helper、runtime loader 身份与当前字节一致；按 AST 源码范围重新提取 `generated_raw` 函数，其 SHA256 与登记一致。三个正式性能报告绑定同一份登记和原始样本。

证据：[回归登记](final-regressions/registration.json)、[测试工具身份](../../test-and-tool-identities.json)、[干净构建记录](build-reproducibility.json)、[性能登记](final-performance/registration.json)。本文件只审计这些本地产物；远端提交与 blob 回读由发布步骤另行出具凭据。

## 3. `-O` 不得删掉验证条件

历史第一轮启动器仅保留测试脚本断言，普通导入的 `runtime_loader.py` 中两条 fixture 前置断言仍会被 `-O` 删除。该问题已经修复，旧报告完整保存在 `regressions-before-harness-guard-fix/`，最终 26 份报告来自修复后的重新执行。

最终 [checked_test_runner.py](../../review-fixes/checked_test_runner.py) 先将 fixture loader 作为 `runtime_loader` 模块预加载，以 `compile(..., optimize=0)` 编译；测试脚本本体也以 `optimize=0` 编译。它先运行必然抛出 `AssertionError` 的测试断言哨兵，再验证默认 `compile('__debug__', ..., 'eval')` 是否与 `sys.flags.optimize` 一致。loader 加载候选 cell 时不传 `optimize=0`，因此候选代码继续接受实际进程的 `-O` 优化。

另做了不执行候选的独立编译检查：在同一个 primary-runtime `python -O` 中，`sys.flags.optimize == 1`；以 `optimize=0` 编译 fixture loader 后，反汇编仍在 `load_notebook` 与 `new_agent` 各找到一个 `LOAD_ASSERTION_ERROR`；从同样以 `optimize=0` 编译的函数中调用默认 `compile('__debug__', ...)` 得到 **False**。这同时验证 fixture 断言保留与候选默认编译模式的分离。

最终 optimized 命令全部含 `-O`，normal 命令均不含；26 条命令均经过该启动器。新属性测试采用显式 `require` / 异常作为检查，不依赖可被优化删除的 `assert`。最终 `r21_properties` 的 `optimization` 分别为 0 / 1，`r21_causality` 的 `python_optimized` 分别为 false / true。`r21_architecture` 的 `optimized_asserts_disabled:false` 描述测试本体的断言仍然开启，符合该启动策略。

## 4. 属性测试计数与声明范围

以下计数在 normal 和 `-O` 报告中均实际出现；不是将同一随机序列在两种模式的重复运行相加来凑 200。

| 属性族 | 每种模式的确定性执行数量 | 核查结果 |
| --- | --- | --- |
| 有限前缀 / 开放尾 | 240 组程序、2,886 个决策格 | 提前替换有限前缀为 0 |
| SDK 回执扰动 | 240 组，合计 4,560 个回执变体 | 自身身份、完整有限前缀、尾边界和拒绝条件均受检 |
| 离散动作下发 | 240 组，6,720 次真实 Controller 调用 | 离散动作与单步开放 hold 去重分别受检 |
| AST 沙箱 | 240 组，5,040 个恶意程序、2,880 个合法程序 | 恶意样本全部拒绝；合法样本全部编译并执行 |
| 计时校验器 | 240 组；旧 / 新门合计 480 次 p95 污染；另有 240 次单点 999 ms、240 次结构损坏、240 次动态协议损坏 | 全部按预期拒绝；严格等号边界拒绝 |
| 热路径等价 | 6 个属性各 220 组，共 1,320 组 | 13,428,090 个颜色通道零差异；1,760 次 tracker 更新字段、顺序和历史一致 |
| 重采样 / 细线 | 上述热路径中的 220 组 | endpoint 最大误差 0；相同历史帧短路 220 次；FROZEN / BIG_CHANGE / G1 翻转为 0；细线计数 0，G1 全局阈值 134 |
| 共享解码 | 上述热路径中的 220 个观察 | 220 次完整 RGB 解码，共享数组身份一致 |
| 四层因果、pair、shop、StartStep、时钟与 raw / digest 完整性 | 9 个随机属性族各 200 组 | unknown 不增罚；连续 6 次完整 NO_EFFECT 的模型对照；边界输入与空间证书条件受检 |
| 菜单回返 | 240 组 | 240 个基线反例；修复后回返识别、有限前缀保护和 StartStep 均满足测试 |
| Convo 并发 / 44K 截断 | new_game / handoff / trim 各 240 组，共 720 组 | 共享请求污染、退休后提交、工作槽滞留均为 0 |
| socket 所有权、快照重试、注册 / 取消竞争 | 3 个属性族各 240 组 | 关闭责任、唤醒、晚到响应和重试保持受检 |
| 六开关 | 穷举 64 / 64 组合 | 这是完整有限组合穷举，不冒称 200 组随机测试 |

证据：[契约属性](final-regressions/normal/r21_properties.json)、[热路径属性](final-regressions/normal/r21_hotpath.json)、[因果属性](final-regressions/normal/r21_causality.json)、[架构属性](final-regressions/normal/r21_architecture.json)；同目录的 `optimized/` 下有对应原始报告。

600 秒走表反例是额外确定性案例，不计入随机属性族的 200 组分母。pair / shop 的部分测试有意测试 consumer 并注入结算事件；另有实际 producer、mounted observer 和真实 Agent.step 路径测试，但这些均使用明确声明的 CPU fixture 接缝。伪 digest 冲突是人为破坏元数据，不是声称发现 SHA256 密码学碰撞。AST 测试验证静态控制语言子集，不证明操作系统级资源隔离。

Cell 13 的计数也须保留分母：冗余整合胶水从 **58 行降为 29 行，减少 50%**，转发包装函数和运行时类写入均为 0；Cell 13 总行数因加入安全机制从 3,717 增至 4,142。不能把胶水减半写成整个 Cell 13 减半。

## 5. 动态计时协议与算术复算

正式注册要求 `dynamic_inputs:true`，seed 为 21061205，JPEG quality 为 85。worst 每个样本独立生成 1920×1080 满噪声 RGB；small 每个样本修改 32 个固定种子像素。生成 / JPEG 编码发生在计时边界外，模拟已经交付的观察；RGB 解码发生在计时边界内。

从 raw 数据独立核查以下条件，没有发现不一致：

- 两个 mode × 两个 box × 每 case 270 行，共 1,080 行；每行两个独立分支，共 2,160 次。每 case 前 10 个为 cold，后 260 个为 warm；sample ID、frame 及行序符合登记。
- 第一 mode 的 540 个决策 JPEG SHA256 全部唯一；第二 mode 相同 `(box, sample_id)` 的 SHA256 和字节数完全相同；两个分支共享本行输入。跨决策 JPEG 变化是登记数据，不是用同一静态帧缓存冒充动态输入。
- 五阶段为 `scene / decode_motion_small / crop_view_tracker / evidence_ui / state_and_cycles`。每一行每个分支的相邻时间戳差值等于阶段值，阶段和等于总时长，Eyes 值等于最后两阶段之和；`decode_rgb_ns + menu_scene_ns == scene`。
- 开局 mode 实际构造 Scene；对局 mode 跳过 Scene。对局的 `scene` 阶段仍计入共享 RGB 解码和菜单 sentinel，不能把它当作零耗时空阶段。
- 独立排序 raw 数值重新计算全部 **112 组统计、448 个标量字段**（cold / warm、full / Eyes / 五阶段的样本数、中位数、p95、max），全部与正式报告一致。对 warm 的 p95 使用预先登记的 `sorted[int(0.95*n)-1]`，即 260 个样本的零基索引 246。
- 主报告及两个校验报告的 `profiles` 和 `checks` 完全一致；999 ms 毒化报告的 **24 个失败检查数值**也独立复算一致。

完整边界不含 Controller.call 沙箱、Compiler / `_send`、SDK 交付、模型 / Coach 或完整 Agent.step 调度。四个帧记录在每个决策间隔内使用本次 JPEG；真正此前未见的额外历史 JPEG 会需要额外解码，该路径另有诊断。该已声明 fixture 不能证明所有真实历史帧模式的性能上界。

## 6. 硬门失败值必须原样保留

所有下表数值单位为 ms，均为 260 个暖态样本的 p95。Eyes 预算严格 `< 1.5`；完整边界开局预算 `< 35`，对局 small `< 5`、worst `< 25`。

| mode | box | 分支 | Eyes p95 | 完整 p95 | 失败项 |
| --- | --- | --- | ---: | ---: | --- |
| 开局含 Scene | small | 无 cycle 调用 | 0.947639 | 8.374041 | 无 |
| 开局含 Scene | small | 有 cycle 调用 | 1.177919 | 10.702548 | 无 |
| 开局含 Scene | worst | 无 cycle 调用 | 4.122867 | 63.349988 | Eyes、完整 |
| 开局含 Scene | worst | 有 cycle 调用 | 4.860596 | 60.320379 | Eyes、完整 |
| 对局跳过 Scene | small | 无 cycle 调用 | 1.134334 | 6.508357 | 完整 |
| 对局跳过 Scene | small | 有 cycle 调用 | 1.193001 | 6.350965 | 完整 |
| 对局跳过 Scene | worst | 无 cycle 调用 | 3.954297 | 54.826749 | Eyes、完整 |
| 对局跳过 Scene | worst | 有 cycle 调用 | 3.958112 | 54.442753 | Eyes、完整 |

全部原始单样本完整耗时均 `< 200 ms`，这项通过不能代替上述 p95 硬门。worst Eyes 的四项、opening worst 完整的两项、gameplay small 完整的两项、gameplay worst 完整的两项，共十项失败。**现有证据不支持完整热路径 5×–10× 提速的声明。**早期静态 720p 与本轮动态 1080p 协议不同，也不能拿两者的单个 p95 值算等条件加速比。

999 ms 的正式负例把每个 warm 样本的 evidence 阶段替换为 999 ms，并同步维护边界和总时长；全部八个 profile 的 Eyes / full / max 三类门均失败，合计 24 项。属性测试还验证了单个 999 ms 会因为独立的 `< 200 ms` 单样本门失败。

p95 本身不能承诺任意一个 2.01 ms 离群点必败。在 260 个样本、索引 246 的定义下，污染至少 14 个最高样本即可触及该分位；本测试保守注入 **15–260 个**超界样本，使旧 2 ms 门与新 1.5 ms 门都必然失败。另明确保留“只有一个 2.01 ms、其余低值”的合法 p95 对照。这个量词边界避免把正确的分位数实现错误描述成逐样本门。

## 7. 发布边界

本审查没有发现最终登记、冻结源码和 raw 统计之间的字节身份或算术不符。`-O` 的两条 fixture 断言缺口已关闭，并已完整重跑最终套件。其余既有证据局限仍存在：随机测试不是任意输入的完备证明，时钟扣除是有完整窗口、空间隔离和独立中性窗前提的可见 RGB 证书，不能推出隐藏游戏状态或分数因果性。

因此可以发布这组已审计的 CPU 修复和失败证据；不得将其标成“全部四大目标完成”“所有生产验收通过”或“达到 5×–10× 提速”。生产 B / 官方 Cell20 保持未运行，所有缺失生产证据保持 BLOCK，性能保持 FAIL。
