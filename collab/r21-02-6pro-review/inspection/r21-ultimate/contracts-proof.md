# R21 RTC、AST 与计时校验器：证明边界与反例

本文对应 `patches/r21_contracts.py`、`tests/test_r21_properties.py` 与
`r21_performance_gate.py`。生产实现直接替换原函数定义；没有新增运行时猴子补丁。

## 1. 有限前缀的逐帧保护

设观测帧为 `f`，SDK 报告的有效程序终点为 `E = f + round(left * fps)`，
最后一个开放尾的起点为 `T`。只有以下条件同时成立才允许扣除开放尾：

- 有本 Agent 实际发送的 sequence 记录；最后一个已发出的操作确为开放 hold。
- 第一有效回执的 tool、received_frame、effective frame 与发送帧、决策网格一致。
- 回执明确成功，没有 dropped、notice、replaced、error；若给出 payload 或 host_seq，必须匹配。
- crop 和 scene epoch 没有变化。
- 首次绑定时，全部已发出的正时长状态都按原顺序出现，不能经过无法区分有限/开放边界的合并。
- 可见未来状态都是正长度整数区间，按时间连续且不重叠；第一段覆盖当前帧，最后一段严格结束于 `E`。
- 每个有限段的帧数符合已发出的时长。这里用声明的合成 SDK ceil-to-frame 规则；
  遇到另一种量化规则时保守保护整个 SDK commitment，而不会推断尾部提前可替换。
- 后续观测的 `E`、`T` 与初次绑定完全一致，状态仍然是原程序的合法后缀。

满足条件时返回 `min(left, max(0, (T-f)/fps))`。任何 `f<T` 都得到严格正的
剩余 commitment，因此下一次发送、handoff 和预取应用均不能抢占有限前缀。
只有 `f>=T` 且实际 SDK 程序尚未结束时，`is_open_tail_replaceable` 才返回真。
没有上述所有权证明时返回原始 `left`，而不会通过“请求了 1.6 秒开放尾”反推一个边界。

### 本轮找到的 1 帧反例

输入 `hold ArrowRight 250; hold ArrowLeft`，发送帧 400，有效回执帧 404。
对抗 SDK 程序如下：

| 段 | start_frame | end_frame | 意义 |
|---|---:|---:|---|
| ArrowRight | 404 | 409 | 仍有 5 帧有限前缀 |
| ArrowLeft | 408 | 440 | 与有限前缀重叠 1 帧的伪开放尾 |

旧函数只比对状态内容，不检查区间是否重叠，404 帧绑定后在 408 帧返回 `0.0`，
`is_open_tail_replaceable=True`，此时有限前缀仍剩 1 帧。新函数拒绝该绑定，保留整个 SDK
commitment。另一独立反例是把有限前缀裁掉 1 帧后平移所有后续段：区间仍连续，但旧函数会
认可更早的开放尾；新函数对有限段帧长的核验拒绝这种解释。

证明只针对 Agent 的抢占权限，不声称 Agent 能恢复 SDK 已经拒收或裁掉的输入。
官方 SDK 本轮不可用；这里的 ceil-to-frame 调度模型明确标为合成协议，而没有冒充正式 SDK 实证。

## 2. 离散重复动作与去重

`_ctl_open_hold` 的谓词严格为“只有一个操作、op 为 hold、ms 为 None”。
因此任何 tap、click、clicks、drag、有限 hold 或多步程序均不可能进入 `CTL_RESEND_S`
抑制分支。开放 hold 还必须与上一次**实际成功发出**的规范化命令相同、时间差小于 1 秒。
被证据层拦截成 skip 的命令不会更新 last/last_t。

属性流在符合发送资格的时刻调用真实 `Controller.call -> _ctl_step -> _send`，
有限 commitment 的保护另由上一组验证。两者没有混淆成“离散动作可以打断尚在执行的有限程序”。

## 3. AST 沙箱新反例与修复

旧版只检查 `Call.func`，因此禁止方法仍可作为值流入合法 builtin：

```python
def control(s):
    str = '{0.__class__}'.format
    return str(s)
```

这段源码旧版 `ctl_compile` 接受，实际返回 `<class 'object'>`。下面两种也被旧版接受：

```python
def control(s):
    return list(map('{0.__class__}'.format, [s]))
```

```python
def control(s):
    abs = math.pow
    return abs(2, 100)
```

第二种幂运算的 `map(math.pow, [2], [100])` 变体同样可通过。另一个漏洞是函数注解检查
只遍历 `args.args`，遗漏 positional-only、keyword-only、`*args`、`**kwargs`。

新检查在**所有属性读取上下文**检查允许集合，所以 format、format_map、math.pow、
通过别名访问的 math.factorial 等，既不能直接调用，也不能作为高阶参数泄漏。
允许调用的 builtin、数学函数、模块名称以及本文件 helper 名称不能被赋值、删除、
推导式迭代变量、函数定义或形参重绑定。所有 `ast.arg.annotation` 和变量注解都拒绝。
私有属性、禁止名称、Try/TryStar/Raise、间接调用表达式和 `**` 原有边界继续生效。

合法的 `'+'.join(keys)`、f-string、数学函数、字典/集合操作、列表推导、`map(abs, ...)`
仍通过编译并实际执行。测试先对对抗源码 `ast.parse`，不把语法错误计作沙箱成功拦截。

这是一组静态子语言契约，**不构成 OS 资源隔离证明**。例如一般字符串/容器运算的内存上限
不能仅由 Python 行跟踪器证明；文档没有把这些属性测试误称为对任意 Python 程序的完整安全证明。

## 4. p95 与单样本毒化不是同一个命题

旧门 `performance_gate.py` 保留原来的 2 ms Eyes p95 定义。
新门固定 `eyes_r4 <1.5 ms`、对局 small `<5 ms`、对局 worst `<25 ms`、开局 `<35 ms`，
分别对两个配对分支计算。每个 profile 必须保留全部 270 个原始样本，其中 10 冷、260 暖。
全量为 `270 × 2 modes × 2 boxes = 1080` 行、2160 个分支计时。

暖态 p95 使用原约定 `sorted[int(0.95*260)-1] = sorted[246]`。
在 260 个样本中污染至少 14 个高值就会跨过这个次序统计量；随机测试采用更保守的
15–260 个超标值，并包含 2.01 ms、严格相等的 2.0/1.5 ms 边界与 999 ms。
每个分支独立核验；同时验证 `p95(evidence_ui + state_and_cycles)`，不把两个分项 p95 相加。

一个孤立的 2.01 ms 样本在其余 259 个样本正常时可以合法通过 p95 门。要求它必败与
“使用 p95 指标”矛盾，测试显式保留这个反例。为了让**任意一个** 999 ms 毒化样本必败，
新门另外检查 200 ms 的逐样本决策时限（冷、暖都适用），而没有伪称百分位本身能发现全部离群点。

注册的模式、分母、配对顺序、采样温度、严格阈值、代码 SHA、时间戳差、分项和与总边界和
均重新核验；校验逻辑使用显式异常，在 `python -O` 下同样执行。

最终门还强制使用逐决策变化的 JPEG：两个图像族各 270 个，共 540 个互不相同的
输入 SHA256；同一图像族、sample ID 在两个 mode 中必须使用完全相同的 JPEG SHA 与字节数，
两个配对分支共用同一行输入。种子 `21061205`、生成规则、JPEG quality 85、1080p 尺寸和
历史窗规则都被冻结。文件校验另行绑定生成函数的源码 SHA。`scene` 阶段必须逐行等于
`decode_rgb_ns + menu_scene_ns`，因此不能把共享 RGB 解码移出完整感知边界。

旧静态输入的热缓存报告不能通过更新后的最终门。属性测试中的 SHA 和计时值是显式模拟数据，
仅用于攻击校验器；这些记录不冒充真实 JPEG 或已测运行时。

## 5. 属性实跑数量

固定种子为 `21022026`，各族使用独立的 `seed + k`。每轮均为 240 组可复现序列。

| 属性组 | 每次完整运行的工作量 |
|---|---:|
| 有限前缀/开放尾 | 240 多步程序，2886 个决策格 |
| SDK 回执/区间变异 | 240 × 19 = 4560 个回执情形 |
| 离散动作与开放长按混合 | 240 × 28 = 6720 次真实 controller 调用 |
| AST 恶意输入 | 21 族各 240，共 5040 个拒绝 |
| AST 合法输入 | 12 族各 240，共 2880 个编译并执行 |
| p95 随机污染 | 旧门、新门各 240，共 480 个必败反例 |
| 单个 999 ms 毒化 | 240 个必败反例 |
| 原始证据结构与计时算术伪造 | 18 类共 240 个随机拒绝反例 |
| 动态输入身份、协议与解码边界伪造 | 15 类共 240 个随机拒绝反例 |

所有验证使用 `require`，没有可被 `-O` 删除的测试断言。报告含种子、被测候选 SHA、
测试与补丁 SHA、序列轨迹摘要以及失败 traceback。`properties-contract-overlay*.json`
是独立补丁试验，`properties-integration-*.json` 是具体整合候选；最终冻结版本需要再次运行。
早期试验报告保留原 FAIL，不得混作最终冻结的通过证据。
