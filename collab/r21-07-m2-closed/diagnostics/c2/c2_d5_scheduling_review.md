# C2 D5 并行调度独立评审（scratch，不能作为准入收据）

**结论：本次没有找到已经实证达到 `<1.50 ms` 的严格等价生产实现；现有调度变体仍为 BLOCK。** 两次短窗口均已结束，未修改任何生产文件、测试、benchmark、oracle、AUDIT 或 audit.json。本文不改变 C1 的正式失败裁决，也不给尚未冻结的 C2 预填性能结果。

## 1. 身份、窗口与证据边界

两轮都加载原冻结 C1 `a4e6984d8e0c2589c960d0a452ca667bf5a38ae1` 的 notebook 字节 `58fb17523eb7db9c0cda078976a44fe90588cc91799a4c5a6187bad67e2d0239`，使用真实 production `perception → _be_observe` 路径和每次变化的1080p JPEG。C1 detector 未替换为假设中的更快版本。每轮都先与其他代理协调独占云CPU窗口；第一轮5.818秒，第二轮5.880秒，未与其他计时叠跑。

这是调度诊断，不是正式的同次三arm、8组合、每组合260 warm样本验收。第一轮每arm18帧，因此 nearest-rank p95 等于最大值；第二轮每arm24帧，p95 是第23个排序值。每个arm的全部计时和最大值都保留，没有删掉尾样本。前置8帧状态准备按现有 prepare 执行；不能把这里的24个结果声称为260样本正式门。

每帧核对了 ledger.previous 的像素字节、按钮tuple、已保存frame hash字典，所有对照相等，所有计时帧UI cache hit为0。**这不是完整ledger所有字段、receipt/因果、异常、dtype/尺寸全域或200seed条带等价测试。** 原型未具备生产准入资格。

## 2. 全部诊断结果

单位毫秒。总计算线程数包括调用线程；4个executor worker并不等于整个调用只有4个计算线程。

| 轮次 / 变体 | 帧数 | 总计算线程上限 | p50 | p95 | max | UI hit |
|---|---:|---:|---:|---:|---:|---:|
| schedule / serial | 18 | 1 | 3.530475 | 6.216377 | 6.216377 | 0 |
| schedule / futures_3_reduce_1_hash | 18 | 5 | 1.769263 | 2.265233 | 2.265233 | 0 |
| schedule / ready_3_reduce_1_hash | 18 | 5 | 1.874509 | 2.056285 | 2.056285 | 0 |
| schedule / ready_2_reduce_1_hash | 18 | 4 | 2.048284 | 2.283510 | 2.283510 | 0 |
| schedule / reduce3_caller_hash_then_ui | 18 | 4 | 2.388034 | 2.607717 | 2.607717 | 0 |
| collector / serial | 24 | 1 | 3.547862 | 3.875784 | 4.083310 | 0 |
| collector / collector3 | 24 | 5 | 2.000454 | 2.207168 | 4.347834 | 0 |
| collector / ready_collector3 | 24 | 5 | 1.804256 | 2.170194 | 2.476305 | 0 |
| collector / collector2 | 24 | 4 | 1.843853 | 2.571885 | 3.752893 | 0 |

第一轮的 `ready` 是提交任务后等待每个worker进入其函数，再在主线程运行UI；第二轮的 `collector` 是最后一条带的worker在自身reduce结束后等待前面已提交的条带，将其按原顺序拼接，再执行原有整张 `112×80 BILINEAR` 和 int16 转换。主线程仍负责最终缓存和ledger发布；所有计算、等待和异常清退都发生在 `_be_observe` 内。

collector消除了主线程的独立resize尾，但把该工作移到了受同样调度/GIL交接影响的像素分支。结果没有出现足以满足硬门的稳定改善。只有2个reduce worker的4总线程方案也未获益。以上小样本的full-boundary p95随环境/顺序波动，不能据此宣称整条边界通过不退化；最终还必须执行正式配对注册。

## 3. 关键路径为何仍然超限

第一轮trace（分别对各项计算分位数，**不能把这些分位数相加**）：

| 诊断分量 | 原v1 p50 / p95 | 先ready的3 reduce + hash p50 / p95 |
|---|---:|---:|
| 主线程UI自身 | 1.285 / 1.706 | 0.971 / 1.152 |
| 所有worker开始计算的时间点 | 0.366 / 0.854 | 0.320 / 0.431 |
| 最后一条reduce完成的时间点 | 1.110 / 1.453 | 1.389 / 1.581 |
| 主线程resize+int16尾 | 0.165 / 0.263 | 0.168 / 0.411 |
| tracking+ledger尾 | 0.174 / 0.261 | 0.178 / 0.223 |

先ready让UI更少受到启动干扰，却没有同时缩短像素分支的尾部；collector实验也没有进一步把最终p95压到硬门之下。逐任务wall trace包含线程等待和GIL重新取得成本，不能把它误称为纯CPU指令时间，不能仅凭这些trace断言全部差额由GIL造成。

[CPython3.12 hashlib文档](https://docs.python.org/3.12/library/hashlib.html)明确说明，单次constructor/update输入超过2047字节会释放GIL，所以同SHA256与原生reduce并行有基础；这不保证本机的调度延迟。提供的Pillow独立诊断观察到3条带wall p50约0.595ms、进程CPU约1.451ms，支持当前二进制确实发生并行；不能将这种速度推定到所有环境或任意图像模式。

对于三条独立分支，可以写出必要但不充分的关键路径下界：

`T_observe ≥ max(T_hash_path, T_pixels_path, T_ui_path) + 必须在join之后的owner工作`。

单张新JPEG的标准SHA256压缩链不能通过独立计算分片hash再拼接的方式得到同一个digest。这里观察到原生SHA路径约0.9ms，它是经验成本，不是硬件无关的数学下界。这个成本加owner工作仍可能小于1.50ms，**因此不能诚实地宣称所有合规实现都不可能过门**。能作出的精确判断只是：本轮测试过的安全调度形态都未达标，现有证据不足以发布。

根代理预期的矩形/网格合计约0.25ms优化也不能从某一次小样本p95直接减掉作为新结果。并行分支的关键路径可能转换；必须测实际融合后的实现。现有最佳ready调度p95仍约2.06ms，collector约2.17ms，距离硬门还有实质差距。

## 4. 条带计算的等价域与证明义务

等价快路径仅考虑已完整解码、调用期间不变、私有RGB图像，fbox为四个整数、非空、严格in-bounds，且原标量factor>1。fractional/out-of-bounds/non-RGB、tiny、unowned/mutable和已有evidence pixel-cache命中应保留原串行路径。诊断中的guard没有覆盖全部生产所需所有权与输入类型验证，不能直接拷入生产。

令 `R = ceil((y1-y0)/factor)`；第i个切点取 `min(y1, y0 + floor(i*R/n)*factor)`。完整reduce输出第j行对应的源区间是 `[y0+j*factor, min(y0+(j+1)*factor,y1))`。所有内部切点都恰落在这些区间的边界，故不会新增半块；只有最后一条带保留原图底部的半块。每条带保留同样的x0/x1和factor，右边半块也保持相同。每个源像素块的顺序、RGB求和及除数不变，拼接后尺寸和像素应与一次reduce相同。

必须先拼成完整reduce结果，再执行原有整张BILINEAR、int16转换。不能分别resize条带；这会改变滤波边界及系数。metadata从原图复制与新建RGB图像的差异不参与此处RGB重采样，但这不等于任意RGBA/调色板图像也成立。

本轮证据仅覆盖同一1080p族及其真实production crop。纳入生产前仍需至少200个固定seed、多JPEG/PNG、奇偶尺寸、不同factor、偏移/边缘bbox、底部/右侧余数、None全图和tiny fallback，以及normal/-O精确字节对照。没有将之前只验证 `crop→reduce` 与 `reduce(box)` 的256seed结果冒充“分条并行”验证。

## 5. Pixel cache key与原JPEG cache key的关系

原型沿用根代理的 `_be_after_view(...,{})`，因此用的是已有pixel fallback：`(shape, dtype.str, C-order bytes)`，仍加episode和crop。

在detector是纯current-array函数且ledger cooling每次仍执行的前提下，完整pixel身份相同意味着输入数组逐位相同，候选tuple也逐字节相同。JPEG内容不同但view相同的两帧，可以由原来的miss变为hit；这**不是原JPEG-key命中协议逐事件相同**，必须在变更记录中披露。它也不能免除原SHA256证据计算。

若必须保留原JPEG key，则可以提前计算纯detector，hash完成后由owner按原完整key判断hit/发布；但这在真实hit时会浪费一次detector，并引入额外异常/资源路径，仍需证明和实测。不能让worker调用带全局UI cache发布的 `_be_after_view`，同时主owner又操作同一个cache。

最终动态0% hit门必须逐case绑定actual ctl_view身份；单凭raw JPEG不同不够。这里记录了计时帧hit=0，但没有新增完整actual-view-digest注册或把18/24帧变成正式270/case证据。

## 6. 生命周期、所有权和异常条件

以下是生产化必要条件，原型只落实其中一部分：

1. 每个runtime namespace保持同步单owner观察。若多个agent共享全局hash OrderedDict，所有调用必须遵守同一排他锁；“有GIL”不意味着多步lookup/move/pop事务安全。
2. 一次观察进入后才提交该帧工作，离开或抛出前一定join全部任务。输入image/core、obs、raw bytes、cur必须有强引用且不可在任务结束前被其他线程修改。
3. 只让hash任务写其独立hash OrderedDict；UI cache、frame pixel-cache、ledger和事件日志由owner发布。hash worker期间不得另有be_frame_hashes调用或重置同一cache。
4. collector依赖的条带先提交，并为它们保留worker槽位；collector内部不递归submit。否则bounded pool可能出现所有worker都在等待尚未运行依赖的饥饿。
5. 所有异常路径cancel尚未启动任务、finally drain正在运行任务，然后将错误传播。不能吞错后静默重跑，以免重复应用状态或把后台任务移出原计时边界。
6. pool需要可审计生命周期：持久复用，明确close/shutdown(wait=True,cancel_futures=True)，测试cleanup执行关停。不能每帧创建pool，也不能创建没有owner的全局孤儿pool。导入、episode reset、多实例、fork和解释器退出路径还需评审。
7. “4 worker”与“4总计算线程”必须明确。本轮3reduce+hash使用4后台worker加caller，最多5个计算线程；若总数硬限制为4，必须使用最多3个后台worker。本轮相应变体也已保留失败数据。
8. 正常完成时，所有pending引用和future结果释放；worker返回私有只读数组，ledger继续取得其私有不可变快照，不借并行重写历史所有权。

异常时正确hash缓存可能已经填充，而像素或UI失败使ledger未提交。本轮没有证明每个异常点的LRU副作用与原串行顺序完全相同。若该项是形式化合同，应采用事务式返回/owner提交并专门故障注入；不能用成功路径80/24帧相等掩盖这个差异。

## 7. 可交接文件与下一步

- `c2_d5_schedule_diagnostic.py/json`：原v1、先ready、4总线程方案的完整可复算诊断。
- `c2_d5_schedule_trace_summary.json`：只读重算的关键路径统计。
- `c2_d5_collector_diagnostic.py/json`：collector同像素调度变体，完整finally drain与显式shutdown；不是生产patch。
- `c2_d5_scheduling_review.json`：本评审的机器可读条件、原始文件SHA256和结果。

建议先保留C1失败与以上全部诊断，只有在根代理确认值得融合C2 detector时，再对实际融合版本运行独占小窗口。若仍超门，保持精确BLOCK；不要放宽阈值、剔除尾样本、移出计时边界、换hash、降低采样或把不同机器/不同SHA成绩混成一张通过表。
