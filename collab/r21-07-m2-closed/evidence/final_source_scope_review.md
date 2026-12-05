# C3 最终源码与证明范围独立复核

**裁决维持 BLOCK。没有发现新的具体功能反例；正式性能在云端与 Windows 均失败。** 本报告只读取冻结源码、证明和已有收据，未重跑测试或计时，未修改生产、测试、门槛，也未读取任何封存图像。这里只新增本报告和同名 JSON。

## 1. 身份与证据边界

被测提交为 **`d66b10315a1610f16fdebcd3db332192d1669385`**，notebook SHA-256 为 `942decfd853e7b40815190f7ae48605eb8ebb09d722215b40483d71b7817a40c`，agent 为 `422d884de3488e35f63b2f61c16ebad72a590c2dde7d23f00d45814abace82e3`。复核时工作树 HEAD 是 `624e40051bfd4cf6ea1b406d17b8fea3ec445647`；后续证据提交不代表在该新 SHA 上又执行了一次门槛。逐项哈希复核的九个关键源码/测试文件全部与 C3 注册相同，机器可读清单见 [final_source_scope_review.json](final_source_scope_review.json)。

[完整回归收据](../results/regression-d66b103/summary.json)记录 **30/30 PASS_SCOPED，462/462 命名检查，运行中源码无变化**。原 26 套、414 名称保留；新增 16 个 M2 与 8 个不变量族，每族每模式 200 固定 seeds。普通和优化模式重复同一确定性输入序列，不能计成不同场景。219 个整数/模式边界用例属于原 hotpath 族子项，不额外膨胀顶层分母。[独立计数审核](../results/regression-d66b103/independent_count_coverage_audit.json)记录原十一测试脚本字节未改，只有已说明的 G23/hotpath 变化。

[真实 M2](../results/frozen-run-d66b103/m2_report.json)为 **2/68 空候选**；Minesweeper、Gomoku 的独立内部格心 oracle 与两张 Cruel Mines 标题/伪框负例通过。补充低对比格两行仅有一个唯一视觉样本。此处不将准入帧计作封存盲测，也不把旧 M1 或合成 G4 因果测试当成新 SHA 的真实局验证。

## 2. D1–D5 的确切闭合范围

| 缺陷 | 当前实现与可成立的结论 | 不得扩大的结论 |
|---|---|---|
| D1 零降采样 | `(H+63)//64,(W+95)//96`，120×160 变为 60×80；同一对 `dv/dh` 供两个二维阈值 scan 使用。 | **64×96 只约束二维工作图。** 原图格验证仍读取固定数量 RGB 条带，工作量随 H+W 增长；这些成本全计入 detector。 |
| D2 反复排序 | 周期间隔只做一次 median selection，再单次线性最长连续 gap 扫描；投影少于六个非零位置的拒绝是必要条件，不可能删去六峰合格网格。 | 这是算法与局部等价论证，不是硬件无关的毫秒保证。字节 key 的条带缓存仅存在单次调用内。 |
| D3 边界与缩放 | gradient index +1 对齐真实边界；工作宽高派生门槛，所有最多 12×12 候选边界的合法 pair 矩阵同时评估。未 pad 的积分差 `J[r]-J[l-1]` 与原 pad 差相等，因为 l、t 均至少 1。 | 稳定 top-12 仍在安全必要筛除之前；不会 refill 被筛除位置来改变 tie/次序。不得降低 cap 后声称等价。 |
| D4 面积与桶 | RGB 各 `>>5` 共 512 桶；fill 面积使用真实 `q.shape`，消除采样四倍比例错配。56 行 bitset foreground 保持 CTL_CELL 的八连通、13 个 Blob 字段与原 tie 顺序。 | 面积仍继承既有整数归一化 Blob 宽高量化，不是任意输入的精确原始像素占据面积定理。 |
| D5 观察分配 | 每次 observe 先取得一份私有只读快照，各窗口共享该端点；直接 spatial 调用仍防御复制。mask 的差值和 peak 是新数组，abs/maximum 的 out 仅写私有数组。省去同尺寸 resize、reduce(1)、完整图 crop；RGB 非空整数图内 box 且 factor>1 才用融合 reduce。hash window 避免 set，24 MiB 以下避免排序。 | `_classify` 的独立复制、原 SHA256 及实际像素证据仍存在；不能声称全流水线只有一份复制或 hash 被免除。并行诊断没有作为生产实现采用。 |

补充复杂度口径：令 P 为投影长度，K 为峰数，K≤P。扫描投影为 O(P)，差值/一次 selection/最长 gap-run 为 O(K)，因此 periodic 总体 O(P+K)，而固定数量条带的 raw-grid helper 为 O(H+W)。[NumPy 1.26](https://numpy.org/doc/1.26/reference/generated/numpy.partition.html) 和 [NumPy 2.3](https://numpy.org/doc/2.3/reference/generated/numpy.partition.html) 官方文档都将默认 introselect 列为最坏 O(n)；此处只在 gap 副本上取两个中位位置，未依赖 partition 的稳定次序。这不提供毫秒上限，也不把调用前显式 gap 副本说成零内存。

源码完整披露为 **主函数 95 行 + grid helper 117 行 + foreground helper 56 行**。三段均在冻结 source registration 内，两个 helper 不构成计时豁免。主函数源段 SHA 为 `0b4669ba6a6a95704d5d4b06f7f38308af60a340c5e7fee0fbf377d9248274c8`；完整 helper SHA 见 JSON。

C2 整数优化有明确 fallback：crop 仅对非空 RGB uint8、普通 int 容差 0..255 使用整数闭区间；空 PIL 的原 warning/返回语义保留。tracker 仅在可安全转 intp 的较小 dtype 上向量化；真实 uint64 `2^63+32` 反例回退原 Python-int 字段路径。[矩形数学证明](../diagnostics/c2/c2_rect_proof.md)与 219 个固定域检查是分别的证据，不能互相代替。

## 3. 六开关与坐标/所有权不变量

实际 Cell 6 的 acceptance 字典与 `0aca786d` 完全一致：`GGA_RTC_PREFETCH=1`、`GGA_RTC_OPEN_HOLD_FIX=1`、`GGA_BORROWED_EYES_CTL=1`、`GGA_EYES_R4=1`、**`GGA_DEFEAT_MODAL_HANDOFF=0`**、`GGA_CONTROLLER_AUDIT=1`。回归中的矩阵取值是独立测试条件，不能误作生产默认变更。

候选保持 0..999 六整数 tuple 与中心包含关系。C3 的真实合成格图经过 `Agent.step → ledger → Controller.call/CtlState → _plan_request`，保留十四个独立真实格心和原次序，Coach 则精确取前十中心与 extent；没有注入 host/state 来绕过实际链。help 改为十四后，原 controller/Coach 十四/十 cap 都未改。

**Cooling 的 35 是归一化单位，不是物理 35px 半径。** 键是 floor(coord/35)，相邻 3×3 桶受冷却；最远单轴距离可达 69 单位。原十决策格到期和每三十格 release 不变。cache 的完整身份包含 episode、crop、视觉身份、shape、dtype；fallback 用 C-order bytes。逐字节等价成立的前提是 visual identity 真实对应当前不可变输入，当前 cooling 始终另行应用。

配对现在只从**实际供应的可见点**取同行/同列相邻点，不再以 35 桶合并密集格。真实棋盘邻接需要相应连续观测点仍存在；冷却或检测移走中间点时，不能声称算法恢复了未观测格。默认/显式边及 196 attempts、28 anchors 均有界；shop burst 1..8、精确命令十五格 cooldown 不改。生命周期进展依赖 eventual send/settle，有限工作量并不证明外部环境无条件响应。

端点共享的证明适用于当前单 owner 调用图和私有不可变快照；既有缓存强引用/可变 buffer 重 hash 语义保留。没有将 GIL 或 success-path 有限对照当成任意多线程一致性证明。

## 4. 旧断言替换没有靠实现计数放水

[逐行迁移记录](test_assertion_changes.md)与 [C3 generic 修复证明](../diagnostics/c3/c3_g23_migration.md)给出原行号与新语义。G23 原 allocation proxy 改为运行真实梯度 kernel，并约束方向、ceil 尺寸和不共享存储；严格三个真实按钮的快返在两个模式均记录 **`[34,34]`**，同时给 `ctl_blobs` 与新 foreground helper 安装 raising sentinel，实际禁止 relaxed/foreground 工作。cache miss 必须计算真实一对梯度，hit 必须同 tuple、零额外梯度，所有 invalidation 条件保留。

Hotpath 对已过时 UI tuple 的逐位等价不能作为新几何的 oracle；替换后保留原 220 场景生成语句与 RNG 序列，以独立 RNG 生成 220 个先验真实矩形，增加真实召回、确定性、坐标合同和真实方向工作检查。其余像素/阈值/跟踪差分继续保留。C3 仅修 generic help 文字断言，同时新增真实十四→十四→十链约束；原八个 G23 名称和其他断言不删。

delta 22 的负例及 23..33 的按钮正例已由用户明确授权；强周期网格 `>2` 是另一个受双轴/交叉证据约束的家族，不能将它说成放宽孤立按钮边界。此次“形式化复核”是条件明确的代数与局部不变量证明加有限差分/属性证据，**没有运行证明助手，也没有证明任意游戏视觉召回或外部环境 liveness**。

## 5. 性能是具体、仍然存在的硬阻断

下表的通过数分母为各指标八个注册组合；ms 范围是八个报告值的 min–max。前两项与 evidence 为暖态 nearest-rank p95；逐样本最大值两项为真正 max。完整感知门逐项与同轮 baseline 比较，不能拿不同模式/机器的最小值比较。

| 指标 | 云端 PASS | 云端 ms 范围 | Windows PASS | Windows ms 范围 |
|---|---:|---:|---:|---:|
| production detector miss p95 | 0/8 | 1.007322–1.114151 | 0/8 | 1.6966–2.2087 |
| uncropped detector miss p95 | 4/8 | 0.685709–0.969793 | 0/8 | 1.4457–2.1709 |
| evidence_ui warm p95 | 0/8 | 1.540551–4.181917 | 0/8 | 2.9043–6.9833 |
| 完整感知不退化 | 3/8 | 5.696627–54.085180 | 6/8 | 12.3217–145.3403 |
| 逐样本完整边界最大值 | 8/8 | 8.991649–85.760433 | 8/8 | 17.9071–194.9060 |
| 逐样本 detector 最大值 | 8/8 | 1.440409–9.484988 | 8/8 | 2.4241–4.1958 |

[云端正式报告](../results/frozen-run-d66b103/performance_report.json)是 **25 FAIL / 48**，即 23 PASS；[Windows 正式报告](../results/frozen-run-d66b103-windows/performance_report.json)是 **26 FAIL / 48**，即 22 PASS。二者都绑定同一 C3 notebook，每机 1,080 rows、6,480 完整边界计时、12,960 detector 计时、0 cache hits。云端对同轮 WIP 的 detector 提速仅 **1.048–1.491×**，Windows **0.994–2.032×**；无法宣称 6–10× 或已达 `<0.35 / <1.15 ms` 目标。

实际 C3 raw 的声明毒化副本在普通及 `-O` 均正确拒绝 999ms 和 1.51ms，原 raw 未改；该拒绝能力不能把原始性能 BLOCK 变为 PASS。200ms 单样本上限通过也不能代替更严格 p95 与完整边界不退化门。生成的动态图像是注册的 CPU 工作负载，不是新 SHA 的真实游戏 M1 延迟成绩。

## 6. 后续与可交付声明

未发现一个尚未尝试、风险很低且已有证据足以填平当前缺口的精确修正。纯几何常量外提可能省少量分配，但没有证据能把约 1ms detector 和最高 4.18ms 云端 evidence 压到硬门；不据此给出新性能承诺。归档的 SHA/reduce/collector 并行诊断已经试过，仍有调度、所有权与异常路径要求，[独立调度审查](../diagnostics/c2/c2_d5_scheduling_review.md)明确未准入。更大 kernel 融合或调度重构需要新的证明、全套与冻结测量，不能移出计时边界、降低几何上限或换弱 hash。

新 SHA 的真实 **M1 59 格与 G4 四局仍待重跑**。最终 AUDIT/audit.json 需分别标明执行 SHA、后续证据/交付 SHA，保留 C1/C2 原始失败。审查读取时 audit.json 已更新 C3，而 AUDIT.md 仍有 C1/C2 头部；这是主代理正在收口的文档提醒，不是新增运行时故障。远端所有 blob 回读不属于本次独立源码复核，须由最终交付收据单独证明。

复核时点（UTC）：`2026-12-05T03:59:16.047239+00:00`。本报告不宣布 `CPU_READY_FOR_M1_RECHECK_AND_G4`。
