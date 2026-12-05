# C3 独立计数与覆盖审计

**裁决：PASS_INDEPENDENT_COUNT_AND_COVERAGE。** 完成 409 项静态证据核算，失败 0 项。本审计只读取冻结源码和留存报告，没有重跑测试、模型、游戏或性能测量。

- 测试冻结提交：`d66b10315a1610f16fdebcd3db332192d1669385`。
- 原命名用例比较基点：`0aca786d82c85077809b7ad34b66ac287003dd1e`。
- notebook SHA256：`942decfd853e7b40815190f7ae48605eb8ebb09d722215b40483d71b7817a40c`；与 C2 生产字节一致。
- agent SHA256：`422d884de3488e35f63b2f61c16ebad72a590c2dde7d23f00d45814abace82e3`。
- 机器可读结果：`independent_count_coverage_audit.json`，SHA256 `1e9e5a834c542480018aa5940efe5b82b9f90170d17d4fe5a58941c85a0a08cc`。

## 1. 命名检查项与原414项

独立回读确认 **30/30 套件通过**，原套件 **26/26**，新增 M2 **2/2**、invariants **2/2**。全部报告和日志哈希与 summary 一致；退出码均为0；所有命名检查逐项成功。

**462 = 414 + 16×2 + 8×2**。每模式231个命名项，其中原13套件207项。219固定域检查是既有hotpath项内部的子检查，未重复加进462。

| 套件 | normal | optimized |
|---|---:|---:|
| `rtc` | 19 | 19 |
| `causal` | 25 | 25 |
| `source_identity` | 6 | 6 |
| `build_attestation` | 9 | 9 |
| `g23` | 8 | 8 |
| `g4` | 13 | 13 |
| `admission` | 39 | 39 |
| `evidence_gate` | 45 | 45 |
| `legacy_performance_gate` | 15 | 15 |
| `r21_properties` | 5 | 5 |
| `r21_causality` | 10 | 10 |
| `r21_hotpath` | 6 | 6 |
| `r21_architecture` | 7 | 7 |
| `r21_m2_properties` | 16 | 16 |
| `r21_07_invariants` | 8 | 8 |
| **总计** | **231** | **231** |

原名称词表来自已留存的基线审计清单；本次重新从Git读取0aca源码，核对原源码哈希，并用AST还原字面量名称和静态名称循环。13套件的207个原名逐项与两模式报告比较：名称、数量、顺序全部一致。11个原套件源码保持原字节；G23与hotpath的升级保留原注册名称。JSON保留全部名称及新旧源码哈希。

## 2. 新增随机性质及记录完整性

M2两模式各 **16×200=3200次**。每族的200个seed、连续trial编号、PASS状态、passed/failed计数、记录数和canonical记录哈希全部独立复核；16族在普通与-O之间逐族记录哈希完全一致。两模式为6400次执行，同一组3200个不同seed值。

| M2族 | 每模式seed范围 | normal | optimized |
|---|---|---:|---:|
| `dense_grids_5_to_20_and_15_16` | 21072026–21072225 | 200 | 200 |
| `one_pixel_lattice_stride_phase_and_translation` | 21082026–21082225 | 200 | 200 |
| `pure_board_title_bar_zero_false_candidates` | 21092026–21092225 | 200 | 200 |
| `low_contrast_single_23_to_33_delta22_negative` | 21102026–21102225 | 200 | 200 |
| `low_contrast_double_23_to_33_delta22_negative` | 21112026–21112225 | 200 | 200 |
| `low_contrast_one_internal_line_full_recall` | 21122026–21122225 | 200 | 200 |
| `blank_1080_noise_tiny_extreme_and_dtype` | 21132026–21132225 | 200 | 200 |
| `nonfinite_explicit_rejection_or_bounded_result` | 21142026–21142225 | 200 | 200 |
| `coordinates_and_1_to_50px_translation_structure` | 21152026–21152225 | 200 | 200 |
| `production_cache_hit_miss_direct_byte_equivalence` | 21162026–21162225 | 200 | 200 |
| `validator_single_999ms_rejected` | 21172026–21172225 | 200 | 200 |
| `validator_p95_1_51ms_rejected` | 21182026–21182225 | 200 | 200 |
| `chromatic_grid_polarity_header_independence` | 21192026–21192225 | 200 | 200 |
| `bounded_raw_grid_1080p_pitch3` | 21202026–21202225 | 200 | 200 |
| `low_contrast_dense_lattices` | 21212026–21212225 | 200 | 200 |
| `dual_grid_tiers_share_per_call_differences` | 21222026–21222225 | 200 | 200 |

Invariants两模式各 **8×200=1600次顶层族试验**，各族`details.trials`均为200，所有aggregate case payload在两模式完全一致，JSON记录每族canonical哈希。它们不保留逐trial原始记录，因此本审计没有声称存在或比较了1600条独立记录。前六族分别用210707–210712的固定随机流；矩形族保留14个子族各200组；foreground族为200个seed各20个mask。

新增两套合计 **9600次执行**，包括重复的两种解释器模式；不能写成9600个不同seed。该层级与462命名项分开计算。

M2测试源码与C1相同，原覆盖限制仍适用：RGB极性族的200条记录`details=null`，断言由钉住源码逐个执行；白噪声性质是无崩溃/输出有界，不是零假阳性；平移是固定生成分布及容差内的结构测试，不是任意输入下完整bbox/顺序数学等变证明。delta22仍是负例，delta23–33仍要求召回。

## 3. 新增219固定域检查，两模式共438次

两模式均在原 **220×8=1760次tracker更新** 后追加固定域检查，没有减少原试验。独立核对每模式219条记录和以下分组计数，并复算记录哈希；两模式完全一致。

| 固定域 | 每模式数量 |
|---|---:|
| 大整数Blob字段 | 4 |
| 空轴 | 3 |
| 空选择ix | 2 |
| 有限float及NaN/±Inf原TypeError | 8 |
| 7种PIL模式×owned/unowned×14种容差 | 196 |
| 3种空PIL尺寸×owned/unowned及原警告 | 6 |
| **合计** | **219** |

关键uint64反例的RGB保留为正`9223372036854775808`；没有回到初稿的intp负溢出。空PIL保留原有警告序列。新域oracle明确单独加载0aca；原hotpath比较仍使用5fcdf1a，二者没有混淆。float/NaN/Inf的TypeError是tracker原输入域行为，不能混写成UI detector的浮点处理失败。

## 4. G23实际14/10链

两模式均从同一个独立生成的15×15网格产生14个真实候选。本审计用报告坐标重新映射到112×80像素和pitch4几何，确认14个不同内格，中心处于格内且坐标落在各自边界内。

冻结测试真实执行：`synthetic grid → Agent.step → ledger → Controller.call/CtlState → mounted _plan_request`。生产controller view必须等于已知网格；ledger必须与detector候选相等；实际已挂载controller将`s.ui_buttons`写入自己的mem后核对全部14个中心；实际Coach请求必须仅取前10个中心及对应宽高。构造Coach请求后再次核对ledger/controller未被截断或修改。

两个报告中的14候选、14 controller中心、10 Coach项及整个新详情canonical哈希均相同。该新链明确`candidate_or_state_injection=false`、`real_model_called=false`。旧的Coach运输子例仍有显式host字段注入，那是另一个运输测试，不能冒充这个新增的真实候选生产链。

## 5. 41份冻结源与-O

注册的 **41份源文件**全部核对注册哈希、当前磁盘字节与Git C3 blob，三方一致；runner的`changed_during_run=[]`。本审计没有把正在整理的结果文档也当成生产代码冻结范围。所有报告中的候选hash均指向同一942decfd产物。

15个optimized子进程命令均含真实`-O`，M2和invariants的模式字段与之吻合。`checked_test_runner`保留测试侧断言，并让候选继承解释器优化级别；两者不能混为一谈。

## 6. 范围与剩余门槛

本审计支持冻结CPU合成回归的计数、名称保留、覆盖记录和来源完整性。G23使用合成图与SDK协议stub，捕获Coach运输而未调用模型；不宣称真实挂载率或官方SDK已验证。冷却35单位是0..999归一化坐标桶，不能表述为物理35像素。

**本报告不签发CPU_READY。** 正式动态性能、已准入真实68帧M2、新SHA本地M1 59格以及真实G4四局仍各有独立门槛；本次没有重跑它们。

审计发现：无名称删除、计数不符、失败状态、模式记录差异或冻结源字节不符。
