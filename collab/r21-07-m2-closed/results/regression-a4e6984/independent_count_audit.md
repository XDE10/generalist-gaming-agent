# R21-07 冻结 C 回归计数独立审计

**裁决：PASS_INDEPENDENT_REGRESSION_COUNT_AUDIT。** 独立完成568项证据检查，未发现名称删除、计数不符、失败状态或输入字节不符。本文只确认留存CPU合成回归的统计及来源；正式动态性能、真实68帧M2、新SHA M1 59格与G4四局不由本文判PASS。

- 测试代码冻结提交：`a4e6984d8e0c2589c960d0a452ca667bf5a38ae1`。
- 原414项测试源码比较基点：`0aca786d82c85077809b7ad34b66ac287003dd1e`。
- 候选notebook SHA256：`58fb17523eb7db9c0cda078976a44fe90588cc91799a4c5a6187bad67e2d0239`。
- 候选agent SHA256：`225f569f9710cae3bb77089d1cd22d24a4a2a642664e91eb459f289a8bb7bfd5`。
- 配套机器可读审计：[independent_count_audit.json](independent_count_audit.json)，SHA256：`6bcf6958800f3c1fed17b712df42680ac32fd126ce27627aa3bddbc8e729cce8`。
- 原始输入：[registration.json](registration.json)、[summary.json](summary.json)。本审计未重跑测试，未修改测试、生产、benchmark或oracle。

## 1. 计数：原414项完整保留，新增48项

原13套件每模式合计207个命名检查项，普通与python -O合计 **26套件 / 414项**。新增M2为16族、invariants为8族，每模式新增24项。因此正式结果为：

**30/30套件，462/462命名检查项 = 414 + 16×2 + 8×2。**

| 套件 | normal | optimized | 两模式合计 |
|---|---:|---:|---:|
| `rtc` | 19 | 19 | 38 |
| `causal` | 25 | 25 | 50 |
| `source_identity` | 6 | 6 | 12 |
| `build_attestation` | 9 | 9 | 18 |
| `g23` | 8 | 8 | 16 |
| `g4` | 13 | 13 | 26 |
| `admission` | 39 | 39 | 78 |
| `evidence_gate` | 45 | 45 | 90 |
| `legacy_performance_gate` | 15 | 15 | 30 |
| `r21_properties` | 5 | 5 | 10 |
| `r21_causality` | 10 | 10 | 20 |
| `r21_hotpath` | 6 | 6 | 12 |
| `r21_architecture` | 7 | 7 | 14 |
| `r21_m2_properties` | 16 | 16 | 32 |
| `r21_07_invariants` | 8 | 8 | 16 |
| **总计** | **231** | **231** | **462** |

每份报告均逐项成功，顶层成功汇总与数组长度一致，所有退出码为0。30份报告与30份日志的SHA256均与summary一致。两份RTC JSONL也按报告中的哈希和事件内容独立回读一致。

递归遍历全部报告的`status`字段，每模式均为3310个PASS、其他状态0；其中含3200条M2 trial记录。这个递归字段数量不能替代231个命名检查项。

## 2. 与0aca原用例名逐项比较

直接从Git读取0aca的13份测试源码，用AST提取用例注册名；admission/evidence的纯字面量名称循环静态展开，没有执行旧测试。所得207个名字与normal和optimized报告逐项比对，**名称、数量、顺序全部一致；缺失0、旧套件多出的名字0**。

13份原套件中11份源码字节完全相同，仅`g23`、`r21_hotpath`修改了实现绑定断言。审阅其Git差异确认：

- g23用实际两个方向梯度、工作图上界、缓冲区不别名替代分配次数；保留严格/宽松召回，增加严格分支只比较两个>34 mask、禁止无谓foreground fallback、真实按钮格心，以及cache身份与失效重算逐字节一致哨兵。
- r21_hotpath保留6个原名称；UI项以独立真矩形几何、相同输入确定性、有界工作、坐标和数量契约替代旧detector元组相等。每模式220个真按钮均召回；880次受观测方向梯度为220试验×2份相同输入×2方向。
- 用户已明确采用原严格>22边界：delta22负例、delta23–33全部正例；两模式均验证，没有把已经澄清的问题继续列为BLOCK。

完整207个旧名、旧/新测试源码哈希和逐套件结果哈希见配套JSON。

## 3. 固定试验与seed口径

新增两套件每模式 **(16+8)×200=4800次顶层族试验**，两模式合计9600次执行。两模式重复同一确定性计划，不能写成9600个不同seed。

### M2：16族，每族200个独立固定seed

逐族核对trials、passed/failed、200个seed、200条record及连续trial编号；每条record为PASS，canonical records SHA256全部复算一致。normal与optimized的16个records哈希也完全相同。

| M2属性族 | 每模式seed范围 | normal试验 | optimized试验 |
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

每模式有3200个不同seed值、3200次执行；两模式为6400次执行，仍是同一组3200个seed值。

chromatic-grid族的200条record均有PASS，但`details=null`：该函数逐次执行独立几何require检查，没有返回诊断payload。这是留存诊断信息的限制，没有被误记为跳过。

### Invariants：8族，各200组确定性生成试验

前6族分别用210707至210712的单个确定性随机流生成200组；矩形族有14个子族、各200组，使用源码中的逐trial固定种子计划；foreground族使用217707至217906共200个seed，每seed20个mask。应写“每族200组固定计划生成试验”，而非把前6族也说成每族有200个不同seed值。

每模式的内部计数为：

| 检查 | 每模式数量或结果 |
|---|---:|
| D5阈值边界 | 1800；翻转0 |
| 基础精确resize | 400 |
| 完整signed mask/ownership | 200 |
| 全crop/同尺寸resize | 800 |
| 融合reduce与域外fallback精确resize | 2400 |
| Ledger观察 / 精确window比较 | 3600 / 5600 |
| Cache精确hit / miss | 600 / 600 |
| 矩形子族 | 14×200 |
| 顶部噪声误检 | 0 |
| 两条内部横线/竖线错误整框 | 0 / 0 |
| Foreground逐字段精确比较 | 200×20=4000 |
| 超限同面积排序 / 跨行回绕负例 | 200 / 200 |

这些规模均位于命名检查项内部，不再加进462。

## 4. 333 / 64 / 5040 / 零翻转核算

| 证据 | 每模式独立核算 |
|---|---|
| 600s角落时钟 | frame12000÷20FPS=600s；3001次采样；333次试验=EFFECT222+NO_EFFECT111+INSUFFICIENT0 |
| 历史时钟负例 | 注册的5fcdf1a历史notebook仍333/333 insufficient；不是声称0aca基线失败 |
| 六开关矩阵 | 64个不同环境恰为6个二元开关完整2⁶组合，64/64 |
| StartStep子矩阵 | 8个组合/200序列；active-controller子矩阵4组合/200序列 |
| AST逃逸 | 21族×240=5040个恶意程序全部拒绝；2880个合法程序全部执行 |
| 原随机合同 | 5族×240；原causality9族×200；原hotpath6族×220 |
| G4固定图像 | 15组像素误差0；88个阈值样本old/new完全相同；threshold_side_changes为空 |
| hotpath阈值 | FROZEN_EPS翻转0、BIG_CHANGE翻转0、G1像素差0；11个旧边界例delta精确相同 |
| 固定运行开关 | 1/1/1/1/**0**/1；DEFEAT_MODAL_HANDOFF仍0 |
| RTC审计 | 每模式6条JSONL事件，与报告和SHA256一致；写入错误0 |

architecture对话竞争族报告720序列，对应240基础试验×3类事件；其余主要随机族各240。六开关matrix临时构造不同值是测试覆盖，不能误写成生产固定开关发生变化。

## 5. 999ms、1.51ms负例与真实-O

两模式均由实际新性能validator执行200次单行999ms毒化，以及200次1.51ms尾部污染；全部返回 **BLOCK**。

- 999ms每次只改1行；with/without-cycle各100次。
- 1.51ms每次污染14–30个warm样本，进入260个warm样本的p95尾部；with-cycle103次、without-cycle97次。
- 这些数值来自合成注入，不能作为运行毫秒数。

15个optimized进程命令均含真实-O。`checked_test_runner.py`用`compile(..., optimize=0)`保留测试体和fixture的assert，先执行assertion sentinel；候选cell的普通compile继承进程优化级别，另有__debug__ sentinel检查。因此architecture报告`optimized_asserts_disabled=false`表示测试侧断言有效，不表示候选没用-O。M2、invariants及其他property报告的优化模式字段也与命令一致。

## 6. 冻结字节与审计边界

注册中的 **40份源文件** 均独立比较当前磁盘、Git C和注册哈希，三方一致；tracked tree未偏离C。另对4份本地依赖做当前字节与C的比较，它们在JSON中明确标为额外当前回读，不伪造原runner未记录的pre/post条目。报告中声明的candidate、test、runtime_loader、gate、patch和历史baseline哈希也分别核对一致；r21_properties明确未应用临时contract overlay。

本文是独立留存证据核算，没有把核算冒充第二轮回归执行。名为g4的套件是CPU合成语义测试；legacy_performance_gate、M2毒化负例与evidence gate是校验器测试。它们不代表后续四局真实G4，也不代表动态感知性能达标。

**正式动态性能、真实68帧M2、新SHA M1/G4分别保留为独立门槛。本报告未签发CPU_READY裁决，也未修改主AUDIT.md或audit.json。**

## 7. 审计发现

未发现名称、计数、状态、固定试验或来源字节不符。
