# R21 Ultimate 严格审计

**正确性PASS_SCOPED；主动态性能FAIL_SCOPED；生产/B BLOCK_UNVERIFIED。本轮全部硬目标没有达成。**

授权分支仅 `codex/r21-02-6pro-review-fixes`。本轮基点 `5fcdf1af943510dba67e487fc83a0ca1410b5fa0`，前代代码提交 `e55ab6cccdefc6e6dcf839b780056a976dd98da3`。审计日期 2026-12-05（Asia/Shanghai）。

| 对象 | SHA256 |
|---|---|
| 当前 entry.ipynb | `5dbc53a2cf0b7dd0f8c589f4762ca6c2c50841f1c8166636460bff042d07de64` |
| 当前 agent.py | `fd09249fd2a55f13b29aa6acfeedcaaeec816d1bf0e252daa9293a25f0883dda` |
| 前代 entry.ipynb | `fa9ad9b1a4a441f3673fa5e91fff7589241cb4b0b74413c26b701cbdd2d7d4eb` |
| from-5fcdf1a.patch | `61cc4c79a4cbb987003e48b2ac00ec3f58ea9f83d8ab8564b111710633b3f9b3` |

## 构建与测试边界

[build-reproducibility.json](inspection/r21-ultimate/build-reproducibility.json)记录两个空目录的普通/-O构建：含entry、agent、四模块和patch在内的16输出逐字节一致。累计patch从原f0基线应用，增量patch从前代fa9ad9b1应用；基线/patch/模块/导出物篡改负例均拒绝。仅Cell6/10/13/15/19/20 source改变，metadata/outputs等保留。

官方Cell20只检查源码前缀、模块身份和配置guard，**没有执行生产Cell20**。测试以合成PNG/JPEG、显式Action/key-schema SDK surface和受控回执驱动实际源码；没有真实模型推理、游戏分数或官方runner。score_or_progress_delta保持None。

## 普通与-O回归

最终26/26套件通过，普通/-O各13套件、各207具名检查，共414结果，候选在执行期未变化。checked_test_runner把测试体和runtime_loader fixture均compile(optimize=0)，保留全部assert；候选按解释器真实-O编译，测试/fixture必抛sentinel和候选优化sentinel均验证。新增属性用显式异常；优化标志读sys.flags.optimize。此前harness结果保存在regressions-before-harness-guard-fix，当前引用新final-regressions。

| 套件 | 普通模式 | -O（测试及fixture断言有效） |
|---|---:|---:|
| rtc | 19/19 | 19/19 |
| causal | 25/25 | 25/25 |
| source_identity | 6/6 | 6/6 |
| build_attestation | 9/9 | 9/9 |
| g23 | 8/8 | 8/8 |
| g4 | 13/13 | 13/13 |
| admission | 39/39 | 39/39 |
| evidence_gate | 45/45 | 45/45 |
| legacy_performance_gate | 15/15 | 15/15 |
| r21_hotpath | 6/6 | 6/6 |
| r21_properties | 5/5 | 5/5 |
| r21_causality | 10/10 | 10/10 |
| r21_architecture | 7/7 | 7/7 |

performance-gate测试通过表示能拒绝坏证据，**不是运行速度通过**。

## 热路径与四类零漂移

当前JPEG单次共享RGB，精确small/motion两个端点采用同一路径，相同bytes在历史解码前motion=0。EvidenceLedger从精确共享RGB面积表示取样，不再从max-contrast ctl_vnow取样；强度17两细线计数恢复为0，不再放大到160越过134。

ctl_view使用分解式argmax保持tie顺序，颜色像素索引分桶、组件/匹配/UI复用减少重复工作。没有引入cv2/scipy运行时依赖；FFT尺寸和语义保持，未以未经等价证明的近似FFT换速度。当前observation解码一次，不宣称未见历史JPEG也无需解码。

6×220=1,320热点属性：13,428,090颜色通道零不符；1,760次tracker更新的字段、顺序、历史/static时钟一致。端点最大绝对误差0，FROZEN_EPS/BIG_CHANGE翻转0，G1像素数不符0。结论限定恢复的采样/追踪契约与测试域；菜单恢复、终止与UNKNOWN计数是明确行为变更，不能包装成全局策略不变。

## 主动态性能：未过门

[预登记](inspection/r21-ultimate/final-performance/registration.json)绑定源码/fixture/随机seed/输入计划/严格预算；[raw_samples](inspection/r21-ultimate/final-performance/raw_samples.json)保留270×4=1,080配对观测、2,160分支测量，每case10cold+260warm。两个分支状态独立、顺序固定，未选取较快样本。

small 320×240每决策改变32个种子像素；worst为每决策独立1920×1080满噪JPEG。两模式相同sample id使用同输入，合计540独立决策JPEG。生成/编码模拟交付，计时外。历史四个20FPS记录使用当前决策JPEG；此前未见的不同历史JPEG另做诊断。因此主报告不是任意真实动画历史的最坏上界。

### 带cycle暖态p95（ms）

| 模式 | 图像 | 完整感知 p95 | 完整门（严格小于） | Eyes p95 | Eyes 门 |
|---|---|---:|---:|---:|---:|
| 开局（含 Scene） | small | 10.702548 | 35.0 | 1.177919 | 1.5 |
| 开局（含 Scene） | worst | 60.320379 | 35.0 | 4.860596 | 1.5 |
| 对局（跳过 Scene） | small | 6.350965 | 5.0 | 1.193001 | 1.5 |
| 对局（跳过 Scene） | worst | 54.442753 | 25.0 | 3.958112 | 1.5 |

Eyes为逐样本evidence_ui+state_and_cycles之和，严格<1.5。完整门为对局small<5、worst<25，开局<35。24项分支门有10项失败，普通/-O实际校验均退出1，结论FAIL_SCOPED。small Eyes通过不能冲销worst失败。

### 全阶段与子边界p95（ms）

| 模式 | 图像 | 共享解码+菜单父阶段 | RGB解码子边界 | 哨兵/Scene子边界 | small/motion/key | crop/view/tracker | evidence/UI | state/cycles |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 开局（含 Scene） | small | 3.651941 | 0.503574 | 3.343456 | 0.409835 | 4.134493 | 1.072914 | 0.159245 |
| 开局（含 Scene） | worst | 28.572379 | 22.388960 | 5.973358 | 4.963557 | 25.821736 | 4.743603 | 0.184703 |
| 对局（跳过 Scene） | small | 0.491095 | 0.359390 | 0.113017 | 0.429875 | 4.397832 | 1.089238 | 0.134037 |
| 对局（跳过 Scene） | worst | 22.096958 | 21.750947 | 0.360662 | 4.433905 | 25.482276 | 3.821340 | 0.169770 |

所有数值从最终raw暖态行复算，p95=`sorted[int(0.95*n)-1]`。**总p95不是阶段p95之和，父阶段p95也不是子边界p95之和。** 字段scene包含共享RGB解码和菜单哨兵/Scene；对局Scene构造次数为0，但这栏仍有全图JPEG解码。decode_motion_small只含精确small/motion/key，不能拿4.43ms和上一轮含不同解码工作的12.92ms直接比较。

完整边界含crop/view/tracker、evidence/UI、CtlState/cycle提案；不含Actor/Coach/模型、完整Controller.call、SDK投递与游戏推进。cycle此处不实际_send，活跃pending归因安全另由功能测试覆盖。

### 微基准与诊断不能替代动态门

[final-hotpath-profile](inspection/r21-ultimate/final-hotpath-profile.json)保留无trace原始ns及逐行trace。1080p无缓存单项p95：RGB解码18.213656、PIL→NumPy uint8 0.915602/int16 1.989867、small3.970210、content_box1.953093、ctl_view9.262343、objects9.098982ms。缓存命中近零读数另列，不能代表动态耗时。逐行trace带扰动，仅用于找热点。

[30帧动态tracker诊断](inspection/r21-ultimate/final-dynamic-tracker.json)的view/tracker边界p95=26.990112ms；view14.999821、objects10.889610、match0.863635、scene_shift2.812672ms。不能称41.53ms已消除到目标内。

[60样本诊断](inspection/r21-ultimate/final-perception-diagnostic.json)：静态相同bytes small/worst=1.282333/20.740255ms，独立当前帧=6.873155/52.251026ms，未见历史端点=9.489388/79.341170ms；后者当前与历史合计两次全图解码。全部DIAGNOSTIC_ONLY。

前代worst是720p静态复用；本轮是1080p每步独立满噪，阶段归属也改变。不能把旧54.73/68.48或静态新20.74直接相除声称5×。**5×–10×硬目标未兑现，FAIL。**

### 校验器防放水

999ms负例在每个暖态evidence/UI注入999ms并保持阶段/总和一致，被同一正式校验器拒绝。随机属性另验证480组足够污染p95的超限序列、240组单999ms、240组结构坏证据、240组动态计划坏证据。

单个2.01ms不必改变260样本的p95；测试保留这一数学事实，不伪称任意孤立2.01ms必败。严格相等边界拒绝；任一单样本总时长≥200ms另由硬门拒绝。负例通过不使实际性能变为PASS。

## 随机契约与形式化反例

**RTC/离散动作。**240组有限前缀、2,886决策格，提前替换0；另240组4,560变异回执，修掉开放尾与有限前缀重叠1帧。6,720次controller调用中3,969离散动作立即下发，687有限hold不被开放hold去重；只有单步开放hold发生1,006次去重。

**AST。**240组对抗生成中5,040恶意程序全部拒绝，2,880合法程序全部放行并执行。含format/format_map间接调用、私有属性、TryStar、大幂、命名空间/注解；不声称操作系统资源隔离。

**因果与cycle。**九类随机属性各200序列。pair共2,149绑定动作和211个唯一成功end；shop900次unsent重试、585次UNKNOWN、2,232次回work。UNKNOWN不增加bad/cooling且打断严格连续NO_EFFECT，EFFECT立即清零。pair固定身份及首次sweep预算消除坐标抖动无界重试；StartStep统一清除旧RTC、ledger、run/next-entry所有权，并覆盖八种相关开关与活跃controller菜单handoff。

**局部时钟。**600秒、3,001观察、333试验：前代EFFECT/NO_EFFECT/UNKNOWN=0/0/333，新候选222/111/0。仅两独立完整中性窗支持相同、≤2%、与动作ROI隔离，且动作窗逐帧raw完整时扣除；缺raw/伪digest别名/中途往返/大背景/重叠拒绝。纯观察对任意隐藏世界的反事实因果不可识别，证明明确使用外生局部干扰条件，EFFECT不等于分数。

**菜单/Coach/取消。**opening ink哨兵与完整Scene谓词等价；240菜单序列和额外240背景/0.6边界oracle一致。new_game/handoff/44K trim各240组，晚提交不污染新convo；240组wire格式回退后多轮请求、240组response登记取消边界，覆盖snapshot回退后续失败和Connection:close登记间隙。前台只shutdown，worker独占close；不宣称server-abort确认或所有网络状态即时取消。

证明与反例见 [CAUSAL_INVARIANTS](inspection/r21-ultimate/CAUSAL_INVARIANTS.md)、[生命周期/重构](inspection/r21-ultimate/LIFECYCLE_AND_REFACTOR_PROOF.md)、[独立审查](inspection/r21-ultimate/LIFECYCLE_INVARIANTS_REVIEW.md)。

## 结构、开关与保留BLOCK

冗余胶水58→29，剩余saved-old forwarding和运行时类写入0；统计排除搬入类的业务正文。Cell13总行数3717→4142。64开关组合验证接口/worker/audit语义，StartStep另有真实路径组合测试。DEFEAT_MODAL_HANDOFF在基点仅配置，无该功能运行时路径；绑定通过不表示新增modal处理。

M1官方SDK/原59格runner、M2冻结68帧及准入、M3历史142→0原始轨迹、M5生产依赖/实际加载/Cell20保持BLOCK。M6仅CPU可见机制闭合。官方Cell20与生产B未运行。没有触碰main、封存盲测源码、GPU/Colab/Kaggle。

旧五文档已逐字节归档predecessor-docs，CHANGELOG完整保留旧历史。candidate_commit=0aca786d82c85077809b7ad34b66ac287003dd1e、remote_receipt_status=VERIFIED_CODE_COMMIT。714个包内文件对象与清单匹配；7个关键blob全文回读一致；授权目录外565个文件对象及main ref不变。回执见 [remote-verification.json](remote-verification.json)。后续回执提交仅更新元数据，不改变候选或既有回归/计时。

生产preflight已在普通和-O模式实际执行，均exit=1、decision=BLOCK；执行记录见 [production-preflight-executions.json](inspection/r21-ultimate/production-preflight-executions.json)。

最终独立复核见 [FINAL_INDEPENDENT_REVIEW.md](inspection/r21-ultimate/FINAL_INDEPENDENT_REVIEW.md)，包含原始分位数独立复算、两次构建身份和-O fixture断言检查。
