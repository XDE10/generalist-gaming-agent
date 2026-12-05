# R21-07 CPU终审：冻结C3两平台正式性能BLOCK

> **当前裁决：BLOCK。** 冻结代码 `d66b10315a1610f16fdebcd3db332192d1669385` 的构建闭合、30/30套件、462/462命名检查及已准入真实68帧M2均通过；同一C3的正式动态性能在cloud有**25/48项失败**，Windows有**26/48项失败**。
>
> 两个平台的生产detector与evidence_ui均未过硬门；完整感知边界分别5/8、2/8高于各自同次0aca基线。<0.35ms / <1.15ms / 至少6×目标均未实现。C1 cloud、C1 Windows及C2回归失败全部保留。机器可读状态见[audit.json](audit.json)。

## 1. 当前身份、硬门与交付状态

| 字段 | 精确身份 / 当前状态 |
|---|---|
| 当前候选状态 | `FAILED_FROZEN_CANDIDATE_C3` |
| 被测代码C3 | `d66b10315a1610f16fdebcd3db332192d1669385` |
| C3 Git tree | `7056fb051201dd34937c24c6ce4179b7e1c7f2a5` |
| entry.ipynb SHA256 | `942decfd853e7b40815190f7ae48605eb8ebb09d722215b40483d71b7817a40c` |
| agent.py SHA256 | `422d884de3488e35f63b2f61c16ebad72a590c2dde7d23f00d45814abace82e3` |
| 主detector物理行数 | **95**；硬上限110和目标95均满足 |
| 交付分支 | `codex/r21-07-m2-closed` |
| 已推送的C3 Windows证据提交 | `624e40051bfd4cf6ea1b406d17b8fea3ec445647`；父提交C3，仅19个结果文件 |
| 最终交付提交D | 本文件内`delivery_commit=null`；提交后由外部GitHub/ref收据和最终对话锚定 |
| C3输入与已推送证据的远端回读 | **PASS**：在`624e400`核验333变更路径∪136冻结输入，共370路径/293独立blob，全字节一致 |
| 最终D的外部证明 | 推送后生成独立`R21-07-final-remote-readback.json`，以其中精确SHA、全部变更并集及当前报告字节核验为准；该后置收据不自封入D |

| 硬门 | C3 cloud | 同C3 Windows |
|---|---|---|
| 两次构建、16生成物、导出/Cell20/git apply闭合 | **PASS**：normal/-O各9项 | 使用同C3源码；未声称Windows重跑全部构建套件 |
| 原26套件/414项与新增属性 | **PASS**：30/30、462/462 | 此全套收据为cloud实跑；不虚构第二套Windows回归 |
| 新M2 16族+不变量8族，各模式各200组 | **PASS**：9600顶层执行；另219×2固定域 | 同上 |
| 准入68帧与真实格心 | **PASS**：2/68；四主棋盘各14真格心，Cruel0/0 | **PASS**：三臂204行报告解析值与cloud完全相同 |
| detector生产view p95严格<0.80ms | **BLOCK：0/8通过**；1.007322–1.114151ms | **BLOCK：0/8通过**；1.696600–2.208700ms |
| detector uncropped p95严格<0.80ms | **BLOCK：4/8通过**，small四项失败 | **BLOCK：0/8通过** |
| evidence_ui暖态p95严格<1.50ms | **BLOCK：0/8通过**；1.540551–4.181917ms | **BLOCK：0/8通过**；2.904300–6.983300ms |
| 完整边界p95≤各自同次0aca | **BLOCK：3/8通过，5/8回退** | **BLOCK：6/8通过，2/8回退** |
| 两类单样本严格<200ms | 各8/8通过 | 各8/8通过 |
| 全动态分母、0%cache hit | **PASS**：1080行/6480边界/12960detector，0hit | 同分母，0hit |
| 999ms/1.51ms性质负例，normal/-O | 每负例每模式200组全拒绝 | 未虚构Windows重跑这套性质测试 |
| 实际raw副本999ms/1.51ms，normal/-O | 两模式完整执行收据，均指定指标拒绝 | 两模式完整执行收据，均指定指标拒绝 |

性能失败已足以维持BLOCK。`SPEC_CONFLICT_DELTA22`由用户澄清为**22负例、23–33逐值全召回**，不是当前BLOCK项。新SHA本地M1 59格及真实G4四局仍待下一阶段，旧WIP成绩不能挂到C3。

## 2. 源码谱系、构建与136条冻结输入

| 身份 | 精确值 / 证据 |
|---|---|
| 原414项基线 | `0aca786d82c85077809b7ad34b66ac287003dd1e` |
| 基线notebook SHA256 | `5dbc53a2cf0b7dd0f8c589f4762ca6c2c50841f1c8166636460bff042d07de64` |
| 历史WIP notebook SHA256 | `23c9ea539d09a9b063e685792c2d669bae078a13431d54e90f18795c38fd16d3` |
| 历史WIP agent SHA256 | `f536566c9e1a0344a4fe55f954da2201acb4f8f9857c2bb61fa38a2bb17d1df3` |
| 附件137行detector原字节SHA256 | `461a990b7ddc9017b60a2e218db3934e8e4bc5245511919a02cc50305bbddf63` |
| C3构建器SHA256 | `5f14795a94df4ad096fe21d651e90fc11db3fe27571581fc166931b3edd4ff72` |
| C3回归注册 | [registration](results/regression-d66b103/registration.json)：41份源 |
| C3性能注册 | [registration](results/frozen-run-d66b103/registration.json)：10直接源码/标注绑定及三臂源身份 |
| C3冻结输入清单 | audit.json的`frozen_artifact_blobs`：**136路径/116独立blob** |
| 清单canonical SHA256 | `2ff37ab14b2207fc9b8f747a1f706731c8f56d0e5a1d8acda216d9e7ef52835d` |

历史WIP按实际notebook/agent字节绑定，没有虚构独立Git提交。冷启动阅读过程留于对话，未事后伪造过去时点阅读记录。

[build_reproducibility-c2.json](evidence/build_reproducibility-c2.json)证明两次独立干净构建的**16生成物逐字节一致**。该预冻结收据产生于C2；C3生产notebook/agent与C2字节一致，又在冻结C3 [normal](results/regression-d66b103/normal/build_attestation.json)和[optimized](results/regression-d66b103/optimized/build_attestation.json)各9项重新执行构建闭合，不能仅凭“沿用C2”宣布通过。检查包含真实五个导出篡改、六开关漂移、Cell20 prefix、错误补丁及错误基线拒绝。

`entry.ipynb.patch`从原f0f8910f…notebook应用，`from-0aca786d.patch`从0aca notebook应用，两者均重建C3相同notebook。源cell范围仍为6、10、13、15、19、20。Cell20源码哈希闭合不表示模型或暖服务已运行。

| 生成物 | C3 SHA256 |
| --- | --- |
| `agent.py` | `422d884de3488e35f63b2f61c16ebad72a590c2dde7d23f00d45814abace82e3` |
| `agent_modules/o1_actions.py` | `39ecd6f9299fe16c2eb38aaff7eced0afcad4b0bacf7d69f0e822dab2acd5407` |
| `agent_modules/o1_agent.py` | `fe460c7b0346f99b6c1a19e744d635760bbb7365739d2e76f1a37fcffd34cb10` |
| `agent_modules/o1_perception.py` | `b50ea8ea8a0c5ccf6c5262776e2da2dbb759c833865cc9b29aa4fbd087ed92b8` |
| `agent_modules/o1_pickers.py` | `8438549052faf6f900db2229323dc4a47c27fbf71a41cfb7ed1f5437dda0080c` |
| `cells/cell_06.py` | `38cdbb233f57227d006150f64248fe7e84c96a17fb7b2492232b1a579d121206` |
| `cells/cell_10.py` | `17b4f95e6221e7b295f26235eedf7b6ea18ce34e5e9c6515f34ab3590447dcc9` |
| `cells/cell_13.py` | `fb9c251220c5631011b47ec181dc10f922a231002075e3859af84b963a603a8b` |
| `cells/cell_15.py` | `e4f72c0cea2aca025c60531bfeb67e6b491afc1bdaa05d109caa223d21c51330` |
| `cells/cell_19.py` | `454fa2cccdad2519b8ff9883ceeae3cb8bb88a502cfeab8c4ffaf8a32645c82c` |
| `cells/cell_20.py` | `a9e74e942ea38e0e5c6fcd85c15b61672b14e44e3a9da525018d2c08f1d816f9` |
| `entry.ipynb` | `942decfd853e7b40815190f7ae48605eb8ebb09d722215b40483d71b7817a40c` |
| `entry.ipynb.patch` | `435dc4f625016622b4ee38f9262a65870c1c665777625101cbe406c7d05b367f` |
| `from-0aca786d.patch` | `095eea8a44d185e74e9fb98209a2c74219da919a4bf86d2edf23a5247f636a69` |
| `manifest.json` | `d5f326aefcdfbe0dd6586766624c576bda71eb92d2381478b707857d1a291e6c` |
| `source.patch` | `9e63f591a81a28eeee1a8a54af67e00ca151eaf7b4572453ae74871cfbca8b3b` |

清单从**不可变C3 Git对象**读取mode/type/OID/完整字节SHA256，逐项交叉核对41注册源、10性能绑定和16构建物；原134输入路径全部更新至C3，再加入`r21_07_perception.py`与C2构建收据。68准入快照、四个o1导出、未修改Cells/旧依赖都在清单内。可变`AUDIT.md/audit.json/CHANGELOG.md/results`及叙述审查文档不在输入冻结范围；这避免自引用，也明确报告编辑不等于改变受测生产代码。没有全仓库walk或封存内容读取。

## 3. 准入、封存隔离与真实 M2 判据

已核实的附件入口与结果见 [`evidence/evidence_audit.json`](evidence/evidence_audit.json) 和
[`evidence/evidence_audit.md`](evidence/evidence_audit.md)：

- 原 ZIP ingestion SHA256：`6e3105d9e46ce351fc50fe1e7b54b05fc3be5c760556f37e8baf31701054433a`。
- 原 90 个 ZIP 成员中，89 个受原 SHA256 manifest 约束的成员逐一一致；另一个成员是 manifest 自身。
- 准入 manifest SHA256：`923f0c19f06cabbee94008ca159bd55a1e92442e55e5479210c14ed01924c989`。
- `manifest.candidates`、`snapshots68.rows`、`approved_asset_ids` 与 `source-mapping.frames` 为相同的 68 个唯一 ID；路径、split、准入标志与帧 SHA256 全部绑定。
- 34 场景、每场景两帧，68个ID对应48个不同图像SHA256；`wild_stress` 10 帧，`replicated_dev` 58 帧。先完成全部正向准入元数据校验，再打开帧字节。
- 本审计读取的封存帧数为 **0**。`wild_holdout_primary / replicated_holdout / S24–S30 / pulse` 未用作开发、调参或评测输入。
- 68 个已准入 pack 的完整字节在授权设备上分别匹配原 manifest 的 pack SHA256；仅提取 viewport 元数据，全部为 960×540。记录在 [`evidence/admitted_pack_viewports.json`](evidence/admitted_pack_viewports.json)。原 inventory CSV 未包含于附件，本报告保持绑定给定准入 manifest 的范围。

M2 必须调用原真实路径：

`new_agent → 恢复 CROP 默认 → _update_crop → ctl_view → _be_observe`

检测器输入、ledger、冷却与正常 crop 均保留。未经 crop 的直接 `ctl_view` 检测不充当原 M2 成绩。
记录中的 `full_image_centers` 由实际 `Compiler.pix` 返回，单位为整数 SDK 像素：

`int(round(crop_origin + normalized_coordinate * (crop_size - 1) / 999))`。

该映射在每轴将 0、999 精确落到非空 crop 的首末像素；M2 oracle 使用同一实际输出坐标，消除了以 `crop_size/999` 近似映射造成的审计误差。

### 格心 oracle 与旧 WIP 的反例

[`evidence/m2_visual_annotations.json`](evidence/m2_visual_annotations.json) 的冻结 SHA256：
`30e145c1394981b6aca3b962c4a4dd387ef9a2c9fba90ccbe3dccb1489586834`。

它由独立目视和像素投影生成，不读取候选检测输出；每项绑定输入帧 SHA256。Minesweeper 实际为 9×9 闭合格，严格内部 49 格；Gomoku 图像可见 15 条纵横线，形成 14×14 闭合格，严格内部 144 格。Gomoku 横线在最后一条纵线右侧的延伸、纵线在最后一条横线下方的延伸不计为额外闭合格。

每个合格中心必须在单格中央一半区域内，即每轴距格心不超过该格尺寸的四分之一；同一格的重复候选只计一次。四张棋盘帧各要求 **至少 3 个不同的严格内部格心**。两张 Cruel Mines 要求 **全部候选数为 0**。

| 已重算的旧 WIP 图像 | 每帧原候选数 | 每帧真实严格内部格心 | 证据范围 |
|---|---:|---:|---|
| Minesweeper t15 / t20 | 7 / 7 | **0 / 0** | 旧 WIP 诊断 |
| Gomoku t15 / t20 | 10 / 10 | **1 / 1** | 旧 WIP 诊断 |
| Cruel Mines t15 / t20 | 0 / 0 | 不适用 | 旧 WIP 诊断 |

所以旧 `2/68` 零候选计数不能证明格心质量。反例保存在
[`evidence/wip_real_cell_oracle_diagnostic.json`](evidence/wip_real_cell_oracle_diagnostic.json)，本轮新 M2 必须独立满足更强的真实格心判据。


### C3正式真实68帧结果：PASS

正式收据：[m2_report.json](results/frozen-run-d66b103/m2_report.json)，SHA256
`0d8ca73781a479afd1d0cb4d6026d6b6f8646017a6a09f71a55b35fdba6fd067`。

| 项目 | 冻结C3结果 |
|---|---|
| 正向准入与逐帧绑定 | 68/68；68个唯一asset ID |
| 主M2检查 | 10/10 PASS |
| 零候选帧 | **2/68**；两帧均为要求不误检的Cruel Mines |
| Minesweeper t15 / t20 | 每帧14个候选，**14/14个不同真实严格内部格心** |
| Gomoku t15 / t20 | 每帧14个候选，**14/14个不同真实严格内部格心** |
| Cruel Mines t15 / t20 | **0 / 0**；没有标题栏或底部说明误检 |
| Cellular t15 / t20补充独立oracle | 每帧**14个不同严格内部格心** |
| 本次M2候选cache hit | 0/68 |
| 封存帧读取 | 0 |
| 同次三臂零候选计数 | 0aca：26/68；WIP137：2/68；C3：2/68 |

原WIP逐帧计数已在真实crop路径完整复现，历史差异列表为空。C3的其余66帧均产出候选；四张主棋盘帧不再以“仅有候选”替代格心质量。

Cellular补充oracle独立文件为[m2_low_contrast_grid_annotations.json](evidence/m2_low_contrast_grid_annotations.json)，SHA256
`8a2555d1faac1af9d15393105f78d1f9161ba3b4f952d8b3828c60166300219b`。
原四帧oracle的哈希未变。该补充标注仅用于评估，47条内部竖线×39条内部横线围成1748个严格内部格心；两帧图像字节相同，明确只代表**一个独立视觉样本**。没有将游戏ID、标题或oracle坐标带入生产逻辑，也没有发出实际游戏动作。


C3 [Windows M2](results/frozen-run-d66b103-windows/m2_report.json)与上述cloud报告的全部解析值相同，包括三臂204行、正常crop路径、Compiler整数像素坐标、真实格心与Cruel零候选。Windows与cloud文件换行字节可以不同，解析值相同不等于文件SHA相同；两份各自SHA已进入audit.json。

## 4. D1–D5修复、后续准确优化与证明范围

旧缺陷复现见[defect_reproduction.json](evidence/defect_reproduction.json)。以下功能结论绑定C3冻结回归与真实M2；**不表示CPU性能已经达标**。

| 缺陷 | 已复现旧问题 | C3实现与证据 |
|---|---|---|
| D1 | 120×160步长1×1，19200工作像素 | 天花板`(H+63)//64,(W+95)//96`锁住主二维图≤64×96，small为60×80；单对dv/dh共享。原图固定数量一维RGB条带保留单像素/密集网格；相位、平移、1080p及真格心有独立判据 |
| D2 | 32峰反复排序465次、累计5425元素 | 每份gaps一次partial partition取median、一次线性最长段扫描；线宽为双向累积扫描。无子区间反复排序；候选≤14，交叉张量各轴≤16 |
| D3 | 差分边界错位一格，固定支持20 | prefix-zero/+1与`ev[rows−1]/eh[:,cols−1]`一致；矩形支持按本框宽高缩放；局部闭合几何处理无关投影/一条内部线；Compiler映射与消费链逐轴相同 |
| D4 | q缩4倍却用主图面积，12%实效48%；4096桶 | `>>5`/512桶；用实际q尺寸换算面积；foreground字段、同面积tie、顺序和行边界4000mask/模式对照 |
| D5 | 证据阶段中间复制与重复分配 | 私有只读endpoint复用；完整signed mask不变；合法RGB四整数非空in-bounds且factor>1融合`reduce(box)`，去除已证明同值的fullcrop/reduce(1)/同尺寸resize；域外保持原舍入/补边 |

D5每模式有400基础resize、800全crop/同尺寸resize、2400融合/域外fallback对照与1800阈值检查，翻转0；缓存key、ownership及因果结算语义保持。没有替换SHA、降低证据采样、将工作移出计时边界，或把并行scratch原型写进生产。

C2引入、C3实际复验的准确优化还包括局部矩形积分/必要支持剪枝、grid线性峰/线宽计算、`content_box`对合法uint8 RGB/整数容差的闭整数区间，以及tracker最终Blob字段向量化。域外回到原算术；宽整数回到Python int；非RGB/空尺寸/float/NaN/Inf/特殊容差保留原结果、TypeError或警告。uint64反例仍为正`9223372036854775808`，没有intp负溢出，由219固定域/模式覆盖。

物理行数如实披露：`be_ui_candidates=95`、`_be_grid_candidates=117`、`_be_foreground_components=56`。主函数满足95目标，helper没有隐去。强/弱周期层共享一次调用内的原图条带差分，主二维dv/dh仍仅一次。O(K)针对周期峰/间隔扫描，不把整条原图一维读取成本说成常数。

## 5. 完整回归、固定seed、分母与-O

[summary](results/regression-d66b103/summary.json)为30/30；[独立count/coverage审计](results/regression-d66b103/independent_count_coverage_audit.md)及[JSON](results/regression-d66b103/independent_count_coverage_audit.json)完成**409项证据核算、0发现**，检查全部报告/日志哈希、41份源的注册/磁盘/C3 Git三方一致；`changed_during_run=[]`。

| 套件 | normal | optimized |
| --- | --- | --- |
| rtc | 19 | 19 |
| causal | 25 | 25 |
| source_identity | 6 | 6 |
| build_attestation | 9 | 9 |
| g23 | 8 | 8 |
| g4 | 13 | 13 |
| admission | 39 | 39 |
| evidence_gate | 45 | 45 |
| legacy_performance_gate | 15 | 15 |
| r21_properties | 5 | 5 |
| r21_causality | 10 | 10 |
| r21_hotpath | 6 | 6 |
| r21_architecture | 7 | 7 |
| r21_m2_properties | 16 | 16 |
| r21_07_invariants | 8 | 8 |
| 总计 | 231 | 231 |

**462=414+16×2+8×2**。原207命名项由Git 0aca源码AST重建，两模式的名称、数量、顺序均完整保留；11份原套件源码字节不变，G23/hotpath升级实现绑定断言并保留注册名称。

每M2族每模式200条记录，trial连续、seed固定、全部PASS；两模式逐族canonical记录hash一致：

| M2族 | 固定seed范围（两模式复用） | normal | optimized |
| --- | --- | --- | --- |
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

M2合计6400次执行，复用同一组3200个不同seed。八个invariants族每模式各200次顶层试验，共3200次执行；前六族各用固定RNG流生成200组。报告保留八族aggregate payload，不能声称有1600条独立原始trial记录；两模式aggregate哈希一致。矩形14子族各200、foreground200seed各20mask在各自细节中另列。

所以新增两套合计**9600次顶层trial执行，不是9600个不同seed**。原hotpath保留220×8=1760次tracker更新后，另加219固定域/模式：大整数4、空轴3、空ix2、float/NaN/Inf原TypeError8、7种PIL模式×owned/unowned×14容差196、空PIL原警告6。438次固定域执行不加进462或9600。

每模式嵌套硬覆盖：600s角落时钟**333=222 EFFECT+111 NO_EFFECT+0 insufficient**；六开关**64/64**；AST **21×240=5040**恶意程序拒绝、2880合法程序执行；G4固定15组像素和88阈值样本精确保持；FROZEN_EPS、BIG_CHANGE及G1阈值翻转0。这些属于既有命名检查的子覆盖，不重复计数。

15个optimized子进程真实含`-O`；checked runner保留测试侧assert，候选编译继承解释器优化级别。validator用显式raise，两种解释器下各200组999ms及1.51ms负例都被拒绝。

边界诚实保留：白噪声性质是无崩溃/输出有界，不是任意噪声零候选；平移覆盖固定生成分布与容差，不是任意输入bbox/排序完全等变证明；chromatic族200条记录保留seed/PASS而details为空，子断言由固定源码执行。有限试验没有被写成无条件数学全称定理。

## 6. 坐标、消费链与更强测试迁移

详见[invariants_audit](evidence/invariants_audit.md)、[test_assertion_changes](evidence/test_assertion_changes.md)与[CHANGELOG](CHANGELOG.md)。最终叙述文件hash由root收束，实际证明绑定C3冻结源码和回归报告。

候选六元组`(cx,cy,x0,y0,x1,y1)`均在0..999，中心在bbox内；ledger保留完整元组，CtlState/Coach保留对应中心，pair/shop使用同一归一化坐标，实际像素仅由Compiler.pix换算。**cooling的35是归一化桶宽，不是物理35px半径**：`(x//35,y//35)`加Chebyshev桶距离≤1的邻域，某些边界位置可排除相距69归一化单位的候选。

C3 G23从独立15×15合成网格得到14个不同真实内部格心，真实执行`Agent.step → ledger → Controller.call/CtlState → mounted _plan_request`。已挂载controller把14中心写入自己mem后逐项核对，实际Coach仅携带前10中心与宽高，再确认ledger/controller未被截断或修改。该新增链没有candidate/state注入或模型调用；旧另一个显式host字段运输子例不能冒充此真实候选链。

| 旧实现绑定 | C3保留并加强的语义 |
|---|---|
| 固定40×56、固定双扫描 | ≤64×96工作域、共享方向差分、严格34/relaxed>22边界、真实几何召回、内部线完整框、foreground/cache哨兵 |
| help字符串“至多10候选” | grid14→ledger14→真实controller14；实际Coach仅前10且不修改源列表 |
| hotpath常见输入 | 原命名/原输入完整保留，另加219域检查：宽整数、空轴、非RGB/空PIL、特殊容差和原警告 |

pair建议生成不提前消费发送计数，实际begin/send取得所有权；pending不重复发起，目标/epoch/crop/序号冻结。有限sweep跨调用终止需要“建议最终发送、pending最终结算”的公平性条件。每次调用有限工作量不能等同于环境永不结算仍无条件完成。shop仅在实际发送后推进cursor，未知无惩罚，NO_EFFECT cooldown边界不变，全店冷却继续work而非单次调用自旋。

用户选择**22负例、23–33正例**后，C3三个低对比族在normal/-O各200组检查逐值边界、单/双按钮和一条内部线。原文字对22的相反要求只作历史记录；该澄清没有改变通用按钮阈值。低对比网格还须满足独立强双轴周期/闭合格证据，不能靠按钮宽松阈值增加零候选计数。

## 7. 正式性能方法、重算与更高目标

C3 cloud运行起点为**2026-12-05 11:45:24 Asia/Singapore**（原`2026-12-05T03:45:24Z`），内部wall291.331447s，退出1。Windows起点为**同日11:42:31 Asia/Singapore**（原`2026-12-05T03:42:31Z`），benchmark内部wall624.222779s、外部process645.24s，退出1；两种wall的边界不同，不混为一数。

| 平台 | performance_report SHA256 | raw_samples SHA256 |
|---|---|---|
| cloud | `7d81cc6d8850dab6525877999688ddff9a1d92fa112ab8e0666187d481bbd4e9` | `cf100dc1acb9de37298e64d4fe46b84004edb963d3674c7d9356e9787fa337a7` |
| Windows | `b19055626751e2b40f596b0e80f7b918f68dac407a32ed91d8ab0e1080788f05` | `af0e2f6288b39563a0fb34e232d272496b4d1d76219b8e07d6997323ff7c39a3` |

两平台分别三臂同次配对：0aca、WIP137、C3；opening/gameplay、small/worst、cycle开/关共8case。每case每臂10cold+260warm全部保留；540唯一JPEG按预登记计划在mode/branch/arm复用，产生1080行、6480生产边界、12960两种view detector计量，实际0hit。small原JPEG320×240、uncropped view120×160；正式small的warm production view也全部为120×160，只有首个cold可能保留较小crop。worst原图1920×1080动态白噪声。production view保留正常crop，不能以早期97×156短诊断代替本次warm尺寸，也不能用较有利的uncropped结果顶替。

输入是动态生成图像，是真CPU计时；`synthetic_fixture=false`表示并非伪造延迟行，不表示输入是真实游戏截图。真实68帧由M2单独验收。JPEG生成/编码位于边界外；主计时没有夹带detector instrumentation wrapper，单独detector计量与生产输出hash核对。

本审计对cloud留存raw做整数纳秒求和和排序，**432统计记录/1728数值字段**与报告全部相同；6480总耗时同时等于五段求和与首末时间戳差，cache标志0、直接/生产输出hash差0。未重跑或挑选样本。独立性能审计也已完成：[cloud](results/frozen-run-d66b103/independent_performance_audit.md)核算517项、[Windows](results/frozen-run-d66b103-windows/independent_performance_audit.md)核算516项，差异均0，均明确确认BLOCK。两平台全部1080行身份、6480个measurement的19个非计时字段及204个M2 arm-frame完全相同；没有混合平台样本或分位数。

p95为nearest-rank `sorted[ceil(0.95*n)-1]`，warm分母260。**整条边界p95来自逐样本总耗时，不能相加各层p95。** Cloud的两类单样本200ms门各8/8通过；Windows同样各8/8通过；这些通过不能抵消p95失败。

Cloud环境Python3.12.16/NumPy2.3.5/Pillow13.0.0/Linux；Windows Python3.12.4/NumPy1.26.4/Pillow13.0.0/Windows11。没有把SDK动作交付、完整Agent.step调度、Actor/Coach推理、GPU或Cell20暖服务计入这条CPU组件边界。

硬门<0.80ms、<1.50ms严格不放宽。更高目标为<0.35ms、<1.15ms及同次WIP至少6×；**全部未实现**。保守WIP倍数是同case生产view与uncropped的WIP/C3两比值取较小值：cloud **1.048481–1.491401×**，Windows **0.993791–2.032136×**。不使用历史2.13/3.02ms或跨设备数据计算新加速比。

## 8. C3两平台全部8case分层毫秒表

### 8.1 cloud暖态p95，单位ms

| mode | 图像家族 | cycle | C3 detector生产view | C3 detector uncropped | C3 evidence_ui | C3完整边界 | 同次0aca完整边界 | 完整边界门 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| opening | small | without | 1.057847 | 0.959021 | 1.614415 | 9.669078 | 9.013354 | BLOCK |
| opening | small | with | 1.007322 | 0.914687 | 1.601348 | 9.338643 | 8.719993 | BLOCK |
| opening | 1080p noise | without | 1.070315 | 0.707191 | 4.111019 | 52.503157 | 52.237572 | BLOCK |
| opening | 1080p noise | with | 1.104145 | 0.685709 | 3.961814 | 54.085180 | 55.209925 | PASS |
| gameplay | small | without | 1.040437 | 0.924923 | 1.540551 | 5.696627 | 5.629529 | BLOCK |
| gameplay | small | with | 1.058320 | 0.969793 | 1.597104 | 5.802734 | 5.681628 | BLOCK |
| gameplay | 1080p noise | without | 1.114151 | 0.708033 | 4.181917 | 45.891087 | 46.932768 | PASS |
| gameplay | 1080p noise | with | 1.111156 | 0.693551 | 4.069692 | 46.371861 | 46.444157 | PASS |

### 8.2 cloud逐层暖态p95，单位ms

| mode | 图像家族 | cycle | scene/共享解码 | decode_motion_small | crop_view_tracker | evidence_ui | state_and_cycles |
| --- | --- | --- | --- | --- | --- | --- | --- |
| opening | small | without | 3.941771 | 0.377425 | 3.538177 | 1.614415 | 0.018447 |
| opening | small | with | 3.869364 | 0.359349 | 3.577695 | 1.601348 | 0.119747 |
| opening | 1080p noise | without | 25.076431 | 3.963809 | 20.514639 | 4.111019 | 0.048803 |
| opening | 1080p noise | with | 24.939800 | 4.090970 | 21.392554 | 3.961814 | 0.155219 |
| gameplay | small | without | 0.468969 | 0.353311 | 3.575231 | 1.540551 | 0.018958 |
| gameplay | small | with | 0.480168 | 0.351345 | 3.509461 | 1.597104 | 0.119446 |
| gameplay | 1080p noise | without | 17.594866 | 4.207234 | 20.798822 | 4.181917 | 0.035793 |
| gameplay | 1080p noise | with | 17.682632 | 4.052677 | 21.156790 | 4.069692 | 0.158964 |

### 8.3 cloud同次0aca/WIP，单位ms

| mode | 图像家族 | cycle | 0aca detector生产 | WIP detector生产 | 0aca evidence_ui | WIP evidence_ui | WIP完整边界 | 保守WIP倍数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| opening | small | without | 0.356484 | 1.109132 | 0.913755 | 1.653794 | 9.315868 | 1.048481× |
| opening | small | with | 0.349705 | 1.092087 | 0.945522 | 1.728995 | 9.363279 | 1.084149× |
| opening | 1080p noise | without | 0.298109 | 1.596269 | 3.607779 | 4.556855 | 55.063849 | 1.491401× |
| opening | 1080p noise | with | 0.298289 | 1.514970 | 3.537515 | 4.529094 | 54.083751 | 1.372075× |
| gameplay | small | without | 0.377835 | 1.095234 | 0.947891 | 1.747576 | 6.212857 | 1.052667× |
| gameplay | small | with | 0.359560 | 1.213652 | 0.941812 | 1.693687 | 6.071280 | 1.135225× |
| gameplay | 1080p noise | without | 0.355544 | 1.546337 | 3.473495 | 4.533545 | 48.274106 | 1.387906× |
| gameplay | 1080p noise | with | 0.323026 | 1.538405 | 3.602053 | 4.711766 | 49.101943 | 1.384509× |

Cloud失败分类为生产detector8、uncropped4、evidence_ui8、full-no-regression5，合计25/48。完整边界只有opening/worst/with和gameplay/worst两个branch通过。

### 8.4 Windows暖态p95，单位ms

| mode | 图像家族 | cycle | C3 detector生产view | C3 detector uncropped | C3 evidence_ui | C3完整边界 | 同次0aca完整边界 | 完整边界门 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| opening | small | without | 2.208700 | 2.170900 | 3.228900 | 20.241800 | 21.506100 | PASS |
| opening | small | with | 2.190300 | 2.163700 | 3.300800 | 21.583500 | 20.422500 | BLOCK |
| opening | 1080p noise | without | 1.696600 | 1.566300 | 6.642500 | 134.177600 | 130.157600 | BLOCK |
| opening | 1080p noise | with | 1.776600 | 1.445700 | 6.618500 | 131.830500 | 132.295300 | PASS |
| gameplay | small | without | 2.123400 | 2.011800 | 2.904300 | 12.321700 | 12.969200 | PASS |
| gameplay | small | with | 2.119800 | 1.992500 | 2.935200 | 13.144400 | 13.401800 | PASS |
| gameplay | 1080p noise | without | 1.851500 | 1.625600 | 6.915300 | 145.340300 | 146.794600 | PASS |
| gameplay | 1080p noise | with | 1.902100 | 1.634800 | 6.983300 | 133.352100 | 137.032600 | PASS |

### 8.5 Windows逐层暖态p95，单位ms

| mode | 图像家族 | cycle | scene/共享解码 | decode_motion_small | crop_view_tracker | evidence_ui | state_and_cycles |
| --- | --- | --- | --- | --- | --- | --- | --- |
| opening | small | without | 7.135900 | 0.760800 | 10.034900 | 3.228900 | 0.048800 |
| opening | small | with | 7.621400 | 0.724600 | 9.995400 | 3.300800 | 0.189100 |
| opening | 1080p noise | without | 42.488000 | 6.029700 | 81.678100 | 6.642500 | 0.073500 |
| opening | 1080p noise | with | 40.112100 | 6.566000 | 80.615400 | 6.618500 | 0.237900 |
| gameplay | small | without | 0.684700 | 0.546700 | 9.402200 | 2.904300 | 0.037000 |
| gameplay | small | with | 0.735000 | 0.595900 | 9.330100 | 2.935200 | 0.171300 |
| gameplay | 1080p noise | without | 35.132900 | 7.106300 | 96.522200 | 6.915300 | 0.076600 |
| gameplay | 1080p noise | with | 33.201100 | 6.212200 | 90.553400 | 6.983300 | 0.259200 |

### 8.6 Windows同次0aca/WIP，单位ms

| mode | 图像家族 | cycle | 0aca detector生产 | WIP detector生产 | 0aca evidence_ui | WIP evidence_ui | WIP完整边界 | 保守WIP倍数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| opening | small | without | 0.666500 | 2.260300 | 1.781400 | 3.053100 | 20.969800 | 1.023362× |
| opening | small | with | 0.671600 | 2.176700 | 1.798200 | 3.098600 | 21.199700 | 0.993791× |
| opening | 1080p noise | without | 0.495300 | 3.429700 | 5.271300 | 8.136600 | 139.858300 | 2.021514× |
| opening | 1080p noise | with | 0.504900 | 3.576100 | 5.495700 | 8.190700 | 129.894300 | 2.012890× |
| gameplay | small | without | 0.640500 | 2.209100 | 1.564100 | 2.941000 | 13.605000 | 1.023312× |
| gameplay | small | with | 0.639800 | 2.110000 | 1.632600 | 3.047700 | 15.213700 | 0.995377× |
| gameplay | 1080p noise | without | 0.498800 | 3.762500 | 5.709900 | 8.266100 | 146.846600 | 2.032136× |
| gameplay | 1080p noise | with | 0.524700 | 3.505900 | 5.963500 | 8.505900 | 146.769400 | 1.843173× |

Windows失败分类为生产detector8、uncropped8、evidence_ui8、full-no-regression2，合计26/48，单样本两种max门均无失败。全部cold/warm三臂p50/p95/max、每阶段分布与每条硬检查保留在各自正式report和audit.json。另提供[cloud CSV](results/frozen-run-d66b103/layer_table.csv)/[完整层表](results/frozen-run-d66b103/layer_table.md)与[Windows CSV](results/frozen-run-d66b103-windows/layer_table.csv)/[完整层表](results/frozen-run-d66b103-windows/layer_table.md)，每平台528行，含样本数、p50、p95、max、mean。scene子层和Eyes层存在包含关系；detector sidecar是另一调用，其p95不能从evidence_ui p95相减来声称其余成本。没有因为Windows某些完整边界通过就豁免绝对detector/evidence失败。

0aca检测器低成本与其M2零候选26/68同时披露，不以基线较低召回作为新代码降质的理由。C1/C3不同运行的耗时只作为各自历史，不由跨轮差值代替同次对照。

## 9. 两平台normal/-O实测毒化副本

Cloud [执行收据](results/frozen-run-d66b103/negative-control-execution-receipt.json) SHA256
`f88fcbdd43fbe8e72d5673ac40335128425293091174a501c33deaeaac01765d`；
Windows [执行收据](results/frozen-run-d66b103-windows/negative-control-execution-receipt.json) SHA256
`1d82e739e99934533fcdd8944ac0dfdf61c53772eb8325aab03e3234ca04c41e`。

每平台都记录完整普通/-O command、同参数解释器optimize0/1、returncode0、gate/raw/result/stdout SHA。四个结果分别为[cloud normal](results/frozen-run-d66b103/negative-controls-normal.json)、[cloud optimized](results/frozen-run-d66b103/negative-controls-optimized.json)、[Windows normal](results/frozen-run-d66b103-windows/negative-controls-normal.json)、[Windows optimized](results/frozen-run-d66b103-windows/negative-controls-optimized.json)。

单999ms负例只改1行并触发`per_sample_total_max`；1.51ms负例改260个warm行并触发`evidence_ui`，两者BLOCK且内部算术一致。它们是声明的实际raw毒化副本，**不是新性能计时**。原C3已BLOCK，故1.51ms不一定使aggregate从PASS新翻成BLOCK；校验要求是精确污染值与指定失败指标成立。原始raw保持不改，合成属性每类每模式200组与实际副本控制分母分别记录。

## 10. C1与C2全部失败历史保留

| 候选/环境 | 冻结代码 | 原实际结果 | 留存目录 |
|---|---|---|---|
| C1 cloud | `a4e6984d8e0c2589c960d0a452ca667bf5a38ae1` | 构建/30套/462/M2通过；性能31/48失败 | `results/frozen-run-a4e6984` |
| C1 Windows | 同C1 | 性能34/48失败，4case出现≥200ms；M2同cloud | `results/frozen-run-a4e6984-windows` |
| C2回归 | `bc624bae8d2b89e9d848940b32cba49dddd24851` | 28/30，普通和-O的G23各失败 | `results/regression-bc624ba` |
| C3 cloud/Windows | `d66b10315a1610f16fdebcd3db332192d1669385` | cloud回归30/30、两平台M2通过；性能25/48及26/48失败 | `results/regression-d66b103`及两平台`frozen-run-d66b103`目录 |

### C1 cloud原正式暖态p95，单位ms

| mode | 图像家族 | cycle | C1 detector生产 | C1 uncropped | C1 evidence_ui | C1完整边界 | 同次0aca | 边界门 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| opening | small | without | 1.263809 | 1.154409 | 1.815131 | 10.173089 | 9.128331 | BLOCK |
| opening | small | with | 1.285762 | 1.199975 | 1.863752 | 9.890533 | 8.958610 | BLOCK |
| opening | 1080p noise | without | 1.243690 | 0.889630 | 4.385141 | 55.187611 | 55.158789 | BLOCK |
| opening | 1080p noise | with | 1.275537 | 0.922958 | 4.356802 | 55.634077 | 55.269200 | BLOCK |
| gameplay | small | without | 1.187778 | 1.090324 | 1.633824 | 5.992548 | 5.352827 | BLOCK |
| gameplay | small | with | 1.182430 | 1.035944 | 1.610630 | 6.132214 | 5.551620 | BLOCK |
| gameplay | 1080p noise | without | 1.169651 | 0.836100 | 4.003572 | 44.449234 | 45.511455 | PASS |
| gameplay | 1080p noise | with | 1.158314 | 0.844392 | 4.067134 | 45.299644 | 45.080071 | BLOCK |

C1生产/uncropped detector各8失败、evidence8失败、完整边界7失败。原注册/raw/negative保留；[C1normal/-O执行收据](results/frozen-run-a4e6984/negative-control-execution-receipt.json)完整存在，不再写成未完成，也不拿它顶替C3收据。

### C1 Windows原正式结果，单位ms

| mode | 图像家族 | cycle | C1 detector p95 | C1 evidence_ui p95 | C1完整p95 | 同次0aca完整p95 | 全部270次max | ≥200ms样本数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| opening | small | without | 3.505000 | 4.833200 | 32.481600 | 28.053700 | 90.350300 | 0 |
| opening | small | with | 3.407000 | 4.997100 | 32.158000 | 28.756900 | 58.834900 | 0 |
| opening | 1080p noise | without | 3.542600 | 10.132900 | 228.161600 | 242.982400 | 1189.417500 | 19 |
| opening | 1080p noise | with | 3.418700 | 10.577400 | 271.283000 | 228.561000 | 382.436400 | 21 |
| gameplay | small | without | 2.981400 | 3.917400 | 18.433500 | 16.174900 | 41.244000 | 0 |
| gameplay | small | with | 3.010100 | 4.003200 | 18.481700 | 16.245800 | 29.798900 | 0 |
| gameplay | 1080p noise | without | 5.368000 | 12.371200 | 250.934600 | 265.125400 | 580.080200 | 30 |
| gameplay | 1080p noise | with | 3.777600 | 13.873900 | 275.407500 | 262.451700 | 623.718700 | 34 |

C1 Windows从`2026-12-05T03:13:09Z`开始，内部benchmark约849.765s、外部process约860.64s，边界不同。证据归档`8ab0ab4e47cd66783ff7221b7c7d9dbcc843cd3c`仅追加19份C1结果，不是新生产候选。

[独立Windows复算](results/frozen-run-a4e6984-windows/independent_windows_audit.md)与[JSON](results/frozen-run-a4e6984-windows/independent_windows_audit.json)完成99509内部一致性检查、0发现；432统计/48检查/8目标从raw重算同值。34失败分类是生产detector8、uncropped8、evidence8、完整边界6、full-max4。四个worst case max **1189.4175、382.4364、580.0802、623.7187ms**，累计**104个**candidate样本≥200ms全部保留；4是case数，不是超限样本数。

C1云/Windows6480配对测量的非计时语义字段相等，M2三臂204行/Compiler/oracle相等，表明该注册输入在NumPy1.26与2.3下语义一致，非所有输入普遍证明。normal/-O毒化收据均完成。99509是内部审计次数，不加进414/462测试分母。

### C2的28/30与C3的更强重验

[C2 summary](results/regression-bc624ba/summary.json)明确28/30，普通/-O G23各退出1，未改成PASS。旧help10字符串与真实grid14/controller14/Coach10的关系不符；C3替换为更强真实链断言，在新冻结SHA重新执行全部30套。C2和C3生产notebook/agent字节相同、冻结测试身份不同，C3没有直接继承C2通过项。

## 11. 历史 M1 / M3 / M5 的独立核算

### M1：旧240帧CPU功能轨迹

59条轨迹严格覆盖帧4..236、步长4；由 `agent[1]-agent[0]` 独立重算得到：

| 指标 | 已核实旧值 |
|---|---:|
| p50 | 26.917900002445094 ms |
| nearest-rank p95 | 45.14069999277126 ms |
| max | 48.773100003018044 ms |
| missed / eligible | 0 / 59 |
| accepted non-skip / nonterminal non-skip | 24 / 23 |

精确中位样本为frame108，agent时间戳[88376.4925127,88376.5194306]；按原二进制float差×1000得到26.917900002445094ms，与附件receipt一致。手写的26.917900002446294不作为独立重算值。

该轮actor为350ms mock、Coach关闭、缺少score reader，`passes_joint_gate=false`。它绑定第2节旧WIP notebook/agent SHA256，不是C3的M1。当前冻结C3的59格重跑：**PENDING，作为下一阶段**。

### M3：旧600秒Survivor Draft seed42

| 指标 | baseline | RTC | RTC−baseline |
|---|---:|---:|---:|
| 轨迹实测行数 | 2857 | 2999 | +142 |
| 由帧号和gap独立复算漏格 | 142 | 0 | −142 |
| 摘要raw score | 2142 | 2054 | **−88** |
| 摘要controller active grids | 2733 | 2807 | +74 |
| Coach摘要调用 / trace事件数 | 91 / 91 | **83 / 82** | 未闭合的一次历史事件差异 |

分数及active-grid值在所附trace中没有可独立重算的字段，报告只核验其摘要一致性与hash。缺格可以由帧号独立重算。RTC缺少的一次Coach事件不能被默默补齐。两个历史agent SHA和feature flags不同；这些数据不代替C的G4四局，不证明新代码分数上升。

### 历史profile的计量范围

附件profile是 `DIAGNOSTIC_ONLY`，每条件5warmup+12timed；small detector/evidence p95为 **2.6096/3.6405ms**，worst为 **5.0327/14.9514ms**。与任务文字中的2.13/3.02ms并非同一可复现记录，不能直接用它们计算新倍数。最终倍数采用本次三臂配对的WIP实测。
forced-tier部分绕过提前返回，只能解释条件阶段成本，不能作为生产总时延。

### M5：离线无路由计划

附件计划是 `offline_plan_only`。独立lane `r21-07`、root `/content/gga-b-r21-07`；共享symlink仅 `prep.json / drive.conf / harness / official / browsers`，禁止 `upstream`、`upstream/o1`、`GGA_O1_DIR` 及旧 `argon-coordinate.py b` 路由。

既定六开关：

| 开关 | 值 |
|---|---|
| `GGA_RTC_PREFETCH` | `1` |
| `GGA_RTC_OPEN_HOLD_FIX` | `1` |
| `GGA_BORROWED_EYES_CTL` | `1` |
| `GGA_EYES_R4` | `1` |
| `GGA_DEFEAT_MODAL_HANDOFF` | `0` |
| `GGA_CONTROLLER_AUDIT` | `1` |

计划内部清单一致；附件未包含四个trusted runner的实际文件、完整bootstrap源文件或warm serving receipt。本轮没有执行该计划或启动路由。warm Cell20、四局durable mirror和部署授权仍为后续发布材料，未假设它们已存在，也未越过本轮GPU/Colab/Kaggle禁令。


## 12. 远端作用域、最终D与自引用

C1已完成独立网络回读。[原130路径收据](results/remote-readback-a4e6984.json)保留；[扩展完整收据](results/remote-readback-a4e6984-complete.json) SHA256为
`94da2390c5cc906ac86e65167339b604416d7f2c1e9194e4f7e6a6ca2083f8ac`。

扩展范围为**130条存续变更路径∪134冻结输入，重叠97，得到167路径/147独立blob**。新增37未修改依赖包括四个o1导出、旧Cells/测试；mode/type/OID/完整字节/SHA256全部一致，封存blob读取0。独立network-only bare clone无local alternates、禁用隐式lazy fetch，只取显式授权对象，没有全仓库walk或push。

这两份旧收据仅证明**不可变C1树**，C1树没有后补results目录，当前AUDIT/CHANGELOG、C3源码也不在其作用域。C3 Windows归档提交`624e40051bfd4cf6ea1b406d17b8fea3ec445647`已经推送并获GitHub分支确认。

随后独立网络回读[完整收据](results/remote-readback-624e400-complete.json)确认该提交的**333条变更路径∪136个C3冻结输入**，重叠99条，共**370路径/293独立blob**，完整字节、mode、OID、SHA256全部一致，封存blob读取0。收据SHA256为`66a381ef9c7484ddef2e99f72de34bd2356f4d82246404b812a8df279396fe57`；37条未修改依赖也已覆盖。可复算的[输入清单](evidence/c3_remote_input_manifest.json)、[原验证脚本](evidence/verify_remote_blobs.py)与[原始fetch日志](results/remote-readback-624e400-complete.fetch.log)一并归档。它证明C3冻结输入及截至该证据提交的全部变更，尚不涵盖之后生成的最终报告字节。

最终核验应覆盖`changed_paths ∪ audit.json.frozen_artifact_blobs`，证明136个C3输入在D不变，再回读最终变更文档和所有正式结果。源码/测试/gate/input/oracle任何变化都不能继续冒用C3实测。最终可以交付可审计的BLOCK结果，不能因此称为CPU_READY。

D自身不能诚实内嵌D的最终提交SHA，因为写入会改变D。`delivery_commit`保持null，由最终对话和远端commit/ref对象给出精确D。若回读收据再追加入仓库，它验证的是此前提交，新的HEAD仍需外部锚定。

## 13. 交付边界与后续任务

最终报告与CHANGELOG、逐行断言迁移、不变量说明及独立复核文件的hash收束于`audit.json.evidence_index`。[操作范围证明](evidence/root_operation_attestation.json)记录本轮只提交/推送授权分支，main没有被本轮操作改动；工作机既有11个无关未跟踪文件的路径仍存在，未读取其内容。此元数据核对不伪称对用户所有无关文件做过逐字节审计。六开关不变；没有封存数据、GPU、Colab或Kaggle操作。

交付只增加报告、正式运行结果和独立核算脚本。136个C3冻结输入在提交前的工作树中逐字节保持，提交后的精确D及其完整`changed_paths ∪ frozen_artifact_blobs`证明由独立后置回读收据给出。`delivery_commit=null`是避免自引用的设计，不允许把任何未经过回读的后续HEAD冒称为已验证D。

新SHA本地M1 59格、真实G4四局及M5暖服务/部署材料仍为下一阶段；旧WIP26.92/45.14/0/59不得改挂C3。代码、测试或任何冻结输入再发生变化，都必须建立新的执行SHA和相应测量。

**当前裁决保持BLOCK：C3 cloud25项、Windows26项正式性能失败都没有被报告整理、其他环境或旧候选数据抵消。**
