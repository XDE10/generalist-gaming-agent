# R21-07 CPU 终审记录：C1 失败，后继 C2 待复验

> **当前裁决：BLOCK。** 冻结候选C1已完成构建闭合、30/30套件与462/462命名检查，以及真实68帧M2；正式性能实测仍失败：两种detector view和evidence_ui均8/8未过硬门，完整感知边界7/8回退。
>
> C1的注册、原始样本和失败报告完整保留。后继C2尚无冻结SHA或正式结果，不继承C1的通过项。C1已推送，130条变更路径／110个blob回读一致；完整冻结artifact并集和最终后继交付仍待验证。机器可读状态见[audit.json](audit.json)。

## 1. 裁决、身份与剩余阻断

| 字段 | 已核实身份 / 当前状态 |
|---|---|
| 当前候选状态 | `FAILED_FROZEN_CANDIDATE_C1` |
| 被测代码提交C1 | `a4e6984d8e0c2589c960d0a452ca667bf5a38ae1` |
| C1 Git tree | `79b4d6109a61c6d0ea5b0b2a5ebc1d979e92f113` |
| 候选entry.ipynb SHA256 | `58fb17523eb7db9c0cda078976a44fe90588cc91799a4c5a6187bad67e2d0239` |
| 候选agent.py SHA256 | `225f569f9710cae3bb77089d1cd22d24a4a2a642664e91eb459f289a8bb7bfd5` |
| Detector物理行数 | **95**；硬上限110与目标95均满足 |
| 本轮交付分支 | `codex/r21-07-m2-closed` |
| 后继C2 | **PENDING：优化后重新冻结，全部硬门重新执行** |
| 交付提交D | 由最终外部收据给出；本文件不伪造自身提交SHA |
| 远端状态 | **C1推送已确认；130条存续变更路径／110个独立blob全部字节一致**。收据覆盖冻结artifact清单97/134项；37项未修改依赖／导出与最终后继交付另待回读 |

当前阻断项：

1. **C1 detector硬门失败。** 生产view p95为1.158314–1.285762ms，uncropped为0.836100–1.199975ms；两类各8/8均未满足严格小于0.80ms。
2. **C1 evidence_ui硬门失败。** 暖态p95为1.610630–4.385141ms，8/8均未满足严格小于1.50ms。
3. **C1全边界不退化门失败。** 8个mode/box/branch组合中7个回退；包括仅0.028822ms的回退也按原严格门判失败，没有容差豁免。
4. **后继C2身份及全部验收待完成。** 代码改变必须产生新冻结提交，不能沿用C1的PASS收据。
5. **最终后继交付与完整冻结artifact并集回读待完成。** C1全部130条变更路径已经核验，不能将其扩大成尚未包含的37项冻结依赖、当前报告或后补results也已回读。

`SPEC_CONFLICT_DELTA22`已由用户明确澄清，不列BLOCK。新SHA的本地M1 59格与G4四局仍是后续阶段；旧成绩不能挂到C1、C2或交付提交。

## 2. 源码谱系、构建与字节闭合

| 身份 | 精确值 / 证据 |
|---|---|
| 原414项基线 | `0aca786d82c85077809b7ad34b66ac287003dd1e` |
| 基线notebook SHA256 | `5dbc53a2cf0b7dd0f8c589f4762ca6c2c50841f1c8166636460bff042d07de64` |
| 历史WIP notebook SHA256 | `23c9ea539d09a9b063e685792c2d669bae078a13431d54e90f18795c38fd16d3` |
| 历史WIP agent SHA256 | `f536566c9e1a0344a4fe55f954da2201acb4f8f9857c2bb61fa38a2bb17d1df3` |
| 附件137行detector原字节SHA256 | `461a990b7ddc9017b60a2e218db3934e8e4bc5245511919a02cc50305bbddf63` |
| C1构建器SHA256 | `1d9e05f3f6aee77fd73812ceaeeba5adaaa1537bc227360e94962f33f56d0290` |
| C1受测源码登记 | [回归registration](results/regression-a4e6984/registration.json)、[性能registration](results/frozen-run-a4e6984/registration.json) |
| C1文件身份索引 | audit.json内134条`frozen_artifact_blobs`；Git blob来自C1树，SHA256来自冻结及准入收据 |

历史WIP按实际notebook/agent字节绑定，没有虚构独立Git提交。冷启动读码过程保留在本轮对话；本报告不伪造事后生成的过去时点阅读记录。

两次干净构建共 **16个生成物逐字节一致**，预冻结收据见[build_reproducibility.json](evidence/build_reproducibility.json)。随后在C1普通和-O正式回归中，[normal构建9项](results/regression-a4e6984/normal/build_attestation.json)、[optimized构建9项](results/regression-a4e6984/optimized/build_attestation.json)均再次通过，包括真实导出一致性、五个导出篡改负例、六开关漂移负例、Cell20 prefix哈希及错误补丁/错误基线拒绝。

`entry.ipynb.patch`从原f0f8910f…notebook应用，`from-0aca786d.patch`从0aca notebook应用，两者结果都与C1 notebook字节一致。独立预冻结收据与C1重复构建检查相互绑定；CPU构建通过不表示Cell20模型或服务启动完成。

| 生成物 | C1 SHA256 |
|---|---|
| `agent_modules/o1_actions.py` | `39ecd6f9299fe16c2eb38aaff7eced0afcad4b0bacf7d69f0e822dab2acd5407` |
| `agent_modules/o1_agent.py` | `fe460c7b0346f99b6c1a19e744d635760bbb7365739d2e76f1a37fcffd34cb10` |
| `agent_modules/o1_perception.py` | `b50ea8ea8a0c5ccf6c5262776e2da2dbb759c833865cc9b29aa4fbd087ed92b8` |
| `agent_modules/o1_pickers.py` | `8438549052faf6f900db2229323dc4a47c27fbf71a41cfb7ed1f5437dda0080c` |
| `cells/cell_20.py` | `a0aba0ee9104b32d407c37b84a46454fba7bcfac91060c688a9c0c366fd454b0` |
| `entry.ipynb.patch` | `6af0a850a793a3fb6fd91a4da918811578b8128d341adc99359ffc35bc1b18f4` |
| `from-0aca786d.patch` | `7de9493affaa3c6a241fd6e0161954aee2a4ad4190c675cd22901403fd6c1c4b` |

原基线文件保持旧身份，变更涉及的notebook源cell仍为6、10、13、15、19、20。四个o1导出及agent均由真实builder产生，不是手工替代版本。

## 3. 准入、封存隔离与真实 M2 判据

已核实的附件入口与结果见 [`evidence/evidence_audit.json`](evidence/evidence_audit.json) 和
[`evidence/evidence_audit.md`](evidence/evidence_audit.md)：

- 原 ZIP ingestion SHA256：`6e3105d9e46ce351fc50fe1e7b54b05fc3be5c760556f37e8baf31701054433a`。
- 原 90 个 ZIP 成员中，89 个受原 SHA256 manifest 约束的成员逐一一致；另一个成员是 manifest 自身。
- 准入 manifest SHA256：`923f0c19f06cabbee94008ca159bd55a1e92442e55e5479210c14ed01924c989`。
- `manifest.candidates`、`snapshots68.rows`、`approved_asset_ids` 与 `source-mapping.frames` 为相同的 68 个唯一 ID；路径、split、准入标志与帧 SHA256 全部绑定。
- 34 场景、每场景两帧；`wild_stress` 10 帧，`replicated_dev` 58 帧。先完成全部正向准入元数据校验，再打开帧字节。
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

### C1正式真实68帧结果：PASS

正式收据：[m2_report.json](results/frozen-run-a4e6984/m2_report.json)，SHA256
`34e50962f8266f607fcfcc805c015a947372df8794c31eac5fa02e3df9b732cf`。

| 项目 | 冻结C1结果 |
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
| 同次三臂零候选计数 | 0aca：26/68；WIP137：2/68；C1：2/68 |

原WIP逐帧计数已在真实crop路径完整复现，历史差异列表为空。C1的其余66帧均产出候选；四张主棋盘帧不再以“仅有候选”替代格心质量。

Cellular补充oracle独立文件为[m2_low_contrast_grid_annotations.json](evidence/m2_low_contrast_grid_annotations.json)，SHA256
`8a2555d1faac1af9d15393105f78d1f9161ba3b4f952d8b3828c60166300219b`。
原四帧oracle的哈希未变。该补充标注仅用于评估，47条内部竖线×39条内部横线围成1748个严格内部格心；两帧图像字节相同，明确只代表**一个独立视觉样本**。没有将游戏ID、标题或oracle坐标带入生产逻辑，也没有发出实际游戏动作。

## 4. D1–D5功能修复、复杂度与C1证明

旧缺陷复现见[defect_reproduction.json](evidence/defect_reproduction.json)。下表的PASS只表示C1功能与语义证据通过；**C1性能仍BLOCK**。

| 缺陷 | 旧问题 | C1已实现与证明 |
|---|---|---|
| D1 | 120×160旧步长1×1，19200工作像素 | 天花板步长使主二维工作图≤64×96，small为60×80；共享一对dv/dh。另用原输入的一维RGB条带恢复单像素/密集格线，200-trial相位、1080p及真实格心门通过 |
| D2 | periodic反复sorted；32峰465次排序，累计5425元素 | 每份gaps只作一次median partial selection和一次线性最长段扫描；不再按所有子区间反复排序；候选≤14，交叉验证张量各轴≤16 |
| D3 | 差分边界错位、固定20支持点 | prefix-zero/+1统一边界坐标，ev[rows−1]/eh[:,cols−1]对应同一边界；边界支持按实际矩形宽高缩放；真实Compiler像素映射及消费链200-trial通过 |
| D4 | q面积缩4倍却用主图面积，12%实效48%；4096桶 | 9-bit >>5 / 512桶；填充面积以实际q尺寸换算；foreground连通组件字段、排序、同面积tie与行边界用4000次/模式对照证明 |
| D5 | 多次中间复制、原证据开销 | 私有只读endpoint复用；完整signed mask保持原值；合法RGB整数非空in-bounds且factor>1用reduce(box)消除大crop副本；等价full-crop/reduce(1)/同尺寸resize去除no-op；阈值翻转0 |

D5的浮点/越界box保留原crop舍入与补边语义，不能无条件强制转整。C1每模式有400次基础resize、800次全crop/同尺寸resize、2400次融合/域外fallback精确对照，以及1800次阈值边界检查。缓存键与只读ownership保持原合同。

实现行数如实披露：`be_ui_candidates=95`、`_be_grid_candidates=114`、`_be_foreground_components=56`。主函数满足95目标；helper没有从报告中隐去。一维条带在原输入上按固定数量采样，强弱网格层共享每个条带的差分；主二维dv/dh仍只计算一次。局部矩形评估以向量化积分和有界峰组合处理。

这些结构消除了已复现缺陷，但没有保证当前CPU成本达标；正式实测已证明C1尚未达到绝对时延和全边界不退化硬门，须由C2继续优化。

## 5. 形式化不变量与测试迁移

详见 [`evidence/invariants_audit.md`](evidence/invariants_audit.md) 和
[`evidence/test_assertion_changes.md`](evidence/test_assertion_changes.md)，最终逐行变更还必须进入 `CHANGELOG.md`。

### 坐标、冷却与有界性

- 候选六元组为 `(cx,cy,x0,y0,x1,y1)`，均为 0..999 的 view-relative 整数，中心包含在候选矩形内。
- ledger 保留完整元组；`CtlState` 和 Coach `UI_BUTTONS` 保留中心；pair/shop 发出的点仍是同一 normalized 坐标，实际像素转换仅由 `Compiler.pix` 完成。
- **现有 cooling 的 35 是 normalized units，不是固定物理像素。** 它按 `(x//35,y//35)` 记录桶，并排除 Chebyshev 桶距离 ≤1 的 3×3 邻桶；某些边界位置最大可排除相距69 normalized units 的候选。审计按这一实际谓词检查，未把它改称精确35px半径。
- pair 的建议生成不消费已发送次数；实际 begin/send 才取得所有权；待结算期间不重复发起；冻结目标、epoch/crop/序号保持；有限 sweep 在“建议最终被发送且 pending 最终结算”的公平性条件下到达 handoff。
- shop 的搜索与候选上限一致；未发送建议不推进 cursor；未知结果无惩罚地继续工作；确认 NO_EFFECT 的 cooldown 使用原精确过期边界；全店冷却时继续工作，不在单次调用内自旋。

上述有界性不等于要求在环境永不发送或永不结算时无条件完成。每个函数调用的有限工作量与跨调用协议的公平性条件应分别报告。

### C1原分母完整保留，追加属性全部实跑

正式汇总：[summary.json](results/regression-a4e6984/summary.json)。独立复算：[independent_count_audit.md](results/regression-a4e6984/independent_count_audit.md)及[JSON](results/regression-a4e6984/independent_count_audit.json)。

| 范围 | normal | optimized | 合计 |
|---|---:|---:|---:|
| 原13套件命名检查 | 207 | 207 | **414** |
| 新M2属性族 | 16 | 16 | **32** |
| 新invariants属性族 | 8 | 8 | **16** |
| 命名检查总数 | 231 | 231 | **462** |
| 套件总数 | 15 | 15 | **30** |

原207个用例名由Git 0aca源码AST静态提取，与两模式报告的名称、数量、顺序完全一致，删除0。11份原套件源码字节不变；仅g23/hotpath更新实现绑定断言，保留真几何召回、严格阈值、工作上界和缓存哨兵。仅重复调用确定性不能代替召回oracle。

每个新增族每模式200组，故 **9600是顶层trial执行数，不是9600个不同seed**。M2每模式16×200个不同seed，两个模式复用；invariants前6族使用固定RNG流各生成200组，其余族按固定逐trial计划。M2全部records哈希可复算，两个模式逐族一致。

每模式的嵌套硬覆盖：600s角落时钟 **333=222 EFFECT+111 NO_EFFECT+0 insufficient**；开关完整 **64/64**；AST **21×240=5040**个恶意程序拒绝、2880合法程序执行；G4固定15组像素和88个阈值样本精确相同；FROZEN_EPS、BIG_CHANGE及G1像素翻转均0。这些数字不重复加进462。

15个optimized命令都含真实-O。checked runner保留测试和fixture的assert，同时候选编译继承解释器优化级别；两类sentinel均生效。独立审计核对568项来源/计数/状态，40份注册源码以及额外4份当前依赖字节一致。额外依赖明确标注为当前回读，没有伪造pre/post收据。

静态论证仍按上述公平性条件限定；synthetic G4套件不是后续四局真实G4，也不是正式性能验收。逐行测试迁移说明见[test_assertion_changes.md](evidence/test_assertion_changes.md)和[CHANGELOG.md](CHANGELOG.md)，最终文档哈希由root收束。

## 6. 用户已澄清且C1已验证的delta边界

用户已明确选择：**保留原严格>22边界，delta22为负例，delta23–33逐值100%召回。** 原文字对delta22的相反要求仅保留为问题发现历史；`SPEC_CONFLICT_DELTA22`状态为`USER_CLARIFIED`，不是当前BLOCK项。

C1 normal/-O的新M2单按钮、双按钮、跨一条内部线三个族，各200组，都同时检查22拒绝及23–33逐值召回。图像几何、dtype、平移及缓存合同的各自族也已执行。用户澄清与测试结果是两项独立证据；两者现均有明确范围。

后继C2若修改代码，仍必须重新执行这些边界测试，不得继承C1的结果。

## 7. C1硬门状态与更高目标

| 硬门 | C1正式结果 |
|---|---|
| 主detector≤110，目标≤95 | **PASS：95行** |
| 两次构建、导出、Cell20、补丁闭合 | **PASS：16生成物；两模式各9项** |
| 原26套/414项 | **PASS：名称和顺序完整保留** |
| 新16 M2族+8不变量族，双模式各200组 | **PASS：总30套/462项，9600顶层trial执行** |
| 68准入真实快照、格心、Cruel | **PASS：2/68；四主棋盘各14真格心；Cruel0/0** |
| detector生产view <0.80ms | **BLOCK：0/8通过** |
| detector uncropped <0.80ms | **BLOCK：0/8通过** |
| evidence_ui <1.50ms | **BLOCK：0/8通过** |
| 每组合完整感知p95≤同次0aca | **BLOCK：1/8通过，7/8回退** |
| 动态计量分母与0%cache hit | **PASS：1080行、6480边界、12960 detector计量、0 hit** |
| 999ms/1.51ms校验器属性，普通/-O | **PASS：每负例每模式200组均拒绝** |
| 实测样本副本毒化 | **PASS：normal/-O均拒绝**；已有完整command、returncode0及同参数解释器optimize0/1执行收据 |
| C1推送及全部变更路径回读 | **PASS：130路径／110blob，0差异，0封存读取**；完整冻结artifact并集及最终后继交付另待验证 |
| 后继C2 | **PENDING：重新冻结并重跑所有门** |

硬门与目标不混用：detector目标<0.35ms、evidence_ui目标<1.15ms、相对同次WIP detector目标至少6×。C1这些性能目标全部未达；本次WIP倍数范围仅 **0.887667–1.306822×**。不能用历史2.13/3.02ms或本次较有利单项抵消硬门失败。

## 8. C1正式毫秒表与失败证据

正式性能报告：[performance_report.json](results/frozen-run-a4e6984/performance_report.json)，SHA256：
`66c9d6332915fd22777cd066170d9771cfc6a3bedd78916fc0e86c26041d782a`。

原始样本：[raw_samples.json](results/frozen-run-a4e6984/raw_samples.json)，SHA256：
`59e9ea0bad1a115363a260d1b21672823852fb6e432734393814dd59120e7152`。原始失败数据不覆盖、不修剪、不挑选重跑；C2必须写新的冻结目录。

### 暖态p95，单位ms

| mode | 图像家族 | cycle | detector生产view | detector uncropped | evidence_ui | 完整边界C1 | 同次0aca边界 | 完整边界门 |
|---|---|---|---:|---:|---:|---:|---:|---|
| opening | small | without | 1.263809 | 1.154409 | 1.815131 | 10.173089 | 9.128331 | BLOCK |
| opening | small | with | 1.285762 | 1.199975 | 1.863752 | 9.890533 | 8.958610 | BLOCK |
| opening | 1080p noise | without | 1.243690 | 0.889630 | 4.385141 | 55.187611 | 55.158789 | BLOCK |
| opening | 1080p noise | with | 1.275537 | 0.922958 | 4.356802 | 55.634077 | 55.269200 | BLOCK |
| gameplay | small | without | 1.187778 | 1.090324 | 1.633824 | 5.992548 | 5.352827 | BLOCK |
| gameplay | small | with | 1.182430 | 1.035944 | 1.610630 | 6.132214 | 5.551620 | BLOCK |
| gameplay | 1080p noise | without | 1.169651 | 0.836100 | 4.003572 | 44.449234 | 45.511455 | PASS |
| gameplay | 1080p noise | with | 1.158314 | 0.844392 | 4.067134 | 45.299644 | 45.080071 | BLOCK |

### C1逐层暖态p95，单位ms

| mode | 图像家族 | cycle | scene/共享解码 | decode_motion_small | crop_view_tracker | evidence_ui | state_and_cycles |
|---|---|---|---:|---:|---:|---:|---:|
| opening | small | without | 4.238206 | 0.418386 | 4.117168 | 1.815131 | 0.019819 |
| opening | small | with | 3.681837 | 0.404195 | 4.147062 | 1.863752 | 0.125194 |
| opening | 1080p noise | without | 25.734122 | 4.208692 | 22.286282 | 4.385141 | 0.029965 |
| opening | 1080p noise | with | 24.675954 | 4.286557 | 23.037776 | 4.356802 | 0.172755 |
| gameplay | small | without | 0.451514 | 0.305570 | 3.726744 | 1.633824 | 0.017696 |
| gameplay | small | with | 0.462170 | 0.319961 | 3.725753 | 1.610630 | 0.119977 |
| gameplay | 1080p noise | without | 17.114514 | 3.890835 | 20.205701 | 4.003572 | 0.030435 |
| gameplay | 1080p noise | with | 17.417930 | 3.953818 | 20.684874 | 4.067134 | 0.164802 |

每层的p50/p95/max及cold/warm统计均保留在正式报告；audit.json也列出C1每个warm阶段的完整统计。**完整边界p95来自逐样本总耗时，不能相加各层p95。**

三臂为0aca、WIP137、C1；每mode/box/branch有10 cold和260 warm，全保留。原small JPEG为320×240，uncropped view为120×160；worst为1920×1080动态白噪声。540个唯一JPEG按预登记计划在模式/分支/三臂之间复用以形成配对，共1080输入行；这不是cache命中，报告实际0 hit。JPEG生成/编码在计时区间外；主计时不使用detector instrumentation wrapper。

p95使用nearest-rank `sorted[ceil(0.95*n)-1]`。48个硬检查中31个失败：生产/uncropped detector各8项、evidence_ui8项和full-no-regression7项；单样本200ms保护的两类检查各8项仍通过，不能抵消p95失败。

实测样本副本负例现已有[normal结果](results/frozen-run-a4e6984/negative-controls-normal.json)与[optimized结果](results/frozen-run-a4e6984/negative-controls-optimized.json)。两者均绑定C1，均声明输入不是synthetic fixture；单999ms修改1行并触发`per_sample_total_max`，1.51ms修改260个warm行并触发`evidence_ui`，两种负例均BLOCK且算术一致。root已明确确认分别以普通和`python -O`执行，**不再把optimized执行写成未完成**。

两份结果JSON逐字节相同，SHA256均为`2468cf04010a284682f9dcee0f84c27b095c2c43bf0f5b5af3748c3fcf5d98c9`；不能仅凭这两个文件名推断运行模式。现已有独立[negative-control-execution-receipt.json](results/frozen-run-a4e6984/negative-control-execution-receipt.json)，SHA256为`1da146bdbfaf0bb9cc3cb7a21f6ee0afb84d14f1d39d6af99db9770a9b5e3a11`：分别记录完整普通与`-O`命令、returncode均0、同参数解释器优化级别0/1，以及gate/raw/result/stdout哈希。

静态回查gate SHA256=`5a951e2fe26d477b261c20d452979392d98298fa5a800ab615d4d209119f350e`、原raw SHA256=`59e9ea0bad1a115363a260d1b21672823852fb6e432734393814dd59120e7152`均匹配冻结C1；[normal重验结果](results/frozen-run-a4e6984/negative-controls-normal-reverified.json)和[optimized重验结果](results/frozen-run-a4e6984/negative-controls-optimized-reverified.json)的哈希与执行收据一致。旧结果和[最早普通模式收据](results/frozen-run-a4e6984/negative_controls.json)均保留，没有覆盖或伪加模式字段。**C1两个模式的实测raw副本负例及其模式执行收据均已完成。**

原C1本就BLOCK，这些收据证明指定毒化触发了指定失败指标，不证明原性能达标。普通/-O每类200组的合成validator属性已通过，和实测raw副本控制的分母与来源继续分别记录。

环境：Python3.12.16、NumPy2.3.5、Pillow13.0.0、CPU组件helper。SDK动作交付、完整Agent.step调度、Actor/Coach推理、GPU、暖Cell20服务及真实比赛成绩不在本计量边界中。

## 9. 历史 M1 / M3 / M5 的独立核算

### M1：旧240帧CPU功能轨迹

59条轨迹严格覆盖帧4..236、步长4；由 `agent[1]-agent[0]` 独立重算得到：

| 指标 | 已核实旧值 |
|---|---:|
| p50 | 26.917900002445094 ms |
| nearest-rank p95 | 45.14069999277126 ms |
| max | 48.773100003018044 ms |
| missed / eligible | 0 / 59 |
| accepted non-skip / nonterminal non-skip | 24 / 23 |

该轮actor为350ms mock、Coach关闭、缺少score reader，`passes_joint_gate=false`。它绑定第2节旧WIP notebook/agent SHA256，不是最终C的M1。后继最终被测SHA的59格重跑：**PENDING，作为下一阶段**。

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

## 10. 失败候选、后继冻结与证据提交

C1的所有结果继续绑定`a4e6984d8e0c2589c960d0a452ca667bf5a38ae1`。其功能PASS不能代替性能PASS，也不能在C2代码变动后继续当作C2实跑证据。后继C2必须先形成新的精确40位冻结SHA，并在同一提交上重做构建、原26/414及新增属性、真实M2和完整动态性能。

若后继某个冻结提交最终通过全部本轮门，证据交付提交D只能追加结果和报告，并逐文件证明该最终被测提交到D的生产、构建器、测试、validator、输入和oracle字节不变。旧C1失败目录作为明确历史保留，不与后继成绩混同。

D的最终提交SHA不能写进D自身的文件形成伪自引用。`delivery_commit`继续为null，通过最终对话和远端commit对象给出。需要在仓库保存回读收据时，可用后续证据提交记录已验证父提交；当前HEAD仍由外部收据锚定。

连接已恢复，root确认C1已推送至授权分支。新的[remote-readback-a4e6984.json](results/remote-readback-a4e6984.json)（SHA256 `8f5c40638d0169109b0d9ada9af18180c7988b1365062e74f3648aee1f400900`）记录fresh network bare partial clone、无local alternates、显式授权对象获取及逐blob字节比较：**130个路径、110个独立blob，全部一致，0封存blob读取**；旧`from-5fcdf1a.patch`删除也得到确认。

本次独立静态核对证明：收据130个路径恰等于`0aca786d → C1`全部存续变更路径，既无缺项也无额外项；每条mode/type/OID以及110个本地冻结C1对象的size/SHA256均与收据一致。该动作是本地收据核验，没有冒充子代理重新进行了网络回读。

**作用域必须精确：** 这份收据覆盖68张准入快照，也覆盖C1提交当时的报告快照；但134项冻结验收artifact清单中只有97项在变更路径集合内，另外37项（包括四个`o1_*.py`导出、未修改Cells及旧测试/依赖）尚未包含在这份收据中。当前更新的AUDIT/audit.json与后补正式results也不在该C1收据内。root将扩展为“变更路径 ∪ 冻结artifact清单”，最终C2/D仍须独立回读；不能把C1旧报告字节的回读当作当前或后继报告的交付完成。

新SHA本地M1 59格和G4四局仍需后续执行，绝不将旧WIP的26.92/45.14/0/59改挂到任何新提交。

## 11. 根代理后续需完成的字段

1. **C2新身份与全门收据：** 精确SHA/tree/源blob清单、新构建与patch闭合、原26/414+新增完整回归、新M2和新性能；不得在C1字段上静默换名。
2. **后继正式性能：** 新注册、全部raw样本、8组合分层p50/p95/max、0 hit及完整warm分母、同次WIP加速倍数、同次0aca全边界不退化，实际validator结论。
3. **实测样本副本控制：** C1普通与-O的结果和完整模式执行收据已完成并保留；后继还须执行自己的999ms、1.51ms负例，保持合成属性与实测副本口径分离。
4. **最终文档收束：** 合并正在更新的CHANGELOG/invariants_audit并刷新文档hash；保留C1全部原始失败与本次独立计数证明。
5. **远端交付：** C1全部130条变更路径／110blob回读已完成；补齐尚未包含的37项冻结artifact并集，再独立核验最终C2/D代码、结果和报告的完整交付范围及外部SHA收据。
6. **最终被测代码→交付D证明：** 只对最终实际通过的冻结代码声明源字节不变；root汇总main保护、已有工作保留和操作范围。
7. **下一阶段：** 新SHA M1 59格、G4四局及M5 warm服务/部署收据在各自实跑前继续PENDING。

**当前明确结论仍为BLOCK：C1性能硬门失败，后继C2尚待冻结和复验。**
