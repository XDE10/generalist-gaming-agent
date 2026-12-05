# R21-07 最终 CPU 审计

> **模板状态：PENDING。当前裁决：BLOCK。**
> 本文件已经区分已核实的历史证据、实现审查、待冻结的代码身份和待执行的新 SHA 验收。
> 所有新候选的计数、耗时、构建和远端验证项目，在实际收据产生前保持 PENDING。
> 更新本报告时必须同时更新 [`audit.json`](audit.json)，保留失败记录和尚未满足的规格。

## 1. 裁决与精确身份

| 字段 | 当前值 / 待填内容 |
|---|---|
| 最终裁决 | **BLOCK — 尚无同一冻结代码 SHA 的完整验收；delta=22 合同已由用户澄清** |
| 被测代码提交 `tested_code_commit` | **PENDING：填写完整 40 位冻结 SHA C** |
| 被测代码树 / 受测文件清单 | **PENDING：填写树 SHA、逐文件 Git blob SHA 与 SHA256 清单路径** |
| 实际候选 `entry.ipynb` SHA256 | **PENDING** |
| 实际候选 `agent.py` SHA256 | **PENDING** |
| 交付分支 | `codex/r21-07-m2-closed` |
| 证据交付提交 `delivery_commit` | **在最终外部收据中记录 D；本文件不伪造其所在提交的自引用 SHA** |
| 生产/官方榜单发布授权 | 本轮范围为 CPU 实现、验证与交付；未运行 GPU、Colab 或 Kaggle |
| 下一阶段 | 新 SHA 的本地 M1 59 格与 G4 四局，仍需重跑 |

只有全部本轮 CPU 硬门及用户已确认的阈值合同通过、且报告没有未声明豁免时，才可把 CPU 裁决改为
`CPU_READY_FOR_M1_RECHECK_AND_G4`。该状态明确保留下一阶段 M1/G4 重跑，不表示已有新 SHA 的游戏成绩、模型服务收据或 Kaggle 分数。

当前阻断项：

1. `PENDING_CODE_FREEZE`：精确被测代码 SHA 与受测 blob 清单尚未填入。
2. `PENDING_BUILD_ATTESTATION`：两次干净构建、全部导出与补丁字节闭合尚未录入。
3. `PENDING_FULL_REGRESSIONS`：冻结 SHA 上原 26 套 / 414 项及新增属性套件尚未录入。
4. `PENDING_M2_REAL_CELLS`：冻结 SHA 上 68 帧、真实内部格心与 Cruel Mines 全零尚未录入。
5. `PENDING_EXCLUSIVE_PERFORMANCE`：冻结 SHA 上配对动态计时及普通 / `-O` 毒化控制尚未录入。
6. `PENDING_REMOTE_BLOB_READBACK`：交付提交推送后的全部授权交付 blob 回读尚未执行。

## 2. 源码谱系与历史证据身份

| 身份 | 精确值 | 可证明的范围 |
|---|---|---|
| 414/414 历史基点 | `0aca786d82c85077809b7ad34b66ac287003dd1e` | 冻结旧源码与旧回归基点；新代码仍需完整重跑 |
| 基点 notebook SHA256 | `5dbc53a2cf0b7dd0f8c589f4762ca6c2c50841f1c8166636460bff042d07de64` | 从上述 Git commit 的实际 notebook 字节获取 |
| 重建的历史 WIP notebook SHA256 | `23c9ea539d09a9b063e685792c2d669bae078a13431d54e90f18795c38fd16d3` | 与附件 M1/M2/profile 的旧 notebook 身份一致 |
| 附件 WIP agent SHA256 | `f536566c9e1a0344a4fe55f954da2201acb4f8f9857c2bb61fa38a2bb17d1df3` | 旧 M1 receipt 的导出身份 |
| 附件 137 行 detector SHA256 | `461a990b7ddc9017b60a2e218db3934e8e4bc5245511919a02cc50305bbddf63` | 原缺陷复现源文件，保留原字节 |
| 新代码冻结 SHA | **PENDING C** | 本轮所有正式新结果必须指向它 |

原 WIP 以 notebook/agent 的 SHA256 进行字节绑定；本报告没有为其虚构一个独立 Git commit。
历史 WIP notebook 保存在 [`evidence/wip-23c9ea-entry.ipynb`](evidence/wip-23c9ea-entry.ipynb)，用于同次三臂对照。
新构建的直接 predecessor 和 `from-0aca.patch` 应明确绑定 `0aca786d`；旧历史快照保留用于既有回归，不得因为增加新 predecessor 而改变原测试分母。

冷启动与源码阅读收据：**PENDING：补入此次读取/构建源码清单、版本及哈希**。
消费者独立审查另见 [`evidence/invariants_audit.md`](evidence/invariants_audit.md)。其中的中间候选通过记录保留其原范围，不自动升级为最终 C 的结果。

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

## 4. D1–D5：复现、实现意图与新 SHA 验收状态

缺陷复现文件：[`evidence/defect_reproduction.json`](evidence/defect_reproduction.json)。

| 缺陷 | 已核实的旧行为 | 新实现必须满足的条件 | 最终 C 状态 |
|---|---|---|---|
| D1：无有效降采样 | 120×160 上旧步长 1×1，共 19,200 工作像素 | `(H+63)//64`、`(W+95)//96`；二维工作图 ≤64×96；120×160 得到 60×80；单像素网格的采样相位不能造成召回损失 | **PENDING** |
| D2：周期段反复排序 | 8/16/32 个峰对应 21/105/465 次排序；32 峰累计排序 5425 个元素 | 周期峰扫描按 K 线性推进；无对每个子区间重复排序；确定性的最长合法段和并列规则 | **PENDING** |
| D3：坐标/支持度 | 差分行列下标均缺边界坐标恢复；工作宽 16 时固定最少 20 支持点不可满足 | 行、列使用统一边界坐标约定；支持度随实际工作宽高缩放；输出和消费者之间不重复偏移 | **PENDING** |
| D4：面积/量化 | 44×80 主体的 q 为22×40，却按大图面积判填充；12% 有效成48%；4096 桶 | 9-bit `>>5`、512 桶；填充像素数与实际 q.shape 同量纲；奇数尺寸按真实样本数处理 | **PENDING** |
| D5：证据开销 | 同一次观察的像素被多次拷贝；`reduce(1)` 多出中间副本 | 一个私有只读 endpoint snapshot；保留 mutation isolation；完全相同的 evidence resize、mask、因果判定和零阈值翻转 | **PENDING** |

现有实现审查还提出并修复了两个独立消费者反例，最终结果仍须在 C 上重跑：

- 生产缓存的像素 fallback 必须把 shape/dtype 纳入身份；相同字节的不同形状数组不能互借候选。
- 默认及显式角色的邻接配对不能按固定 35-unit pitch 合并不同格点或跨过可见邻格；检测器的有上限抽样也须保留实际相邻候选，消费者不凭空补齐未见格子。

最终 detector 的物理行数、共享 `dv/dh` 调用次数、额外一维采样及其复杂度说明：
**PENDING：填写冻结源码的实测行数和精确实现；不要把此处的实现意图当作证明完成。**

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

### 保留原分母，追加新验证

原分母仍是 **13 套 × 普通/-O = 26 套，207 named checks/模式，共414项**。
新增 M2 12 个 property families 和 invariants 6 个 families，每个 family 每模式至少200个固定种子。
最新完整 runner 的预期总分母因此是 **30 套 = 原26 + M2两套 + invariants两套**；预期 named checks 为462项。最终必须以实际报告核对，不能用新增总数替代原414项的完整保留。

`test_assertion_changes.md` 中28套的叙述记录了仅加入M2时的中间状态；最终总数必须包含后续加入的两套 invariants。
333/333角落时钟、64/64开关矩阵及5040 AST逃逸检查属于原套件内的独立覆盖量，不与414直接相加。

允许替换的是旧 `40×56` 画布和 allocation-pass 等实现绑定断言。替代义务是更强的当前语义：真实双向差分调用、规定尺寸上界、缓冲区不别名、真矩形/真格心、确定性、生产缓存等价及严格/放宽路径行为。
仅有“重复调用相同”不足以替代旧召回断言。零候选的恒定函数必须被新真值 oracle 拒绝。

## 6. delta=22：用户已明确澄清的阈值合同

本轮文字同时提出：

1. 保留 `0aca786d` 的全部零阈值翻转断言；原 G23 对同一 low-contrast fixture 明确要求 **delta=22 拒绝、delta=23 接受**，对应严格 `>22`。
2. 低对比按钮 **delta 22..33 全部100%召回**。

两者原先对相同 delta=22 图像要求相反输出。**用户已在本轮对话明确选择保留原边界：delta=22 为负例，delta=23..33 逐值要求100%召回。** 这是用户对当前验收合同的明确澄清，不是审计者自行缩减召回要求。

据此，`SPEC_CONFLICT_DELTA22` 的状态为 **USER_CLARIFIED**，从 BLOCK 清单移除。既有严格 `>22` 断言保持，新增测试须同时证明22负边界、23..33各对比度的单/双按钮及跨内部水平线召回。该合同的**最终C实跑状态仍为PENDING**；用户明确规格并不替代测试结果。

追溯依据：用户在当前任务中对阈值选择的明确答复，主集成代理已转达并确认；最终报告可补入该答复的对话引用。此前审查文件保留原冲突的发现过程，本节记录其已被最新用户指令消解。

## 7. 同一冻结 C 的硬门验收表

| 硬门 | 预登记要求 | 实际收据 / 本轮结果 |
|---|---|---|
| detector 行数 | ≤110，目标≤95；记录物理行数 | **PENDING** |
| 干净构建一/二 | notebook、agent、四个 o1 导出、Cell20 与补丁100%字节一致 | **PENDING** |
| `git apply` | 从0aca predecessor应用补丁后与候选导出逐字节一致 | **PENDING** |
| 原回归 | 26/26套、414/414 named checks；普通及-O | **PENDING** |
| 原嵌套覆盖量 | 333角落时钟、64开关矩阵、5040 AST逃逸、零阈值翻转 | **PENDING** |
| 新M2属性 | 12 families，每family每模式≥200 seeds，100%成功 | **PENDING** |
| 新消费者/证据属性 | 6 families，每family每模式≥200 seeds，100%成功 | **PENDING** |
| 真实M2准入 | 固定68帧逐帧hash，零封存读取 | **PENDING：新C正式重跑** |
| 真实M2零候选 | ≤5/68，目标≤2/68 | **PENDING** |
| 真实M2格心 | Mines/Gomoku四帧各≥3个不同真实内部格心 | **PENDING** |
| Cruel Mines | 两帧各零候选 | **PENDING** |
| detector生产view/uncropped | 两种view暖态p95均严格<0.80ms，目标<0.35ms | **PENDING** |
| evidence_ui | 暖态p95严格<1.50ms，目标<1.15ms | **PENDING** |
| 全感知边界 | 每mode/box/branch的新候选p95≤同次0aca p95 | **PENDING** |
| 动态/缓存 | 每case10cold+260warm全保留，主路径与sidecar 0%命中 | **PENDING** |
| 性能负例 | 单999ms及1.51ms污染在普通/-O由真实validator拒绝；每项≥200seed属性验证 | **PENDING** |
| 模块通用性、六开关、操作范围 | 无标题/ID/URL/特定文字/颜色/布局生产特化；既定六开关；无GPU/Colab/Kaggle | **PENDING：最终差异及操作收据汇总** |
| 推送和远端回读 | 正确分支；每个授权交付blob回读匹配；main和既有工作保护 | **PENDING：提交后执行** |

### 严格门与更高目标分别报告

| 指标 | 硬门 | 更高目标 |
|---|---|---|
| detector miss p95 | `<0.80 ms` | `<0.35 ms` |
| evidence_ui p95 | `<1.50 ms` | `<1.15 ms` |
| detector加速倍数 | 不能替代绝对门或全边界不退化门 | 相对本次WIP臂≥6×，争取10× |
| 零候选帧 | `≤5/68`，仍须真实格心/Cruel门全过 | `≤2/68` |
| 行数 | `≤110` | `≤95` |

目标未达到时必须报告实际差距。绝对门、全边界不退化门、召回门或源身份门失败，裁决保持 BLOCK。

## 8. 新毫秒表与计量边界

**PENDING：以下新结果必须从最终 C 的同一预登记原始样本复算，禁止填入旧 profile 数字。**

| mode | 原始图像家族 | cycle branch | detector生产view p95 | uncropped detector p95 | evidence_ui p95 | 全边界新p95 | 同次0aca全边界p95 |
|---|---|---|---|---|---|---|---|
| opening | small | without | PENDING | PENDING | PENDING | PENDING | PENDING |
| opening | small | with | PENDING | PENDING | PENDING | PENDING | PENDING |
| opening | 1080p noise | without | PENDING | PENDING | PENDING | PENDING | PENDING |
| opening | 1080p noise | with | PENDING | PENDING | PENDING | PENDING | PENDING |
| gameplay | small | without | PENDING | PENDING | PENDING | PENDING | PENDING |
| gameplay | small | with | PENDING | PENDING | PENDING | PENDING | PENDING |
| gameplay | 1080p noise | without | PENDING | PENDING | PENDING | PENDING | PENDING |
| gameplay | 1080p noise | with | PENDING | PENDING | PENDING | PENDING | PENDING |

逐层完整 p50/p95/max 与原始样本路径：**PENDING**。阶段为 `scene`（含共享RGB解码）、`decode_motion_small`、`crop_view_tracker`、`evidence_ui`、`state_and_cycles`；detector为独立namespace中的实际生产cache-miss调用，包含cache lookup及检测器本体。

原小图JPEG保持320×240，其uncropped生产view为120×160；主路径保留真实crop，并逐样本记录实际view大小。
worst为每帧独立生成的1920×1080噪声。图像生成/编码在测量区间外，输入字节在三臂之间相同；阶段计时内执行实际生产helper，不注入检测器instrumentation wrapper。

预登记分母：1080输入行、6480完整生产边界、12960 detector miss计量。每case保留10cold和260warm，不裁剪、不补跑挑选。p95使用 `sorted[ceil(0.95*n)-1]`；完整边界p95从每次完整边界耗时复算，不相加各层p95。

范围仍是CPU组件调用。SDK观察/动作交付、完整Agent.step调度、Actor/Coach推理、GPU、真实比赛分数及warm Cell20服务状态不在此计量边界内，必须由后续M1/G4/部署收据分别覆盖。

## 9. 历史 M1 / M3 / M5 的独立核算

### M1：旧240帧CPU功能轨迹

59条轨迹严格覆盖帧4..236、步长4；由 `agent[1]-agent[0]` 独立重算得到：

| 指标 | 已核实旧值 |
|---|---:|
| p50 | 26.917900002446294 ms |
| nearest-rank p95 | 45.14069999277126 ms |
| max | 48.773100003018044 ms |
| missed / eligible | 0 / 59 |
| accepted non-skip / nonterminal non-skip | 24 / 23 |

该轮actor为350ms mock、Coach关闭、缺少score reader，`passes_joint_gate=false`。它绑定第2节旧WIP notebook/agent SHA256，不是最终C的M1。新C的59格重跑：**PENDING，作为下一阶段**。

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

## 10. 冻结代码与后续证据提交：避免提交哈希自引用

本报告采用两个明确身份：

1. **C：被测代码冻结提交。** 包含生产代码、构建器、导出、测试、validator、fixtures、准入输入与oracle。所有正式运行登记C及文件hash；注册后源字节变化导致失败。代码或任何影响结果的测试/输入改变，都必须产生新C并重新完成所需验证。
2. **D：证据交付提交。** 在C运行完毕后，仅加入真实结果、更新报告及必要的证据说明。报告继续声明测试的是C。必须逐文件证明C→D所有被测代码/测试/门/输入/oracle的Git blob和SHA256不变，并审核差异仅为允许的报告/结果路径。新存入结果目录的冻结源码副本必须匹配原受测身份。

提交哈希包含其文件树；若把D的最终SHA写入D自身的文件，修改后的提交就会产生不同SHA。因此：

- `audit.json` 保存完整C、源blob manifest、原始数据hash及本轮结果。
- D自身SHA通过最终对话与远端分支/commit对象给出。文件中的 `delivery_commit` 保持 `null`，并附 `external_post_commit_receipt` 解析说明；不将未知SHA写成已知事实。
- 在D推送后，读取远端的全部授权交付blob并与本地Git blob和SHA256核对。最终对话报告D及这一步的实际完成状态；预提交报告中的该步骤保持明确的 `PENDING_POST_COMMIT`，不会预先宣称成功。
- 若需要在仓库追加回读收据，可使用一个单独证据提交记录其**已验证父提交**。新提交自身仍由外部最终收据锚定，不无限追逐自引用，不把不同SHA的成绩混成同一次测试。

最终交付措辞应为：“**被测代码SHA C；交付SHA D；D仅追加证据，所有受测文件与C完全一致；远端D的授权交付blob已回读核验。**”
不得写成“D已运行全套”而实际只运行C，也不得把历史M1的26.92/45.14/0/59改挂到C或D。

## 11. 最终待填字段

- 完整C与候选/agent/四个o1/Cell20/patch逐文件hash，detector物理行数，两个干净构建收据。
- 普通及-O各套实际退出码、named checks分母、原26/414保留情况，以及每个新增family的200seed结果和失败列表。
- 新M2三臂逐帧结果、四张真实棋盘的唯一格心匹配、Cruel两帧全零、完整68分母。
- 最终预登记性能raw样本与report hash、各case逐层p50/p95/max、0%cache-hit、全部warm分母、WIP倍数、全感知baseline对照。
- 普通/-O真实validator负例收据；阶段状态必须与实际测试对应。
- 补入用户阈值澄清的对话引用；核对22负例、23..33全召回的最终实测，保留 `USER_CLARIFIED` 的规格状态。
- C→D受测blob不变证明、推送后的精确D与外部远端回读收据。

**本模板完成不等于终审完成。最终实测尚未填入的项目全部保持PENDING。**
