# R21-07 M2 变更与断言迁移记录

日期：2026-12-05。审查基点：`0aca786d82c85077809b7ad34b66ac287003dd1e`。交付分支：`codex/r21-07-m2-closed`。

本文件记录生产修复、测试义务及证据边界。精确冻结 Git SHA、该 SHA 的实际结果、逐层毫秒表和最终裁决由同目录 `AUDIT.md`、`audit.json` 及其绑定报告给出。开发期的局部 PASS、附件历史成绩和诊断耗时都不能替代最终冻结门。

## C1 冻结功能结果

已实跑的执行提交为 **`a4e6984d8e0c2589c960d0a452ca667bf5a38ae1`**，notebook SHA-256 为 `58fb17523eb7db9c0cda078976a44fe90588cc91799a4c5a6187bad67e2d0239`。`results/regression-a4e6984/summary.json` 记录 **30/30 PASS_SCOPED**、运行期间源文件无变化；原26套及414命名检查完整保留，新增M2十六族与invariants八族双模式后为 **462** 项。`results/frozen-run-a4e6984/m2_report.json` 记录正式 **PASS、2/68 空候选**；Minesweeper、Gomoku和补充低对比格逐帧均有14个独立匹配格心，Cruel Mines两帧零候选。补充低对比两行只有一个唯一视觉样本，不能重复计算为两种场景。

本文件只据正式收据更新功能结论，未据此宣布性能通过。C1正式 `results/frozen-run-a4e6984/performance_report.json` 已裁决 **BLOCK**，功能通过不能覆盖性能失败；后续优化必须另冻结并保留C1原始收据。新SHA的本地M1 59格与G4四局仍待重跑。下文中间源码、旧7/7或scratch差分均保留原身份，不能冒充C1成绩。

## 1. D1–D5：从复现到修复

缺陷复现的输入和计算见 `evidence/defect_reproduction.json`；附件的 137 行实现 SHA-256 为 `461a990b7ddc9017b60a2e218db3934e8e4bc5245511919a02cc50305bbddf63`。

| 缺陷 | 已复现的旧行为 | 本轮修复及保留的义务 |
|---|---|---|
| D1：零降采样 | `120×160` 输入取 `H//72,W//128` 得到步长 `1,1`，处理 19,200 像素。 | 二维矩形工作图使用 `(H+63)//64,(W+95)//96`；该例成为 `60×80`、4,800 像素。一般有 `ceil(H/ceil(H/64))≤64`，宽度同理不超过 96。测试检查真实梯度数组形状，不能通过跳过图像工作过门。 |
| D2：反复子区间排序 | 8、16、32 个峰分别触发 21、105、465 次 `sorted`，累计排序元素 77、665、5,425；嵌套起止区间还反复扫描增长的 gaps。 | 周期检测从一次 gap 数组、有效间隔和连续 run 求边界，不再对每个起止子区间重复排序。矩形评估用广播和积分计数，候选行列各最多 12 条，矩形矩阵最多 `66×66`。所有备用路径的工作仍计入实际生产耗时。 |
| D3：边界错位与固定支持数 | 差分行 11、19 对应真实边界 12、20；差分列 7、17 对应边界 8、18。宽 16 的工作图永远不能满足写死的支持数 20。 | 积分和 packing 统一使用真实边界坐标，避免漏掉差分下标到边界的 `+1`。边缘支持按候选跨度比例计算，网格还验证跨另一轴的持续支持，不以固定 20 像素作为通用准入条件。 |
| D4：四倍面积错配和 4096 桶 | 二次采样 `q` 的 `22×40` 像素数与一次采样 `44×80` 面积相比；示例框面积被当作 264 而非 66，12% 实际变成 48%。 | blob 面积换算使用真实 `q.shape`，奇数尺寸也不假定恰好四倍。RGB 三通道各右移 5 位，组合为 9 bit、512 桶；颜色只是当前帧的几何/前景统计，不含预置特定颜色。 |
| D5：同一证据端点及无效中间结果多次分配 | `previous`、`idle`、接受动作的 `before`、多个 baseline 终点及 spatial cache 重复复制同一像素；全图 crop、同尺寸 resize、重复 all/set、未超限排序和 mask 临时结果还产生冗余工作。 | `observe` 入场建立一份私有只读端点，替换该函数内的重复快照；相关历史窗口共享它；调用者修改输入不能改写历史。直接 spatial 调用仍防御复制。追加五项精确分配优化，见下文；所有像素、dtype、阈值和历史结果仍以 baseline 差分验证。 |

`EvidenceLedger.mask` 的严格 `>16` 判定不变；一次考虑过的逐通道改写因诊断变慢被放弃。最终版本只在新建的 subtraction 和 maximum 结果上复用 `out`，不写输入。D5 的证据是实际新旧像素、ledger 字段和结算结果逐项比较，不能由“共享内存看似安全”的文字推断代替。

追加的五项 D5 修复各自有明确等价范围：

1. `_evidence_pixels` 在 crop 恰好是完整图像时直接使用原图，保留原 cache key；在 reduction 结果已为 `112×80` 时省去同尺寸 resize。`reduce(1)` 同样省去。C1另在RGB、四个Python/NumPy整数非bool、非空且完全在图内、原factor>1的域中使用 `frame.reduce(factor, box=box)`，消除全尺寸crop副本；浮点/越界box仍走原crop路径，cache key、dtype和最终bilinear语义不变。每模式200 seeds包括800个全图/无crop、1..4倍目标尺寸的对照，另有2,400个真实JPEG/PNG的融合域及fallback逐字节对照；正式报告阈值翻转为0。
2. `_window` 只求一次 `complete`，用 `hashes.count(hashes[0]) == len(hashes)` 代替为内部字符串 digest 创建 set。空窗、缺帧、冲突后的缺口及相同/不同 digest 均与真实 baseline 对照；每 200 seeds 共 5,600 个窗口比较。
3. `_spatial_observe` 只在 raw retention 总量严格超过 24 MiB 时排序并执行原来的最旧帧逐个淘汰；未超限时原循环本来也会在第一项前 break。200 seeds 各测低于、等于、超过边界，共 600 个真实 baseline retention/插入顺序对照，并保留过期、未来帧、冲突及输入变更隔离检查。
4. cooling 为空时直接形成当前 `tuple(buttons)`；非空时仍执行原 35 单位邻桶谓词。该路径复用不可变几何，不能复用历史 cooling 后的输出。
5. `mask` 先构建私有 delta，再原地 absolute；第一层 maximum 也为私有新数组，第二层 maximum 写回它。输出仍为新 bool mask。200 个完整 int16 域、混合 dtype、只读输入与 identity 情况与 baseline 精确比较，包含 `-32768` 的既有整数行为，证明没有误写输入或 dtype/阈值漂移。

`be_frame_hashes` 的强引用 identity cache、可变 buffer 每次重哈希及同帧冲突缺证规则未削弱。上述修改没有获得任何时间豁免，仍须计入最终独占端到端计时。

## 2. 矩形与网格的语义修复

`be_ui_candidates` 对二维工作图只计算一对真实 `dv/dh`，严格与放宽路径共享其幅度。严格比较仍为 `>34`；放宽比较仍为 `>22`。三个足够的严格结果触发提前返回，普通矩形分支的十结果上限与网格候选的十四结果上限分别保留。

矩形扫描使用所有保留边界对的向量组合，积分访问由独立标量 raw-gradient oracle 核对。全局相邻行/列仅在完整支持 mask 相同时合并；每个候选内部按局部连续支持 run 计数。这样，一条内部水平线不会因另一按钮在相邻行出现而被误记为两条，分离的两条内部线仍受负例约束。

候选排序同时处理了两个实际反例：较大的低支持伪框不能抢先压掉真正边框；小按钮的一条内部线也不能因为降低整体支持比例而被半框取代。排名支持量补偿边界样本及允许的一条内部缺口，同等级再按面积排序。计数、百分比准入和 `.75` 排名分界使用整数交叉相乘，消除 `(15/22)*22/20 = 0.7499999999999999` 一类边界误分级。

单像素棋盘线可能落在二维降采样点之间。因此独立网格 helper 检查有限数量的原始 RGB 行列条带，按两轴周期、交叉持续覆盖和局部交点拓扑验证格线；该工作是条带扫描，不扩建另一张全尺寸二维工作图，其耗时必须计入 cache-miss 和完整感知边界。RGB 通道选择避免正负通道变化互相抵消，不依据游戏、标题、文字、URL、预置颜色或固定棋盘布局。

候选选点保留连续的中心格组，再补覆盖点。旧的十四点展平 `linspace` 在 5×5 至 20×20 的 256 种尺寸组合中，有 202 种样本完全不含真实棋盘相邻格；消费者无法凭空补回这些未观测格心。新增性质分别验证真实格内部、细线相位、RGB 极性、标题干扰与连续核的实际邻接。


### 2.1 保持完整候选字节的成本收敛

C1 冻结矩形/前景主函数为 95 行；独立 `_be_grid_candidates` 为 114 行、`_be_foreground_components` 为 56 行。三者及整个调用成本都必须进入冻结构建与性能核算；这些行数不以主函数名掩盖 helper 工作。

- 积分只保留最多十二条被查询的水平/垂直边界。`ev[rows-1]` 的横向 prefix 与原完整积分对应行完全相同；`eh[:,cols-1]` 的纵向 prefix 与原完整积分对应列完全相同。最大 sum 不超过 96/64，`int16` 无溢出。支持数、真实边界的 `+1` 和内部 run 定义不变。
- 四边支持先组成原矩阵谓词的必要条件；只在通过该条件的 `(i,j)` 上评估原 aspect 与内部 run 条件。布尔交集的结合律保证最终候选集合相同；row-major `nonzero` 加同次序过滤保持相同 tie 次序。strong 排名也只对原最终通过的框求值。行列十二条、`66×66` 组合界与全部阈值不减。
- greedy 去重用 Boolean blocked 的第一个 false，严格等同于原顺序遍历后的第一个未屏蔽框；<=35 Chebyshev 距离及十个上限不变。ndarray 直接方法和二维 concatenate 只减少通用 dispatch 与列表往返。
- 前景私有 helper 在实际至多 `32×48` mask、`CTL_CELL=4` 域中以位集算完全相同的八邻接连通分量。左右列掩码阻止跨行 wrap，横向扩张后纵向扩张覆盖斜邻。每轮只增加尚未移除的已占格，故有限终止。多分量继续使用原 tuple-set seed 顺序，保留等大小 tie；单分量直接统计的整数和都远小于 `2^53`，与原 float64 weighted bincount 精确相同。十三个 Blob 字段及14/min3条件不改。

草案 `bccb76b52a54f62c9fa2a663cf834901b15dc115ed4dc0bab6b430ffeed0c77c` 与已做功能差分的 `c2d66d9829ecd8a546bf0b27c5b9137040f9d2795f6d082428f61dd1817951da` 全 AST 相同，仅两处清楚的 early return 合成单行。开发期 4,000 个 mask、408 个合成 detector 输入、按准入逐帧核验的 68 帧生产链与十四按钮子族各200组都通过差分或独立 oracle；68 帧 zero 为2。此记录仍是中间源证据；新增正式第八族和双foreground sentinel现已在C1普通/优化两模式实跑通过，具体收据见 `evidence/invariants_audit.md` 开头。cProfile 仅用于选择需要消除的分配，不提供正式 p95 或性能 PASS。

## 3. 缓存、端点所有权与消费者不变量

### 3.1 缓存身份

旧 fallback 只用 C-order bytes。一个含按钮的 `40×56×3 int16` 图，与相同 buffer 重塑后的 `56×40×3` 图，可以拥有相同 key 而返回不同几何。新 fallback identity 和 production key 均包含 shape、dtype；episode、crop、视觉身份保持在 key 中。`cur.tobytes()` 保持原来的 C-order 语义，同时避免先做一次连续副本。测试要求直接计算、miss、hit 的完整有序输出逐字节相等，hit 还必须重用同一 tuple 且不再进行梯度工作。

缓存合同的前提是 visual identity 真实标识当前不可变像素；伪造或复用无关视觉身份不是合法接口调用。cooling 在当前 observation 中应用，不缓存历史 cooling 后的过滤结果。

### 3.2 实际邻接

原 35 单位 bucket 图同时存在两类真实错误：pitch 70 的稀疏网格 fallback 生成对角/远距离配对；pitch 20 的密集 2×5 网格将可见中间格合并后，从 `(120,220)` 跳到 `(160,220)`，越过 `(140,220)`。

默认配对改为真实坐标的最近可见右邻，缺右邻时取最近可见下邻；完全没有同轴结构时只提出最近已观测点，不宣称推断出棋盘。显式同网格角色路径按真实行列排列 source/target 的并集，生成相邻可见点边，再按角色过滤。原普通 35-pitch 三点语义例保持，最多十四点、十四条默认边、196 个角色组合和 28 个 anchors 的界限不变。

### 3.3 cooling 的精确定义

cooling 中的 35 是 **0..999 归一化坐标单位**，不是物理屏幕像素。键为 `(x//35,y//35)`；当前候选与保留冷却键的 Chebyshev 桶距离不大于 1 时被过滤，即相邻 3×3 桶。因桶内位置不同，被排除点与原点击的单轴距离最多可达 69 个归一化单位。原十决策格到期及每三十格定期 release 的规则未改变；周期 release 可能更早清除。

坐标传递仍为 detector 六元组 → ledger 保留六元组 → controller 原样中心 → Coach 前十项 `(cx,cy,w,h)`。唯一物理像素换算是 `round(crop_origin + normalized*(crop_size-1)/999)`。没有额外缩放或 crop 叠加。该证明是坐标传输证明，不等价于所有视觉提案都适合执行。

### 3.4 循环的界与条件

未实际发送的 pair/shop proposal 不消耗状态；pending 阻止重复发送；unknown 结算可推进但不施加负惩罚。pair 的已接受目标固定，只有归属正确且完成的目标/drag `EFFECT` 能触发一次 end 动作。非空 sweep 的预算固定且单调消费。在“proposal 最终被发送、pending 最终结算”的公平条件下有限结束；不对外部永不发送、永不结算或永无候选的环境承诺无条件终止。

work burst 仍限 1..8。shop `NO_EFFECT` 只冷却该精确命令十五决策格，不污染通用邻桶 cooling；`expiry-1` 仍冷却，`expiry` 即允许。未知结果只推进一次 cursor 并恢复 work。所有商店都冷却时继续 work，不自旋等待。


### 3.5 C1 保留的一处提示文字差异

C1 `agent.py:3133` 的 `BE_HELP` 仍把 `s.ui_buttons` 描述为“up to 10”，实际 `CtlState` 在4056行可透传十四个格候选；Coach在4627–4628行取前十项则是原有明确上限。正式性质已验证实际十四／十的输出范围和中心不变。这是控制器帮助文字落后于实际API的说明缺陷，不能扩写为坐标故障，也不能称文字合同全部一致。性能独占期间未修改冻结源码；若后续另冻执行版本，应同时更正这句帮助文字并绑定新的收据。

## 4. 原 414 项命名检查与套件分母

原 13 套测试计划和顺序保留，每套均运行普通与 `python -O` 两种模式。

| 原套件 | 每模式命名检查数 |
|---|---:|
| rtc | 19 |
| causal | 25 |
| source_identity | 6 |
| build_attestation | 9 |
| g23 | 8 |
| g4 | 13 |
| admission | 39 |
| evidence_gate | 45 |
| legacy_performance_gate | 15 |
| r21_properties | 5 |
| r21_causality | 10 |
| r21_hotpath | 6 |
| r21_architecture | 7 |
| **合计** | **207；两模式 414，26 套执行** |

新增 `r21_m2_properties` 与 `r21_07_invariants` 各两模式，完整 runner 因此执行 **30 套**；`baseline_suites` 仍单列原 **26** 套。当前 M2 有 16 个性质，invariants 有 8 个性质，新增命名检查共 48，完整分母为 **462**，即 `414 + 2×16 + 2×8`。后续只可追加性质并据实际注册更新新增分母，原 414 不变；每性质内部的 200 seeds、14 个按钮子族、64 开关组合及 5,040 AST 逃逸案例不另冒充顶层命名检查。

静态核对确认 G23 原八个 case 名称和顺序、hotpath 原六个 case 名称和顺序完全保留。尤其 `UI_edge_reuse_exact_proposals` 仍保留为同名入口，其报告明确说明不再声称与过时 detector 的输出逐 tuple 相同。原 RTC、因果、600s 角落时钟、64/64 开关矩阵、AST 逃逸和全部非 UI 精确等价义务未因这次迁移删去。保留名称或source本身不等于通过；C1现已按相同冻结身份逐套实跑，原26/26与完整30/30均通过，见正式summary和独立计数审计。

## 5. G23：旧实现绑定断言逐行迁移

旧行号指 `0aca786d` 的 `review-fixes/tests/test_g23.py`，新行号指本轮同路径文件。旧 `40×56` 指固定合成 fixture；旧扫描次数由 `CountingNumpy.zeros` 分配次数间接推断。这里不把“调用几次分配器”当成保留优化后行为的定义。

| 旧行号与义务 | 新行号 | 更强、可执行的语义义务 |
|---|---|---|
| 117–122：`CountingNumpy` 统计 `zeros` | 117–135，尤其 119–124、132–134 | 对真实 `_rgb_abs_max` 的返回数组计数。每调用恰好 vertical/horizontal 两个方向，次序、shape 与 ceiling work geometry 完全一致，且两数组不共享内存。移除分配计数不会允许删除图像计算。 |
| 125–131：`checked_scan` 返回分配计数 | 117–135 | 原始核仍真正执行；包装在 `finally` 恢复。报告值变成真实方向操作数，不能继续称为扫描/分配延时。 |
| 139–140：单/双低对比召回及两个分配 | 143–144 | 原两幅正例和候选数量义务保留；附加每次仅共享一对梯度，不允许 strict/relaxed 重算幅度。 |
| 143–147：一/两个 strict 不得阻止 relaxed 补至三结果 | 147–151 | 原 fixture 与三结果要求保留；真实梯度数仍只能为二。完整外框与穿插按钮还受新增独立真值性质约束。 |
| 155–156：恢复正文，排除顶部 HUD | 159–160 | **语义断言未变**；helper 同时执行真实方向工作检查。 |
| 158–160：delta 22/23 分界 | 162–164 | **语义断言未变**：22 必须为空，23 必须有候选，显式保留严格 `>22`。 |
| 167–168：三个 strict 早返且一次分配 | 169–193；171、182–188 | 原三按钮 fixture 保留；新增逐个真实按钮中心召回、恰好两个真实方向核。`ctl_blobs` 与新 `_be_foreground_components` 都被同一 raising sentinel 包装，并在 finally 恢复；抽取专用 helper 不能绕过禁止 foreground recovery 的原义务。真实 `dv/dh` 的 ndarray 子类记录 `>threshold`，189 行要求恰好 `[34,34]`、没有 `>22`，证明真正跳过 relaxed。 |
| 169–170：缓存统计器与 clear | 194–198 | 改为真实方向核统计；缓存清理及恢复仍执行。 |
| 173–174：冷 miss 非 hit | 201–202、206 | 原非 hit 要求保留；还要求恰好两个梯度且与直接 uncached 完整 tuples 相等。 |
| 175–177：hit 是同一 tuple，无新分配 | 203–206 | 仍要求同一 tuple 对象与 hit 标志；现在要求零额外真实梯度操作，不是零分配的替代解释。 |
| 178–181：visual/crop/episode 各自变化必须失效 | 207–211 | 三个原失效输入全保留；每次必须重算一对真实梯度，且返回与直接计算相同的完整 tuples。 |
| 183：还原统计器、清缓存 | 212–213 | 改为恢复真实核，保留 cleanup；不允许观测包装泄漏到后续 case。 |
| 184–186：allocation 报告字段 | 214–218，尤其 215 | 报告真实方向数、严格阈值序列、新旧 foreground sentinel 名单、cache hit 的额外梯度数；明确不声称这是延迟基准。 |
| 190–215：一条内部横/竖线、两条横线负例、精确四角、十框上限、35 桶去重、0..999 | 222–247 | **所有原断言与 fixture 保留**。新性质只追加覆盖，不能以非空候选取代完整框条件。 |

迁移审查曾发现，仅“三真中心 + 两梯度 + `ctl_blobs` sentinel”仍不能排除偷偷执行 relaxed 后再返回 strict。该缺口已补成上述实际阈值序列检查。独立 mutation 将 `scan(22,22,True)` 插在严格早返之前而保持返回结果不变；普通与 `-O` 均被新检查精确拒绝，真实整数候选则两模式通过。此加强仍位于原同名 case 内，不增减原八项分母。

## 6. r21_hotpath：旧实现等值断言逐行迁移

旧行号指 `0aca786d` 的 `review-fixes/tests/test_r21_hotpath.py`；下表新行号绑定本轮 SHA-256 `8f62bf8e22bafcd12b161c184f181087c87706502fb7d56c92f3471f7df393a3`。修改只针对 `ui_edges`，其余五项功能、原名字、220 trials 和精确像素/阈值对照保持。

| 旧行号与义务 | 新行号与具体检查 | 保留与增强的原因 |
|---|---|---|
| 132–143：固定种子的 220 个随机场景 | 135–148：`SEED+5` 场景源和原生成语句；136：独立 `SEED+6` 真值源 | 原场景 RNG 初始化和每轮生成 AST 完全相同；检测之后没有对原 RNG 的额外使用。新增 clean 图不会改变原 220 输入序列。 |
| 144–146：旧 detector tuple 必须等于新 detector | 149–163：twin 各自真实计算、方向数/shape/非别名 | 每次恰好两个实际方向核；按 ceiling divisor 验证真实 shape、`≤64×96` 和非别名。禁止依靠空输出、全命中或静默跳过获得“等价”。 |
| 同上：仅比较过时结果 | 164–166：immutable tuple、六整数、0..999、bbox 包含中心、至多十四 | 原旧输出会封死本轮要求的真实网格召回；改用输入/输出合同和独立几何真值，而非降低到“能运行”。 |
| 146：精确 tuple 与顺序 | 168：`outputs[0] == outputs[1]` | 对相同/复制像素分别执行的候选必须完整有序相等。报告诚实称确定性，不再声称与旧 detector 几何等价。 |
| 148–149：旧报告宣称 baseline tuple exact | 172–178：独立矩形与严格内部中心 oracle；179–182：准确报告字段 | 新增 220 个必有真控制的正例；空输出或只有假框不能靠确定性通过。M2 与 invariants 再覆盖棋盘、完整框、细线、标题、平移、dtype、cache 与阈值负例。 |
| 150：`UI_edge_reuse_exact_proposals` 注册 | 183：同名 case 继续注册 | 名称和原六项顺序不变，新的报告字段公开迁移后的证据范围。 |
| 原其他五个 case | body 的原精确比较继续执行 | view/crop、blob/track、FFT、summary/evidence resample、`.004/.22` 判断、原薄线反例及单次 RGB decode 都未用“近似”或宽松阈值替代。 |

## 7. 新增性质、校验器与冻结约束

M2 的 16 个性质每项执行至少 200 个显式固定 seeds，记录每个 seed 的 PASS/FAIL；前一个 seed 失败不能吞掉后续分母。涵盖 5..20 格含显式 15/16、单像素线和相位、纯正文标题负例、完整低对比区间边界、内部线、1080p 白噪声/空白/极小/极端比例/多 dtype、非有限数、物理 1..50px 平移、生产缓存逐字节合同、两个性能毒化族、九种 RGB 极性和无关标题/侧边干扰，以及 1080p pitch-3 密集格的有界原始网格路径、低对比强周期格和双阈值共享每次调用的 strip 差分。

invariants 的八项各 200 seeds 覆盖像素与阈值精确性、不可变端点、cache shape/dtype、实际坐标消费链、密/疏邻接及有界循环。第七项包含十四个各 200 seeds 的按钮子族：低对比及单个强对比控制要求完整外框；多个强对比控制可按既有三 strict 早返得到子矩形，但中心必须在真实控制内部。第八项每 seed 运行二十种密度的 mask，共 4,000 次，对实际 baseline `ctl_blobs` 比较全部十三个 Blob 字段及排序，覆盖 24 个相同大小分量在十四上限的 tie 次序、bitset 行边界不相连反例、只读与 strided 输入；不以另写一个同构组件算法充当 oracle。

`999 ms` 和 `1.51 ms` 负例调用实际性能校验器，并用显式异常/条件而非会被 `-O` 删除的 assert。1.51 ms 是 p95 污染，必须修改足够数量的 warm 行跨过 percentile，而非错误地把一个最大值当 p95。旧 legacy performance suite 保留，新 validator 另受属性测试。最终时间接受只依据预登记、0% cache-hit 动态帧、独占实测和同机基线；不能把这些合成负例称为性能成绩。

build 将 predecessor 明确绑定到 `0aca786d` 及其 notebook bytes；所有新增生产 patch 和 detector/helper 都由构建 manifest 绑定，Cell20 保留 emitted-module 身份检查，重复构建和 `git apply` 补丁应由最终门逐字节核验。runner 保留普通/优化双模式、断言执行保护、候选优化 sentinel、运行前后源哈希检查，并支持按精确四十位冻结 commit 校验输入。未满足这些义务不能单凭文档宣布可发布。

## 8. delta 22 的规格对齐：已获用户明确授权

初始要求同时包括“保留全部原零阈值翻转”与“delta 22..33 的 100% 召回”。原 G23 对同一图明确要求 delta=22 无候选、delta=23 有候选。二者对 delta=22 原本不能同时成立。审查明确指出这一反例后，用户在本会话中批准 **22 为负例、23..33 全召回**，该规格冲突已经解除。

本次实现和测试据此保留既有硬不变量：**22 是负边界，23..33 必须全召回**。报告保留初始要求和明确授权的来由，不能把 23..33 写成闭区间 22..33，不能删除原边界测试、改名称隐藏差异，或以别的颜色/布局另造 delta=22 图来声称解决同一反例。delta=22 不再作为未解决 BLOCK 项；实际23..33召回和delta=22拒绝现已由C1冻结测试在普通/优化两模式通过。

## 9. 历史证据和中间结果的边界

附件 M1 从 59 条轨迹独立复算得到 p50 `26.917900002445094 ms`、p95 `45.14069999277126 ms`、0/59 漏格。它绑定历史 notebook SHA-256 `23c9ea539d09a9b063e685792c2d669bae078a13431d54e90f18795c38fd16d3`；附件没有可由这些 bytes 独立绑定的 Git commit。该历史 CPU mock/Coach-off 功能验证不能转写成新 SHA 的 M1，也不是联合正式门。

历史 M3 分开保留 trace 独立计数与 summary 字段：漏格 baseline 142/2999、RTC 0/2999 可由轨迹复算；分数等 summary 指标不能假称 trace 重算。RTC Coach summary 83 次与 trace 82 条的差异继续留在证据中。M5 只确认离线清单和路由禁止项，不声称本轮实际部署、运行四局或启动服务。

附件 profile 明示诊断用途，只有 5 warmup + 12 timed samples，强制 tier 部分绕过生产早返；提示中的 `2.13/3.02 ms` 不能直接从该附件汇总复现。最终提速必须引用同机、同量法实际旧/新测量，不能挑不同机器或相加各子项 p95。

独立开发记录的 `c57bd286…` 按钮核心、`9c122cf9…` 临时 notebook 的 7/7 双模式 PASS，以及 `d2975be08e7267d5e207348165a401acd13dd893274ee87050463fd4e3769d58` 整数核心十四按钮子族各 200 PASS，均为修复过程证据。它们不覆盖最终 helper、build 和全部运行源的冻结组合。C1已统一实跑原26套、新增套件和M2已准入68帧；性能须依据独立冻结收据裁决，M1 59格及G4四局仍明确等待本地新SHA重跑。

六开关保持 `GGA_RTC_PREFETCH=1`、`GGA_RTC_OPEN_HOLD_FIX=1`、`GGA_BORROWED_EYES_CTL=1`、`GGA_EYES_R4=1`、`GGA_DEFEAT_MODAL_HANDOFF=0`、`GGA_CONTROLLER_AUDIT=1`。封存集合、GPU、Colab、Kaggle、main 与外部推理路由均不属于本轮获准工作范围。68 帧只按 `admission-gate-manifest.json` 的正向准入和逐帧 hash 使用；它们的验收结果不外推为封存集成绩。

## 10. 参考证据

- `evidence/defect_reproduction.json`：D1–D4 实际代码/算术反例。
- `evidence/invariants_audit.md`：完整冷读范围、源码行号、坐标/所有权/有限性证明及其条件。
- `evidence/test_assertion_changes.md`：绑定C1的逐行迁移终审，包含strict比较及双foreground sentinel、独立truth RNG、16个M2与8个invariant族；早期28套/十二族只作为历史中间计数。
- `evidence/evidence_audit.md`、`evidence/evidence_audit.json`：68 帧准入、附件历史 M1/M3/M5 独立核算。
- `AUDIT.md`、`audit.json`：精确冻结身份、最终结果、性能毫秒表和放行或 BLOCK 项。

## 11. C2 追加变更：正式门待新 SHA 冻结

本节记录 C1 性能 BLOCK 之后的第二次优化。前文 C1 的提交、哈希、30/30、2/68 和性能 BLOCK 收据保持原身份；它们不是 C2 的结果。**本节完成时，C2 正式全回归、M2 和独占性能门尚待统一冻结实跑，不能宣布 CPU_READY。** 空 PIL 输入 guard 补齐后已经重新完成两次独立干净构建及两份补丁的实际`git apply`字节核验，见 [build_reproducibility-c2.json](evidence/build_reproducibility-c2.json)：16个产物全部相同，两份补丁均恢复同一notebook。其当前notebook SHA-256为`942decfd853e7b40815190f7ae48605eb8ebb09d722215b40483d71b7817a40c`，agent为`422d884de3488e35f63b2f61c16ebad72a590c2dde7d23f00d45814abace82e3`，Cell20为`a9e74e942ea38e0e5c6fcd85c15b61672b14e44e3a9da525018d2c08f1d816f9`。这是冻结前的构建闭合证据；更早的中间bytes不能覆盖它，正式build attestation仍随全套重跑。最终执行Git SHA及双模式成绩由 `AUDIT.md`、`audit.json` 和新注册收据绑定。

### 11.1 网格 helper：相同条带与相同周期峰，减少无效中间结果

C2 `patches/r21_07_ui_detector.py` 中 `_be_grid_candidates` 为 **117 行**、`_be_foreground_components` 仍为 **56 行**、`be_ui_candidates` 仍为 **95 行**。三个函数全部成本仍在原 detector/perception 计时边界内。

| C1 → C2 源码位置 | 精确变更及不变量 |
|---|---|
| `projection` 原14–26行 → C2 14–26行 | 局部 key 从逐元素 Python tuple 改为 `(axis, indices.tobytes())`，并用一次 `dict.get` 取条带差分。索引由内部一维同 dtype 的整数构造产生，同轴、相同字节即相同索引序列；此 key 不对外开放。字典仍每次 helper 调用重新创建，只共享同帧两级对比度的原始差分，不跨帧缓存。 |
| `periodic` 原28–32行 → C2 28–35行 | 先将合法起点写为 `max(1,ceil(start))`，合并原局部峰、相邻比值和起点三个谓词。在内部非负 count 投影中，合法峰必为非零；因此合法范围非零项不足六个时，原“至少六个峰”的必要条件不成立，可精确返回空。并未降低六峰、gap、容差、最长连续 run 或两轴交叉支持要求。 |

独立开发证据 [c2_grid_quality.json](diagnostics/c2/c2_grid_quality.json) 保留2,000组周期函数等价、七个各200-seed网格性质、80个生产 view 与68帧完整链逐字节等价。这些是该 helper 的局部证据；完整集成版本仍须另冻验收。

### 11.2 主函数六项等价优化，所有候选与 tie 次序保持

详细条件证明见 [c2_rect_proof.md](diagnostics/c2/c2_rect_proof.md)；集中证据见 [c2_rect_variant-quality-summary.json](diagnostics/c2/c2_rect_variant-quality-summary.json)。集成的是被验证的95行主函数，函数段 SHA-256（不含末尾换行）为 `0b4669ba6a6a95704d5d4b06f7f38308af60a340c5e7fee0fbf377d9248274c8`，没有把旧C1 helper覆盖回C2。下表行号指C2的 `patches/r21_07_ui_detector.py`。

| C2 行号 | 优化 | 保留的精确语义 |
|---|---|---|
| 193–208 | 先归一化所有中心，仅对 greedy dedup 实际保留的框归一化四边，省去未用 packed 数组。 | 整数中心公式、原顺序、十框 cap 和归一化坐标 `<=35` Chebyshev 去重不变。真实工作边界乘stride严格小于原图尺寸，故原矩形 clip 恒等；foreground 已归一化数据用 `packed=True`，不二次缩放。 |
| 211–219 | 在私有投影和中标记无效边界，stable top-12之后删除不满足最小合法跨度支持下界的行/列。 | **先选12再剪枝，不补位、不减cap。** 被删行对任一合法水平区间的支持均为False；列同理。实际坐标差仍决定局部run起点，所以删除False位置不会错误连接分离支持段。 |
| 224–230 | selected cumsum取消前置零，并用一维端点索引。 | 所有端点至少为1；`I[r+1]-I[l] == J[r]-J[l-1]`，仍包含左右端点，纵向同理。最大计数96/64，int16安全，不引入D3错位。 |
| 231–239 | 将四边支持和原内部run约束编码为有界prefix标签，在一次矩阵谓词中筛选。 | 有效计数0..12与哨兵-16/+16严格分离；strict仍允许0条、relaxed仍允许1条内部支持run。完整行区间×列区间矩阵仍向量评估。 |
| 241–250 | 消去aspect交叉乘法两侧共同正因子999，复用整数dx/dy计算strong等级及面积。 | 没有新增浮点舍入，`.3..9.5`条件、strong优先级、面积和稳定tie次序不变。返回原顺序对应的raw框，交给同义dedup。 |
| 272 | 原foreground全部筛选后若没有新框，直接返回已去重`second`。 | 对自己已保留的有序集合再次执行同一greedy dedup是恒等操作；若有任何foreground框，原合并顺序和完整去重仍执行。 |

同一主函数在普通Python scratch批次通过1,080个输入的完整有序输出差分、68帧manifest绑定完整生产链差分（保持2/68）、加强G23三项、16×200 M2及8×200 invariants。后者包括十四矩形子族各200组和4,000个foreground mask全部十三字段/顺序。G23实际记录仍为 `[34,34]`，strict三框早返不能执行relaxed二维比较或两种foreground sentinel。**这些批次只运行普通模式，没有最终p95；C2双模式全门及整体组合尚待冻结。**

### 11.3 整条感知边界内的精确整数优化与真实反例修复

新增 `patches/r21_07_perception.py`（SHA-256 `161674bcb7ddc60ea7353b39062c0cc450e2656fc3440f3a6c081a23a27c490b`）是构建期源码替换：分别验证既有 `content_box` 与 `CtlTracker._objects` 的唯一位置和前驱函数SHA，在原top-level/原class中替换，不新增runtime wrapper、开关或依赖。所有工作仍在原感知调用边界内。

`content_box` 第31–33行仅在**非空H×W×3 uint8、PIL RGB、`type(CROP_TOL) is int`且0..255**域进入整数快路径。像素是整数、median是整数或半整数，因此原严格 `abs(p-bg)>tol` 与 `p<ceil(bg-tol) or p>floor(bg+tol)`逐像素等价；区间端点在-255..510内，int16无溢出。边框3%、每行列至少2像素、Pillow reduction、crop映射与owned-frame cache均不变。其余dtype、mode、NumPy/bool/float/complex等tolerance保留原int16转换及差分路径。空PIL图的median可能为NaN，故明确排除快路径，保留原返回值及warning类别/消息序列，避免新增NaN转int16告警。

`CtlTracker._objects` 只将最终Blob字段计算向量化，保留原512桶、24色及stable tie、连通分量、每色top12及原tuple-set tie次序、large-object拒绝、每色处理后达到80才停止的原overshoot行为、static计数和geometry-cache内容。当前第134行只在dtype itemsize小于本机intp时进入字段cast快路径；较宽整数保留原Python `int(...)`标量构造。

这个fallback来自真实反例，而非假设：`20×30×3 uint64`中一个3×3红色patch赋值`2**63+32`，原量化仍可产生合法色桶，原float64均值转无界Python int得到`+2**63`；初稿`.astype(intp)`却得到`-2**63`并报cast warning。反例、未守护原稿和修复边界完整保存在 [c2_perception_domain_audit.md](diagnostics/c2/c2_perception_domain_audit.md) 与 [c2-domain-counterexample.json](diagnostics/c2/c2-domain-counterexample.json)。生产uint8/int16继续向量计算，未通过拒绝原本合法大整数来规避差异。

### 11.4 Hotpath新增219个固定域子检查，原分母和随机序列不变

本段绑定C2 `tests/test_r21_hotpath.py` SHA-256 `35f099af9a03532423f76d5bb427c0cfe49fb4af13612202c5c04bcc9df01c8c`。原六个命名case及顺序、原`TRIALS=220`、objects原**220×8**逐字段/历史/static-clock检查完整保留；新增检查附在原 `colour_buckets_components_matches_and_static_clocks` 的details中，不作为新增顶层case。因此计划仍为原414命名检查、完整462命名检查/30套；219个子项不能另加到这些分母。

| C1 → C2 行号 | 新增义务及未放宽项 |
|---|---|
| 无 → 59–70 | `fixed_domain_checks`使用显式raise；比较返回值或异常类型，Blob比较全部slots。`python -O`不会消除这些条件。 |
| 无 → 72–81 | 4个大整型反例；uint64还必须实际产生一个Blob且原RGB字段超过intp上界，防止“fixture未命中”假通过。 |
| 无 → 82–101 | 3个空轴、2个不同空选择路径、8个float32/float64含NaN/±Inf场景。空结果必须为`[]`；原不支持浮点的`TypeError`必须保留。UI detector的浮点支持义务不因此改变。 |
| 无 → 102–119 | 7种PIL mode×2种owned状态×14种tolerance，共196项，使用不同新图防止旧cache满足新调用，比较crop返回值/异常类型。 |
| 无 → 120–136 | 3种空PIL尺寸×2种owned状态，共6项，返回值及完整warning类别/消息序列逐项比较；finally恢复双方tolerance。 |
| 95–115 → 177–197 | 原objects的SEED+1、220个输入、八步状态/历史/static-mask对照不改。 |
| 原116行报告 → 198–207 | 原随机oracle继续由suite参数保持`history/5fcdf1a`；只为新增219项另加载**已pin的`history/0aca786d/entry.ipynb`**并finally清理。0aca已有owned非RGB的RGB转换，5fc没有，因此不能误用5fc来要求删掉既有0aca行为。 |
| 132–182 → 223–273 | UI的SEED+5原220场景及SEED+6独立真值源、真实双梯度/shape/不alias/完整tuple/真实按钮召回断言不改，只有插入新代码导致行号移动。 |

固定域总数为 **219 = 4 + 3 + 2 + 8 + 196 + 6**；普通scratch诊断已对最终守护版本通过，但不是C2正式普通/-O收据。219是固定反例域，不伪称每项各200随机seeds，也不替代既有16+8族的200-seed义务。前一个213项草案未覆盖空PIL的额外cast warning，属于已被219项修订覆盖的中间记录。

### 11.5 帮助文字与冻结边界

`patches/r21_07_evidence.py:171–173` 只将 `BE_HELP` 的 `s.ui_buttons: up to 10`更正为 **up to 14**，使控制器说明符合原本即可透传十四个格候选的实际API。Coach的 `UI_BUTTONS`前十项上限保持不变；没有为更正文案改动坐标、冷却、pair/shop预算或实际候选数。第3.5节的文字差异保留为C1历史事实，在C2源中已修复。

C2主函数、grid、crop/tracker及新测试必须作为同一构建组合重跑全部正式门。所有中间profile、短CPU均值、局部质量PASS和重复预构建均不得替代新冻结身份上的完整结果；本地新SHA M1 59格及G4四局仍待重跑。六开关、68帧逐帧准入、封存集禁读和无外部路由边界全部不变。


## 12. C3：将旧帮助文字断言绑定到实际 14 / 10 坐标链

C2 `bc624bae8d2b89e9d848940b32cba49dddd24851` 的完整 30 套结果是 **28 PASS / 2 FAIL**，运行期间源码零漂移；两个失败均为 G23 `generic_examples` 的旧 `up to 10` 帮助文字。原始失败结果保存在 `results/regression-bc624ba/`，不会回写为 PASS。C3 只升级测试及说明，生产 notebook / agent / 四导出 / Cell20 / builder / detector / harness 均保持 C2 字节；完整 30 套与正式性能仍必须在 C3 冻结身份上执行。


旧行号绑定C2上述旧测试，新行号绑定候选 `3015d5ff…`。

| C2旧位置 | C3新位置 | 更强语义义务与保留范围 |
|---|---|---|
| 99–112：generic导航指导、两段通用示例、真实编译及0..999常量范围 | 99–112 | **原AST逐项相同。** Reset/Credits/Quit/screenshot提示、pair/shop唯一示例、compile和全部坐标断言不删。 |
| 113：仅要求帮助字符串 `up to 10 candidate center pairs` | 113调用，313–315核验 | 改为执行完整 `generic_candidate_bounds`；帮助中必须存在且仅存在一行完整十四候选/0..999声明。数字不从当前检测返回数反推。 |
| 无 | 316–337 | 独立生成15×15棋盘，真实detector恰好十四合法候选；独立格心oracle要求十四不同内部格，不以空输出、框线或重复候选凑数。 |
| 无 | 338–349 | 实际 `_ctl_advice → Agent.step → ledger → Controller.call/CtlState`；view字节、完整boxes及十四中心/顺序逐项保持。仅用普通控制器mem观察真实公开 `s.ui_buttons`，不覆盖候选或状态。 |
| 原first-ten语义另在 `current_coach_request` 已检查 | 350–356追加真实十四来源检查 | 保留原current_coach_request全部AST；新增真实grid来源 `_plan_request` 的唯一UI字段、精确前十中心/宽高，与CtlState逐项一致。 |
| 无 | 357–359 | 实际system prompt包含已核实声明，且构造Coach请求不能改写或截断原十四候选。 |
| 114：generic case报告 | 114–115、360–364 | 保留原报告字段并增加真实十四格、CtlState、Coach前十项和entry path；仍明确不声称真实模型调用或真实游戏mount rate。 |
| 其余13个原函数及8项 `CASES` | 其余函数、367–376的同一注册 | 函数AST与case注册AST完全相同。G23原八个名字及顺序、原414及完整462命名检查分母不变。 |

原严格路径的 `[34,34]` 比较观测、双foreground raising sentinel、缓存逐字节/工作量、低对比delta22/23、内部线、十框矩形cap、方法allowlist及拒绝用例均不改。新helper仅属于测试，不增加生产感知成本或任何性能豁免。


独立预检为普通和 `python -O` 各 8/8；四种真实源码 mutation（CtlState 截十、倒序，Coach 扩十四、中心偏一）在两个模式都触发指定语义失败。这是新增断言有实质约束的证据，不替代正式全套。完整身份、逐行论证及收据见 `evidence/g23-c3-migration.md` 与 `diagnostics/c3/`。

## 13. C3 冻结终审结果：双机性能均 BLOCK

本节替代前两节“正式门待跑”的当前状态，保留那些文字作为变更发生时的历史记录。实际执行提交为 **`d66b10315a1610f16fdebcd3db332192d1669385`**，tree为`7056fb051201dd34937c24c6ce4179b7e1c7f2a5`。C3生产notebook、agent、四导出、Cell20、builder、detector、性能harness与oracle均与C2相同；C3只增加第12节的更强G23语义测试和说明。

### 13.1 同 SHA 实跑的功能、构建与候选质量

- `results/regression-d66b103/`：**30/30 PASS_SCOPED、462/462命名检查**。原26套与414项完整保留；新增M2为16族×200组×双模式，invariants为8族×200组×双模式，共9,600次族执行。同一确定性输入在两模式重复执行，不能称为9,600个互异种子，也不能与462个命名项相加。新增219固定域子检查在两模式均通过，原220×8 tracker更新不变。
- 41个冻结输入在注册、执行前后及C3 Git blob之间完全相同，`changed_during_run=[]`。独立计数与覆盖审计409项全部通过。双模式build attestation均通过；C2两次独立干净构建的16产物与两份真实`git apply`闭合收据仍适用相同生产bytes。
- `results/frozen-run-d66b103/m2_report.json`与`results/frozen-run-d66b103-windows/m2_report.json`：**两平台均PASS、2/68空候选**。四个Minesweeper/Gomoku准入帧均命中14个不同内部格，Cruel Mines两帧为零候选；补充低对比两帧各14格，但只有一个唯一视觉样本。66帧非空不等于66帧全部语义正确，质量主张限于已检查的独立oracle。
- `be_ui_candidates`保持95行；额外grid helper为117行，foreground helper为56行。所有helper仍计入detector与完整感知边界，不把95行写成全部实现总行数。主二维工作图不超过64×96；保密集格召回的原分辨率一维条带另行公开，未把其成本排除。

### 13.2 动态实测的硬失败，保留所有样本

每个平台分别执行同一预登记协议：2种mode×2种图尺寸×2种cycle分支×3个arm；每case10冷样本+260暖样本，共1,080输入行、6,480次完整感知边界、12,960次detector测量。540个不同动态JPEG按同一顺序复用于两个mode；这些是生成的压力帧，真实计时不等于真实游戏轨迹。生产UI cache命中为0；未删极值、重试取优、累加或相减不同层的p95。

| C3平台 | 生产detector cache-miss暖p95范围/ms | evidence_ui暖p95范围/ms | 完整感知p95相对同轮0aca回退 | 硬检查失败 |
|---|---:|---:|---:|---:|
| Cloud Linux / NumPy2.3.5 | 1.007322–1.114151 | 1.540551–4.181917 | 5/8 case | **25/48** |
| XDE10 Windows / NumPy1.26.4 | 1.696600–2.208700 | 2.904300–6.983300 | 2/8 case | **26/48** |

Cloud失败分解为生产detector8、uncropped detector4、evidence8、完整边界5；Windows为8、8、8、2。两平台本轮的单样本完整边界均小于200ms，但这不抵消其它失败。完整逐case、逐arm、逐层p50/p95/max由各平台`performance_report.json`及`layer_table.csv`给出。

同轮WIP137与C3的保守detector加速比（实际ctl_view与uncropped两者取小）为Cloud **1.04848×–1.49140×**、Windows **0.99379×–2.03214×**，**没有达到6×，也没有达到<0.35ms或evidence<1.15ms目标**。历史2.13ms不能与本轮不同输入/平台的数字混用。

普通与`python -O`对实际raw副本执行的999ms/1.51ms负例均按指定metric拒绝，执行命令、optimize flag、返回码及输入/输出hash见各目录`negative-control-execution-receipt.json`。原始测量本来已BLOCK，尤其1.51ms是对指定边界检查的独立验证，不能把BLOCK→BLOCK虚称为首次触发失败；另有从全PASS单位fixture出发的200组随机负例证明两个模式均拒绝。

### 13.3 归档、发布边界与最终裁决

Windows19个C3结果文件作为单独证据提交 **`624e40051bfd4cf6ea1b406d17b8fea3ec445647`** 推送，父提交为C3，生产与测试源码零改动。最后交付只补充结果、审计和变更文档，不把交付commit冒充实际执行commit；最终远端回读必须验证全部变更blob与冻结依赖的并集。

该证据提交已经独立网络回读：333条变更路径与136条C3冻结输入的并集为370路径/293独立blob，全字节、mode、OID及SHA256一致，37条未修改依赖一并覆盖，封存blob读取0。收据见`results/remote-readback-624e400-complete.json`。之后的最终交付D由提交后生成的独立回读收据锚定，避免在D内部伪造自引用SHA或将较早提交的回读扩大成最终报告已核验。

最终CPU裁决保持 **BLOCK**，不签发`CPU_READY_FOR_M1_RECHECK_AND_G4`。历史M1、M3、M5仍只拥有第9节所述范围；新SHA本地M1 59格、真实G4四局和Cell20 SDK/model链均未在本轮补跑。六开关、准入清单、封存集禁读与独立分支范围保持不变。
