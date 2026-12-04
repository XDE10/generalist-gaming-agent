# Argon 检查点、盲标与 CPU 校准独立审查

审查日期：2026-12-04（北京时间）。审查包固定 SHA：`790406ce6d575fc3e254566ea96fcb72f2476a43`；PR #17 源码固定 SHA：`9aa2cec8223265dbbeef71525d671dacdad777c4`；PR #18 源码固定 SHA：`bd64619a0206bff35b330f47077058982ddb73c1`。

**结论：当前只支持影子审计，效果判别器和候选排序均不具备接入策略条件。** 已有 588 条短探针配对记录是有用的采集基础，但没有完成五类真实事件锚点的反事实采集协议。CPU 重新计算还暴露出背景误报率的循环选样和盲臂分配偏斜；新增模型辅助盲标中，一个来源留出折召回仅 60%。所有新增标签明确标为模型辅助，独立人类标签仍为 0。

标记：**事实**＝本轮直接读到源码/原始结构或 CPU 输出；**推断**＝对证据的解释；**建议**＝待实现/待验证设计；**未知**＝现有材料缺少相应字段。没有启动模型服务、GPU、真实浏览器实验、Colab 或正式计分；没有读取封存游戏内容。以下 CPU 命令均在无网络 namespace 内运行。

## 1. 找到的材料及其证据边界

最初当前目录没有用户指定文件；随后在 `codex/r20-6pro-review-evidence` 的固定 SHA 中找到完整包，包括 EVIDENCE、Argon 节录、采集汇总、校准脚本、109 张 blind contact sheet、标签模板、解盲 key、配对索引和官方短探针结果。[审查包](https://github.com/XDE10/generalist-gaming-agent/tree/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review)

| 数据项 | 本轮核对结果 | 能支持什么 |
|---|---|---|
| paired-index | 588 行、588 唯一 window_id、28 个 game group；438 train /150 development_validation | 588 个候选动作与无输入分支的短窗档案存在 |
| 时间/视口 | 全部 640×480；343 个 anchor_ms=100，245 个=240；全部后帧 [60,180,420] ms | 不是统一 12 帧、每 4 帧采样的真实失败检查点档案 |
| 输入记录 | 352 press_key、236 click；全部 receipt.kind=trusted_browser_events、delivered=true、protocol_validated=true | 浏览器事件送达且通过协议验证；不能改称 588 次官方游戏网关回执 |
| 重复性 | 全部 no_input_receipt.repeat_identical=true；无候选动作重复回放字段 | no-op 重复有记录；动作分支两次重复及第三次裁决未知 |
| 状态数 | 按 (game,seed,anchor_ms,pre_hash) 得 55 个状态；46 个状态有 >4 候选行，最大 17 | 广泛短探针覆盖；尚非“每检查点最多4合法候选”协议 |
| split | train/validation 的源码 SHA 交集为 0，pre-frame hash 交集为 0 | 排除了这两种精确重复；未证明镜像、改写、引擎同源图完全隔离 |
| 校准包 | 109 个窗口、26 个 game group；25 click、25 key、25 moving-no-input proxy、25 dead-zone proxy、9 delayed proxy | 分层代理标签，不能充当真值 |
| 延迟候选 | 9 个全来自 cruel_mines，effect_score 都为 0.00934 | 没有跨来源延迟效果覆盖 |
| 历史 525 回执 | EVIDENCE 明确因无匹配反事实帧被排除于 588 | 不与新窗口合并抬高有效样本数 |

上述统计来自本轮离线解析 [paired-index.jsonl](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/paired-index.jsonl)、[corpus-summary.json](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/corpus-summary.json)、[calibration-summary.json](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/calibration-summary.json)。源码去重范围依据 [corpus-source-audit.json](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/corpus-source-audit.json)。

**未知字段**：配对索引没有 episode/request/action 唯一回执 ID、官方 received/run/frame 三时钟、原始前缀哈希、snapshot ID、scene/document epoch、crop/viewport 变换、实际 held input 与完整 pending queue、输入覆盖来源、候选重复结果、时钟/RNG witness、运行中的程序完成时刻。现有记录不能据此证明“可归因游戏推进”。

## 2. 五类检查点的实证覆盖

| 类别 | 可核实事件/时点 | 当前裁决 | 尚缺证据 |
|---|---|---|---|
| CP_GATE_STALL | 两条 PR17 trace 第一行均为 `grid 4 skip wait_fresh_ocr ... phase BOOTSTRAP ... policy None`；grid 8 继续等待，grid 12 分别点击 DEAL/UNSEAL | **2 个真实 bootstrap wait anchor**；并非已证明 25 秒长 stall | 原始输入前缀、游戏/seed/clock 身份、同状态重复 action/no-op；真实 replay 数为 0 |
| CP_PRE_FIRST_EFFECT | reviewed trace 未提供帧级 verified_effect | 0 个已证明事件 | 首个效果的唯一 receipt、效果帧及此前3–5格真实观察 |
| CP_REPEATED_NO_EFFECT | 无三次已结窗、送达唯一、视图可观察的 NO_EFFECT 序列 | 0 | action signature、连续/ABAB模式、完整响应窗、排除 unknown 与后台动效 |
| CP_CONTROLLER_HANDOFF | 当前两个 excerpt 没有帧级 POLICY_ACCEPTED/CONTROL_ATTACH/DETACH | 0 | request→policy→owner→首次下发的事件关联；历史汇总中的 POLICY_ACCEPTED 计数不能替代锚点 |
| CP_POST_PRIME_FAIL | 没有 verified_prime 与后继失败的已结窗序列 | 0 | 准备动作的可见状态、不同后继动作、失败定义及无输入对照 |

原始依据：[checkpoint-coverage.json](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/checkpoint-coverage.json)、[trace 1](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/trace-pr17-final-1-excerpt.txt)、[trace 2](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/trace-pr17-final-2-excerpt.txt)。`inspect_checkpoints.py` 第14–20行把文本中的 grid 数字直接记为 frame；必须在新 schema 内显式写明这是 observation frame 还是 grid ordinal，不能静默互换。[解析器](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/inspect_checkpoints.py#L14-L25)

**独立官方短探针**：另一个 apollo、seed=104、anchor=16 的 CPU probe 记录 skip/click/ArrowRight 均 ok，received_frame/run_frame=17，receipt 的 frame=20；每分支重复两次，帧哈希吻合。click 在24/28帧与skip分离，ArrowRight截至28帧仍与skip相同。`relation_to_game_progress` 明确为 `unadjudicated`。[原始结果](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/official-targeted-probe.json)

它证明一个短探针的重放和可见响应；不是上表两个 anchor 的反事实回放，也没有两个可排序的、真实推进已裁定的候选。采样16/20/24/28是 anchor 后12帧；若响应窗应从receipt标记20起算，当前仅覆盖其后8帧。实现必须同时保存 anchor/received/run/receipt-frame，按官方契约确定动作实际生效边界，再明确采 T+4/8/12，必要时补32帧。不能用某一个名为 frame 的字段替代全部时钟。

## 3. 校准脚本中的可复现断点

### 3.1 背景 FPR 为零是选样条件保证的，不能据此验收

**事实**：`build_calibration.py` 第33–38行用 `rgb_delta_vs_no_input` 将 `max(delta)<=0.001` 的窗口选作 moving-no-input/dead-zone proxy；key 中选出的25个背景 proxy 的 `effect_score` 全为0。评分脚本第44行扫描阈值的最小值却为0.002；第47–50行又把同一个 proxy 组作为背景负例。所有选中背景必然不超过任意测试阈值。[选样](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/build_calibration.py#L30-L42)；[评分](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/score_annotations.py#L44-L53)

**推断**：这里的0%是样本选择和待评特征的直接耦合，不是新场景背景抑制能力。不能据此满足“纯背景误报≤20%”。

**建议**：背景组必须由独立的 no-input/no-input 回放、可见背景动效及人工判定组成，纳入所有差分幅度。proxy 保留作浏览索引，禁止充当门控真值。基线要在同一未被该基线预筛的来源留出集上评价。

### 3.2 盲臂分配 107 X / 2 Y，选样排序和臂决定共用了 hash

**事实**：构建脚本先按 window_id 排序、先到先占满各分层配额，然后用同一 window_id 的首位决定 X/Y。前107例均是 X，Y只有cal-108/109，且都是同一来源的延迟 proxy。[代码](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/build_calibration.py#L94-L107)

**建议**：选择窗口和分配盲臂使用独立随机源；按来源/模态检查臂平衡。新包中隐藏原始排序和所有预评分字段，冻结一份独立 review-key。当前包可以诊断，不能当经过平衡的盲审。

### 3.3 检查点选取用事件数组下标代替真实帧

**事实**：`checkpoint` 第47/54行用首次 verified_effect 的数组下标，再取前3–5个事件。CPU反例帧序列[0,400,401,402,403,404,405]、末帧首次效果，返回frame400；它距405仅5帧，不是前3–5个四帧格。函数还会把同一frame的handoff和prime-fail返回为两个检查点；ABAB连续无效不触发same-action计数。[源码](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/build_calibration.py#L45-L70)

**建议**：显式 `grid_frames=4`，按帧差取窗；每个实际 checkpoint 只占一次名额、保留多标签；按 episode/game/seed 拆流。重复无效仅累计 receipt唯一、响应窗已完成的事件，分别检测AAA和ABAB。early-gate条件必须有完整的观测/审计覆盖，不能把缺效果字段自动解释为25秒无效果。

### 3.4 审核身份和晋级条件过弱

**事实**：评分脚本只拒绝 reviewer 字符串以 `codex_` 开头的模型标签。换成其他名字就失去此检查；`calibration_ready` 只看总数≥120、有阳性、有背景且非pilot，未使用positive_arm_errors、unknown率或跨来源阈值结果。109条当前包实际不能满足120条门槛，仍会返回false。[代码](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/score_annotations.py#L15-L38)

**建议**：新增 reviewer_type/human_verified/annotation_version/adjudication，旧数据缺字段时仍可读但一律不能进入人类验证分母。分别输出 `annotation_pack_ready` 和 `strategy_integration_allowed`；任何来源折支持不足、召回<95%或背景FPR>20%都不能通过后者。召回<88%或FPR>20%为明确停止接入门。88–95%区间继续校准，保持影子审计。

## 4. 本轮实际盲标与 CPU 结果

先读109张 blind/ 和 labels模板，保存模型辅助标签及SHA256，随后才读取 review-key。按任务要求先读的 EVIDENCE.md 已透露cal-006阳性、cal-010背景判断，因此这两例标为 `prior_label_exposure=true`、label=null，不计独立盲标。没有读取既有 pilot 标注内容来填写其余例子。

冻结文件 SHA256：
`785d1b34408c704223e9ddaed4041ac492f3badbb5765d3370ad015be16f9812`。

| 项目 | 结果 |
|---|---:|
| 独立模型辅助视觉标注 | 107 |
| ATTRIBUTABLE_EFFECT | 36 |
| NO_EFFECT（仅指定可见窗） | 53 |
| INSUFFICIENT_EVIDENCE | 18 |
| unknown率 | 18/107 = 16.82% |
| 阳性action-arm匹配错误 | 0 |
| 独立人类标签 | 0 |

阳性例包括cal-035/079/103的开局遮罩消失，cal-031/051/071的角色上跳，cal-026/099/102的方块新增，cal-040/086/090/096的微小细胞变化。这些是视觉动作响应候选，标签附有60/180/420 ms帧位及具体对象变化。每行还保留 `official_receipt_verified=false`、`progress_effect_verified=false`；没有将其冒充重复重放后确认的游戏推进。

cal-060/062/074/097/100/106–109 的全部九个 delayed proxy 均盲标为证据不足：画面只有标题及近乎空白交互区，contact sheet无法显示可靠延迟机制。纯背景/轨道/NPC运动另有子类；未送达不能从盲图裁决，需解盲后原始回执核验。缺回执应是UNKNOWN，不计NO_EFFECT。

现有 `score_annotations.py --pilot` 的来源留出结果：

| 留出来源 | 阳性支持 | 被脚本计作背景负例 | 训练折选择阈值 | 留出召回 | 表面背景FPR |
|---|---:|---:|---:|---:|---:|
| replicated_autopilot | 13 | 2 | 0.025 | 100% | 0% |
| replicated_fredygames | 10 | 1 | 0.100 | **60%** | 0% |
| replicated_neighbors | 11 | 13 | 0.025 | 100% | 0% |
| synthetic_batch2 | 2 | 3 | 0.025 | 100% | 0% |

合计留出阳性32/36=88.89%，但该汇总不能掩盖fredygames的60%；四个漏例全是cellular_automata的小细胞交互，分数分别0.03880/0.04512/0.03323/0.03361。背景FPR存在上一节的确定性选样偏差；本表是**模型辅助诊断，不能作为独立人类召回率、泛化性能或统计显著性**。

### 与 PR18 现有审计的比较

Argon节录所称“Cell14 AuditTracker”不吻合当前源码。实际是0基Cell20的 `ActionEffectAudit`。它把画面缩到32×32，取全幅mean RGB差分；有至少两个neutral区间后使用 `max(1.0,2×median(idle))`，只在第一个后续帧结窗并清pending。输出名为visual_change_above_baseline/no_clear_visual_change，默认只读。[固定Notebook](https://github.com/XDE10/generalist-gaming-agent/blob/bd64619a0206bff35b330f47077058982ddb73c1/references/gga-0388-stateful-coach/agent.ipynb)

另一审查代理的离线AST探针确认两点：effect frame4、frame8无变化、frame12才出现变化时，frame8已清pending；独立全幅闪烁会触发visual_change_above_baseline。它按名字衡量画面变化，未声称已实现游戏效果分类器。

**未知**：588索引没有它所需的连续neutral历史、官方receipt链和frame对齐；不能诚实地对109例重算生产审计，也不能把全分辨率action-vs-noop差分与32×32单分支前后差分当同一特征。下一轮需固定同一合法事件窗，为现有审计、简单差分、候选因果模型同时保留各自输入和输出，再做同源留出比较。

## 5. 修订后的反事实采集协议

**建议，尚未执行。**

1. **选择真实事件。** 每game/seed最多4个唯一检查点，事件必须有episode_id、scene/document epoch、frame、request/policy/owner/action/receipt ID；保存完整输入前缀或可重放snapshot及hash。不同类别可共享同一checkpoint，多标签不重复计数。
2. **明确对照。** 官方skip可能保留现有输入程序；snapshot有held key或队列尾部时，“连续skip”不是无输入。必须区分keep-current-program对照和verified-neutral-input对照。若需要中和输入，要把释放当成已知干预，在各臂一致执行并重新确认prestate，不能只给no-op臂release后仍声称同检查点。
3. **合法候选。** 仅由比赛可见controls、图像和已执行输入生成最多4个候选；都经官方Action.validate和同一个gateway。teacher能给标签，不能用隐藏状态替候选生成器定位目标或筛掉不可见动作。要记录candidate-set hash与生成器版本。
4. **记录程序生命周期。** pre保存held keys/buttons/pointer、program_left_s、完整队列、owner。预设短程序可在12帧窗内完成；长程序未完成只标IN_PROGRESS，禁止根据中途像素差强行截断。危险守卫仍随时可以释放/取消；该安全行为本身必须记为覆盖/中断证据。
5. **统一时钟。** anchor_frame、input_received_frame、input_run_frame、receipt_frame分列；查明官方frame契约后，从实际作用起点观测12帧，在+4/+8/+12留样，pre单独保留。scene/crop/viewport不对齐、输入被覆盖、响应窗不全即UNKNOWN。
6. **每个分支都重复。** no-op与每个候选先各2次，包括“看似无变化”的候选。任一前缀、RNG/time witness、关键帧或语义效果分歧时做第3次；仍有分歧一律UNKNOWN，不能多数投票强行生成因果标签。固定随机数/虚拟时钟必须采用被验证的官方锁步机制，不能修改游戏的随机语义来制造重复。
7. **三层标签。** delivery（唯一送达）、visible response（可见动作响应）、task progress（得分/子目标/状态推进）分开保存。前两层不能推导第三层；charge/selection等准备动作可能有真正效果而短窗得分仍为0。纯背景、延迟、未送达、视野不确定单列。
8. **teacher隔离。** teacher-only只能放评分、隐藏位置、RNG内部态、源码身份与oracle裁定。学生输入只经现有 `student_model_input` allowlist导出；禁止把paired-index整行、review-key、future effect_score、branch结果、隐藏visibility标记送入ranker。候选框必须能由当时公开观察复现。

已有 `source_teacher.py` 有严格前缀顺序检查、学生字段白名单、两次候选与no-op重放、RNG witness和state digest校验，是可复用基础；无需另建一套替代。[学生白名单](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_forge/source_teacher.py#L160-L258)；[重放与配对](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_forge/source_teacher.py#L689-L756)

但当前 `collect_counterfactuals` 限制**最多4分支含noop**，默认horizons=(1,4,12,40)，只有2次重复；新协议要以独立参数明确允许4候选+1对照、horizons=(4,8,12)、分歧时第3次，旧默认行为保留。[分支限制](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_forge/source_teacher.py#L819-L855)

`scripts/collect_source_teacher_data.py` 当前仅smoke/collect两个mode，而且执行SyntheticPulse；Argon的 `--mode counterfactual_checkpoints` **尚不存在**。[CLI与fixture范围](https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/scripts/collect_source_teacher_data.py#L389-L408)

## 6. 是否值得候选排序

**本轮裁决：不值得立即训练或接入排序，先修观测与可重复执行。**

当前没有经独立人工确认、具有完整receipt/重复性且同一真实检查点下至少两个候选拥有不同真实推进效果的档案。单个官方probe只确立click视觉分离、ArrowRight与skip相同；109盲例有W/ArrowUp等同效果别名和大量短窗视觉响应，不能自动生成有用的pairwise排序标签。

进入排序实验必须同时满足：

- 对同一个检查点，至少两个当下合法候选有可重复、不同的语义/进度效果；保留相同效果的平局，不把“有像素变化”都排在“没变化”前。
- 在未参与调阈值的开发来源家族上，预先声明的ranking utility胜过稳定基线：比如原队列顺序、无学习合法候选轮换、同预算小型规则。评价必须来自实际分支回放的真值，不能自评模型分数。
- 报告top-1真实进度/安全代价、只剩一个有效候选时的误杀率、unknown率、每来源表现与600秒配对。校准指标通过只放行影子ranking；正式策略接入仍需独立600秒实验。
- 只允许在已合法候选内有界软降权，初始建议最大20%、短TTL、独立开关默认关；UNKNOWN不降权，唯一仍可能有效动作不得被排除，保留原稳定顺序回退。等待本身在节奏/蓄力/避险中可能必要，不能机械禁止skip获选。
- 发生延迟效果被误判、唯一有效动作被持续压制、实时危险guard增加等待、任何来源召回<88%或真实背景FPR>20%、高分局raw score下降>5%，立即关闭ranking反馈回到影子审计。每个子机制单变量验证，不能用整体均分上升声称所有子机制有效。

Argon节录的“源码teacher+净差分即可100%干净标签”“大量动作等于反复打死区”“FP只多试一次”均应降为待验证假设。动作有效可能触发死亡或不可逆状态；FPS/排队/长程依赖会放大错误，不能预先认定误报代价小。[提案原文](https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/ARGON_CHECKPOINT_EXCERPT.md)

## 7. 两周内的 CPU 数据与校准顺序

| 顺序 | 修改范围/入口 | 样本与限额 | 停止条件与输出 |
|---|---|---|---|
| D1–2 诊断 | build_calibration.py、score_annotations.py；新增事件schema校验 | 现有588索引与109包；不新增模型调用 | 固定原包hash；输出偏差审计、unknown分母、脚本反例；禁止重标后悄悄覆盖冻结标签 |
| D2–4 归因修复 | 现有source_teacher、lockstep_adapter；独立counterfactual_checkpoints入口 | 先4个已批准开发来源、各3seed、最多4检查点；最多4候选+对照、2次重复，分歧第3次 | 原帧/receipt/queue/scene不一致即UNKNOWN；unknown>45%暂停扩量、查随机/时钟/渲染，不把未知改负例 |
| D4–6 CPU回归 | 新增cadence/receipt/replay/teacher隔离用例；已有schema测试 | 覆盖短点击、4–8帧held、延迟、背景、取消、release、同frame多标签 | 存 raw logs、输入前缀、环境manifest、逐分支失败原因；阈值与代理反馈仍关 |
| D6–8 独立盲校准 | 新平衡blind包＋独立人类审阅；离线CPU阈值比较 | 先至少120窗口，建议≥60阳性、≥30独立背景，对来源簇而非帧切分 | 每族给支持数；召回<88%或背景FPR>20%直接挡接入，88–95%仍影子。点估计达标不写统计保证 |
| D8–10 扩至24–30开发组 | 同一采集入口 | 3seed×最多4点=288–360点；最多2,880–3,600个分支回放，最多第3次为4,320–5,400 | 停止不稳定来源；按实际PNG大小控制资产；不接触封存集 |
| D10–12 600秒配对准备 | 只冻结候选与同平台manifest，CPU检查命令/配置 | 高分实时局＋零分静态局＋非三局同源开发留出，≥2seed；先CPU计划 | GPU仍等用户授权；必须AB/BA顺序配对且同源码/viewport/seed/model/budget |
| D12–14 决策 | 保留独立开关和两个候选谱系 | 在获授权后看实际600秒结果；正式Kaggle另开步骤 | 不自动提交/发布；没有完整600秒、独立校准与规则/许可验收就维持Draft |

24–30组方案在每个分支12帧下，两次重复的新增分支推进为34,560–43,200帧；第3次全部触发上限51,840–64,800帧。20FPS折算28.8–54分钟只是推进时间，**不包含前缀重放、浏览器启动和截图I/O**。图片pre去重后约每checkpoint31张（两次）至46张（全三次）；按现场压缩大小估算存储，超过50MB资产仅云到云直传。

## 8. 可拆分最小 diff 草案与验收

本轮没有修改真实仓库。草案放在 `argon_patch_drafts/`，仅供下一轮独立分支/Draft PR审查；已离线AST语法检查，没有声称这些草案完成真实采集协议。

1. `001-independent-blind-sampling.patch`：独立salt哈希负责选样和盲臂，明确stratum_is_ground_truth=false。验收：给定seed可复现，不再由同一hash位同时决定入选和臂；发布前按族/模态做臂平衡检查。仍需新采独立背景组。
2. `002-typed-calibration-gate.patch`：显式模型/人类类型，legacy缺字段仍可解析但只能影子；人类verified及独立背景支持和跨族结果共同决定策略门。验收：任意名称的model_assisted标签不能进入人类晋级；高unknown/错臂/不足支持保持blocked。
3. `003-frame-based-checkpoint-selection.patch`：用frame差乘真实grid cadence，完整审计覆盖才判长期stall，同frame多标签去重。验收：不规则事件间隔反例不误取前3–5格；重复frame不占多个名额。ABAB还需后续receipt事件schema，草案明确未实现。

复现本轮审核：

```bash
unshare --user --map-root-user --net \
  python3 argon_inputs/audit_packet_offline.py
```

完整模型辅助逐例标签为 `model-assisted-blind-labels.jsonl`，预解盲冻结证据为 `blind-freeze-receipt.json`，原评分脚本输出为 `existing-scorer-pilot-output.jsons`，重算与最小反例为 `calibration-audit-results.json`。这些是审查产物，不是人类标签、GPU提分或正式计分证据。


## 本轮产物主来源

[模型辅助标签](./argon_inputs/model-assisted-blind-labels.jsonl)、[解盲前冻结凭证](./argon_inputs/blind-freeze-receipt.json)、[离线校准复算](./argon_inputs/calibration-audit-results.json)、[各来源评分器原输出](./argon_inputs/existing-scorer-pilot-output.jsons)。均为本轮诊断产物，不属于上游人工真值。
