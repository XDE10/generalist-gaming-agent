# GGA R20 独立技术审查：从可执行控制到可复现得分

日期：2026-12-04（Asia/Shanghai）。目标：可复现地超过 Kaggle Generalist Gaming Agent 公开分 0.400。

标记约定：**事实**＝固定源码/归档直接支持；**本轮 CPU**＝本次独立离线核验；**推断**＝需要竞争实验；**建议**＝下一轮实施要求；**未知**＝缺材料或缺实测。本报告附带的 patch 都是未应用草案。

仓库归档说明：本页结论、版本与访问状态保留原审查时点；本次仅补齐交付、改用仓库相对链接和仓库外复现命令。归档索引见[README](README.md)。

## 一、一页结论

**今天尚不具备新候选正式记分的验收条件。当前最有价值的工作是把“请求—接受—派发—实际输入—任务推进”逐段闭合，并重建无循环筛选的审计校准。先做 CPU 诊断和独立开关修复，之后才进入获授权的 600 秒配对。**

按预期影响排序的五项发现：

1. **执行资格链是优先修复对象，且已找到能在当前源码复现的具体分歧。** 三局历史 R19 中，s22 零模型请求；s23 两次策略已接受、零派发；s21 唯一请求因场景换代过期。当前 controller 把“已有策略”传成 router 的“有效宏”，全部绑定缺失时仍可 REUSE。本轮 CPU 单变量反例证实此路径。历史 s23 的精确拒绝原因没有保留，因此先补日志，再以默认关闭开关试验绑定重新咨询。[S3][C1][C2][L2]
2. **扩大执行量仍可能零进展。** 45 局完整长跑为 15 个 game/seed × 3 臂，三臂均分均为 0.133333，所有逐局分差为 0。39/45 行零派发；另 6 行在 s29/s30 派发很多仍零分。预算臂把两局策略覆盖率推到 0.803601、0.900967，分数依然为 0。下一轮必须分别验收可执行性与真实任务推进。[S5]
3. **Argon 的校准门目前关闭。** 588 个窗口有真实来源和配对图像，但全部使用 100/240 ms 锚点及 60/180/420 ms 留样；候选重复、官方唯一回执与帧级 scene/crop 契约不完整。109 份盲包动作臂为 X107/Y2。背景样本先按同一差分 ≤0.001 挑选，再用 ≥0.002 阈值评测，零误报存在循环验证。本轮 107 条模型辅助盲标中，一个来源留出折召回仅 6/10；独立人类标签仍为 0。维持影子审计，暂停排序训练和策略接入。[S7][S8][S9][L4][L5][L6]
4. **版本与得分身份必须重绑。** 正式提交 59306034 的固定归档为 COMPLETE、0.013；公开 0.388 是上游完整方案的报告值；0.466455 是去掉样例路由后的三局开发均分。PR #17 的当前 head 比受测版本又多 5 个源码/测试文件、+162/−1；PR #18 当前 head 没有可读取的新 G4 对照归档。旧成绩与旧 CPU 结果均不能给新 head 直接背书。[S1][S2][S3][S4]
5. **公开方案值得拆解复用，但优先移植已明确的交互机制。** 原 Notebook 和 9 个保留代码 Cell 哈希核验一致，样例路由剔除有源码证据。Actor 的连续交互、状态笔记、输入编译和失败恢复可以独立消融；s22/s23 的 controller_active_grids 都为 0，三局优势不能归因到动态控制器。PR #18 的旧 Coach 请求占用全局槽、首个后续帧即结审计窗口，均由本轮 CPU 反例确认。[S2][S10][S11][L3]

**正式记分的通用验收缺口：**尚无与当前冻结 head 绑定的完整入口/生命周期回归；新 G4 配对缺归档；独立来源上的任务推进/高分保护未过；完整 Kaggle 规则及依赖许可尚待核读。**条件门：**仅当效果审计或排序进入动作决策时，才要求独立人类校准通过。校准未过的模块可以留在影子模式，不阻断其他已独立验证的候选。当前榜单正文不可读是证据缺口，不是提交资格条件。

## 二、材料、版本和证据身份

### 2.1 材料读取与缺口

当前工作目录最初没有 EVIDENCE.md 等用户列出的文件。后在固定分支 `codex/r20-6pro-review-evidence`、SHA `790406ce6d575fc3e254566ea96fcb72f2476a43` 的 `collab/reports/r20-6pro-review/` 找到 EVIDENCE、Argon 节录、采集摘要、校准脚本、109 张 blind contact sheet 和标注说明，按固定版本读取。[S7]

Kaggle 主页、rules、leaderboard、code、discussion 本轮均返回无可读正文；原作者 Notebook 页面也不可读。没有观察到实际登录页，因此记录为“正文访问缺口”。继续读取组织者 FAQ/benchmark 和仓库内原 Notebook 字节镜像。组织者材料确认每局 10 分钟、32 局整体评测、0–1 封顶归一化、4 个公开练习游戏、单 GPU 离线；公开榜具体子集、完整规则与当前排名仍需官方正文核验。[W1][W2]

### 2.2 PR base/head/current diff/实际受测 SHA

| 项目 | 当前 base → head | 当前 diff | 实际评测身份 |
|---|---|---|---|
| PR #17，Draft | `21b22b1abdb7dbef0847f31a7b346bc41fa2f24f`（codex/r16-qwen-profile）→ `9aa2cec8223265dbbeef71525d671dacdad777c4`（codex/r16-6pro-next） | 228 文件，+54091/−124；大量为报告/历史归档 | CPU：`845956420da1daba38cf5f73277488cd89536fa2`；归档：`9610f893e7ecf437c904721ed20016e4dafb9b0e`；三局 candidate 也使用 `9610f893…` |
| PR #18，Draft | `cc67f172fd3a6ff2b93eef66a0f2708c8d6961c2`（main）→ `bd64619a0206bff35b330f47077058982ddb73c1`（codex/gga-0388-public-coach） | 新增 LICENSE、README、agent.ipynb、metadata，4 文件/+244；Notebook 是单行 JSON | 当前头仅有作者描述的 CPU 检查及本轮 4 个合成 AST 诊断；新 G4 结果未见归档。旧三局 public_general 是上游原代码，不是这个 head |

来源：[PR 元数据快照][L9]、[PR17 固定 compare][V1]、[PR18 固定 compare][V2]、[CPU summary][S4]、[paired status][S3]。PR17 的 CPU→head 运行时差异：chimera_agent +7/−1、controller +90、router +13、两测试 +52，共 5 文件/+162/−1。四次后续修复依次为 pointer consultation、quiet board handoff、delayed OCR、queue preservation。新 pointer 门已经实现，不能再次列作尚未实施。[V3]

PR18 相对真实上游原版，仅 3 个代码 Cell 变化：FULL_COMMIT、COACH_THINK 开关、ReceiptAwareQwen/restart/只读审计。新增开头 Markdown 使索引整体加 1。本文以 **0 基 Cell + Cell 内行号**定位 Notebook 源码；单行 JSON 不伪造 GitHub 行号。[S10][S11]

### 2.3 证据账本

| 记录 | 来源/版本/模型 | 游戏、seed、帧/公式 | 有效样本、失败和适用结论 |
|---|---|---|---|
| 正式 59306034 | 固定 `b3ada7f…` 结果；Notebook v1；official-gate source `21b22b1…`；Qwen3.8 Flash Next W4A16 autoround + EAGLE draft | 官方提交；结果未给逐局种子/帧/游戏；整体规则见官方说明，公开分细分不可由文件补造 | 1 次正式结果：COMPLETE、0.013、error=null；不把 smoke gate 的 passed 等同得分验收。submission manifest 有 clean source21、bundle SHA，但仍需逐提交包的完整链路映射。[S1][S12] |
| 公开 0.388 | kindasomethin 原 Notebook；镜像 `be7b10e…`；原文件 SHA256 `d5b8b899…c327fc`；同 Qwen 系列 | 原完整方案含 4 个样例路由；逐局/seed/原始评分输出未读取 | 公开方案自报值，当前榜单未独立读到；完整系统基准身份，不能拆给单模块。[S10] |
| 通用版 0.466455 | 归档 `c85e6d…`；原9 Cells哈希一致；FULL_COMMIT=True；去掉 Cells20–33，换 Forge 驱动 | s21/s22/s23 开发病例；seed42；各12000帧；maximize、floor0、reference1800/700/900 | 3/3 完成；raw2136/12/344；动作拒绝0/0/1；public wall617.870/616.377/615.892s；不是新正式提交。[S2] |
| 6Pro 0.333333 | candidate `9610f893…`；三局归档 `99ec58ab…`；Qwen/SGLang，三图、384输出tokens、thinking=false | 同三游戏/source SHA/seed42/viewport/12000帧/公式 | 3/3 完成，agent_errors0；raw2164/0/0；整体开启10因子，无法作各机制单独归因。[S3] |
| 旧版 0.333333 | baseline `21b22b1…`；同一服务契约、同默认16/6预算 | 与6Pro三局身份逐项一致 | 3/3 完成；raw2164/0/0；6Pro−旧版逐局与均差均0。[S3] |
| 45局因子长跑 | 终归档 `47a0cd7…`；runtime `2e3ba7e…`；Qwen W4A16 + EAGLE，three_shot，384tokens | 10开发game；seed42覆盖10、seed43覆盖前5；15 matched game/seed × baseline/hero_only/budget_only；每局12000帧/600s | 45/45有效，27000游戏秒；三臂均分0.133333，30个对baseline的差全0。此前另一次浏览器启动因libatk缺失失败，单独排障记录，不并入45局。[S5][S13] |
| PR17 CPU | tested845956、archive9610f893；无模型/无GPU/无游戏评分 | 432测试；另16个0.5/1.5/3/6s×4人工延迟场景 | 424pass、8skip、0fail/error；overall BLOCKED_PREFLIGHT，official-entry与32×120-step未执行；缺真实GGA/catalog/archive。[S4] |
| PR18 新G4对照 | 指定分支 `codex/r19-colab-public-pair-evidence` | 计划generic public vs PR18、seed42、12000帧，但计划不是结果 | 本轮分支查询404且分支列表未出现，Drive同名搜索空；状态为“待归档/真实运行状态未知”，不以旧三局填空。[L10] |

附录 `evidence-ledger.csv` 包含 54 个实际 scored row 的完整 source_sha256、scoring、viewport（缺失明确null）、seed、runtime/archive SHA、动作计数与固定来源 URL。另 8 类汇总状态见本表；不把单元测试数混入游戏样本量。

### 2.4 三局配对复算

用户指定的汇总采用固定 `a4cd22fa2111c284f9a820cafe780e98a607f6d9/PAIRED_RESULTS.md`；本轮只读diff确认该目录相对 `c85e6d…` 只新增这份汇总和paired-summary.json，原始通用版运行文件字节不变。6Pro/旧版的另一套原始输出仍来自 `99ec58ab…`，两套均已逐行重算。[S6][S2][S3][L1]

这些归档全部 maximize、floor0，所以本轮复算公式是 `clip(raw/reference, 0, 1)`；正式比赛的泛化计分仍使用官方 normalize。public row 未自带 viewport，producer 对每次 obs 及 terminal canvas/viewport 有断言；下一轮应把 viewport 写入 row，让配对自包含。[S2][S3]

| game / viewport / reference | public raw / norm | R19 raw / norm | 旧版 raw / norm | public−R19 norm | R19−旧版 |
|---|---:|---:|---:|---:|---:|
| s21 /1280×720/1800 | 2136 /1 | 2164 /1 | 2164 /1 | 0 | 0 |
| s22 /1600×900/700 | 12 /0.017142857 | 0 /0 | 0 /0 | +0.017142857 | 0 |
| s23 /800×800/900 | 344 /0.382222222 | 0 /0 | 0 /0 | +0.382222222 | 0 |
| 均值 | **0.466455026** | **0.333333333** | **0.333333333** | **+0.133121693** | **0** |

[本轮离线复算原始JSON][L1]与[54行账本CSV][L8]已保存，未估计小样本显著性。s21 raw 差为 −28，归一化因封顶均为1；“同为满分”不能检查小幅退化。45局里的同名s21/s22/s23与三局对照**三个源码哈希均不同**，禁止跨批做同seed差或合并置信区间。哈希对照完整写入 `evidence-recalculation.json`。

45局的15个配对点：s21 seed42 raw2164、seed43 raw2170；其他13个 game/seed 的三臂 raw 均0。模型请求总量 baseline43、hero45、budget137；39行零派发；s29/s30各三臂共6行派发>0而分0。预算从16/6变32/180时 accounting 同时从 backend_reported 变为 request_wall，构成第二个改变；下一轮预算实验必须同 accounting。[S5]

## 三、从观察到得分的调用链与验证矩阵

### 3.1 PR17：关键函数链

以下行号固定于 `9aa2cec…`，完整22段矩阵与链接见附录 `runtime_chain_review.md`。

| 环节 | 文件/行号 | 已确认行为、触发条件和验收 |
|---|---|---|
| 官方入口与降级 | submission/agent.py:29–109、112–180 | 默认CHIMERA_MODE=rule；compiler路由不可用可fallback；step异常可safe-stop本局。验证时显式compiler、GGC_EVAL_FAIL_FAST=1，记录effective mode、fallback与step_faults。[C3] |
| 观察/时钟 | chimera_agent.py:631–655；action_ledger.py:230–350 | obs.frame与elapsed_s、4帧cadence分开；episode/document reset分开；receipt生效帧不是请求帧。[C4] |
| 开局与控制 | chimera_agent.py:740–906 | boot active/uncertain、fresh picture、may_act可先挡住compiler输出；在真实前缀保存所有门值，不从零请求直接推模型弱。[C4] |
| Actor/Coach | controller.py:1284–1382；compiler.py:614–621 | route还有freshness、scene_cut、deferred、冷却60帧等门；worker实际仅compile或compile/coach，fast actor是本地executor，不是另一VLM请求。[C1][C5] |
| 触发/预算 | meta_scheduler.py:81–114；consultation_budget.py:15–69 | bootstrap35s，默认16次/6s、reserve25%，普通12次/4.5s；首请求常frame700；8s提前恢复有额外条件。record server成本来源，别把wall冒充CUDA耗时。[C6] |
| 异步代际 | compiler.py:716–840、911–962 | 1 active+1可替换pending；旧epoch/scene/TTL丢计划但保留费用；close的join超时不等于中止HTTP。测试running/queued/done及跨局旧请求占槽。[C5] |
| 已安装/可复用 | controller.py:1284–1293、1325–1330、2584–2604 | has_vlm_policy导致REUSE，但bindings/executable另判；CPU已复现。必须改route与wants_compile两门，保留shield；不能直接使用本帧尚未设置的executable_stamp。[C1][C2] |
| 绑定/执行 | controller.py:2385–2550 | 无verified_controls和static_targets会无proposal；执行器有状态。预检不能额外调用step以免消费一次动作。[C1] |
| 队列/仲裁 | queue_context.py:91–129、162–258；controller.py:2066–2141 | 核scene/document/owner/viewport与实际剩余尾；skip保留、non-skip替换；未知输入拒绝；不能重放已消费动作。[C7] |
| validate与发送 | chimera_agent.py:916–941；controller.py:2606–2666 | 官方validate在意图落账前；选择/派发只证明发出意图，回执还须独立确认。[C4][C2] |
| 回执与实际生效 | action_ledger.py:63–88；control_metrics.py:402–493 | 同decision、tool、canonical params、source/target匹配；重复回执不重复计；owner替换截断；input loss进入unknown。[C8] |
| 可归因效果 | control_metrics.py:209–348 | 当前独立ProgressEvent+同代/同document+receipt+target后8帧+confidence≥.5；ACCEPTED_NO_EFFECT是未在截止前验证，不是永久无效金标。[C8] |
| 记分 | run_wave16_g4_ab_suite.py:175–299 | 独立terminal truth、best_score、viewport/canvas和官方normalize；记分与视觉审计是两条证据通道。[C9] |

**重要反证：**runtime 已有旧program在新owner执行后只retire、不发迟到release的修复；重复图像仍处理输入丢失。不要用无条件release重写它。new-game清所有episode状态，同局restart可保留部分验证控制记忆；两种reset应各测。[C10]

**分母事实：**三局 R19 的 observed_episode_frames=11996，但 idle_eligible_frames=0、idle_fraction=null，死亡/卡死分母也缺失。不能填成空闲率0、死亡0或效果召回0。skip可能维持长输入，不能以skip数直接算空闲。下一轮同时报告总episode时间、输入状态已知时间、活跃actor时间、未知覆盖时间及任务推进时间。[S3][C8]

### 3.2 本轮 CPU 最小复现与可证伪条件

1. **installed_unresolved：**真实router与真实availability方法，策略存在、目标缺失→availability=false但route=REUSE；只改事前绑定布尔→REQUEST_COMPILE。若历史trace证明bindings齐全，下一处检查proposal/guard/lease，不能坚持绑定是唯一根因。
2. **事前/事后标记：**roles_resolved=true但本帧record_action前executable=false。直接用available做路由门会引入新错；用纯函数计算bindings_ready。
3. **pointer门版本差：**845956的pointer+hazard UNKNOWN回退REACTIVE；当前9aa已REQUEST_COMPILE；keyboard同态仍REACTIVE；hazard TRUE两版均保留本地响应。
4. **预算：**普通预算4.5s、已花3.15、预测1.58→budget_exhausted；这仅验证预算逻辑。
5. **PR18延迟：**effective4，frame8无变化就清pending，frame12显效无法归到旧动作。
6. **PR18背景：**匹配回执后无关全屏变化可输出visual_change_above_baseline，符合视觉探测器的名称，不建立任务因果。
7. **PR18 reset：**running Future.cancel失败，全局单Coach槽保持busy；旧回复只修改旧convo，新convo仍空。已证实占槽，未证实新局污染。
8. **PR18重复receipt反证：**单调帧0/4/8重返同旧receipt，accepted只计1，第二次unknown；不报告这个简单重复消费漏洞。

前四类形成6个PR17用例，后四为4个PR18用例；均实际离线CPU运行，0模型、0游戏、0GPU。原始输出见[PR17 CPU反例][L2]、[PR18 CPU反例][L3]。这些证明源码行为，不冒充端到端真实得分复跑。

## 四、公开通用教练与控制器复盘

原 Notebook 299556 bytes，SHA256 `d5b8b899f708291b454aff66dc01412e775e9a6badbd7e085e44a0b909c327fc`；与三局 provenance 及9个保留Cells全部一致。镜像保留 Apache-2.0 LICENSE/署名；原 Kaggle 许可字段及模型权重许可尚未独立核读，发布前单独复核。[S2][S10]

| 机制 | 原源码默认/行为 | 运行证据与单变量移植 |
|---|---|---|
| Actor | 约0.25s节奏、最多56tokens；当前裁剪图+公开brief+notes+最近输入 | 三局通用运行身份已确认；优先移植receipt-aware历史、空答回退与合法输入编译，分别开关 |
| Coach | 默认15s，controller工作时6s；事件重规划最小6s；2000思考+1000回答token | 真实常量旧回复75s；文案12s不可替代代码；触发与预算分别消融 |
| 状态记忆 | 64k context，44k后trim保留3轮；journal8轮/4000字，字段有界 | 对话有状态与结构化notes单独比较，保持等token预算；不得用整套分数给记忆模块归功 |
| 视觉 | Coach约8s/3s/now，多轮时最近2图；scene前图、CHANGES，crop坐标 | 新增scene/crop签名及源帧；单图/多图比较固定时钟与请求数 |
| 控制器 | AST受限Python，3000字符/20000执行行、call>.12s失败；每0.2s；3错误或8次静止停 | s21 active2457；s22/s23 active0。只有高分局有执行计数，低分优势先检查Actor/Coach及启动 |
| 输入节奏 | 0–999映射crop；短程序/尾release；保护最多1.5s；末尾hold1.6s、同命令1s重发 | 所有权、计划尾部与实际held要对齐；skip不是空闲；执行节奏单变量 |
| 恢复与并发 | 拒绝/场景/静止/错误退回Actor；SGLang MAXREQ2，Coach全局1worker | PR18增加receipt筛选、reload/relaunch重置；当前旧HTTP可占槽，先记blocked时间，后修deadline |

来源为固定 Notebook 的 Cell10/13/19及候选Cell11/14/20，函数/行号明细见 `public_reference_review.md`。PR18 的影子审计真实类名是 **Cell20 ActionEffectAudit**，与 Argon 节录的“Cell14 AuditTracker”定位不同。[S11]

原版和PR18默认仍带4样例solver/dispatch。三局通用参照删除Cells20–33并检查无solver import，给agent的info删除game_id/title/genre，有可检查的排除证据。未来候选继续使用通用入口；不写基于ID/标题的策略。[S2]

固定浏览器seed不足以重复模型输出：原代码启动时只seed一次Python/NumPy，Coach temperature=.6且请求没有逐请求seed。检查点实验应冻结输入前缀，不重新询问模型来重造同一轨迹；保留浏览器RNG、时钟、asset/source哈希、公开观察与全部原动作。[S10]

## 五、Argon 五类检查点的实证覆盖

| 类型 | 原始字段/时点 | 核验状态 | 下一步证据 |
|---|---|---|---|
| gate stall | 原trace写grid=4/8 wait_fresh_ocr；grid=12已click；grid=28 BOOT false/false | **2个真实wait锚点，0个同前缀反事实复跑；持续stall未证实** | 原解析器直接把grid写为frame，须先核实单位；持续门状态、合法动作机会、预算和观察终点必须齐全，不能用开局短等待替代25s无进展 |
| 首效果前 | 需first_verified_effect对应receipt/episode/scene/frame | **0已验证** | 以实际帧差选首效果前12–20帧（3–5格），不是event列表索引 |
| 连续无效 | 需同/交替动作≥3次、每次完整窗口和匹配回执 | **0已验证** | 两次或三次可重复NO_EFFECT；unknown、未送达、延迟未完不进入无效串 |
| 策略交接 | 需POLICY_ACCEPTED/CONTROL_ATTACH/DETACH加owner前后 | **0在所审轨迹中已验证重放** | 原三局s23有接受时点，但缺同帧候选/前缀/实际owner全链，不能充当已复跑checkpoint |
| 准备后失败 | 需verified_prime及其receipt，再接后继动作失败/无进展 | **0已验证** | 分开prime可见变化、task状态变化与后继有效性，防背景或过短窗口冒充失败 |

来源：[coverage与两个trace][S7]。`inspect_checkpoints.py:14–20` 将文本grid直接转为frame；当前两段摘录不足以独立确定它是帧号还是格序号，不能据此换算等待秒数。[S15] 另一个官方 targeted probe 是独立 `replicated_autopilot:apollo`、seed104、anchor16，skip/click/ArrowRight皆accepted且重复图像一致；click在24/28区别于skip，ArrowRight一致，task progress字段均unadjudicated。它只能证明该局短输入的可重复视觉响应。[S14]

时间必须区分：此probe收到动作在17、生效目标20，留图16/20/24/28。若接口在frame20先拍图再施加输入（当前ledger代码采用此契约），完整12帧“有效输入后”窗口还需frame32；先用官方contract测试固定这个语义，不能混用anchor后12帧和生效后12帧。[S14][C8]

**本轮查明的selector偏差：**build_calibration.py:54按event索引选3–5个事件，非3–5格；同一frame可被两类别重复选，占用4个名额；ABAB交替无效未被捕获；一个frame4事件配run_observed_to_frame500即可被叫gate stall。已用真实函数做CPU反例，输入与原函数输出均保存在[校准核验JSON][L6]。需按 `(source_hash, game, seed, episode, scene, frame, prefix_hash)` 去重、保留多标签，每game/seed最多4个不同状态。[S8]

### 5.1 采集器应实现的契约

1. 在允许开发来源建立manifest：完整entry+assets哈希、版本、视口、评分元数据、seed、RNG/time契约、输入前缀SHA、完整held/program/queue/owner。仅fixed seed不足以重建定时器、闭包与输入队列；快照失败回退到原输入前缀重放。
2. 到同一F0，核pre-frame、scene、crop、view version、输入状态一致。观察时钟、接收帧和实际effective frame分列；候选只从当前公开合法controls和工具schema构造，最多4个，加1个等长对照。
3. **skip≠无输入。** 有活动program时skip会保持输入。明确对照是“维持原程序”还是“已验证neutral input”；需要neutral时不能偷偷release后还声称相同prestate。记录中和干预或选择真实neutral checkpoint，否则unknown。[C7][C8]
4. 每候选与no-op都重复2次（不是只重复no-op或有变化候选），分歧补第3次，仍分歧unknown。观察12帧，每4帧留样，以已核实的effective边界对齐。迟到/更长任务效果另设扩展窗，12帧无变化只作窗口结论。
5. 网关原始receipt与可信浏览器event分别保存；无服务器receipt ID时保留host decision ID、episode/document、source/received/effective、canonical params及不可变原回执，不凭tool相同认领。输入覆盖、丢回执、crop/scene漂移、窗口不全各有unknown reason。
6. 计分/teacher只在隔离裁决侧读。visible_effect、task_progress、score_delta分列。隐藏teacher变化可以辅助判任务变化，但不可把不可见状态当模型可观察输入；teacher-only字段不得入prompt、候选生成或模型特征。
7. 首轮上限12游戏×2seed×4checkpoint=96状态；最多5分支×2次=960次回放，补第三次上限1440；后观测最多17280帧，前缀成本单列。若unknown>45%，先修可重复执行/观测；不直接改官方evaluation时间/RNG实现来制造一致性。

Argon建议的 `collect_source_teacher_data.py --mode counterfactual_checkpoints` **尚未实现**；当前CLI只支持smoke/collect，执行SyntheticPulse。已有 `source_teacher.collect_counterfactuals` 值得复用，但当前最多4分支包含no-op，默认horizons=(1,4,12,40)，重复2次；要改成最多4候选另加no-op、4/8/12、分歧补第3次。不要把尚不存在的CLI列为可直接运行的入口。采集器需要独立新提交、CPU协议测试、开发白名单及明确禁止teacher入策略的schema。[C11][C12]

## 六、盲标与CPU校准：本轮实际结果

### 6.1 顺序和标注身份

先看blind/与labels-to-complete，保存模型辅助标签及SHA256后才打开review-key。EVIDENCE本身提前披露cal006/cal010的旧pilot判断，因此这两条标记先验暴露、留空，不纳入独立盲标统计。其余107条是**模型辅助视觉判断**，不计作人类标注。冻结SHA：`785d1b34408c704223e9ddaed4041ac492f3badbb5765d3370ad015be16f9812`。本轮直接主来源为[模型辅助标签][L4]、[解盲前冻结凭证][L5]、[校准复算JSON][L6]，它们不等于人类标注。

| 项目 | 本轮数值 | 解释 |
|---|---:|---|
| 包数/实际模型辅助标注 | 109/107 | 两条先验暴露排除 |
| ATTRIBUTABLE_EFFECT | 36 | contact sheet中动作特异可见变化；不自动推出score推进 |
| NO_EFFECT | 53 | 指定可见窗口未见动作特异变化 |
| INSUFFICIENT_EVIDENCE | 18 | 占107的16.82%；遮挡、空白、微小不可辨等 |
| 阳性臂猜错 | 0 | X/Y分配严重偏斜，不能独立证明盲法可靠 |
| 模型标注背景阴性支持 | 19 | 原proxy背景全effect_score0，受循环选样影响 |
| 独立人类标签 | **0** | 正式召回/FPR验收仍为空 |

按问题类型单列：纯背景有25个proxy，其中19个模型判断为NO_EFFECT；延迟只有9个同来源proxy，本轮均unknown；未送达样本被builder的delivered条件排除，不能从本包估计送达失败率；可见性/证据不足共18条。contact sheet只有X1–X3/Y1–Y3及声明的60/180/420ms位置，标注引用这些面板，未虚构官方frame编号。下一轮需要真实frame字段后才能验收12帧协议。[S7][S8]

### 6.2 现有简单差分基线留一来源族复算

| 留出source family | 训练侧选阈值 | 阳性支持/检出 | recall | 背景支持/FPR |
|---|---:|---:|---:|---:|
| replicated_autopilot | .025 | 13/13 | 100% | 2/0% |
| replicated_fredygames | .1 | 10/6 | **60%** | 1/0% |
| replicated_neighbors | .025 | 11/11 | 100% | 13/0% |
| synthetic_batch2 | .025 | 2/2 | 100% | 3/0% |

micro检出32/36=88.89%，一个来源折60%。四个漏检是 cellular_automata 的微小细胞交互（cal040/086/090/096）。此表是**模型辅助pilot**，不是人工真值性能；各折阈值不同，不是一个冻结部署阈值。来源支持2、1之类很小，不据此作统计显著性结论。原评分脚本通过固定输入清单物化，输出在交付包；本轮实际CPU断网复算见[校准原始输出][L6]、[各折原评分器输出][L7]。[S9]

### 6.3 校准断点与修复

- **循环背景阴性。** build_calibration.py:33–38按rgb_delta≤.001预选背景/死区；score_annotations.py:44候选阈值最低.002，因此这些proxy背景天然不会报阳性。本轮key的背景分数实际全0。[L6]应先按真实无输入事件和人工视觉确认选背景，禁止用待评估差分值筛背景。[S8][S9]
- **臂序偏斜。** 按window_id排序后取配额，同时用同一hash首位定X/Y；最终X107/Y2，Y仅最后两个delayed unknown。[L6]采样排序、臂随机化要用独立salt或独立seed，按来源/层平衡；新一轮重新盲化，旧标签保存不可覆盖。[S8]
- **层别不足。** 25个key_input都是短按键proxy，未建立持续方向键层；延迟只有9，且都来自同一个cruel_mines，盲标均unknown；应补真实持续键和跨来源延迟效果，不把数目凑成120即通过。[S7]
- **候选/帧协议不符。** 588唯一windows归成55个prestate，46个状态超过4候选，最多17；仅no-op重复有字段，candidate repeat0。[L6]所有horizons=[60,180,420]ms，不能替代12帧/每4帧协议。525旧官方receipt无匹配反事实帧已正确排除。[S7]
- **切分与teacher。** 438/150按declared provider切分；本轮source SHA交集0、prehash交集0，这是已有的好检查[L6]，但同源fork、共同assets和同状态变体仍要以origin-family传递闭包分组。teacher-only文件在独立裁决路径，模型输入必须白名单序列化，做teacher字段注入测试。[S7]
- **现有审计不可冒充同口径基线。** PR18是32×32、0–255像素、历史neutral阈值且依赖receipt/held/program；PR17是8帧ProgressLedger事件。当前paired-index缺同schema完整输入，不能重算二者后报统一召回/AUC。必须在同一批完整轨迹比较旧审计、简单帧差、matched-noop新审计；缺前史的行记不可评估。[C8][S11]

### 6.4 正式校准门（建议）

独立人类审查至少120个窗口，目标配额25短点击/25持续键/20延迟/25纯背景/25死区；配额是采样目标，标签允许unknown/缺项，不预指定正负。每例记录帧位、X/Y可见差异、动作臂猜测、变化对象、状态证据、不可见原因，单列未送达、背景、延迟与可见性不明。至少两人对阳性/分歧独立复核。

用source-family分训练/开发验证、同序列/同状态/同源变体保持同边；所有阈值在训练来源冻结。报告阳性支持、背景支持、known/unknown数量、每来源recall/FPR及置信区间，不把unknown排除后掩盖coverage。

**目标recall≥95%、纯背景FPR≤20%。任一可靠留出验证recall<88%或FPR>20%，立即阻断下游策略。88%–95%继续影子；样本不足继续影子。**本轮人类门未满足，模型pilot还暴露跨来源失稳；正式阈值不发布。

## 七、是否值得做候选排序

**决定：现在不进入排序训练或在线重排。** 当前未形成同检查点多候选真实任务效果的完整重复证据；独立官方probe仍未裁决task progress；也没有在独立开发来源上胜过稳定基线的排序评测。[S7][S14]

未来晋级同时满足：同一状态至少两合法候选的真实效果可重复区分；候选重复/对照合格；visible与teacher标签分开；来源留出上优于固定合法顺序及当前策略顺序；高分保护/低分破零合格。仅分数上升不证明所有子机制有效。

若继续，仅对已有合法候选施加有界软降权：例如非负原权重乘[0.8,1.0]，不删除候选，unknown不降权，只有一个合法非skip动作时保留原排序；冷却最多2次决策且要有恢复试探，skip不能因未知被自动抬到所有探索之前。独立开关默认off，日志保留原顺序、改后顺序、原因和回退。延迟动作、准备动作、隐藏状态动作最容易成为唯一有效动作，被过短窗口误判后会锁死任务，必须用这些反例验收。

回滚：任何可重复高分下降、唯一有效动作长期得不到尝试、teacher/不可见特征进入策略、unknown被作负样本、动作集合/官方回执契约改变，立即关闭重排并保留原日志。

## 八、三套可证伪的竞争假设

| 假设 | 支持与反证边界 | 单变量实验/预期 | 推翻与停止 |
|---|---|---|---|
| H1：执行资格和恢复门是主要瓶颈 | s22零请求、s23接受零派发；CPU证实mounted→REUSE分歧；45局39行零派发。6行已有大量派发零分说明H1不是所有病例的充分解释 | 同当前head、模型/预算/提示/数据，只开GGC_BINDING_REQUERY；先CPU前缀看gate→offer→proposal→receipt，再8游戏×2seed×2臂600s | 若绑定就绪而主要拒绝在shield/lease则换诊断位置；若派发增加但低分不破零，停止扩大H1范围，进入H2 |
| H2：动作语义/顺序和反馈质量是主要瓶颈 | public低分局有交互得分且controller active0；45局部分覆盖80%/90%仍零分。原始raw可能受启动/任务设计影响，需要matched task验证 | 固定H1后的执行链和预算；分别只启receipt-aware历史或上游Actor输入编译/时序；用匹配状态前缀+合法候选与teacher裁决验证真实步骤 | 若只像素变化/动作增多而task/score不变，否定该单变量；不把视觉效果分类器包装成任务策略 |
| H3：可用推理预算/规划质量是主要瓶颈 | 默认普通4.5s可在两次请求后耗尽，s21回包跨scene；但旧扩大预算将生成43→137却未提分，且混杂accounting | 执行和反馈链合格后，仅16/6→32/180，双方backend_reported；若有效再独立改变Coach思考或模型，全部其他设置冻结 | 扩预算仍无task效应即停止；不同时换模型、结构、预算；模型升级必须解释新增actor可用时间和已验证任务效果 |

## 九、两周内实施、实验与验收计划

日程按前置材料齐备后的工作日安排；GPU、正式提交和发布等待用户明确授权，现有Colab任务保持原状。所有真实实验/推理严格离线，使用新隔离运行环境，禁止H100，不读封存集、不改data、不合main。

| 段/时间 | 修改文件与入口 | 样本与限额 | 停止/验收与输出 |
|---|---|---|---|
| 1 诊断，D1–2 | scripts/run_wave16_g4_ab_suite.py::_runtime_telemetry；controller/compiler的只读fate事件；现有审查脚本可直接CPU跑 | 6个PR17+4个PR18反例；3局历史完整字段审计；16延迟组合。CPU首轮≤2h，无模型 | 保留每个已接受policy终态、首断点、budget/accounting、fallback、source hash；日志on/off动作逐字相同。产物runtime_diagnostics、fate.jsonl、manifest，缺数据保留null |
| 2 归因修复，D3–4 | controller.py bindings_ready与两道request门；PR18 Cell20影子window；build_calibration.py臂随机/采样、selector；新collector待实现 | 每补丁一个开关；running/queued/done×reset/restart、0.5/1.5/3/6s、背景/延迟/覆盖/crop。96checkpoint、≤1440重复分支上限 | 重复动作、旧代派发、后继owner被release、审计改变action，任一即停；unknown>45%暂停扩采集。输出prefix/snapshot hashes、合法候选、raw receipts/frames，不输出虚构分 |
| 3 回归，D5–6 | scripts/run_r19_cpu_validation.py；官方submission/agent.py；run_32game_soak_check.py；新测试与校准脚本 | 精确候选重跑原432项+新增用例；原8个跳过项（含真实生命周期及官方schedule/pointer项）单独补齐；32×120step只用允许的开发资产/生命周期场景。CPU≤4h | 不把skip变pass；effective_mode必须compiler且step_faults0；旧schema回放兼容。输出source_dirty=false、全部文件hash、offline proof、raw logs；缺真实资产则BLOCKED |
| 4 600秒配对，D7–11，获授权后 | 现有R19ablation入口；新普通通用入口/双臂runner需先实现并CPU验收 | 首轮8游戏×2seed×2臂×1重复=32局；确认补64局（前两seed第二重复32局＋第三seed两重复32局）；累计8游戏×3seed×2臂×2重复=96局、16游戏小时，另列冷启动与失败开销 | 同游戏/依赖hash、seed、viewport、600s/12000frame、模型/解码/budget/accounting/flags及样例路由；AB/BA平衡。每游戏失败即先诊断、不能丢失败后挑均值。高分/破零门见下 |
| 5 发布准备，D12–14 | build_submission_bundle.py；preflight；不可变run manifest；独立分支Draft PR | 1个冻结候选；冷启动/入口/生命周期验收；正式记分另起任务 | 当前rules、依赖许可、资产包、测试、600s门齐全后才提交审批。获授权才正式评分/发布；官方submission_id/SHA/score单列。现有main不合并 |

**高分保护（建议）：**同源码同seed成对，原始分至少baseline的95%，中位比例≥98%；归一分下降>0.02且重复出现立即回滚。对于2164基线，整数raw最低2056；对于2136上游基线，最低2030，不能固定用2055跨臂。至少覆盖3个开发来源，防只用一个自动生存或封顶病例。记录死亡、错误释放、有效actor时间，缺分母不给通过。

**低分破零（建议）：**至少2个独立开发来源、各3seed、每seed两重复；baseline0的病例至少2/3seed两次都出现可验证任务推进与正分，首次任务推进≤120s。增加accepted输入、背景动画或自动生存分不能给动作机制算成功。具体低分组必须在实验前冻结，不能看到结果后换组。

**600秒与正式计分分开：**600秒配对只检验开发假设和回归；正式结果只来自Kaggle真实submission。独立来源重复成功提高候选可信度，不把开发均值换算成预期榜分，也不承诺超过0.400。

## 十、可拆分补丁与旧行为兼容

交付草案未修改真实仓库。如进入实现，分别在独立分支形成独立提交与Draft PR，用户授权GPU/正式记分/发布前停在CPU验收。

1. **P0 diagnostics-only：**`01-preserve-runtime-diagnostics.diff` 新增已有router、policy、program、queue、fatal统计的落盘；后续加256条有界fate环和流式raw输出。每policy的终态是DISPATCHED / REJECTED(reason) / REPLACED / EXPIRED / RESET / UNKNOWN；超40帧且fresh/无活动tail只告警、不改动作。
2. **P1 binding requery：**`02-opt-in-unresolved-binding-requery.diff` 加 `GGC_BINDING_REQUERY=0`，开启时以纯bindings_ready同时替换route和wants_compile的“已有策略”判定；保留旧policy、预算、cooldown、shield。现有any-binding语义不擅自改all-required-roles，后者另作假设。
3. **P2 PR18影子window：**`pr18_shadow_window_draft.patch` 是对解包Cell20的审阅diff，不能直接对单行Notebook盲目git apply。保留老record/累计输出，新增window schema；等12帧/覆盖/epoch结束才结窗，仍写causal_label=INSUFFICIENT_EVIDENCE、ranking_eligible=false。需独立matched-noop数据才能因果裁决。
4. **P3 calibration contract：**采样排序、臂随机分离；独立背景选择；per-state≤4、多标签去重；明确reviewer_kind，不能仅靠字符串前缀认人类；正式指标达到支持与阈值门才calibration_ready；保留旧labels和review-key版本。已有--pilot继续用于模型辅助。
5. **P4 checkpoint collector：**新增counterfactual模式、snapshot/prefix恢复、合法候选、重复和teacher隔离；先CPU smoke，未实现前不在runbook给出可执行成功命令。
6. **P5 cancellation/deadline：**先增加Coach generation、cancel_result、blocked_slot_ms与request_deadline，再把剩余预算传到所有HTTP和fallback；running future失败取消不能只清current或无界增worker。实测新局不被旧reply更新、请求数与服务并发有上界、slot释放可测。

兼容原则：已有字段语义不改，新增字段schema_version化，missing保留null；旧8帧审计保留原名，新12帧窗口单列；默认新策略开关off；审计I/O失败保留action，但manifest明确audit_disabled原因；不更换官方Action/receipt/normalize契约，不写game ID/标题策略。

## 十一、复现与交付清单

交付包包括主报告、三个详细子审查、54行CSV、复算JSON、28项固定输入的SHA256清单与本地物化脚本、模型辅助盲标及冻结证明、CPU脚本与未应用patch。原仓库源码和原始归档通过固定SHA引用；物化脚本从预先准备的本地Git对象读取，并逐文件验证6.5MB输入，不改原仓库。代码/结果可离线重复，盲标本身是本轮模型辅助判断；重算不会生成新的人类标签。

在仓库内运行以下命令（预先具备Python、numpy与Pillow）。先复制到仓库外临时目录，避免物化和复算覆盖已提交证据：

```bash
GGA_AUDIT_REPO="$(git rev-parse --show-toplevel)"
GGA_AUDIT_WORK="$(mktemp -d /tmp/gga-r20-audit.XXXXXX)"
cp -a "$GGA_AUDIT_REPO/collab/reports/r20-6pro-review/outputs/6pro/." "$GGA_AUDIT_WORK/"
cd "$GGA_AUDIT_WORK"
unshare -Urn python -B prepare_audit_inputs.py --repo "$GGA_AUDIT_REPO" --dest .
unshare -Urn python -B audit_evidence.py --evidence-root evidence --output-dir rerun-evidence
unshare -Urn python -B runtime_counterexamples.py
unshare -Urn python -B pr18_offline_probes.py
unshare -Urn python -B argon_inputs/audit_packet_offline.py
```

这些命令不启动游戏、模型或GPU，不联网取依赖。真实重放/600秒/正式计分另按上文门控。任何材料缺失，产物应显式失败/unknown而不是生成占位通过。

本轮另在全新目录实际执行上述5条命令，28项输入哈希全部匹配；54行CSV、分数JSON和校准JSON与原产物一致，6+4个CPU用例通过。网络namespace独立、无外部路由，模型/游戏/GPU执行均为0。[离线复现凭证][L11]

### 固定主来源

[S1]: https://github.com/XDE10/generalist-gaming-agent/blob/b3ada7fd823b5669cbbf757a7f4f42fb483a4589/collab/reports/r16-g4/qwen-offline-smoke-followup/official-v1/kaggle-result-59306034.json
[S2]: https://github.com/XDE10/generalist-gaming-agent/tree/c85e6d246b0c77b876ef3b5af792d6d982c8abcc/collab/reports/r19-public-reference
[S3]: https://github.com/XDE10/generalist-gaming-agent/tree/99ec58ab5e00504d3d648e25f71fc3e983f8f3d7/collab/reports/r19-kaggle-paired
[S4]: https://github.com/XDE10/generalist-gaming-agent/blob/9610f893e7ecf437c904721ed20016e4dafb9b0e/collab/reports/r19-cpu/committed-validation/summary.json
[S5]: https://github.com/XDE10/generalist-gaming-agent/tree/47a0cd7909cdc48f29b311ef85ebe8904226aa13/collab/reports/r16-g4/colab-factor-seven-hours-20261204
[S7]: https://github.com/XDE10/generalist-gaming-agent/tree/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review
[S8]: https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/build_calibration.py
[S9]: https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/score_annotations.py
[S10]: https://github.com/XDE10/generalist-gaming-agent/tree/be7b10e28b7a3ad4dc283537bacaf25913b40908/references/gga-0388-stateful-coach
[S11]: https://github.com/XDE10/generalist-gaming-agent/blob/bd64619a0206bff35b330f47077058982ddb73c1/references/gga-0388-stateful-coach/agent.ipynb
[S12]: https://github.com/XDE10/generalist-gaming-agent/blob/b3ada7fd823b5669cbbf757a7f4f42fb483a4589/collab/reports/r16-g4/qwen-offline-smoke-followup/official-v1/official-gate.json
[S13]: https://github.com/XDE10/generalist-gaming-agent/blob/b3ada7fd823b5669cbbf757a7f4f42fb483a4589/collab/reports/r16-g4/colab-factor-ab-20261203/factor-ab.json
[S14]: https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/official-targeted-probe.json
[V1]: https://github.com/XDE10/generalist-gaming-agent/compare/21b22b1abdb7dbef0847f31a7b346bc41fa2f24f...9aa2cec8223265dbbeef71525d671dacdad777c4
[V2]: https://github.com/XDE10/generalist-gaming-agent/compare/cc67f172fd3a6ff2b93eef66a0f2708c8d6961c2...bd64619a0206bff35b330f47077058982ddb73c1
[V3]: https://github.com/XDE10/generalist-gaming-agent/compare/845956420da1daba38cf5f73277488cd89536fa2...9aa2cec8223265dbbeef71525d671dacdad777c4
[C1]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/controller.py#L1284-L1382
[C2]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/controller.py#L2584-L2666
[C3]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/submission/agent.py
[C4]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/chimera_agent.py
[C5]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/compiler.py
[C6]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/consultation_budget.py
[C7]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/queue_context.py
[C8]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/control_metrics.py
[C9]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/scripts/run_wave16_g4_ab_suite.py
[C10]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_compiler/program_runtime.py#L535-L578
[C11]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/scripts/collect_source_teacher_data.py#L389-L408
[C12]: https://github.com/XDE10/generalist-gaming-agent/blob/9aa2cec8223265dbbeef71525d671dacdad777c4/src/game_forge/source_teacher.py#L819-L855
[W1]: https://generalistgaming.org/faq/
[W2]: https://generalistgaming.org/benchmark/

[S6]: https://github.com/XDE10/generalist-gaming-agent/blob/a4cd22fa2111c284f9a820cafe780e98a607f6d9/collab/reports/r19-public-reference/PAIRED_RESULTS.md
[L1]: ./audit-output/evidence-recalculation.json
[L2]: ./runtime_counterexamples.json
[L3]: ./pr18_offline_probe_results.json
[L4]: ./argon_inputs/model-assisted-blind-labels.jsonl
[L5]: ./argon_inputs/blind-freeze-receipt.json
[L6]: ./argon_inputs/calibration-audit-results.json
[L7]: ./argon_inputs/existing-scorer-pilot-output.jsons
[L8]: ./audit-output/evidence-ledger.csv
[L9]: ./pr-snapshot.json
[S15]: https://github.com/XDE10/generalist-gaming-agent/blob/790406ce6d575fc3e254566ea96fcb72f2476a43/collab/reports/r20-6pro-review/inspect_checkpoints.py#L14-L25
[L10]: ./access-and-version-checks.json
[L11]: ./package-validation.json
