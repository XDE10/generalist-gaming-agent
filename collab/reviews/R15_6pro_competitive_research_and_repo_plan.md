# R15｜Generalist Gaming Agent：当前高手、往届优胜方案与本仓库的具体突破口

**研究日期：2026-12-03，北京时间。**  
**仓库：** `XDE10/generalist-gaming-agent`。  
**本轮核验的 main：** `e6d15249d3c57a1a6a1235688e293e244f1e32ba`（简称 `e6d1524`，提交时间北京时间 2026-12-03 12:55:42）。  
**公榜快照：** 北京时间 2026-12-03 15:00:06；来自第三方对 Kaggle 的公开采集，非直接读取的官方实时榜。  
**工作范围：** 比赛资料、公开方案、GitHub/Hugging Face 原始材料与实际源码审阅；未修改项目代码、未合并 PR、未启动 GPU 训练或推理、未提交 Kaggle。

本文遵循仓库 `collab/PROTOCOL.md`，把完整证据与实施建议放在独立评审文件。文中的“作者报告”“静态源码事实”“本轮推导”“待实测假设”含义不同；没有将公开 notebook 标题、往届冠军成绩或静态 benchmark 误写成本仓库已实现的成绩。

## 0. 先给判断

**我建议继续 Game Compiler 主线，同时建立一个真正可复现的同场强基线，把主要新增投入放在时间证据和动作价值上。现在没有足够证据支持推倒重来，或直接换一个所谓通用游戏模型就能进入前五。**

本次最值得带走的五个结论：

1. **当前前五的完整 GGA 提交没有被公开核实。** 可以确定排名，可以读到榜首 Daniel Franzen 的 ARC-AGI-3 获奖方案，也可以读到本场约 0.32–0.37 的公开方案链；不能把后二者冒充前五当前的私有实现。
2. **本场可读方案的主要工程经验非常具体：开始菜单、动作反馈错位、长动作被后续回复打断、画面裁剪及坐标映射。** 这些直接决定模型的想法有没有在游戏里发生。后台 coach 和模型升级的单独收益，公开记录并未充分证明。
3. **你们已有异步编译、低延迟执行、短宏、因果证据、两层记忆、进度信用与恢复流程。** 再建议“做快慢双系统”“加记忆”“加 Bandit”会重复已有工作。PR10/11 也已覆盖一部分上一轮发现，不能当成尚未动手的新问题。
4. **这次有两个新的、可定位的能力缺口：** 生产 VLM 的三张图来自同一帧，真实历史和执行账本没有充分送入模型；`exec_constant_velocity` 的 HUD 进度项对同一帧所有候选动作相同，本身无法改变动作排序。
5. **最值得对照的模型路线是 Qwen3.8-Flash-Next W4A16 + Pennyroyal/SGLang + MTP。** 它已有同场公开运行材料，但与现有全 GPU Transformers 加载器不兼容。先独立复现、再考虑接入；NitroGen 及其社区加速版暂列低优先级实验。

以下给出依据和可以交给工程 Agent 的具体实验。

## 1. 这个比赛实际在考什么

### 1.1 本轮读到了哪些官方材料

直接读取了主办方的 [Competition][S01]、[Benchmark][S02]、[FAQ][S03]；另外通过公开文本镜像读取了 [Kaggle 官方 Data 页][S04]正文。Data 页给出了比 FAQ 更具体的接口、时间和计分说明。主办方 Competition 页列出总奖金 5 万美元、截止日期 2027-03-01。[S01]

**仍有一个明确的读取缺口：** Kaggle Rules 的普通页面只返回动态页面外壳，公开文本读取仅得到 `C. GENERAL COMPETITION RULES`，没有取得本赛 A/B 专属条款；也没有取得官方 `scoring.py` 实现。因此不能声称已逐字核验全部规则。单卡 RTX PRO 6000 96GB、总 9 小时等约束，本轮依据仓库已经整理的 `docs/PROTOCOL_FACTS.md` 和公开运行栈交叉核对，不能把它们伪装成刚读到的 A/B 原文。外部数据和模型许可的比赛专属要求，需要以完整 A/B 条款为准。

### 1.2 与算法选择直接相关的事实

| 官方 Data 页的约束 | 对实现的直接含义 |
|---|---|
| 32 个游戏，每个 10 分钟；同一个 Agent 实例连续运行 | 一分钟测试只能筛查；还需要长局稳定性、跨局状态清理与内存检查 |
| 4 个公开样例；其他 28 个只给截图、目标和控制简述 | 必须从许可观察辨认控制和机制；不能依赖隐藏游戏名称 |
| 20 FPS，每 4 帧一个决策点；世界在思考时继续运行 | 5Hz 是决策网格；模型延迟会改变行动时刻和最终收益 |
| 除 `skip` 外，新回复替换剩余输入程序 | `wait` 也会替换程序；程序承诺、提前中断和真实执行记录很重要 |
| 有当前帧、期间帧、最多 8 张先前完整帧 | 时间证据有官方输入来源，不必凭单帧猜全部动力学 |
| 启动最多 15 分钟；单次决策最多 90 秒 | 必须测完整离线冷启动；90 秒是终止上限，绝不是实时控制的可接受目标 |
| 公榜 16 场含 4 个样例；私榜另外 16 场 | 公榜与最终泛化分开报告，样例脚本收益不能代表私榜收益 |

以上依据 [S04]。仓库的约 130ms 本地控制预算，是为尽量赶上下一个决策网格预留传输时间的工程目标；不要把它和官方 90 秒硬超时混为一谈。

### 1.3 分数和榜单应怎样解读

官方 Data 页的定义为：

\[
s_i=\operatorname{clip}\!\left(\frac{v_i-f_i}{h_i-f_i},0,1\right),
\qquad S=\frac1{16}\sum_{i\in\text{对应榜单}}s_i.
\]

其中 `floor` 是空闲基线，`human` 是人类基线。**1 表示达到该基线后截顶，不表示数学意义的绝对最优。** 最终最多选两个提交，取较好的私榜成绩。[S04]

我的推论是：优化方向应同时考虑“救活零分游戏”和“提升已能玩的游戏”。例如，在一个 16 场等权集合里，把一场从 0 提到 0.5，均分增加 0.03125；把一场从 0.9 提到 1，只增加 0.00625。该算例不预测真实涨分，但解释了为什么启动、角色识别和完整动作执行可能比继续磨一个强项更值得投入。

## 2. 目前前几名是谁，究竟能知道多少

### 2.1 可核对的前五快照

来源是 [Logical Arbitrage 的公开榜单 JSON][S05]，快照时间 **2026-12-03 15:00:06，北京时间**，共 1330 队。本轮结束前再次读取，快照未变化。[CLIST 的独立采集][S06]可核对前五顺序及四舍五入分数。

| 排名 | 显示名 | Kaggle 用户名 | Public 分数 | 快照提交次数 |
|---:|---|---|---:|---:|
| 1 | Daniel Franzen | `dfranzen` | **0.588** | 25 |
| 2 | Majkel | `majkel1337` | **0.505** | 10 |
| 3 | Elias T.-H. Shieh | `b05204047elias` | **0.494** | 26 |
| 4 | Android | `pardheev` | **0.490** | 22 |
| 5 | Keith Tyser | `keithtyser` | **0.477** | 35 |

第三方榜单可能滞后。主办方网站首页另有明确标为 placeholder 的演示榜单，本报告没有使用。采集 JSON 中未验证的奖牌边界也没有作为事实引用。

### 2.2 能说与不能说的内容

**Daniel：** 其个人站、GitHub `da-fr` 的 ARC3 报告和 Kaggle `dfranzen` notebook 相互链接，可以核实身份关联。[S07][S08] 但没有发现他明确公开“本场 0.588 就由哪些模块、训练数据、模型和超参数产生”的材料。

**其他四位：** 未取得能核实其当前完整提交的公开实现。Elias 的页面重启提醒被其他参赛者源码署名引用，但原帖未成功读到；这只能算二手归因，不能解释其全部分数。

因此，对“他们到底怎么做到”最准确的回答是：**目前无法还原前五的完整配方。能扎实研究的是本场公开代码、榜首在相邻比赛的公开经验，以及有源码或论文的往届优胜方案。**

### 2.3 0.588 不能只用四个样例脚本解释

官方已确认公榜是 16 场、包含 4 个样例，每场最高 1。按公布的三位小数分数计算，即便 Daniel 的四个样例全部满分，另 12 个公榜隐藏游戏仍需平均约 0.451：

\[
\frac{16\times0.588-4}{12}=0.450666\ldots
\]

这是由规则和显示分数推导出的近似下界；未取得未四舍五入的内部成绩，不能声称更多位的真实精度。它说明榜首在公榜的非样例部分已有实质能力；**它不证明另外 16 个私榜游戏也能达到相同水平，更不揭示具体算法。**

## 3. 本场公开强方案：实际读到的代码和实验

### 3.1 研究对象和证据等级

读到了 `yasumorishima/kaggle-competitions` 的完整 [base_v10.ipynb][S09]，共 33 个 cells；配置、服务启动、HTTP 后端、actor/coach、开局处理、样例求解器和最终路由均有可读源码。它沿用了 [kozykappa][S10]、[QwenFN agent][S11]、[background coach][S12] 等公开方案。部分 Kaggle notebook 页面本身只有壳，实际代码核查使用 GitHub 镜像。

这一谱系出现过 0.326、0.360 标题及后继个人最好 0.370 的记录。**这些是作者记载的提交结果，本轮没有复现；0.370 也不是目前前五。**

### 3.2 它如何把一个大模型变成能运行的代理

| 部件 | 公开实现的做法 | 对我们的可借鉴点 |
|---|---|---|
| 开始菜单 | 根据画面与说明里的控制，先让游戏真正进入玩法 | 单独统计启动率、误确认和耗时；不能把一直停在菜单视为正常低分 |
| Actor | 低延迟生成短动作程序，减少输出 | 测截图到动作真正生效的时间，不能只报 tokens/s |
| Coach | 后台低频分析，一次只允许一个请求在途，丢弃过旧建议 | 用消融检验它是否改善决策；不能假设多一条推理线程就更强 |
| 动作持续 | 让有限程序完成承诺区间，用 `skip` 保留正在执行的输入 | 计划长度必须与实际执行长度对应，场景变化时允许中断 |
| 反馈归因 | 修正屏幕变化被记到刚发出的命令、而非实际致因命令的问题 | 用 receipt、动作暴露时间和前后画面对齐标签 |
| 画面处理 | 有条件去除平坦背景，正确恢复鼠标坐标 | 先增加有效游戏像素，保留全局定位和可靠坐标变换 |
| 四个公开样例 | 按 ID/简述路由专用脚本 | 只能用于解释公榜组成；与本仓库禁止游戏特化的约定不符 |

代码证据见 [S09] 的 cells 0、5、7、9、12、18、21、30。公开实现中的约 0.25 秒 actor slot 是调度设置，不能解读为实测每次都满足我们约 130ms 的本地控制预算。

### 3.3 原始实验记录揭示了什么

以下全部为 notebook 作者报告，未由本轮复跑：[S09]

| 配置或实验 | 记载结果 | 合理解释 |
|---|---|---|
| Gemma4 31B + 开始菜单处理 | 公榜 0.138 / 0.142 | 可作为当时配置的重复记录 |
| 再加入四个样例求解器 | 0.317 | 很大一部分公榜提升来自已知游戏专项能力 |
| 换 QwenFN + 开局处理 + 样例求解器 | 0.318 | 这组记录不能证明单靠换模型取得巨大收益 |
| 再加 coach | 0.326 | 作者自己承认 0.008 的变化未超出可信噪声判断 |
| 11 个 jam 游戏，开局处理开/关 | 两轮均分 0.604/0.610 对 0.365/0.496 | 开局处理具有样例之外的局部证据，但不是完整比赛复现 |
| 更快的小 Gemma | 0.46 秒/回复对 0.87 秒；分数 0.036 对 0.091 | 推理更快与控制更好之间还隔着决策质量 |

作者还记录了重启处理、分数局部裁剪和点击重瞄等没有明确收益的尝试。这里的重要教训是：**每个看起来合理的模块都需要闭环验证。** 我们应该优先复现控制语义和测量方法，不能照抄单个最佳版本标题后宣称已追上高手。

### 3.4 方差不能用不同版本混算

公开统计文件中，同代码记录 `0.326/0.328/0.322` 与 `0.138/0.142` 的样本标准差分别约为 0.0031 和 0.0028，样本非常少。[S13] 某个约 0.0164 的更大波动估计，混入了改变图像尺寸、coach 行为或 reload 逻辑的不同版本，依赖“这些改动真实效果为零”的假设。

所以不能断言 0.370 纯属运气，也不能断言某个后继修复有害。官方 Data 页说通常重复提交会波动 0.001–0.01，但这也不是所有代理共享的固定误差分布。[S04] 正确做法是固定同一产物重复运行，再做单变量配对，而不是把版本迭代的散布全当作随机噪声。

## 4. 榜首 Daniel 的往届公开方案，真正值得借什么

Daniel 的 [ARC-AGI-3 Milestone 2 报告][S08]属于有获奖身份、可读代码和具体工程细节的强证据。他是该轮里程碑奖金获得者，公开方案报告 ARC3 公榜成绩 27.89；这不是 GGA 分数。[S07][S08]

其公开路线是在 Duck harness 上改进观察、可执行工具、上下文和推理栈；最终采用 Qwen3.8-Flash-Next 的量化服务、CPU 上的 PLE 与量化 MTP。对 agent 暴露关键中间帧、死亡前反馈和对象变化，修正新动作与旧反馈的混淆，并复用成功的代码工具。[S08]

**负结果同样重要：** 他报告结构化世界模型会反复带回过时事实，自动摘要没有明确收益，自动动画拼图有时更差；一些复杂保护和验证提示也未稳定改善结果。其多游戏并行、大上下文与预算调度建立在 ARC3 的交互条件上，不能直接复制到 GGA 的实时顺序会话。[S08]

对我们的具体推论有三条：

1. **优先改善模型能观察到的因果证据。** 如果模型没有看见碰撞、落地、死亡前一刻，扩大参数量也可能只是在更自信地猜。
2. **记忆应该可撤销、可过期、有来源。** 我们已有这方面结构；新增摘要或世界模型应证明它增加有效知识，而不是循环重放错误结论。
3. **缓存和推理优化服务于真实闭环。** 相同模型即使生成更快，若返回时目标已经移动、坐标映射错了或程序被替换，收益仍可能为零。

这些是基于往届经验提出的设计推论，不能表述成“当前 0.588 就是这么做出来的”。

## 5. 往届类似比赛：哪些获胜机制可迁移

选择案例的标准是有作者论文、官方结果或作者代码，并明确它和 GGA 的差别。固定游戏上的夺冠，不等于已经解决陌生像素游戏。

### 5.1 Lux AI Season 3 第一：Flat Neurons

冠军 [作者仓库][S14]公开了多智能体 IMPALA、奖励缩放、冻结教师的 KL/价值约束、历史对手池与按预算使用推理增强。最终模型约 15 亿环境步、3–4 天，总实验超过 200 亿步；不能把它包装成廉价即插即用方案。

**我们可借：** 学生更新时保留已验证能力；对旧版本和不同场景家族持续回归；额外推理按实测净收益启用。**不能搬：** 固定 Lux 世界的权重、结构化观察，以及高速模拟器带来的训练预算优势。

### 5.2 Lux AI Season 3 第三：aDg4b

第三名 [作者复盘与代码][S15]从前两名回放做模仿学习，用两张 U-Net 分别处理单位动作和攻击目标。特别重要的是严格恢复示范者当时可见的观察历史，据此重建障碍、奖励位置及隐藏参数估计，并清理没有信息量的片段；不能直接使用回放里的全知状态。

**对我们最直接的启发：** 在许可的本地训练环境中，让慢教师或规划器收集成功轨迹，训练小模型预测动作收益、风险或技能完成概率。学生只看部署时拿得到的截图、时间和已验证控制。源代码真值可以用于离线标注与上界诊断，不能成为提交代理的隐藏输入。

### 5.3 Procgen NeurIPS 2020：TRI 的 PPG 和训练稳定性

[正式总结论文][S16]最终评估表中，TRI 在泛化与样本效率两栏为第一，数值 0.6083/0.7680，基线为 0.2002/0.3695。方法包括单网络 PPG、辅助阶段随机平移、奖励归一化和超参数搜索。但[颁奖公告][S38]和最终评估表的口径不同，因此本报告不笼统称其“双料奖项冠军”。

关键限制是：比赛会在隐藏游戏上重新训练算法，每游戏预算 800 万步。这与 GGA 第一次见到游戏后的十分钟实时操作差别很大。[S16]

**我们可借：** 严格区分未见关卡与未见机制；平移等增强逐项消融。左右翻转、旋转若改变控制语义，必须同时正确变换动作。不能把“某论文增强有效”升级成“我们的截图增强一定涨分”。

### 5.4 国内相关案例：南科大 Xybb / DORL，GVGAI 2020 第一

[作者论文][S17]报告 Xybb 使用 DQN 和全局/局部双观察、图块编码，每游戏约 20 万训练步，在 2020 榜单第一。但其测试是已知游戏的新关卡，180 局赢 10 局，随机基线赢 4 局。2021 年没有参赛提交，后续 Arcane 是基线，不能称为当年冠军。

**我们可借：** 已确认可控角色后，用全局低分辨率画面理解路线，用局部高分辨率看危险和接触。**前提：** 角色定位、镜头变化和对象尺度要可靠；不能假定陌生游戏都有规则网格。作者交互演示见 [S18]；[项目页][S39]给出了[DORL 代码入口][S40]，该代码仓库本轮未成功展开审计。

### 5.5 NetHack Challenge 2021：AutoAscend 第一，前三是符号系统

[官方报告][S19]确认总榜前三来自符号赛道；神经赛道第一 RAPH 也在符号与神经策略间切换。固定规则知识、规划与分层恢复可以非常强。同时，评估中没有 agent 完成 ascension，一些策略通过早期战斗积累分数，说明高分和最终游戏目标并不总一致。[S19]

**我们可借：** 保留编译后执行器、可验证事实和技能恢复；学习模块补未知语义和感知。**不能搬：** NetHack 专家规则、结构化 NLE 观察，以及它们长期熟悉固定规则的优势。AutoAscend 代码在 [S20]。

### 5.6 MineRL BASALT 2021：KAIROS 第一及最像人类奖

[作者论文][S21]把导航模仿学习、人工标签训练的状态分类器、动作里程计和工程化状态机结合起来；为状态识别标注了 81,888 张图像。混合方案总体有优势，但并非每个任务都优于将导航替换为手工策略的对照，造房任务就是反例。该对照仍保留学习得到的状态分类器，不能称作完全不用学习的系统。

**我们可借：** 选择高频且可验证的感知事实训练小模型，例如落地、目标消失、交互是否完成。现有技能编排可以直接消费这些输出。**限制：** 他们提前知道 Minecraft 四个任务和动力学；我们的碰墙、镜头移动、按键未生效都必须由真实观察校验，不能只按发出的动作积分位置。源码见 [S22]。

### 5.7 国内固定游戏竞赛的补充筛查

还检查了腾讯开悟公开方案：`wty-yy/kaiwu_taichu` 的年度/赛道结果，以及 `bianyh/2026-Tencent-AI-Arena-D1-Regional-Final` 自述的区域决赛第三。[S23][S24] 不能把半决赛第一写成全国冠军，或把区域第三写成全国第三。这些固定游戏系统中的实体编码、循环网络、PPO 和合法动作掩码可作训练工程参考，但其结构化输入与本赛差距更大，因此不作为优先迁移主线。

## 6. GitHub / Hugging Face：哪些值得投入，哪些先放后面

### 6.1 第一候选：Qwen3.8-Flash-Next 的已公开运行栈

| 部件 | 已核实的资产 | 当前建议 |
|---|---|---|
| 基础架构 | [Qwen 官方模型][S25]，配置 `qwen4_exp` | 使用真实架构与原生模板，不能冒充旧 Qwen family |
| 主权重 | [Intel W4A16 AutoRound][S26] | 固定 revision、量化配置与离线文件清单 |
| 推测解码 | [Albucino FP8PLE 变体][S27]中的量化 MTP 资产 | 区分完整模型与只提取 drafter 的用途 |
| 服务引擎 | [Pennyroyal / SGLang RTX PRO 6000 fork][S28] | 复现公开 notebook 的兼容 Python、wheelhouse、缓存和服务参数 |
| 首个实验形态 | localhost HTTP 独立模型服务 | 先成为对照或教师，再适配现有 CompilerBackend |

官方卡列出 125B/6B active，同时另有 51B n-gram embedding 与 4B MTP；不能直接用 `125B × 4bit` 算完整内存。许可证为 **Qwen Community License 1.0**，不是 Apache 2.0。[S25][S26]

公开 GGA notebook 使用独立 Python 3.12 服务环境，context 32768、最大并发请求 2，配合 FP8 KV 和 MTP；actor/coach 输出上限分别为 56/260 tokens。[S09] 这些是复现参数，不是我们已经测过的最佳值。Daniel 的主模型路线保留 BF16 PLE 并利用系统 RAM，不能把“从 FP8PLE 变体提取 drafter”和“整个主模型都使用 FP8PLE”混写。[S08]

**为什么不能直接改 `model_dir`：**

- `compiler.py:1326` 的模型族识别仅覆盖 `qwen3_5`、`qwen3_vl`、`gemma4`。
- `compiler.py:1588` 的驻留检查要求参数和持久 buffer 位于 GPU，并拒绝 offload hooks；允许不需要梯度的 CPU 非持久 buffer。`:1643` 的加载路径固定全 GPU。
- 当前量化与 Transformers `generate` 路线，并不等价于 AutoRound + 特制 SGLang + MTP 服务。

所以应增加独立服务实验，而不是全局放宽现有显存驻留检查。该实验要一起测系统 RAM、GPU 内存、冷启动、视觉预填充、解码、过期率和完整动作延迟。**先把 Gemma BF16 留作冻结对照**，模型挑战者凭同条件闭环结果晋级。

### 6.2 NitroGen：有价值的研究资产，尚不是现成冲榜替代品

[官方 NitroGen][S29]是约 500M 的视觉动作模型，当前只看最后一帧，官方明确列出长程规划、自主改进和完全陌生游戏能力的限制。其动作是游戏手柄按钮/摇杆 chunk，与本赛键鼠工具、20 FPS 和绝对鼠标坐标并不天然对应。

社区确实发布了 [FP8/NVFP4 ONNX 资产][S30]，但主要是模型子模块，并非整个可部署代理；4-step/16-step 指去噪迭代数，不能解释为执行 4 帧/16 帧。

本轮还静态审查了 [inference-pipeline-benchmark][S31] 的 `138e7939c9f8fc9a688f345d3bf0b6c117ff068b`：`serve_nitrogen.py` 中 steps 选择了文件/cache，却没有设置官方外层采样的 `num_inference_timesteps`；seed 被解析但未在推理分支消费；`nitrogen_exec.py` 的 CUDA Graph 分支返回原模型。[S32][S33] 因此相关开关与标签不能直接证明所声称的执行方式已经生效。

再加上 quickstart 的示例数字、合成输入和 NVFP4 skip，**43ms 不能作为本赛真实闭环速度或得分证据**。这是静态审查结论，本轮没有 GPU 复测，也没有对作者动机作判断。[S34]

如要尝试，先用官方未量化版本，在动作语义可映射的少量游戏上验证“短前缀动作建议”是否有价值，再比较 FP8；保留现有控制验证、epoch、TTL、receipt 和中断条件。它更适合作为候选动作生产者，不适合作为直接输出 `ggc_policy_v2` 的替换编译器。

### 6.3 三类辅助资产

| 资产 | 具体用途 | 边界 |
|---|---|---|
| [REGENT][S35] | 检索成功示范，给技能或动作提供先验 | 新环境实验使用少量示范；不能当作无示范陌生游戏能力证据 |
| [crisp-game-lib][S36] | 做真正可运行的单键、点击、悬停、时机等训练游戏与机制变体 | 没有证据表明比赛隐藏游戏就来自这里；按来源与机制留出 |
| [PufferLib][S37] | 训练小技能策略和组织 RL 数据流程 | 框架环境吞吐不等于浏览器小游戏吞吐，也不是通用冠军权重 |

继续扩充模型名单的边际价值已经不高。当前需要的是把一个强基线完整跑通、找到失败类别，并验证一个新增能力。

## 7. 对照真实 main：已经有什么，实际缺在哪里

### 7.1 读取基线的可信度

从远端读取 main SHA 与递归 tree 后，逐个校验本地快照中 261 个 tracked 文件的 Git blob SHA1，全部匹配，无缺失、无不一致。**这证明快照等同于 `e6d1524`，不表示全文读完全部 261 个文件。** 本轮团队全文读取了协议要求的 22 个核心源码文件，另读协议与任务上下文，其他文件按具体问题定向读取；清单在附录。

本节 `file:line` 均对应 [固定提交 e6d1524][R00]，避免 main 更新后行号漂移。

### 7.2 不应再被当作新建议的已有能力

| 能力 | 源码证据 | 本轮判断 |
|---|---|---|
| 异步慢模型、代际/过期控制 | `compiler.py:589` 起的 AsyncCompilerWorker；controller 的安装链 | 已有结构，应测有效策略覆盖和过期浪费 |
| v2 策略与语义角色进入执行器 | `controller.py:1612` 附近 | 不能说角色只是 JSON 装饰；v3 另需区分生产接入 |
| 动作前后归因 | `action_ledger.py:3` 的契约及 `:225` 起记录链 | 已理解前后时序；需与真实派发/回执保持一致 |
| 同游戏重开记忆、新游戏清理 | `memory.py:49`；`controller.py:282`、`:669` | 已有两层记忆，无需再造记忆模块 |
| 多类低延迟执行器 | `policy_engine.py:565` 射击、`:847` 网格 BFS、`:930` 回合、`:998` UI | 是否产生有效收益取决于事实、参数和机制适配 |
| 宏执行与守卫 | `macro.py:96`、`:195`、`:282` | 已有计划验证、回执和动作段限制 |
| 在线控制证据 | `evidence_extractor.py:802`、`:863`、`:905` | 已有重复样本、receipt、静默对照和相机补偿 |
| 技能分配与进度信用 | `progress.py:226`、`:352`、`:408` | 已区分 accepted/effect/scored/harm；收益取决于标签可靠性 |
| 开始菜单闭环 | `ui_bootstrap.py:932`、`:1108`、`:1255` | 已要求接受回执、旧菜单退出和正向玩法证据 |
| 配对比较与来源聚类 | `runner.py:623`、`:638`、`:729` | 已有严格比较和指纹，应利用它而不是另起评测框架 |

另一个容易误判的点：`identify.py` 有旧阶段式辨识代码，但不能仅凭阶段常量就断言生产每局固定花一分钟探测；需要看 controller 的实际调用。当前控制证据应沿 `OnlineEvidenceExtractor` 的生产链判断。

### 7.3 main 已修与 open PR 要分开

`e6d1524` 已把 policy expired、scene、stall、harm 等信号接入 Orchestrator 的 EXPLOIT refresh。不能继续把该接线描述成 main 尚未修复。

| PR | 本轮状态与 head | 已提出的工作 | 本报告如何处理 |
|---|---|---|---|
| [PR10][R10] | open；`69d80b7f229e0b4340b9075b83d71a997c350cca` | 观察新鲜度、因果控制证据、延迟/释放/旋转/跳跃证据及 UI 恢复 | 属于待集成验证的既有工作，不重复立项 |
| [PR11][R11] | open；`87c29db63df040f960a3154057fa95a39c129a2d` | 隔离 ZIP 评测、真实 agent/配置追踪、编译预算结算和有效策略刷新 | 不把尚未合并功能算作 main 已具备，也不把 CPU 检查算作 GPU 涨分 |

本轮没有合并这些 PR。它们进入集成分支后的真实游戏结果，才是后续模型实验应建立的基础。

### 7.4 新发现 A：模型没有真正获得时间序列

证据链非常直接：

1. [`contracts.py:123`][R01] 的 `CompileRequest` 只有一个 `image_jpeg` / `image_path`。
2. [`frame_view.py:403`][R02] 构造请求，`:428` 写入当前 `obs.image`。
3. [`compiler.py:1170`][R03] 解码这一帧，生成一张最高 640 的全图、两张最高 448 的裁剪。
4. `compiler.py:1261` 序列化状态，只送最后两条 progress 和简化 targets/affordances；request 里的 ledger、完整实际动作历史、目标速度没有对应完整输出。
5. `compiler.py:1340` 每次建立 system + 固定例子 + 当前图文，没有跨回合图像上下文。

所以当前的三图是**一个时刻的三个视角**。CPU 跟踪器有轨迹，不能自动推出 VLM 看到了同样的时间信息。官方 `obs.frames/history` 已提供历史来源，[S04] 这个信息缺口不是接口完全不给历史造成的。

**建议实验，不宣称必涨分：** 在相同视觉 token、输出 token 和总时间预算下，对比现有单帧+两裁剪与 2–4 个按事件选择的真实帧/动态 ROI。每帧标明时间、epoch 和实际生效动作，重点保留动作前后、接触/落地、失败前一刻。不能把计划动作当实际动作，也不能无条件塞满所有中间帧。

需要单独测小物体、文字和分辨率损失；如果四帧把每张图压得不可读，即使时间信息更多也可能变差。

### 7.5 新发现 B：进度项尚未表达“哪个动作更能得分”

[`policy_engine.py:735`][R04] 的 `exec_constant_velocity` 在 `:765` 遍历候选动作，`:779` 的效用包括：

```python
u = (w_s * (ttc / H)
     + w_r * (1.0 - min(rd, diag) / diag)
     + w_p * world.hud_slope
     - w_s * coll
     + explore_bonus)
```

同一帧候选循环中的 `w_p * world.hud_slope` 不随动作变化，因此：

\[
\arg\max_a\{f(s,a)+w_p\,\mathrm{hud\_slope}(s)\}
=\arg\max_a f(s,a).
\]

**这是建模能力边界，不是运行异常。** TTC、预测位置到奖励距离、碰撞项已经随动作变化；不能说执行器完全不考虑后果。但把 `w_p` 调大，并不能单靠这一项让它选择“更可能增加进度”的动作。

可试的小模型接口是：

\[
U(s,a,d)=U_{\rm existing}(s,a,d)
+\lambda_g\widehat{\Delta G}(s,a,d)
-\lambda_d\widehat{P}(\text{death}\mid s,a,d)
-\lambda_u\widehat{\sigma}(s,a,d).
\]

这里 `d` 是持续时间，模型只给现有合法候选排序，现有硬守卫继续生效。收益和风险标签必须来自真实生效动作、可归因观察及训练环境的可信结果。该设计是本轮提出的实验，不是历史冠军证明过的本赛配方。

### 7.6 新发现 C：允许某个事实名，不代表已有在线生产者

[`facts.py:24` 起][R05]的 `target_resolved`、`bought`、`lane_aligned`、`landed`、`phase_hit`、`content_changed` 等仍有 `producer=None` 的保留项。

其中需要特别区分：`landed` 宏事件仍是保留事实，但 `facts.py:32` 已注册 active 的 `on_ground` 状态，`evidence_extractor.py:667` 有生产者，`policy_engine.py:889` 有消费者。不能把事件缺口误写成系统没有地面状态识别。

应先从失败轨迹选最常卡住的 1–2 个事实，验证已有生产者覆盖和准确性，再补事件转换、置信度、时效、撤销条件和反例。例如，平台类游戏若败在落地后没有继续，应先核对 `on_ground` 估计与宏完成条件；点击购买类游戏若不知道点击是否有效，再验证内容变化与交易结果。没有实际失败频率前，不应武断排定所有事实的价值。

### 7.7 新发现 D：静态模型 benchmark 与生产调用不完全一致

`scripts/ggc_blackwell_bench.py` 本轮全文审读了 1844 行。[R06]

| 位置 | 静态源码事实 | 对结论的限制 |
|---|---|---|
| `:279` | full≤384、crop≤512 | 生产是 full≤640、crop≤448，速度/质量不能直接等同 |
| `:466` | formal200 的 `compile_one` 调用没有 `policy_v2=True` | 默认 DSL v1，而生产默认 v2；不是同一提示与输出任务 |
| `:685` | P0 并发测试回放截图并构造 observation | 能测 CPU/协议开销，不能证明真实浏览器操控效果 |
| `:1609` | CPG v3 是静态图 paired 评估 | schema、角色 F1 不等于通关或得分 |
| `:1695` | v3 `completed` 条件较宽 | 不表示旧分支全部质量门槛通过 |

应保留这些测试，但给它们明确名称：结构化输出质量、系统性能、真实游戏闭环是三个层级。先对齐生产 schema、提示词、图片、backend 和实际配置，再让闭环成绩决定模型是否晋级。

### 7.8 部署验收仍须证明真实模型真的在运行

- `runner.py:838` 默认 1200 帧，20 FPS 下只有 60 秒。
- `lockstep_adapter.py:631` 附近主要构造 heuristic/replay 后端；按 case 创建 agent 不等于一个实例连续 32 场。
- `submission/agent.py:29` 默认 rule；真实模型路径依赖有效配置，失败时可能回退。应检查 `effective_mode` 与 `fallback_reason`。
- `build_submission_bundle.py:135` 的模型检查主要核对元数据，记录 `weights_loaded=False`；`:321` 的 smoke 强制 rule。

这些检查证明包结构、导入和基础协议有用，**尚不能证明最终模型在离线 Kaggle 环境成功加载并稳定运行完整会话**。[R07][R08][R09] PR11 已在补相应验证路径；后续仍要真实 GPU 和完整时长结果。

## 8. 我建议怎样推进，才能知道是否真的在接近前几名

下面是研究与工程计划，全部标为 **待实测**。本轮没有执行这些实验，也不承诺某个分数区间。

### 8.1 阶段 0：固定可比较的运行产物

在集成分支处理 PR10/11 后，冻结代码、配置、模型、服务引擎、tokenizer、prompt、schema、依赖和游戏来源指纹。每个 run 至少记录：

- `commit_sha / artifact_sha256 / model_revision / config_hash`；
- requested mode、effective mode、fallback reason；
- 冷启动耗时、GPU 峰值、系统 RAM 峰值；
- 游戏来源、机制家族、seed、视口、帧预算与计分版本；
- 实际动作、接受/拒绝回执、暴露时间和对应观察；
- 原始得分、标准化方式、每游戏均值及零分原因。

**退出条件：** 日志能明确区分“模型没跑”“模型产物没安装”“策略有效但没动作”“动作执行了却没收益”。否则后面的学习标签和对比都不稳。

### 8.2 阶段 1：建立四个有解释力的参考臂

| 参考臂 | 用途 | 保持什么固定 |
|---|---|---|
| Rule | 确认基本控制与恢复的底线 | 同游戏、种子、时长、计分 |
| CPU compiler | 测现有执行器的独立能力 | 与其实际使用的后端配置一致 |
| 当前 Gemma BF16 | 冻结现有真实 VLM 对照 | 固定模型与生产提示，不顺手叠加其他变化 |
| 公开 QwenFN 的通用分支 | 判断同场强基线在我们留出集上的水平 | 去掉按已知游戏 ID 路由的专用分支，并明确其成绩不能再沿用原 notebook 标题 |

先用 60 秒筛掉启动、崩溃、明显无动作的问题；只让有希望的版本进入 600 秒。原 notebook 带四个样例脚本的完整版本可以用于对照公开结果来源，但不进入本仓库通用方案主线。

**不要先把模型、时序输入、执行器、图片尺寸一起换掉。** 如果大幅改动后分数上涨，也无法知道下一步该保留什么。

### 8.3 阶段 2：用两种上界实验定位瓶颈

这一步利用已授权本地训练游戏的源码/真值，限于离线诊断：

| 诊断 | 替换什么 | 保留什么 | 若结果显著改善，意味着什么 |
|---|---|---|---|
| O1 感知上界 | 可控对象、障碍、目标等感知结果 | 当前候选动作与执行器 | 优先做感知、事实生产或时序证据 |
| O2 策略上界 | 已知合法的教师动作或短技能选择 | 实际输入执行、时间与恢复链 | 优先做动作价值、技能选择和参数学习 |

如果连 O2 都没有改善，应该先查计分、动作映射、执行取消和场景恢复，不应急着训练更大模型。若 O1 与 O2 都明显改善，则分别量化增益，避免把所有资源押在一个猜测上。

### 8.4 阶段 3：优先做三个单变量实验

**实验 A：时间证据。** 当前单帧+crop，对照 2 帧、最多 4 帧的事件证据。固定总视觉预算与输出预算，记录在接触、镜头滚动、重开、跳跃和移动目标上的变化。低质量或过旧帧不得混入；frame/epoch/动作来源可追溯。

**实验 B：程序完成与中断。** 在现有 macro/lease 上测实际执行长度、被新回复提前替换的比例、合理 `skip` 的覆盖与危险响应时间。公开方案的 1.5 秒承诺可以作为候选上限，不能对所有机制一刀切。按键网格移动、跳跃、鼠标拖动和射击需要不同中断条件。

**实验 C：动作条件收益/风险。** 先选一个轨迹足够、结果可核对的技能家族。用慢教师/源码规划器产生候选动作结果，再训练轻量排序器。先与线性模型、简单树模型或小 MLP 比较；只有确有必要才扩到视觉 Transformer。输入必须匹配真实部署可见信息，评测按源游戏与机制隔离。

三个实验都应提供失败类别和负结果。即使均分上涨，若收益只来自一个反复调参的源游戏，也不能称作通用突破。

### 8.5 阶段 4：完整时长、真实序列和统计

建议从 12 个机制分层留出游戏、3 个配对种子开始，每个正式候选 600 秒。这是一个可调整的起始设计，不是统计功效保证。按串行游戏时间计算，一臂就需 `12×3×10=360` 分钟；四臂是 24 小时，另加冷启动与采集成本。因此应该先筛选，再做长局，避免无限扩大实验矩阵。

统计单元使用源游戏/机制家族，种子嵌套在游戏内。继续使用现有配对、聚类 bootstrap，报告逐游戏差值及区间。短期不同截图、同一游戏换皮或相邻帧都不是独立泛化样本。

真实会话还需要测试：单 Agent 连续多局，直至有预算完成 32 局规模；新游戏清理、同游戏重开保留、缓存膨胀、GPU/RAM 增长、长期过期回复及异常回退。单局通过不能推出整个提交通过。

### 8.6 晋级看什么，何时停止无收益尝试

| 指标 | 为什么必须看 |
|---|---|
| 真实计分均值及配对差值 | 最终目标；不能用 schema 有效率替代 |
| 零分游戏数、启动成功率 | 判断是否扩大覆盖面 |
| 首次有用动作与首次可信进度时间 | 判断十分钟是否浪费在菜单或无效探测 |
| 实际执行、有效策略覆盖、过期/拒绝率 | 判断模型输出是否成为真实行为 |
| 死亡/重开后的恢复耗时 | 判断中后局稳定性 |
| 截图到动作生效延迟及尾部 | 判断多帧、coach、量化是否真正值得 |
| 最差游戏与机制家族退步 | 防止均值掩盖严重能力退化 |

可先约定一个工程门槛，例如配对均分增加至少 0.02 且主要机制家族没有严重倒退，再结合区间决定是否扩大验证。**0.02 只是待约定的资源分配门槛，不是官方要求，也不是当前样本必然能显著检出的效果。** 如果连续两轮受控实验都没有闭环收益，停止扩大该路线，回到失败轨迹和上界诊断。

## 9. 对已有结果和游戏池的使用方式

前一轮 R14 记录的 Wild14 一分钟结果为 Rule 0.1528245714、real_vlm 0.1564127857、CPU compiler 0.1632101429，三臂均有 9/14 零分；原实验产物入口见 [S41]。这些是**历史实验记录，本轮依据 R14 回顾，未重算或重新读取云端产物**；不能与今天的 Kaggle 公榜直接比较，也不能当作 `e6d1524` 加 PR10/11 的十分钟结果。

其价值是提示下一次采集要解释零分和真实控制覆盖，而不是从几个百分点的差值直接宣布路线胜负。历史报告未保留完整的当前产物/配置/种子指纹，故不用于证明新版本涨跌。

同样，历史游戏池审计是 202 个来源条目、约 198 个去重 registry 簇；目录中的 273 个条目不等于 273 个可运行且独立的训练机制。这些数字来自上一轮审计，本轮未重新扫描 Drive，历史审计入口见 [S42]。不要再把“210 多款游戏”直接当作独立样本规模。

新增训练游戏的优先级应由失败机制决定，例如点击/悬停语义、离散按键与持续按住、等待时机、角色与镜头共同运动、奖励对象与危险对象外观相近。每个训练场景需要可靠得分、可信教师、真实动作时间和可重现版本；只有名称和截图的目录不能替代这些条件。

## 10. 最终投入顺序

**第一步：完成已有 PR 的集成验证，建立真实离线模型与 600 秒运行证据。** 这是让后续结论可信的基础，不是另起架构。

**第二步：独立复现 QwenFN 通用分支，保留当前 Gemma BF16 对照。** 它回答“同场公开强路线在我们的留出集到底更强多少”，并可提供教师轨迹。

**第三步：把已有 CPU 因果信息精简地送到 VLM，验证时间证据。** 这是本次最清楚的输入缺口。

**第四步：根据上界实验，训练一两个事实生产器或动作收益/风险头。** 这比立即从零训练万能端到端代理更可控，也最符合 Lux、BASALT 等有证据的经验。

**第五步：只有前面证明动作先验是瓶颈，再投入 NitroGen 和复杂加速。** 先验证实际能力，再压延迟；没有正确基线时，加速错误配置只会让判断更困难。

目前可以有依据地说：你们的架构方向有可借鉴的成功先例，也已经实现了不少必要结构；最大的研究价值在于让时间、事实、动作价值与真实计分形成可靠闭环。**能否进入前五，仍要由未见机制上的完整时长成绩证明。**

---

## 附录 A：审阅范围与可重现性

### A.1 本轮全文读取的核心源码

- 主控与感知：`src/chimera_agent.py`、`src/neural_virtual_mod.py`、`src/ui_bootstrap.py`、`src/action_ledger.py`。
- 编译与执行：`src/game_compiler/controller.py`、`policy_engine.py`、`compiler.py`、`frame_view.py`、`evidence_extractor.py`、`evidence.py`、`facts.py`、`identify.py`、`memory.py`、`macro.py`、`skills.py`、`router.py`、`progress.py`。
- 评测与提交：`src/game_forge/runner.py`、`src/game_forge/lockstep_adapter.py`、`submission/agent.py`、`scripts/build_submission_bundle.py`、`scripts/ggc_blackwell_bench.py`。
- 协议与上下文：`collab/PROTOCOL.md`、`docs/PROTOCOL_FACTS.md`、T08 任务书、近期 R13 与历史 R14 相关部分；`contracts.py` 等按引用点读取。

前两组共 17 个源码文件，评测与提交 5 个，共 **22 个完整源码文件**；协议与上下文另外统计，避免把定向读取误算全文读取。主文所称协议要求的核心读取范围，以此逐文件清单为准。

### A.2 证据指纹

| 对象 | 指纹/范围 |
|---|---|
| 本仓库 main | `e6d15249d3c57a1a6a1235688e293e244f1e32ba`；261 tracked blobs 全匹配 |
| `base_v10.ipynb` | 234156 bytes；SHA256 `97d0fc7e6cd85451ae1cf82d3ae0424241bb068c60fb937fae8ff7f810fd5d41` |
| 公榜采集 JSON | SHA256 `49d4033b1a06425f1cae7e75fc77eebbaab92d661a01da87b58c9b34ee10217a`；built_for 为 2026-12-03T07:00:06Z |
| NitroGen 社区加速源码 | `138e7939c9f8fc9a688f345d3bf0b6c117ff068b` |

未执行的新实验：GPU 模型加载、600 秒闭环、32 场会话、Kaggle 提交、公开方案复跑、任何新模型训练。报告中的源码判断与数学推导不应被转述为这些实验已经完成。

## 附录 B：来源索引

### 本赛与公开方案

- **S01**：[主办方 Competition][S01]；奖金与日程。
- **S02**：[主办方 Benchmark][S02]；整体任务。
- **S03**：[主办方 FAQ][S03]；运行方式。计分用更具体的 S04。
- **S04**：[Kaggle Data][S04]；本轮经公开文本镜像读取正文，包含接口、计分、16+16、时间和提交。
- **S05**：[公开采集榜单 JSON][S05]；第三方快照。
- **S06**：[CLIST 独立榜单][S06]；顺序与四舍五入分数交叉核对。
- **S07**：[Daniel 个人站][S07]；公开身份关联。
- **S08**：[Daniel ARC3 WRITEUP][S08]；相邻比赛方法与负结果。
- **S09**：[base_v10 原始 notebook][S09]；本场可读代码及作者实验。
- **S10–S12**：[kozykappa][S10]、[QwenFN][S11]、[coach][S12]；上游出处。
- **S13**：[公开统计文件][S13]；同版本与跨版本方差区别。

### 历史比赛与模型资产

- **S14–S15**：[Lux S3 第一][S14]、[Lux S3 第三][S15]；作者代码与复盘。
- **S16**：[Procgen 正式总结][S16]；最终评估表、算法、预算。
- **S17–S18**：[DORL 论文][S17]、[作者演示][S18]。
- **S19–S20**：[NetHack 官方报告][S19]、[AutoAscend][S20]。
- **S21–S22**：[KAIROS 论文][S21]、[作者代码][S22]。
- **S23–S24**：[开悟 Taichu][S23]、[2026 区域决赛方案][S24]。
- **S25–S28**：[Qwen 官方][S25]、[Intel W4A16][S26]、[Albucino][S27]、[Pennyroyal][S28]。
- **S29–S34**：[NitroGen 官方][S29]、[量化资产][S30]、[社区 benchmark][S31]及固定提交源码和说明。
- **S35–S37**：[REGENT][S35]、[crisp-game-lib][S36]、[PufferLib][S37]。
- **S38–S40**：[Procgen 颁奖公告][S38]、[DORL 作者项目][S39]、[DORL 代码入口][S40]。
- **S41–S42**：[历史 Wild14 产物][S41]、[历史游戏池审计][S42]；本轮引用 R14 中的记录，未重算或重新拉取云端内容。

[S01]: https://generalistgaming.org/competition/
[S02]: https://generalistgaming.org/benchmark/
[S03]: https://generalistgaming.org/faq/
[S04]: https://www.kaggle.com/competitions/generalist-gaming-agent/data
[S05]: https://garc.logarb.com/api/v1/board
[S06]: https://clist.by/standings/generalist-gaming-agent-games-agentic-custom-metric-72623366/
[S07]: https://da-fr.github.io/
[S08]: https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md
[S09]: https://raw.githubusercontent.com/yasumorishima/kaggle-competitions/main/gga/kernels/gpu/base_v10.ipynb
[S10]: https://www.kaggle.com/code/kozykappa/lb-0-327-generalist-gaming-agent
[S11]: https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent
[S12]: https://www.kaggle.com/code/lightningv08/0-294-qwen3-8-flash-next-125b-background-coach
[S13]: https://github.com/yasumorishima/kaggle-competitions/blob/main/tools/stats/out_20261201_gga.txt
[S14]: https://github.com/tonykozlovsky/lux-ai3-pub
[S15]: https://github.com/andreyd41/lux3-bot
[S16]: https://arxiv.org/html/2103.15332v1
[S17]: https://arxiv.org/html/2011.05622v4
[S18]: https://aingames.cn/demo/TOG-DORL-Interact-Demo/index.html
[S19]: https://nethackchallenge.com/report.html
[S20]: https://github.com/maciej-sypetkowski/autoascend
[S21]: https://arxiv.org/html/2112.03482v2
[S22]: https://github.com/viniciusguigo/kairos_minerl_basalt
[S23]: https://github.com/wty-yy/kaiwu_taichu
[S24]: https://github.com/bianyh/2026-Tencent-AI-Arena-D1-Regional-Final
[S25]: https://huggingface.co/Qwen/Qwen3.8-Flash-Next
[S26]: https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound
[S27]: https://huggingface.co/albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE
[S28]: https://github.com/jpezzulli/sglang-rtxpro6000
[S29]: https://github.com/MineDojo/NitroGen
[S30]: https://huggingface.co/syseeker-at-nv/nitrogen-quant
[S31]: https://github.com/syseeker/inference-pipeline-benchmark
[S32]: https://github.com/syseeker/inference-pipeline-benchmark/blob/138e7939c9f8fc9a688f345d3bf0b6c117ff068b/scripts/serve_nitrogen.py
[S33]: https://github.com/syseeker/inference-pipeline-benchmark/blob/138e7939c9f8fc9a688f345d3bf0b6c117ff068b/benchmarks/nitrogen_exec.py
[S34]: https://github.com/syseeker/inference-pipeline-benchmark/blob/138e7939c9f8fc9a688f345d3bf0b6c117ff068b/QUICKSTART_NITROGEN.md
[S35]: https://kaustubhsridhar.github.io/regent-research/
[S36]: https://github.com/abagames/crisp-game-lib
[S37]: https://github.com/PufferAI/PufferLib
[S38]: https://www.amazon.science/blog/neurips-reinforcement-learning-challenge-winners-announced
[S39]: https://hcplu.github.io/project/
[S40]: https://github.com/SUSTechGameAI/DORL
[S41]: https://drive.google.com/file/d/18vwBkimWOonBbEb4DRtX7gNzkRjkhjdj/view
[S42]: https://docs.google.com/document/d/1n3Y2XYHdkR94AABho12xF09jyKV3sGUp/edit
[R00]: https://github.com/XDE10/generalist-gaming-agent/tree/e6d15249d3c57a1a6a1235688e293e244f1e32ba
[R01]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/contracts.py#L123
[R02]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/frame_view.py#L403
[R03]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/compiler.py#L1170
[R04]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/policy_engine.py#L735
[R05]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/facts.py#L24
[R06]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/scripts/ggc_blackwell_bench.py
[R07]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_forge/runner.py
[R08]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/submission/agent.py
[R09]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/scripts/build_submission_bundle.py
[R10]: https://github.com/XDE10/generalist-gaming-agent/pull/10
[R11]: https://github.com/XDE10/generalist-gaming-agent/pull/11
