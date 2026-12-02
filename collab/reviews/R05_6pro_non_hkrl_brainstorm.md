# R05 — 非 HKRL 的 GARC 夺冠架构：把游戏编译成可验证的行动程序

审阅基线：`main @ 6d0723c65d81a554ee2bbe7a28eba70e1a7041f6`
任务书：`collab/outbox/T05_non_hkrl_wild_brainstorm.md`
协议：`collab/PROTOCOL.md`、`docs/PROTOCOL_FACTS.md`

> **基线说明**：任务书背景写的是 main@6d355a8，但本次 GitHub 对 main 的实时解析返回更新的 `6d0723c65d81a554ee2bbe7a28eba70e1a7041f6`（提交信息：添加 T05 委托书与可配置 FORGE_WORKERS）。本报告以实际读取到的最新 main 为准。
>
> **核心主张**：GARC 不是“在一个世界里学会玩”，而是“在 10 分钟内读懂一个未知交互系统，并以有限动作预算完成任务”。因此，夺冠路线不应以在线训练世界模型为中心，而应以 **游戏逆向编译器 + 可验证战术程序 + 事件驱动调度 + 跨局技能资产** 为中心。VLM 是编译器/顾问，不是每 200ms 的方向盘。

---

## 0. 一页结论：我会押注什么

如果只能押一套架构，我会做 **CHIMERA: GAME COMPILER（GGC）**：

1. **把屏幕当作一个未知软件界面，而不是一张需要反复描述的图片。** 从 OCR、视觉区域、控件、动作回执和状态变化中，在线构建一张小型交互图（Interaction Graph）。
2. **把 VLM 输出编译成受限 DSL，而不是自由文本或任意 Python。** DSL 描述目标、动作宏、前置条件、完成条件、失败条件和中断条件。
3. **把宏当作“带运行时监视器的程序”，而不是盲目长序列。** 50ms sequence 负责精确动作；观察与事件门控负责决定继续、取消、重规划。
4. **用策略组合与在线竞赛选手（portfolio bandit）替代单一策略。** 不同控制器并行提出候选，但真实游戏只执行一个；根据实际动作效果更新策略信用。
5. **把 32 局当作 32 次“新软件逆向任务”。** 跨局保存机制签名、可迁移技能、控制映射置信度和失败模式，不保存公开游戏路线或关卡答案。

最反常识的判断：**我们不需要先学会预测游戏世界；我们需要先学会识别“这个界面接受什么命令、命令造成什么可观察状态变化、怎样知道任务已经完成”。** 很多 Game Jam 游戏是小型状态机，不是连续物理世界。把它们强行塞进世界模型，是用错抽象层。

目标不是保证第一名（没有实测依据能保证），而是构建一条在短时 OOD、无显式 reward、严格时延下，比纯 VLM Prompt 更有结构优势、可被实验推翻的路线。

---

## 1. 六条内部草案：哪些是伪创新，哪些值得保留

### A. VLM 在线生成 Python 微策略 / Debug-as-RL

**否决“任意 Python 热执行”，保留“受限策略程序编译”。**

死因：
- 10 分钟内反复生成、调试、回滚任意代码会消耗大量决策预算；
- 语法正确不代表动作语义正确，运行时副作用和状态污染难以审计；
- Python 执行时间、内存分配和异常路径不具备 P0 硬实时可预测性；
- 在线代码改写会令同一策略版本不可复现，难以判断分数变化来源。

改造：VLM 只能生成结构化 DSL/JSON AST，解释器只允许白名单原语：`press`、`click`、`move_pointer`、`wait_until`、`repeat_until`、`if_event`、`abort_if`、`call_skill`。每个程序必须通过静态校验（动作合法、步数/键数上限、最大持续时间、必须有退出条件）后才能运行。运行时解释器不做动态导入、不执行任意代码。

### B. 冻结 DINOv2 + kNN “痛觉/爽点”记忆

**否决“截图近邻 = 好坏经验”的朴素版本。**

死因：
- 视觉相似不代表机制相同：相同蓝色球体可能是奖励、敌弹或装饰；
- kNN 标签来自旧策略的结果，容易把相关性当因果；
- 记忆库会随 32 局增长，近邻搜索、特征缓存和检索噪声未必值得；
- 对 UI 状态、分数数字、细小按键提示，通用视觉 embedding 可能不够敏感。

保留方向：做 **事件原型记忆**，键由“视觉实体/区域 embedding + OCR 语义 + 当前交互状态 + 最近动作摘要 + 结果变化”组成。存储的是事件转移，例如“点击候选后菜单变成关卡选择”“此类靠近轨迹随后掉血”，而不是“这张截图好/坏”。所有危险标签标为候选，必须有结果证据与置信度。

### C. 开局 10 秒正交因果探针

**否决固定 10 秒扫频，保留自适应最小干预。**

死因：
- 对 cavebots 类生存计时、平台边缘、单次最佳成绩局，10 秒探索就是直接送分；
- “正交”不等于“安全”：左右/上下脉冲可能把角色送进危险区；
- 50ms 输入未生效、被动画锁帧吞掉、或被当前 program 覆盖时，错误结论会污染整局策略。

改造：只在有安全余量、目标不紧急、动作效果可观测时做短探针。采用 sequential design：每次选择能最大区分当前两个机制假设且风险最低的动作；若不确定性已足够低，立即停止探测。探针可以是正常推进目标的动作，不要求额外浪费动作。

### D. VLM 多分支 Contingency Playbook

**保留，但禁止穷举树。**

死因：树分支数随条件组合爆炸，且许多条件在像素上不可可靠检测。过大的剧本会让策略看似聪明、实际频繁走错分支。

改造为小型 **guarded options**：每个 option 只有一个目标、最多 2–4 个阶段、每阶段一个可测后置条件、一个失败条件和一个中断条件。保留 3–5 个当前最可能的分支，使用事件触发而非每帧重新跑 VLM。

### E. 双 VLM 快手 + 慢军师

**不建议默认常驻两个大型 VLM。**

死因：
- 两个模型并不自动共享视觉编码器或 KV cache；异构模型重复预填充可能吞掉带宽；
- 主要风险不只是显存，还包括 CPU 图像预处理、GPU kernel 干扰、调度尾延迟；
- 快模型若输出不稳定的动作建议，会增加仲裁复杂度。

建议：一个主 VLM（负责首次理解、规则歧义、关键事件复盘）+ 一个小型文本/结构模型（可选，只处理压缩状态表与 DSL 校验/重排）+ CPU 硬实时执行器。若小模型不能在同等任务上证明降低主 VLM 调用率或提升动作有效率，就删除。

### F. Game Forge 100 款离线蒸馏 <80ms 小脑

**保留“离线策略蒸馏”，否决把 <80ms 当作目标本身。**

死因：
- 合成游戏生成器的偏差会被蒸馏成模型偏差；
- 如果 Forge 计分、交权或 viewport 语义有误，模型会学会钻评测器漏洞；
- 100 款同模板变体不等于 100 种机制；
- 只蒸馏单一动作标签会丢掉不确定性和策略适用条件。

改造：蒸馏 **技能选择器/动作原语参数**，不是整局动作模仿。每个技能附适用机制签名、前置条件、预期效果、风险和失败证据。模型速度目标以实测 P99 与 deadline miss 为准，不把 80ms 当作独立 KPI。

### 传统在线 HKRL / 在线 RL

**不作为主线。** 3000 个决策格、没有显式 reward、每局新机制、有限探索预算，在线训练前向/逆向/奖励模型同时稳定收敛的假设太重。在线 RL 可以作为后期影子实验，但不应成为 P0 决策链。在线更新主要做小型 bandit 统计、机制置信度和策略信用，不做大网络梯度训练。

---

## 2. 五个原创“降维打击”武器

### 武器 1：游戏逆向编译器（Game-to-Program Compiler）——主押注

把游戏视为未知 API。输入是多帧观测、Brief、controls、held/program、last_action；输出不是一段自然语言，而是可执行的“交互程序”。

#### 2.1 在线产物：四张小图

**A. UI/对象图（Scene Graph）**
- 节点：按钮、文本、HUD 数字、玩家候选、资源、危险区域、目标、可交互物；
- 边：包含、邻近、遮挡、可点击候选、属于同一面板；
- 节点保留 bounding box、OCR 文本、视觉 embedding、出现/消失时间和置信度。

**B. 交互图（Interaction Graph）**
- 节点是可观测界面状态：标题页、菜单页、关卡页、游戏中、暂停、失败、升级、结算；
- 边是动作：按键、点击、拖动、等待、滚动；
- 边属性记录前置条件、动作回执、后置状态变化、耗时和风险。

**C. 目标/进度图（Objective Graph）**
- 从 Brief、HUD 和重复状态变化抽取目标候选：存活、收集、到达、击败、建造、解锁、组合、计时；
- 目标之间用 AND/OR 依赖关系表示；
- 计分未知时，记录 score delta、health delta、resource delta、progress delta，不强行把所有游戏压成同一 reward。

**D. 机制假设表（Mechanism Ledger）**
- 连续/离散/鼠标/车体转向不是人工游戏分类，而是对“动作→观测变化”的候选解释；
- 每个假设记录证据、反证、置信度和下一项低风险区分实验；
- 允许 UNKNOWN。错误自信比不知道更危险。

#### 2.2 VLM 只负责“编译”，不负责逐格驾驶

VLM 在开局和关键事件时输出受限 DSL，例如：

```yaml
option: acquire_safe_resource
preconditions:
  - gameplay_confirmed
  - resource_candidate.confidence > 0.75
steps:
  - action: move_pointer
    target: resource_candidate.center
  - action: click
    button: left
    duration_frames: 1
  - action: wait_until
    condition: resource_counter_delta > 0
    max_frames: 8
success:
  - resource_counter_delta > 0
failure:
  - last_action.ok == false
  - scene_state == menu
abort:
  - collision_ttc < 0.25
  - decision_deadline_risk == high
```

解释器只接受 schema 中的原语。每条 option 必须声明最大帧数、最大调用次数、超时策略和退出路径。点击后不以“按钮消失”自证成功，而以状态图进入预期节点/进度变化为准。

**为什么可能碾压纯 VLM：** 纯 VLM 每格重复读图、重复推理；编译器把一次理解变成可复用的程序，之后以毫秒级状态检测执行。策略变成“读懂一次、执行很多次、异常才叫军师”。

### 武器 2：Proof-Carrying Macros（带证明义务的战术宏）

把 50ms sequence 从“按键列表”升级成“带运行时契约的宏”。

每个宏包含：

- **Precondition**：角色/指针/菜单处于什么状态，置信度多少；
- **Action schedule**：具体按键、鼠标、持续帧数和显式释放；
- **Invariant**：执行期间不能违反的安全条件；
- **Postcondition**：动作结束后必须观察到什么变化；
- **Abort condition**：危险、状态变化、输入未生效、回执 dropped/failed；
- **TTL**：宏的适用时间和场景有效期。

例子：不是盲目发 40 帧“右+射击”，而是发一个最多 8 帧的短宏，确认移动方向/火力变化后再延长。若目标相位稳定、危险远离，可编译更长的 sequence；若即将碰撞，缩短到 1–2 个 50ms 步骤。

**反常识点：长宏不一定更快。** 长宏节省决策调用，却会放大状态漂移和错误输入成本。最佳宏长度应由“预测状态有效期”决定，而不是统一固定 1 秒。任何 sequence 都要核对最后状态释放、同帧冲突顺延和 watchdog 保持规则。

### 武器 3：策略赌场（Policy Portfolio + Online Regret Router）

不要训练一个“全能策略”。预装一组小型、可解释、互补的控制器：

- Reactive Avoider：只负责紧急避险；
- Pursuit/Intercept：追踪移动目标；
- Coverage/Search：探索未知区域；
- Resource Optimizer：资源/升级收益；
- Grid Planner：离散网格/路径；
- Pointer Planner：点击、拖拽、悬停；
- Rhythm/Phase Controller：周期时机与单键窗口；
- Conservative Wait/Observe：不确定时保持/跳过。

每个控制器对当前状态提交一个候选 option 和适用置信度。仲裁器不按模型“说得像不像”选择，而按过去真实执行结果更新信用：

[
Q_k leftarrow Q_k + alpha cdot
mathrm{clip}(Delta progress - lambda Delta risk - mu Delta cost)
]

没有显式 reward 时，`progress` 是可观察的任务进展代理：计分变化、资源净增、目标距离变化、关卡阶段推进、存活时间等。每个游戏先在线估计指标是否可靠；若无可靠进展信号，就使用成功条件/状态转移而非伪造标量奖励。

用 contextual Thompson Sampling / UCB 在候选策略间分配试用，但紧急避险是硬约束，不参加赌场投票。避免策略选择器把一次随机好运误认为高价值：信用需按状态/机制上下文分桶，并保留探索下限。

**优势：** 不要求单个模型理解所有游戏；每个小策略只解决一类可观测控制问题。坏策略可在一局内降权，不需要重训大模型。

### 武器 4：32 局跨局“技能证券交易所”（Mechanism Memory Exchange）

32 局单 Agent 常驻是最容易被低估的赛制红利。不要只存聊天摘要，也不要把上一局路线复制到下一局。存储可交易的“技能证券”：

```text
SkillCard:
  mechanism_signature
  action_affordance
  preconditions
  macro_template
  expected_effect
  success_evidence
  failure_modes
  confidence
  latency_cost
  transfer_history
```

机制签名来自在线证据，不含 game_id/title/genre：例如“离散单步、动作落地延迟 2–3 帧、碰撞消耗资源”“指针悬停显示快捷键提示”“方向键主要改变镜头而非玩家位置”。

每张技能卡有“适用利率”：在相似签名新局成功则提升迁移权重，失败则快速折价。跨局记忆分成：
- 全局通用：输入释放、UI 状态验证、危险距离门控；
- 机制族：惯性移动、网格步进、鼠标悬停、节奏相位；
- 局内临时：当前目标/地图/资源，不跨局带入。

这比跨局记住一堆轨迹更安全，也比每局从零调用 VLM 更省时。

### 武器 5：事件驱动的“计算税制”（Compute Tax / Anytime Reasoning）

让每个推理模块为自己消耗的 GPU 时间付税。系统不按固定周期调用 VLM，而按事件触发：

- 首屏/Brief 未解析：高优先级 VLM；
- 状态图出现未知分支：VLM；
- 两次动作效果与预期不符：VLM；
- 高风险事件或目标改变：VLM；
- 已验证 option 正常运行：不调用 VLM；
- 游戏进入稳定重复循环：只运行小脑；
- 无危险、无进展、低置信度：优先低成本观察/探针，而非反复生成长解释。

给慢推理设置预算：每局最多 N 次“深度咨询”（建议初始上限 20–40 次，实验调优），每次输出必须能改变策略或减少关键不确定性；若连续两次 VLM 建议没有产生可测的决策改进，暂时降低调用频率。

这不是固定 N 的最终答案，而是可消融的资源策略。所有模块记录 `gpu_ms`、`cpu_ms`、`decision_value`，最终按“每秒 GPU 换来多少真实进展”比较。

---

## 3. 不靠人工游戏分类：极速动作与深度规划自动切换

不要设置“platformer 模式”“经营模式”等人工标签。建立一个连续的 **Urgency–Uncertainty–Branching Router（UUBR）**，由观测和近期动作回执计算三个量：

### 3.1 紧迫度 U（必须快）

[
U = w_1 cdot rac{1}{T_{min}+epsilon}
+ w_2 cdot mathrm{hazard_confidence}
+ w_3 cdot mathrm{deadline_risk}
+ w_4 cdot mathrm{action_window_narrowness}
]

危险接近、按键窗口窄、已有 sequence 即将过期时 U 上升。U 高：CPU 安全控制器立即决定短宏；VLM 不得阻塞。对没有可靠 TTC 的游戏，使用“近期失败/伤害变化 + 事件接近度”作为替代，且允许 UNKNOWN。

### 3.2 不确定度 H（需要学习/咨询）

H 来自：
- 机制假设后验熵；
- UI 状态图边的未知比例；
- 最近动作回执失败/未生效率；
- 预测与实际状态变化的偏差；
- OCR/目标识别置信度。

H 高但 U 低：可以花 1–5 秒做 VLM 解析或低风险探针。H 高且 U 高：禁止长思考，选择保守动作/中断宏。

### 3.3 分支价值 B（需要规划）

B 衡量当前交互图中有多少可行分支、目标依赖深度和短视动作的机会成本。B 高、U 低：启动慢规划，生成/重排 options。B 低：执行已验证宏。

### 3.4 自动调度策略

| 条件 | 控制行为 |
|---|---|
| U 高 | 1–2 帧安全反射；不等 VLM |
| U 低、H 高 | 主 VLM 咨询 + 最小信息探针 |
| U 低、H 低、B 高 | 运行 1–5 秒目标/路径规划，编译 option |
| U 低、H 低、B 低 | 继续已验证宏，必要时 `skip` 保留程序 |
| 宏后置条件失败 | 中断、更新交互图、请求重新编译 |
| `last_action.ok=False` / dropped / replaced | 立即使相关宏失效并重新对齐动作状态 |

这是一个基于任务信号的连续控制预算分配器，不需要人工判断“这是动作游戏还是解谜游戏”。它也允许混合：一边运行长目标规划，一边由 CPU safety shield 监视短时危险。

---

## 4. RTX Pro 6000 96GB：建议的常驻多模块编排

**不要为了把 96GB 填满而塞模型。** 目标是最大化决策质量/尾延迟，而不是 VRAM 利用率。下面是可行的初始预算估算，真实权重大小、KV cache、视觉 token、运行时工作区必须以实际 checkpoint 和引擎测量为准。

| 模块 | 建议规格 | 估算显存 | 角色 |
|---|---|---:|---|
| 主多模态 VLM | 20–32B，4-bit（AWQ/GPTQ/FP4 等按可用权重选择） | 18–26GB | 开局理解、歧义消解、复杂分支 |
| 小型结构/文本模型（可选） | 3–8B，4-bit | 3–7GB | DSL 修复、状态摘要、候选排序；不能替代主 VLM |
| 视觉编码器/区域特征 | 与主 VLM 共用则不重复加载；独立小 encoder | 0–4GB | 低频视觉 embedding / 区域检索 |
| OCR | RapidOCR/OpenVINO 优先 CPU；GPU 后备 | 0–1.5GB | 文本、HUD、按钮标签 |
| 策略/技能网络 | 小型 MLP/Transformer/分类器 | 0.2–1GB | 机制签名、策略路由 |
| 检索索引 | 量化向量 + 元数据 | 0.2–1GB | SkillCard 检索 |
| KV cache / 临时激活 | 随上下文、并发和视觉 token 动态变化 | 10–18GB | 主 VLM 推理缓冲 |
| 运行时工作区/碎片余量 | CUDA context、图像预处理、kernel workspace | 8–12GB | 避免 OOM/碎片 |
| **预留安全余量** | 不分配 | **至少 20GB** | 峰值波动、长上下文和调试 |

合计按主 VLM 方案约 40–60GB 实际常驻/峰值预算，保留约 20GB 以上余量。小模型不是必选项；若主 VLM 的异步调用足够稀疏，空出的显存宁可留给 KV cache 与稳定性。

### 4.1 异步流水线

- **P0 CPU**：JPEG 解码、OCR（若 CPU 版够快）、状态差分、ActionLedger、宏解释器、Safety Shield、返回 Action。
- **P1 GPU**：主 VLM 异步咨询。不得在 P0 `Agent.step()` 内同步等待完整生成。
- **P1 CPU**：DSL schema 验证、状态图更新、bandit 更新、技能检索。
- **P2 GPU**：只在长空闲期做离线/局内影子更新；默认关闭，除非实测对 P0 P99 无影响。

注意：`vlm_inflight` 锁不能抢占已提交 GPU kernel。需要用独立进程/队列、限制 VLM token 上限、控制视觉 crop 数、避免长 prefill 与 P0 争 CPU。GPU QoS 不能靠 CUDA Stream 名称保证。

### 4.2 建议延迟预算（工程目标，不是实测）

| P0 子步骤 | 目标预算 |
|---|---:|
| JPEG 解码 + 轻量视觉事件 | 5–12ms |
| OCR/状态文本（仅必要时） | 0–8ms（超预算走缓存/异步） |
| Interaction Graph 增量更新 | 1–4ms |
| UUBR + bandit + skill retrieval | 1–3ms |
| DSL/宏安全验证 | 0.2–1ms |
| Action 编译与协议检查 | 0.2–1ms |
| 调度/序列化余量 | 5–10ms |
| **目标总计** | **约 15–39ms P0 CPU** |

这只是目标拆分，不代表当前代码已经达到。以真实 `Agent.step P50/P95/P99`、`wall_latency_s`、deadline miss 和动作实际生效帧为验收标准。

### 4.3 VLM 推理策略

- 首次输入只提供当前截图、Brief、控制说明、有限历史摘要；不要每次重复发送全历史。
- 视觉 crop 优先覆盖 UI/目标/危险区域，保留低分辨率全图作上下文。
- 输出限制为短 DSL（例如最多 1 个 option + 2 个备用分支），不要输出长 chain-of-thought 或长篇自然语言。
- 设置 `plan_version`、`issued_at_frame`、`expires_at_frame`；新状态/死亡/页面切换/last_action dropped 后旧计划立即失效。
- 同一 Brief 和稳定 UI 可复用 prefix cache，但不能假设不同 VLM 共享 KV。
- 只在“可能改变动作”的事件调用主 VLM；稳定宏不重复咨询。

---

## 5. 没有显式 reward：建立“进展账本”，而非幻想 reward model

比赛没有一个可靠、统一、每帧可读的 reward 标量。不要用一个未经验证的 VLM reward model 替代它。

建立多通道 **Progress Ledger**：

| 证据 | 正向变化 | 负向变化 | 可信度 |
|---|---|---|---|
| 分数/最佳分 | score delta > 0 | score reset/decrease | 高（OCR 稳定时） |
| 生命/健康 | health/lives 上升 | health/lives 减少 | 高/中 |
| 资源 | 目标资源净增 | 资源消耗 | 中（需区分花费与损失） |
| 目标进度 | 目标计数/阶段增加 | 阶段回退/任务失败 | 高 |
| 空间进展 | 目标距离减少 | 死路/危险逼近 | 中/低 |
| 存活/时间 | 持续生存 | 死亡/重置 | 依计分机制而定 |
| 动作效果 | 控件状态改变、输入响应 | 无响应/错误回执 | 高（仅说明输入生效，不说明得分） |

账本保留向量，不强制立刻合成单一 reward。策略路由先用硬目标和 Pareto 支配；只有观察到计分口径后，才学习权重。若无法识别得分，使用“目标进展 + 风险 + 时间成本”的保守决策，不伪造精确收益。

---

## 6. 最小可证伪实验：72 小时，不做大炼丹

只选两个主押注：**Game-to-Program Compiler** 与 **Proof-Carrying Macros + UUBR**。不要同时开发双 VLM、在线 RL 和大型视觉记忆网络。

### 6.1 MVP A：一次理解，多次执行（0–24 小时）

在现有 40 个 Forge 条件（20 base + 20 mutate）和 4 款官方游戏上比较：

- Baseline A：当前 VLM/Bootstrap 流程，每个决策按现有方式运行；
- Treatment B：VLM 输出受限 DSL option，解释器执行，只有后置条件失败/状态图新节点才再次咨询；
- Control C：纯规则小脑（不调用 VLM），作为下界。

记录：
- true gameplay handoff、false-positive handoff、uncertain handoff；
- 交权后 1/3/6 个决策格是否仍在 gameplay；
- VLM 调用次数、token 数、GPU 秒；
- action effect rate、任务进展、score delta；
- P0 P50/P95/P99、deadline miss、宏中断次数。

**Kill A：**
- false-positive handoff > 1%：拒绝自动确认，回退到 NEEDS_CONFIRMATION；
- Treatment B 在配对环境上的 normalized score 没有正增益，且 VLM 调用/时延没有显著下降：砍掉“编译器节省调用”主张；
- DSL 解释器产生任何越界动作、无退出宏或 10 秒 watchdog 意外长按：立即停测并修复。

### 6.2 MVP B：宏带证明义务（24–48 小时）

在 Forge 中选覆盖不同机制的盲测环境，配对比较：
- 无条件固定长度 sequence；
- Proof-Carrying Macro（前置条件 + 后置条件 + abort + TTL）；
- Reactive one-step baseline。

重点加入干扰：按钮 hover、场景切换、输入被吞、延迟响应、危险突然出现、pointer edge scroll。所有环境必须走真实 lockstep 或同等 20FPS/200ms 调度器；不得用事后额外按键探针补成功。

指标：
- macro completion / abort precision；
- action effect rate；
- false continuation（后置条件失败仍继续）；
- deadline miss；
- normalized score 与最差 10%；
- 每局 VLM 调用数。

**Kill B：** 若宏导致灾难性错误率高于 one-step baseline，或最差 10% 分数下降超过 5%，先停用宏；若只在静态简单游戏获益、动态干扰下失败，不得推广。

### 6.3 MVP C：UUBR 调度（48–72 小时）

同一策略集合与同一 VLM：
- 固定周期 VLM；
- 仅事件触发 VLM；
- UUBR（紧迫度/不确定度/分支价值调度）。

固定随机种子配对，至少每个机制族多个 seed。报告：
- 目标进展/分钟；
- VLM GPU 秒/局；
- P0 P99 和 deadline miss；
- 高 U 场景下反应时间；
- 低 U 高 H 场景的识别准确率；
- 最差 10% 与跨 seed 方差。

**Kill C：** 如果 UUBR 不能在不降低 score 的前提下减少至少 30% VLM GPU 时间，或任何高 U 场景因慢咨询错过动作窗口，则不启用复杂路由，回退事件触发的简单规则。

### 6.4 72 小时总 Kill Gate

必须同时满足：
1. 没有违反官方动作/时延/离线约束；
2. 不靠公开 game_id、固定 RGB、固定路线；
3. 40 Forge 条件中严格记录真实 handoff 时刻和真实游戏 phase，绝不事后探针补分；
4. 4 款官方游戏只用于通用回归，不为它们写特化策略；
5. 平均收益不能掩盖最差 10% 崩溃；
6. 每个新模块都有独立 ablation 和可关闭开关。

---

## 7. 最后：我会怎样真正“赢过纯 VLM”

纯 VLM 选手的常见浪费是：每 200ms 重新理解整张图、重新写一段动作建议、再等待模型生成。CHIMERA 应该把一次昂贵理解变成可执行资产：

[
oxed{
	ext{Observe}
ightarrow 	ext{Infer Interface}
ightarrow 	ext{Compile Option}
ightarrow 	ext{Verify Preconditions}
ightarrow 	ext{Execute Macro}
ightarrow 	ext{Check Postconditions}
}
]

当游戏平稳时，系统用已验证的小程序运行；当状态异常时，才暂停宏、重建图并咨询 VLM；当危险迫近时，Safety Shield 直接打断，不等军师。

**真正的非 HKRL 夺冠赌注不是更聪明地预测未来，而是更快、更可靠地把陌生游戏逆向成一个可执行、可验证、可复用的程序。**

这条路线的最大风险也很清楚：交互图和 DSL 可能把错误理解固化成错误程序。因此必须坚持多证据交权、宏 TTL、运行时后置条件和严格 Kill Gate。没有通过 72 小时配对消融前，不要把它写成已证明的领先优势。

---

## 附录 A：实现边界与建议文件结构

建议先以独立模块落地，不改官方 `data/`：

```text
src/
  game_compiler/
    scene_graph.py          # OCR/区域/对象节点
    interaction_graph.py    # 状态节点与动作边
    objective_graph.py      # 目标与进展依赖
    mechanism_ledger.py     # 机制假设、证据、反证
    policy_dsl.py            # AST/schema 与静态验证
    interpreter.py          # 有限原语执行器
    runtime_monitor.py      # pre/post/abort/TTL
  policy_portfolio/
    options.py              # 可组合技能
    bandit_router.py        # contextual strategy selection
    progress_ledger.py      # 多通道进展向量
    uubr.py                 # urgency/uncertainty/branching router
  memory/
    skill_cards.py          # 跨局机制技能卡
    transfer_scoring.py     # 成功/失败折价
```

实施顺序：
1. 先做 Progress Ledger + Interaction Graph（纯观测，不控制）；
2. 再做 DSL schema、静态验证和只含 `wait/skip` 的 dry-run；
3. 再接入 2–3 个最安全的通用 option；
4. 加入 runtime monitor 与中断；
5. 最后做 portfolio bandit 和 UUBR；
6. 主 VLM 只接入编译接口，不允许任意代码执行。

## 附录 B：协议核对清单

- 20 FPS、每 4 帧 200ms 决策格；50ms 精度 sequence；
- 本地 `Agent.step()` 以约 120–130ms 为预算红线，P0 不等待 VLM；
- `skip` 保留正在执行的 `obs.program`；非 skip 会替换剩余程序；
- sequence 同帧冲突可能顺延，结尾需显式释放，不能依赖 watchdog；
- `obs.program` 的 frame intervals、`obs.last_action.ok/dropped/replaced/frame` 参与动作账本；
- 单个 Agent 实例跨 32 局，跨局只迁移机制技能和置信度，不迁移关卡路线；
- 完全离线；不依赖运行时下载；
- 不修改 `data/` 官方契约，不按公开游戏 ID 特化。

**结论状态：** 上述均为架构提案与可证伪实验计划，不是已实现代码或已测得竞赛成绩。
