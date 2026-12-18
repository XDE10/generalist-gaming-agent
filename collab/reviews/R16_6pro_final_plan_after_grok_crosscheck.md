# R16｜综合 Grokbot、公开源码与论文后的最终技术路线

**项目：** `XDE10/generalist-gaming-agent`  
**研究日期：** 2026-12-03，UTC+8（新加坡时间）  
**核验基线：** `e6d15249d3c57a1a6a1235688e293e244f1e32ba`；本轮开始时远端 main 未变。  
**既有工作：** PR10、PR11 尚未合并；R15 为仅文档 PR12。  
**新增输入：** 用户上传的《GARC-前几名做法与可借鉴路径-自包含.md》。  
**本轮交付：** 技术决策、实际源码核验、接口规格、实施顺序与验收方案。未训练模型、未运行 GPU、未提交 Kaggle，本文不是新成绩报告。

## 0. 最终决定

**开发主线确定为：Qwen3.8-Flash-Next 的已公开运行栈，接入现有 CHIMERA / Game Compiler 可信执行链；让模型基于真实时间证据，编译可组合、有界、能在新观察上反复执行的短程序。**

这次材料改变了新增工作的优先级：**时间证据、每局教练上下文和程序表达能力先做；小型事实/动作收益模型后做；大规模局内 RL、512 路世界模型 MPC 暂缓。** 当前 Gemma BF16 保留为冻结对照和部署退路，不再默认它是唯一主模型。

| 决策项 | 本轮锁定的选择 | 理由 |
|---|---|---|
| 主模型开发路径 | Intel Qwen3.8-Flash-Next W4A16 AutoRound + Pennyroyal/SGLang + 匹配 MTP drafter | 有同场完整公开代码，推理资产和执行方式可以追溯 |
| 模型服务接入 | 复用 `LocalServerVLMCompilerBackend`，补精确运行配置与消息协议 | 仓库已经有 HTTP、SGLang 和 Qwen 路线，无需重造服务桥 |
| 快环 | 现有 CPU 感知、控制器、仲裁与动作回执链 | 维持世界运行时的连续行动，并保留已有归因和恢复机制 |
| 新的核心能力 | 时间证据 + 每局上下文 + 有界状态程序 | 补的是模型可以观察和表达的内容，而不是再加一层同名状态机 |
| 动态代码形式 | Python 风格前端可选，最终编译到有界 IR；不在 `Agent.step` 里执行任意 Python | 可以组合新逻辑，同时控制时延、状态、权限和动作持有 |
| 学习路线 | 离线教师轨迹 → 少量事实生产器/动作结果预测 | 在瓶颈明确、标签可信后补能力；不把大模型在线训练设为首要依赖 |
| 版本晋级 | 本地独立留出、完整 600 秒、真实部署和连续会话共同决定 | 公榜单次最好分、schema 正确率或吞吐不能单独决定 |
| 最终提交策略 | 最强稳定版本 + 经过验证且有互补能力的版本 | 不预留一个名额给尚未验证的世界模型方案 |

这是一条确定的工程路线。模型、程序和学习模块的启用范围由后文的验收门槛决定；它不包含“尚未运行就能保证进入前五”的承诺。

## 1. Grokbot 的报告增加了什么，哪些推断要修正

这份报告最大的增量是找到 **0.388 的完整公开方案谱系**、Turducken 的具体失败实验，以及 AutoPILOT / SIGame 两篇直接相关的新论文。选手履历可用于发现材料入口，不能据此还原他们当前未公开的 GGA 提交。

### 1.1 关键主张的复核结果

| 主张 | 本轮核验 | 对最终方案的影响 |
|---|---|---|
| 0.388 有 stateful coach、差分图和 Python 控制器 | **实际源码确认**，并取得 V1、V2 | 值得研究执行机制，不能仅凭说明文字复制 |
| 当前 V2 是否与获分 V1 不同 | **全部 code cells 完全相同**，仅首个 Markdown 不同 | 版本归属问题已排除；模块因果增益仍未证明 |
| “每次 2000 reasoning tokens” | 实际是开启 thinking，总生成上限为 2000+1000 | 消融要核对真实请求，不能只改常量名 |
| “0.2 秒 Python 控制器” | 确有本地视觉闭环；0.2 秒是观察网格目标 | 必须测完整处理链，不能把标题当硬时限证据 |
| “fatal frame” | 保存大场景变化前的一张观察，不等于可靠死亡识别 | 先称“场景变化前证据帧”，死亡标签另行验证 |
| Turducken 约 2150 token/s | 32 路并发、110 局共享 9 小时的整卡吞吐 | 不可用来预测本赛单局策略更新时延 |
| Turducken RL 没赢底座 | 属于其特定大模型训练、量化和合并尝试 | 支持谨慎投入大规模后训练，不否定小型结果预测头 |
| Zero 上涨约 0.258 多半是加样例脚本 | 缺逐局分和代码，归因不足 | 删除“更支持某一解释”的判断，不据此模仿策略 |
| 可给官方 12 个非样例公榜游戏逐局记账 | 本轮未取得这些逐局真值，通常只能读公榜聚合分 | 逐局配对放在本地留出集，官方只作聚合检验 |
| Orak 说明专家/混合策略过不了审核 | 官方明确允许部分内部规则、规划、记忆；处罚有具体边界 | 不用另一比赛否定当前混合架构 |
| Gemma 0.093 对 Qwen 0.388 证明模型差距 | 是不同完整系统，后者还含四个样例脚本 | 采用 Qwen 作开发主线有依据，模型净增益仍要同系统比较 |

来源：用户材料 U1、公开 notebook [S01]、[S02]、Turducken [S05]、Orak 官方澄清 [S10]。下面把最影响实施的证据展开。

### 1.2 两个分数量表确实不能混用

本轮直接读取了主办方 `results.json`：它明确写 `placeholder: false`，是 32 场、每场 10 分钟、以 optimal score 描述的研究量表；human 为 0.701，GPT-6.2 Astra medium 为 0.3323。[S11] Kaggle Data 页则以每场 human baseline 为 1，公榜/私榜分别取 16 场平均。[S12]

因此，不能比较 0.588 与 0.3323 来判断谁“超过”谁，也不能用 `0.3323 / 0.701` 换算。两个来源对 1 的定义表述不同，且聚合游戏集合与运行条件不一致；没有同一套逐游戏基线与结果，就没有可靠换算依据。现有聚合 JSON 也不足以证明两边具体截顶算法不同。

这里也修正 R15 的一个读取边界：**首页 HTML 的 Placeholder 文案是加载壳，不代表实际 JSON 全部是占位数据。** 我们现在已取得真实研究结果；它仍然不是 Kaggle 参赛榜。

### 1.3 榜首分数告诉我们的只有能力下界

按已公布三位小数计算，若四个公开样例都满分，0.588 需要另外十二场公榜游戏平均约 0.451；0.388 在同一假设下对应约 0.184。前者不是只靠样例脚本就能达到，后者也不能直接当作私榜能力。[S12]、[S13]

但这些都是条件推导，不是选手逐局成绩。尤其不能由两个下界之差，推导某个模块带来了多少分。Zero 的两次成绩相差接近 0.25，同样不足以识别改动原因；四个样例最多贡献 0.25 的变化，其余差值还可能来自非样例表现与运行波动。

## 2. 0.388 方案的实际代码：值得借的增量与不应照搬的部分

### 2.1 已经取得获分版本对应的代码

通过 Kaggle 正常公开 pull API 取得 V1 和 V2，返回 metadata 分别确认版本 1、2。两者 21 个 code cells 拼接后的 SHA256 一致：

`490d948fd3e75326d2d9918c39da5af5ca4b12a8d04b345b2d61e734489a3de5`

V1 已包含生成 Python 控制器。V2 主要把原有实验说明改成面向读者的介绍与成绩。完整 notebook 共 34 cells；相对 R15 读取的旧基线，有 27 个 cell 逐字相同。[S01]、[S02]

**证据等级要分四层：功能存在 → 默认接入 → 在获分运行中实际使用 → 该功能导致提升。** 本轮独立确认前两层；没有取得后两层所需的完整遥测与消融。0.374、0.388 仍是作者报告的两次整体提交成绩，且包含四个样例专用脚本。

### 2.2 最重要的执行路径

通用分支是：

`Dispatch → StartStepAgent → QwenAgent → Controller / committed program / actor`

Coach 可以给出 `CODE: none`、`CODE: keep` 或一个 `control(s)` 函数。合法控制器安装后，先于旧 program 的 commit 检查执行，运行期间不会每步再等待 actor 的 VLM 请求。

`s` 提供当帧颜色块、运动区域、玩家候选、像素、距离、相机平移以及持久的 `mem`。因此模型能写“重新找目标、重新计算指向、根据状态切换”的控制逻辑。**它新增的是可组合的视觉查询与状态更新能力，而不只是输出更长的按键序列。**[S01]（cell 13）

### 2.3 本轮发现的五个迁移风险

以下是静态代码结论，不是运行复现：

| 代码路径 | 实际行为 | 我们的处理 |
|---|---|---|
| `cell_13.py:770`，`Controller.call` | 120ms 在函数返回后才检查，未覆盖前置视觉/跟踪 | 使用可计量的有界执行，并测完整 step 时延 |
| `cell_13.py:678/729`，`_limited` / `ctl_compile` | 同进程 `exec`，只计控制器文件的 Python 行 | 不把 AST 和行数计数当成完整资源隔离 |
| `cell_13.py:770/1797`，`call` → `_ctl_step` | 返回字符串先清零 errors；解析失败再加一，连续坏字符串可一直是 1 | 错误计数只在整个动作验证成功后清零 |
| `cell_13.py:1797`，错误与 `skip` | 前两次错误可能保留既有输入；字符串 `skip` 又被解析成 wait | 用类型化 intent 明确区分保留、等待、释放 |
| `cell_13.py:1323` 及 coach / reload 分支 | coach TTL 达 75 秒，未见 pending 结果绑定场景 epoch；通用 reload 复位较弱 | 保留我们已有的 epoch、真实回执、撤销与恢复逻辑 |

上表行号按 notebook 中对应单元原样展开为文件计算，代码版本由 §2.1 的哈希固定。另一个特别容易误导消融的细节是：`COACH_THINK=0` **没有**在生产 `plan+convo` 路径关闭 thinking；`cell_10.py:113/121` 写死 `enable_thinking=True`，改常量只会缩小总 token 上限。[S01]（cell 10）

公开 notebook 普通运行约 27 秒，也不能证明完整模型冷启动通过：其 `FULL_COMMIT=False` 会在普通 commit 时跳过服务启动，真正加载在 competition rerun。[S01]（cells 8/33）

### 2.4 从这份代码吸收什么

保留四项设计思想：

1. 让教练看见有时间和动作来源的变化证据。
2. 让模型生成在新画面上重新求值的局部控制逻辑。
3. 保留每局推理和验证历史，减少重复发现同一规则。
4. 在快控制器工作时减少不必要的 actor 请求。

同时继续使用我们的真实执行归因、租约、epoch、输入释放与配对评测。**移植思想与必要接口，不整体替换现有执行链。**

## 3. 新论文与往届高手，怎样改变技术判断

### 3.1 AutoPILOT：主要证据支持让动作跨越模型思考间隔

论文报告完整系统成功率 68.6%，删除 controller、保留 macro 仍有 64.7%，两者都删降至 45.8%。另一单次对照中，禁止程序运行时读屏赢 78/120，完整系统赢 83/120，差异 p=0.30；这不等于闭环无效，而是不能把整体增益全部归给动态 Python。项目页仍写 Code coming soon，完整控制步骤中位约 0.41 秒。[S06]

我们的推论：当前仓库已有宏和快速闭环，相对“每次等模型只做一个动作”的提升空间不能原样套用。**新增程序必须证明它比现有参数化技能更能表达所需机制。** 因此要保留 macro-only 对照，避免为语言执行器投入很多工程却只重现已有能力。

### 3.2 SIGame：支持“经验写入程序”，但不能照搬预算

SIGame 已公开代码，采用 `step(frame, state)` 持续执行程序并根据反馈改写。47.80% 与 30.90% 的比较，前者允许每轮最多八次一分钟执行、大量开发输出 token 并选本轮最佳结果；对照则是单个连续窗口。开发模型思考时间与初始轨迹也不能当作免费的 GGA 局内时间。[S07]、[S08]

我们借鉴执行接口、版本冻结和真实动作反馈，重新实现最小必要部分；不假设它的 Docker/cgroup/外部模型开发环境能直接进入 Kaggle。公开源码和可复制许可也需分别确认，该仓库本轮未检出明确 LICENSE/COPYING。[S08]

### 3.3 Turducken：优化吞吐时不能丢掉行为质量

其 2150 token/s 是多局并发总吞吐；191 项加速中 69 项曾进入某次提交，不是最终同时开启。copycat 从 25 个公开游戏各仿一个，扩成 50 个是为填满并发槽。作者所谓至少四次是两臂合计，示例为各两次；notes 的大幅提升又同时恢复了 exact draft acceptance，不能算 notes 的单变量结果。[S05]

我们的推论：固定同一模型、输入、实际并发和输出质量，再比较 serving。对会改变输出分布的量化、采样、近似接受、截断，必须同时测游戏分数。大模型 RL 的负结果不覆盖我们计划中的小型事实/动作结果模型。

### 3.4 Majkel、Retro、Orak 的可迁移范围

- **Majkel：** 20M Transformer、约 4941 牌组和 11B 通才步数有作者依据，但观察和合法动作来自固定 PTCG 引擎；最终两套牌还做了大量专项训练。我们借冻结对照、近重复牌组降权与稀有牌型加权采样、训练稳定性，不照搬算力规模，也不据此猜测其当前 GGA 用了 RL。[S09]
- **Retro：** 冠军 RGB、组合动作和新颖性奖励有官方复盘；测试关仍允许约百万步适应，主要是 Sonic 新关卡，不能当作十分钟未知玩法的直接证明。[S14]、[S14B]
- **Orak：** 官方允许某些内部搜索、规则策略和记忆；处罚绑定具体的硬编码场景、接口或工具违规。它的 LLM 使用量门槛不是 GGA 的已知要求，不能迁移为“我们的 CPU 控制器不该发挥作用”。[S10]、[S10B]

Grokbot 对 Procgen 的队伍/作者与双赛道获奖表述，继续采用 R15 的修正口径：论文最终评估表与颁奖公告分开，不再复用混淆后的姓名归属。[R15]

## 4. 当前仓库要保留什么，以及 R15 必须纠正的接入判断

### 4.1 当前已经有可复用的模型服务通道

本轮全文读取了 `src/game_compiler/vllm_backend.py`（517 行），并核对 `submission/agent.py` 初始化。[R01]、[R02]

| 位置 | 已有实现 |
|---|---|
| `vllm_backend.py:37` | `CHALLENGER_ROUTES`，含 Gemma、Qwen3.8 等配置 |
| `:164` | SGLang launch 分支，目前使用 DFLASH 参数 |
| `:202` | Flash-Next FP4 路线显式设置 PLE CPU offload |
| `:337` | `LocalServerVLMCompilerBackend`，支持本地 vLLM/SGLang HTTP |
| `:404` | 通用消息生成入口与请求遥测 |
| `:65`、`:297` | 当前图片上限为 3，且有消息转换约束 |
| `submission/agent.py:108` | 实际生产入口可以选择本地服务 backend |

**修正 R15：** `qwen4_exp` 识别和全 GPU 驻留限制，只适用于原 Transformers 加载路径；它们不证明整个系统接不了 Qwen3.8。当前需要补的是 **Intel W4A16 + Pennyroyal v2.5.3 + NEXTN/MTP 的精确 profile、消息和遥测接线**，不是重写 HTTP 后端。

也不能把当前 DFLASH 配置只换模型路径就当成 NEXTN/MTP 已适配。现有 Flash-Next FP4 配方是可保留的后续候选，但它与同场公开的 Intel 路线不是同一个受控实验。

### 4.2 现有执行层的真实边界

PolicyV2 已有闭环跟踪、避险、规划；DSL v1 有参数化时序技能；CPG v3 有可配置转换；macro 有守卫、stamp 与 receipt。它们并非只能输出固定按键。[R03]、[R04]、[R05]

但模型目前不能自由定义新的视觉查询组合、数值关系、小规模记忆变量及更新公式。新机制通常需要宿主先实现一个事实或模板。

因此新增能力的定义应是：

> 模型根据当前游戏证据，构造有限的观察查询、算术/比较、状态更新与动作意图；宿主在每个新鲜观察上执行它，并负责验证、时序、回执和中断。

这扩展了 Game Compiler 的可表达范围，同时保留已经有价值的执行基础。

### 4.3 继续保留的因果与恢复链

PR10 的观察新鲜度和控制证据、PR11 的隔离评测和刷新事务，应先进入集成验证。main 已有的动作账本、epoch、宏守卫、菜单退出证据、真实派发回执和同局重开记忆继续使用。[R06]、[R07]

`on_ground` 已有生产者；保留的 `landed` 宏事件不能被误写成没有地面状态能力。`exec_constant_velocity` 的 HUD 进度项在同帧候选间相同，确实不能单靠这一项改变动作排序，但其他风险、距离和碰撞项已经随动作变化。[R03]、[R15]

### 4.4 第一版资产清单

| 资产 | 采用方式 | 必须冻结的内容 |
|---|---|---|
| [Intel Qwen3.8-Flash-Next W4A16 AutoRound][S15] | 主权重，复现公开 notebook 的 PLE offload 路线 | HF revision、全部 shard 与配置哈希、许可证、实际 RAM/VRAM |
| [Albucino 量化变体][S16]中的匹配 MTP 资产 | 只提取并验证 drafter；不据此把主模型改成 FP8PLE | INT4 group32、compressed-tensors 配置、target tokenizer 与 MTP 权重映射 |
| [Pennyroyal/SGLang fork][S17] | 先固定公开 notebook 使用的 v2.5.3 配方与离线 wheelhouse | Python 3.12、CUDA/依赖版本、wheel 哈希和实际启动参数；不能自动用当前主分支替代 |
| FR-Spec token map / tokenizer | 使用公开运行代码中的配对校验 | 两份文件各自哈希；不匹配时不能静默跳过校验并宣称同一实验 |

权重页面使用 Qwen Community License 1.0。[S15]、[S16] 本轮未下载完整权重、未验证 wheelhouse 安装和冷启动；这些是工作包 A 的明确交付。公开服务代码的 64K context、max requests 2、NEXTN 3 steps / 4 draft tokens 只是基线配置，并不证明对我们的事件输入最优。[S01]（cell 8）

## 5. 最终系统的运行方式

```mermaid
flowchart TD
    O["截图、时间与动作回执"] --> E["新鲜度与事件证据"]
    E --> P["CPU 感知与可信状态"]
    E --> Q["异步 Qwen 教练"]
    Q --> V["编译、验证与版本安装"]
    V --> C["现有技能或有界程序"]
    P --> C
    Q --> F["通用 actor 候选"]
    C --> A["唯一动作仲裁器"]
    F --> A
    A --> X["官方键鼠工具"]
    X --> O
```

Qwen actor 和 coach 共用一个已加载的模型服务。CPU 快环不等待它们。通常由已有技能或新程序持续行动，只有缺少可用控制器、需要探索或处理新的交互时才请求通用 actor。coach 负责解释证据、更新假设与编译控制逻辑，不直接绕过仲裁器发送输入。

### 5.1 一个动作只能有一个当前所有者

恢复逻辑、现有宏、新程序、actor 共用一个输入所有权记录。安装新程序、响应新场景或处理异常时，显式决定是否继续、替换或释放当前输入。

必须区分三个概念：

| 概念 | 含义 |
|---|---|
| 程序有效期 | 这套控制逻辑是否仍适合当前游戏/场景 |
| 动作租约 | 当前动作在多少帧内被允许持续 |
| 实际暴露 | 动作何时真正被接受并施加了多少帧 |

模型不能用“我计划按住 1 秒”更新成“已经移动 1 秒”。程序可以存活多个决策点，每次只发当前允许的短动作。只有希望保留仍有效的输入时才使用真正的 `skip`；等待、释放和保留不能靠一个含糊字符串表示。

### 5.2 教练产生的是候选，不是不可撤销事实

教练输出分为：当前解释、未验证假设、建议探测、候选程序和需要宿主继续观察的信号。它不能自己写入 verified controls，不能把“看起来像角色”直接升级为控制已验证，也不能修改官方计分真值。

候选安装前复用当前 `FrameStamp` 的 `episode_epoch / scene_epoch / frame`，再显式附加文档重载代次，核对目标 witness、合法控制和预期使用条件。`same_generation()` 目前同时检查 episode 与 scene，不能遗漏同文档内的场景变化；若增加 game identity，需说明它与现有 episode 的映射，不另造含义重叠的代次字段。[R10] 旧候选失败时保留仍有效的旧策略；不得因为一次编译失败把代理变成一直等待。

## 6. 时间证据与每局上下文：第一批必须实现的增量

### 6.1 三张图的预算，改成真正有时间意义的证据

当前生产 `_visual_inputs` 是同一帧的全图与两张裁剪；`serialize_compact_state` 没有完整发送账本和动作历史。[R08] 第一版继续遵守最多三张图的现有传输上限：

1. **当前全图**：保留界面与目标的全局解释。
2. **相关动作之前的真实帧或对齐 ROI**：来自实际输入暴露之前。
3. **关键事件证据**：接触、释放、场景变化前后或与当前假设相关的局部证据；没有有效事件时不强行填满。

每张图附带源时间、实际 frame、epoch、坐标变换以及当时生效的输入。总视觉 token 使用真实 processor/服务统计控制，不能仅用像素面积估算。

差分图可作辅助视图，但不替代原始帧。相机运动、闪光、HUD 动画都可能制造大变化；未经验证时，事件名应为 scene transition，而不是 death。

### 6.2 建议的数据契约

以下是待实现接口规格，不是声称仓库已有这些类：

```text
EventEvidence:
  event_id, source_frame, observed_frame, source_time_s
  frame_stamp: episode_epoch, scene_epoch, frame
  document_epoch, game_identity
  frame_role, jpeg_or_roi, coordinate_transform
  actual_input_segments, dispatch_id, receipt_id
  verified_facts, uncertain_hypotheses, evidence_expiry
```

`actual_input_segments` 来自动作账本和回执，不来自模型原始输出。相同源帧重复到达时不能反复增加“已观察三次”的证据；PR10 的 freshness 字段在这里直接复用。

`game_identity` 只标识会话归属，其复位映射必须与现有 episode 管理一致；`document_epoch` 补足 reload 失效边界，不替代 `scene_epoch`。

### 6.3 上下文用滚动证据，不再叠一个庞大世界模型

采用每局滚动上下文，保留：简述、已验证控制、近期动作与结果、仍有效的目标、失败反例、当前程序版本、模型的近期解释。明确区分宿主证据与模型推测，后者可以被后续观察撤销。

建议请求结构是：固定 system/brief → 已归档文字历史 → 当前事件文字与最多三张图。旧事件归档为稳定文字；当前视觉片段不无限累积成多模态录像。归档后不每轮改写旧前缀，只有达到上限才做明确裁剪，并记录 cache hit、重算和裁剪成本。

这与公开 notebook 的完整历史图文不是完全相同的实现，必须作为本仓库的受控变体测量。它使现有三图通道能继续使用，同时避免为延长历史无条件增加图像输入。

参考方案的 64K 上下文、44K 裁剪、三轮保留可以用于**原样基线复现**；生产配置由实际 RAM/VRAM、前缀缓存和完整闭环结果决定。不得把“大上下文”本身当成收益证明。

### 6.4 确认两个实际服务接线点

`vllm_backend.py:297` 的消息转换目前重建 role/content；`:460` 虽读取 reasoning 字段用于时间统计，返回结果主要累计 content。[R01] 若要复现每局有状态 coach，需要显式支持并测试推理字段、模式与历史的传递，而不只是把 Python 列表保存起来。

`submission/agent.py:108` 的生产初始化也需要接入所选 profile 的 engine metadata、chat template kwargs 和每种调用的 token 配额。运行产物要报告真实 `enable_thinking`、输出上限和 served model，而非只记录用户希望的配置。

## 7. 有界状态程序：具体做到什么程度

### 7.1 第一版语言的范围

允许模型新组合以下能力：

- 宿主提供的有限 ROI、运动块、轨迹、模板匹配和界面变化查询；结果带来源与新鲜度。
- 标量算术、比较、距离、夹限、排序后取前 K 个候选。
- 少量有界数值/枚举状态、计数器、迟滞阈值、阶段转换。
- 移动、指向、短按、释放、等待、保留输入、请求教练等类型化意图。
- 预期效果、终止条件、失效条件和交接原因。

视觉特征必须来自当局观察与绑定过程。不能通过游戏名称、固定 RGB 或固定路线把四个样例脚本藏进程序库。模板、颜色或阈值若在当局学习，必须记录来源，并能在场景变化后重新验证。

第一版不提供无界循环、递归、任意 import、任意文件/网络调用、无界数组和任意对象反射。所有图像查询由宿主在限定分辨率、ROI 和对象数量下执行。程序语言可以采用模型容易生成的 Python 风格，但验证后转换为宿主解释的 IR，不调用通用 `exec`。

### 7.2 输入、输出与事务

```text
ProgramSpec:
  version, program_hash, source_stamp, evidence_refs
  visual_queries, bounded_registers
  state_update_graph, intent_graph
  expiry, preconditions, abort_conditions, resource_limits

TickInput:
  fresh_observation_id, stamps, current_visual_evidence
  control_bindings, actual_held_inputs, last_receipt
  progress_evidence, remaining_game_time

TickResult:
  action_intent, proposed_state_update
  expected_effect, handoff_reason, resource_usage
```

状态分成两部分：

- **观察状态**：新的可信观察到达后可以更新，例如一个对象已连续出现两帧。
- **动作状态**：与派发、接受、实际暴露和效果关联。例如“已发出点击”“点击被接受”“界面确实改变”是不同状态。

先计算候选更新，再验证；发生异常或超限不能留下部分提交的字典。依赖动作成功的转换必须等待匹配回执或效果证据。同一源画面的视觉证据最多累积一次；动作状态按 dispatch/receipt ID 独立去重。收到新回执、时间越界或撤销时，即使没有新画面，也必须推进相应状态并执行释放。不能把视觉去重误写成整个 runtime 的入口门槛。

### 7.3 和当前模块怎样连接

程序返回 `ActionIntent`，宿主绑定 control/target，转换为现有 proposal，再走 `controller._guard_proposal`、仲裁、协议校验、dispatch 和 ledger。[R09]

需要给 program 明确来源类型，不能伪造 `cpg:` 前缀来跳过已有守卫。程序只消费 verified controls，不自行创造这类证明。新版本在决策边界原子安装，保留 hash、生成来源和被替换版本。

### 7.4 时间与失败边界

第一版使用静态节点/状态/对象上限加运行操作预算。CPU 快环始终有一个可返回的可信策略；昂贵查询与模型请求不能占住动作返回路径。

作为初始工程目标，可将新增 IR 求值预算设为个位数毫秒，再在完整 step 上测 p50/p95/p99、最大耗时及实际网格命中。**这些是待验收预算，不是现有性能数据。** 图像解码、跟踪、IPC、守卫和序列化全部计入完整时延。

异常、过期或撤销时，宿主明确结束当前程序租约，释放需要释放的输入或切换到可信恢复策略。`skip` 只用于确实希望继续的旧输入，不能作为所有失败的统一答案。

如果有界 IR 在经过诊断的失败任务上确实无法表达有效策略，再单独研究隔离 Python 挑战者。不能把子进程等同于完整隔离，也不以未知的 Kaggle Docker 能力作为主线依赖。

## 8. 算力与探索怎么分配

### 8.1 快控制、actor、coach 的职责

| 层 | 运行时机 | 产物 | 退出/中断条件 |
|---|---|---|---|
| CPU 技能/程序 | 新鲜观察触发视觉决策；新回执、超时和撤销独立处理 | 短动作意图或释放/交接 | 前置条件失效、资源超限、事件触发或租约被撤销 |
| 通用 actor | 没有有效程序，或新交互必须即时作出候选时 | 短程序或单个意图 | 结果过旧、目标变化、已有更优控制者接管 |
| coach | 新规则、失败反例、有效进度停滞、阶段变化 | 假设、探测或新程序 | 队列被更新候选替代、来源失效、预算耗尽 |

服务允许的请求数不等于当前 worker 已支持并行 actor/coach。`AsyncCompilerWorker` 目前是一个运行槽、一个可替换等待槽和一个结果槽，按 stamp 严格递增去重；`_compile` 只验证现有 PolicyV2/DSL v1 输出。[R11] 首版复用单一调度与计费入口，增加 request kind，复用已有 request ID 区分请求与结果，明确 actor/coach 优先级、替换和按类型验证的规则；不得伪造递增帧号绕过去重。若后续允许并行，再显式处理多个结果、取消和 GPU 争用。模型后台排队时，旧的有效程序继续运行。

**必须同步迁移咨询预算。** 当前 `ChimeraAgent` 与 router 默认每 episode 16 次、累计 6.0 秒，另保留 25% 紧急额度；生产入口未覆盖这些默认值。[R12]、[R13] HTTP backend 的 `gpu_seconds` 实际是服务推理或请求墙钟代理。[R01]（约第 495 行）长上下文 coach 若无意沿用六秒上限，可能首个调用后就失去后续咨询机会。A/C 要显式配置两种调用共享的次数、累计预算和保留额度，按实测校准并记录计费来源，不能由两个调用方各自重复扣费。

### 8.2 探索不设固定一分钟黑箱阶段

允许依据 brief 提供的控制做小剂量试探，再用实际输入暴露、静默对照、镜头补偿和后续效果提高置信度。已经确认的控制不必每局从零重新枚举；新场景下的几何与目标仍要更新。

尚未验证的控制通过宿主已有的受限探测与证据路径处理，不能让生成程序自行授予 verified 标记；程序执行与控制发现分别使用各自允许的输入条件。

教练建议探测时，应说明要区分哪两个假设、需要何种观察、可能损失什么。选择能在有限时间内改变后续决策的探测。不要把新奇像素、不断滚屏或 HUD 动画本身当作成功探索。

公开 notebook 的前 15 秒 probe gate 是可参考的启发，不应变成我们晚期不能恢复菜单、不能辨认新关卡的硬限制。

### 8.3 单局与跨局记忆分开

同一游戏重开可保留已验证控制、失败反例和抽象规则，重置位置、目标、当前输入和失效视觉绑定。新游戏清空当前程序和游戏专属假设。

跨局只保留经过多款游戏验证的抽象技能、校准统计和工具使用经验。模型在上一游戏写下的颜色、坐标、按键或对象名字，不直接成为下一游戏的事实。重新加载或重启文档时要显式处理 epoch，不能只靠 brief 改变判断新局。

## 9. 小模型学习的最终定位

本轮把学习模块放到主线执行可用之后，并没有放弃它。原因是当前最有价值的新增证据指向时间与可执行表达，而现有轨迹中的归因和控制验证仍需集成 PR10/11。

### 9.1 先做两个离线诊断上界

| 诊断 | 替换内容 | 保留内容 | 结果如何决定后续 |
|---|---|---|---|
| 感知上界 | 本地训练游戏的角色/目标/障碍等可靠真值 | 当前规划、动作和时间协议 | 若改善明显，优先训练事实/感知模块 |
| 策略表达上界 | 人工写出的最小合法程序或可信教师的选择 | 实际输入执行、回执和恢复 | 若人工有效而生成无效，优先改编译反馈；若也无效，先查执行链 |

这些真值只用于许可的离线训练/诊断，不能进入提交代理的隐藏观察。游戏生成器、教师和评测划分先冻结来源，避免把留出答案泄漏给模型。

### 9.2 只选一个明确问题开始训练

候选包括高频缺失的事实，或在当前合法候选中预测短期效果、危险和子目标完成概率。输入包含目标语义、当前视觉/历史、控制绑定、候选动作及持续时间；标签来自实际生效动作与可信后果。

不能简单训练一个不看任务的“HUD 数字增长就是好”的价值函数。购买、消耗资源、等待时机等行动可能让短期数值下降却更接近目标。应使用目标条件的结果标签，并对没有把握的新机制允许弃权。

保留线性/小 MLP 等简单对照，再考虑更大视觉模型。学生的第一次晋级必须发生在整源游戏或机制留出集上，不能只报训练截图准确率。

### 9.3 暂缓的投入

大规模 VLM 局内 RL、在陌生游戏中即时学习完整世界模型、512 路 MPC、NitroGen 动作空间改造和同时铺开多个量化模型，都不进入第一轮实现关键路径。它们各自需要额外能力证据或数据准备；当前资料没有证明它们比补好执行和观察更值得先做。

## 10. 下一批工程任务：文件边界与依赖

先对 PR10/11 做集成验证，再从同一个冻结集成基线分支推进。以下是后续任务规格，不是本轮已经创建的代码 PR。

| 工作包 | 主要文件/接口 | 必须交付 | 依赖与边界 |
|---|---|---|---|
| A：Qwen 精确运行 profile | `vllm_backend.py`、启动/preflight 脚本、`submission/agent.py` | Intel/AutoRound/Pennyroyal/NEXTN 配置；真实模型、依赖、draft/tokenizer 指纹与启动遥测 | 复用 HTTP；不得把 DFLASH 旗标套到 NEXTN；不全局放宽 Transformers 驻留检查 |
| B：事件证据协议 | `contracts.py`、`frame_view.py`、`compiler.py`、`vllm_backend.py` 的消息转换 | 三图事件包、实际输入账本、来源 stamp、视觉预算 | 依赖 PR10；和 A 约定消息转换文件的单一负责人 |
| C：每局 coach 上下文 | 新 `coach_context.py`；`compiler.py` 请求/结果契约与 worker 接线 | 稳定文字前缀、推理模式、裁剪、事实/假设分层；request kind、结果身份、类型验证、优先级和过期处理 | 依赖 B；A/C 共同配置咨询预算，不建立第二套调度/计费真值 |
| D：有界程序执行 | 新 `program_ir.py`、`program_runtime.py`；compiler/controller/router 接线 | 新产物验证、类型化 intent、状态事务、资源预算、原子安装、失败释放 | 依赖 B/C 和 PR11；现有 v2/macros 保留作对照 |
| E：生产一致评测 | runner、lockstep adapter、benchmark 与 bundle 入口 | 同 schema/图片/backend；effective mode；600 秒与连续会话；单变量配置 | 复用 PR11，不能再用 rule smoke 证明真实模型运行 |
| F：小模型试验 | 离线采集/训练/评测，单独 feature flag | 一个可信教师数据集和一个具体小模型的留出结果 | 仅在上界与失败分布支持时启动 |

推荐执行顺序：**集成基础 → A/B → C → D/E → F。** A 与 B 的独立部分可并行；共享契约和消息格式先由一个负责人冻结，避免两个分支各造一套字段。

`data/` 官方契约不改。新增实验配置、程序生成记录与评测产物放在项目已有的实验/报告位置，不能把测试真值加入 agent 输入。

## 11. 用一轮有上限的实验，决定主线能否晋级

### 11.1 先冻结三个不同用途的数据集合

- **开发集 D**：允许反复观察与调试，用于快速诊断。
- **验证集 V**：不同源游戏，固定 seed、视口、计分版本与机制标签，用于版本选择。
- **封存挑战集 T**：包含新控制语义、镜头/奖励变化或未见机制组合，只在候选冻结后打开。

同一源游戏的复制、换皮、seed 和小参数变体必须属于同一组。生成游戏可以扩充训练和诊断，但不能用文件数冒充独立机制数。对每个游戏记录 `source_game_id / source_commit / family / provenance / teacher_access`。

四个公开练习游戏主要用于协议、启动和回归，不进入通用模型晋级的主要成绩。官方十二个非样例公榜游戏不能被冒充成本地可读取的验证集。

### 11.2 模型与系统对照分开

第一轮至少比较：

| 对照 | 要回答的问题 |
|---|---|
| Gemma BF16 + 当前生产执行器 | 当前能力底线是多少？ |
| Qwen W4A16 + 同样的生产输入/执行器 | 换模型与服务本身带来多少变化？ |
| 公开 Qwen 方案的通用分支 | 有同场材料的完整另一套 harness，在本地留出上是什么水平？ |

公开通用分支移除样例专用路由后，是新的实验配置，不能继续把 notebook 的 0.388 当成它的预期成绩。它也不取代本仓库主线，只提供强对照和可能的教师轨迹。

### 11.3 组件消融的六个配置

固定同一个 Qwen 服务和实际预算：

| 配置 | 时间证据 | 每局上下文 | 新视觉查询 | 有界程序 |
|---|---:|---:|---:|---:|
| C0 | 否 | 否 | 否 | 否 |
| C1 | 是 | 否 | 否 | 否 |
| C2 | 是 | 是 | 否 | 否 |
| C3 | 是 | 是 | 是 | 否 |
| C4 | 是 | 是 | 否 | 是 |
| C5 | 是 | 是 | 是 | 是 |

C2–C5 形成“新视觉查询 × 新控制表达”的 2×2 对照，避免把新增感知全部算成语言执行器收益。C0/C1、C1/C2 分别检查时间证据和每局上下文。

表中“无时间证据”仅指不向模型提供新增事件包，现有 CPU 跟踪历史、动作账本、恢复逻辑和预算在各臂保持一致；否则会把执行基础的变化混入模型观察消融。

既有 v2 在 C3 中获得同样的新感知结果，按其现有可消费表示提供；不能给程序版本偷偷加入真值。若某种查询无法被旧执行器使用，应把它记为接口表达差异，不宣称已经完全控制所有变量。

### 11.4 首轮预算的具体排程

下面是规划值，按单卡串行游戏时长计算，不代表本轮已启动，也不假定 Kaggle 提交一定不扣交互配额。

| 阶段 | 规模 | 名义游戏时间 |
|---|---|---:|
| 三条模型/系统路线快速筛查 | 开发集 D：3 臂 × 8 游戏 × 2 seeds × 120 秒 | 1.6 小时 |
| 六个组件配置快速筛查 | 验证集 V：6 配置 × 8 游戏 × 2 seeds × 120 秒 | 3.2 小时 |
| 冻结两臂正式配对 | 封存集 T：2 臂 × 12 游戏 × 3 seeds × 600 秒 | 12 小时 |
| 一个候选连续会话 | 从 D/V 编排 32 局，单 Agent、每局 600 秒；允许重复，不计作 32 个独立泛化样本 | 5.33 小时 |
| 冷启动、失败重测与调度预留 | 按实际耗时记录，超预算就停止扩张 | 约 3.87 小时 |
| **第一轮计划上限** | 不含尚未计量的首次资产准备 | **约 26 小时** |

正式两臂应是预先选定的新候选与冻结基线；打开 T 之前锁定配置、主指标、比较方向和晋级规则。T 一旦被用于改代码或调参数，就不再是封存集；下一轮确认必须另留未使用来源。连续会话只验证长时资源与状态隔离，不另外宣称独立泛化收益。

120 秒筛查主要排除启动、时序、接口和显著灾难性失败。每局上下文或适应模块可能前期付出成本、后期获益，短程未涨分不能单独成为淘汰依据；正式候选结合预先明确的失败诊断与假设选择。

若还没有足够多通过可运行性核验的游戏，就先缩小快速筛查，不用目录里的条目凑数。正式验证未达成可信判断时，结果应为“证据不足”，而不是挑一次最好分。

### 11.5 真实噪声与统计单元

新增噪声帖汇总的合并标准差约 0.00853、自由度仅 5；作者自己的前三组约 0.00253，较大的波动主要来自另一对二手重复记录。约 0.01 是保守工作值，不是全部代理的固定误差。[S03]

我们重复同一 artifact、固定配对种子、交替运行顺序，按源游戏/机制聚类计算差值和区间。帧、决策次数和同游戏的 seed 不当作完全独立样本。开发集挑选最好者后，再去冻结验证集确认，避免选择偏差。

时间统计要报告图像形成至动作真正生效的完整链。讨论作者给出的 199/149/99ms 与 handoff 滞后有关；固定函数 120ms 或总体 130ms 不保证所有情况都命中下一网格。[S04]

## 12. 晋级门槛、必要测试和终止条件

### 12.1 分三道门验收

**门 1：运行真实性。** 真实加载目标模型；effective mode、served model、量化、draft、tokenizer、engine 与配置指纹完整。冷启动符合 15 分钟限制，系统 RAM/GPU 实测有余量，不因回退 rule 而伪装成功。

**门 2：执行正确性。** 有动作回执、真实暴露、场景/文档 epoch、资源边界和明确输入释放。后台请求失败、旧结果或坏程序不能阻塞快环，也不能污染下一游戏。

**门 3：闭环收益。** 正式 600 秒配对中的均分、零分覆盖、关键机制与尾部损失可解释。可先采用本地冻结计分口径下均分提升至少 0.02、配对区间支持正收益作为工程晋级门槛；该数值是资源选择标准，不是统计定理，也不保证十二个游戏足以检出它，更不等于 Kaggle 必然增加 0.02。

如果某版本有更高均分却显著增加一类游戏的灾难性失败，需要单独决定是否只在证据满足的场景启用，而非默认全局替换。

### 12.2 需要的测试必须对应真实风险

| 风险 | 必要反例 |
|---|---|
| 状态在动作未执行时前进 | 拒绝、丢失、延迟、被替换和部分执行的 receipt |
| 老画面/老回复污染当前控制 | 重复源帧、乱序结果、同局重开、新局、文档 reload |
| 程序卡住或内存膨胀 | 节点/查询/对象/状态上限，异常后的状态回滚和恢复 |
| 错误输入一直保持 | 连续坏字符串/坏 intent、过期、主动撤销、程序所有权切换 |
| 消融没有真的生效 | 服务收到的 thinking、context、输出上限、程序开关与实际路径核对 |
| 评测与部署两套行为 | 隔离包使用真实 backend、同图片和 schema；禁止只跑 rule smoke |
| 长局状态污染 | 一个实例连续多游戏；跨局内存与缓存、队列、线程和资源增长 |

不为低影响文档编辑扩测试；这里列出的是未来新增运行逻辑的必要工程门槛。

### 12.3 三种明确的停止信号

1. **人工合法程序都不能改善同一任务：** 停止扩语言，先查感知、动作映射、时序和计分。
2. **新程序可生成但长期不安装、不执行或不产生效果：** 停止扩大模型，先修有效覆盖链。
3. **两轮受控实验都没有留出净收益：** 暂停该模块，不继续通过调 public 最好分维持叙事。

## 13. 最终提交怎么选

第一候选采用通过上述三道门的最高稳定版本。第二候选只从已验证版本中选：若它在相同留出上的错误模式与第一候选互补，且自身部署/成绩可信，就保留；否则不为了“对赌”提交一个未经验证的大架构。

最终冻结时记录全部资产哈希、服务参数、程序语言版本、prompt、数据来源和计分口径。每一次官方提交应回答一个明确问题，不把每天五次的额度当作已确认可无限试错的实验预算。官方当前额度应在实际提交前再次核对。

我们不能从公开材料承诺 0.5 或前五。可以承诺的是：这套路线把当前已有的工程资产、同场可读强方案和最相关论文收敛到了同一个可验证实现，避免继续同时押注多个尚未跑通的大系统。

## 14. 最后给工程 Agent 的短任务书

> 以集成 PR10/11 后的冻结基线为起点，复用 `LocalServerVLMCompilerBackend`，增加 Intel Qwen3.8-Flash-Next W4A16 / Pennyroyal / NEXTN-MTP 的精确 profile；先跑通真实离线模型与通用参考臂。同步扩展 worker 的请求类型、身份去重和结果验证，并显式迁移当前 16 次/6 秒咨询默认预算。随后接入最多三张真实事件帧和实际动作账本，建立每局滚动教练上下文。扩展可组合的有界状态程序，输出类型化 ActionIntent 并走已有 guard、仲裁和 receipt；不要在 Agent.step 中直接 exec，也不要复制四个样例专用脚本。保留 scene/episode/document 失效边界，视觉去重不能漏处理回执、超时和撤销。用 C0–C5 消融、冻结后 600 秒封存集配对和单实例连续会话决定晋级。只有上界诊断支持时，再训练一个小型事实或动作结果模型。所有新成绩必须附完整产物指纹；不改 data/。

---

## 附录 A：本轮证据与读取范围

### A.1 版本指纹

| 材料 | 指纹 |
|---|---|
| 用户上传 Grokbot 报告 | 52495 bytes；SHA256 `2b2fe1a36d191f05b78431f9ecb8c82586cfe8ccbbad96993044c28718e4dee5` |
| 本仓库 main | `e6d15249d3c57a1a6a1235688e293e244f1e32ba` |
| 0.388 V1 notebook | SHA256 `d5b8b899f708291b454aff66dc01412e775e9a6badbd7e085e44a0b909c327fc` |
| 本轮取得的 0.388 V2 notebook | SHA256 `311afcc3a9c3aa1764920820d6095683518cc9259c49c8376175b9287aff5ae4` |
| V1/V2 全部代码单元拼接 | 两者均为 `490d948fd3e75326d2d9918c39da5af5ca4b12a8d04b345b2d61e734489a3de5` |
| Majkel WRITEUP 内容 blob | `dee2b1f22ef5c8545e3fbd2cbb86b2d4f55a17a6` |

V1/V2 文件哈希针对本轮解出的 notebook 表示；代码等同性另用同一提取/拼接规则核验。未把仅有相同标题当作版本一致。

### A.2 读取范围

沿用 R15 已完成的 22 个核心源码全文审阅与 261 个 tracked blobs 一致性校验；本轮再次确认远端 main 未变。新增全文审读 `vllm_backend.py`，定向复核 submission、PolicyV2、DSL、CPG、guard 和 dispatch；没有谎称本轮重读了全部仓库。

公开方案重点全文读取新增 agent（1917 行）、backend（241 行），并核对服务、包装、分发和版本差异。Turducken 读到了搜索索引返回的大段作者正文，未取得其完整逐次实验日志。AutoPILOT、SIGame、Majkel、Retro 和 Orak 使用论文、作者代码或官方页面核验。

本轮没有新 GPU 成绩、Kaggle 提交或训练结果。本文所有新配置、预算和晋级门槛都是实施规格；作者数据、源码事实和本轮推论分别标明。

## 附录 B：主要来源

**U1**：用户上传《GARC-前几名做法与可借鉴路径-自包含.md》，指纹见上表。其“官方浏览器核对”是该报告提供的来源说明；本轮没有冒称自己重做了同一浏览器操作。

- **S01**：[0.388 Notebook][S01]；实际代码以 S02 的 V1/V2 为准。
- **S02**：[Kaggle V1 公开 API][S02]、[V2 公开 API][S02B]；正常版本下载。
- **S03**：[公榜噪声讨论][S03]；组别和小样本限制。
- **S04**：[实际回复时限讨论][S04]；作者的 kit/解码测量。
- **S05**：[Turducken 作者复盘][S05]；ARC3 公榜第五，而非本场方案。
- **S06**：[AutoPILOT 论文 v2][S06]、[项目页][S06B]。
- **S07**：[SIGame 论文][S07]。
- **S08**：[SIGame 作者仓库][S08]；执行接口与部署边界。
- **S09**：[Majkel PTCG WRITEUP][S09]。
- **S10**：[Orak 官方澄清][S10]、[最终评审与结果][S10B]。
- **S11**：[主办方研究结果 JSON][S11]；与 Kaggle 量表分开。
- **S12**：[Kaggle 官方 Data][S12]；接口、计分、会话与时间。
- **S13**：[公榜采集快照][S13]；第三方，不能冒充官方实时榜。
- **S14**：[Retro 官方结果][S14]、[比赛预算][S14B]。
- **S15–S17**：[Intel 主权重][S15]、[MTP 资产来源][S16]、[Pennyroyal runtime][S17]。
- **R01–R13**：下方固定到 `e6d1524` 的源码，以及 PR10/11 链接。
- **R15**：[上一轮完整报告][R15]；本报告 §4.1 与 §1.2 明确修正其读取范围与接入判断。

[S01]: https://www.kaggle.com/code/kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor
[S02]: https://www.kaggle.com/api/v1/kernels/pull/kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor?versionLabel=v1
[S02B]: https://www.kaggle.com/api/v1/kernels/pull/kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor?versionLabel=v2
[S03]: https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/763810
[S04]: https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/762744
[S05]: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken
[S06]: https://arxiv.org/html/2611.28202v2
[S06B]: https://autopilot-harness.github.io/
[S07]: https://arxiv.org/html/2611.24590v1
[S08]: https://github.com/TabibitoQZP/SIGame
[S09]: https://github.com/Michal1337/pkmn-kaggle/blob/main/WRITEUP.md
[S10]: https://discourse.aicrowd.com/t/announcement-clarifications-on-prompts-fine-tuning-tool-usage-and-hidden-test-cases/17741
[S10B]: https://www.aicrowd.com/challenges/orak-game-agent-challenge-2025/winners
[S11]: https://generalistgaming.org/data/results.json
[S12]: https://www.kaggle.com/competitions/generalist-gaming-agent/data
[S13]: https://garc.logarb.com/api/v1/board
[S14]: https://openai.com/index/retro-contest-results/
[S14B]: https://openai.com/index/retro-contest/
[S15]: https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound
[S16]: https://huggingface.co/albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE
[S17]: https://github.com/jpezzulli/sglang-rtxpro6000
[R01]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/vllm_backend.py
[R02]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/submission/agent.py
[R03]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/policy_engine.py
[R04]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/dsl.py
[R05]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/cpg_v3_graph.py
[R06]: https://github.com/XDE10/generalist-gaming-agent/pull/10
[R07]: https://github.com/XDE10/generalist-gaming-agent/pull/11
[R08]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/compiler.py#L1170
[R09]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/controller.py#L1439
[R10]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/contracts.py#L49
[R11]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/compiler.py#L587
[R12]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/chimera_agent.py#L107
[R13]: https://github.com/XDE10/generalist-gaming-agent/blob/e6d15249d3c57a1a6a1235688e293e244f1e32ba/src/game_compiler/router.py#L38
[R15]: https://github.com/XDE10/generalist-gaming-agent/blob/298bcc387df9c4329b1f078096eb0520566df345/collab/reviews/R15_6pro_competitive_research_and_repo_plan.md
