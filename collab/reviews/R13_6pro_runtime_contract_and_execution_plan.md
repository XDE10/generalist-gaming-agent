# R13 · 生产语义消费、动作表达与长局执行审计

**建议先完成共享语义状态、必要动作适配和长期策略生命周期，再评估新的模型或学习模块。**当前仓库已经有异步编译、输入账本、技能、Shield 和 v3 adapter；主要工作是让这些能力通过同一条实际执行路径发挥作用。

- 日期：2026-12-03。
- 固定基线：[`ef65166d8128f99c833e6a3d76f9d02c72cbfb21`](https://github.com/XDE10/generalist-gaming-agent/commit/ef65166d8128f99c833e6a3d76f9d02c72cbfb21)，Wave 13.6。
- 本文仅使用该仓库自身源码及公开研究资料。以下是静态数据流审计和拟议验证方案，不是修复后的游戏成绩报告。
- 交付范围：新增独立评审文档；实施任务交由后续代码变更完成。未修改 `src/` 或 `data/`。

## 1. 离线角色评估与在线动作状态不是同一个契约

离线 `ggc_blackwell_bench.py` 的 v3 路径使用 `build_cpg_v3_messages` 并评估 `{policy, roles}`；当前在线 backend 默认 `GGC_VLM_POLICY_V2=1`，prompt 只允许六个顶层字段，artifact 只有 spec/stamp，验证器拒绝附加 roles。

证据：[bench:1518–1545](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/scripts/ggc_blackwell_bench.py#L1518-L1545)、[默认开关](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/compiler.py#L1500-L1503)、[prompt](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/compiler.py#L90-L106)、[artifact](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/compiler.py#L150-L160)、[验证器](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/compiler.py#L239-L261)。

在线 `_step_cpg_policy` 的 hero 来自 `state.hero_id`，缺失时位置使用零向量；hazard 来自原生轨迹/TTC，reward 来自 `view.targets` 的 pickup，然后组成 `PolicyWorldState`。这里没有 VLM 角色标签的消费路径。[controller.py:1415–1505](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/controller.py#L1415-L1505)

v3 adapter 会把 roles 存进 artifact，但 mount 只安装 graph，step 只替换验证过的 controls；图内角色逻辑使用经验归因信念，而非 artifact roles。[adapter:195–297](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/cpg_v3_adapter.py#L195-L297)、[graph:518–534](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/cpg_v3_graph.py#L518-L534)

因此不能把离线 role F1 增加直接解释为线上 hero、hazard 或 reward 状态已经改善。模型仍可能通过 model class、规则和权重影响行为；问题是角色标签这条独立路径尚未闭合。

### 建议的最小改动

复用已有 v3 prompt/envelope，在 FrameView/controller 状态组装附近增加共享角色到实体绑定：mark ID 必须对应当时生产候选，并关联当前仍有效的 track，携带 episode、scene、source frame、有效期与置信度。先让 PolicyExecutor、技能与 Shield 消费同一结果，再逐步启用图运行时。

VLM 标签是语义候选，不等于已执行动作验证出的控制关系。模型预测、观测事实与输入见证应保持不同来源。

### 验收

在角色决定目标的受控场景中，固定 policy、tracks、controls 和随机状态；交换角色须按预先定义的语义关系改变目标及实际输入。无关角色变化不得扰动无关行为；跨代、过期和不存在实体不能影响动作。随后再做同资产、同预算的真实回合比较。

当前 `replay_ablation.py:47–72` 只修改外部 bindings、保留同一个 PolicySpec，不能在没有消费者时当作有效在线角色消融；`run_v12_ablation_report.py:27` 仍是 rule/compiler 两臂。[置换实现](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/replay_ablation.py#L47-L72)、[报告脚本](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/scripts/run_v12_ablation_report.py#L27)

## 2. Hero discovery 的输出需要贯穿消费者

启用 active discovery 时，extractor 将发现的 actor 放入局部 hero，用于部分动作校准；它未加入 `out.targets`。调用 `_target_evidence` 时仍传 native hero，后半段在 native hero 为空时返回，阻断 movement/grid/platform/drive 证据。该函数前半段 aim/drag 证据仍可能生成，不能概括成整个 extractor 无作用。

证据：[局部 actor](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/evidence_extractor.py#L592-L593)、[调用](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/evidence_extractor.py#L691)、[返回点](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/evidence_extractor.py#L1160-L1171)。

FrameView 在 extractor 运行前取 hero，合并 online targets 后没有重新计算，因此 hero_locked/hero 坐标仍依赖原生目标。[frame_view.py:212–253](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/frame_view.py#L212-L253) discovery 默认关闭，其 active/shadow 条件见 [evidence_extractor.py:402–406](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/evidence_extractor.py#L402-L406)。

修复应保证 discovered actor 有可验证 handle、同代 targets 和一致生命周期，再重算相应 facts/metrics。仅增加发现计数、训练标签或把局部变量传入更多函数，都不足以证明生产已获得可用 hero。

## 3. 当前 v2 的鼠标射击与组合动作存在表达边界

`fire_primary` 只读取键盘 primary_action/action_btn，要求存在 threats，且最近目标位于屏幕正 X 轴 ±0.6 rad 内才发一帧按键；不会计算鼠标指向或左键持续开火，失败后退回 constant velocity。[policy_engine.py:462–479](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/policy_engine.py#L462-L479)、[773–775](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/policy_engine.py#L773-L775)

其他路径已有相关能力：DSL `aim_and_fire` 根据目标 handle、能力、预测与 lease 生成坐标和左键输入；v3 有 pointer aim、蓄力与拖动。[skills.py:468–538](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/skills.py#L468-L538)、[behaviors_v3.py:171–230](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/behaviors_v3.py#L171-L230) 不能把这一 v2 分支的限制写成“整个 Agent 不会射击”。

应把高层意图薄适配到已有 pointer primitive，并验证通用组合输入：移动+瞄准+按住按钮、悬停+键盘动作、按下/释放边沿、动画完成后输入、拖动中的按钮保持。

正式 sequence 的每一步是完整键盘/鼠标状态，非 skip 回复会替换剩余程序；已有 pointer primitive 带中性释放。因此分开派发两个工具，不等于两种控制同时有效。组合应形成一个合法输入程序，共用协议、lease、Shield 和 receipt。[协议事实](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/docs/PROTOCOL_FACTS.md#L23-L32)、[bounded sequence](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/skills.py#L508-L538)

## 4. Orchestrator 阶段与有限 TTL 需要共同验证

Orchestrator 默认关闭，仅在 compiler 模式显式启用时生效。[chimera_agent.py:123–125](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/chimera_agent.py#L123-L125)

开启后，Agent 的启动调用没有传 candidate_arms，默认是空元组。scheduler 的同次 tick 可以连续转换阶段，在满足 discovery 时间门后进入 policy search，又因不足两 arms 进入 exploit。Orchestrator 的保护只在调用入口已是 policy search 时执行，不能拦住同次穿越。

证据：[启动](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/chimera_agent.py#L232-L234)、[默认与保护](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/competition_orchestrator.py#L93-L138)、[连续阶段转换](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/meta_scheduler.py#L619-L656)。

Exploit 禁止新编译，Agent 实际通过临时归零 router consultation limit 落实禁令；与此同时 artifact 有有限 TTL，到期会清空，并可能回退到 heuristic。缓存重挂和同游戏重启会影响覆盖，不能笼统宣称后半局绝无 VLM 来源策略。

证据：[禁令消费](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/chimera_agent.py#L514-L528)、[artifact TTL](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/compiler.py#L155-L160)、[到期](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/controller.py#L792-L793)、[缓存重挂](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/controller.py#L1194-L1199)、[fallback](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/controller.py#L1506-L1523)。

建议将“固定当前最佳策略”与“允许必要证据刷新”分开。Exploit 仍应有成本上限的到期续验、机制变化、伤害或停滞刷新。长期机制计划、短期实体状态和控制见证不能用同一个 TTL 粗暴处理。

验收覆盖完整 600 秒，空/两 arms、重启/不重启、cache hit/miss；记录阶段、有效策略覆盖、artifact 来源、禁止编译原因及实际成本。

## 5. 预算、执行时有效期与模型后端

### 5.1 GPU 预算必须按真实计量解释

Chimera 默认 GPU 预算为 6 秒、调用上限 16；router 预留 25%，普通阈值 4.5 秒，应急 6 秒。submission 构造时没有覆盖这个预算。[Chimera](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/chimera_agent.py#L100-L108)、[传递](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/chimera_agent.py#L188-L195)、[router](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/router.py#L23-L43)、[submission](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/submission/agent.py#L24-L40)

计费来自 CUDA Event 包围 model.generate 的时段，不是完整编译 wall time；worker 也累计完成但后续丢弃的生成。router 检查已花成本，不能据此保证下一次请求不会越界。[计时](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/compiler.py#L1545-L1557)、[累计](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/compiler.py#L543-L549)、[预算门](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/router.py#L139-L148)

实机报告需记录 offered/completed/mounted/expired、gpu_s、budget rejection 与策略有效覆盖，再决定预算或加速方案。

### 5.2 证据至少应覆盖实际按下时刻

v2 的 `_verified_controls` 在当前观测帧过滤；Shield 的方向抽取不复验未来有效期。v3 已有 through_frame=dispatch_frame 以及延迟 pulse press-frame 检查。[v2](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/controller.py#L159-L169)、[Shield](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/safety_shield.py#L285-L293)、[v3](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/cpg_v3_adapter.py#L290-L310)

应复用共享过滤契约，验证“当前有效、到实际执行时过期”的用例，并覆盖真正官方输入编译器和网关。program_lease 主要校验协议和输入日程，不自动替代语义证据的有效期检查。[skills.py:62–102](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/skills.py#L62-L102)

### 5.3 新模型和快速版需要真实后端适配

当前 VLMCompilerBackend 的 family 白名单为 auto/qwen3_5/qwen3_vl/gemma4，默认走 Transformers generate。subprocess 默认本地模型 factory 仍创建这个 backend。独立 vLLM factory 读 payload.inputs，而当前 adapter 发 payload.request，不能把引擎环境变量视作已经接好生产路径。

证据：[family](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/compiler.py#L1464-L1474)、[generate](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/compiler.py#L1533-L1557)、[subprocess](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/compiler.py#L288-L365)、[独立 vLLM](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/vlm_server.py#L89-L128)。

升级必须共同验证 processor/template、图像 token、输出契约、修复/停止、预算记账、离线加载和最终 ZIP。AsyncCompilerWorker 已有一个运行请求和一个可替换等待请求，无需再造同类队列。[compiler.py:370–446](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/compiler.py#L370-L446)

## 6. 评测应从格式检查推进到实际执行结果

仓库默认合成语料在绘制对象时直接生成框、速度、hint 与真值，角色配色固定；生产候选则来自图像差分/连通域，FrameView 还有轨迹与数量筛选。不能把生成器 oracle 框上的角色分类，当成生产目标召回与跟踪质量。

证据：[合成生成器](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/scripts/build_cpg_eval_corpus.py#L34-L78)、[SoM 生成](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/scripts/build_cpg_eval_corpus.py#L134-L166)、[生产候选](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/neural_virtual_mod.py#L297-L327)、[FrameView 筛选](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/frame_view.py#L343-L362)。

保留合成语料做 schema/修复 smoke；新增真实截图与实际候选、编号/配色置换、缺失/错误框、遮挡、相机移动及时间对齐诊断。候选召回和角色真值只能在有标注的离线集计算，隐藏游戏线上报告可观测置信度、轨迹和动作证据。

正式入口默认 Rule，加载失败可能降级，step 异常后也可能保持安全停止。因此完成运行不等于预期 VLM 参与了游戏。记录 effective_mode、submission_status、step faults、动作来源，并区分合法策略 skip 与异常 skip。[submission/agent.py:24–82](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/submission/agent.py#L24-L82)

## 7. 后续学习只解决已证明存在的空间

在合法离线训练环境中，先比较：

| 组 | 状态 | 动作 | 诊断 |
|---|---|---|---|
| A | 当前截图感知 | 当前执行器 | 基线 |
| B | 可见状态 oracle，投影同一契约 | 与 A 相同 | 感知/绑定空间 |
| C | 与 B 相同 | 教师选择现有技能 | 策略/时序选择空间 |
| D | 与 B 相同 | 必要的合法组合输入 | 动作表达空间 |

oracle 组只作离线诊断，不得伪造回执或 verified evidence。若 B 不改变动作，先修消费者；若 B 强于 A，先学状态估计；若 C 强于 B，再考虑技能排序；若只有 D 有效，先补动作。教师自己不能通过相同执行链获得收益时，不扩大训练。

先一个教师、小样本闭环，补学生实际失误与恢复状态，再验证不同实现家族。训练前冻结训练/开发/确认用途；反复用于调参的游戏不能继续称独立留出。动作被接受、技能完成、短期加分与最终 bestScore 应分别记录，不能把单一代理指标当通用价值。

ActionLedger 的 pre/post-input、MacroRuntime、ProgressLedger 和 GameMemory 已有重要基础，应复用。尤其图像暴露与当前 held 的时间语义不同，训练不能把本帧 held 直接贴到本帧图像。[action_ledger.py:209–221](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/action_ledger.py#L209-L221)、[macro.py](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/macro.py)、[progress.py](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/progress.py)、[memory.py](https://github.com/XDE10/generalist-gaming-agent/blob/ef65166d8128f99c833e6a3d76f9d02c72cbfb21/src/game_compiler/memory.py)

公开方法依据：[Learning by Cheating](https://proceedings.mlr.press/v100/chen20a.html)、[DAgger](https://proceedings.mlr.press/v15/ross11a.html)、[Procgen](https://openai.com/index/procgen-benchmark/)。它们支持教师/分布偏移/泛化设计，不保证在 GGA 提分。[OPINE-World v4](https://arxiv.org/html/2607.01531v4) 的假设与反例思路可用于机制辨识，但其确定性离散设置不能直接迁移成实时游戏完整世界模型。

## 8. 实施顺序

| 任务 | 主要位置 | 完成条件 |
|---|---|---|
| A：有效入口与实验身份 | submission、runner、打包 | 正式 ZIP 同一入口，模式正确，无静默故障，真实 receipt 与结果可追溯 |
| B：共享语义与 actor | compiler、adapter、frame_view、extractor、controller | 角色按预定语义影响目标/动作，失效绑定无影响，所有消费者一致 |
| C：动作适配与组合 | policy_engine、skills、dispatch | 必要键鼠组合通过协议、lease、Shield 与真实效果验证 |
| D：长期覆盖与有效期 | scheduler、orchestrator、router、evidence | 完整长局的阶段、预算、刷新和执行时证据一致 |
| E：生产输入评测 | corpus、bench、capture | 格式 smoke 与真实截图/执行结果分开，确认家族提前冻结 |
| F：教师与 oracle 分解 | 离线环境/采集适配 | reset、时钟、输入、奖励可靠，证明值得学习的差距 |
| G：有针对性的学习 | 小状态估计或技能排序 | 使用正式截图输入缩小差距，在独立实现家族提高实际结果 |
| H：模型/推理升级 | backend、processor、template、打包 | 同一生产路径下真实分数与控制延迟证明值得替换 |

A/E 可并行准备；B/C/D 的增量分别保存。F 决定 G 是否值得做，H 在实际瓶颈被测清后推进。

每项能力都用“提出→校验→派发→匹配回执→可见效果”验收。真实成绩按完整回合、冻结资产和预算比较；不同游戏 raw 不能直接平均，统计单位是游戏/实现家族，而非帧数。

## 9. 旧问题不重复当成最新 blocker

当前代码已经处理匿名首包边界、UI 恢复交接、降级 shared Shield、emergency release、旧 v3 artifact 覆盖及规则 skip fallthrough。相关位置分别为 `action_ledger.py:235–249`、`controller.py:1112–1141`、`chimera_agent.py:706–719`、`chimera_agent.py:576–593`、`cpg_v3_adapter.py:245–255`、`policy_engine.py:804–834`。

本轮建议基于当前调用链的剩余缺口。不得从旧报告失败或已有类/模块名称，推断最新生产仍失败或能力已接通。
