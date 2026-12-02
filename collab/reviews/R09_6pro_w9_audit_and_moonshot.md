# R09 — Wave 8–9 红队审计与 GARC 冠军架构跃迁方案

- **源码审计基线**：`main` @ `0fe0e9899c33db323ebd4fa85a07b637288b6dec`（2026-12-02 UTC）。该提交之后 main 前进至 `390f2585a77c86b939a47f27fc8338fe46b373d8`；该增量仅新增/链接 OPUS55 蓝图与更新 T08，未改动本报告引用的运行时代码。已另行读取该新蓝图并在 A12 交叉审查。PR 以最新 `390f2585...` 为 base。
- **前序 PR #6**：已合并，merge commit `2da578b135ad9c28fde4df282d93eda6dde11955`；本报告审计的是其后当前 main，不把 PR 分支提交当成当前基线。
- **范围**：仅新增本评审文档；不修改 `src/`、`data/`、游戏资产或提交包。
- **审计性质**：源码静态审计 + 对仓库内运行器/任务书/运行手册的证据交叉核验；本轮未运行 Colab、Blackwell 实机或 210 池，未声称复现 4→15 实验。

## 0. 冷启动阅读记录与结论等级

### 0.1 协议与任务书

按要求先读：
- `collab/PROTOCOL.md`（完整）：§0 要求 SHA、源码行号、未实测假设明确标注；§2 要求独立 PR 和网页回复 ≤15 行。
- `docs/PROTOCOL_FACTS.md`（完整）：20 FPS、4 帧/200ms 决策网格、约 120–130ms 本地预算、50ms sequence、12,000 帧/局、单 Agent 跨 32 局、单卡 96GB、断网、总墙钟 ≤9h。
- `collab/outbox/T08_w9_audit_and_championship_moonshot.md`（完整）：Tier 0–2、Wave 8/9 数据、Part A/B 和 210 游戏池要求。
- `collab/reviews/R08_6pro_w6_audit_and_scoring_leap.md`（完整，分段读取）：核对旧版 Phase-2 接线缺口与 Wave 7/8 修复声明。
- `docs/KAGGLE_BLACKWELL_RUNBOOK.md`（前 220 行及提交包/语料核对章节）：核验当前提交包、模型加载状态和语料覆盖声明。
- `docs/OPUS55_WAVE9_CHAMPIONSHIP_BLUEPRINT.md`（818 行，完整分段读取，来自 main@390f258）：A12 对其核心设计与风险进行交叉审查。
- `game_factory/README.md`（完整）与 `game_factory/catalog_audit.json`（统计/头部核验）：核验 PR #6 的资源类型、获取状态及边界。

### 0.2 Tier 1 源码（完整读取）

| 文件 | 实际读取 | SHA / 关键入口 |
|---|---|---|
| `src/chimera_agent.py` | 1–579 | 主循环、fallback、OCR、生命周期、编译器调用 |
| `src/game_compiler/controller.py` | 1–532 | _PlanInbox、D1–D9 计数、宏、CPG、program_lease |
| `src/game_compiler/policy_engine.py` | 1–878 | CPG 校验、六执行器、模型分类、策略规则 |
| `src/game_compiler/identify.py` | 1–271 | 在线 60 秒因果辨识器 |
| `src/game_compiler/memory.py` | 1–200 | GameMemory / RunMemory / BestScoreRunManager |
| `src/neural_virtual_mod.py` | 1–880 | 10Hz tracking、20Hz light path、TTC、静态提议、scene hash |

### 0.3 Tier 2 交叉核验

完整读取：`src/game_compiler/frame_view.py`（1–601）、`src/game_compiler/evidence_extractor.py`（1–912）、`src/game_forge/lockstep_adapter.py`（1–693）、`src/game_forge/runner.py`（1–958）、`src/game_compiler/macro.py`（1–305）、`src/game_compiler/evidence.py`（1–58）、`src/game_compiler/contracts.py`（1–90）、`submission/agent.py`（1–138）、`scripts/build_submission_bundle.py`（1–464）、`scripts/ggc_blackwell_bench.py`（1–1207）。另对 `src/game_compiler/skills.py`、`progress.py`、`compiler.py` 读取了与证据生成、计划选择、策略执行和记分相关的完整/重点区段；未把未读取的其余区段当作已验证事实。

**证据标签**：
- **[源码确认]**：可由当前 main 的代码路径直接证明。
- **[实验观察]**：T08/仓库运行记录给出的数值；本轮未独立复跑。
- **[待实测假设]**：由源码推导的因果解释，必须按本文实验验证，不能冒充已证实的唯一根因。

---

# Part A — Wave 8–9 / PR #6 代码级红队审计

## A1. P0：CPG 把三值事实当布尔值，模型分类与安全判断失真

**[源码确认，最高优先级]** `TriState` 在 `src/game_compiler/contracts.py:15–18` 是 `str, Enum`，值为 `"TRUE"`、`"FALSE"`、`"UNKNOWN"`。Python 中这些 Enum 成员及非空字符串均为 truthy。FrameView 的事实在 `src/game_compiler/controller.py:420–425` 被显式 wire 化为 `v.value`，因此 CPG 收到的是字符串，不是 bool/TriState。

随后 `src/game_compiler/policy_engine.py:804–818` 的 `_infer_model_class` 使用：
- `if world.facts.get("animation_active")` 判断 turn-based；
- `if world.facts.get("on_ground") is not None` 判断 kinematic。

只要 `animation_active` 存在（FrameView 总会提供，未知值也是字符串），`"FALSE"` 和 `"UNKNOWN"` 也为真，模型分类就会错误进入 `turn_based`。同类风险存在于 `exec_kinematic` 的 `bool(world.facts.get("on_ground", True))`，以及 `exec_constant_velocity` 的 hazard 分支。与此同时 `compile_heuristic_policy` 对 `hazard_imminent` 的 truthiness 检查会把字符串 FALSE/UNKNOWN 当成真条件候选；规则匹配阶段又可能因字符串与 bool 不相等而不命中，形成“编译阶段判断与执行阶段判断不一致”。

**行为后果链**：
1. controller 把 TriState 全部变成字符串（controller:420–425）；
2. _infer_model_class 错误把常见场景分类为 turn_based（policy_engine:804–818）；
3. `exec_turn_based` 在 `policy_engine.py:630–675` 对 `samples == 0` 的目标执行“试一次 click”；
4. controller 在 `controller.py:359–385` 每帧把所有 StaticProposal 和前 8 个 FrameView targets 重新包装成 `samples: 0`，并且对所有普通 targets 直接赋 `clickable: True`；
5. 执行器因此可能把 Hero、动态实体、危险候选或非交互区域当作待试点，而不是将它们视为观测证据。

**修复要求（P0）**：CPG 内部不允许使用 Python truthiness 表示三值事实。建立唯一 `fact_is(world, name, TriState.TRUE)` / `fact_is_false` 访问器；在 PolicyWorldState 边界保留 TriState 或转成严格 bool/None，禁止字符串布尔。对 `animation_active`、`on_ground`、`hazard_imminent`、`phase_window_ready` 做 TRUE/FALSE/UNKNOWN 三值单测，并验证三种值不会落入同一分支。

## A2. P0/P1：CPG 没有真正的危险否决权，TTC 与 threat 列表断开

**[源码确认]**
- `NeuralVirtualMod._compute_hero_and_ttc`（`src/neural_virtual_mod.py:470–514`）对 Hero 周围所有满足相对速度/碰撞几何的 track 产生 TTC alerts，不要求对方已被认定为 hazard。
- 但 controller 的 `_step_cpg_policy`（`src/game_compiler/controller.py:342–355`）只把 `is_hazard_candidate` 实体放进 `threats_list`；其余实体全部作为 rewards，权重固定为 0.6。TTC alert 仅转成 `min_ttc_frames`（controller:400–403），没有把 alert eid 对应 track 合并回 threats，也没有在最终 action dispatch 前设置强制 dodge/skip 否决。
- `exec_turn_based`、`exec_incremental`、`exec_grid` 不共享统一的 collision veto；`exec_turn_based` 直接点击目标。
- `frame_view.py:211–235` 的 `hazard_imminent` 是从 TTC alerts 推导；UNKNOWN 会在缺少 Hero/稳定场景时出现。它不是一个覆盖所有策略分支的动作门禁。
- `policy_engine.py:333–360` 的 `_min_ttc_for_action` 混用像素距离与帧数：best 初始化为 horizon（帧），却先用距离与 best 比较；随后用距离除相对速度覆盖 best；中间还有无效的 `if dist < best * 10: pass`。它不是一个正确的最小碰撞时间/最小安全距离目标函数。

**[待实测假设]** 以上接线足以解释“CPG 提议数很多但存活反而变差”的一类回撤：某些状态下策略没有获得完整 hazard 集，或在 UNKNOWN/假 FALSE 下继续执行目标点击/移动；TTC 权重并不等于硬安全约束。它是 4→15 的高可信代码级根因候选，但在缺少逐帧 action/track/restart trace 时，不应宣称是唯一原因。

**修复要求（P0）**：把所有策略动作先送入一个共享的 `SafetyShield`：预测 0.1–1.0s 轨迹、考虑 Hero 半径/不确定性、碰撞概率和输入延迟；UNKNOWN 时只允许低风险短脉冲或 observe；若预测碰撞则在最终动作前强制 veto。TTC 使用统一单位（秒），从相对位置/速度解析解计算最近接近时间与距离，不再混用像素与帧。

## A3. P1：静态提议接线“存在”，但目标语义和样本状态不成立

**[源码确认]** `StaticProposal` 并非完全断链：`neural_virtual_mod.py:209–245` 生成矩形/显著物提议，`neural_virtual_mod.py:690` 更新列表，`controller.py:359–385` 消费它们。真正问题是消费语义：
- `StaticProposal.kind_hint` 仅区分 `ui_rect` 与 `salient_object`；controller 将 `ui_rect` 设 clickable，但没有 OCR/hover/鼠标命中/点击效果等交互证据。
- `view.targets[:8]` 无论 kind 都标成 clickable，Hero/hazard/entity 也可能被转成可点击目标。
- 每次构造都写入 `samples: 0`、`delta_score: 0.0`（controller:368–383），没有把跨帧样本、失败点击、分数变化或目标寿命写回目标池。
- `exec_incremental`（policy_engine:492–529）每次挑最低 samples 的目标；`exec_turn_based`（630–675）优先试 samples 为 0 的目标。因此“样本数 0”并非尚未尝试的真实状态，而是每次重建出来的默认值。

**修复要求（P1）**：StaticProposal 只进入 observation/候选池，绝不默认可点击。目标要有稳定 scene-local ID、kind、来源、confidence、TTL、交互证据、试验计数、效果/伤害/得分 delta。只有 OCR button、经验证的 affordance 或已被点击效果确认的目标才允许主动点击。对显著物的点击必须先以 shadow/单次试验验证，且设置失败冷却。

## A4. P1：Grid BFS 名不副实，策略没有可用的邻接图

**[源码确认]** `policy_engine.py:540–590` 的 `exec_grid`：
- `if nxt in visited or nxt in seen: continue` 后，下一句 `if nxt not in visited` 对刚刚通过条件的 nxt 恒成立；
- 因而立即覆盖 `best_dir` 并 break，永远到不了 `seen.add(nxt)` / `queue.append(...)`；
- 这不是 BFS，只能拿到首个未访问邻居。
- controller 构造 PolicyWorldState 时将 `grid_valid_dirs={}` 固定为空（controller:416–425），所以当前接线根本没有提供网格邻接图；即便修复 BFS，也没有可搜索的地图。

**修复要求（P1）**：Grid evidence 必须提供稳定 cell id、合法邻接、障碍、奖励/风险与动作成本；把 BFS/A*/D* Lite 的纯图搜索与感知分离。先在可控合成图上验证 BFS 最短路径、visited/seen 和死胡同，再上真实游戏。

## A5. P1：CPG policy lease 与场景重置边界不足

- `PolicyExecutor.reset_scene`（policy_engine:770–775）只在 scene_hash 改变时清 `turn_trials`，不清 `visited_hashes`、`ui_failed`；scene_hash 来自 8×8 平均 hash（neural_virtual_mod.py:199–207），对动画轻微变化可能频繁变化，对不同但相似场景也可能碰撞。
- `exec_grid` 的 visited hashes 以 64-bit scene hash 代替 cell/board state；不等价于“访问过的地图节点”。
- CPG active policy 只在 game epoch、TTL 或特定 model class 条件下重编译（controller:427–434），scene hash 不触发模型/目标池重建；策略可以跨场景沿用错误模型。
- `program_lease`（skills.py:61–108）做了很好的输入/序列末尾释放校验，但 controller 对 lease 的拒绝只增加计数并返回，不会把失败原因升级为可观察的重编译/安全降级策略。T08 的 `cpg_lease_rejected` 不能简单归因于协议超时；需要按 `None` 来源分桶（未知 held state、schedule prefix、替换、超出 lease、输入基线不安全）。

## A6. P1：在线辨识器与 BestScore 元策略没有进入主循环

**[源码确认]**
- `chimera_agent.py:118–119` 实例化 `BestScoreRunManager` 和 `OnlineCausalIdentifier`；`chimera_agent.py:185` 在 reset 时重新创建 identifier。
- 对完整 `chimera_agent.py` 的调用点检索确认：`self.identifier.observe`、`next_probe_action`、`apply_four_frame_probe`、`finalize_grid_evidence`、`classify_model_class`、`self.run_manager.should_active_restart`、`record_best_run` 均未在 Agent.step 生命周期中调用。
- `identify.py:95–170` 有观察/分类，`173–238` 有四帧因果探针，`240–271` 有探针调度，但没有消费路径。
- `memory.py:169–200` 有 active restart / terminal retry 决策，但 Chimera 未接线。
- `game_memory.on_restart` 在 `chimera_agent.py:386` 和终端 OCR 路径约 425 行调用；跨新游戏清空路径也存在。但记忆被写入不等于被策略消费：FrameView 的在线证据来自独立 `OnlineEvidenceExtractor`，不是 GameMemory 的 verified_controls。

**修复要求（P1）**：只保留一个权威在线控制辨识源，明确 ActionLedger receipt → probe exposure → observed effect → verified control → FrameView evidence 的数据契约。GameMemory 保存“跨 run 可复用的先验”，每个新 run 重新验证；每款新游戏必须完整清空 game-scoped 状态。BestScoreManager 必须从 HUD score、terminal score、death/restart 证据获得数据，而非从当前分数猜测。

## A7. 4→15 gameovers：测量含义、根因排序与验证

### 先澄清计数器

**[源码确认]** `src/game_forge/lockstep_adapter.py:387–398` 的 TruthRecorder 遍历每帧 pre/post 真值 phase；只有从非 `gameover` 进入 `gameover` 时才加 1。它不是 Agent OCR 检测次数，也不是累计死亡帧数。Runner 在 `src/game_forge/runner.py:763–777` 对有效 episodes 求和。因此 Rule 4 → Compiler 15 表示这些 episode 中真实页面 phase 多出 11 次“进入 gameover”的转移（按该测试页面的 benchmark truth 定义）。

### 根因排序

1. **最高可信：三值事实 truthiness 错误 + CPG 错误分类/执行器分派**（A1）。它是当前可证明的确定性逻辑错误。
2. **高可信：TTC 仅作为弱权重，未成为共享动作否决；threats 仅纳入 hazard_candidate，TTC alert 却由所有 track 计算**（A2）。在误分类或无完整 threat 集时，策略仍可能发出危险动作。
3. **高可信：静态 proposal / 普通 target 默认 clickable 且 samples 每帧归零**（A3）。turn_based 错误分派时，能把玩家、动态对象和视觉矩形当作要点的目标。
4. **中可信：scene hash 变化重置 turn_trials，CPG 目标状态没有持久化**（A5），使同类点击可能被反复试验。
5. **不能由 aggregate 确认：macro abort / lease rejected 是否直接导致死亡**。宏 abort 是撤销一个短计划，不等价于死亡；必须用逐帧 action 与 phase 对齐分析。

### 需要补采的诊断证据

对每次 gameover 前后各 2 秒记录：frame、truth phase、Agent action/tool/params、mode_class、TriState 原值与 wire 值、hero id、所有 TTC alerts、threats 数组、static target IDs/kind/clickable/samples、scene hash、CPG rule id/reason、program lease 返回值/拒绝原因、receipt、macro abort reason、score delta。按 seed 配对 Rule/Compiler，且对照“关闭 CPG / 仅修 truthiness / 加 SafetyShield / 关闭静态点击”四个消融。没有这些日志，不能宣称 15 次死亡全部由单一 bug 造成。

## A8. macro_aborts=14、macro_completions=0、lease_rejected、no_actionable_evidence

这些指标属于不同阶段，不能混为一谈：

- **macro_aborts**：MacroRuntime 在 receipt 错误/被 drop、场景 epoch 变化、abort 条件、invariant 不是 TRUE、TTL 到期、receipt 超时、目标失效、skill abstain 或 lease/prefix 校验失败时调用 invalidate（`macro.py:85–105, 145–223, 246–280`）。因此 14 abort 代表计划没有走完，不表示 14 次 crash。
- **macro_completions=0**：计划的 effect postcondition 没有在独立证据里成立，或在等证据前已被 abort。当前 action effect 依赖 ActionLedger 精确 receipt 和 EvidenceExtractor 的可观测位移/点击局部变化；当摄像机滚动、Hero lock 不稳定、静态目标不具交互性、OCR 采样稀疏时，效果很容易是 UNKNOWN/未观测。
- **no_actionable_evidence**：controller:304–313 只有本地 heuristic backend 在 `compile_action` 返回 None 时计数。compiler:430–540 的选择器要求 gameplay、能力、fresh target、verified controls、hazard FALSE 等条件；缺任一项就只返回 observe/no plan。该计数说明证据链/目标链不足，不是“模型不聪明”。
- **cpg_lease_rejected**：controller:435 之后调用 `program_lease`；`skills.py:61–108` 对 held keys/buttons/program 必须全部已知、schedule 后最终状态必须释放、prefix 与 effect grid 一致做保守校验。未知状态或前缀冲突就返回 None。当前 controller 未充分暴露每个拒绝原因，aggregate 指标不足以判定哪一类占主导。

**结论**：Wave 9 有闭环执行器，但“可提议”不等于“可执行”，“执行被接受”不等于“效果被证实”，“效果被证实”不等于“得分增加”。需要把 D1–D9 分成逐层 funnel，报告每层输入数、通过数、拒绝原因、延迟、score delta、harm delta。

## A9. 32 局状态隔离、实时性与提交包

### 状态隔离

正面：
- `chimera_agent.py:166–190` 的 _reset_episode 重置 NeuralVirtualMod、ActionLedger、OCR、HUD、identifier、compiler，并调用 `game_memory.on_new_game`。
- `memory.py:85–106` 明确区分 on_new_game 全清与 on_restart 仅重置 RunMemory；这是正确的分层方向。
- `controller.py:74–116` reset_episode 重置 worker epoch、builder、progress、bandit、router、macro、inbox、policy 和 executor。

风险/需测试：
- GameMemory 的 verified controls 当前未接入策略，因此“跨重开保留”只有数据结构意义。
- PolicyExecutor 的 visited_hashes/ui_failed 不是每次 reset_scene 都清，需确认 reset_episode 调用 reset() 是否覆盖所有集合（当前 controller 会调用 reset）。
- 32 局必须验证同一 Agent 的 memory epoch、skill cards、OCR generation、ActionLedger epoch、async worker epoch 均单调/隔离；单元测试不足以替代 32 局顺序真锁步。
- `step()` 的外层 OCR/NeuralVirtualMod 仍会占 P0 CPU；异步 OCR 和 compiler worker 不可阻塞主线程。协议硬门槛是 <130ms，本轮未测真实 Blackwell 或 Kaggle wall latency。

### 提交包判断

`docs/KAGGLE_BLACKWELL_RUNBOOK.md` 当前记录的 `submission.zip`：
- 文件 SHA-256：`e06fab0bf0d54b1b826faca2814b09b8f99be90fdcce6a16e4037f74b878f09c`；
- 20 个 runtime files，manifest 通过，API 1.3 loader / 断网 socket 审计通过；
- 但 manifest 明确 `mode=rule`、`_compiler is None`、`weights_loaded=false`、`vlm_dependencies_ready=false`。这不是 Wave 9 CPG/VLM 的上线包，而是 Rule-only loader-safe fallback。
- Runbook 同时指出 build 脚本的 RUNTIME_FILES 与发布 ZIP 不一致：脚本列入 `evidence_extractor.py`，已发布 ZIP/manifest 不含它；重打包会改变 SHA。

**建议**：它可作为“官方 loader / offline smoke 的保底基线”，但不能标记为已验证的冠军提交。正式提交前冻结 ZIP、manifest、source commit 三者的可追溯关系；若使用 Rule-only 包，先跑公开 4 款各 10 分钟、32 局单 Agent 顺序 smoke、130ms P95/P99 与断网审计；若启用 compiler/VLM，必须生成另一份明确标记的包并完成模型加载、显存峰值、端到端延迟和 32 局测试。绝不把尚未验证的 VLM 编译器当作当前 zip 已启用能力。

## A10. PR #6 与 210 游戏池：当前仓库可证实什么

**[源码/PR 元数据确认]** PR #6 已合并，改动 30 个文件、+6,322 行。它的 README/PR 描述明确：
- 273 条是**资源记录**：218 个单款游戏记录、7 个系列、1 个 mod、47 个研究/评测资源；不是 273 个已取得且可玩的独立游戏。
- 获取状态：267 metadata-only、5 个 source_repo_verified（未导入）、1 个 source_files_imported（PULSE）。
- 新增 5 个本地浏览器项目：PULSE + S31 Tidegrid + S32 Foundry Loop + S33 Slipstream Mile + S34 Circuit Loom；其中后四款为原创机制练习。
- PR 自己明确官方 GGA API 1.3 lockstep 与十分钟多 seed 回归仍未验证；CI 的浏览器 smoke 不能证明 Kaggle 分数增益。

**[未核实]** T08 所说的 Google Drive `mydrive:gga_game_pool/` 210 款云端游戏池并非本轮可从当前仓库读取的受版本控制文件；仓库中没有可审计的 210 个游戏清单、内容哈希、许可证、来源、可运行入口或 Colab mount manifest。因此本文不把“210 款”当作已验证数据集，也不假设其 210 项互相独立。上云池必须提供 manifest + 每个资源的 SHA256 + license/source + playable status + mechanism family + deterministic seed + offline network audit，才可进入评测。

## A11. 210 游戏池防过拟合评测设计

在拿到真实 210 manifest 后按**游戏实现家族**而不是按单个 URL 随机拆分，避免同一源仓、同一 js13k 作品、同一模板 fork 或机制复刻同时落入 Dev 与 Holdout：

| Split | 建议规模 | 用途 | 使用规则 |
|---|---:|---|---|
| Dev / Diagnostic | 84 (40%) | 每周调试与消融 | 可反复查看轨迹；不得据此写游戏名/固定坐标规则 |
| Holdout / Zero-shot | 84 (40%) | 估计泛化 | 由独立脚本保管；每个版本只跑一次主评估；工程人员不看逐局像素/分数直到冻结 |
| Stress / Crash | 42 (20%) | 极端延迟、内存、菜单、输入边界、低对比、滚屏、粒子、极长状态 | 只用于 kill criteria，不与主分数混合 |
| Public practice | 4 | 协议/接口回归 | 永不作为模型选择的唯一依据 |

拆分约束：
1. 先归并 canonical_game_id、upstream repo、license、fork lineage、资产 hash、模板 hash、玩法机制 family；以 group split 保证同组不跨桶。
2. 机制分层至少包括：continuous evade/shoot、pointer aim/drag、grid/turn-based、platform/rhythm、racing/camera-follow、incremental/economy、card/UI-stack、maze/puzzle/delayed reward、low-HUD、multi-modal menu。
3. 每款至少 3 seeds × 2 viewport × 2 restart state；holdout 用未公开 seed。对不支持 seed 的游戏记录 nondeterministic 并用 paired repeated runs + bootstrap CI。
4. 去除或单独标记无法离线运行、无明确可控输入、重复 clone、仅截图/视频而非游戏、非合法许可证资源；不能为了凑 210 把 benchmark/reference 当 playable game。
5. 对同一游戏的所有改动版本（viewport mutation、speed mutation、palette mutation）必须跟随原游戏家族，不能拆散。
6. 测试驱动只用像素与正式 API 观测；`window.__GGA_BENCH__` 只可用于本地 scorer/truth recorder，不得进入 Agent 特征或提交包。

### 指标体系（先安全、再能力、最后得分）

- **P0 协议**：next-grid hit ≥99.9%；P95 Agent.step <60ms、P99 <100ms，任何一局 P99 <130ms；refused/dropped ≤0.1%；32 games 单实例无状态串扰；无网络；OOM=0。
- **生存**：gameover transitions / minute、time-to-first-death、survival seconds、death after policy switch、每 100 action 的伤害事件。
- **效用**：每分钟 score delta、bestScore normalized ratio、score-positive action rate、每个策略 arm 的 win/loss/tie、paired bootstrap 95% CI、worst-decile delta。
- **学习效率**：到首个有效控制的秒数、到首次正分的秒数、探索预算占比、每次重开后的 score improvement、策略切换 regret。
- **执行闭环**：D1–D9 funnel、plans started/aborted/completed、effect observed、score effect、lease rejection reason、stale target rate、unsafe veto rate。
- **资源**：VRAM peak、GPU utilization、模型加载时间、GPU seconds/game、CPU P50/P95/P99、OCR queue age、inference queue depth、OOM/retry。
- **稳健性**：不同 viewport/seed/refresh 下的分数方差；holdout 与 dev gap；最差 10% 游戏的平均分与非零分率。

晋级规则：不能只看总平均。候选策略必须同时满足 P0 协议门槛、Holdout paired mean 的 95% CI 下界 >0、worst-decile 不低于 Rule、gameover rate 不恶化超过 5%，并在 Stress 集无崩溃。若仅提升 Dev、Holdout 不升或 gap 扩大，判为过拟合，不晋级。

---

# Part B — 第一性原理冠军架构（不是继续给现有规则打补丁）

## B1. 重新定义目标：不是“更聪明地猜按键”，而是用 12,000 帧建立可检验的世界模型

每局 600 秒虚拟时间、12,000 帧；Agent 只在 200ms 决策点收到 observation，但 `obs.frames` 给出网格内 4 张 20FPS 图像，sequence 可 50ms 精细控制。应把时间预算分成四个有明确退出条件的阶段：

| 阶段 | 虚拟时间 | 预算 | 目标与退出条件 |
|---|---:|---:|---|
| Bootstrap + system ID | 0–35s | 6% | 找到可交互状态、控件映射、镜头/角色、计分信号；安全探针 1–4 帧 |
| Mechanism discovery | 35–100s | 11% | 分辨连续/回合/网格/拖拽/节奏/经济；至少一次有证据的正效应 |
| Policy search + adaptation | 100–240s | 23% | 生成 3–5 个可验证候选，在线小规模搜索，保留 champion |
| Exploit / bestScore | 240–600s | 60% | 主策略执行；只在有统计证据时切换/重开；持续保留最高分 run |

若 100s 仍没有可行动证据，进入低风险 generic fallback 与信息增益探测，不允许无界 VLM 思考或无目标随机探索。策略应在同一局内持续学习，跨游戏只保留通用视觉/机制先验，不能保留 game-specific action mapping。

## B2. 三速认知系统：20Hz safety loop + 2–5Hz GPU perception + 0.05–0.2Hz policy brain

### Fast path（每个 200ms API tick，CPU + 小型 GPU kernels）

- ActionLedger 对齐每帧输入与回执；20Hz light path 保持来源帧精确；TTC/safety shield 在最终动作前执行。
- 当前 CPU 10Hz 重型图像 tracking 不必全替换，但将输出变成置信度分布：Hero、hazard、reward、UI affordance、camera transform、HUD 区域。
- CPU P95 目标 <35ms，P99 <60ms；不得等待 GPU/VLM future。超过 80ms 触发降级，120ms 强制只返回可用安全动作。

### Mid path（2–5Hz，目标 GPU 2–8ms/帧）

候选架构：
1. **通用视觉编码器 + temporal association**：DINOv2/SigLIP 类特征用于跨外观跟踪和场景区域聚类；轻量 segmentation/detection head 识别 actor、projectile、pickup、button、HUD。模型必须通过跨游戏 family holdout，不把颜色当类别。
2. **相机运动与深度线索**：RAFT-small/GMFlow-tiny 或轻量 feature matching 估计全局光流与局部残差；透视/3D 采用分区流场、消失点/车道线与相机姿态估计，而不是单一平移仿射。
3. **时序状态估计**：Kalman/particle filter 输出位置、速度、协方差、遮挡概率和事件候选；危险规避用概率碰撞约束。

**预算**：2–4GB VRAM；输入 384–512 边长，2–5Hz；单次 P95 ≤8ms，含预处理/后处理 ≤15ms。实际吞吐必须在 Blackwell + Kaggle driver 实测；DINO/RAFT 模型名不构成性能保证。

### Slow path（每 5–20 秒，或关键事件触发）

- 常驻一个 20–32B 级多模态模型，FP8 权重目标约 22–36GB（具体取决于模型结构/量化实现），KV cache 6–12GB；vision tower / batch workspace 4–8GB；CUDA/runtime 与安全余量 8–12GB。
- 预留 2–8GB 给 Mid perception，目标总峰值 ≤80GB，至少保留 16GB headroom。96GB 是预算上限，不是必须塞满；若权重/kv/runtime 实际峰值超过 80GB，优先降量化/上下文/模型尺寸，不牺牲 P0。
- 70B FP8 理论权重本身约 70GB，叠加 KV/vision/runtime 很容易挤爆单卡；不建议作为默认常驻模型。可以离线对比 32B FP8 与 70B 4-bit，但只有端到端 score uplift 足够且 OOM/延迟 gate 通过才保留。
- VLM 不输出自由代码/任意坐标，而输出受限 DSL：有限状态机 + 目标函数 + 可解释约束 + skill ID + TTL + 终止条件。所有输入经 schema/semantic validator、静态成本分析、sandbox policy checker；不允许 Python eval、shell、网络或动态导入。

### Policy evolution（每 10–30 秒一次，不逐帧重写）

- 保存 champion policy 和 3–5 个候选 policy；对每个候选做短窗 A/B 或 sequential paired trials。
- 参数只搜索少量通用参数：risk aversion、目标权重、动作脉冲时长、探索系数、重开阈值；不得搜索特定游戏坐标/关卡序列。
- 以 score gain / elapsed time、death hazard、variance 和 bestScore probability 作为 utility；失败后先归因再修改，不让 VLM 根据单张失败截图无限自我辩论。

## B3. 通用策略不是一组硬编码模板，而是“世界状态 + 约束规划 + 学习”

Policy state：
`s_t = (z_t, \hat v_t, \Sigma_t, c_t, h_t, r_t, u_t, q_t, m_t)`
分别表示对象 embedding/位置、速度、状态不确定性、相机运动、危险、奖励、UI 状态、计分状态、机制类型。

目标函数：
`U(a) = E[ΔbestScore | s,a] - λ_d P(death|s,a) - λ_t cost(a) - λ_u uncertainty(s') + λ_i IG(s,a)`。
信息增益 IG 只在探索阶段有较大权重；随时间衰减，最终阶段以 bestScore 和生存为主。安全约束是硬约束，不是 utility penalty：若 `P(collision) > ε` 或输入状态未知则动作被 shield 拒绝。

策略图最小 schema：
- Nodes：observe / probe / pursue / evade / interact / wait / restart / terminal。
- Edges：由经过时间、分数变化、角色状态、目标效果、菜单状态、风险阈值触发。
- Goal：最大化本局最佳分数的概率，而不是短期单次 score slope。
- Guard：scene epoch、target TTL、verified control、program lease、risk bound。
- Credit：每个 action 记录 predicted reward、observed reward、harm、confidence、causal window。

## B4. 八类野生游戏杀手盲区

1. **镜头跟随/滚屏**：同时估计全局光流与局部残差；Hero 可通过“背景运动与控制方向反相关”定位，但必须保留多假设，不把屏幕中心默认当 Hero。相机变换进入 world coordinates，地图与 visited 用世界坐标而不是屏幕坐标。
2. **3D/伪3D/第一人称**：用消失点、光流分区、车道/地平线、深度顺序预测；策略动作输出 steer/throttle/brake/aim primitives。若视觉置信度低，先做 1–2 帧 steering pulse 估计响应，不直接大幅转向。
3. **鼠标瞄准/拖拽/抛物线**：pointer 与按钮暴露必须通过 ActionLedger 精确对齐；轨迹模型拟合 launch velocity/gravity/drag，先做短程安全投掷，估计落点协方差，再做贝叶斯搜索。鼠标目标须有语义和命中效果证据。
4. **节奏/时间窗/跳跃**：从帧级时间序列提取周期/相位，sequence 在 50ms 级提前触发；对节奏事件估计周期置信区间，只有误差上界小于窗口宽度才执行。200ms 决策点负责重规划，50ms sequence 负责已验证的短期控制。
5. **多阶段 UI/商店/卡牌/经济**：UI tree 由 OCR + region + temporal association 构建；识别成本/收益/复利，使用短 horizon model predictive control。禁止把所有矩形当按钮；点击前验证按钮类别和 pointer focus。
6. **迷宫/推箱子/延迟奖励**：维护局部拓扑图、可达性、门钥匙/状态变化和死锁检测；使用 A*/D* Lite、Sokoban deadlock patterns 和有限深度规划。visited 状态是地图节点/箱子配置，不是图像 hash。
7. **无 HUD/位图字体**：用事件驱动视觉奖励模型：目标消失、区域占用变化、关卡转场、生命/资源图标变化、音频不可用时的动画变化；采用多模态弱监督 reward model，但置信度不足时不把屏幕差分当正奖励。
8. **复杂菜单/焦点/条款弹窗**：建立 UI state machine 和 OCR freshness；键盘焦点探测、tab 顺序、可见按钮和 modal panel 一起验证；每次菜单操作都要独立 postcondition，失败后 blacklist 带 TTL，避免循环点击。

## B5. 210+ 游戏的通用预训练 / 蒸馏

优先级从高到低：
1. **UI/phase detection + actor/hazard/pickup segmentation**：使用 210 pool 的合法离线截图/轨迹训练轻量检测/分割头；标签应为机制无关的视觉角色，做 group-heldout。目标是减少目标误识别，不是记住游戏资产。
2. **视觉奖励变化检测器**：用配对帧预测 score-positive / harm / no-effect / scene-transition；以真值只训练模型，正式 Agent 仅读图。必须校准不确定性并报告 ECE/Brier。
3. **动作效果/因果辨识器**：从 action ledger 对齐的轨迹学习按键/鼠标效果分布；每款新游戏仍要在线验证，不能把训练集按键语义直接迁移。
4. **VLM-to-DSL distillation**：用强模型在离线 210 轨迹上生成带证据引用的有限 DSL，再由 validator 过滤；可训练 LoRA/adapter 或小模型。保留 teacher disagreement 和 abstain 样本，防止把幻觉当标签。
5. **机制分类器**：先做概率分类 + unknown 类，绝不强制把未知游戏塞进六类之一；策略路由要允许多个机制并存。

不建议：训练 70B 以上模型全参；把所有游戏逐个微调；将具体 game_id/title/固定像素/路线写入权重；只用 210 内部训练集报告分数；把商业/未知许可证资源抓取后直接打进提交包。

## B6. Wave 10–12 七天路线图与 Hard Gates

### Wave 10（Day 1–2）：止血、可观测性与确定性安全

**目标**：先修逻辑语义，不先加大模型。
- 修 TriState 类型边界和 bool truthiness；统一 hazard shield；修 TTC 单位；修 grid BFS；静态提议降权并移除默认 clickable。
- 加 CPG action audit trace，记录策略类型、事实原值/类型、目标来源、threats、TTC、decision reason、lease reject reason、receipt、score/harm。
- 接通 identifier 最小闭环：只做 1–4 帧低风险探针，结果进入 OnlineEvidenceExtractor 或统一 GameMemory evidence contract；接通 BestScoreRunManager 的 score/restart 状态机。
- Hard Gate：TriState 3 值组合单测全过；合成 1000 场景中 SafetyShield 不得漏掉可预测碰撞；CPG gameovers/min 与 Rule 不恶化；next-grid ≥99.9%；P99 <100ms（绝对 <130ms）；8-case 与 Blindspot paired mean ≥0 且 worst-decile ≥0。
- Kill：若修 truthiness 后 gameover 仍增加 >5%，立即默认关闭 CPG 主动控制，保留 shadow trace。

### Wave 11（Day 3–5）：中速 GPU 视觉与策略程序合成

**目标**：GPU 感知先补像素理解，不让 VLM 接管实时环。
- 训练/评估通用 actor/hazard/pickup/UI/HUD segmentation + temporal tracker；输入 384/512，2–5Hz，VRAM ≤4GB，P95 ≤15ms。
- 在 DSL v3 加风险场、目标函数、状态转移、策略参数和显式不确定性；VLM 生成候选程序，CPU validator 通过后 shadow rollout。
- GPU 模型加载仅在 Agent.__init__，异步 worker，主线程不 wait；显存 budget 总峰值 ≤80GB。
- Hard Gate：Holdout family split 上 actor/hazard/UI macro-F1 ≥0.80（高风险 hazard recall ≥0.95）；reward detector AUPRC ≥0.80；P95 ≤15ms；VLM DSL valid rate ≥99.5%；无任意代码执行；Holdout paired mean >0 且 95% CI 下界 >0；worst-decile ≥0。
- Kill：视觉模型不能稳定优于当前 CPU baseline，或 GPU 造成 P0 P99 >100ms / OOM，则不带入正式包。

### Wave 12（Day 6–7）：test-time adaptation、BestScore 搜索与全链路封版

**目标**：证明学习能转化为 32 款隐藏游戏的 bestScore。
- 用 3–5 个通用策略 arm 做在线小样本比较；策略参数用 contextual bandit/CMA-ES 小维度优化；每 10–30s 更新，不每帧重写。
- 依据 bestScore 的 reward mode 区分 cumulative、terminal-only、per-run；重开必须估计剩余时间与新 run 成功概率，不以当前分低为充分条件。
- 冻结模型、prompt、tokenizer、vision weights、manifest、bundle SHA；做断网、单卡、32 局、每局 12,000 帧测试。
- Hard Gate：32/32 games 无 crash/OOM/network；P99 <100ms，所有决策 <130ms；32 局内 memory leak <5% VRAM growth；Holdout normalized bestScore 平均值的 paired 95% CI > Rule，worst-decile 不下降；每个游戏至少记录一次 positive score action 或明确 abstain 原因。
- Kill：任何单局跨游戏状态泄漏、离线网络、OOM、P99 超限，或 Holdout uplift 不显著，则回退至最后一个安全包。

## B7. 冠军策略的真正杠杆（排序）

1. **修复 CPG 语义和安全屏障**：当前这是确定性逻辑错误，收益/成本比最高。
2. **让每次动作都能被归因**：精确 ledger + 视觉效果 + score/harm feedback，是 bestScore adaptation 的数据基础。
3. **把 96GB 变成多速推理系统**：GPU vision 持续在线、VLM 低频合成策略，而不是 96GB 常驻一个大模型后阻塞 5Hz 控制。
4. **让 10 分钟成为有预算的在线实验**：先辨识，再比较少数策略，最后 exploit；重开必须有概率优势。
5. **以机制家族 holdout 衡量泛化**：Dev 分数不能预测 Kaggle，未泄漏 Holdout 的 paired score 与 worst-decile 才是晋级依据。

## 最终审计意见

- **当前 Wave 9 CPG 不应作为默认主动控制路径**，在修复 TriState 与危险 shield 前仅 shadow。
- **Rule-only zip 是可用 loader fallback，不是 Wave 9 champion build**；当前模型没有加载。
- **4→15 的唯一根因尚不能从汇总数据确定**，但 A1–A3 已有足够源码证据构成 P0/P1 blocker，必须先做消融与逐帧归因。
- **PR #6 的 273 条 catalog 不是 210 个可运行游戏**；外部 Drive 池需先提供可审计 manifest。
- 冠军路线不是单纯把 70B VLM 塞进 96GB，而是把 GPU 用作低延迟感知和低频策略合成器，把 CPU safety loop 保持在硬实时预算内，并用 bestScore-aware 在线搜索分配 600 秒。


## A12. 对新并入 main 的 OPUS55 蓝图交叉审查（818 行）

在审计过程中，main 于 `0fe0e98` 之后前进到 `390f2585a77c86b939a47f27fc8338fe46b373d8`，新增 `docs/OPUS55_WAVE9_CHAMPIONSHIP_BLUEPRINT.md` 并把它加入 T08。已在发现后补读该 818 行文档。该文档自述基线为 main@2cce369 的内联源码片段，且注明“本轮未从磁盘重读”；因此它是设计输入，不可覆盖本轮基于 0fe0e98 实际读取源码的现状判定。

**值得保留的方向**：CPG 让慢速 VLM 生成角色/状态驱动的长期策略，而非每 200ms 直接生成动作；CPU P0 只执行受限策略；ControlProbe、RewardAttributor、SpecPortfolio、RunManager 有清晰模块边界；FP8 VLM 独立进程、SoM、ReplayCompiler 4 臂与 role-permutation 消融，均值得做可证伪实验。

**必须修订的关键假设**：
1. **“70% 控制占空比”不是独立目标。** 文档用 16×4×8/12000 推出短宏 4.3%（§1.3），但 CPG 的高层策略占有率不等于动作持续按键率；游戏可能需要频繁松键、等待动画、观察敌人。把 gate 改成“策略有效覆盖率 / 正效用动作占比 / 正分数时间占比”，而非盲目延长按键或宏长度。每个 200ms 网格重新评估风险。
2. **ControlProbe 的 176 帧探针预算（§2.4）只是时间账，不是安全证明。** hero 未知时使用全局 ego-motion 或帧差能量，无法单独归因到具体按键；摄像机、敌人、粒子与 HUD 都可能产生响应。要求随机化 probe/no-op 配对顺序、重复效应置信区间、探针期 SafetyShield、在危险/终局/菜单状态中禁探；把“全局运动变化”只标为弱证据。
3. **RewardAttributor 存在暴露混杂与标签泄漏风险（§2.5）。** score 增加前 10 帧内所有事件按窗口分摊，容易把同时发生的移动、时间流逝、敌人消失、点击都错误归因为奖励；score 与时间相关也可能由关卡/波次造成。需要 randomized action/no-op 对照、延迟奖励窗口、未接触暴露对照、分层按 scene/phase 分析、负对照事件与多重检验校正。Beta(1,4) 先验偏向“无害”，而“两次接触后死亡”不能排除共同原因；高风险类应保持 UNKNOWN，直到更多证据。
4. **Arbiter TTC 规则不够硬（§2.8）。** “碰撞 ≤3 帧且当前节点不是 utility_field”把安全责任委托给 utility_field；但其轨迹预测本身可能错。应统一由 SafetyShield 在所有行为输出之后检查，按动作实际生效帧（下一网格 + 输入延迟）预测 0.1–1.0s，考虑不确定性；碰撞风险未知时拒绝长 lease。3 帧阈值也必须按 4 帧网格的调度语义校准。
5. **utility_field（§2.7）是有用的 baseline，不是通用物理规划器。** 离散 17 个动作与直线/简化惯性外推会遗漏加速度、转向、碰撞箱、墙体、相机滚动、弹幕密度与动作耦合。先建立每类控制的短期动力学后验与误差界；在预测误差超限时降级，不应仅用最近实体中心距离当作角色风险。
6. **VLM/Blackwell 预算目前是纸面估算（§3）。** MoE 每 token 激活约 3B 参数只降低计算量，不降低全部专家权重驻留显存；FP8 权重、KV、视觉塔、n=4 并发、CUDA context、DINO 共享 GPU 与 vLLM SM120 支持都必须用目标 Kaggle 镜像实测。vLLM 的 0.55 memory utilization 与第二个 GPU 使用者可能造成显存碎片/调度抖动；建议先做单模型独占基准，再做共享 GPU 压测。不得把 58–66 GiB 估算当作已验证峰值。
7. **SpecPortfolio 的累积型逐轮减半（§2.9）仍有时间趋势偏差。** 即使相邻片段配对，先后顺序、资源复利和关卡难度漂移也会影响比较。使用跨 seed 随机化顺序、拉丁方/ABBA 顺序、固定窗口与共同时间趋势模型；若无法重置同一状态，报告 arm 顺序与 carry-over effect。
8. **ReplayCompiler 的缓存回放只检验“已录制请求上的策略规格”，不检验在线识别/请求触发是否泛化。** A2/A3 角色置换是必要消融，但还要加 A1+随机角色、同角色不同游戏家族、held-out asset/seed，以及在线请求 miss 分布；回放命中率阈值不得被用来筛除困难样本后再宣称总体泛化。

蓝图中“不要 VLM 每网格决策、P0 永不等待 GPU、所有动作经过 lease/ledger/safe_action、按 family holdout 报 paired CI/worst-decile”等原则正确，应作为不可妥协边界。上述修订不是否定 CPG，而是把它从漂亮架构图变成不会靠混杂、过拟合或估算显存自证成功的工程计划。
