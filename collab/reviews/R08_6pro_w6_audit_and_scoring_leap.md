# R08 — Wave 6 全仓红队审计与 Phase 2 提分跃迁方案

- **审计基线**：\`main @ 240508d7f39bb3836e1368df2e48929b99533021\`（实时 GitHub main，短 SHA \`240508d\`）
- **任务书**：\`collab/outbox/T07_w6_audit_and_phase2_scoring_leap.md\`
- **协议**：\`collab/PROTOCOL.md\`、\`docs/PROTOCOL_FACTS.md\`
- **范围**：只新增本评审文档；不修改源码、Notebook、提交包或 \`data/\`。
- **证据分级**：
  - **[SRC]** 本次读取的 main 源码直接可见；
  - **[AUDIT]** 仓库 \`docs/PHASE0_TO_3_FINAL_AUDIT.md\` 中记录的实验结果（我未在本轮重新运行 Colab/Kaggle）；
  - **[USER]** T07 委托书/用户提供的背景；
  - **[PROPOSAL]** 本报告提出、尚未实测的设计和门禁。

---

# 0. 执行裁决

## 0.1 一句话结论

**首版 Rule 保底提交路径没有发现阻断性缺陷，判定 PASS；真正的提分阻塞不是 VLM 不够大，而是 Phase 2 的证据生产链没有接到技能 ABI、ProgressLedger 没有拿到分数/生命证据、Rule 路径没有追分/复活策略。**

当前系统很强地证明了“输入合法、开局保守、实时预算稳定”，但尚未证明“动作导致分数增长”。建议暂时不扩大技能数量、不先换更大模型；优先做 Wave 7 的在线 Evidence Extractor + HUD Progress Ledger + 可重放的因果收益验证。

## 0.2 结果摘要

| 领域 | 裁决 | 依据 |
|---|---|---|
| Rule 离线提交与 API 1.3 Loader | **PASS** | \`submission/agent.py\` 默认 \`CHIMERA_MODE=rule\`；异常安全停；构建清单包含运行时模块；Wave 6 审计文档记录外部断网 Loader 验收 |
| 9h / 32 局运行时预算 | **PASS（架构路径）** | Rule 不初始化 compiler/VLM；Agent 单实例跨局；仍需正式评测时测真实全程 wall time |
| Blackwell 三模型加载 | **有条件 PASS / 尚未实测** | 本地挂载校验、4-bit、单卡 Blackwell 检查存在；本次未见三模型真实权重加载报告 |
| Phase 2 证据自动填充 | **P1 BLOCKER** | FrameView 当前未填 \`verified_controls\`、\`drive_evidence\`、\`jump_evidence\`、\`phase_evidence\`、\`hover_evidence\`；技能读取这些字段并因此 ABSTAIN |
| HUD 得分/生命进展 | **P1 BLOCKER** | ProgressLedger 仅观察 motion/hazard/timer/resource_count；FrameView 未生成 score/health/resource 数值；OCR 只在 Bootstrap 活跃期轮询 |
| 快速死亡重开 | **P1 BLOCKER（追分闭环）** | Bootstrap 有 re-entry 状态机，但 gameplay 后没有持续 HUD OCR/终局观察入口；仅靠 gateway reload/relaunch receipt 不足以覆盖游戏内 Game Over 菜单 |
| ReplayCompiler 正增益证明 | **可做但尚无因果增益** | ReplayCompilerBackend 已存在；Wave 2 Compiler < Rule 的结果不能作为 VLM 强编译器效果 |
| Blackwell 基准吞吐 | **P1/P2** | 目前是 Transformers 单请求路径；没有 vLLM 对照；没有强制 visual-token hard cap；Notebook 对三模型顺序执行三遍正式语料 |

### 对实测成绩的谨慎说明

[AUDIT] \`docs/PHASE0_TO_3_FINAL_AUDIT.md\` 记录：主集 40 对 80 局，Rule 归一化配对均差 +0.00701；Wave 2 八对 Heuristic Compiler 对 Rule 均差 −0.00625；官方四款、R06、S21–S30 与 54 款野生游戏均有对应真锁步记录。该文件还记录本地测试 168 项中 167 通过、1 个可选浏览器烟测跳过、0 失败；因此“168 项全绿”不应表述为 168/168 executed pass。

T07 背景中的 320 条正式 + 11 条校准语料、dialogue_modal=0 与上述文档一致。本报告不把这些数字当作本轮重新复测结果。

---

# 1. 全仓红队快审：文件、行号、结论与 Exact Patch List

行号以本次读取的 \`240508d\` main 文件为准。

## 1.1 Rule 保底提交路径

### \`submission/agent.py\` — PASS

- **L28–43**：默认读取 \`CHIMERA_MODE\`，缺省为 \`rule\`；初始化结束注册 \`atexit.close\`。
- **L61–81**：step 故障后进入 observe-only，直到检测到新 episode；异常返回安全 stop，不继续使用可能已污染的 ledger/macro。
- **L90–123**：VLM 挂载缺失、依赖缺失、硬件不符、加载失败均回退 Rule。
- **结论**：首版提交不依赖 VLM 权重，不会因为 Blackwell 模型不可用而阻断 Rule 路径。建议正式提交仍显式设置 \`CHIMERA_MODE=rule\`，不要依赖 notebook/kernel 环境残留。

### \`scripts/build_submission_bundle.py\` — PASS

- **L20–40**：\`RUNTIME_FILES\` 显式列出 \`chimera_agent\`、ActionLedger、Game Compiler 全部运行时模块、OCR、UI Bootstrap 与 telemetry。
- **L62–65**：按清单构造 payload，规范化换行；不把整个仓库或 \`data/\` 打进包。
- **L84–106**：严格校验包内文件集合、hash、manifest，拒绝多余文件/符号链接。
- **L191–264**：独立 Python 进程审计钩子禁止网络，加载官方 API 1.3 Loader，验证入口与运行时确实来自 bundle。
- **L268–309**：\`verify_bundle\` 使用独立临时副本与隔离 Python 参数。
- **L314–318**：禁止将输出放入官方 \`data/\`。
- **结论**：未发现会阻断 Rule 离线提交的缺失运行时依赖或意外网络下载路径。构建时应继续使用 \`--verify-isolated\`，并对最终 zip 再核验 hash。

### \`src/chimera_agent.py\` — Rule PASS；提分 P1

- **L45–100**：默认 \`mode="rule"\`；仅非 Rule 模式创建 CompilerController；SkillCard 默认 \`enable_skill_cards=False\`。
- **L101–130**：episode reset 会清空感知、Bootstrap、OCR、统计与 compiler 状态；\`close()\` 在 finally 中关闭 OCR。
- **L160–190**：\`_gameplay_fallback_action\` 只做 TTC 紧急闪避与 8 相位方向探针（四个方向 pulse + quiet），没有目标梯度/得分信用/最佳分策略。
- **L199–228**：按 official ledger 识别 episode 终止、新局、reload/relaunch；terminal 时结束 compiler 并 skip。
- **L240–260**：OCR 轮询与提交被限制在 \`bootstrap.active\` 时。
- **L261–308**：Bootstrap uncertain 时 observe-only；否则 gameplay 仍走 Rule coded probe。
- **L313–322**：Compiler 只有在显式非 Rule 模式下才可能接管动作。
- **结论**：Rule 路径简单、离线、无 VLM；但它不是 score-seeking policy。T07 所述低分与这段代码的职责完全一致，不是调大模型参数能直接解决的问题。

## 1.2 Game Compiler 核心

### \`src/game_compiler/compiler.py\` — 主体 PASS；P2 性能防线

- **L35–56**：384 输出 token、system prompt 禁思维文本、DSL op 白名单；Prompt 结构正常。
- **L162–240**：AsyncCompilerWorker 单 active + 单 latest pending slot，offer 使用非阻塞锁，避免 P0 等待。
- **L247–270**：poll 检查 generation、frame 单调性与 expiry，拒绝 stale/expired plan。
- **L292–330**：close 会丢弃 pending，但 active backend 可能继续完成；episode invalidation 不等于 GPU kernel 可抢占。
- **L344–399**：worker 统一 parse/validate/repair；backend 异常变成 error status，不泄漏到 P0。
- **L527–563**：三张视觉输入由 FrameView/crop witness 生成，必要时有 fallback crop。
- **L693–827**：拒绝 \`<think>\`/Markdown 前缀、严格 JSON 解析、单次确定性修复，不应自动修复语义。
- **L830–845**：计算 visual token count；无法计数时返回 None。
- **L848–884**：检查模型权重/参数/持久 buffer 的设备驻留，避免 CPU offload。
- **L900–925**：仅 Transformers \`AutoModelForImageTextToText\` + BitsAndBytes 4-bit 加载。
- **L960–998**：batch=1、384 token 上限、同步 generate 发生在 worker 线程；GPU event 统计实际 CUDA 时间。
- **Exact patch（P2）**：在 \`_visual_token_count\` 后增加配置化硬门槛（建议初始总视觉 token ≤4096；超过即拒绝本次 compile/降级到 overview + 两 crop 的低分辨率配置）；把实际视觉 token 数写入 route 预算与报告。当前只统计、不限制。

### \`src/game_compiler/dsl.py\` — P1 契约/事实覆盖核查

- **L26–33**：Option 最多 4 steps、单 step 最多 8 frames、TTL 最多 120。
- **L35–62**：\`ALLOWED_FACTS\` 当前列出 20 个事实键。
- **L81–128**：10 个技能的 typed argument whitelist 与枚举/范围检查存在；\`ALLOWED_OPS\` 仍只有 call_skill / observe_until。
- **L180–200**：UNKNOWN 不允许作为授权型前置/后置条件。
- **L205–247**：未知参数、未知枚举、错误类型被拒绝。
- **L333–385**：必须有可信 issued stamp、合法 schema、目标与 skill registry。
- **关键核查**：用户此前冻结的事实白名单是 10 个语义事实；当前源码的 \`ALLOWED_FACTS\` 有 20 个，而 FrameView 只生成 9 个（见下文）。如果 Phase 0 的 10-key freeze 仍是当前正式契约，这是事实注册表漂移，必须在合并 Phase 2 前由 Codex 对照冻结 schema 做一对一收敛；不能把 DSL 中存在某个事实误认为它已有在线证据生产者。
- **Exact patch（P1）**：建立单一 facts registry，分别声明 \`wire_key\`、producer、evidence TTL、允许的 skill consumers；CI 断言所有可被 DSL 引用的事实都有 producer 或显式标为“仅 abort/保留兼容”。若 20-key 扩展已经由正式协议批准，则在文档中记录版本和新增批准，不应私自回滚。

### \`src/game_compiler/frame_view.py\` — P1 核心阻塞

- **L131–170**：FrameViewBuilder 读取 frame/epoch、controls、ActionLedger post state、program 与 receipt。
- **L173–190**：在线 metrics 主要是 elapsed、motion ratio、TTC 与 motion evidence；animation 状态通过低运动阈值估计。
- **L192–216**：target 与 hazard 来自 OCR/track/hero；hazard_imminent 基于 TTC。
- **L217–226**：当前只构造 9 个 facts：gameplay_confirmed、hazard_imminent、animation_active、hero_locked、target_visible、target_resolved、scene_changed、plan_failed、running_program_safe。
- **L228–236**：input_state 只含 keys/buttons/pointer/program、capabilities、ledger；没有 \`verified_controls\`、\`drive_evidence\`、\`jump_evidence\`、\`phase_evidence\`、\`hover_evidence\`。
- **L259–300**：目标来源主要是 Bootstrap OCR 和已有 entity tracks；OCR 目标仅在 stable 且时间戳有效时加入。
- **L331–359**：request 选择 crops、序列化 FrameView 与 progress context。
- **结论**：T07 所说的“证据提取器未打通”在源码中得到直接确认。10 个技能不是都不能执行，但依赖证据字典的技能无法获得所需的当前帧 proof。
- **Exact patch（P1）**：新增独立 \`EvidenceExtractor\`（建议 \`src/game_compiler/evidence.py\`），由 FrameViewBuilder 在构造 input_state 前调用；输出必须含 \`source_frame\`、\`episode_epoch\`、\`scene_epoch\`、\`confidence\`、\`valid_until_frame\`、\`provenance\`。禁止让 VLM 直接填 evidence dict。

### \`src/game_compiler/skills.py\` — 单测可执行，在线证据不足

- **L104–118**：\`_current_evidence\` 只接受 source_frame 与当前帧完全相同的证据；\`_control_key\` 从 \`input_state.verified_controls\` 读取。
- **L168–257**：observe/activate_target/reactive_move 的基础路径可用；movement 需要 observed_move_key 或可靠 TTC。
- **L268–282**：grid_step 要求 animation_active FALSE、control key 映射和 lockout_safe。
- **L284–339**：steer_drive 依赖 drive_evidence 中 lane/vehicle/steer sign/safe_frames 与 verified control mapping。
- **L340–375**：platform_jump 依赖 on_ground TRUE、jump_evidence、landing proof 与 control mapping。
- **L377–419**：phase_timing 依赖 phase_evidence、source、latency 与周期样本。
- **L420–455**：hover_and_scroll 依赖 hover_evidence、pointer_known、scrollable 与方向证据。
- **L456–505**：aim_and_fire / drag_throw 有 target geometry 路径，但目标速度、拖拽几何与控制回执仍需有效证据。
- **L507–586**：sequence lease、释放与 target trust 检查是很好的安全边界，应保留。
- **Exact patch（P1）**：不放宽 ABSTAIN；先由 EvidenceExtractor 生成当前帧 proof，再逐技能打开。不得为了提升触发率而把 UNKNOWN 转 TRUE。

### \`src/game_compiler/controller.py\` — P1 得分归因未接通

- **L20–35**：默认 UUBR、每局 GPU 预算 8 秒，SkillCard 可选。
- **L87–106**：构建 FrameView 后调用 \`self.progress.observe(view, receipt)\`，没有传入 \`ObservedEffect\`。
- **L115–123**：完成结果进入 router，ProgressLedger 决定咨询上下文。
- **L141–153**：compile request 携带 recent progress 与 skill card ranking prior。
- **L167–185**：skill abstain 会记录 backoff；dispatched skill 才记录待归因卡。
- **结论**：ProgressLedger 虽然定义了 effect 参数，但主 controller 没有把 HUD/视觉效果作为 \`ObservedEffect\` 传入，因此严格的 action→effect 归因路径未闭环。
- **Exact patch（P1）**：在 controller 构建当前 FrameView 后，由 Progress Extractor 生成带 decision_id 与 frame window 的 ObservedEffect，再传给 ProgressLedger；没有明确匹配 receipt 时不生成效果。

### \`src/game_compiler/progress.py\` — P1 没有真正的得分梯度

- **L13–35**：ProgressEvent / ObservedEffect 的结构支持 action attribution。
- **L37–48**：只保存 bounded event deque、previous view、pending effect。
- **L50–95**：严格匹配 receipt、source/target frame、decision_id、same scene；这是正确的因果纪律。
- **L97–138**：实际自动监测的只有 motion、hazard、timer、resource_count；没有 score、best score、health/lives、wave/level 或目标完成数。当前 FrameView metrics 也没有填 resource_count。
- **结论**：它是动作效果账本的骨架，不是 Score Ledger。
- **Exact patch（P1）**：扩展多通道 HUD track，加入 score/current_best/health/lives/resource/wave/level/objective_count；每个读数保存 OCR source frame、bbox/anchor id、置信度、解析原文 hash、单调性与 reset 事件。资源消耗与得分增加不能混成同一正奖励。

### \`src/game_compiler/router.py\` — P1 咨询预算合理但缺 score-aware urgency

- **L20–46**：默认每局最多 24 次咨询，cooldown 24 frames（1.2s），可配置 GPU 秒上限。
- **L80–155**：UUBR 只用 hazard/TTC 判 urgency；H 由 gameplay 未确认、plan_failed、scene transition、无有效宏推断；B 用可见 target 数量估计。
- **风险**：分数连续增长、收益停滞、剩余命数变化、商店机会出现，均不会直接提高/降低咨询优先级。
- **建议**：先保持实时风险优先级不变，在低 urgency 时加入 score slope、best-score gap、objective delta、recent action effect 与 option entropy。咨询预算建议初始 **12–16 次/局、4–6 GPU 秒/局**，保留 emergency reserve；32 局总计 384–512 次、128–192 GPU 秒。若热态 P95≤3s，纯串行编译时间上界粗略为 19–26 分钟（实际以真实调用耗时和异步重叠测量）。
- **Kill Gate**：若 score 没有增益且每局 GPU 秒/咨询数增加，减少预算而不是增加频率。

### \`src/game_compiler/macro.py\` — PASS（保持安全边界）

- **L156–175**：scene epoch、receipt、TTL、abort、invariant 先于继续执行。
- **L176–240**：等待动作回执、验证 postcondition、observe_until 超时后失效。
- **L241–275**：技能 ABSTAIN 会终止 option；target expiry 与 irrevocable prefix 受限。
- **结论**：不建议为了 2–4 步宏而削弱这套 Guard。Phase 2 应提升可验证收益，不应延长无条件 sequence。

### \`src/game_compiler/skill_cards.py\` — P1 在线 bandit 当前没有默认启用

- **L267–286**：SkillCardStore 默认 mode=\`shadow\`。
- **L350–375**：只有 mode=\`active\` 时 \`ranking_prior\` 才返回可用于排序的先验。
- **L303–326**：按 SkillOutcome 记录 effect/abstain/failure。
- **ChimeraAgent L51–56、L85–100**：\`enable_skill_cards=False\` 默认；Rule 与 submission Agent 未启用。
- **结论**：当前实现可用于 shadow 记账，但不是比赛默认运行的在线策略选择器。
- **Exact patch（P1）**：先完成可靠 effect attribution；之后以 feature flag 启用 active bandit。默认仍保持 Rule baseline，active 只在经过配对门禁后打开。信用更新按机制签名与 skill 分桶，采用保守 Beta-Bernoulli / discounted UCB，不让一次好运决定排序。

## 1.3 Bootstrap、提交入口与 Blackwell 基准

### \`src/ui_bootstrap.py\` — Bootstrap 本身 PASS；gameplay 重开触发 P1

- **L318–388**：显式 re-entry/reset 状态与 receipt 管理。
- **L571–751**：候选按钮与 OCR/controls clause 匹配。
- **L754–930**：多证据启动验证。
- **L932–1268**：状态机含 terminal UI 检测、retry candidate 与候选耗尽。
- **关键交互**：\`TERMINAL_UI\` 在 **L1058–1060** 能触发 re-entry，但 \`chimera_agent.py L240–260\` 只在 \`bootstrap.active\` 时轮询 OCR 并调用 \`bootstrap.step\`。游戏一旦确认 handoff，bootstrap.active 为 false；除非 ActionLedger 收到 reload/relaunch receipt（\`chimera_agent.py L218–228\`），否则 gameplay 期间的 Game Over/Retry UI 没有持续 OCR 入口。
- **Exact patch（P1）**：增加低频、异步的 gameplay HUD/lifecycle OCR poll（例如每 4–8 个决策网格或在疑似死亡/场景变化时）；检测到可信 terminal UI 才调用 trigger_reentry。不能把单次 scene cut 当死亡，也不能将多命掉命误判为整局结束。

### \`notebooks/ggc_blackwell_bench.ipynb\` — P2 实验编排

- **Notebook source L3–7**：说明 320 正式 + 11 calibration、三模型挂载与离线运行。
- **L45–59**：分别配置 Qwen 3.5、Qwen 3 VL、Gemma 4 本地挂载。
- **L61–67**：先做 corpus 与 model mount preflight。
- **L70–89**：逐模型顺序调用 run_benchmark，之后 gc/empty_cache。
- **结论**：不会同时把三个模型压入 GPU，符合 96GB 单卡约束；但一次完整三模型运行会执行每模型 1 cold + 10 warmup + 3×320 formal 请求，共约 **2,913 次生成**（含每模型 11 次 calibration）。这适合作为研究基准，不应与 9 小时正式提交共用一个 notebook kernel/时间预算。
- **Exact patch（P2）**：增加 per-model 独立报告与 resume marker；单模型失败不丢失前两模型报告；显式记录每模型总 wall time、加载时间、CPU preprocess、GPU 秒与 P0 overlap。

### \`scripts/ggc_blackwell_bench.py\` — P1/P2 基准边界

- **L35–47**：正式语料 320、校准 11、三次 formal profile（42 zero-shot、43/44 three-shot）。
- **L209–242**：全图 thumbnail 与两个 crop 的加载、缩放。
- **L400–478**：每请求单样本、生成最多 384 token、记录 visual token / TTFT / decode。
- **L480–510**：硬件要求单卡 RTX PRO 6000 Blackwell 96GB，并记录峰值显存。
- **L760–845**：每模型加载一次，执行 cold/warmup 与 3 遍 formal，门禁含首次合规≥98%、compile P95≤3s、allocated≤76GiB、P0 P95<100ms/P99<125ms。
- **当前缺口**：代码只提供 Transformers \`model.generate\` 路径（模型加载在 \`src/game_compiler/compiler.py L900–925\`），没有 vLLM backend/对照；visual token 被测量但未设置强制上限；4-bit NF4 是统一默认配置，不代表三种架构都已验证最优。
- **Exact patch（P1/P2）**：
  1. visual token hard cap 初始 4096；每请求记录输入 token、visual token、crop 尺寸。
  2. 增加 \`backend=transformers|vllm\` 可选基准 adapter，但不默认启用 vLLM。
  3. 每个模型分别验证 processor/chat template、量化 module type、无 CPU offload、OOM 与 300+ 语料合规。
  4. vLLM 只有在完整合规率不下降、P95 compile 或 GPU 秒改善至少 20%、P0 P99 不恶化时才进入候选。
  5. 所有依赖从离线 wheel/挂载路径加载，任何网络访问都判失败。

---

# 2. Phase 2 提分引擎：从 +0.01 走向 +0.20～+0.40 的可证伪路线

**先讲现实：+0.20～+0.40 是挑战目标，不是从当前数据可以推导出的保证。** Wave 6 Rule +0.00701、Wave 2 HeuristicCompiler −0.00625 说明，当前“更复杂”没有自动带来收益。下面方案的价值是让每个新增能力都能被严格归因与独立关闭。

## 2.1 Evidence Extractor：纯 CPU <5ms 在线证据生产者

### A. 输入与输出 ABI

输入只使用当前可见/可审计数据：
- \`VirtualModState\`：当前 frame、picture_frame、entities、hero_id、ttc_alerts、motion_ratio、scene_cut、perception mode。
- \`ActionLedger\`：每帧 pre/post input state、program intervals、matched receipt、effective frame、dropped/replaced/error、decision_id。
- OCR：只使用带 source_frame/menu_epoch 的异步 OCRResult；gameplay HUD OCR 必须独立低频启用，不能假装当前 OCR 已覆盖 gameplay。
- ProgressLedger：最近 score/health/resource/objective 的变化事件与置信度。
- FrameView：当前 target handles、motion tiles、viewport、scene/episode epoch。

输出写入 \`FrameView.input_state\`：
\`\`\`python
EvidenceRecord = {
    "source_frame": int,
    "episode_epoch": int,
    "scene_epoch": int,
    "valid_until_frame": int,
    "confidence": float,          # [0, 1]
    "provenance": tuple[str, ...],
    "effect_window": tuple[int, int] | None,
    "action_decision_id": int | None,
    "value": dict,                # skill-specific typed payload
}
input_state = {
    "verified_controls": EvidenceRecord,
    "drive_evidence": EvidenceRecord,
    "jump_evidence": EvidenceRecord,
    "phase_evidence": EvidenceRecord,
    "hover_evidence": EvidenceRecord,
    "aim_evidence": EvidenceRecord,
    "drag_evidence": EvidenceRecord,
    "grid_evidence": EvidenceRecord,
}
\`\`\`

不要让所有证据都要求 source_frame 恰好等于当前 frame 才有效。当前 \`skills.py L104–110\` 的严格同帧检查对抗抖动安全，但对 200ms 决策网格和多帧周期估计过于苛刻。建议统一由 \`valid_until_frame\` 检查，技能分别设 TTL：控制映射 40 帧、静态网格 8 帧、动态危险/瞄准 1–2 帧、phase 2–4 帧、hover 4 帧；epoch 变化一律失效。

### B. 1–2 帧最小因果控制辨识

不是开局固定扫四方向，而是 **动作机会驱动的 sequential probe**：

1. 仅在 \`gameplay_confirmed=TRUE\`、\`hazard_imminent=FALSE\`、没有不可逆宏、当前输入已释放、且计分/生命没有处于关键窗口时开放探针。
2. 从 controls brief 提取候选 key/control_id，但先标记为 \`declared\`，不等同 \`verified\`。
3. 选择能区分当前假设且风险最低的 1 帧 pulse；动作后显式 release，下一帧从 ActionLedger 对齐真实生效帧。
4. 对比 pulse 前后 hero/entity 相对运动、pointer/按钮状态、OCR/HUD 变化；至少要求动作 receipt matched + ok + 未 dropped/replaced。
5. 只有当方向响应在两个独立窗口重复一致，且负对照（未按键窗口）不呈现相同变化，才将控制标记 VERIFIED。对不可逆操作（attack/confirm/purchase）不主动探针，只能利用正常目标动作做被动归因。
6. 控制证据记录方向、延迟、effect frame、response vector、confidence、source window；无响应/观测复用/相机不可信一律 UNKNOWN。

**CPU 预算**：复用已有 24×16 motion tiles、track 与 OCR boxes；只对最多 12 个 target 做常数级几何与两帧差分；增量更新，不全图重算。目标 P95 <5ms，硬门槛 P99 <8ms；超过预算丢弃低优先级统计，不丢 action ledger。

### C. 各技能证据生产规则

| 证据 | 需要的观测 | VERIFIED 门槛 | 严禁误判 |
|---|---|---|---|
| \`verified_controls\` | brief 控件候选 + ActionLedger 精确动作 + hero/对象响应 | 1–2 帧 pulse 有明确 effect，重复/负对照检查；每个 control_id 单独记录 | brief 说“WASD”不等于方向映射已验证 |
| \`drive_evidence\` | vehicle anchor、road/lane region、连续 heading/位移、转向 pulse | 低风险小转向后曲率符号一致；lane/vehicle anchor 稳定；camera confidence 足够或用道路相对坐标 | 屏幕 x 位移不等于 steer sign |
| \`jump_evidence\` | actor feet anchor、platform top edge、ground contact、jump pulse、landing observation | 起跳后垂直响应可辨；hold 档位按当前局实测；落地至少连续两帧 | 单帧角色上移不证明 on_ground 或可达平台 |
| \`phase_evidence\` | 目标/摆锤/条形 UI 的 4–8 个时间点、真实 frame 间隔 | 至少两个周期边沿或可信 UI open/closed edge；估计 latency 与 phase error | 单次闪烁、模型主观“快到了”不算相位 |
| \`hover_evidence\` | pointer known、target anchor、hover 前后 OCR/高亮/布局变化 | 1 帧 hover 后 tooltip/highlight 或 scroll container 位移证据；TTL 短 | pointer move 成功不证明可点击/可滚动 |
| \`aim_evidence\` | player/target anchor、target velocity、fire control、projectile/hit/HUD response | 目标速度来自同 scene 连续帧；fire mapping 有正常动作证据；hit/弹药/计分后置条件 | 只看到 target 不证明 fire control 或 hit |
| \`drag_evidence\` | source handle、pointer pre/post、object displacement、drop zone | drag 前后对象与指针的相对关系改变；button hold/release 在 ledger 中确认 | pointer 从 A 移到 B 不证明对象被拖动 |
| \`grid_evidence\` | actor cell、网格 pitch、连续两次动作后 cell transition、animation state | 至少两次同方向离散位移，cell pitch 一致；动画 lockout 已结束 | controls 中有箭头不等于 grid movement |

### D. 对 10 个技能的触发矩阵

- \`observe\`：无额外证据要求；用于等待/安全保持。
- \`activate_target\`：现有 OCR/target handle 已能支持，但必须验证 postcondition（菜单节点变化/游戏状态）。
- \`reactive_move\`：保留 TTC 反射；普通移动必须使用 verified_controls，不要把 controls brief 当作因果证据。
- \`aim_and_fire\`：要求 aim_evidence + verified fire control；先 1–2 帧 fire pulse，后置条件为 projectile/hit/score/ammo 变化。
- \`drag_throw\`：要求 drag_evidence、source/destination handle 与 release 状态；不可逆前缀逐段提交。
- \`grid_step\`：要求 grid_evidence、cell occupancy 与 animation lockout；每次只一步。
- \`steer_drive\`：要求 drive_evidence 与 steering sign；方向不确定只 coast/observe。
- \`platform_jump\`：要求 jump_evidence、on_ground 与 landing_safe；不能仅靠 VLM 填布尔值。
- \`phase_timing\`：要求 phase_evidence、真实 frame latency 与可验证 hit window。
- \`hover_and_scroll\`：要求 hover_evidence、scrollable container 与可滚动方向；不执行购买/确认。

---

## 2.2 Score-Seeking Gameplay Loop：10 分钟 bestScore 优化

### A. ProgressLedger 从事件日志升级为多通道账本

增加每个 OCR/HUD 数值轨迹：
\`\`\`python
HudTrack(
    anchor_id: str,
    semantic: Literal["score","best_score","health","lives","resource","wave","level","objective_count"],
    value: float,
    source_frame: int,
    confidence: float,
    raw_text_hash: str,
    monotonicity: Literal["monotone_up","monotone_down","non_monotone","unknown"],
)
\`\`\`

规则：
- 只有同一稳定 HUD anchor、OCR confidence 足够、数字格式合法、source frame 不过期，才形成 delta。
- score 上升是正进展；health/lives 下降是风险；resource 下降必须结合购买/消耗事件，不能自动记负分。
- best_score 是 episode 内最大观测值；当前 score reset 不代表 best score reset。
- 波次/关卡/目标数是阶段性进展，不与 score 混成一个未经校准的 reward。
- 无标签纯数字保持 UNKNOWN，不能仅凭位置猜“这是分数”。

### B. 2–4 步 OptionSpec 与后置条件

每个 OptionSpec 必须是“目标梯度 + 2–4 步 + 明确完成证据”，例如：
1. \`locate_reward_candidate\`：observe_until target_resolved；
2. \`approach_or_aim\`：call_skill reactive_move / aim_and_fire；
3. \`execute_reward_action\`：call_skill activate_target / drag_throw；
4. \`verify_reward_delta\`：observe_until input_effect_seen / objective delta。

所有步骤仍遵循 DSL 只有 call_skill/observe_until 的规则。每个 option 的成功标准至少是一个可观测 delta（score/resource/objective/phase），否则只可 shadow。不要让 VLM 编造 reward 值或使用隐藏 oracle。

### C. 在线轻量 Bandit / 信用分配

上下文使用 mechanism signature + facts + controls evidence quality + score regime；arm 是 skill/option family，不是游戏 ID。

建议用 Discounted Thompson Sampling（每个 context/option 一对 Beta 参数）：
- 成功：明确正向 score/objective delta，且没有不可接受 health/lives 损失；
- 中性：动作生效但没有可测进展；
- 失败：action refused/dropped、postcondition false、死亡/资源损失；
- abstain 不计作负收益，但提高“该技能当前不可用”的 backoff。
- delayed credit 必须绑定 decision_id 与 effect window；没有因果归属不更新 bandit。
- 先 shadow 收集至少 30 个有效 outcome/arm；再 active。小样本用强先验收缩，不能一局就把某 arm 权重拉满。

推荐目标函数先保留向量：
\`(score_delta, objective_delta, survival_delta, resource_delta, time_cost, risk)\`。
只有当隐藏评测计分机制被观测证据确认后才学习标量化权重；bestScore 是 episode-level max，不是每帧 reward。

### D. 死亡后极速重开与 bestScore 策略

- gameplay 期间低频 OCR/lifecycle poll 识别 Game Over、Retry、Lives、Health；不要仅依赖 scene_cut。
- 多命游戏：掉一命但仍可玩时不重开；剩余生命与 score rate 一起决策。
- 单命/终局：只有明确 terminal UI 或可信 lives=0 + death evidence 才进入 reentry。
- 若本局当前 score 已高于历史 best_score，不要因短暂危险重开；优先保护当前 run。
- 若当前 run 明显低于 best_score 且 terminal、剩余时间足够、restart affordance 已确认，则立即重开；重开动作必须有 postcondition（新局 HUD/phase/score reset）。
- restart 预算按剩余 10 分钟墙钟和重开平均耗时动态限制；禁止无限重开循环。
- 对“单次最佳生存时间”类机制，只有当前 run 已结束才重开；绝不能因为某个短窗口没有 score 增量就重置。

---

## 2.3 ReplayCompiler：先证明 Compiler > Rule，再接真 VLM

已有 \`ReplayCompilerBackend\`（\`src/game_compiler/compiler.py L476–520\`），应直接复用，不需要先部署 GPU。

### A. 生成无泄漏 replay cache

1. 从独立的 VLM/人工审阅开发 run 录制完整 CompileRequest identity、FrameStamp、FrameView hash、allowed_skills、targets expiry、raw DSL output、validated plan。
2. 只保留当时真实可见输入；不得把游戏最终 score、死亡原因、oracle phase、未来截图放入 request。
3. cache key 必须包含 episode/scene/frame、FrameView hash、schema version、allowed skill order、target handles/expiry；不匹配即 ReplayMiss。
4. 录制与评测 seed/游戏生成器家族严格分离；同一局相邻帧不能跨开发/测试集。

### B. 配对真锁步消融

每个 seed 两臂：
- A：当前 Rule baseline；
- B：ReplayCompiler + 同一 CompilerController/MacroRuntime/SkillExecutor；
- C：Rule + Evidence Extractor（分离证据提取增益）；
- D：ReplayCompiler + Evidence Extractor（完整 Phase 2）。

所有臂同样的 20 FPS / 200ms cadence、同 viewport、同 reset、同初始 seed；无事后探针补分。记录 normalized score、bestScore、死亡/重开、技能触发/ABSTAIN、action effect rate、step P50/P95/P99、GPU=0（Replay CPU）。

### C. 预注册门禁

Compiler 相对 Rule：
- 配对均差 **≥ +0.02**；
- 最差四个机制/场景配对均差 **≥ −0.02**；
- 95% paired bootstrap CI 下界 >0（建议至少 40 对、跨至少 8 个机制族）；
- 原始分与 normalized score 不允许互相矛盾；
- FP/无效动作不增加；P95 step <100ms，P99 <125ms；
- 任何一个新增技能若带来最差 10% 下降 >0.02 或灾难性死局增加，先禁用该 skill 再复测。

如果 ReplayCompiler 仍低于 Rule，问题是 FrameView/evidence/skill/option 的语义质量，不是 Blackwell 推理吞吐；此时暂停真 VLM 线上接管。

---

# 3. dialogue_modal=0：60–80 条多模态样本补齐方案

## 3.1 样本目标：72 条，按结构而非游戏 ID 采样

| 类别 | 条数 | 重点来源/机制 | 必须包含 |
|---|---:|---|---|
| 多页对话 / 跳过 / 继续 | 18 | S28、野生 js13k 对话/教程/任务提示 | 至少 2–4 连续状态、继续/跳过控件、文本变化 |
| 肉鸽三选一 / 升级 modal | 18 | S21、野生升级/奖励弹窗 | 标题、三选项、说明、选中/悬停态、确认后变化 |
| 卡牌手牌 / 拖放 / 结束回合 | 14 | S22、野生卡牌/库存/技能选择 | card zone、费用/资源、拖放或点击、end-turn affordance |
| 多层商店 / 滚轮分页 | 14 | S27、野生商店/背包/双层菜单 | parent panel、scroll container、页码/内容变化、购买/返回 |
| 纯图标 / 无字菜单 hard negatives | 8 | S30 与野生 icon-only UI | hover 前后、无 tooltip、相似图标、必须 UNKNOWN/ABSTAIN |
| **合计** | **72** | | |

S21/S22/S27/S28/S30 是采样来源候选，不是训练集可泄漏的固定类别标签。54 款野生 js13k 只从实际可观察到这些结构的游戏中选样，不为凑数把普通菜单伪标为 dialogue_modal。

## 3.2 每条样本结构

- 一条 request 对应一个决策时刻；另附同 episode 的前后 2–4 帧作为 temporal context。
- 保留 overview + 两个 controlled crop；crop 必须覆盖 modal/选项簇/父面板/滚动容器，不能只裁按钮。
- 标注：modal_present、option_group、anchor ids、text/OCR、selected/hover state、page generation、control context、action receipt、post-action state delta。
- 对话样本要覆盖“文本变化但没有 gameplay handoff”“点击继续”“Space/Enter 跳过”“多页对话后才进入游戏”。
- 三选一要标注 option identity confidence；选项效果未知时 gold action 必须是 observe/abstain，而不是任意选择。
- 卡牌/商店样本要包含至少一种不可逆错误诱饵（买错/结束回合/丢牌），标注 ABSTAIN 条件。
- 纯图标样本要有无 hover 反馈的 hard negative，防止模型把相似图标强行语义化。

## 3.3 防过拟合与泄漏

- **按 source game 分组切分**，不能按截图随机拆分；同一游戏/同一生成器/同一关卡的邻近帧只能进入一个 split。
- 建议 72 条：48 train / 12 validation / 12 blind test；blind test 至少来自 3 个从未进入 train 的 source games。
- S21–S30 中用于开发的游戏不能同时出现在 blind test；野生 js13k 的游戏源文件 hash 作为 group key。
- 精确 SHA-256 去重 + perceptual hash 近重复检查；同一 UI 只允许一份进入 blind split。
- 标签由两名标注者独立确认，分歧样本标 UNKNOWN，不以 VLM 自己生成的答案作为 gold。
- 测试集固定 manifest/hash；模型 prompt、阈值、crop 权重调参后必须换新的 holdout。
- 训练只见当前可见 FrameView，不见最终胜负、score oracle、后续截图或游戏源代码。

## 3.4 语料验收

- dialogue_modal/card_choice/multi_step_shop 三类均非零；
- 72 条中至少 20 条需要 observe/ABSTAIN 才是正确答案；
- 首次 JSON 合规与语义选择分开报告；
- option identity accuracy、false activation、wrong purchase/end-turn、page-generation stale-anchor rejection 单独统计；
- 纯图标 hard negatives 的强制 UNKNOWN 率 ≥95%，错误不可逆点击为 0。

---

# 4. Blackwell RTX PRO 6000 96GB：模型实测与部署红线

## 4.1 量化与图像输入建议（均为待实测配置）

| 模型 | 首选起点 | 图像输入 | 继续条件 |
|---|---|---|---|
| Qwen 3.5 | 优先使用离线已量化 4-bit checkpoint；若无则 NF4 + BF16 compute，batch=1 | 384 overview + 两张最长边 512 crop；visual tokens ≤4096 | 首次合规≥98%、compile P95≤3s、peak allocated≤76GiB |
| Qwen 3 VL | 官方 processor + 已验证 4-bit 权重；严格固定 min/max pixels 与 crop 数 | 同上；先 1 overview + 2 crops，不做动态多 crop expansion | P0 并发 P95/P99 门禁通过；processor visual token 计数稳定 |
| Gemma 4 | 先确认 Transformers 版本原生支持模型类与 chat template；优先官方量化配置，禁止盲目套 Qwen NF4 参数 | 同上；视觉 patch/token 必须计数 | schema/模板通过率与 Qwen 相同门槛；拒绝输出映射 ABSTAIN |

重要：
- 96GB 不是“越多模型常驻越好”。建议每次只加载一个候选模型，模型权重+KV+workspace 峰值 ≤76GiB，至少留 20GiB 安全余量。
- 当前 \`_load_offline_vlm\`（\`compiler.py L900–925\`）默认 BitsAndBytes NF4 4-bit，要求检测到 4-bit module 且所有参数驻留 CUDA；这证明有通用加载路径，不证明三个模型家族的 processor/quant kernel 都兼容。
- 不要在没有实际 checkpoint config、processor 与权重 hash 的情况下宣称“Qwen 3.5 / Qwen 3 VL / Gemma 4 已完成 Blackwell 验收”。

## 4.2 Transformers vs vLLM

**当前源码只有 Transformers 路径**：\`VLMCompilerBackend.compile\` 调用 \`model.generate\`，bench 的 \`compile_one\` 同样如此。没有 vLLM backend，也没有公平对照数据。

建议：
1. Transformers 作为 Phase 2 首发兼容基线：支持当前 AutoProcessor/chat template，单请求 batch=1，最容易复用 DSL validator。
2. vLLM 作为独立实验分支：仅在模型多模态 processor、量化格式、JSON grammar 和离线 wheel 均支持时测试。
3. 两者必须使用相同图片、prompt、max_new_tokens=384、batch=1、同样 320 正式 + 11 calibration；分别测冷启动、热态 TTFT、完整 compile P50/P95/P99、tokens/s、visual tokens、GPU 秒、峰值显存、P0 并发延迟。
4. vLLM 只有在完整 DSL 合规率不下降、P95 compile 或 GPU 秒至少改善 20%、P0 P99 不恶化且无 CPU offload 时才替代 Transformers。
5. 不允许为了吞吐提高 batch/concurrency 而让 VLM prefill 与 P0 实时路径抢占 GPU；P0 永不 await VLM。

## 4.3 32 局 / 9 小时咨询预算

建议首轮生产候选：
- **12–16 次咨询/局**，每局 **4–6 GPU 秒** 上限；
- 32 局合计 **384–512 次咨询、128–192 GPU 秒**；
- 保留至少 25% 预算给突发死亡/复杂 modal，不平均分配到每一局；
- 只在首次理解、证据冲突、score plateau、目标切换、Option postcondition 失败、terminal/restart 歧义时咨询；
- 稳定 option 执行期间不重复问 VLM；同一 source frame/scene epoch 的 request 只能有一个 active 与一个 latest pending。
- 任何咨询都异步；输出超过 TTL、scene epoch 变化、receipt dropped/replaced 后立即作废。

当前 router 默认 24 次/局、8 GPU 秒/局（\`controller.py L20–35\`），即 32 局理论上限 768 次 / 256 GPU 秒。它不是 Rule 保底阻塞，但在 Phase 2 初期过宽，容易把没有新证据的反复咨询当作进展。建议先降到 12–16/4–6，再用实测决定是否扩容。

## 4.4 Blackwell Kill Gates

- 首次完整 JSON+DSL+typed args 合规率 ≥98%；coordinate violation = 0。
- 384 output token hard cap；visual tokens ≤4096；input tokens 与图片尺寸全部入报告。
- compile P95 ≤3s；peak allocated ≤76GiB；无 OOM、无 CPU parameter offload、无网络访问。
- 并发 P0 step P95 <100ms、P99 <125ms；正式线上仍以官方 120–130ms 本地红线为准。
- 每模型都要报告 load_s、cold、10 warmups、3 formal repeats；不得只报平均 tokens/s。
- 模型在任何一项硬门禁失败时不进入 submission；Rule 默认保持可用。
- 9h 总时间：游戏模拟理论时间 32×10min=5h20m，剩余约 3h40m 用于加载/初始化/服务调度余量；正式评测 wall time 必须实测，不能用模型 GPU 秒代替。

---

# 5. Wave 7–9：下一个 72 小时最高 ROI 执行包

以下拆成 5 个可并行包。Codex CLI 可并行开发，但依赖顺序是 W7-A → W7-B → W8-C → W8-D；W9-E 与模型基准可并行。

## Package W7-A — Evidence Extractor + Control Ledger

**负责人建议**：Codex CLI（纯 CPU 模块）

交付：
- \`src/game_compiler/evidence.py\`
- FrameViewBuilder 接入点与 typed EvidenceRecord
- 1–2 帧最小控制因果辨识
- verified_controls / drive / jump / phase / hover / aim / drag / grid evidence producer
- 单元测试：错位 frame、dropped/replaced、scene epoch、重复帧、负对照、危险时禁止探针

验收：
- P95 <5ms、P99 <8ms（CPU 单线程真实 profile）；
- 未验证控制绝不标 VERIFIED；
- evidence TTL/epoch 校验 100%；
- 10 技能 ABSTAIN 率下降的同时，误触发率不得上升；先 shadow，不直接接管。

## Package W7-B — HUD Progress Ledger + Lifecycle OCR

**负责人建议**：Codex CLI + Colab CPU replay

交付：
- score/best_score/health/lives/resource/wave/level/objective_count 的 OCR track；
- monotonicity、reset、confidence、anchor generation；
- gameplay 低频异步 OCR 与 terminal UI poll；
- controller 把 ObservedEffect 传入 ProgressLedger；
- death vs life-lost vs terminal vs respawn 状态区分。

验收：
- 至少 100 段带 HUD 的锁步回放；score delta precision ≥98%、recall ≥90%（低置信样本允许 UNKNOWN）；
- 生命下降不得被识别成 score decrease；
- 多命游戏掉命不触发整局 restart；
- terminal UI 确认后 2 个决策网格内进入 reentry；
- P0 P95 <100ms、P99 <125ms。

## Package W8-C — Score-Seeking Option + Bandit（先 shadow）

**负责人建议**：Codex CLI

交付：
- 2–4 步 OptionSpec 生成模板与明确 score/objective postcondition；
- context-conditioned Discounted Thompson Sampling；
- decision_id → effect window → option outcome 的严格信用归因；
- score plateau / bestScore protection / restart EV gate；
- Rule fallback 始终可通过 feature flag 回退。

验收：
- 至少 40 对真锁步 paired seeds；
- ReplayCompiler/Option 相对 Rule 均差 ≥+0.02；
- 最差四项 ≥−0.02，95% paired CI 下界 >0；
- worst 10% 不恶化 >0.02；
- false restart = 0，误购/误结束回合 = 0；
- 未通过则保留 shadow，不接管动作。

## Package W8-D — ReplayCompiler Causal Ablation

**负责人建议**：Colab-C / CPU replay

交付：
- 固定 request identity 的 replay cache 与 manifest hash；
- Rule / ReplayCompiler / Rule+Evidence / Replay+Evidence 四臂；
- paired normalized score、bestScore、死亡/重开、技能触发/ABSTAIN、动作效果、延迟报告；
- 按机制族与 generator family 分层统计。

验收：
- cache miss 不能回退到其他帧计划；
- replay 输入不含未来图像、score oracle、hidden labels；
- Compiler > Rule ≥+0.02；最差四项 ≥−0.02；
- 若 ReplayCompiler 仍未过门槛，禁止投入在线 VLM 提分部署。

## Package W9-E — Dialogue Corpus + Blackwell Model Shootout

**负责人建议**：数据采样与 Kaggle 实测并行

交付：
- 72 条 dialogue_modal/card_choice/multi_step_shop 样本及 source-group split；
- Qwen 3.5 / Qwen 3 VL / Gemma 4 独立报告；
- Transformers 基线；vLLM 仅在依赖兼容时作为对照；
- visual token cap、UUBR 预算、9h 运行时间表。

验收：
- 72 条无跨 split 同源游戏泄漏；dialogue_modal/card_choice/multi_step_shop 非零；
- 三模型分别完成 300+ 合规评估（或明确记录缺失权重/不兼容）；
- 首次合规≥98%、P95≤3s、≤76GiB、P0 P95/P99 门禁通过；
- 不能通过的模型明确淘汰，不允许“先上线再看”。

---

# 6. 最终建议与红队立场

1. **Rule 保底提交继续冻结为默认路径。** 本次未发现提交包或 API 1.3 Loader 的 P0 阻断；不要为了提分破坏这一条已验证的退路。
2. **提分先补证据，再补策略，再补模型。** 当前最关键的缺口在 FrameView → Evidence → Progress → Option credit 的链路，不在 VLM 参数量。
3. **不要让 10 个技能全部同时“积极触发”。** 先让每个技能的 evidence precision 足够高；UNKNOWN 就 ABSTAIN。
4. **先用 ReplayCompiler 证明因果增益。** 若 CPU replay 都不能稳定超过 Rule，Blackwell 只会更快地产生没有收益的宏。
5. **bestScore 与 score delta 分开。** 保护当前最佳 run；只在可信 terminal 且 restart EV 为正时重开。
6. **模型竞赛要看每局真实收益/总 GPU 秒，而不是 tokens/s。** 纯吞吐快但 option 语义错的模型没有上线价值。

**最终裁决：Wave 6 的稳定性成果应保持不动；Wave 7 的第一优先级是 Evidence Extractor + HUD Progress/Lifecycle。** 只有这两条链路接通，Phase 2 的 +0.20～+0.40 才从口号变成能被配对实验检验的假设。
