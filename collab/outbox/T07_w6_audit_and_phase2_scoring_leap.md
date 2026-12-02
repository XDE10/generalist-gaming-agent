# T07 — Wave 6 全仓红队验收与 Phase 2–3「从稳开局到拿高分」跃迁评审任务书

- **接收方**：ChatGPT 6 Pro（首席架构顾问 / 红队评审）
- **交付路径**：请提交 PR 到 `collab/reviews/R08_6pro_w6_audit_and_scoring_leap.md`（仅新增该评审文档，不改代码与 `data/`）
- **基线提交**：请以 GitHub `XDE10/generalist-gaming-agent` 最新 `main` 为准并在文首注明实际读取到的 commit SHA。

## 1. 当前实测现状（已全部真锁步落盘，见 `docs/PHASE0_TO_3_FINAL_AUDIT.md`）

1. **Phase 0 全部 10 项门禁在 Wave 6 实测 100% PASS**：
   - 官方 4 练习游戏：`4/4 CONFIRMED`（`off_line / asteroid_capitalist / blarglike / cavebots` 全部锁定 `hero`），`396/396` 命中，`outer_p95 = 21.0–56.3 ms`；2,035 决策无 HUD 性能档 **`2,035/2,035 (100.0%)` 命中**、`outer_p95 ≤ 54.85 ms / p99 ≤ 65.44 ms`；
   - 主集 40 对（80 局）：`80/80 ok`、`Idle 0/40`、**`37/40`（120 帧内）/`39/40`（整局）确认**、**`FP = 0/40`**、`3,520/3,520 (100%)` 命中、`p95 = 33.53 ms`、`paired_mean_delta = +0.00701 > 0`、`worst_10% = 0.0`；
   - R06 八项回归：**`8/8 (100%)` 120 帧内全确认、`FP = 0/8`、`uncertain = 0/8`**、`p95 = 21.38 ms`；
   - Grok 10 款新盲区留出游戏 `S21–S30`（40 局零调参）：`40/40 ok`、`17/20` 实际开局、`13/20` 确认、**`FP = 0/20`**；
   - 54 款真实野生 js13k HTML5（`alexchilton/gga-open-jam-games-test-set`）：`53/54 [OK]`、中位 `outer_p95 = 11.2 ms`（最慢 `27.1 ms`），已导出 **320 条正式 + 11 条校准 + 331 张 PNG 真实多模态 VLM 语料**（但 `dialogue_modal = 0`）；
   - 代码与离线提交：168 项单测全绿，`data/` 0 字节改动，全套 10 技能 + R07 Prompt Compiler + Phase 3 合规 `SkillCardStore` 已合入，确定性离线 `submission.zip` 已通过仓库外断网官方 API 1.3 Loader 验收。

2. **当前最大真矛盾（核心瓶颈）**：
   - **“稳、快、不误报、能开局”已经封神，但“开局之后怎么真拿高分”仍严重欠缺！**
   - 实证：`Rule` 在 40 对 18s 短局上的归一化均值仅 `+0.007 ~ +0.016`，且 Wave 2 `HeuristicCompilerBackend` 甚至比 `Rule` 低 `-0.00625`！
   - 原因直觉：① `FrameViewBuilder` 虽已支持 10 技能所需 `drive_evidence / jump_evidence / phase_evidence / hover_evidence / verified_controls` 接口，但在线纯视觉/因果自动填充这些证据字段的模块尚未完整跑通，导致新技能在真实游戏里大多 `ABSTAIN`；② 当前开局后 `Rule` 仍偏保守生存/被动反射，缺乏“目标追逐、收益正反馈强化、死亡快速重开刷最佳分、以及 VLM 编译出带明确得分目标的 2–4 步宏”的闭环；③ 320 条野生语料里 `dialogue_modal = 0`，缺少对话/三选一弹窗的多模态压测样本。

## 2. 请 6 Pro 重点审阅并给出硬核可执行方案的 5 个问题

1. **全仓红队快审（P0/P1/P2 找真雷）**：
   - 审阅 `src/game_compiler/{compiler,controller,dsl,frame_view,macro,progress,router,skill_cards,skills}.py`、`src/chimera_agent.py`、`src/ui_bootstrap.py`、`submission/agent.py`、`scripts/build_submission_bundle.py` 与 `notebooks/ggc_blackwell_bench.ipynb`；
   - 明确指出：**现在是否存在会阻塞首版 Rule 保底提交（Kaggle 9 小时 / 32 局离线运行）或阻塞 Blackwell 三模型实测的真实 bug / 死角？**（按严重度给出 Exact File + Line + Patch 方向，无问题直接给 PASS。）
2. **核心破局：如何把归一化均分从 `+0.01` 拉升到夺冠级 `+0.20 ~ +0.40+`（Phase 2 得分跃迁设计）**：
   - 不靠硬编码任何公开/Forge 游戏，如何用 **通用机制** 打通：
     - (a) **`FrameView` 在线证据自动填充器（Evidence Extractor）**：纯 CPU `< 5 ms` 如何从 `VirtualModState` + `ActionLedger` + `OCR` + `ProgressLedger` 自动填充 `verified_controls`（在线 1–2 帧最小因果探针辨识方向/开火/跳跃/拖拽控制）、`drive_evidence`、`jump_evidence`、`phase_evidence`、`hover_evidence`，让 10 技能从“单测可跑”变成“真实陌生游戏里真能触发且高命中”？
     - (b) **目标与得分梯度驱动（Score-Seeking Gameplay Loop）**：怎样利用 `ProgressLedger` 识别 HUD 单调数值变化（分数/资源/关卡/血量），结合 VLM 编译的 `OptionSpec`（2–4 步宏 + 明确 `postconditions`）与在线小型 Bandit / 信用分配，在 10 分钟单局内快速收敛到**非零、稳定、持续刷高分**的策略，并在死后高效率重开冲 `bestScore`？
     - (c) **为什么 Wave 2 `HeuristicCompiler` 在 `eight` 上比 `Rule` 略低 `-0.006`？** 在真正接入 Blackwell VLM 前，如何用 `ReplayCompiler`（录制的强模型编译结果）在 CPU 上先跑出 `Compiler > Rule` 的因果正增益消融证明？
3. **补齐 320 条野生语料的 `dialogue_modal = 0` 盲区**：
   - 给出从 `S01–S20` + `S21–S30`（特别是 `S21` 三选一升级弹窗、`S22` 卡牌手牌、`S27` 滚轮商店、`S28` 三页对话、`S30` 纯图标）以及 54 款野生 js13k 补充 60–80 条 `dialogue_modal / card_choice / multi_step_shop` 样本的具体采样规则，同时避免测试集过拟合。
4. **Blackwell RTX PRO 6000 96 GB 三模型实测与线上部署红线**：
   - 审阅 `notebooks/ggc_blackwell_bench.ipynb` 与 `scripts/ggc_blackwell_bench.py`，针对 **Qwen 3.5 / Qwen 3 VL / Gemma 4** 在 96 GB 单卡下的量化配置、视觉 token 上限、vLLM vs Transformers 吞吐权衡、以及 32 局 9 小时总时间预算下的 `UUBR` 咨询频率上限，给出具体数值建议与 Kill Gate。
5. **下一个 72 小时最高 ROI 执行排期（可直接拆给 Codex CLI 连续写码 + Colab/Kaggle 实测）**：
   - 给出按优先级排序的 3–5 个可执行开发包（Wave 7–9），每包含清晰验收标准与可证伪门禁。
