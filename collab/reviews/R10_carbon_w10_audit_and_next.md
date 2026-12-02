# R10 — Carbon Wave 10.0 (`de2d79a`) 深度红队审计、直接修复与冲冠路线报告

## 1. 基线与实跑清单

- **审计目标 Commit**：`de2d79abe74990dcf50d90dcee253808cfd6cffd`（Wave 10.0: `Implement Wave 10 CPG safety shield`）
- **PR Rebase 最新 `main` 基线**：`b00fef6`（含 Wave 10.1 `222699d` 及独立未接线 Wave 11 模块 `ce0ca10` / `b00fef6`，与本 PR 8 个核心运行时文件零冲突）
- **本 PR 修改文件清单**（`git diff data/` 严格为空，零 `game_id`/像素/坐标硬编码）：
  - 运行时修复（8 文件）：`src/game_compiler/safety_shield.py`、`src/game_compiler/controller.py`、`src/game_compiler/policy_engine.py`、`src/game_compiler/frame_view.py`、`src/game_compiler/evidence_extractor.py`、`src/game_compiler/skills.py`、`src/neural_virtual_mod.py`、`src/chimera_agent.py`
  - 单测与审计报告（2 文件）：`tests/test_wave10_cpg.py`、`collab/reviews/R10_carbon_w10_audit_and_next.md`
- **离线打包核验（`scripts/build_submission_bundle.py`）**：`RUNTIME_FILES` 已完整包含 `safety_shield.py`、`policy_engine.py`、`evidence_extractor.py`、`identify.py`、`memory.py` 等全部已接线模块并通过 `test_skill_cards_and_submission.py`；`som.py`、`flow_tracker.py`、`behaviors_v3.py`、`attribution.py`、`vlm_server.py` 目前尚未接入 `ChimeraAgent` 在线循环，应在 Wave 10.1/11.0 接线时同步列入 `RUNTIME_FILES`。
- **实跑单测命令与结果**：
  - 基线（`de2d79a`）：`python -m unittest discover -s tests -p "test_*.py"` → `Ran 276 tests — OK (skipped=1)`（`test_wave10_cpg.py`: `16/16`）
  - 修复并 Rebase `b00fef6` 后：`PYTHONPATH=data GGA_ROOT=data python -m unittest discover -s tests -p "test_*.py"` → **`Ran 344 tests in 45.112s — OK (skipped=1)`（343 通过、1 跳过、0 失败；其中 `test_wave10_cpg.py` 22/22 全绿，`test_skill_cards_and_submission.py` 13/13 全绿）**。

---

## 2. Wave 10.0 (`de2d79a`) 逐项红队审计表

| 编号 | 严重度 | 真实 `file:line` (`de2d79a` 基线) | 根因与复现危害 | 本 PR 修复与新增回归单测 | 状态 |
|---|---|---|---|---|---|
| **A1** | **P0** | `src/game_compiler/safety_shield.py:269-285` | `contacts[best] >= ttc + 1/fps` 将候选最优 TTC 与**提案自身 `ttc`** 比较而非被动无输入 `passive_ttc`：当上游已给出最优闪避（如被动 `0.25s` 撞击、提案闪避延后至 `0.45s`），`0.45 >= 0.50` 恒假，**把救命闪避自我否决成 `skip`/`release` 等死**；且开局冷启动 `verified_controls == {}` 时 100% 误杀 `_reflex`/`p0_ttc_dodge` 短脉冲逃逸。 | 新增 `passive_ttc` 基线：仅在 `best_ttc >= max(ttc, passive_ttc) + 1/fps` 时覆写，且当上游短脉冲满足 `ttc >= passive_ttc + 1/fps` 时放行保留。单测：`test_shield_preserves_optimal_upstream_dodge_and_cold_start_escape`。 | **已修复** |
| **A2** | **P0** | `src/game_compiler/safety_shield.py:45, 67-69, 90, 185-193, 271` | 外接圆 `hypot(w,h)` 加 `0.018*min(w,h)` 裕量在贴身/受击无敌帧（如 `S21` `0.7s iframe`）或宽扁矩形下出现初始重叠 `c <= 0`，所有方向 `ttc == 0 <= grid_lead_s`，触发永久 `release`/`skip` 瘫痪；`hero.missed != 0` 致单帧遮挡丢盾；速度 EMA 无下界易锁死在近零。 | 初始重叠时收缩有效半径为 `max(1.0, initial_dist - 1.0)`（贴近仍判 `0` 拦截，远离立得 `inf` 逃逸）；容忍 `hero.missed <= 1`；速度加 `0.25 * nominal_speed` 下界。单测：`test_shield_initial_overlap_allows_escape_and_vetoes_approach`。 | **已修复** |
| **A3** | **P0** | `src/game_compiler/safety_shield.py:98-122, 253, 286`；`src/game_compiler/frame_view.py:30-31, 285-296`；`src/game_compiler/evidence_extractor.py:39` | `not state.reused_picture` 把静态弹窗/卡牌帧误判为不稳定；`click_target` 硬要求 `"mouse" in view.capabilities`，导致无 `controls` 提示词的未知游戏及纯键盘玩法弹三选一（如 `S21`）100% 禁点；`clickable_targets` 漏 `"ui_region"`，且玩法态未将 `ui_rect` 内非 HUD 卡牌/商店文字晋升为 `ocr_button`（抹平 `S21/S22/S26/S27` 增益）。 | `stable` 改为校验 `picture_frame == view.stamp.frame`；`click_target` 对显式 `ocr_button`/`ui_region` 或无先验 `capabilities` 放行；补齐 `"ui_region"` 与 `ui_rect` 内卡牌按钮晋升。单测：`test_gameplay_card_ocr_and_reused_picture_click_gate`。 | **已修复** |
| **A4** | **P0** | `src/game_compiler/controller.py:109-110, 289-296, 375` | `self._online_heuristic` 要求 `isinstance(backend, HeuristicCompilerBackend)`，导致 Kaggle Blackwell 挂载 `VLMCompilerBackend` 时 **`_step_cpg_policy` 100% 不可达（死代码）**！另注：`HIGH` urgency 在 `controller.py:289` 先行返回 `_reflex`（同样经 `SafetyShield` 守护）。 | 改为 `self._cpg_enabled = backend is None or isinstance(backend, (HeuristicCompilerBackend, VLMCompilerBackend))`（排除固定网格确定性桩后端）。单测：`test_vlm_backend_reaches_cpg_and_tracks_telemetry`。 | **已修复** |
| **A5** | **P0** | `src/neural_virtual_mod.py:496-508`；`src/chimera_agent.py:102, 239-247` | `de2d79a` 无条件改写全局 `_compute_hero_and_ttc`，破坏 `mode="rule"` 冻结等价性；未检查径向接近率 `r·v < 0` 导致己方离去子弹贴身帧误报 `t_contact=0` 假 `HIGH` 警报；`chimera_agent.py:242` 用 `dx = ix - hero.x == hero.vx * t` 计算闪避方向，**主角静止时 `dx=0` 永远向右闪进右侧来袭子弹**！ | `NeuralVirtualMod(first_contact_ttc=(mode == "compiler"))` 严格隔离 `mode="rule"`；首次接触分支要求 `r·v < -1e-3`；Compiler 兜底闪避改为背离 `(threat.x - hero.x, threat.y - hero.y)`。单测：`test_rule_mode_ttc_isolation_and_compiler_fallback_dodge_away`。 | **已修复** |
| **A6** | **P1** | `src/game_compiler/controller.py:430-456, 560-567`；`src/game_compiler/policy_engine.py:579, 593` | 撞墙动作 `accepted` 后到截止帧未位移时直接丢弃 `_pending_grid`，`edges[dir]` 永为 `None`，触发 **12,000 帧死磕同一堵墙活锁**；`reused_picture` 导致 `source_frame < stamp.frame` 使 `_grid_position` 失效；567 行重置已学邻边；节点集无上界。 | 截止帧已确认 `accepted` 且停在原节点时记录自环 `edges[dir] = origin.node`；查询允许复用帧、到达判定要求新帧；保留已有邻边并将 `_grid_edges` / `visited` 封顶 512。单测：`test_blocked_grid_self_loop_and_turn_based_drag_schema`。 | **已修复** |
| **A7** | **P1** | `src/game_compiler/policy_engine.py:662-670`；`src/game_compiler/skills.py:62-65`；`src/game_compiler/controller.py:472, 486, 610`；`src/game_compiler/safety_shield.py:137-148, 257` | `exec_turn_based` 产出非法 `drag` 参数 `x0,y0,x1,y1`（官方协议为 `x,y,x2,y2`）必被 `validate` 拒单；`program_lease` 排除 `"drag"`；`!can_preserve_inputs` 时放漏 `skip`；`UNKNOWN` 下点击租约上限 `2` 截断带指针移动的 3 帧点击；`_schedule` 漏算 `wait(release_inputs=True)`。 | `drag` 对齐官方 `x,y,x2,y2` 并纳入 `program_lease`；`!can_preserve_inputs` 时禁止 `skip`；点击租约对齐 `_SHORT_PULSE_FRAMES=3`；修正 `wait(release_inputs=True)` 释放帧与贴边距离平局决胜。单测同上。 | **已修复** |
| **A8** | **P1** | `src/game_compiler/controller.py:467-468, 578, 625, 670` | `hud_slope` 硬编码 `0.0`；`record_action` 仅对 `cpg:` 校验 `gga.protocol.validate`；缺少 `shield_veto` 原因与 `verified_controls` 首帧遥测。经全局核查：`TriState` 三态访问器已无裸布尔混比，`reset_for_new_game` 跨 32 局无残留（F13 通过）。 | 从近期 `score_delta` 实算 `hud_slope`；全提案统一过 `validate` 计账；新增 `shield_veto:<reason>` 与 `first_verified_control_frame` 遥测并随新局清零。 | **已修复** |
| **A9** | **P1** | `scripts/build_submission_bundle.py:22-50` | 核查离线提交包：Wave 10.0 所有在线依赖均在 `RUNTIME_FILES` 中，断网打包单测全绿；后续 `ce0ca10`/`b00fef6` 新增文件暂未 import，切勿漏配。 | 打包单测实跑通过；在 §4 明确 Wave 10.1/11 接线时的 `RUNTIME_FILES` 准入红线。 | **已核验** |
| **A10** | **P2** | `tests/test_wave10_cpg.py:34-64`；`src/chimera_agent.py:118-120` | 原单测直接手造 `FrameView` 绕过了 `FrameViewBuilder`、`reused_picture`、`VLMCompilerBackend`、冷启动空控制集与初始圆重叠；`OnlineCausalIdentifier` / `BestScoreRunManager` 仍为未接线空壳。 | 补齐上述 6 组真实链路回归单测；空壳模块严守克制边界留待 Wave 11/12 接线。 | **单测已补齐** |

---

## 3. 双 Colab 实测放行判定：**GO（合入本 PR 后立即放行）**

- **结论**：原始 `de2d79a` 为 **NO-GO**（存在 `SafetyShield` 自否决闪避、静态画面禁点抹平 `S21/S22/S26` 增益、静止主角反向撞子弹三大必翻车 P0）；**合入本 PR 后明确判定为 `GO`**，可立即并行启动：
  1. **`colab-a (0.57 CU)`**：`eight` 1200f 四臂对照（`Rule` / 原 W9 / W10 `GGC_DISABLE_CPG=1` / W10 修复版）+ `blindspot S21–S30` 600f；
  2. **`colab-c (1.60 CU)`**：25 款带校准计分器的野生 `js13k`（`open_js13k_54/tools/extra_games_score.py`）`Rule vs Wave 10` 2400f 配对大考。
- **批跑脚本建议额外采集的精确遥测字段**（直接从每局结束时的 `agent.compiler.stats()` 导出）：
  - `cpg_dispatched`、`proposals_dispatched`、`cpg_lease_rejected`、`cpg_compiles`
  - `first_verified_control_frame`（诊断开局多少帧拿到首个实证按键，`-1` 表示整局未拿到！）
  - 所有以 `shield_veto:` 与 `lease_reject:` 开头的动态计数键（如 `shield_veto:safety_shield_evade`、`shield_veto:safety_shield_release`、`shield_veto:unknown_risk_click_blocked`）
  - 重点验收哨兵：`Rule` 臂相对历史基线零漂移；`S21 > 6`（突破首轮三选一）、`S26 > 0`（成功发球续命）。

---

## 4. 下一步冲顶路线建议（Wave 10.1 → 11.0 → 12.0）与三大未解盲区

### 4.1 Wave 10.1：Blackwell 96 GB 首次真卡选型与 `compiler.py` 最小双 Schema 接线
1. **三模型 × 48 分层样本 × Plain/SoM 一次定胜负矩阵（共 288 次推理）**：
   - 将 48 个离线样本按 `evade (16)` / `advance-collect (16)` / `modal-turn-based (16)` 分层，固定同一 `verified_controls` 与 `max_new_tokens=256`，直接用刚合入的 `--cpg-eval` 对齐评测 4 个硬指标：**① JSON+Schema 合法率 ≥ 92%；② 未验证按键幻觉率 = 0%；③ 语义动作一致率（尤其 modal 点击目标 ID 命中率 SoM vs Plain）；④ 单次编译 P95 `< 1.5 s` 且常驻显存 `< 28 GB`**。
2. **`compiler.py` 最小干净双 Schema 接口**：
   - 不推翻现有 `AsyncCompilerWorker`，仅在 `AsyncCompilerWorker._compile`（`src/game_compiler/compiler.py:380`）增加分支：若解析 JSON 含 `"schema": "ggc_policy_v2"`，调用 `validate_policy_spec` 产出带 `FrameStamp` 租约的 `CompiledPolicyArtifact`，由 `CompilerController` 在匹配的 `(episode_epoch, scene_epoch)` 内挂载至 `self._vlm_policy`（优先级高于 `compile_heuristic_policy`，场景切换即失效）；否则自动回退 `ggc_dsl_v1` 短宏。接线同时将 `src/game_compiler/som.py` 与 `vlm_server.py` 加入 `RUNTIME_FILES`。

### 4.2 Wave 11.0：独立新模块的在线闭环接线顺序与硬 Kill Gate
`main` 最新提交（`ce0ca10`/`b00fef6`）已合入独立的 `flow_tracker.py`、`behaviors_v3.py`、`attribution.py`、`vlm_server.py`，但**尚未接入 `CompilerController` 主循环**。切忌一次性全开，必须按以下 3 步增量接线并过单步 Kill Gate：
1. **Step 1（子进程 VLM 隔离 `vlm_server.py`）**：先替换同进程后台线程推理，彻底消除 GIL 争抢（验收红线：主循环 `step` P95 `< 45 ms`，远低于 `130 ms` 下网格红线）。
2. **Step 2（CPG v3 行为基元 `behaviors_v3.py`）**：仅在 `verified_controls` 已覆盖对应轴/鼠标时启用 8 向合成、指针瞄准拖拽与 50 ms 提前量脉冲。
3. **Step 3（2–5 Hz 稀疏光流 `flow_tracker.py`）**：每 4 帧（决策网格帧）跑一次前景航道/背景速度估计，馈入 `evidence_extractor` 与 `SafetyShield`。
- **统一 Kill Gate（25 款野生 `js13k` 配对基准）**：净胜局数 **`≥ +4`（或配对 Wilcoxon `p < 0.05`）**、Blindspot `S21–S30` 零退化、P0 CPU P95 `< 15 ms`。不达标的特性立即环境变量熔断，绝不带病进 Kaggle 提交包。

### 4.3 Wave 12.0：跨重开因果记忆持久化与 32 局预算调度
- 在 `ChimeraAgent.step` 中打通同一款游戏死亡重开（`episode_epoch` 不变、`run_index` 递增）时的 `GameMemory.verified_controls` 与 `grid_edges` 继承，省去第 2–N 条命前 15 秒的重复按键试探；仅在 `new_game`（`episode_epoch` 递增）时彻底清空，严守 F13。

### 4.4 三方（Codex / 6 Pro / Opus 5.5）均未彻底打透的 3 个致命盲区
1. **滚屏游戏 `verified_controls` 永久零产出死锁（头号隐形杀手！）**：
   - 真实代码 `src/game_compiler/evidence_extractor.py:78, 270, 338` 将全部按键因果取证强绑定在 `camera_still`（`camera_speed < 0.045`）上！这意味着任何自动横版跑酷、纵向弹幕射击或镜头紧随主角移动的游戏，**在整整 12,000 帧内 `first_verified_control_frame` 永远为空**，CPG 100% 弃权！**解法**：在 `evidence_extractor` 中引入背景速度补偿位移 `(Δhero_x - bg_vx, Δhero_y - bg_vy)`，只要背景平移一致性高（`camera_confidence >= 0.7`）即可完成按键实证。
2. **无数字 HUD / 关卡结算型游戏的零梯度盲区**：
   - 即使刚合入 `attribution.py`，底层进度源仍高度依赖 OCR 数字跳变；对于纯生存波次、推箱解谜、迷宫寻路等中途无数字加分的游戏，`hud_slope == 0` 会让策略误判“无进展”反复切换动作。需把**新网格节点开拓率（frontier expansion）与威胁安全清除数**纳入无 HUD 时的稠密替代进展信号。
3. **32 局 × 10 分钟断网长跑的编译风暴与重置雪崩**：
   - 在高频 `scene_cut` 游戏（如快节奏死而复生街机）中，每次 `scene_epoch` 跳变若立即触发 VLM 重编译，不仅挤占 GPU 预算还会造成策略抖动。必须按单局设置**编译冷却窗（如 `≥ 60 frames`）与跨 `scene_epoch` 布局指纹缓存**，相同视觉布局直接秒级命中已编译 `PolicySpec`。
