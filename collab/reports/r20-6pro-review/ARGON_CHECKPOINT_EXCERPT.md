---

### 第一优先｜Commit 1：三对齐只读审计校准 + 下发链保护与实时局无伤验收

* **目标**：确保 PR #17 的“OCR 开局恢复 + 短暂队列保护”与 PR #18 的“只读审计 + `reload` 恢复”在稳定复现“动作送达 $\rightarrow$ 实际效果”的同时，对实时动作局 (`s21_survivor_draft`) 零伤害；并将只读审计的探测阈值锚定在人工标注真值上。
* **最短代码路径与责任模块**：
  * **PR #18 侧**：`references/gga-0388-stateful-coach/agent.ipynb` Cell 14 (`AuditTracker`) 与 Cell 18（仅记录日志，不改动作输出）。
  * **PR #17 侧**：`src/game_compiler/controller.py`（在 `CompilerController.tick` 中为每次 `POLICY_ACCEPTED` 增加全生命周期终态追踪字段 `accepted_policy_fate`，并把短暂队列保护的持续上限锁定为 `<= 4` 格 = `0.8s`，一旦 `st.ttc_alerts` 非空或 `st.motion_ratio >= 0.015` 立即毫秒级解除队列保护，保证实时局闪避零延迟）。
* **独立开关**：
  * `GGA_AUDIT_READONLY=1`（开启三对齐只读审计日志，默认 `1`，零动作干预）；
  * `GGC_QUEUE_PROTECT_MAX_GRIDS=4`（PR #17 短暂队列保护上限，设为 `0` 即完全退回无保护基线）。
* **核心实现逻辑（三对齐归因门 & 禁止中途截断）**：
  ```python
  def evaluate_completed_program_readonly(obs, pre_snap, post_snap, receipt, program_left_s, bg_model):
      # 铁律 1: 禁止在长程序执行中途 (program_left_s > 0) 截断动作或提前下结论！
      if program_left_s > 0.0:
          return "IN_PROGRESS_HOLD"
      # 铁律 2: 三对齐检查 (1. 唯一回执已接受; 2. 响应窗口完整; 3. 视图 epoch 与 crop_box 一致)
      if not receipt.get("accepted") or receipt.get("dropped"):
          return "UNATTRIBUTABLE_NOT_ACCEPTED"
      if (
          post_snap.scene_epoch != pre_snap.scene_epoch
          or post_snap.crop_box != pre_snap.crop_box
          or post_snap.overlapping_inputs_count != 1
      ):
          return "INSUFFICIENT_EVIDENCE_VIEW_OR_OVERLAP"
      if not bg_model.is_calibrated(min_noop_samples=3):
          return "INSUFFICIENT_EVIDENCE_NO_BG_BASELINE"
      # 扣除同场景 no-op 背景动效分布 (95% 分位阈值)
      net_effect_score = compute_net_causal_delta(pre_snap, post_snap, receipt["action"], bg_model)
      return "ATTRIBUTABLE_EFFECT" if net_effect_score >= bg_model.tau_effect else "NO_EFFECT"
  ```
* **CPU 测法与人工标注校准协议**：
  1. 从现有本地归档的 `331` 张 PNG 与 `56` 条 Forge trace 中抽取 **120 个已送达动作的前后帧窗口**（分层抽样：短点击 25 个、持续方向键 25 个、延迟动画效果 20 个、含 NPC/粒子背景动效的 `no-op` 25 个、撞墙/死区点击 25 个）；
  2. 人工盲标三分类真值 `{ATTRIBUTABLE_EFFECT, NO_EFFECT, INSUFFICIENT_EVIDENCE}`；
  3. 在 CPU 上扫描 `tau_effect` 阈值：要求对人工标注的 `ATTRIBUTABLE_EFFECT` 样本**召回率（Recall）$\ge 95\%$**（宁可把模糊样本标为 `INSUFFICIENT_EVIDENCE`，也绝不把真实微弱有效动作错标为 `NO_EFFECT`）。
* **消融与停止条件**：
  * **消融**：在 `s21_survivor_draft` (`seed=42`, 600s) 上对比 `GGC_QUEUE_PROTECT_MAX_GRIDS=4` vs `0`（PR #17）及 `GGA_AUDIT_READONLY=1` vs `0`（PR #18）。
  * **停止条件**：① 若只读审计对 120 个人工标注窗口的 `ATTRIBUTABLE_EFFECT` 召回率 `< 88%` 或把 $>20\%$ 的纯 NPC/粒子 `no-op` 误判为玩家动作效果，**立即停止将其接入任何下游策略**，先修 `bg_model` 掩码；② 若短暂队列保护导致 `s21_survivor_draft` 原始分下跌 $> 5\%$（即 `< 2055`），立即将队列保护触发条件收紧为“仅当过去 5 格 `ttc_alerts` 全空且 `hero_visible == False` 时启用”。

---

### 第二优先｜Commit 2：开发层反事实检查点采集器与动作效果判别器

* **目标**：复用官方 lockstep 与现有 `source_teacher`，在 5 类高价值失败/交接窗口上做“同检查点多候选 + 匹配 `no-op` 对照 + 重复回放”的反事实采集，建立高纯度动作效果判别数据集。
* **核心技术裁决：为什么优先做“动作效果判别 + 合法候选重排序”，而不做“Coach 触发预测”？**

| 评估维度 | ① 动作效果判别 (`Action-Effect Discriminator`) | ② 合法候选动作排序 (`Candidate Action Re-ranking`) | ③ Coach 触发预测 (`Coach Trigger Prediction`) |
| :--- | :--- | :--- | :--- |
| **因果标签可得性** | **极高（直接可测）**：在同一检查点回放动作 $a$ 与等长 `no-op`，两者在窗口结束时的净差分 + `source_teacher` 内部状态变化即为 100% 干净的二元/三元因果标签。 | **高（由①直接导出）**：同一检查点下 4 个合法候选动作的 `attributable_effect` 与 teacher 进度增量天然构成 pairwise 排序标签。 | **极低（长程信度分配病态）**：此刻调不调 Coach 的收益取决于 3–10 秒后 Coach 写出的代码质量与后续数十步环境演变，几千条样本极易拟合到伪相关噪声。 |
| **解决当前断点的直接性** | 直接解决 `s22` (683 动作得 0.0171) 与 `s23` (736 动作无控制器) 中 **大量动作反复打在 `NO_EFFECT` 死区** 的头号痛点。 | 在不越权造新动作的前提下，当首选动作被判为 `NO_EFFECT` 时立即将次优有效候选顶上来。 | PR #17 的零咨询是确定性门控 bug（修 `router.py` 即可），PR #18 的定时+事件重规划已够用，无需用黑盒模型预测触发。 |
| **可接受 vs 不可接受的误判类型** | • **可接受误判（False Positive：把 `NO_EFFECT` 标为 `UNKNOWN/EFFECT`）**：仅多试 1 次（耗时 0.2–0.4s），无锁死风险。<br>• **不可接受误判（False Negative：把唯一有效动作判为 `NO_EFFECT` 封杀）**：会锁死通关路径！因此必须设计为**只做冷却期软降权，不做硬屏蔽**。 | • **可接受误判**：将两个同样有效的探索动作次序颠倒。<br>• **不可接受误判**：把 `skip` 排在所有未尝试合法动作之前导致躺平。 | • **不可接受误判**：在实时危局中漏触发导致暴死，或在静态局高频误触发占满 `MAXREQ=2` 拖垮 Actor。 |

* **最短代码路径与责任模块**：
  * 复用 `src/game_forge/lockstep_adapter.py`、`src/game_forge/source_teacher.py`、`src/game_forge/source_teacher_adapters.py`，扩展 `scripts/collect_source_teacher_data.py`（新增 `--mode counterfactual_checkpoints`）。
* **独立开关**：`GGC_COLLECT_COUNTERFACTUAL=1`（仅在离线 CPU 数据采集作业中开启，正式提交镜像中完全不加载）。
* **5 类目标检查点（Checkpoints）自动锚定规则**：
  从真实运行轨迹中，每个 `(game, seed)` 自动挑出最多 **4 个检查点**：
  1. `CP_GATE_STALL`：处于门控状态 (`bootstrap_uncertain`) 或开局前 25 秒尚未出现首次有效输入；
  2. `CP_PRE_FIRST_EFFECT`：首次确认有效动作 (`first_attributable_effect`) 发生前的 3–5 格窗口；
  3. `CP_REPEATED_NO_EFFECT`：同一动作或交替动作连续 $\ge 3$ 次被只读审计判定为 `NO_EFFECT` 的时刻；
  4. `CP_CONTROLLER_HANDOFF`：Coach 新策略刚 `POLICY_ACCEPTED` 或 `control(s)` 刚挂载/刚卸载交接的格点；
  5. `CP_POST_PRIME_FAIL`：准备动作（如点击选牌、移动到箱子旁、打开子面板）已引起局部视觉变化，但紧接着下一步动作失败或无进展的窗口。
* **同检查点反事实分支协议（含短点击、持续键、延迟效果与背景动效剥离）**：
  在每个检查点 $C_i$ 保存浏览器/环境快照（或通过确定性 seed + 前缀输入序列重放到 $C_i$ Frame $F_0$）：
  1. **分支构造（最多 4 个合法候选 + 1 个匹配 `no-op`）**：
     * `Branch 0 (Matched No-Op)`：连续发送 `skip` 持续 $H = 12$ 帧（`3` 个决策格 = `0.6s`，用于捕获延迟动画与 NPC/粒子背景动效轨迹 $\{F_1^{\text{noop}}, F_2^{\text{noop}}, F_3^{\text{noop}}\}$）；
     * `Branch 1..4 (Legal Candidates)`：从当前 `obs.info["controls"]` 声明的合法动作集中抽取最多 4 个不同模态候选（例如：① 短点击显著 UI/实体目标 `click(x,y)`；② 持续按键 `sequence(key, hold=4..8 frames)`；③ 主交互键 `press_key(Space/Enter)`；④ 备选方向/拖拽动作），同样观测后续 `3` 个决策格 $\{F_1^{(a)}, F_2^{(a)}, F_3^{(a)}\}$（兼顾立即响应 $t+1$ 与延迟效果 $t+3$）。
  2. **重放一致性校验与 `unknown` 隔离**：
     * 对 `Branch 0 (No-Op)` 和产生变化的候选分支执行 $R=2$ 次独立重放（若第 1、2 次重放的帧特征与 teacher 状态一致，即 `replay_consistent=True`，不再跑第 3 次；若存在非确定性抖动，跑第 $R=3$ 次）；
     * **凡是重放不能复现 (`replay_consistent=False`)、或候选分支与 `No-Op` 分支的差异落在非确定性随机背景波动带内、或无法从快照精确重放的样本，一律打标为 `label = "unknown"`，严禁进入正负训练集！**
* **CPU 测法、消融与停止条件**：
  * **CPU 测法**：在 4 款 `replicated_dev` 代表局（涵盖卡牌 `S39_relic_draft`、网格 `13th_floor`、平台 `dank_tomb`、街机 `shrubnaut`）上跑通 `collect_source_teacher_data.py --mode counterfactual_checkpoints`，检查快照恢复成功率、5 分支对齐率与 `unknown` 过滤率。
  * **停止条件**：若在开发集上超过 `45%` 的检查点因浏览器随机数/时间戳无法确定性重放（`unknown > 45%`），立即在 `lockstep_adapter.py` 中注入固定 `Math.random` seed 与虚拟 `performance.now()` 锁步钩子后再继续大规模采集。

---
