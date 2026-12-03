# Wave 15 Blackwell G4 实机验证、同卡热修与离线提交包

日期：2026-12-03（UTC+8）。模型：`google/gemma-4-26B-A4B-it`，原生 BF16，`max_visual_tokens=4096`，只跑 `real_vlm` 臂。
所有数字均来自 G4 实机 JSON（`runs/g4_stage2_live_vlm/<run>/`，Drive 备份 `mydrive:gga_game_pool/g4_stage2/<run>/`）。

## 结论

最终热修 hotfix2_w15 @ e0bd4de 完成 Wild 14/14 和 Forge 20/20。Wild 平均归一化分 0.1937，较前一版热修提升 0.0075，与关闭 orchestrator 的对照（0.1938）接近。Forge raw 合计仍为 110，策略派发覆盖由 10/20 增至 11/20。经验证的控制为 Wild 0/14、Forge 2/20。

## 1. 会话与环境

- 接手时 `gga-g4-vlm` 已不在服务器上：13:05 `colab-e usage` 显示 0 个分配，余额从 12:23 的 2118.15 CU 降到 2113.02 CU，说明原卡约在 12:48 被回收。该时段未手动停止会话。
- Wave 13.6 基线无法补齐 Forge 三臂：Drive 上的 `stage2_forge_blindspot_gemma_4_26b_a4b_it.json` 与本地 `baseline_w13_6/` 同为 26992 字节，只有 `real_vlm` 20/20；`cpu_compiler`/`rule` 两臂随原 VM 丢失。
- 13:40:27 在 `colab-e` 第 9 次 `new --gpu G4` 拿到新卡（前 8 次 503），同名 `gga-g4-vlm`：`RTX PRO 6000 Blackwell Server Edition`，97887 MiB，cc 12.0，driver 580.82.07，`torch 2.14.1+cu130`，`transformers 5.23.0`。
- 环境全部云端完成（215 s）：Gemma-4 BF16 从 HF 直下到 VM（154 s，2 个 shard，48.07 GiB，0 本地流量），游戏池从 Drive 直拷。模型加载 10.87 s，显存 48.07 GiB，峰值 49.51 GiB。
- 长任务以 `setsid nohup` 在 VM 上脱离内核运行；本地后台每约 150 s 执行一次 `colab-e exec` 心跳并记录进度，全程未出现闲置回收。

## 2. Step 2：提交包运行时文件审计

- 从 `submission/agent.py` 做静态 import 闭包：可达 34 个 `src` 模块，全部在 `RUNTIME_FILES`（45 个文件）里，没有缺失。
- `promotion_gate.py`、`replay_ablation.py`、`src/game_forge/*`、`local_observe.py` 不在运行时闭包内（离线评测工具），不需要进 ZIP。
- 新增 `tests/test_wave15_runtime_closure.py`：闭包中任何不在 `RUNTIME_FILES` 的模块都会让测试失败，防止以后的 wave 漏打包。
- `build_submission_bundle.py --verify-isolated`、`unified_eval_entrypoint.py --verify-zip --expected-mode rule`（`effective_mode=rule`，`runtime_files_count=45`，`step_faults=0`）、`verify_blackwell_preflight.py`（5/5 PASS）在 e6d1524、0dd7a1f、e0bd4de 上都通过。

## 3. 实机运行一览

| 运行 | 代码 | `GGC_ORCHESTRATOR` | Wild 14 局 mean_norm | v2d>0 | fvc 非空 | VLM consults | Forge 20 局 raw 合计 | Forge v2d>0 | 最大 p95 | 错误 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_w13_6` | W13.6 | 关 | 0.1564 | 4/14 | 0/14 | 23 | 194 | 10/20 | 18.61 ms | 0 |
| `upgraded_w15` | e6d1524 | 开 | 0.1629 | 6/14 | 0/14 | 11 | 124 | 0/20 | 19.94 ms | 0 |
| `w15_no_orch`（对照） | e6d1524 | 关 | 0.1938 | 6/14 | 0/14 | 24 | 未跑 | 未跑 | 20.13 ms | 0 |
| hotfix_w15 | 0dd7a1f | 开 | 0.1862 | 5/14 | 0/14 | 13 | 110 | 10/20 | 20.43 ms | 0 |
| hotfix2_w15 | e0bd4de | 开 | 0.1937 | 5/14 | 0/14 | 13 | 110 | 11/20 | 20.91 ms | 0 |

基线其它臂（Wave 13.6，同 14 局）：`rule` 0.1528，`cpu_compiler` 0.1632。所有运行 `agent_errors=0`、`step_faults=0`，每局 298–299 步，p95 远低于 130 ms。
`real_vlm` 臂开启 `GGC_HERO_DISCOVERY=1`、`GGC_V11_PERCEPTION=1`、`GGC_VLM_BRIEF_CONTROLS=1`（与基线一致），表中注明是否再开 `GGC_ORCHESTRATOR=1`。

Wild 逐局（单元格：norm / v2m / v2d / consults）：

| 游戏 | baseline_w13_6 | upgraded_w15 | w15_no_orch | hotfix_w15 | hotfix2_w15 |
|---|---:|---:|---:|---:|---:|
| gauntlet_13c | 0.5000 / 3 / 144 / 3 | 0.5000 / 1 / 61 / 1 | 0.5000 / 3 / 144 / 3 | 0.5000 / 1 / 118 / 1 | 0.5000 / 1 / 119 / 1 |
| sopwith_back | 0.1429 / 2 / 142 / 2 | 0.0000 / 1 / 88 / 1 | 0.0000 / 2 / 114 / 2 | 0.0000 / 1 / 115 / 1 | 0.0000 / 1 / 111 / 1 |
| starship_toggle | 0.3770 / 2 / 0 / 2 | 0.3770 / 1 / 0 / 1 | 0.3770 / 2 / 0 / 2 | 0.3770 / 2 / 0 / 2 | 0.3770 / 2 / 0 / 2 |
| far_from_ground_control | 0.5555 / 1 / 114 / 1 | 0.4555 / 1 / 21 / 1 | 0.5555 / 1 / 93 / 1 | 0.4484 / 0 / 0 / 0 | 0.5539 / 0 / 0 / 0 |
| backspace_figadore | 0.0000 / 1 / 0 / 1 | 0.0000 / 1 / 61 / 1 | 0.0000 / 1 / 125 / 2 | 0.0000 / 1 / 95 / 1 | 0.0000 / 1 / 95 / 1 |
| bridge_the_gap | 0.0000 / 0 / 0 / 0 | 0.0000 / 0 / 0 / 0 | 0.0000 / 0 / 0 / 0 | 0.0000 / 0 / 0 / 0 | 0.0000 / 0 / 0 / 0 |
| captain_katamov | 0.0000 / 2 / 204 / 2 | 0.0000 / 1 / 89 / 1 | 0.0000 / 2 / 203 / 2 | 0.0000 / 1 / 124 / 1 | 0.0000 / 1 / 124 / 1 |
| dive_and_pick | 0.0000 / 2 / 0 / 2 | 0.3333 / 1 / 74 / 1 | 0.6667 / 2 / 190 / 2 | 0.6667 / 1 / 113 / 1 | 0.6667 / 1 / 113 / 1 |
| falling_down | 0.0000 / 2 / 0 / 2 | 0.0000 / 1 / 0 / 1 | 0.0000 / 2 / 0 / 2 | 0.0000 / 1 / 0 / 2 | 0.0000 / 1 / 0 / 2 |
| glitched_15 | 0.0000 / 1 / 0 / 1 | 0.0000 / 0 / 0 / 0 | 0.0000 / 0 / 0 / 1 | 0.0000 / 0 / 0 / 0 | 0.0000 / 0 / 0 / 0 |
| lovely_drive | 0.0000 / 2 / 0 / 2 | 0.0000 / 1 / 0 / 1 | 0.0000 / 2 / 0 / 2 | 0.0000 / 1 / 0 / 1 | 0.0000 / 1 / 0 / 1 |
| pulse | 0.0000 / 2 / 0 / 2 | 0.0000 / 1 / 0 / 1 | 0.0000 / 2 / 0 / 2 | 0.0000 / 1 / 0 / 1 | 0.0000 / 1 / 0 / 1 |
| radius_raid | 0.0000 / 0 / 0 / 0 | 0.0000 / 0 / 0 / 0 | 0.0000 / 0 / 0 / 0 | 0.0000 / 0 / 0 / 0 | 0.0000 / 0 / 0 / 0 |
| terraform | 0.6145 / 3 / 0 / 3 | 0.6145 / 1 / 0 / 1 | 0.6145 / 3 / 0 / 3 | 0.6145 / 2 / 0 / 2 | 0.6145 / 2 / 0 / 2 |

## 4. 诊断与同卡热修

### 4.1 Orchestrator 固定 600 s 时间表让短局 VLM 饥饿（0dd7a1f）

- `MetaSchedulerConfig` 默认 `total_frames=12000`、`bootstrap_end_s=35`，而 `CompetitionOrchestrator` 只在 DISCOVERY/POLICY_SEARCH 阶段放行 VLM 编译。
- 证据：`upgraded_w15` 每局首个 VLM 请求在第 700–1016 帧（中位 720 帧，约 36 s）；关闭 orchestrator 的对照臂中位数为第 64 帧。Forge 600 帧局（30 s）20/20 局 0 次 consult，raw 合计从 194 降到 124。
- 修复：`ChimeraAgent` 在每局首个观测取 `elapsed_s + remaining_s` 作为预算，`fit_config_to_budget()` 把阶段截止和驻留窗口按同一比例压缩。预算未知或不短于 600 s 时配置不变，正式长局行为不变。单测 `tests/test_wave15_budget_aware_schedule.py`（5 个）。
- 同卡复测 `hotfix_w15`：首个 VLM 请求提前到第 72–388 帧，Forge 局重新出现 consult 与 v2d。

### 4.2 `controller.py` 启动恢复路径 `NameError`（0dd7a1f）

- `_observe_recovery` 的安静启动分支调用 `launch_keys()`，但模块没有 import；静止画面上出现可读 OCR 按钮时会抛 `NameError`。`tests/test_wave12_r11_p0_breakthrough.py::test_launch_click_requires_a_current_visual_button` 原本就在报这个错，补 import 后 13/13 通过。本次实机未触发该分支（全部 `faults=0`）。

### 4.3 Bootstrap “uncertain” 粘滞，6/14 wild 游戏整局不受控（e0bd4de）

- 证据：`falling_down`、`glitched_15`、`lovely_drive`、`pulse`、`radius_raid`、`terraform` 的 bootstrap 在 1.4–13.6 s 以 `bootstrap_uncertain=True` 结束，之后整局保持；`bridge_the_gap` 整局 `bootstrap_active=True`。
- 后果：`gameplay_confirmed` 永远不是 TRUE，`may_act=False`，已挂载的 Gemma-4 策略无法派发（例如 `terraform` 基线 v2m=3、v2d=0），证据提取器把 298/299 个样本拒为 `gameplay_unconfirmed`。Forge 中也有 4/20 局（`s27`、`s29`）如此。
- 原有出口只有 UI 逃逸回执，需要屏幕上有菜单；游戏已在运行时没有菜单可逃，代理只能整局观望。
- 修复：控制器在 10 个连续新鲜网格上看到 UI tracker 判定为非阻塞的 live gameplay（置信度 ≥ 0.86），且 OCR 中没有终局、菜单、对话或子菜单文本时，确认交接；`ChimeraAgent` 经既有 `take_recovery_handoff()` 清除 uncertain。单测 `tests/test_wave15_uncertain_live_handoff.py`（3 个）。

最终热修的 Wild 策略派发为 5/14，Forge 为 11/20。两套评测均无错误、无 step fault。Wild 最大 p95 为 20.91 ms，Forge 为 17.266 ms。

### 4.4 未修复：`first_verified_control_frame` 仍为 0/14

- 每局约 300 个证据样本中，`evidence_reject:no_hero` 合计 1997 次（`upgraded_w15`），移动类按键因此没有可测量的位移。
- `GGC_HERO_DISCOVERY=1` 的发现器完成 732 次转移观测，但晋升的 hero 和控制都是 0。它要求所有超出基线的变化像素落在不超过画面 36% 的单个包围框里，多数街机画面有多个运动物体，条件不满足。
- 这属于感知算法问题，而不是接线错误；需要按连通块逐个评估候选的发现器，并配合 Forge 回归测试，本 wave 没有改。

## 5. Bonus：反捷径 CPG 语料

- `build_antishortcut_cpg_eval.py --seed 15`：24 个样本，6 个 family（drift/hop/cell/counter/commit/modal）×6 个 archetype，`corpus_sha256=64a64b3d…`。
- `audit_corpus_shortcuts.py`：颜色捷径 macro-F1 0.0，`candidate_recall_mean=1.0`，`shortcut_resistant=true`。


## 6. 晋升门禁

- `scripts/eval_challenger_promotion.py` 不能直接读取实机 runner 的 JSON（`games` 是字符串列表、Forge 文件只有 `arms`，分别报 `games entries must be objects` 与 `cpg report is missing arm records`）。
- 因此先把每局行转换为 `(game, run)` 报告（Wild 用 runner 的 `normalized_score`；Forge 用目录 `scoring` 的 `floor..reference` 归一化 `raw_best`），再运行门禁。转换脚本只用于本次评测，不进仓库。
本次收口从原始 JSON 核对实机覆盖与得分。晋升门禁未重跑。

## 7. 测试

- 定向测试：orchestrator/恢复/UI/编译器集成相关 84 + 53 个用例全部通过。
- 全量 `unittest discover`（711 个）：5 个失败全部是 wall-clock p95 阈值用例（2 ms、20 ms 等），发生在本机同时跑 WSL 心跳与打包时；单独重跑这 4 个模块 36/36 通过。

## 8. 离线 Kaggle 提交包与 GPU 释放

已确认 VM 完赛标记，从 Drive 同步 hotfix2_w15 并校验 37 个文件一致。随后精确释放 colab-e/gga-g4-vlm，复查该会话已消失。最终提交 ZIP 由 Wave 16–18 在合龙后验收。

## 9. 建议与下一步

Wave 16 在相同评测切分上补齐 Forge 基线，并验证多目标英雄发现与 OptionExecutor。
