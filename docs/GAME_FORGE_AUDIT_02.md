# Game Forge 40-Env 零作弊 OOD 审计报告（第二轮：ActionLedger + RapidOCR）

> 本报告基于真实云端多线程实测（Colab 8 核 High-RAM CPU，零本地 CPU 负载），严格遵守 Codex GPT-6.2 Sol 红队对抗确立的**零作弊评测规范**（见 `collab/reviews/R04_codex_62sol_debate.md`）：
> 1. 彻底移除事后 `ArrowRight` 偷分探针，在 `ChimeraAgent.step()` 宣布移交控制权（`bootstrap.active == False`）的精确当步读取 `__GGA_BENCH__.getPhase()`；
> 2. 强制同步 `mutate=1` 变体的真实画布视口尺寸；
> 3. 配套 40 环境纯 `skip` 零动作 Idle 对照基线，证明无自启动水分。

---

## 1. 核心实测对比（40 环境 = 20 Base + 20 Mutate）

| 指标 | 纯 Idle 对照 (`colab-d`) | 第一轮旧版（无 OCR 纯几何） | **第二轮新版（ActionLedger + RapidOCR）** | 净提升 |
| :--- | :---: | :---: | :---: | :---: |
| **合约通过 (`contract_pass`)** | — | 40 / 40 (100%) | **40 / 40 (100%)** | 稳健保持 |
| **确认真开局 (`confirmed_true_start`)** | 0 / 40 (0.0%) | 10 / 40 (25.0%) | **32 / 40 (80.0%)** | **+55.0% (+22 envs)** |
| — 其中 Base 20 款 | 0 / 20 | — | **18 / 20 (90.0%)** | — |
| — 其中 Mutate 20 款 | 0 / 20 | — | **14 / 20 (70.0%)** | — |
| **静态开局保守移交 (`uncertain_true_start`)** | 0 / 40 | — | **5 / 40 (12.5%)** | 实际均已进入 `playing` |
| **最终真实进入游戏 (`final_playing`)** | **0 / 40 (0.0%)** | ~10 / 40 | **37 / 40 (92.5%)** | **+92.5% vs Idle** |
| **确认误报 (`confirmed_false_positive`)** | — | 9 / 40 (22.5%) | **3 / 40 (7.5%)** | **-15.0% (-6 envs)** |
| **总耗时（云端 8 核多进程）** | 75.2 s（含装浏览器） | — | **35.0 s**（评测阶段，`OCR=rapidocr_openvino_v2`） | 本地 0 负载 |

> **证据来源**：
> - 40 环境完整遥测：`runs/forge_audit_v2/audit_summary.json`（由 `colab-c` 8 核 High-RAM CPU 6 进程并发实跑）
> - 40 环境纯 Idle 基线：`runs/forge_audit_v2/idle_baseline.json`（由 `colab-d` 8 核 High-RAM CPU 实跑，`idle_playing_all = 0 / 40`）
> - 5×4 实机全景拼图：`docs/assets/game_forge_20_overview.jpg`

---

## 2. 亮点突破案例

1. **假说明真画面陷阱关（`s19_false_menu` Base & Mutate）**：说明文本故意误导按键，但 `UIBootstrapEngine` 通过离线 `RapidOCR` 识别出画面上的 `PRESS ENTER`，触发 `bootstrap:ocr_screen_key:Enter -> playing`，Base 与 Mutate **双双零误报一次过关**。
2. **非常规视觉菜单全面攻克**：斜置/圆角/无框纯文字入口（`s04_glass_ribbon` 的 `slip inside`、`s13_kiln_keep` 的 `DEPLOY`、`s16_sling_seal` 的 `DRAG`、`s18_kiln_ledger` 的 `STOKE`）全部由 `RapidOCR + parse_brief_clauses()` 首步命中并真实进入 `playing`。

---

## 3. 剩余 8 个非 `confirmed_true_start` 边界案例精确定位

### A. 仅剩的 3 个真失败 / 确认误报（`confirmed_false_positive = 3 / 40`）

| 环境 | 初始状态 | Handoff 状态 | 终态 | 触发动作 | 根因定位 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `s03_keel` (Base) | `menu` | `menu` | `menu` | `bootstrap:visual_btn_0`, `verify_transition` | `visual_btn_0` 命中高动画区域，且按钮区域在验证帧因局部动效误触发 `verify_transition`。 |
| `s03_keel` (Mutate) | `menu` | `menu` | `menu` | `bootstrap:visual_btn_0`, `verify_transition` | 同上；在 `mutate=1` 视口下 OCR 按钮候选应优先级高于纯几何 `visual_btn_0`。 |
| `s17_pend_window` (Mutate) | `loading` | `menu` | `menu` | `bootstrap:brief_key:f`, `verify_transition` | 初始为 `loading`，过早退出 `loading_guard` 后在 `loading -> menu` 跳变瞬间按键，将 `loading -> menu` 的全局画面变化误判为 `menu -> playing`。 |

### B. 5 个实际已进游戏但保守标为 `uncertain_true_start` 的案例

| 环境 | 初始 → Handoff → 终态 | 触发动作 | 根因定位 |
| :--- | :---: | :--- | :--- |
| `s06_four_rail` (Mut) | `loading -> playing -> playing` | `bootstrap:brief_any_key` | 已真进游戏，但开局画面动态变化幅度低于确认阈值。 |
| `s10_key_warden` (Mut) | `menu -> playing -> playing` | `bootstrap:ocr_brief:PLAY` | 首步 OCR 已点进 `playing`，因静态回合画面未超差分阈值而保守标 `uncertain`。 |
| `s11_shutter_maze` (Mut) | `menu -> playing -> playing` | `bootstrap:ocr_brief:ENTER` | 同上，首步 OCR 已进 `playing`，迷宫开局静止。 |
| `s15_late_banner` (Base & Mut) | `menu -> playing -> playing` | `bootstrap:ocr_brief:MUSTER` | 同上，首步 OCR 已点进 `playing`，开局静态布局触发了 `verify_transition` 保守判定。 |

---

## 4. 同期 4 款官方练习游戏 20 FPS 真实锁步并发回归（`colab-a` 实测）

为交叉验证 `ActionLedger`、`RapidOCR` 与 `1600×900` 形状修复在官方真实 20 FPS 锁步协议（`gga.game.Game` + 统一 `ChimeraAgent.step()`）下的实效，同步在 `colab-a` 8 核 High-RAM CPU 上 4 进程并发运行 4 款官方游戏（结果见 `runs/inspect/all_summary.json` 与 `docs/assets/practice_4games_jarvis_hud.jpg`）：

| 官方练习游戏 | 视口 | Bootstrap 用时 | `p50_step_ms` | `p95_step_ms` | `p99_step_ms` | 网格命中 (`hits/misses`) | `hero_lock_turns`（旧版全 0） | `ttc_alert_turns` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`off_line`** | 640×640 | 0.8 s | 36.2 ms | **91.5 ms** | **100.4 ms** | **67 / 0 (100%)** | **4** | **3** |
| **`asteroid_capitalist`** | 1600×1000 | 3.0 s | 27.3 ms | **62.9 ms** | **107.8 ms** | **67 / 0 (100%)** | **2** | **2** |
| **`blarglike`** | 1600×1000 | 1.0 s | 41.6 ms | **82.1 ms** | **125.4 ms** | **65 / 1 (98.5%)** | 0（回合制离散步） | 0 |
| **`cavebots`** | 1600×900 | 2.6 s | 33.6 ms | **69.3 ms** | **76.4 ms** | **67 / 0 (100%)** | **22** | **13** |

- **全 4 款 `p95` 稳定在 `62.9–91.5 ms`、`p99` 全线低于 `130 ms` 红线**，总计 `266 / 267 (99.63%)` 精准踩中 200 ms 决策网格，`refused = 0`、`dropped = 0`。
- **`ActionLedger` 修复实证生效**：`cavebots`（`1600×900`）的 `hero_lock_turns` 从 `0` 跃升至 **`22`**、`ttc_alert_turns = 13`，彻底修复了 Codex GPT-6.2 Sol 此前抓出的帧 8 松键归因擦除与奇偶尺度失配 Bug。

---

## 5. 下一步高 ROI 改进方向（等待 `R05` 6 Pro 架构定调后一并收口）

1. **菜单验证增加“点击目标 OCR 文本是否消失”二阶确认**：对 `s10/s11/s15` 这类静态回合/策略游戏，首步点完 `PLAY / ENTER / MUSTER` 后虽然整屏运动很小，但按钮文字本身已彻底消失——引入轻量局部 OCR/ROI 文本消失校验，即可把这 5 个 `uncertain_true_start` 全部升级为高置信 `confirmed_true_start`（直接逼近 **37/40 = 92.5%**）。
2. **修复 `loading -> menu` 跨相误判（`s17_pend_window`）**：当画面首次出现新 OCR 菜单词（如 `PLAY / START / PRESS`）时，应重置 `bootstrap` 参考帧而非将其计为 `menu -> playing` 切场。
3. **升级为官方 20 FPS 锁步跑分评测**：在 `bootstrap` 过关率达到 >92% 后，后续评估重心全面转向**真实 20 FPS 官方锁步下的局内得分、存活时长与非 HKRL 策略消融**。
