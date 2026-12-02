# OPUS55 · Wave 9 冠军级升级蓝图（GARC / ChimeraAgent）

> **基线**：main@2cce369 内联源码片段 + Wave 7（`632e168`）/ Wave 8（`bca9a45`）Colab 双 16 核真锁步实测 + ChatGPT R08 审计。
> **标注**：`[代码实证]` = 内联片段或常量清单中直接可见（本轮未从磁盘重读；若 `bca9a45` 已改动这些行，以 W9.0 漏斗遥测为准）；`[第一性原理升级提案]` = 设计提案；`[待实测假设]` = 需要实测确认的推断。文中实测数字均引自用户提供的 Colab 结果。

---

## 0. 结论先行

1. **Wave 8 的 0 分来自输出类型错配，调参修不好。** 编译器产出的是"绑定某一帧证据、靠事实验证才能完成的 2–4 步短宏"。线上环境里，证据到达时几乎总已过期，事实大多是 UNKNOWN，动作效果测不到。三者叠加后，漏斗每一层都接近 0。
2. **漏斗全修好也只有约 4.3% 控制占空比**：16 次编译 × 4 步 × 8 帧 ÷ 12,000 帧。95% 以上的帧仍由 Rule 控制，所以 `compiler_vs_rule ≡ 0` 是结构必然。
3. **360f 评测有地板效应。** 18 秒内大多数游戏两臂都是 0 分，差值恒为 0。从 Wave 9 起，主评测必须 ≥ 2,400f。
4. **跃迁方向是编译型策略图（CPG）。** VLM 每局只编译 6–12 次"策略规格"（实体角色 + 行为节点 + 转移条件 + 参数），P0 每个决策网格用 1–3 ms 闭环执行。控制辨识与得分归因交给在线因果探针（不依赖 VLM）。Rule 作为在线 bandit 的 0 号臂兜底，保证不倒退。
5. **Wave 9 先不碰 GPU。** 用 CPU 上的静态实体提议、控制探针、得分归因和启发式 CPG 验证范式（Gate G3：2,400f 配对 Δ ≥ +0.05）。Wave 10 再上 vLLM FP8 + Set-of-Marks + DINOv2 角色传播。
6. **96 GB 的正确用法**：独立进程跑一个 FP8 的 30B 级 VLM（约 31–34 GiB），配前缀缓存、受限 JSON 语法，每次采样 4 个候选规格交给在线选择；另加 ≤ 2 GiB 的 DINOv2 角色传播。峰值约 58–66 GiB，低于 76 GiB 上限。

---

## 1. 根因解剖：为何 `plans_started=3 / macro_completions=0 / action_effects=0`

### 1.1 计划漏斗：`controller.tick` 中 `plan` 的 9 个出口

`plan` 在 L127–137 收到后只存在于**局部变量**里，消费点在 L190。中间有 5 个早退点，任何一个触发，这个计划就永久丢失，而且多数出口没有计数。`[代码实证]`

| # | 位置 | 触发条件 | 后果 | 标注 |
|---|---|---|---|---|
| D1 | L136 | `router.mark_finished(...)` 返回 False | `plan` 不赋值 | 调用 `[代码实证]`；返回 False 的条件（疑为 L146 discard 后 stamp 不匹配）`[待实测假设]` |
| D2 | L143–155 | `route.urgency == "HIGH"` 早退 | 本帧到达的计划丢失 | `[代码实证]` |
| D3 | L145–146 | HIGH 上升沿 `worker.invalidate_epoch()` + `router.discard_pending()` | 所有 in-flight 请求作废。弹幕/生存类 urgency 频繁翻转，每次上升沿都清空 | 调用 `[代码实证]`；翻转频率 `[待实测假设]` |
| D4 | L158–159 | `cancelled is not None and not can_preserve_inputs(view)` | 早退 | `[代码实证]` |
| D5 | L179–181 | `skill_stall` 重编译时 invalidate 后早退 | 早退 | `[代码实证]` |
| D6 | L182–185 | `not may_act`，而 `may_act` 要求 `gameplay_confirmed == TRUE`（L126） | 早退。W7 `confirmed_120` 仅 10–12/20；三选一/商店/对话等暂停型模态框冻结运动，确认态可能掉回 UNKNOWN，正好在最需要 UI 动作时禁用编译器 | 门控 `[代码实证]`；模态期掉态 `[待实测假设]` |
| D7 | L187–189 | 主选项为 `observe_scene` 时置空 | 丢弃。HeuristicCompiler 无证据时大概率输出 observe_scene，可能是 22 个 consumed 中最大的出口 | 过滤 `[代码实证]`；占比 `[待实测假设]` |
| D8 | L190 | `self.macro.active` 为真 | 新计划静默丢弃，无计数器 | `[代码实证]` |
| D9 | L191 | `macro.start(...)` 失败 → `plans_abstained` | 见 1.2(a) | `[代码实证]` |

### 1.2 四个结构缺陷

**(a) 证据门：精确帧相等，UNKNOWN 等于否决**
- `skills.py L104–109` 的 `_current_evidence` 要求 `evidence["source_frame"] == view.stamp.frame`。`[代码实证]` 证据由异步 OCR 或按 picture frame 运行的 extractor 产出；计划从编译到到达至少隔 1 个决策网格（4 帧），绑定时证据几乎必然过期，函数返回 `{}`，技能拿不到目标，只能 abstain 或 wait。
- 门控写法是 `== TriState.TRUE`（L126）和 `== TriState.FALSE`（L199）。`[代码实证]` UNKNOWN 两边都不满足，实际起否决作用。R08 指出 `ALLOWED_FACTS` 有 20 个键，`frame_view.py` 只生产 9 个，引用其余 11 个事实的谓词永远不会是 TRUE。
- 合取门塌缩：k 个独立门各以概率 p 通过时，整体通过率是 pᵏ。k=4、p=0.5 时只有 6%。`[第一性原理升级提案]`

**(b) 目标发现：只看得见"会动的"和"有字的"**
- NeuralVirtualMod 的实体来自 `_detect_moving_blobs`。`[代码实证]` 静止的金币、尖刺、墙、按钮、卡牌、格子都进不了实体表。`[待实测假设：需确认无静态提议路径]`
- evidence_extractor 的控制与目标线索主要来自 OCR 文本正则（`_FIRE/_STEER/_POINTER/_AIM_LABEL/_KEY_HINTS`）。`[代码实证]` 游戏进行中通常没有说明文字，所以没有可绑定目标，编译器只能给出 observe_scene。
- 结论：`CLICKABLE_KINDS / AIMABLE_KINDS` 需要的目标，在大多数 gameplay 帧里根本不存在。

**(c) 动作归因：探针能量太低，效果通道断开**
- evidence_probe 是"1 帧按键 + 0 帧释放"（L202）。`[代码实证]` 50 ms 按键在很多 JS 游戏里只推进 1–3 个游戏 tick，降采样到 `small_bgr` 后位移常常不到 1 px，低于运动阈值。有些游戏用 keydown/keyup 设置 `keys[]` 状态位、在 rAF 中轮询，可能完全看不到这次按键。`[待实测假设]`
- 探针只在 `hazard_imminent == FALSE` 时发出（L199）。`[代码实证]` 事实为 UNKNOWN 时不探，于是最需要辨识控制的动作类游戏反而不探。
- `_EFFECT_FRAMES = 8`，`_HUD_AGE = 16`。`[代码实证]` HUD 读数依赖低频 OCR，8 帧窗口里通常没有新鲜读数，效果判定为 UNKNOWN，于是 `action_effects = 0`（W8 实测）。`SkillPortfolioBandit` 和 `skill_cards` 因此收不到任何奖励信号，学习回路没有输入。
- `chimera_agent.py` 在 reload（L279）和终局重开（L314）时执行 `self.dynamics = DynamicsIdentifier()`。`[代码实证]` 每次重开都会丢掉已学到的控制映射。

**(d) 宏执行器：开环短宏，完成条件不可满足**
- 单个选项最多 4 步 × 8 帧，TTL ≤ 120 帧（`MAX_STEPS_PER_OPTION=4`、`MAX_STEP_FRAMES=8`、`MAX_TTL_FRAMES=120`）。`[代码实证]`
- 完成依赖成功谓词或效果确认（需读 `macro.py` 的 `_complete` L152 和 `tick` L160 核对）。`[待实测假设]` 在 (a)(c) 下这两个信号都拿不到，宏只能等 TTL 过期或被 invalidate，所以 completions=0、aborts=2（W8 实测）。

### 1.3 天花板证明：控制占空比

```
duty ≤ N_compile × MAX_STEPS_PER_OPTION × MAX_STEP_FRAMES / frames_per_game
     = 16 × 4 × 8 / 12,000 = 4.3%          （3 个选项全跑也只有 12.8%）
```
分数是"持续控制质量 × 时间"的积分。编译器对分数的边际贡献不超过"占空比 × 每帧改善量"。所以 Wave 9 的结构目标是：**编译策略占空比 ≥ 70%**。`[第一性原理升级提案]`

### 1.4 评测地板效应

W8 Rule 归一化均值 +0.00033，`compiler_vs_rule = 0.00000`（实测）。20 对完全相等，最可能的解释是两臂在 360f 内都是 0 分。360f 等于 18 秒，扣掉约 6 秒 bootstrap，大多数游戏拿不到可区分的分数。`[待实测假设]` 因此主评测改为 2,400f（2 分钟），每晚再跑 8 款 12,000f 全长 canary。

### 1.5 P0 延迟回退

compiler p95 从 W7 的 30.6 ms 涨到 W8 的 59.06 ms（+93%，实测）。可能的来源有两个：gameplay OCR 或模态采集路径中的同步全分辨率解码（bootstrap 路径 L327 `decode_jpeg_bgr(obs.image, reduced=1)` 就是同步解码 `[代码实证]`），或 worker 线程与 P0 的 GIL 争用。`[待实测假设]` W9.0 必须先把 p95 拉回 ≤ 45 ms，给 CPG 留出预算。

### 1.6 W9.0 立即补丁（不改架构，约 1 天）

**P1 · PlanInbox**：计划先入箱，所有早退点都不碰它，消费点统一从箱里取。
```python
# controller.py
@dataclass(slots=True)
class _PlanInbox:
    plan: Any = None
    expires_at_frame: int = -1
    episode_epoch: int = -1
    scene_epoch: int = -1
    received_frame: int = -1

    def take(self, stamp, scene_epoch: int):
        p, self.plan = self.plan, None
        if p is None or stamp.episode_epoch != self.episode_epoch or scene_epoch != self.scene_epoch:
            return None, "epoch_mismatch"
        if stamp.frame > self.expires_at_frame:
            return None, "expired"
        return p, "ok"

# tick()：在 L127 poll_result 之后
if completed is not None:
    accepted = self.router.mark_finished(completed.stamp, stamp, completed.gpu_s)   # 只做记账
    if not accepted:
        self._turn_counts["plan_router_mismatch"] += 1                               # 计数，不丢
    if completed.plan is not None:
        if self._inbox.plan is not None:
            self._turn_counts["plan_drop:superseded"] += 1
        self._inbox = _PlanInbox(completed.plan, completed.expires_at_frame,
                                 completed.stamp.episode_epoch, view.input_state.get("scene_epoch", 0), stamp.frame)
# 原 L190 消费点
if may_act and not self.macro.active and self._inbox.plan is not None:
    plan, why = self._inbox.take(stamp, view.input_state.get("scene_epoch", 0))
    if plan is None:
        self._turn_counts[f"plan_drop:{why}"] += 1
```

**P2 · HIGH 不再作废 epoch**：删除 L145–146 的 `invalidate_epoch()/discard_pending()`，只在 restart、新局和 scene_cut 时作废。HIGH 期间照常走 reflex，inbox 保留。

**P3 · `may_act` 三态化**：bootstrap 已退出时，改为 `gameplay_confirmed != FALSE` 即可行动；`modal_open == TRUE` 时允许 UI 类计划。FP 门保持 0/40 不变，作为回归测试。

**P4 · observe_scene**：不再静默丢弃，计入 `plan_observe`，并触发 ControlProbe（W9.1）。

**P5 · 证据分级 TTL**（替换 `_current_evidence`）
```python
_EVIDENCE_TTL = {"static_ui": 40, "entity": 4, "hazard": 2, "hud": 16}

def _current_evidence(view: FrameView, field: str) -> Mapping[str, Any]:
    ev = view.input_state.get(field)
    if not isinstance(ev, Mapping):
        return {}
    src, until = ev.get("source_frame"), ev.get("valid_until_frame")
    if type(src) is not int or src > view.stamp.frame:
        return {}
    if ev.get("scene_epoch", 0) != view.input_state.get("scene_epoch", 0):
        return {}
    limit = until if type(until) is int else src + _EVIDENCE_TTL.get(ev.get("ttl_class", ""), 0)
    return ev if view.stamp.frame <= limit else {}
# 移动目标绑定时按 vx, vy 外推：x + vx * (frame - src)
```

**P6 · FactRegistry 单一事实源**：新建 `src/game_compiler/fact_registry.py`，令 `dsl.ALLOWED_FACTS = frozenset(name for name, spec in FACT_REGISTRY.items() if spec.producer)`。DSL 校验器拒绝引用无生产者事实的谓词。单测把 fixture 跑过 `frame_view`，断言每个已注册事实都会被写入（值可以是 UNKNOWN）。

**P7 · 探针能量**：`duration_frames` 从 1 改为 4（200 ms），并配一个 4 帧空操作基线；效果判定改为相对基线的效应量（见 2.4）。条件放宽为 `hazard_imminent != TRUE`。

**P8 · 完成语义**：区分 `completed_verified`（成功谓词为 TRUE）和 `completed_unverified`（全部步骤已派发，且没有失败谓词为 TRUE）。两者都计为完成，只有 verified 进入学习回路。

**P9 · 重开不丢控制映射**：把 `self.dynamics` 移入 `GameMemory`。reload 或终局时调用 `dynamics.mark_stale()`，用 1 次快速探针复核，不再重建。

**P10 · 漏斗遥测**：D1–D9 每个出口都加 `plan_drop:<reason>` 计数，并输出到 `telemetry_summary()`。

**Gate G0**（Blindspot 360f + Forge 40）：每个 consumed 计划都有终态，原因覆盖率 100%；`plans_started / 非 observe 计划 ≥ 60%`；在已确认玩法的游戏中 ≥ 70% 有 `action_effects > 0`；p95 ≤ 45 ms；FP = 0；全部单测为绿。G0 只证明管道通了，不要求提分（占空比天花板仍在）。

---

## 2. 范式跃迁：编译型 20 FPS 微策略引擎（Compiled Policy Graph, CPG）

### 2.1 分层架构 `[第一性原理升级提案]`

```
 慢路径（异步，6–12 次/局，P0 永不等待）
   WorldState 摘要 + SoM 叠框图 + 运动残影 → VLM（vLLM FP8 + JSON grammar）→ CPG 候选 ×4
                                   │  校验通过的 JSON（带 stamp）
                                   ▼
 P0（每次 step，总预算 ≤100 ms；新增部分 ≤5 ms，CPG 执行器 ≤3 ms）
   obs → ActionLedger → NeuralVirtualMod（+静态实体提议）→ WorldState
       → ControlProbe / RewardAttributor / RoleTable / RunManager（GameMemory，按局隔离）
       → Arbiter: [Lease/Ledger 安全] > [TTC 硬反射] > [CPG 执行器] > [legacy 10 技能宏] > [Rule]
       → _safe_action → ActionLedger
```
VLM 的输出从"这一帧该按什么"变为"这款游戏该怎么玩"。规格绑定的是**角色与选择器**（色类、尺寸、SoM 轨迹 ID），每帧对着实时 WorldState 求值，因此不存在证据过期问题。

### 2.2 分数因子分解（规划模型）`[待实测假设]`

`NormScore_g ≈ E_enter × E_ctrl × E_obj × E_exec × M_best`

| 因子 | 含义 | 当前估计 | W9 目标 | W10 目标 | 主责模块 |
|---|---|---|---|---|---|
| E_enter | 10 分钟内处于可控玩法的时间占比 | 0.6–0.8（entered 17/20） | 0.85 | 0.92 | bootstrap + SoM 救援 |
| E_ctrl | 控制映射正确且动作有效 | 未知（action_effects=0） | 0.75 | 0.85 | ControlProbe |
| E_obj | 知道什么加分、什么致死 | ≈0（无归因模块） | 0.50 | 0.70 | Attributor + VLM 角色 |
| E_exec | 目标已知时的执行质量 | Rule 级 | 0.45 | 0.60 | CPG 行为库 |
| M_best | 多局取最大值的增益 | 1.0 | 1.15 | 1.30 | RunManager + CEM |
| **乘积** | | **≈0** | **≈0.17** | **≈0.43** | |

任何一个因子接近 0，乘积就接近 0。所以工作必须横向铺开到全部因子，不能继续只深挖其中一个。GARC 的归一化方式未必与"能力"成线性关系，这张表用于排优先级，不是分数预测。

### 2.3 WorldState 数据结构 `[第一性原理升级提案]`

新文件 `src/game_compiler/world_state.py`：
```python
class Role(IntEnum):
    UNKNOWN = 0; HERO = 1; HAZARD = 2; ENEMY = 3; REWARD = 4; OBSTACLE = 5
    GOAL = 6; OWN_SHOT = 7; ENEMY_SHOT = 8; BUTTON = 9; NEUTRAL = 10

@dataclass(frozen=True, slots=True)
class EntityObs:
    track_id: int
    cls_id: int                 # 在线视觉类：调色板色号 × 尺寸桶 × 长宽比桶（W10 换成 DINO 簇）
    cx: float; cy: float        # 归一化画布坐标 [0, 1]
    w: float; h: float
    vx: float; vy: float        # 每帧位移（归一化）
    static: bool                # 来自静态提议
    age: int
    src_frame: int

@dataclass(frozen=True, slots=True)
class UIElement:
    ui_id: int                  # hash(text casefold, 位置桶)，跨帧稳定
    text: str                   # ≤ 48 字符
    box: tuple[float, float, float, float]
    kind: str                   # ocr_button | icon | card | slot | dialog
    price: float | None         # 标签中解析出的数字
    src_frame: int

@dataclass(frozen=True, slots=True)
class HudValue:
    name: str                   # score | lives | timer | resource_k
    value: float
    src_frame: int
    trend: float                # 每秒变化率（EMA）

@dataclass(frozen=True, slots=True)
class EntityArrays:             # P0 向量化视图，N ≤ 64
    pos: np.ndarray             # (N, 2) float32
    vel: np.ndarray             # (N, 2) float32
    radius: np.ndarray          # (N,)   float32
    role: np.ndarray            # (N,)   int8
    weight: np.ndarray          # (N,)   float32，来自当前 CPG 角色权重

@dataclass(frozen=True, slots=True)
class WorldState:
    frame: int
    scene_epoch: int
    hero: EntityObs | None
    ents: tuple[EntityObs, ...]                    # ≤ 64，按显著性截断
    roles: Mapping[int, tuple[Role, float]]        # cls_id → (role, conf)
    ui: tuple[UIElement, ...]                      # ≤ 24
    hud: Mapping[str, HudValue]
    modal: bool | None
    terminal: bool | None
    grid: "GridInfo | None"                        # 晶格周期、偏移、格类矩阵
    arrays: EntityArrays

def build_world_state(view: FrameView, mod: VirtualModState, roles: "RoleTable",
                      hud: NumericHUDTracker, ui: Sequence[UIElement], spec_weights: Mapping[int, float]) -> WorldState: ...
```

**静态实体提议**（新文件 `src/game_compiler/static_proposals.py`，CPU 目标 ≤ 2 ms）：
1. 在 `small_bgr` 上做固定 3-3-2 位 RGB 量化，统计色频。占比 ≥ 35% 的 1–2 种颜色视为背景。
2. 对每种非背景颜色做连通域（`cv2.connectedComponentsWithStats`），保留 2–600 px、solidity ≥ 0.3 的分量，剔除 OCR/HUD 框。
3. 用 IoU 跟踪，中心漂移 < 2 px 记为 static。
4. 类 ID = (色号, 尺寸桶, 长宽比桶)。同类实体共享角色信念。

这样金币、豆子、尖刺、墙、格子和卡牌第一次进入实体表，这是 E_obj 的前置条件。

### 2.4 Online Causal Probe：控制辨识 `[第一性原理升级提案]`

新文件 `src/game_compiler/causal_probe.py`（复用现有 `DynamicsIdentifier` 的统计核心）：
```python
@dataclass(frozen=True, slots=True)
class ControlModel:
    mode: str           # velocity | inertia | rotate_thrust | grid_step | jump_run | pointer_follow | pointer_click | unknown
    move: Mapping[str, tuple[float, float]]   # key → 每帧位移（归一化）
    step: float | None                        # grid_step 的格长
    fire: str | None
    jump: str | None
    confirm: str | None
    pointer: bool
    conf: float
    verified_frame: int

class ControlProbe:
    HOLD, REST, REPEAT = 4, 4, 2
    def __init__(self, candidates: Sequence[str], pointer: bool, hints: Mapping[str, str], seed: int): ...
    def wants_control(self, ws: WorldState) -> bool        # 未收敛，且 TTC ≥ 1.0 s
    def next(self, ws: WorldState) -> ActionProposal | None
    def observe(self, ws: WorldState) -> None
    def model(self) -> ControlModel
```

**调度**：每个候选按住 HOLD=4 帧、再休息 REST=4 帧，REST 段兼作空操作基线；全部候选重复 2 轮，轮内顺序由固定种子打乱，保证确定性。先测方向键（Arrow），Arrow 无效再测 WASD；然后测动作键（Space、Enter、Z、X），最后测指针（点击中心、点击 hero、指针移动）。OCR 中 `_KEY_HINTS` 命中的键优先测。典型开销：11 个候选 × 8 帧 × 2 轮 = 176 帧，约 8.8 s。

**测量**：
- hero 已知时，取脉冲开始到 `HOLD+2` 帧的 hero 位移 d；
- hero 未知时，取 `_estimate_ego_motion_ransac` 给出的全局位移（卷轴游戏）；
- 两者都没有时，取帧差能量；
- 竖直位移为主的候选（疑似跳跃）把观测窗口延长到 16 帧，直到看到落地。

**判定**：`z = (|d_k| − μ_noop) / (σ_noop + ε) ≥ 3`，且两轮重复的方向一致（cos ≥ 0.8）。

**模式分类**：

| 模式 | 判据 |
|---|---|
| grid_step | 位移量化为格长 s 的整数倍，HOLD=1 与 HOLD=4 位移相同 |
| velocity | 位移 ∝ 按住时长，松开后漂移 < 20% |
| inertia | 松开后漂移 ≥ 50% |
| rotate_thrust | 左右键位移约为 0 但 hero 掩膜主轴转动；上键沿朝向位移 |
| jump_run | 某键产生先上后下的竖直位移（vy 变号），由此估计重力 g 与滞空帧数 |
| pointer_follow | 指针移动后 hero 朝指针移动 |
| pointer_click | 点击改变 UI/HUD，没有 hero |

**fire 判定**：按下后 hero 附近出现新小实体，并持续远离 hero。

**预算**：≤ 12 秒虚拟时间。TTC < 1.0 s 时暂停探针、交给闪避，安全后继续。重开后用 1 次脉冲复核，conf ≥ 0.8 即复用。

### 2.5 Reward / Harm Attribution：得分梯度辨识 `[第一性原理升级提案]`

新文件 `src/game_compiler/attribution.py`：
```python
@dataclass(slots=True)
class RoleBelief:
    harm_a: float = 1.0; harm_b: float = 4.0      # Beta 先验，默认偏无害
    gain_a: float = 1.0; gain_b: float = 4.0
    vlm_role: Role = Role.UNKNOWN
    vlm_conf: float = 0.0
    contacts: int = 0

class RewardAttributor:
    WINDOW = 10                                    # 帧
    def observe(self, ws: WorldState, events: Sequence["Event"]) -> None
    def on_score_delta(self, frame: int, delta: float) -> None
    def on_harm(self, frame: int, kind: str) -> None   # life_drop | terminal | hero_lost
    def role_of(self, cls_id: int) -> tuple[Role, float]
    def score_model(self) -> "ScoreModel"          # time_driven | event_driven | click_driven | unknown，含 rate/s
```

- **事件**：`contact(cls)`、`vanish_near_hero(cls)`、`vanish_by_shot(cls)`、`key(k)`、`click(ui_id)`、`spawn(cls)`，存放在 64 帧环形缓冲中。
- **得分归因**：在帧 f 出现 Δscore > 0 时，窗口 `[f−10, f−1]` 内每个事件类型 e 计 `gain_a[e] += 1/n_window`；同期暴露但未伴随加分的事件计 `gain_b[e] += exposure`。提升度 `lift = P(e | Δ>0) / P(e)`。满足 lift ≥ 3 且命中 ≥ 2 次时判为 REWARD。
- **致死归因**：life_drop、terminal 或 hero 消失前 6 帧内的接触事件计入 harm。harm 后验均值 ≥ 0.4 且 ≥ 2 次时判为 HAZARD（先验 Beta(1,4) 下，2 次致死接触且无无伤接触时后验均值为 3/7 ≈ 0.43）。
- **时间驱动识别**：score 与时间的相关 ≥ 0.95，且事件 lift 都低时，判为 `time_driven`，目标是生存。
- **VLM 先验融合**：后验 = 经验证据（权重 n）+ VLM 先验（权重 2）。n ≥ 3 后经验证据占主导，VLM 错判会被纠正。
- **谨慎默认**：正在接近 hero 的未知移动类给 −0.3 权重；无伤接触 ≥ 2 次后转为 NEUTRAL 或 REWARD。
- **HUD 供给**：gameplay 期间对 HUD 条带裁剪做 2 Hz 异步 OCR，对全帧做 0.5 Hz OCR（R08-b）。数字区按行为分类：单调阶跃上升是 score，死亡时下降是 lives，匀速下降是 timer，有升有降是 resource。

### 2.6 CPG Schema 与沙箱边界 `[第一性原理升级提案]`

新文件 `src/game_compiler/cpg_schema.py`，`schema_version = "ggc_cpg_v1"`：
```json
{
  "schema_version": "ggc_cpg_v1",
  "archetype": "dodge_collect",
  "objective": "survive_and_collect",
  "control": {"mode": "velocity", "fire": "Space", "jump": null, "confirm": "Enter"},
  "roles": [
    {"mark": 3, "role": "hazard", "weight": -1.0},
    {"mark": 7, "role": "reward", "weight": 0.7},
    {"color": "yellow", "size": "small", "role": "reward", "weight": 0.5}
  ],
  "nodes": [
    {"id": "play",
     "move": {"behavior": "utility_field", "params": {"keep_away": 0.10, "reward_pull": 0.7, "center_bias": 0.15, "horizon": 8}},
     "act":  {"behavior": "aim_fire", "params": {"target": "enemy", "cadence": 4}},
     "exits": [{"if": "modal_open", "to": "ui"}]},
    {"id": "ui",
     "move": {"behavior": "menu_navigate", "params": {"prefer": ["continue", "next", "ok"], "avoid": ["quit", "menu"]}},
     "exits": [{"if": "!modal_open", "to": "play", "min_dwell": 4}]}
  ],
  "entry": "play",
  "run_policy": {"type": "auto", "early_restart": true},
  "ttl_frames": 6000,
  "rationale": "≤160 chars"
}
```

**枚举**
- `archetype`：dodge_collect | shooter | kite_fight | idle_clicker | grid_puzzle | match_swap | platformer | racing | projectile_aim | card_battle | menu_shop | dialog_story | rhythm_timing | unknown
- `role`：Role 的小写名。选择器 `mark` 是 SoM 编号，编译时解析为 cls_id；`color` 与 `size` 是粗粒度桶。

**硬上限**：节点 ≤ 6；每节点出口 ≤ 3；角色 ≤ 16；字符串 ≤ 24 字符（`rationale` 除外，≤ 160 字符）；prefer/avoid 列表 ≤ 8 项；JSON ≤ 4 KB。

**沙箱规则**
1. 行为名必须属于封闭注册表；参数按声明范围钳制。
2. 谓词只能是 FactRegistry 中的事实名（可加 `!` 取反），或 `{"metric": "score_stall_s", "gt": 20}` 这类已注册指标。
3. 不接受正则、不接受代码。OCR 偏好词只做 casefold 子串匹配。
4. 任一校验失败则整份规格拒收，记录原因，继续使用当前规格。
5. 规格产生的所有动作仍经过 `program_lease`、ActionLedger 和 `_safe_action`。

**通道组合**：每个节点有 `move`（移动或指针通道）和可选的 `act`（动作键通道，如开火）。执行器合并两者的键集合；动作通道不得占用移动键。

### 2.7 行为库与 P0 执行器（1–3 ms）`[第一性原理升级提案]`

```python
class Behavior(Protocol):
    name: ClassVar[str]
    channel: ClassVar[str]                          # move | act | pointer
    param_spec: ClassVar[Mapping[str, "ParamSpec"]]
    def act(self, ws: WorldState, ctrl: ControlModel, p: Mapping[str, Any], mem: "NodeMemory") -> ActionProposal | None: ...

class PolicyGraphExecutor:
    def __init__(self, spec: "CPGSpec", registry: "BehaviorRegistry", budget_ms: float = 3.0): ...
    def tick(self, ws: WorldState, ctrl: ControlModel, facts: "FactView") -> ActionProposal | None:
        node = self._advance(facts)                 # 按序评估 exits，min_dwell 防抖
        t0 = time.perf_counter_ns()
        mv = node.move.act(ws, ctrl, node.move.params, self._mem[node.id])
        ac = node.act.act(ws, ctrl, node.act.params, self._mem[node.id]) if node.act else None
        prop = merge_channels(mv, ac, ctrl)         # → ActionProposal("sequence", 1 个网格, lease=1)
        self._overrun.observe(time.perf_counter_ns() - t0)   # 连续 3 次 > budget → self.degraded = True
        return prop
```
**闭环节奏**：每个 200 ms 决策网格重算一次，序列内保持 50 ms 分辨率。若宿主每帧都调用 step，就每帧更新 WorldState，只在网格边界提交新序列。跳跃类行为可以在 4 帧序列内部用单帧分辨率定时。

| 行为 | 通道 | 算法要点 | p99 |
|---|---|---|---|
| `utility_field` | move | 见下方伪代码 | ≤ 0.8 ms |
| `aim_fire` | act/pointer | 目标 = argmax(优先级 / 距离)，按速度做提前量。固定朝向射击类给移动通道加"对齐火线"吸引项；鼠标类直接点击瞄准点 | ≤ 0.3 ms |
| `click_roi` | pointer | ROI 表与回本期规则（见 4.2） | ≤ 0.3 ms |
| `menu_navigate` | pointer/act | 按钮得分 = prefer +2、通用正向词（start/play/continue/next/ok/resume/retry）+1、avoid −3、每访问一次 −1。无字时回退 SoM。8 帧内 pHash 未变化则换下一个 | ≤ 0.3 ms |
| `explore` | move | 8×8 hero 访问计数加屏幕哈希计数，走向访问最少的可达格，周期性按未测键。出现归因结果后让位给 utility_field | ≤ 0.3 ms |
| W10: `grid_search` `platform_run` `steer_track` `shot_optimizer` `draft_choose` `card_play` `dialog_advance` | — | 见第 4 节 | 规划放后台线程，P0 只读结果 |

**utility_field**
```
cands = {noop} ∪ ctrl.move 的方向组合（≤ 8）× hold ∈ {4, 8}             # ≤ 17 个候选
for a in cands:
    for k in 1..K (K = horizon / 2，每步 2 帧):
        p_h = hero + ctrl.move[a] * min(2k, hold)          （inertia 模式加速度项）
        p_e = ents.pos + ents.vel * 2k
        d   = ||p_h − p_e|| − (r_h + r_e)
        U[a] += γ^k · Σ_e w_e · φ_role(d)
              φ_hazard(d) = −exp(−(d/σ)²)；d < 0 时取 −10
              φ_reward(d) = +1 / (1 + d/σ)
    U[a] −= λ_wall·wall(p_h) + λ_center·||p_h − c|| − λ_novel·novelty(cell(p_h))
a* = argmax U；滞回：只有 U[a*] > U[a_prev] + 0.05 才切换
TTC 预警实体与预测路径相交的候选直接剪枝
```
计算量为 17 × 4 × 64 ≈ 4.4k 次距离计算，numpy 向量化约 0.2–0.5 ms。

### 2.8 Arbiter 仲裁与 Rule 兜底臂 `[第一性原理升级提案]`

新文件 `src/game_compiler/arbiter.py`，优先级从高到低：
1. Lease/Ledger 安全（现有）；
2. TTC 硬反射：碰撞 ≤ 3 帧，且当前节点不是 utility_field（utility_field 自己会闪避）；
3. 模态处理：`modal_open == TRUE` 时转入 ui 节点；
4. CPG 执行器；
5. legacy 10 技能宏（仅在 CPG 未激活时运行）；
6. Rule（`_gameplay_fallback_action`）。

**不伤害监视器**：按 400 帧窗口比较 CPG 臂与 Rule 臂的 Δscore 率和死亡率（无分数时用代理指标）。CPG 显著更差（Welch t < −2，且每臂 ≥ 2 个窗口）时自动切回 Rule。Rule 本身就是 SpecPortfolio 的 0 号臂。

### 2.9 SpecPortfolio：候选策略在线选择 `[第一性原理升级提案]`

新文件 `src/game_compiler/spec_bandit.py`：
- **臂**：{Rule, HeuristicSpec, VLM 候选 ≤ 3}。每次编译提交 2 个请求：greedy ×1 和 T=0.7 采样 `n=3`，二者命中同一份前缀缓存。批量解码受显存带宽限制，4 条序列的墙钟与 1 条相近 `[待实测假设]`。
- **累积型游戏**：逐轮减半，每片 300 帧（15 秒）。各臂交错排片，用相邻片做差，抵消复利增长带来的趋势偏差。5 臂 3 轮（5 → 3 → 2）共 10 片，约 2.5 分钟；探索期间各臂仍在得分，实际遗憾小于这个时长。
- **短局型游戏**：每局只用一个臂，按局分数（除以当前最佳做归一化）的 UCB 选臂。
- **代理奖励**（分数不可读时）：生存时长、REWARD 接触次数、新颖度覆盖。

### 2.10 单局 10 分钟时间线 `[第一性原理升级提案]`

| 阶段 | 时间 | 主控 | 产出 |
|---|---|---|---|
| T0 | 0 – 约 10 s | bootstrap（现有）+ SoM 救援（W10） | 进入可控玩法 |
| T1 | +0 – 12 s | ControlProbe，危险时插入闪避 | ControlModel |
| T2 | +0 – 45 s | explore + Attributor；HeuristicSpec 一旦可用就接管 | 角色表、ScoreModel |
| T3 | 约 +30 s | 首次 VLM 编译（附探针与归因摘要）→ 4 个候选 | CPG 候选 |
| T4 | +45 s – 约 3.5 min | SpecPortfolio 选择 | 最优规格 |
| T5 | 约 3.5 min – 结束 | 最优规格持续执行；停滞 / 死亡复盘 / 新场景时重编译（≤ 8 次） | 刷分 |
| T6 | 最后 1.2 倍中位局长 | RunManager 禁止主动重开 | 守住 bestScore |

---

## 3. 压榨 96 GB RTX PRO 6000 Blackwell

### 3.1 显存预算（峰值 ≤ 76 GiB）`[第一性原理升级提案]`

| 组件 | 精度 | 显存 | 备注 |
|---|---|---|---|
| VLM 权重：Qwen3-VL-30B-A3B-Instruct | FP8 | 约 31–33 GiB | 主选；视觉塔保持 BF16 |
| 视觉编码激活 + KV cache | BF16 KV | 约 12–16 GiB | n=4 × 8K ctx 仍很小；按 config.json 实算 KV/token |
| vLLM `gpu_memory_utilization` 总额 | — | 0.55 × 95.6 ≈ 52.6 GiB | 上面两项都含在其中 |
| DINOv2-S/14 嵌入器（W10） | FP16 | ≤ 2 GiB | agent 进程内独立线程 |
| 两个 CUDA context 与碎片 | — | 约 2–3 GiB | |
| 安全余量 | — | ≥ 10 GiB | |
| **峰值** | | **约 58–66 GiB** | 实测门 G5：`nvidia-smi` 1 Hz 采样，峰值 ≤ 76 GiB |

### 3.2 推理栈：从 Transformers + NF4 batch=1 换到 vLLM FP8 子进程

| 维度 | 现状（Transformers + BnB NF4） | 目标（vLLM + FP8） | 依据 |
|---|---|---|---|
| 解码速度 | NF4 每次 matmul 都要反量化，BnB 内核未针对 SM120 优化 | FP8 E4M3 Tensor Core 原生支持；MoE 每 token 只激活约 3B 参数 | `[待实测假设]`：G5 实测 tok/s |
| GIL | `generate` 的 Python 解码循环与 P0 同进程争用 GIL | 独立进程，P0 只做非阻塞的队列读写 | 可能是 p95 回退的来源之一 `[待实测假设]` |
| 前缀复用 | 无 | Automatic Prefix Caching：system + schema + 文本 few-shot（约 2.5K tok）只 prefill 一次 | `[第一性原理升级提案]` |
| 结构化输出 | 事后校验（W7/W8 schema_valid 100%，但会限制规格复杂度） | xgrammar 受限解码，枚举直接写进 grammar，数值事后钳制 | `[第一性原理升级提案]` |
| 并行采样 | batch=1 | greedy ×1 + `n=3` 采样，共享前缀 | `[第一性原理升级提案]` |

**进程模型**：新文件 `src/game_compiler/vlm_server.py`，用 `multiprocessing` spawn 启动 server。server 内用 `vllm.LLM` 离线接口循环消费请求队列；`VLMClient.submit(req) -> ticket`，`VLMClient.poll(ticket) -> CompileResult | None`。boot 失败时回退到现有 backend。离线 wheel（vLLM、xgrammar、flashinfer 等）作为 Kaggle Dataset 挂载，版本必须带 CUDA 12.8+ 与 SM120 支持，在 Kaggle 镜像内冒烟测试。`[待实测假设]`

**兜底**：vLLM 在 SM120 上的 FP8 路径如果不可用，就用 Transformers BF16 + SDPA + static cache + `torch.compile`，同样放在独立进程，配合 xgrammar 的 HF logits processor。

### 3.3 模型决策树 `[待实测假设]`（全部以 `ggc_blackwell_bench.py` 实测为准）

```
可用性：只考虑 Kaggle Models 离线可得、并且所 pin 的 vLLM 版本支持的模型
├─ Qwen3-VL-30B-A3B-Instruct（官方 FP8 checkpoint 优先，其次 vLLM 在线 FP8）
│    满足 编译 p95 ≤ 6 s、角色准确率 ≥ 75%、ReplayCompiler A2 过门 → 主选
├─ 否则 Qwen3-VL-32B-Instruct FP8（约 34 GiB，dense，质量更高、解码更慢）
│    满足 编译 p95 ≤ 8 s → 主选
├─ 否则 Qwen3-VL-8B-Instruct BF16（约 17 GiB）→ 快速兜底
└─ Gemma 3 27B-it、Qwen 3.5、Gemma 4（若离线可得）在同一基准上横评；不预设结论
禁用：72B 级 dense（FP8 约 72 GiB 加 KV 超出上限）；Thinking 变体（延迟不可控）；NF4；运行期多模型集成
```
每次编译的生成上限从 `MAX_OUTPUT_TOKENS = 384` 提到 768（CPG 规格约 300–600 token），并允许一个 ≤ 160 字符的 `rationale` 字段。

### 3.4 Set-of-Marks 与运动残影 `[第一性原理升级提案]`

新文件 `src/game_compiler/som.py`：
- 在当前帧上对显著性前 24 的实体和 UI 叠加编号框（高对比描边，编号不遮挡实体中心）。`mark → track_id → cls_id` 的映射随请求一起保存，规格回来时用它解析 `mark` 选择器。
- 运动残影：对每条轨迹在 t−4、t−8、t−12 帧的位置画渐隐轮廓和速度箭头。比 2×2 多帧拼图省约 75% 视觉 token。
- 文本侧附带：ControlModel、ScoreModel、角色表（cls_id → 证据计数）、OCR 文本（≤ 48 字符 × 16 条）、HUD 值、死亡复盘（最近 3 次死亡前接触的类）。
- 视觉 token 预算：长边 1024 px。Qwen3-VL 每 token 覆盖 32×32 px（patch 16 × merge 2，按 processor 配置实算），16:9 画面约 576 token，1:1 画面约 1,024 token。可选 2 个裁剪（HUD 条、模态框），各 ≤ 256 token。`_visual_token_count` 硬上限 4,096（R08-d），超限时先降分辨率再丢裁剪。
- **前缀缓存顺序**：静态 system、schema 与文本 few-shot 在前，动态文本与图像在后。few-shot 用虚构游戏描述，不使用 4 款公开游戏的内容，避免过拟合。

### 3.5 GPU 视觉前端 `[第一性原理升级提案]`

| 组件 | 位置 | 成本 | 用途 | 门控 |
|---|---|---|---|---|
| 静态实体提议 | CPU，P0 内 | ≤ 2 ms | 补上静止实体 | W9 必做 |
| 变化热力图 | CPU | ≤ 0.5 ms | 逐像素时间方差，区分动画区与静态区；点击后响应图用于定位可交互区 | W9 |
| DINOv2-S/14 轨迹嵌入 | GPU 后台线程，10 Hz | 64 个裁剪批处理约 2–4 ms（FP16）`[待实测假设]` | 384 维嵌入（EMA）→ 与角色原型做余弦相似，把 VLM 对少数 mark 的标注传播到全部同类实体；在线 leader 聚类替代色类 | W10，过 G4 角色准确率才启用 |
| 前景显著图 | GPU，同上 | +1–2 ms | patch 特征对比背景 EMA，发现不动的拾取物和按钮 | W10 可选 |
| OCR | CPU（RapidOCR OpenVINO，保持不变） | 异步 | HUD 2 Hz 裁剪，全帧 0.5 Hz | W9 |

规则：P0 永不等待 GPU。GPU 结果带 stamp，过了 TTL 就不用，退回 CPU 色类。两个进程分时使用 GPU 时，perception 的结果只会变旧，不会阻塞 P0。

**不选**：GroundingDINO / OWL / YOLO-World 这类开放词表检测器在像素风画面上表现差，代价高；SAM 自动分割太慢，不适合 10 Hz；OmniParser 图标检测器是 AGPL 许可，默认不纳入。

### 3.6 P0 延迟预算 `[第一性原理升级提案]`

| 环节 | 预算 | 说明 |
|---|---|---|
| Ledger + 解码 + NeuralVirtualMod | 现有 | W9.0 先把 p95 拉回 ≤ 45 ms |
| 静态提议 + 热力图 | ≤ 2.5 ms | |
| WorldState 构建 + 归因更新 | ≤ 1.0 ms | |
| CPG 执行器 | p99 ≤ 3 ms | 超时降级 |
| Arbiter + lease | ≤ 0.5 ms | |
| VLM / DINO 结果轮询 | ≤ 0.2 ms | 非阻塞 |
| **整体** | **p95 ≤ 55 ms，p99 ≤ 90 ms** | 9 小时演练：32 局总墙钟 ≤ 7.5 h |

---

## 4. 8 大原型的通用提分机制（零硬编码）

> 每节"当前"一行是基于代码结构的推断，除特别注明外均为 `[待实测假设]`；机制均为 `[第一性原理升级提案]`。

所有机制只依赖 ControlModel、RoleTable、HUD、UI 元素表与 GridInfo，不读游戏名、URL 或固定坐标。原型只决定 HeuristicSpec 的默认节点图；W10 由 VLM 给出 archetype 与参数，再由 SpecPortfolio 在线选择。W9 的启发式原型判别（`heuristic_spec.py`）：

| 信号 | 倾向原型 |
|---|---|
| ControlModel = grid_step，且存在晶格 | grid_puzzle / match_swap |
| pointer_click、无 hero、HUD 中 resource 随时间增长 | idle_clicker |
| jump_run | platformer |
| rotate_thrust，或 hero 下方有连通"路面色"且画面持续前进 | racing |
| 有 hero、有移动 hazard、score 与时间相关 | dodge_collect；fire 键已辨识则为 shooter |
| 底部条带 ≥ 3 张同尺寸卡片，且有敌人实体 | card_battle |
| 模态框内有 ≥ 2 个价格数字 | menu_shop |
| 模态框内有长文本、无价格 | dialog_story |

### 4.1 实时生存 / 弹幕躲避 / 街机吃豆（off_line 类）
- **当前**：只有 TTC 被动闪避；豆子和金币是静止的，进不了实体表；Rule 随机移动，在吃豆类里拿不到分。
- **机制**：静态提议让豆子进入实体表；Attributor 通过"hero 附近消失 + 分数上升"把它们判为 REWARD；utility_field 同时做危险排斥、奖励吸引和新颖度探索。
- **走廊游戏**：hero 按键后位移为 0 的方向记为"该格该方向有墙"，由此得到可达图。后台线程用时空 A* 寻找到最近 REWARD 簇的路径，hazard 按速度外推的占用格计入代价，结果作为 utility_field 的目标点。
- **参数**：`keep_away = max(2·r_hazard, q90(死亡前 6 帧 hero 与致死实体的距离))`，`horizon = 8` 帧；弹幕密度高时调大 `center_bias`，避免贴边被困。
- **门**：2,400f 下生存时长 ≥ Rule × 1.5，REWARD 接触率 ≥ Rule × 3。

### 4.2 放置 / 点击 / 资源扩张大亨（asteroid_capitalist 类）
- **当前**：不读价格、不跟踪资源、没有 ROI。Rule 要么乱点，要么不点。
- **机制（click_roi）**：
  1. UI 表中每个可购买项 i 有 `price_i`（标签数字）和 `dRate_i`（购买后资源增速的变化，在线测量：买前 10 s 与买后 10 s 的 HUD trend 差）。
  2. 未测过的项用乐观初值（同类已测项 dRate 的最大值），先把每类最便宜的买一次以完成测量（UCB）。
  3. 回本期 `payback_i = price_i / dRate_i`。资源足够且 `payback_i < 0.5 × 剩余时间` 时，购买 payback 最短的项。
  4. 否则点击"主点击区"，即点击后资源增量最大的区域，由变化热力图和 HUD 增量归因定位。每个 50 ms 子步点击一次，受 lease 约束。
  5. 由 ScoreModel 判断分数口径。如果 score 就是当前资源（购买会让 score 下降），最后 `max(payback)` 时长内停止购买，只点击。
- **门**：10 分钟末资源增速 ≥ Rule × 3；Forge 放置类 bestScore ≥ Rule × 2。

### 4.3 俯视 / 地牢 Roguelike 战斗 + 三选一（blarglike / S21 类）
- **当前**：三选一模态框暂停游戏后运动消失，`gameplay_confirmed` 可能掉回 UNKNOWN，触发 D6 早退，编译器失效；战斗中没有走位；拾取物看不见。
- **机制**：节点图 `fight(kite_fight) ⇄ draft(draft_choose) ⇄ explore`。
  - `kite_fight` = utility_field + aim_fire。`keep_away` 取敌人伤害事件距离的 90 分位（在线学习），保持在攻击半径外，同时对准敌人开火。敌人数为 0 时转入 explore：新颖度驱动，并寻找出口（hero 接触后发生 scene_cut、且关卡数或分数上升的类判为 GOAL）。
  - `draft_choose`：选项 = 模态框内 2–4 个同尺寸 UI 元素。W10 由 VLM 一次性给出偏好词（模型生成，代码里不存词表）；W9 用确定性轮换。每次选择后记录后续 400 帧的击杀率与 Δscore，按选项文本簇做 Thompson 采样。8 帧内画面无变化就点下一个，并尝试 Enter / Space。
- **门**：draft 卡死率 0；平均存活 ≥ Rule × 1.5。

### 4.4 平台跳跃 / 物理抛射 / 赛车转向
- **当前**：不知道跳跃键；50 ms 探针看不到效果；Rule 乱按导致坠落。
- **platform_run**：ControlProbe 的 jump_run 模式给出 g、起跳速度、水平速度和滞空帧数。支撑面 = hero 曾以 vy ≈ 0 停在其上沿的静态实体类。后台线程以 10 Hz 做离散弹道模拟，候选为 {左/右跑, 左/右跳} × 起跳延迟 {0, 2, 4} 帧 × 按键时长 {短, 长}，目标 = 前进距离 + reward − hazard − 坠落（hero y 低于已知最低支撑面即为坠落）。P0 只读最新结果。
- **一键跑酷**：在 `TTC(障碍) = 上升时间` 时起跳。起跳提前量按死亡复盘在线二分：死在障碍前沿就提前 1 帧，死在障碍上方就推后 1 帧。
- **steer_track（赛车）**：路面色 = hero 下方像素的众数。从 hero 向前方 −45° 到 +45° 打 7 条射线，测到非路面的距离，转向最长射线；油门常按；速度骤降判为碰撞，后退并转向。
- **shot_optimizer（抛射）**：参数为 (角度, 力度)，用 ControlProbe 辨识出的拖拽或按住时长实现。每发记录 Δscore 和落点，先跑 3×3 粗网格，再在最优点附近做 CEM（每代 6 发）。参数存入 GameMemory，重开后继续优化。
- **门**：平台类前进距离或存活 ≥ Rule × 2；赛车类碰撞率 ≤ Rule × 0.5。

### 4.5 网格解谜 / 推箱子 / 消除 / 回合策略（cavebots 类）
- **当前**：没有网格抽象，Rule 随机走，原地绕圈。
- **GridInfo**：对静态实体中心坐标差做自相关，得到晶格周期与偏移，再与 ControlModel.step 交叉验证；每格的类 = 该格主导 cls_id。
- **grid_search**：
  - 状态 = hash(hero 格, 格类矩阵)。TransitionTable 在线记录 `(state, key) → state'`，假定转移是确定的。
  - 规划用 BFS / A*：已知转移按记录走，未知转移乐观地计为"可能有价值"，相当于探索奖励。目标 = REWARD / GOAL 格，或分数上升前出现过的格类变化。每次规划 ≤ 20k 节点，在后台线程运行。P0 每个网格出一步并校验预测状态，不符就重规划。
  - 防环：完整状态被访问 ≥ 3 次时加惩罚。连续 60 步没有新状态判为死局；已知关卡重置键（OCR 提示或 VLM 给出）时执行关卡内重置。
- **match_swap（消除）**：枚举全部相邻交换（≤ 2WH 个），用通用的"三连消除 + 1 层下落"模拟打分，选消除数最大者。交换方式（拖拽或两次点击）由 ControlProbe 两种都试，看格类矩阵是否变化。
- **回合策略**：类型太杂，只做 menu_navigate + 单位层 utility_field，不深挖。
- **门**：新状态发现率 ≥ Rule × 3；Forge 解谜类通关关卡数 > Rule。

### 4.6 卡牌构筑 / 手牌拖放 / 回合结束（S22 类）
- **当前**：拖放没有目标；找不到"结束回合"；回合制画面静止，触发 D6 早退。
- **card_play**：
  - 手牌 = 底部条带内 ≥ 3 张同尺寸、长宽比 0.55–0.85 的静态实体；目标 = ENEMY 角色或 VLM 指定的 mark。
  - 出牌方式先试 drag(牌 → 目标)，再试 click(牌) + click(目标)。手牌数减少即确认，方式存入 GameMemory。
  - 牌角数字可读时，按 `费用 ≤ 当前能量` 过滤。
  - 没有可出的牌，或连续 2 次出牌无效时，点击结束回合按钮。按钮定位走 menu_navigate：VLM 给出的词优先，其次通用正向词；无字时用 SoM 让 VLM 定位一次，按 ui_id 缓存。
  - 每张牌（按 OCR 文本或外观簇）记录出牌后敌方 HP 或分数的变化，形成出牌偏好。
- **门**：每分钟完成回合数 ≥ 2；卡死率 0。

### 4.7 多层商店 / 滚轮背包 / 经济决策（S27 类）
- **当前**：从不使用滚轮；多层菜单没有回退栈。
- **MenuGraph**（menu_navigate 的扩展）：节点 = UI 区域 pHash，边 = (点击 ui_id | 滚轮 | Esc) → 新节点。DFS 带回退：Esc、back / close 类按钮、右上角 X 形小图标。在列表区域内持续滚动，直到 pHash 不再变化，即到达底部。
- 购买决策复用 click_roi（价格 + 资源 HUD）。没有 ROI 证据时，只买 VLM 推荐项或最便宜的未测项。
- 单次商店停留 ≤ 20 s，超时就按"继续 / 关闭 / Esc"阶梯强制退出。
- **门**：进出商店成功率 ≥ 95%；商店内卡死 0。

### 4.8 多页对话 / 教程引导 / 纯图标无字 UI（S28 / S30 类）
- **当前**：gameplay 期间不跑 OCR（R08-b），对话框出现后没人推进；纯图标界面没有 OCR 文本，也就没有目标。
- **dialog_advance**：模态判据 = 背景冻结，且中央或底部出现静止文本块。推进阶梯为 [Enter, Space, 点击对话框中心, 点击框右下角, Z, X, Esc]，每级观察 8 帧 pHash，变化即成功。成功的动作存为 `GameMemory.advance_action`，之后直接使用。
- **教程**：gameplay OCR（2 Hz）读到按键提示（现有 `_KEY_HINTS`）时立即执行一次，并提高 ControlProbe 中该键的优先级。
- **纯图标 UI**：W9 用变化热力图（悬停或闪烁的图标通常可交互）加显著性排序逐个点击，记录 pHash 变化；W10 用 SoM 编号让 VLM 一次性回答"下一步点哪个 mark"，结果按 ui_id 缓存。
- **门**：对话卡死率 0；S28 / S30 类 entered ≥ 90%。

---

## 5. 10 分钟 bestScore 元策略与多局收割引擎 `[第一性原理升级提案]`

### 5.1 原理
bestScore = max(各局分数)。单局分数方差大、局长短时，多跑几局能提高期望最大值，重开有正价值。分数随时间累积时（复利资源、关卡进度），重开会清零，价值为负。所以 RunManager 必须先判断游戏类型，再决定是否重开。

### 5.2 数据结构（新文件 `src/game_compiler/run_manager.py`）
```python
class RunType(Enum):
    UNKNOWN = 0; CUMULATIVE = 1; SHORT_RUN = 2; LEVEL_PROGRESS = 3

@dataclass(slots=True)
class RunRecord:
    start_frame: int
    end_frame: int | None = None
    curve: list[tuple[int, float]] = field(default_factory=list)   # (局内帧, score)，1 Hz 采样
    final: float | None = None
    spec_id: str = "rule"
    death_cls: int | None = None
    end_reason: str = ""            # terminal | voluntary | timeout

class RunManager:
    def __init__(self, frames_per_game: int = 12_000): ...
    def on_score(self, frame: int, score: float) -> None
    def on_terminal(self, frame: int, death_cls: int | None) -> None
    def classify(self) -> tuple[RunType, float]                     # (类型, 置信度)
    def should_restart(self, frame: int, frames_left: int) -> tuple[bool, str]
    def best(self) -> float
```

### 5.3 类型判别（在线、通用特征）
| 类型 | 判据 |
|---|---|
| CUMULATIVE | 前 3 分钟没有 terminal 事件，score 单调不减且 1 Hz 曲线二阶差分均值 > 0（凸增长）；或 HUD 有 resource 且发生过购买 |
| LEVEL_PROGRESS | HUD 中有随 scene_cut 递增的小整数（关卡、波次），或 scene_cut 后分数继续累计 |
| SHORT_RUN | 已有 ≥ 2 次 terminal，局长中位数 < 90 s |
| UNKNOWN | 以上都不满足时按 CUMULATIVE 处理，不主动重开 |

### 5.4 重开决策（仅 SHORT_RUN，已完成 ≥ 3 局后启用）
- 设 t 为当前局已进行的帧数，q 为当前分数在历史各局同一时刻分数中的分位数。
- 继续的价值：取历史上 q 最接近的 3 局，用其最终分数估计 `E_cont = E[max(best, final)]`。
- 重开的价值：剩余时间能容纳 `m = frames_left / 中位局长` 局，用历史最终分数的经验分布估计 `E_new = E[max(best, m 局最大值)]`。
- 以下条件全部满足才重开：`E_new − E_cont > 0.05 × best`；`frames_left > 1.2 × 中位局长`；重开路径已验证（retry 按钮位置或按键已存入 GameMemory）。
- 烂开局：开局 15 s 内掉血或丢命，而历史局同期没有，就判为烂开局，满足重开路径条件时立即重开。
- 尾段保护：最后 1.2 × 中位局长内禁止主动重开。
- 重开路径只用游戏内可见的 retry / restart（现有 `_RETRY_LABEL` 路径）。宿主 API 是否提供显式 reload 动作需要核对，确认前不使用。`[待实测假设]`

### 5.5 GameMemory：跨重开保留，跨游戏隔离（新文件 `src/game_compiler/game_memory.py`）
| 跨重开保留 | 每局重开清空 |
|---|---|
| ControlModel（重开后用 1 次脉冲复核）、RoleTable 与归因后验、ScoreModel、HUD 区域、`advance_action`、`retry_action`、MenuGraph、SpecPortfolio 统计与当前最佳规格、死亡复盘、shot_optimizer 参数、bootstrap 成功路径（重开后直接回放，缩短 T0） | WorldState、轨迹、in-flight 请求、宏、CPG 节点内存 |

**32 局零泄漏**：
- 每款新游戏开始时（`_reset_episode` 的游戏边界），GameMemory 整体销毁重建：`assert memory.game_uid != previous_uid`，所有表为空。
- 现有 `skill_cards`（MAX_CARDS=64）是否跨游戏存活需要核对 `[待实测假设]`。默认在游戏边界清空，跨游戏学习一律关闭。
- 单测 `tests/test_game_memory_isolation.py`：连续跑玩具游戏 A、B，断言 B 开局时 GameMemory 的逐字段指纹与全新实例相同。

---

## 6. 评测闭环升级（防自嗨）

### 6.1 评测分层
| 层 | 内容 | 频率 | 用途 |
|---|---|---|---|
| L0 | 207 个现有单测 + 新增单测 + 玩具街机 `tests/toy_arcade.py` | 每次提交 | 正确性 |
| L1 | Blindspot 20 × 360f × 3 模式 | 每个 PR，约 20 min | 管道、漏斗遥测、FP、p95；**不用于提分判断** |
| L2 | Forge 30（另 10 款留作 hold-out）+ Blindspot 20，2,400f，CPG 与 Rule 配对，每款 2 个种子 | 每晚 | 主提分门 |
| L3 | 8 款 × 12,000f，覆盖 8 种原型，2 个臂 | 每个 Wave 收尾 | bestScore 与元策略 |
| L4 | Kaggle Blackwell 9 h 全量离线演练（32 款等价） | 每个 Wave 收尾 | 墙钟、显存、确定性、离线安装 |

`tests/toy_arcade.py` 是纯 numpy 的玩具游戏，包含 hero、hazard、reward，控制模式可配置（velocity / inertia / grid_step / jump_run / pointer）。它让 ControlProbe、Attributor 和执行器延迟可以脱离浏览器测试，单测 < 5 s。

### 6.2 统计协议
- 配对差 `d_i = norm(CPG_i) − norm(Rule_i)`，同游戏同种子。先在游戏内对种子取均值，再跨游戏取均值。
- 95% CI：按游戏做 bootstrap 重采样 10,000 次。门 = 均值达标且 CI 下界 > 0。
- 同时报告 win / tie / loss。tie 率 > 50% 说明存在地板效应，该次评测无效，必须延长帧数。
- 本地归一化用 `(s − s_noop) / (s_ref − s_noop)`，`s_ref` 取所有臂的历史最高分。GARC 官方归一化公式未知，本地值只用于排序。`[待实测假设]`
- hold-out：Forge 中固定 10 款只在 Wave 收尾跑一次，调参只用其余游戏。

### 6.3 SoM 角色标注集（自动标注，人工抽检）
- 从 L2 运行中每 20 s 抽 1 帧（约 6 帧/局 × 50 局 ≈ 300 帧），叠加 SoM 编号。
- 标签来自整局结束后的 Attributor 后验（事后证据：接触后加分为 reward，接触后死亡为 hazard），只保留置信度 ≥ 0.9 的类。Forge 游戏有已知真值，可以直接对账。
- 人工抽检 50 张，自动标签精度 ≥ 90% 才能作为 G4 / G6 的基准。

### 6.4 模态语料（dialogue_modal，72 条）
- W7 只采到 2/20，可能原因有两个 `[待实测假设]`：采集依赖 bootstrap 期的 OCR（R08-b 指出 gameplay 期间不跑 OCR）；模态框出现在 gameplay 中途，而采集窗口只覆盖开局。W8 已修好采集，`s21_survivor_draft` 已有 59+ 条（实测）。
- 剩下的缺口是标签。补齐 S21 / S22 / S27 / S28 / S30 共 72 条，每条记录 dialog_advance 阶梯在线发现的"推进成功动作"作为真值。指标 = 首次动作命中率和推进步数，启发式与 VLM 分别计算。

### 6.5 4 臂 ReplayCompiler 因果消融（R08-e）
| 臂 | 内容 | 作用 |
|---|---|---|
| A0 | Rule | 基线 |
| A1 | HeuristicSpec（无 VLM 的 CPG） | 测范式本身的增益 |
| A2 | VLM-CPG 回放 | 测 VLM 语义的增益 |
| A3 | A2 + 角色置换（role 标签随机打乱，结构不变） | 对照：证明增益来自正确的角色语义，而不是"有个规格就行" |

- **回放机制**：先在 GPU 节点上对录制的请求批量离线编译并缓存输出；Colab CPU 评测时按 `(game_id, 编译序号 k)` 回放第 k 份规格，并按真实 p95 延迟注入到达时刻。CPG 规格绑定的是角色而不是帧，所以按序号回放语义仍然成立。短宏范式做不到这一点。
- 回放命中率 < 80% 时该次结果无效（沿用现有 `_ReplayMiss` 计数）。
- **门**：A2 − A1 ≥ +0.02 且 CI 下界 > 0，才放开线上 VLM 接管；A2 − A3 ≥ +0.02，才承认 VLM 语义有效。不满足时 VLM 只跑 shadow。

### 6.6 每个提分声明必须附带
帧数、种子数、配对 Δ、95% CI、tie 率、p95 / p99、FP、占空比、漏斗遥测。缺任何一项都不算结论。

---

## 7. 路线图、Kill Gates 与必须砍掉的方向

### 7.1 Wave 9：CPU 先行，验证范式（约 8–9 个工作日）
| 子波 | 内容 | 主要文件 | 工期 | 门 |
|---|---|---|---|---|
| W9.0 | 漏斗补丁 P1–P10 | 改 `controller.py` `skills.py` `dsl.py` `frame_view.py` `progress.py` `chimera_agent.py`；新 `fact_registry.py` | 1 天 | G0 |
| W9.1 | 静态提议 + ControlProbe + GameMemory + 玩具街机 | 新 `static_proposals.py` `causal_probe.py` `game_memory.py` `tests/toy_arcade.py`；改 `neural_virtual_mod.py` | 2 天 | G1 |
| W9.2 | Attributor + gameplay HUD OCR（2 Hz / 0.5 Hz） | 新 `attribution.py`；改 `progress.py` `chimera_agent.py` | 2 天 | G2 |
| W9.3 | CPG schema + 执行器 + 5 个行为 + HeuristicSpec + Arbiter + 不伤害监视器 | 新 `world_state.py` `cpg_schema.py` `cpg_executor.py` `behaviors/*.py` `heuristic_spec.py` `arbiter.py` | 3 天 | G3 |
| W9.4 | RunManager + SpecPortfolio | 新 `run_manager.py` `spec_bandit.py` | 1–2 天 | G3b |

### 7.2 Wave 10：GPU 与高级行为
| 子波 | 内容 | 门 |
|---|---|---|
| W10.1 | `vlm_server.py`（vLLM FP8 子进程）+ xgrammar + 前缀缓存；`ggc_blackwell_bench.py` 每模型独立报告与断点续跑（R08-d） | G5 |
| W10.2 | `som.py`（SoM + 残影）+ CPG prompt + ReplayCompiler 4 臂 | G6 |
| W10.3 | grid_search、platform_run、steer_track、shot_optimizer、draft_choose、card_play、dialog_advance | 各原型门（第 4 节） |
| W10.4 | DINOv2 角色传播 | G4，不过即砍 |

**编译预算调整** `[第一性原理升级提案]`：R08-d 给出的 `12–16 次/局、4–6 GPU s/局` 针对短宏，每次编译只换来 ≤ 32 帧控制。CPG 一次编译换来数千帧控制，每 GPU 秒的回报高两个数量级。建议改为 `≤ 12 次/局`，GPU 秒不设固定小上限，改由 G5 约束（P0 p95 增量 ≤ 3 ms，9 h 演练墙钟 ≤ 7.5 h）。`_visual_token_count ≤ 4096` 照 R08 执行。

### 7.3 并发分工
| 执行者 | 任务 |
|---|---|
| Codex CLI | W9.0 精确小补丁、FactRegistry、对应单测 |
| Grok 4.7 / Composer 2.5 | W9.1 / W9.2 的独立新模块（各自的文件 + 单测 + 玩具街机），不改同一文件 |
| Kiro（Opus） | CPG schema、执行器、Arbiter 集成，跨模块审查，Gate 判定 |
| Colab-A（16 核） | L1 / L2 配对评测 |
| Colab-B（16 核） | L3 canary；W10 ReplayCompiler 回放评测 |
| Kaggle Blackwell 96 GB | 只跑 W10.1 基准、离线批量编译（录制）和 L4 演练，按批次使用配额 |

合并顺序：W9.0 → W9.1 与 W9.2 并行 → W9.3 → W9.4。每个子波对应一个 feature flag，默认关闭，过门后才打开。

### 7.4 Kill Gates
| 门 | 放行条件（全部满足） | 不过时 |
|---|---|---|
| G0 | 漏斗每个出口都有原因计数（覆盖 100%）；`plans_started / 非 observe 计划 ≥ 60%`；已确认玩法的游戏中 ≥ 70% 有 action_effects > 0；p95 ≤ 45 ms；FP = 0 | 不进入 W9.1 |
| G1 | Forge 上控制映射准确率 ≥ 80%（Forge 控制已知，可对账）；探针 ≤ 12 s 虚拟时间；探针期死亡率 ≤ Rule | 回退 DynamicsIdentifier |
| G2 | score 区域识别 ≥ 85%；角色准确率 ≥ 70%（Forge 真值） | CPG 只用 explore + 闪避 |
| G3 | L2 配对 Δ(CPG − Rule) ≥ +0.05 且 CI 下界 > 0；占空比 ≥ 70%；p95 ≤ 55 ms、p99 ≤ 90 ms；FP = 0；tie 率 < 50% | CPG 留在 shadow，回到根因分析 |
| G3b | L3 中 SHORT_RUN 游戏 bestScore ≥ 不重开策略 × 1.1；CUMULATIVE 游戏误重开 0 次 | RunManager 只做"死亡后重开" |
| G4 | DINO 角色传播使角色准确率提升 ≥ 10 个百分点，P0 p95 增量 ≤ 2 ms | 砍掉 DINO |
| G5 | 编译 p95 ≤ 6 s；显存峰值 ≤ 76 GiB；P0 p95 增量 ≤ 3 ms；9 h 演练墙钟 ≤ 7.5 h；离线安装通过 | 回退 Transformers BF16 子进程或 8B 模型 |
| G6 | A2 − A1 ≥ +0.02 且 CI 下界 > 0；A2 − A3 ≥ +0.02 | VLM 只跑 shadow |
| 全局否决 | 任一 FP > 0、确定性复现失败、离线 Loader 验收失败、p95 > 60 ms | 立即关闭对应 flag 并回滚 |

阶段目标：W9 收尾时 L2 Δ ≥ +0.05；W10 收尾时 ≥ +0.15；冲击 +0.30 以上需要第 4 节的高级行为全部过门。这些是规划目标，不是预测。

### 7.5 必须砍掉或冻结
- **冻结**：继续扩充 10 技能 DSL 的技能数和谓词数。W8 已证明天花板在占空比，只修 bug。
- **禁止**：在 360f 上做提分对比（地板效应）。
- **砍掉**：VLM 每帧或每网格决策（延迟 1–6 s，与 20 FPS 不兼容）；运行期微调或在线 RL 训练大网络（10 分钟样本太少）；像素级世界模型或视频预测；多 VLM 集成投票；72B 级模型和 Thinking 模式；NF4；GroundingDINO / OWL / YOLO-World / SAM；AGPL 组件。
- **红线**：任何按游戏名、URL、固定坐标或特定配色的分支；用 4 款公开游戏做 few-shot 或调参；跨游戏记忆；改动 `data/`。

### 7.6 绝对不要踩的坑
1. P0 里出现任何同步 GPU 或 VLM 调用，包括"只等一下"的 `result()`。
2. HIGH urgency 时作废编译 epoch（W8 的 D3）。
3. 用 `== TriState.TRUE` 门控没有生产者的事实，UNKNOWN 会变成永久否决。
4. CPG 执行器绕过 `program_lease`、ActionLedger 或 `_safe_action`。
5. 效果测量窗口短于"按键时长 + 2 帧"，或没有空操作基线。
6. vLLM 与 agent 同进程（GIL 争用会直接推高 P0 p95）。
7. 不显式设置 `gpu_memory_utilization` 和 `max_model_len`：vLLM 默认占用 90% 显存。
8. 离线 wheel 未 pin 版本，或没在 Kaggle 镜像内做过 SM120 冒烟测试。
9. 评测只报均值，不报 CI 和 tie 率。

---

## 附录 A：新增 / 修改文件清单与验收

| 文件 | 类型 | 关键签名 | 验收单测 |
|---|---|---|---|
| `src/game_compiler/fact_registry.py` | 新 | `FACT_REGISTRY: Mapping[str, FactSpec]`；`FactSpec(producer, ttl_class)` | `test_fact_registry.py`：注册事实 100% 有生产者；DSL 拒收无生产者谓词 |
| `src/game_compiler/controller.py` | 改 | `_PlanInbox`；`plan_drop:<reason>` 计数 | `test_plan_inbox.py`：9 个出口各自计数；HIGH 不清空 inbox |
| `src/game_compiler/skills.py` | 改 | `_current_evidence`（TTL 版） | `test_evidence_ttl.py`：过期、跨 scene_epoch、未来帧均拒收 |
| `src/game_compiler/static_proposals.py` | 新 | `propose_static(small_bgr, ocr_boxes) -> list[EntityObs]` | `test_static_proposals.py`：玩具帧召回 ≥ 90%，≤ 2 ms |
| `src/game_compiler/causal_probe.py` | 新 | `ControlProbe`、`ControlModel` | `test_causal_probe.py`：7 种控制模式在玩具街机上分类正确 |
| `src/game_compiler/attribution.py` | 新 | `RewardAttributor`、`RoleBelief`、`ScoreModel` | `test_attribution.py`：reward / hazard / time_driven 识别 |
| `src/game_compiler/world_state.py` | 新 | `WorldState`、`build_world_state(...)` | `test_world_state.py`：N ≤ 64 截断，数组对齐 |
| `src/game_compiler/cpg_schema.py` | 新 | `parse_cpg(raw: bytes) -> CPGSpec`，非法时抛 `CPGRejection(reason)` | `test_cpg_schema.py`：10k 次随机 JSON 模糊测试，0 崩溃，非法必拒 |
| `src/game_compiler/cpg_executor.py` + `behaviors/*.py` | 新 | `PolicyGraphExecutor.tick(...)`、`Behavior` 协议 | `test_cpg_executor_latency.py`：64 实体 p99 ≤ 3 ms；`test_behaviors.py` |
| `src/game_compiler/heuristic_spec.py` | 新 | `compile_heuristic(ctrl, score_model, roles, ui) -> CPGSpec` | 原型判别单测 |
| `src/game_compiler/arbiter.py` | 新 | `Arbiter.choose(...)`、`HarmMonitor` | `test_arbiter.py`：优先级正确，CPG 变差时自动回退 Rule |
| `src/game_compiler/spec_bandit.py` | 新 | `SpecPortfolio.select(frame) -> arm` | 逐轮减半与 UCB 单测 |
| `src/game_compiler/run_manager.py` | 新 | 见 5.2 | `test_run_manager.py`：三类型判别、尾段保护 |
| `src/game_compiler/game_memory.py` | 新 | `GameMemory(game_uid)` | `test_game_memory_isolation.py` |
| `src/game_compiler/vlm_server.py`（W10） | 新 | `VLMClient.submit(req) -> ticket`、`VLMClient.poll(ticket)` | 子进程崩溃自动回退；P0 无阻塞 |
| `src/game_compiler/som.py`（W10） | 新 | `render_som(frame, ents, ui, k=24) -> (jpeg, mark_map)` | 编号不遮挡实体中心；token 数 ≤ 上限 |
| `src/game_compiler/compiler.py` | 改 | `_visual_token_count` 硬上限 4096；CPG prompt；CPG 输出上限 768 | 超限降级单测 |
| `scripts/ggc_blackwell_bench.py` | 改 | 每模型独立报告 + 断点续跑 | 中断后续跑结果一致 |

OPUS55_BLUEPRINT_COMPLETE
