# you asked

message time: 2026-12-02 12:00:35

已经把真实源码（src/neural_virtual_mod.py、src/ui_bootstrap.py、src/local_observe.py）、docs/ARCHITECTURE_CHIMERA_V3.md、docs/OBSERVATION_LOG_02.md 和 4 游戏最新实测拼图
  │ docs/assets/practice_4games_jarvis_hud.jpg 推到 main 分支（4cef5b5）了，请直接逐行审阅真实源码并炮轰 v3.0 里的 3 个新焦点！

---

# chatgpt response

# CHIMERA v3.0 第二轮红队审计

(已取得 4cef5b5 版本源码) (发现多个需要修复的设计风险)

这次终于进入真正的代码审查了。我已经取得三个 Python 文件、v3 架构文档和第二份实测日志。

先给一个初步结论：

**v3 的方向明显进步了，但目前存在一个危险的错位：部分文档把“检测到相关性”当成了“已经证明因果关系”，把“看起来像碰撞”当成了“确认致死”，把“恒速模型的零初始化残差”当成了“模型不会退化”。**

这三个推断都需要纠正。

我还要特别指出：目前实测日志中的数据主要证明了四款练习游戏上的感知、启动和耗时表现，并没有证明隐藏游戏泛化、真实游戏得分提升或物理残差模型的预测优势。

我会把审计分成两个层次：

- 源码级：检查实际执行逻辑、状态更新、时间对齐和边界条件。
- 研究级：检查 v3 新增的三个焦点是否具有科学依据，能否在比赛条件下兑现。

# 一、源码审查：发现的 P0 / P1 问题

我先不谈理论，直接谈实际代码。

**本轮审计结果**

P0 · 应先修复

# 5

P1 · 严重影响可靠性

# 8

架构实验假设需要重新验证

# 3

---

这是按风险归类的审查发现，不是自动化测试通过率或完整缺陷统计。

## 1. `neural_virtual_mod.py`

代码：[neural_virtual_mod.py](https://github.com/XDE10/generalist-gaming-agent/blob/4cef5b5/src/neural_virtual_mod.py)

### P0-1：你实际上没有使用完整的 20 FPS 视频流

问题代码：

```python
sample_frames = frames[-2:] if len(frames) >= 2 else frames
```

这里直接丢掉了每次观测中前两帧。

协议允许你拿到四帧完整图像，但你只处理最后两帧。

影响不止是少处理两张图：

- 运动轨迹的时间采样不均匀。
- 可能错过短暂出现的子弹。
- 可能漏掉发生在前两帧中的场景切换。
- TTC 的速度估计会受到时间跨度变化影响。
- 死亡前的短暂危险事件可能完全消失。

**我的建议：**

不要简单地把所有帧都做高成本特征提取，而是采用两级处理：

```python
for ts, jpeg in obs.frames:
    # P0：每帧执行轻量运动与事件检测
    # P1：仅对关键帧执行昂贵实体分析
```

具体分配：

| 操作 | 频率 |
|--------|--------|
| 帧差、亮度、场景切换检测 | 20 FPS |
| 轻量光流 | 20 FPS 或自适应 |
| 完整实体追踪 | 5–10 FPS |
| HUD/OCR | 按需 |
| VLM 语义理解 | 事件驱动 |

不要把 20 FPS 等同于每帧都必须跑完整 CV 流程。

### P0-2：你的因果主角锁还不是因果主角锁

问题出现在：

```python
held_keys = (obs.held or {}).get("keys", [])
action_dir = action_direction_from_keys(held_keys)
```

接下来：

```python
cos_sim = (tr.vx * ax + tr.vy * ay) / (speed + 1e-6)
tr.causal_score = 0.80 * tr.causal_score + 0.20 * cos_sim
```

这是当前版本最值得警惕的数学问题之一。

你实际上在比较：

**当前仍然按住的键，与当前检测到的实体速度方向是否相似。**

但这不能证明该实体是玩家。

可能出现：

- 玩家按右键，敌人恰好向右移动。
- 玩家按右键，子弹恰好向右移动。
- 玩家已经松开右键，但实体仍然因惯性向右移动。
- 玩家按左键，但摄像机平移造成玩家屏幕坐标不变。

这些情况都可能导致主角识别错误。

更严重的是，当前代码没有使用 `obs.program`，而协议恰好提供了精确的动作起止帧。

我建议彻底改造：

$$
\text{Action}(t)
\leftrightarrow
\text{EntityMotion}(t+\Delta)
$$

采用延迟互相关：

$$
C_i(\tau)=
\operatorname{corr}
\left(
a_t,\Delta x_{i,t+\tau}
\right)
$$

而不是只计算当前余弦相似度。

具体执行：

1. 读取 `obs.program`。
2. 将每个实体运动映射到实际游戏帧。
3. 记录按键开始、保持、释放三个阶段。
4. 分别估计玩家实体响应。
5. 检查不同时间窗口的重复性。
6. 使用负对照：如果未按键时也出现相同相关性，则降低置信度。

还有一个细节：`_update_tracks()` 对所有移动实体都可以累计 `causal_score`，没有验证实体是否具有玩家特征。这意味着敌人和弹丸也有资格成为 Hero。

**结论：现有 Hero Lock 可以作为启发式候选排序器，但不应该被下游当成已经确认的玩家身份。**

### P0-3：相机运动估计没有真正建立可靠的置信度门控

代码：

```python
M, inliers = cv2.estimateAffinePartial2D(
    good_prev, good_nxt,
    method=cv2.RANSAC,
    ransacReprojThreshold=2.5,
    maxIters=200
)
```

你计算了：

```python
inlier_ratio = float(inliers.mean())
```

但是后续调用时：

```python
sx, sy, _ = self._estimate_ego_motion_ransac(...)
```

直接丢弃了第三个返回值。

这是一个很明显的设计缺陷。

RANSAC 的估计结果可能来自：

- 背景；
- 主角；
- 大型敌人；
- 粒子群；
- 占据大部分屏幕的动画对象。

你没有检查内点比例，也没有验证几何模型是否稳定。

另外，`estimateAffinePartial2D` 允许旋转和缩放，但你只提取：

```python
dx, dy = float(M[0, 2]), float(M[1, 2])
```

如果镜头旋转或缩放，单独使用平移分量不能完整描述全局运动。

建议返回：

```python
{
    "dx": dx,
    "dy": dy,
    "rotation": rotation,
    "scale": scale,
    "inlier_ratio": inlier_ratio,
    "reprojection_error": error,
    "confidence": confidence,
}
```

再执行：

```python
if confidence < threshold:
    disable_camera_compensation()
    disable_world_velocity_claims()
```

不要把失败的相机估计默认为零速度。

**没有估计出来，不代表摄像机没有运动。**

### P0-4：`SCENE_CUT` 目前可能把粒子爆炸当成死亡

代码：

```python
if motion_ratio > 0.22:
    scene_cut = True
    self._record_forensic_blame()
    self._tracks.clear()
```

这个判断过于粗暴。

`motion_ratio` 是变化像素占比，并不是场景切换概率。

以下情况都可能超过阈值：

- 大规模爆炸；
- 闪屏；
- 快速粒子动画；
- 全屏受伤效果；
- 快速滚屏；
- 摄像机切换；
- 大面积水面或背景动画。

我建议把事件检测拆开：

| 事件 | 应有判断 |
|--------|--------|
| Scene cut | 全局图像结构变化 |
| Death | 血量归零、死亡 UI、游戏状态证据 |
| Respawn | 主角重新出现、场景恢复 |
| Explosion | 局部高速变化 |
| Camera pan | 全局运动模型稳定 |
| Level transition | UI / HUD / 场景状态变化 |

不能再让一个 `motion_ratio > 0.22` 同时承担所有事件判断。

### P0-5：死亡法医的时间单位存在严重错误

这是我认为最容易被忽略、但后果很大的问题。

你写的是：

```python
self._forensic_ring = deque(maxlen=60)
```

文档宣称这是：

> 60 帧，3 秒，20 FPS。

但实际代码中，每次 `update()` 才向 ring buffer 添加一条 `ForensicRecord`。

`update()` 的调用频率是 5Hz。

所以：

$$
60/5=12\text{ 秒}
$$

不是 3 秒。

还有第二个问题：

```python
window = list(self._forensic_ring)[-8:-1]
```

这表示回看 2–8 条记录。

按 5Hz 计算，时间跨度大约是 0.4–1.6 秒，而不是文档所说的 0.1–0.4 秒。

因此，你当前的死亡归因并没有按照设计目标工作。

我的建议：

```python
self._forensic_ring = deque(maxlen=60)
```

可以保留，但每个游戏帧都必须记录，或者明确改为基于真实 `frame_idx` 的时间环形缓冲。

推荐的数据结构：

```python
@dataclass
class FrameRecord:
    frame_idx: int
    elapsed_s: float
    hero_state: object
    entities: list
    action_state: object
    camera_state: object
    hud_state: object
```

同时使用 `obs.program` 重建精确动作状态。

死亡归因不能简单寻找最近实体，还要检查：

- 是否正在接近主角；
- 是否在死亡前持续存在；
- 是否与实际碰撞区域相交；
- 是否有其他死亡证据；
- 是否可能只是背景动画。

目前的 `CONFIRMED_LETHAL_PROTOTYPES` 这个名字太激进。建议改成 `SUSPECTED_HAZARD_PROTOTYPES`，直到获得独立证据。

---

## 2. 其他感知问题

| 位置 | 问题 | 风险 |
|--------|--------|--------|
| `_detect_moving_blobs()` | 固定 HUD 定理将 `raw_diff < 5` 当作 HUD | 静止背景也会被屏蔽 |
| `_update_tracks()` | 贪心最近邻，没有颜色、尺寸联合约束 | 交叉运动时 ID Switch |
| `_update_tracks()` | 新实体速度初始化为零 | TTC 初始阶段不可靠 |
| `_compute_hero_and_ttc()` | 屏幕中心候选不代表玩家 | 错误 Hero Lock |
| `_compute_hero_and_ttc()` | 仅线性相对运动 | 加速度、转弯、弹跳场景不可靠 |
| `_classify_perception_mode()` | 固定阈值且没有滞回机制 | 模式频繁误切换 |

特别说一下 Screen-Locked HUD Theorem。

它不是严格的几何定理。

`raw_diff < 5` 只能表示某些像素在两个时刻近似不变，不能证明它们属于 HUD。

举个反例：

相机向右移动时，天空背景某个大面积纯色区域没有发生变化。它也可能满足 `raw_diff < 5`。

如果直接将这些区域当作 HUD，就可能误删真实的游戏对象或运动背景。

正确的做法是建立屏幕固定区域的长期置信度：

$$
P(\text{HUD}|x,y)=
f(\text{位置稳定性},\text{时间稳定性},\text{相机运动一致性})
$$

并允许 HUD 自身发生变化。

---

## 3. `ui_bootstrap.py`：启动引擎的几个隐患

代码：[ui_bootstrap.py](https://github.com/XDE10/generalist-gaming-agent/blob/4cef5b5/src/ui_bootstrap.py)

### P0：点击成功判据仍然可能被 UI 动画欺骗

你的新版本确实做了很好的改进：

```python
roi_vanished = roi_changed > 0.22
```

但问题在于：

按钮 ROI 发生变化，并不等于游戏成功启动。

例如：

- 鼠标悬停改变按钮颜色。
- 点击产生按钮按压动画。
- 按钮出现选中效果。
- 菜单按钮切换焦点。
- 点击了 Settings，设置面板改变了按钮区域。

这些都可能满足 `roi_changed > 0.22`。

当前的：

```python
if (scene_cut or changed_ratio > 0.18) and roi_vanished:
```

仍然没有真正验证游戏状态。

建议改为多证据验证：

$$
P(\text{Gameplay}|o_t,o_{t+1})
$$

至少同时检查：

1. 按钮状态变化。
2. HUD 或游戏区域出现。
3. 场景结构发生符合预期的变化。
4. 后续观测继续表现为游戏状态，而不是菜单动画。

最好增加一个短暂的 `VERIFYING` 状态，而不是一帧变化就立即关闭 Bootstrap。

### P0：重入逻辑没有完整清理旧状态

当前：

```python
def trigger_reentry(self):
    self.active = True
    self.attempt_idx = 0
    self.tried_points.clear()
    self._settled_gameplay_turns = 0
```

问题是它没有清理：

- `tried_keys`
- `loading_turns`
- `_last_attempt_frame`
- `_last_candidate`

这可能造成死后重开时旧状态污染新一轮启动。

尤其是：

```python
sig = f"{cand.tool}:{k}:{self.attempt_idx // 6}"
```

`attempt_idx` 已经归零，但 `tried_keys` 没有清空。

旧局尝试过的按键可能导致新局的相同按键被跳过。

建议：

```python
def trigger_reentry(self):
    self.reset()
```

但需要保留独立的重入计数和日志，不能简单把所有历史信息删除。

### P1：`is_reentry = elapsed_s > 2.5` 不可靠

这个判断意味着：

只要游戏运行超过 2.5 秒，所有后续启动决策都被视为重入。

它并不知道游戏是否真的死亡。

应改成显式状态：

```text
INITIAL_BOOT
GAMEPLAY
DEATH_SUSPECTED
REENTRY
VERIFYING
```

`elapsed_s` 只能作为辅助信息，不能作为游戏生命周期的唯一依据。

### P1：Loading 守卫存在假阳性和假阴性

```python
if std_val < 7.0 and (mean_val < 18.0 or mean_val > 240.0):
```

纯白背景的游戏、极简游戏、白色菜单可能被认定为 Loading。

此外，超过 40 次以后，即使仍然处于黑屏，也会继续执行启动候选。

建议增加：

- 连续帧变化率；
- OCR Loading 文字；
- 页面状态持续时间；
- 空白画面与真实 Loading 的区分；
- 超时后进入低风险恢复状态。

### P1：按钮检测是几何检测，不是语义识别

当前 `detect_visual_buttons()` 主要依赖：

- Canny；
- 轮廓；
- 矩形比例；
- 中心位置；
- 上方优先级。

这解释了为什么四款练习游戏可以成功，但不能说明 28 款未知游戏也会成功。

尤其是：

- SVG 圆形按钮；
- 不规则图标；
- 侧边菜单；
- 文字按钮；
- 透明按钮；
- 低对比度按钮；
- 多个相似的矩形卡片。

建议把 OCR 做成独立的轻量模块，而不是继续增加矩形检测的几何规则。

### P1：`motion_ratio` 参数实际上没有参与启动判定

`step()` 接收了 `motion_ratio`，但目前没有利用它判断启动成功。

可以将它加入状态转移验证，但不应该让它独立决定启动成功。

---

## 4. `local_observe.py`：实测数据的证据等级需要重新定义

代码：[local_observe.py](https://github.com/XDE10/generalist-gaming-agent/blob/4cef5b5/src/local_observe.py)

这一点我必须认真强调。

OBSERVATION\_LOG\_02 的数据很有价值，但不能直接当作最终 Agent 的性能数据。

原因有三个。

**第一：这不是完整的游戏策略测试。**

代码在启动完成后使用：

```python
k = probe_keys[(turn // 4) % len(probe_keys)]
```

执行四方向探测，而不是运行真正的游戏策略。

因此，目前的实验主要证明：

- 能启动；
- 能采集图像；
- 能运行视觉模块；
- 能产生实体候选；
- 能计算部分 TTC；
- 在这四款游戏中具有一定实时性能。

还没有证明游戏分数提高。

**第二：P95 计时没有包含完整执行链。**

计时：

```python
t0 = time.perf_counter()
st = mod.update(obs)
...
step_ms = (time.perf_counter() - t0) * 1000.0
```

在 `game.handle_tool()` 之前就停止了。

因此没有包含完整的动作执行和下一次观测获取。

而且它记录的是 P50/P95，不是 P99。

**第三：四进程并行的测试环境不等于 Kaggle 正式评测环境。**

四款游戏同时运行，可以用于压力测试，但不能把该结果直接外推为单个 Agent 在正式硬件上的性能。

我建议将日志中的指标改成三类：

| 级别 | 指标 | 说明 |
|--------|--------|--------|
| CV 性能 | `perception_p50/p95/p99` | 视觉模块耗时 |
| Agent 性能 | `agent_step_p50/p95/p99` | 整个决策计算耗时 |
| 真实闭环 | `wall_latency_p50/p95/p99` | 从观测到动作实际生效 |

同时统计超时率、丢弃动作比例、实际生效帧偏差。

否则，我们可能会得到一个视觉模块很快、实际游戏操作却不及时的系统。

---

# 二、v3 新焦点 ①：相机运动、三态感知和 UI 检测

(结论：保留框架，重做置信度与事件层)

我认为这个方向应该继续做，但不能继续靠固定阈值堆叠。

## 我建议增加一个统一的感知置信度体系

每次更新都输出：

```python
PerceptionHealth(
    camera_confidence=...,
    tracking_confidence=...,
    hero_confidence=...,
    scene_confidence=...,
    ui_confidence=...,
    temporal_alignment_confidence=...
)
```

下游根据这些值决定能否执行相应功能。

例如：

| 状态 | 行为 |
|--------|--------|
| Hero 高置信度、TTC 高置信度 | 允许预测性闪避 |
| Camera 低置信度 | 禁止使用世界速度 |
| Tracking 低置信度 | 退回区域级策略 |
| UI 高置信度 | 执行菜单操作 |
| Scene cut 高置信度 | 重建视觉状态 |
| 时间对齐低置信度 | 禁止因果学习 |

这样才是真正的三态系统。

## 三种特别难的边界游戏

**暗色极简游戏**

问题：光流特征不足、实体颜色接近背景。

对策：边缘、轮廓、局部对比度和键盘响应探测。

**纯 SVG 矢量游戏**

问题：对象形状规则但可能没有明显纹理。

对策：几何轮廓、区域拓扑、形状匹配。

**低帧率 WASM 游戏**

问题：动作响应延迟，采样间隔变化。

对策：使用真实时间戳、帧号、动作生效帧，而不是固定假设 20 FPS。

**3D 第一人称游戏**

问题：旋转、透视和深度变化不能用简单平移解释。

对策：降级到局部光流与区域语义，不强行拟合 2D 世界速度。

**我的决定：保留 RANSAC，但将其从“相机运动真相引擎”降级为“相机运动假设生成器”。**

这是一个很重要的工程观念转变。

---

# 三、v3 新焦点 ②：物理残差世界模型与开局 3 秒扫频

(结论：这是 v3 最大的理论风险)

我非常喜欢这个方向，但我不同意 v3 文档中最关键的一句话：

> 第 0–5 秒残差输出为零，模型天然等价于稳定的在线系统辨识牛顿力学，天然打平并超越恒速基线，永不退化。

这个推论不成立。

原因很简单：

$$
\hat{x}_{t+\Delta t}
=x_t+v_t\Delta t+\frac12\hat a\Delta t^2
$$

如果加速度估计错误，这个模型就可能比：

$$
\hat{x}_{t+\Delta t}=x_t+v_t\Delta t
$$

表现更差。

零初始化残差网络只意味着初始残差输出为零，不代表整个模型预测正确。

而且不同游戏根本不遵循同一种动力学。

## 1. 必须把物理模型拆成三种

**模型 A：瞬时速度模型**

(适合快速基线)

$$
x_{t+1}=x_t+v_t\Delta t
$$

适用于惯性很小、速度相对稳定的游戏。

---

**模型 B：加速度与惯性模型**

(需要主动辨识)

$$
v_{t+1}=\rho v_t+a u_t
$$

$$
x_{t+1}=x_t+v_{t+1}\Delta t
$$

适用于飞船、赛车、滑行、加速和减速。

---

**模型 C：离散状态模型**

(完全不同的控制逻辑)

$$
s_{t+1}=T(s_t,a_t)
$$

适用于 Blarglike 这种逐格移动、回合制、碰撞消耗资源的游戏。

此时不能把一次离散移动解释为连续加速度。

我甚至建议加入第四种：

**模型 D：鼠标/指针驱动模型。**

例如 Cavebots：

- 鼠标位置决定挖掘对象。
- 右键决定核心移动。
- 悬停位置和快捷键组合决定建造。
- 指针边缘可能触发摄像机滚屏。

这种游戏应该建立：

$$
s_{t+1}=T(s_t,x_{\text{pointer}},button,key)
$$

而不是使用键盘扫频。

## 2. 开局 3 秒，我建议这样设计

首先，不能把所有游戏都强制执行四方向扫频。

应该先做游戏机制分类，再决定探测动作。

推荐流程：

| 时间 | 动作 | 目的 |
|--------|--------|--------|
| 0–0.4s | 被动观测 | 识别菜单、HUD、场景 |
| 0.4–0.8s | 最低风险单轴探测 | 判断是否响应 |
| 0.8–1.2s | 释放并观测 | 判断是否存在惯性 |
| 1.2–1.8s | 条件性重复探测 | 区分速度与加速度 |
| 1.8–2.4s | 观察碰撞或转向 | 估计动力学类型 |
| 2.4–3.0s | 确认模型置信度 | 选择预测模型 |

这是建议的实验预算，不是要求每款游戏都必须完成所有动作。

### 如何区分瞬时速度与惯性？

以向右移动为例：

- 按下右键。
- 记录位置变化。
- 松开右键。
- 观察角色是否继续移动。

如果松开后立即停止，可能是瞬时速度模型。

如果松开后仍然继续移动，则可能存在惯性。

再通过不同持续时间的脉冲，估计速度和加速度。

### 如何区分离散格子移动？

如果一次 50ms 输入没有移动，但输入后出现固定距离的跳变，而且动作之间存在明显的动画冷却时间，那么应提高离散状态模型的概率。

但要注意：没有移动不等于离散移动，也可能是输入未生效、角色被阻挡或游戏正在动画中。

### Cavebots 特别处理

我建议：

(禁止默认键盘扫频)

如果控制说明明确表示鼠标操作，或者视觉界面强烈暗示鼠标交互，就不要再发送随机方向键。

而且 Cavebots 是单次最佳生存时间评分，重开可能清空当前最佳成绩。

它需要：

- 优先保护当前生存时间。
- 不做未经验证的破坏性点击。
- 先确定 Core 的安全位置。
- 不让指针长期停在边缘。
- 不把资源操作误判为移动操作。

## 3. 三模型残差网络，我建议这样改

不要只有三个模型，然后简单计算方差。

我建议：

$$
\hat{s}_{t+k}^{(m)}
=
f_m(s_t,a_{t:t+k},\phi_g)
$$

其中 $\phi_g$ 是在线辨识出的游戏动力学参数。

三个模型分别学习：

- Model 1：运动残差。
- Model 2：碰撞与边界残差。
- Model 3：动作响应与状态转换残差。

同时保留三个解析基线：

- 恒速；
- 带阻尼加速度；
- 离散状态转换。

最终预测误差：

$$
E_m=
\sum_k w_k
\left\|
s_{t+k}-\hat{s}_{t+k}^{(m)}
\right\|^2
$$

只有当残差网络在独立时间窗口上持续胜过对应基线，才允许它参与 MPC。

**我会否决任何仅仅因为网络输出为零，就宣称模型可靠的设计。**

---

# 四、v3 新焦点 ③：300+ 款 HTML5 游戏炼丹炉

(结论：值得做，但必须防止生成器过拟合)

我认为这是整个项目最有长期价值的研究方向。

但是我想改变它的定位。

不要把 Game Forge 当成 300 款游戏的制造工厂。

应该把它当成一个：

**通用游戏机制泛化实验室（Generalist Game Mechanism Laboratory）。**

我们真正想训练的不是识别 300 个游戏，而是理解 300 个游戏背后的共同机制。

## 1. 我建议覆盖 12 大游戏机制
| 游戏机制 | 必须随机化的因素 |
|--------|--------|
| 射击 | 弹速、弹道、敌人数量、射击冷却 |
| 躲避生存 | 危险密度、碰撞半径、移动速度 |
| 竞速 | 转向惯性、道路宽度、摩擦力 |
| 平台跳跃 | 重力、跳跃高度、落地缓冲 |
| 网格探索 | 地图大小、移动规则、能量 |
| 迷宫寻路 | 死路、钥匙、动态障碍 |
| 塔防建造 | 资源、建造成本、敌人波次 |
| 即时战略 | 单位数量、指令延迟、目标优先级 |
| 物理谜题 | 重力、反弹、绳索、开关 |
| 节奏游戏 | 反应窗口、节奏偏移 |
| 资源经营 | 收益率、成本、时间限制 |
| 鼠标交互 | 悬停、拖动、点击、菜单层级 |

另外我建议增加两种特殊测试环境：

- 纯文字和 UI 驱动的游戏。
- 3D 或强相机运动环境。

它们不一定属于同一种游戏机制，但能专门检验我们的感知降级能力。

## 2. 300 款游戏如何分配？

我建议第一批采用：

# 300 款

第一轮程序化环境规模

*建议的游戏环境分配。*

| Category | 游戏数量 |
| --- | ---: |
| 训练 | 200 款 |
| 验证 | 50 款 |
| 最终保留测试 | 50 款 |

**注意：** 这三个集合必须按生成器模板、规则组合和随机种子分组，而不能只随机拆分游戏实例。

否则会出现：

训练集有一个红色飞船游戏，测试集有一个蓝色飞船游戏。

模型实际上只是在记忆同一种游戏模板。

我建议：

- 训练集：允许模型学习机制。
- 验证集：选择模型、调节阈值。
- 最终测试集：冻结所有超参数，不参与模型选择。

更严格一点，还要保留一部分从未见过的生成器代码和机制组合。

## 3. 我最想增加的随机化维度

不要仅仅改变颜色和背景。

要随机化以下六个维度：

我还要提出一个反直觉建议：

**故意制造错误的世界模型。**

例如：

- 视觉上向右，实际物理向左。
- 红色代表安全，而不是危险。
- 同一个按键在菜单和游戏中有不同功能。
- 角色移动方向和摄像机运动方向相反。
- HUD 分数延迟 500ms 更新。

目的不是让模型学会某个固定答案，而是训练它不要盲目相信第一印象。

## 4. Game Forge 的真正价值：机制覆盖矩阵

我建议每款游戏生成后自动输出一个标签向量：

```python
GameMechanismProfile(
    continuous_motion=True,
    discrete_motion=False,
    camera_scrolling=True,
    mouse_control=False,
    keyboard_control=True,
    inertia=True,
    collision=True,
    resource_management=False,
    survival_objective=True,
    partial_observation=False,
)
```

然后统计 300 款环境在机制空间中的覆盖程度。

真正要优化的不是游戏数量：

$$
\max \operatorname{Coverage}(\mathcal M)
$$

而是尽可能覆盖未知游戏可能具有的机制组合。

同时，必须注意：我们目前没有证明这 12 类和真实隐藏游戏分布完全匹配。应把它们视为覆盖设计，而不是官方分布估计。

---

# 五、我认为 v3 最需要的四个新增模块

这是我在审查后真正想加进代码库的内容。

| 模块 | 文件建议 | 作用 |
|--------|--------|--------|
| 感知置信度管理 | `src/perception_health.py` | 控制感知模块是否可信 |
| 游戏动力学识别 | `src/dynamics_identifier.py` | 分类连续、惯性、离散和鼠标机制 |
| 事件状态机 | `src/game_lifecycle.py` | 识别开始、死亡、重开、暂停 |
| 游戏机制炼丹炉 | `src/game_forge/` | 生成环境、随机化、泛化评估 |

还有一个建议：

不要立即实现 `physics_residual_wm.py` 的完整版本。

先做一个可解释的基线库：

```text
ConstantVelocityModel
DampedAccelerationModel
DiscreteTransitionModel
PointerResponseModel
```

让它们在真实轨迹上竞争。

等到基线模型的能力边界明确以后，再引入三模型残差网络。

这样才能真正证明深度学习带来的增益。

---

# 六、最终审计裁决

# CHIMERA v3.0

(建议修改后进入 v3.1)

**保留**

- RANSAC 相机运动估计方向
- 三态感知框架
- 独立 UI Bootstrap
- 显式动作释放
- CPU P0 / GPU P1 / P2 分级
- 解析物理基线 + 残差学习方向
- Game Forge

---

**暂缓**

- 自动确认致命原型
- 仅凭单次 ROI 变化确认游戏启动
- 未经过验证的物理残差 MPC
- 未经消融的 IQL 在线接管
- 仅凭 300 款合成游戏宣称泛化

---

**必须优先修复**

1. 20 FPS 帧采样与时间对齐。
2. 基于 `obs.program` 的因果 Hero Lock。
3. RANSAC 置信度门控。
4. Scene Cut 与 Death 事件分离。
5. Forensic Ring Buffer 时间单位。
6. Bootstrap 重入状态清理。
7. 真正的端到端性能测量。

# 七、建议立即执行的实验

我给出一份非常具体的下一轮实验计划。

| 实验 | 对照组 | 关键指标 |
|--------|--------|--------|
| E1：完整帧采样 | 当前最后两帧 | TTC Recall、ID Switch |
| E2：因果 Hero Lock | 当前余弦相似度 | Hero Precision / Recall |
| E3：相机补偿 | 无 RANSAC | 运动估计误差 |
| E4：场景切换 | 当前 0.22 阈值 | False Positive / Recall |
| E5：死亡归因 | 当前最近距离法 | 误标率 |
| E6：UI Bootstrap | 当前单次变化判据 | 真启动成功率 |
| E7：动力学分类 | 统一牛顿模型 | 模型选择准确率 |
| E8：Game Forge | 普通随机游戏 | OOD 泛化表现 |

其中 E1–E6 应该先于世界模型开发。

---

# 八、我建议直接在 GitHub 上推进 v3.1

现在有一个重要区别：这轮是审查和提出修改方案，我还没有向你的 main 分支提交代码。

我建议先把下面这个修复顺序确定下来：

**CHIMERA v3.1 实施任务**  (/ 已选择)

[按选中任务开始 v3.1]

**最后我的判断：**

CHIMERA 最大的机会不是把 VLM、GRU、MPC、IQL 全部堆在一起。

而是建立一种真正能够在陌生环境中完成以下循环的智能体：

$$
\boxed{
\text{观察}
\rightarrow
\text{提出假设}
\rightarrow
\text{实验}
\rightarrow
\text{学习}
\rightarrow
\text{预测}
\rightarrow
\text{行动}
}
$$

如果我们把这套能力做扎实，CHIMERA 才有可能从一套复杂的游戏控制程序，进化成真正的通用游戏智能体。

这才是我认为值得冲击隐藏榜单的路线。🐸

![Avoid! on Steam](https://images.openai.com/static-rsc-4/oO7VMdF2Ko_Ecgeal8t8Si5PWUH5R0qw_5rSx8LWetVchRWB_FRcq6EOc1pIieQOKfdZQuNnS61AS6ClEdjxoKOXp_Gla1jb0VCtvLkCh25Nm5WhoDwuQE3Qs--5fHTESXx_dfysXchk-lCD_pHjBHBtL0EHks0jjgIRCcfLuXS8F-QlMEkf7vU7sy9GWRki?purpose=fullsize)

![Eat the Circles: Colors Game - Spela spel på Lagged.com](https://images.openai.com/static-rsc-4/AFQWd7mplGvWGOKrKbyhaHQlt5ptlZ8N4SpMZWIF38mSDZnqshDnR1hUQjAainX0NqiKc92ZRtNOmwu1rQaJlIOQBNTNHjwwC1kledoHc27pFWJ8l6LPCYYDp2QaTbn9D3xUfRPMvdTF15RMYvSRZufR8LJwVVUDR4hbic1KjPjuDS-LrPrYL2vOxE38Scpf?purpose=fullsize)

![Best CGA & Hercules monochrome games - Page 13 \\ VOGONS](https://images.openai.com/static-rsc-4/kajNu0sCA_5xqtLbglGa21EocjosLJNevNzCcTC8-khRpk4w-aKqBQaSgIel6FX7joxZZggB_J4GN58iZLU14_CqQaAgAg1gugVb8dMDfLfN3kAys7DppMNjALOxLfuTAiXEngMmPTlbmfMJisD0CkDsJyfp9lHmKOZkSyUBcmKzuEWuNWUTPumijYM26ef5?purpose=fullsize)

![This indie dev is making a Mirror's Edge-inspired freerunning game, complete with an in-game PDA that looks a lot like a PlayStation Portable | PC Gamer](https://images.openai.com/static-rsc-4/t0TI_6ReqYXgkgXZh6z-422VekGnXr1H7oVEuo9RZ94VIBjZgeFuNDjzUoSZLQrBn0GFDctx7PzX4lebIK69NlbH-Az89ey-HQczsm0f8Dl60k5lkNaY-AgWYzBWFaaIhBXB6u9xrNW9zjBe-tROtqti6goNF1P--QNj-vyL1C6-vsUdL770th5Io1DLIDVR?purpose=fullsize)

![Companion Resources to "Linear System Identification | System Identification, Part 2" | Resourcium](https://images.openai.com/static-rsc-4/MHHqO4mG_cIPUg70WGYK3OkF866Ax-eJq-Sp_8u7g4-9YgFodqb2_h7nq1QTnAT-_JWU-DEP_TOPyxg7e4nN2oGADvEM0uk9vUDLfyWUpBd839z0VOUkerfGWcJPNG3Uddv7OIUPFHQlAcZpM8CUephBrOTywsMpPEI49GTwKWCkZv0qX23TlhPp2tBDqDsQ?purpose=fullsize)

![Starscape - release date, videos, screenshots, reviews on RAWG](https://images.openai.com/static-rsc-4/JOcm1jMuhtMYC6MkDyFZL9MQnwPIC9dBW1fye1ZRn-PLUK9JzSQfrArG8pBaGDQCxp269WKXGGmjpycVoKjW5z9hMBy9TiwIClrGx8gel6qD_ASZ5F6ufNkTcWQSTTwbUMRrF2Lnw-8HvEKvXwc5yJbT0IHngvYFSOmoSwZZrM84rJ2zSS95FtAziR8hnBN_?purpose=fullsize)

![Fruit Adventure Game: Free Online Pixelated Retro Platforming Video Game for Kids & Adults](https://images.openai.com/static-rsc-4/Kn9e2Z9dod6kGddSbU6MrtVv6lppet0PanCoscXHYEJRuaezQ5eRb3up28kmjWyAQqXwxsGWNW4K-6lMjDiQRH1vtjDdhk8nOC5fuJohHFg636F-DMVduG70cVGbStH5UPxMNNYlD_AcI0GFtnmOsPlBe3LQBfDCx1usvP40Yl2lUtJ4Q33_Try7tfTW7vP8?purpose=fullsize)

![Micro Pico Racers on Steam](https://images.openai.com/static-rsc-4/aDsiO7WNEnbIoGFngD3LU6Y7m5QRP5jaAZaU_W3WNm9V65ZAGNENcntyMq7OzGk0ZF-WtbHEw9sJqlZnawr4TPsboupSHMYEdj-MT-l6Q2vfG1YRA8uV2zy7HEV4IV9SUUziB79Z_YVrBhL2SeyPz-B9woJ11wqBXJIIIDIWyOArKx_6bgUR_-bH20OuxzOD?purpose=fullsize)

---
Powered by [AI Exporter](https://saveai.net)