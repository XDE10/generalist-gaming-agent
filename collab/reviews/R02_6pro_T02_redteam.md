# R02 — CHIMERA v3.0 红队复核与实验设计

审阅基线：`main @ fa373514079dd96c087c96b02ee8264d0b01ca76`
任务书：`collab/outbox/T02_to_6pro.md`
协议：`collab/PROTOCOL.md`、`docs/PROTOCOL_FACTS.md`

> 本文严格区分仓库可见事实、工程推断和待验证假设。本文是代码/架构评审，不代表已在 Kaggle RTX Pro 6000 上完成模型测速，也不代表 24 款 HTML5 盲测游戏已经存在。

## 0. 执行摘要

1. v3 的 RANSAC 相机估计、三态感知和 UI Bootstrap 值得保留，但目前的若干阈值是启发式，不是经校准的置信概率。
2. `raw_diff < 5` 不能证明像素属于 HUD；它也会屏蔽静态场景。应改成时空位置先验 + 相机运动一致性 + HUD 状态持久性。
3. `button_roi_vanished` 是有价值的必要证据，但不能单独证明进入 gameplay；必须做多帧、多区域的状态转换验证。
4. 60 条记录若每个 5Hz Agent 决策只写一条，代表约 12 秒而非 3 秒；若目标是 3 秒，应按源帧或 elapsed_s 存储并裁剪。
5. 物理残差模型必须采用机制条件化的解析先验：非全向车体用车体坐标/航向动力学，平台跳跃用分段接触状态与跳跃按压时长；不可用统一二维牛顿基底硬套。
6. 12 类 DNA 图谱覆盖面不错，但遗漏了增量/放置经营、匹配消除/卡牌、体育/弹道、打字/文字反应、社交/节奏变体等常见 Game Jam 机制。
7. 首批 24 款应是 12 类 × 2 个结构不同的游戏，不是 24 个换皮副本；按生成器家族留出 OOD 测试，报告成功率、分数归一化、恢复率、时延和尾部风险。
8. Pro 6000 的模型对比必须同时测服务质量和任务质量：TTFT、TPOT、队列延迟、端到端延迟、显存峰值、CPU/GPU 利用率、输出有效率、VLM 计划成功率及 130ms deadline miss rate。

---

## 1. 源码红队：`src/neural_virtual_mod.py`

### 1.1 RANSAC ego-motion：主导运动不等于相机运动

当前实现使用 `goodFeaturesToTrack` + LK 光流 + `estimateAffinePartial2D`，并把仿射矩阵的平移量当作背景位移。它在固定镜头、纹理充分、背景占多数、相机仅平移/轻微相似变换时有用，但以下场景容易产生系统性误判：

- **视差星尘/多层背景**：不同深度层具有不同运动，单一仿射模型只能拟合某一层；RANSAC 选中的“多数层”未必是静态世界背景。
- **前景占屏多数**：Boss、大型飞船、近景墙体或大面积粒子占据多数特征点时，RANSAC 会把前景运动当作 camera motion。
- **低纹理暗色场景**：有效角点不足时，函数返回零位移；零位移不是“相机静止”的证据。
- **旋转/缩放/透视**：Partial affine 能拟合小旋转与等比缩放，但下游若只保留 dx/dy，就丢失 rotation/scale；3D 透视和镜头滚转不应被压成二维平移。
- **镜头震动/屏幕闪烁**：全局位移可能来自 hit shake 或特效，而非世界相机。
- **低帧率/时间戳不规则**：固定 20FPS 假设会让速度估计错误，必须用真实 elapsed_s 差值并识别重复帧、跳帧。

建议返回完整质量结构，而不只是 dx/dy/inlier ratio：
`(dx,dy,rotation,scale,inlier_ratio,median_reprojection_error,spatial_coverage,confidence)`。
置信度至少同时考虑内点比例、残差、特征点空间覆盖（不能全挤在一个角落）、变换幅度和相邻帧一致性。低置信度时应显式输出 `camera_motion=UNKNOWN`，禁止将其默认为零速；下游关闭世界速度/TTC 推断或退回相对屏幕坐标。

**关键实验**：固定镜头、纯平移、平移+缩放、旋转、两层视差、前景占屏 70%、粒子风暴、暗色低纹理、全屏闪烁，每种至少 100 段、多个速度档。指标：平移误差（归一化视口/帧）、角度误差、变换错误接受率、拒绝率、下游 TTC false-positive。

### 1.2 Screen-Locked HUD（`raw_diff < 5`）并非定理

两个相邻原始帧中变化小的像素，可能是 HUD，也可能是：
- 静态天空/纯色墙面/固定地图纹理；
- 运动物体恰好停留或低速移动；
- JPEG 量化/颜色变化低于阈值的对象；
- 镜头平移中的视差零流区域。

因此直接将这些像素从差分图清零会漏掉静态场景中的运动边界、玩家停顿或低对比度危险物。建议改为 `HUD likelihood map`，结合屏幕坐标长期稳定、重复帧、矩形/文本结构、相机运动时的坐标锁定，以及区域内 OCR/颜色状态变化。HUD mask 只能降低背景候选权重，不应硬删除原始观测。

### 1.3 三态模式切换阈值缺乏滞回与多证据

当前以 motion_ratio 的固定阈值和 stable_count 切换 SYMBOLIC / SCENE / TRACKING，潜在问题：
- 菜单动画或小范围粒子让 motion_ratio 偏高；
- 快速但规则的弹幕可能被判成 SCENE，反而丢弃可追踪信息；
- 低帧率游戏每次观测变化很大，短窗口比例失真；
- 模式在阈值附近抖动，导致 HUD 输出和下游策略反复切换；
- “没有稳定实体”不能证明是文字/符号游戏。

建议引入 3–5 个观测的滞回、最短驻留时间、独立的 scene-cut 事件，以及连续置信分数。模式判定特征应包括全局流一致性、局部流熵、track survival、OCR/UI 结构、帧间时间差、图像分辨率/压缩质量。SCENE 不是“把实体追踪全关掉”，而是降级到区域/事件层并保留原始候选。

### 1.4 Scene Cut、Death、Life Lost、Respawn 必须分开

`motion_ratio > 0.22` 不能区分爆炸、镜头震动、Boss 阶段、重开、死亡或关卡转换。特别是多命复活游戏：掉命可能只表现为角色闪烁、短暂消失、重生位置变化，完全没有全屏 scene cut。

建议独立事件：
- `SCENE_TRANSITION`：视觉场景结构变化；
- `LIFE_LOST_SUSPECTED`：生命 HUD 减少/角色死亡动画；
- `DEATH_CONFIRMED`：Game Over/死亡 UI 或可信生命归零；
- `RESPAWN_SUSPECTED`：玩家实体重新出现；
- `INVULNERABILITY_WINDOW`：闪烁/无敌保护状态（需避免把闪烁当作 track loss）。

法医系统应先标记 `SUSPECTED_HAZARD`，不能仅凭死前最近实体就写入 `CONFIRMED_LETHAL`。需结合相对速度、碰撞几何、接触时间、HUD 生命变化、事件前后实体轨迹及负对照。

### 1.5 60 帧死亡切片的时间基准

协议给出的 `obs.frames` 是 20FPS 每个 200ms 决策间隔的 4 张源帧；Agent.step 约 5Hz。若 ring buffer 每次 update 只 append 一条，则 maxlen=60 是约 12 秒，不是 3 秒。建议：
- 以 `frame_idx` 为主键，`elapsed_s` 为时间基准；
- 每张源帧都存最小状态，或每帧保留关键帧+逐帧动作区间；
- 按 `current_elapsed_s - record.elapsed_s <= 3.0` 裁剪；
- 死亡归因使用真实 100–400ms 窗口，不用“回看 2–8 条记录”这种隐含频率假设；
- 对动作精确对齐使用 `obs.program.start_frame/end_frame`，并考虑 program 被替换、dropped/reload/relaunch 与帧间隔异常。

---

## 2. 源码红队：`src/ui_bootstrap.py`

### 2.1 button ROI changed 是必要信号，不是成功证明

`roi_changed > 0.22` 能过滤部分动态背景误报，但以下操作也会改变被点击 ROI：
- hover 颜色、按压动画、焦点框；
- SETTINGS / CREDITS 等次级按钮打开面板；
- 按钮短暂消失后又恢复；
- 弹窗移动或滚动；
- 页面加载动画恰好经过按钮区域。

相反，成功进入游戏时按钮可能仍然留在画面（HUD overlay、暂停提示、透明按钮），导致 false negative。

建议用状态转换证据融合：
1. 被操作元素的局部变化；
2. 菜单/弹窗结构变化；
3. HUD/游戏场景证据（分数、生命、游戏对象、世界运动）；
4. 连续 2–3 个观测的稳定性；
5. 如果动作是键盘输入，不能要求 click ROI 变化；
6. 失败时回到候选队列，但对破坏性操作（重开/退出/购买/重置）提高门槛。

### 2.2 无边框文字按钮与多按钮排序

当前矩形轮廓/中心/顶部优先级适合部分菜单，但“最上方居中矩形就是 Play”不是通用规则。多按钮菜单可能把 Settings、难度选择或广告卡片排在上方；无边框文字按钮、圆形按钮、侧边菜单和图标按钮会漏检。

建议 OCR 文字、文本语义、邻近图标、按钮可点击视觉特征、controls brief 与局部变化联合打分。排序不能只看 y 坐标；需要把候选标签分类为 START / CONTINUE / SETTINGS / QUIT / RETRY，并使用当前 lifecycle state 约束动作集合。若 OCR 缺失，保持低置信度并使用安全探测，不可把坐标 fallback 宣称为接近 100% 成功。

### 2.3 Loading/blank 守卫与超时恢复

黑色/白色极简游戏可能被当作 loading；真正加载条也可能持续超过固定次数。超时后不应自动盲点。建议区分静态游戏菜单、loading、黑屏错误、资源加载进度，并设定低风险等待+重新观察+有限次数的恢复状态。

### 2.4 Bootstrap 状态机建议

推荐显式状态：
`INITIAL → LOADING → CANDIDATE → ACTION_SENT → VERIFYING → GAMEPLAY`
失败分支进入 `RETRY_CANDIDATE` 或 `NEEDS_SEMANTIC_HELP`。重入必须由独立 lifecycle evidence 触发，并清理上轮 tried keys/points/last frame/candidate；不能用 elapsed_s > 常数代替“已经死亡”。

---

## 3. 物理残差世界模型：非全向车体与平台跳跃

核心原则：解析基底不是一个通用牛顿方程，而应是**按机制选择的可解释先验**。残差网络只学习基底未解释的偏差；不确定时回退到保守基线。

### 3.1 第 12 类：非全向车体转向 / 漂移赛车

不能把 `left/right` 当作屏幕坐标的 `ax`。控制改变航向/角速度，而非直接横向平移。最小状态建议：
`s=(x,y,v,theta,omega,slip,road_frame,contact)`
动作：
`u=(throttle,brake,steer)`，每项归一化到 [-1,1]。

可解释基底：
[
\dot{x}=v\cos\theta - v_{lat}\sin\theta,\quad
\dot{y}=v\sin\theta + v_{lat}\cos\theta
]
[
\dot{v}=a_t\,throttle-c_dv|v|-a_b\,brake
]
[
\dot{\theta}=\omega,\quad
\dot{\omega}=k_s v\,steer-c_\omega\omega
]
[
\dot{v}_{lat}= -c_{lat}v_{lat}+k_{slip}v\omega
]

注意：在屏幕坐标 y 向下的约定下，角度符号要统一；相机/道路坐标变换要独立估计。参数辨识要分阶段：
- 安全直道：短油门脉冲估计加速度/阻力；
- 松油门：估计阻尼；
- 低速小转向：估计 steer sign 与 yaw gain；
- 中速转向：估计转弯半径和侧滑；
- 刹车探测单独执行。

禁止在弯道/悬崖/未知碰撞区做高幅扫频。使用小幅对称探测、动作后观察、置信区间；不确定时不让残差模型接管。若画面只有车体朝向和相对道路边界，可先学习“转向后轨迹曲率”而不是强行还原真实速度。

### 3.2 第 3 类：平台跳跃 / 可变跳高

平台跳跃具有离散接触状态和分段动力学，不是全程恒定加速度。状态建议：
`s=(x,y,vx,vy,on_ground,jump_held,coyote_timer,jump_buffer,platform_id)`
动作：
`u=(left/right,jump_pressed,jump_held)`。

空中基底：
[
\dot{x}=v_x,\quad \dot{v}_x=a_xu_x-c_xv_x
]
[
\dot{y}=v_y,\quad \dot{v}_y=g
]

跳跃初始冲量：
`vy ← -J`（屏幕 y 向下）。
可变跳高可用按压窗口参数化：
`g_eff = g_hold` when jump is held and `vy < 0` and hold timer below cap; otherwise `g_eff = g_release`。
落地/墙碰撞是事件转换，不应由连续残差近似：
- ground contact：vy=0，on_ground=True；
- ceiling contact：vy=max(vy,0)；
- platform edge：接触状态解除；
- coyote time / jump buffer 是离散窗口计时器。

关键风险：误判地面接触、动画/无敌闪烁、相机滚动、按住跳跃被 watchdog 延长。实验应先估计重力/跳跃冲量，再估计按压时长对顶点高度的影响；一次只改变一个变量。使用短跳/长跳配对测试，禁止在未确认平台边缘安全时做长按探测。

### 3.3 模型选择与残差训练纪律

- 先用模型族分类器在 `constant_velocity / inertial_vehicle / platformer_hybrid / discrete_grid / pointer` 中选择候选基底。
- 每个模型维护独立参数和不确定度，不要把 3 个 GRU ensemble 成员当成 3 种物理机制。
- 训练目标至少包含多步位置误差、碰撞/接触事件误差、速度方向误差和事件时间误差。
- 按游戏局/机制家族划分验证集，不能随机打散相邻帧造成泄漏。
- 只有在多个预测 horizon（0.2/0.4/0.8s）上显著优于对应解析基线，且最差 10% 场景不恶化，才允许 MPC 使用残差。
- 零初始化只保证初始残差输出为零，不保证解析基底正确，更不保证“天然超越恒速”。

---

## 4. 12 类 DNA 图谱：遗漏机制与 24 款盲测设计

现有 12 类已覆盖 shooter、racing、platformer、grid、tower defense、physics puzzle、click puzzle、snake、stealth、rhythm、economy、pseudo-3D。建议补充/显式拆分以下高频 Game Jam 原型：

1. **Idle / Incremental / Clicker**：离散点击、自动增长、升级成本曲线、离线/延迟收益。
2. **Match-3 / Tile / Card Battler**：棋盘状态变化、连锁消除、拖拽/点击、回合资源。
3. **Sports / Pool / Golf / Ball Trajectory**：角度-力度反演、弹性碰撞、目标落点。
4. **Typing / Word / Trivia / Dialogue**：纯文本 UI、输入焦点、有限时间、规则理解。
5. **Survival Craft / Arena Horde**：敌群、资源拾取、武器冷却、阶段升级。
6. **Rhythm / Timing / One-button arcade** 应细分为节拍窗口和物理时机两种任务，不能混成一个“单键”类别。
7. **Steering / Lane change / Endless runner** 与非全向车体模型应分开，因为一类是车体转向，一类是车道离散切换。
8. **Multi-screen menu / hidden-object / inventory puzzle**：页面层级、拖放、滚动、道具组合。

### 4.1 首批 24 款：12 家族 × 2 结构变体

建议每类两款使用不同关卡拓扑、对象生成器和交互规则；不是仅改颜色、速度或键位。24 款分成：
- 12 development seeds：每类一款，允许调试；
- 6 validation seeds：不同地图/规则组合；
- 6 blind holdout seeds：生成器参数、布局拓扑、brief 模板都冻结且不可用于调参。

如果需要估计 OOD，最好额外保留**整类机制留出**，例如训练不包含 sports/typing，最后才测试；只留随机种子仍不足以证明机制泛化。

### 4.2 防止玩具级假验证集

每款游戏至少包含：
- 可验证的胜负/分数 oracle（如 `window.__GGA_SCORE__`），并提供统一 reset/seed 接口；
- 至少 3 个难度档、多个地图/布局种子；
- 一种非平稳变化（波次/速度/规则阶段）；
- 一种干扰（动态背景/视差/遮挡/闪烁/误导 UI）；
- 一种控制陷阱（输入锁帧、按键延迟、pointer hover、watchdog hold）；
- 一种部分观测或不完整 brief；
- 统一运行时限和 deterministic replay。

### 4.3 评测指标

不能只报告“启动成功率”和平均分。每款游戏、每个机制家族至少报告：
- `normalized_score`：相对随机策略、简单规则策略和可解 oracle 的归一化分数；
- `success_rate` / `completion_rate`；
- `time_to_first_valid_action`、`time_to_gameplay`；
- `action_effect_rate`：发出的动作中实际生效比例；
- `invalid_action_rate`、`death_rate`、`restart_rate`；
- `score_per_game_second`、资源效率；
- perception：Hero precision/recall、track ID switches、TTC precision/recall；
- runtime：step p50/p95/p99、wall latency、deadline miss、CPU/GPU peak memory；
- robustness：最差 10% 分数、跨种子方差、OOD drop、恢复成功率。

对比策略：random、hand-coded generic baseline（不得含公开游戏特化）、VLM-only、VLM+bootstrap、VLM+perception、world-model shadow、MPC enabled。用相同种子配对比较，报告 bootstrap CI，而不是单次高分。

---

## 5. Kaggle RTX Pro 6000 96GB 首轮 VLM 底座压测遥测清单

目标不是只测“哪个模型 tokens/s 高”，而是判断它能否在无网、单卡、总 9 小时的竞赛约束下提供有用战略指令，同时不影响 P0 130ms 本地响应预算。

### 5.1 模型/运行配置必须固定记录

- 精确模型仓库/版本/权重 hash、量化方式、dtype、上下文长度；
- vLLM/SGLang 版本、CUDA/驱动、GPU 型号与功耗/时钟；
- image resolution / crop / patch 数、视觉 token 数；
- system prompt、brief 长度、输入历史长度、输出 token 上限；
- cold start / warm start、batch size、并发数、KV cache 配置；
- 是否开启 prefix cache、chunked prefill、speculative decoding；
- 任何依赖是否已包含在离线 Kaggle 镜像，不能依赖互联网下载。

### 5.2 延迟与吞吐遥测

逐请求记录原始时间戳：
- request enqueue、GPU dispatch、first token、last token；
- TTFT、TPOT、total generation latency；
- queue wait、prefill time、decode time；
- prompt tokens/s、generation tokens/s；
- input/output token 数、图像 token/crop 数；
- p50/p90/p95/p99/max，超时率和请求失败率；
- 不同 prompt 长度、图像尺寸、输出长度下的延迟曲线。

### 5.3 GPU/CPU/内存遥测

- GPU utilization、SM active、memory bandwidth（若工具可用）、功耗/温度/时钟；
- allocated/reserved/peak VRAM、KV cache 使用率、OOM；
- CPU 利用率、线程数、RSS、解码/预处理时间；
- GPU 空闲期、P0 与 VLM 同时运行时的 step 延迟；
- P2 训练打开/关闭的 paired latency impact。

不要仅凭 `vlm_inflight` 锁就宣称 GPU 无争抢；必须测 P0-only、VLM-only、P0+VLM、P0+VLM+P2 四种负载。

### 5.4 任务质量与竞赛 deadline

每个模型使用相同的固定样本包，包含菜单启动、规则解释、Hero 候选判断、危险解释、下一步目标、失败复盘。记录：
- structured output validity / schema pass rate；
- 控制动作是否合法、是否满足 max_keys/max_steps；
- 目标识别与规则解释准确率；
- 建议被执行后是否产生预期状态变化；
- VLM 过期指令率、无效宏率；
- step p50/p95/p99、wall_latency、130ms local deadline miss rate；
- 每个成功游戏决策的 GPU 秒数/总 tokens。

建议至少做三轮：冷启动、热稳定、长时间热运行（观察 KV cache/内存碎片/温度降频）。对每个候选模型同时给出质量-延迟 Pareto，而不是只按 tokens/s 排名。

**关键定义**：协议的约 120–130ms 是 `Agent.step()` 本地预算估计，必须和 gateway wall latency / 实际生效帧分别记录。不要将 VLM 慢环推理耗时直接等同于 Agent.step；慢环应异步并设置指令 TTL。

---

## 6. 建议的优先级与 Kill Gates

### P0（先做）
1. 将 scene-cut / death / life-lost / respawn 分离。
2. 取消 raw pixel stationarity == HUD 的硬掩码。
3. 为 RANSAC 加空间覆盖与变换质量门控。
4. Forensic buffer 改用 frame_idx + elapsed_s，而非 update 次数。
5. Bootstrap 成功验证增加多帧 gameplay 证据。

### P1（真实盲测前）
6. Hero Lock 使用 `obs.program` 的 frame interval 和 lagged response，不把相关性称为因果证明。
7. 增加 nonholonomic vehicle / platformer hybrid 两类基底。
8. 扩充 24 款游戏盲测机制与 OOD split。
9. 建立统一遥测 schema 和配对模型基准。

### Kill Gates
- RANSAC 错误接受率超过 5% 的场景家族：关闭相机补偿。
- Bootstrap false-success > 1%：不允许自动交接 gameplay。
- Hero precision 未达到预设门槛（建议先 0.95）前：不允许 Hero 身份触发高风险自动闪避。
- 世界模型多步误差未显著优于对应解析基线：只运行 Shadow Mode。
- VLM+P2 令 P0 p99 或 deadline miss 显著恶化：禁用 P2。
- 合成集平均分上升但最差 10% 下降超过预设容忍度：拒绝合并。

## 7. 最终建议

CHIMERA v3 的核心价值应是“快速辨识陌生游戏机制并安全适应”，不是在公开练习游戏上堆更多规则。建议先把感知与生命周期证据链做可靠，再让机制条件化解析模型提供可解释基线，最后才让 GRU residual / MPC 争取增益。所有架构性能宣称都必须附上运行环境、样本数量、统计分位数和对照组。

本报告不建议直接把未验证的“第 5 秒超越恒速”“P99 <40ms”“近 100% 启动”等目标写成事实；这些应保留为可证伪实验假设。
