# Game Forge 深度铸造提示词（适配 Grok 4.7 / Composer 2.5 双模型异源铸造）

> **为什么推荐双模型异源拆分（绝杀防过拟合技巧）**：
> - **Grok 4.7** 胜在玩法脑洞、视觉多样性、不重样的 Game Jam 美术与奇葩机制创意；
> - **Composer 2.5** 胜在多文件工程一致性、严格遵守接口契约与一次运行零报错率。
> - **最强防过拟合打法**：把 `src/game_forge/seed_catalog.py` 里的 20 颗机制种子对半拆给两个模型（或让 **Grok 4.7 负责 `S01–S10`**，**Composer 2.5 负责 `S11–S20`**，或用其中一个造训练集、另一个造 OOD 隐藏验证集），从根源彻底杜绝“同一个模型造出的 20 款游戏长得像一套模板”的生成器过拟合！

---

## 直接复制给 Grok 4.7 / Composer 2.5 的深度铸造 Prompt

```markdown
你是一位资深独立游戏架构师（熟悉 Ludum Dare / js13k / itch.io 开源浏览器游戏生态）兼强化学习基准环境工程师。

我正在参加 Kaggle **Generalist Gaming Agent (GARC)** 离线实时网页游戏竞赛（32 款未知浏览器游戏、20 FPS 虚拟锁步时钟、每 200ms 一次决策网格、纯像素输入 + 键鼠输出）。请帮我基于仓库 `src/game_forge/seed_catalog.py` 中的种子规格，批量生成**可直接离线运行、高保真、风格与机制彼此迥异的 HTML5 网页游戏**，作为我们智能体的 OOD 泛化评测与世界模型训练炼丹炉。

### 一、本次需要你生成的游戏清单（请按需替换范围，例如 S01–S10 或 S11–S20）
请严格对应以下种子规格（每个游戏放独立子目录 `games/<seed_id>_<slug>/index.html`，单文件零外部 CDN 依赖，纯原生 HTML5 Canvas / SVG / JS，浏览器打开即玩）：

- **S01** (`shooter`, `keyboard_mouse`, `continuous_projectile`, `score_survival`): 太空/俯视角双摇杆射击，WASD 移 + 鼠标瞄准按住左键连射，带多命复活无敌帧、视差滚动星尘背景、护盾/双倍射速道具。
- **S02** (`shooter`, `keyboard`, `continuous_projectile`, `target_elimination`): 纯键盘卷轴射击（方向键移动 + 空格射击），自动卷轴背景 + 敌机波次 + 固定角落 HUD。
- **S03** (`dodge_survival`, `keyboard`, `continuous_inertial`, `survival_time`): 带明显惯性/漂移的躲避生存游戏（松键后继续滑行），障碍物速度随时间递增，主角本体呈现 Diegetic 血条。
- **S04** (`dodge_survival`, `keyboard`, `continuous_velocity`, `collect_and_survive`): 无惯性瞬时速度控制，必须在动态移动的安全区/路径内收集加分物并避开高速致死物。
- **S05** (`racing`, `keyboard`, `inertial_vehicle`, `time_trial`): **非全向车体坐标系**漂移赛车（左/右改变车头朝向角度，上/下油门刹车，带相机跟随与地面摩擦）。
- **S06** (`racing`, `keyboard`, `discrete_lane`, `avoid_obstacles`): 多车道离散切换竞速（3–5 车道），考验 50ms 时机躲避与加速节拍。
- **S07** (`platformer`, `keyboard`, `gravity_jump`, `reach_exit`): 经典横版重力平台跳跃，含尖刺、移动平台、悬崖与终点门。
- **S08** (`platformer`, `keyboard`, `variable_jump`, `collect_and_exit`): **按住跳跃时长决定跳跃高度**的可变跳平台游戏，带相机水平跟随与收集物。
- **S09** (`grid_dungeon`, `keyboard`, `discrete_grid`, `reach_goal_with_energy`): 像素风回合制网格地牢，每次移动有 **150ms 步进动画锁帧（动画期忽略输入）**，每步（含撞墙）耗能量，捡电池回能、下楼梯乘数加分。
- **S10** (`grid_dungeon`, `keyboard`, `turn_based_grid`, `collect_key_and_exit`): 回合制钥匙-门逻辑地牢，巡逻守卫随玩家行动同步走一步。
- **S11** (`maze`, `keyboard`, `continuous_or_grid`, `navigation`): 带视野迷雾（局部可见）和定时开合动态门的迷宫寻路。
- **S12** (`maze`, `keyboard`, `discrete_grid`, `escape_before_timer`): 限时分支死胡同迷宫逃脱。
- **S13** (`tower_defense`, `mouse`, `pointer_placement`, `protect_core`): 纯鼠标点击建造炮台守卫核心，资源随击杀增长，敌人波次渐强。
- **S14** (`tower_defense`, `mouse_keyboard`, `pointer_and_hotkey`, `survive_waves`): 类 Cavebots 风格：左键交互/清理、右键移动核心、**鼠标悬停地块弹出上下文提示 + Q/W/E/R 建造**，带边缘滚屏选项。
- **S15** (`rts`, `mouse_keyboard`, `command_latency`, `objective_control`): 简易即时战略：左键框选或点选单位、右键下达移动/占点指令，单位带指令响应延迟。
- **S16** (`physics_puzzle`, `mouse_drag`, `rigid_body`, `activate_target`): 鼠标拖拽（`drag`）蓄力弹射/刚体反弹物理谜题（重力+弹性碰撞墙壁激活机关）。
- **S17** (`rhythm`, `keyboard`, `event_timing`, `hit_window_score`): 精确 50–150ms 判定窗口的节奏/摆锤抓取游戏，考验精准 `sequence` 时机。
- **S18** (`resource_economy`, `mouse_keyboard`, `discrete_state_machine`, `maximize_value`): 限时资源生产-升级循环经营游戏，多面板点击与性价比权衡。
- **S19** (`text_ui`, `keyboard`, `symbolic_state_machine`, `solve_rule_task`): 纯文字/菜单/规则逻辑解谜（含误导性按钮、多级菜单，专门测试 `SYMBOLIC` 感知与防盲点能力）。
- **S20** (`camera_3d_proxy`, `keyboard_mouse`, `camera_relative_motion`, `navigate_and_interact`): 伪 3D 射线投射（Raycaster）或带缩放/旋转相机的空间导航交互游戏（专门测试 2D 光流降级到 `SCENE` 模式）。

---

### 二、必须严格遵守的 GGA 官方引擎硬契约（一条都不能破！）

1. **100% 兼容 20 FPS 虚拟锁步时钟（`gga/lockstep.py`）**：
   - 所有游戏主循环**必须**基于 `requestAnimationFrame(ts)` 或 `performance.now()` 计算 `dt`（严禁依赖 `Web Worker`、`setInterval` 异步漂移或真实墙钟视频/音频回调推动物理）。
   - 所有随机数**必须**通过 `Math.random()` 或支持 URL 参数 `?seed=<int>` 的确定性 mulberry32 生成，确保同种子可复现。
   - **零外部联网依赖**：严禁引入 CDN 字体、外部图片、外部 JS 库；全部用原生 Canvas 2D / SVG / WebAudio（可选且不能阻塞渲染启动）。
2. **多样的真实 Game Jam 启动界面 & 死后重开机制（反模板过拟合！）**：
   - 严禁把所有游戏的开始界面做成同一种样式！必须覆盖多种真实界面：
     - 垂直多按钮菜单（`PLAY / SETTINGS / CREDITS`，故意把 `SETTINGS` 放正中心坑盲点脚本！）
     - 动态背景单按钮标题页（背景有漂浮物体或粒子动画，测试防动态背景欺骗！）
     - `Press Space to Start` / `Press Any Key` / 无边框纯文字按钮 / 圆形 SVG 图标按钮
     - 0.5–1.5 秒模拟 `Loading...` 进度条（选 2–3 款加入）
   - 必须提供清晰的死亡/结算画面及可重开操作（点击 `RETRY`/`PLAY` 或按 `R`/`Space`）。
3. **统一无侵入自动评测探针（只读，不泄露给视觉画面）**：
   - 每个游戏在 `window.__GGA_BENCH__` 暴露只读状态函数（供我们的离线评测 harness 读分与打标，Agent 不可访问）：
     ```js
     window.__GGA_BENCH__ = {
       getScore: () => Number(currentScore),          // 当前/最高归一化前原始分
       getBestScore: () => Number(bestRunScore),      // 本局历史最佳单次分
       getPhase: () => "loading" | "menu" | "playing" | "gameover",
       isDead: () => Boolean(deadFlag),
       getHealth: () => Number(hp),                   // 0..maxHp
       getHeroPos: () => ({ x: normX, y: normY } | null), // 归一化 [0,1] 真值，用于测 Hero Lock Precision/Recall!
       getMetadata: () => ({
         seed_id: "S01",
         viewport: [W, H],
         human_reference: 1000,
         scoring_mode: "best_single_run" | "cumulative" | "survival_seconds"
       })
     };
     ```
   - **超级加分项**：因为暴露了 `getHeroPos()` 和 `getPhase()` 的真值探针，我们可以自动、零人工标注地评测我们智能体的 **Hero Lock 准确率、UI Bootstrap 真启动率、Death 检测 F1**！！
4. **必须内建「规则扭曲器（Adversarial Rule Mutator）」**：
   - 每个游戏支持 URL 参数 `?seed=42&mutate=1`：
     - 当 `mutate=1` 时，自动翻转至少 2 个反直觉维度（例如：配色方案彻底改变——**绿色变致死、红色变加分**；或**键位调换** WASD ↔ IJKL；或**反转水平/垂直滚动方向**；或**更改视口长宽比**如 `640×640` / `1280×720` / `1600×900`）。
5. **同步生成一份标准 `forge_games.json` 清单**：
   - 格式完全对齐官方 `games.json`：包含每个游戏的 `title`、`genre`、`viewport`、`description`、`controls`（刻意模仿官方简洁风格，甚至对 30% 游戏故意省略次要提示以测试探索能力！）、`entry`、`scoring`（含合理估算的 `reference` 人类基准分）。

---

### 三、质量与交付标准（绝不接受“玩具方块凑数”！）
- **美术与视觉多样性**：不同游戏必须有明显不同的视觉风格（深空像素风、亮色复古街机风、暗色极简线框风、羊皮纸网格风、霓虹赛博风、低对比度迷雾风），避免全都画“黑底白红方块”。
- **可玩性与真实难度曲线**：每款游戏必须有真正可玩的 60 秒以上循环，至少包含 1 个随时间递增的难度机制或策略权衡，防止挂机不动就能拿高分（`floor = 0`）。
- **交付方式**：请按批输出（建议每批 4–5 款完整可运行的独立 `index.html` + 更新后的 `forge_games.json`），每款游戏附上 3 行「机制自检表（视口 / 启动方式 / 扭曲参数）」；禁止省略代码写 `// TODO`。
```
