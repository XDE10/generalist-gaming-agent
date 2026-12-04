# GGA 官方协议第一手核实笔记（源码级真相）

来源：直接读取官方竞赛包 `gga/protocol.py` (API `1.3`)、`gga/inputs.py`、`gga/lockstep.py`、`games.json`、`submission/agent.py`、`kaggle_evaluation/gga_gateway.py` 与 `kaggle_evaluation/gga/gga_inference_server.py`。

## 1. 实时时钟与「130 ms 生死红线」

- **虚拟锁步时钟（Lockstep）**：游戏运行在 `FPS = 20`（每帧 50 ms），决策网格点每 `CADENCE = 4` 帧（**200 ms**）触发一次。游戏在 `step()` 期间**不会暂停**。
- **命中下一网格点的真正门槛**：回复必须在观测发出后 **3 帧（150 ms）** 内到达游戏（扣除双程 gRPC 传输后，**`step()` 本地计算预算约 120–130 ms**），才能在下一个 200 ms 网格点生效。
  - 若 `step()` 耗时 250–350 ms，实际决策频率会跌落至 **2.5 Hz（400 ms）甚至 1.67 Hz（600 ms）**。
  - 若 `step()` 稳在 **<30 ms**，可打满完整的 **5.0 Hz 闭环**，且每次 `obs.frames` 白送 **全部 4 帧无丢帧 20 FPS 高清原图**！
- **超时与熔断**：单次决策硬上限 `DECISION_LIMIT_S = 90 s`（正式评测超时直接结束该局并保留当前最高分；抛出异常则自动降级为 `skip`）。

## 2. 观测与精确因果对齐字段（`Observation`）

- `obs.image`：当前网格点完整视口 JPEG（分辨率随游戏变化，如 `640×640`、`1600×900`、`1600×1000`）。
- `obs.frames`：自上一网格点以来的 `(elapsed_s, jpeg)` 列表（20 FPS，每步 4 帧，最后一张即 `obs.image`）。
- `obs.history`：上一观测到 `obs.frames` 之间的最多 8 帧均匀抽样（若踩进 130 ms 红线则为空，因为 `obs.frames` 已无损覆盖）。
- `obs.frame`：当前精确整数帧号；`obs.elapsed_s`：本局游戏秒数（新游戏开始时重置回接近 0）。
- `obs.held`：`{"keys": [...], "buttons": [...], "pointer": [x, y] or None}`。
- `obs.program`：正在运行的输入程序列表，每步精确包含 `{"keys", "buttons", "x", "y", "start_frame", "end_frame"}`。
  - **关键价值**：结合 `obs.frame` 与 `obs.program`，可对过去每一帧（50 ms 粒度）做到**零时间错位的 `(frame_t, exact_action_t, frame_{t+1})` 因果对齐**！
- `obs.last_action`：含 `tool`、`ok`、`error`、`received_frame`、`run_frame`、`wall_latency_s`（实测双程延迟）、`frame`（实际生效帧）、`replaced`、`dropped`（含 `reload`/`relaunch` 整页重启通知）。
- `obs.info`：对全部 32 款游戏提供 `description`、`controls`、`remaining_s`、`width`、`height`、`fps`、`grid_frames`、`watchdog_frames`、`max_keys`、`max_steps`；`game_id`/`title`/`genre` **仅在 4 款公开练习游戏中存在**，隐藏游戏不提供。

## 3. 动作空间与 `sequence` / `skip` 精确语义

- 11 种工具：`click`, `move`, `drag`, `scroll`, `press_key`, `hold_keys`, `key_down`, `key_up`, `wait`, `sequence`, `skip`。
- **`sequence` 精度高达 1 帧（50 ms）**：
  - 最多 `MAX_STEPS = 200` 步，每步指定完整按住的 `keys`（最多 8 键）、`buttons`、可选指针 `(x, y)`（必须成对提供或都不提供），以及 `duration_ms` 或 `duration_frames`（整数帧，每帧 50 ms）。
  - **单帧防冲突规则（`gga/inputs.py:schedule`）**：同一帧内若出现“按了又松 / 松了又按 / 移动两次指针 / 带键移动后立刻松键”，该步及后续步骤会被顺延 1 帧。
  - 最后一个状态的默认看门狗保持时间为 `MAX_HOLD_MS = 10_000 ms`（10 s），之后全部释放；如需立刻松开，末尾加一个空状态 `duration_frames: 0` 步。
- **`skip`**：不打断正在执行的 `obs.program`，也不延长其看门狗；任何非 `skip` 回复都会替换当前剩余程序。

## 4. 评测机制、顺序持续学习与 Kaggle 省卡红利

- **硬件与约束**：单卡 NVIDIA RTX Pro 6000（96 GB Blackwell），无互联网，总运行时 ≤ 9 小时（32 局 × 10 分钟 = 5.33 小时墙钟下限），模型加载在 `Agent.__init__` 完成，**不计入第 1 局游戏时钟**（网关先发 `{"ping": True}` 等就绪）。
- **公私混排 + 单实例跨局复用**：32 款游戏按加盐哈希顺序打乱（公私榜混排），整个 32 局评测只构造一个 `Agent()` 实例，天然支持跨局记忆与持续适应。
- **多文件提交**：`/kaggle/working/` 会被加入 `sys.path`，支持模块化 `src/` 导入。
- **Save & Run All 省额度机制**：非正式评测时，`GGAInferenceServer.run_local_gateway()` 自动写出 `placeholder` `submission.parquet` 后退出（只耗几分钟加载验证，不空烧 6 小时个人配额）；正式 Submit 后的 32 局重跑由官方评测池执行。

## 5. 四款公开练习游戏核心特征（`games.json`）

| 游戏 | 类型 | 视口 | 计分口径 | 人类参考分 | 关键机制/陷阱 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `asteroid_capitalist` | Action | 1600×1000 | 击杀美元（累计/多命重开） | 5760 | Click Play；WASD/方向键飞 + 鼠标瞄准 + 按住左键连射；死后点 Play 重开 |
| `blarglike` | Adventure | 1600×1000 | `floor × nutrients`（多命重开） | 902 | 任意键开始；方向键逐格回合移动（动画中按键被忽略）；每步（含撞墙）耗电；电量为 0 按 `R` 重开 |
| `cavebots` | Strategy | 1600×900 | **单次最佳战斗生存秒数**（重开清零，赢计 600） | 600 | Click PLAY；左键挖矿、右键移 Core、悬停+Q/W/E/R建造；**光标停在边缘会持续滚屏**；开局不能浪费秒数 |
| `off_line` | Racing | 640×640 | 留在绿线上的时间（多命重开） | 781 | Space 开始与死后重开；方向键沿绿线、吃蓝避橙；重开后关卡序列同种子重置 |
