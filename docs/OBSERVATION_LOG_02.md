# 真机观测日志 #02：CHIMERA v3.0（吸收 6 Pro 红队升级）4 游戏实测验收

日期：2026-12-02  
代码基线：`src/neural_virtual_mod.py` (v2: RANSAC 仿射相机运动 + 双向因果主角锁 + 三态自动感知 + 死亡法医切片 + 静止 HUD 剥离定理) + `src/ui_bootstrap.py` (独立 UI Bootstrap Engine)。

![CHIMERA v3.0 4 Games Jarvis HUD](assets/practice_4games_jarvis_hud.jpg)

## 1. 关键突破：`asteroid_capitalist` 真机火控雷达级实测 & 130 ms 红线碾压

| 游戏 | 视口 | 启动时间 | `p50_step_ms` (4并发) | `p95_step_ms` (4并发) | `wall_latency_s` | 活跃实体 (均/峰) | 因果主角锁步数 | TTC 实时碰撞预警 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `off_line` | `640×640` | **0.4 s** | 33.4 ms | **66.0 ms** | 0.031 s | 8.1 / 32 | 9 | 5（实测 `TTC 0.27s!`） |
| `asteroid_capitalist` | `1600×1000` | **0.8 s** | 44.2 ms | **77.2 ms** | 0.031 s | **20.4 / 32** | **40 / 68** | **19（太空弹幕火控级！）** |
| `blarglike` | `1600×1000` | **0.4 s** | 49.2 ms | **103.6 ms** | 0.031 s | 8.1 / 32 | 7 | 3（`SYMBOLIC` 占 56/67 步） |
| `cavebots` | `1600×900` | 1.8 s | 33.6 ms | **79.3 ms** | 0.016 s | 1.5 / 21 | 0（鼠标控制） | 0 |

## 2. 本轮肉眼看图抓到的 3 条“绝世通用几何定理”

1. **动态菜单防欺骗定理（`button_roi_vanished`）**：
   - `asteroid_capitalist` 标题页背景有漂浮陨石，仅靠全局 `changed_ratio` 会误判已进入游戏。改为要求**被点击的按钮 ROI 本身消失/剧变 (`roi_changed > 0.22`)** + 放宽小按钮面积下限 `0.0020` 后，零样本直接击中 `PLAY` 进入太空战，满屏陨石、敌舰与 `TTC 0.25s~0.55s` 预警瞬间点亮！
2. **垂直堆叠菜单 vs 单按钮菜单几何排序定理（`top_priority`）**：
   - 在垂直堆叠菜单（如 `cavebots` 的 `PLAY / SETTINGS / CREDITS`）里，越靠上的居中矩形越可能是主开始按钮（之前把垂直偏好挪到 `0.52` 反而撞进了中间的 `SETTINGS`）；改为单调偏好上方（`1.0 - cy_norm`）后，多按钮菜单稳选顶部 `PLAY`，单按钮屏幕（即使在 `y=0.65`）无上方竞争者也稳中唯一按钮！下一步再叠加超轻本地 OCR 做双重保险。
3. **屏幕固定 HUD 自动剥离定理（Screen-Locked HUD Theorem）**：
   - 当相机平移（如 `cavebots` 按方向键 `cam=(+0.50, +0.02)`）时，原始帧里纹丝不动（`raw_diff < 5`）的区域在相机补偿后反而会出现伪残差。
   - **一石二鸟**：在 `neural_virtual_mod.py` 中直接过滤 `raw_diff < 5` 像素，既彻底清除了 `Energy/Iron/Stone` 等固定文字栏的伪运动框，又免费获得了**全自动跨游戏固定 HUD/分数栏定位掩码**！

## 3. 下一步进入「丰富武器库」阶段

1. **Kaggle 96 GB Pro 6000 首轮底座测速**：导出极简压测 Notebook，实测 `Gemma 4 31B` vs `Qwen3.8-Flash-Next` 在 Blackwell 上的真实步时，敲定 P1 战略 VLM 底座。
2. **落地 CHIMERA v3.0 两大核心武器**：
   - `src/physics_residual_wm.py`：移植 `HKRL` 1.7 MB 3-Model GRU 世界集成，改造为**解析牛顿基底 + 零初始化残差网络** + 512 路 CPU/GPU 并行分层 MPC；
   - `src/game_forge/`：**AI 批量铸造 100→300 款扭曲规则 HTML5 网页游戏炼丹炉**（先生成覆盖 10 种机制的首批 20 款种子游戏并在本地/Colab 无头验证！）。
