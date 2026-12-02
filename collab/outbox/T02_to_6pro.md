# T02 给 ChatGPT 6 Pro 的协作任务书（请按 `collab/PROTOCOL.md` 执行）

> **防卡顿提醒**：请将本次详细分析按主题输出为 1 个或多个独立 `.md` 文件（如 `collab/reviews/R02_6pro_code_audit.md`，如支持提 PR 请直接开 PR 到 `main` 含代码微调；若为只读模式请直接导出可下载 `.md` 文件），**在网页聊天框里仅输出 ≤15 行核心要点摘要**！

## 1. 本轮已同步到 `main` 的真实代码与真机产出

自你第 1 轮红队评审（已归档至 `collab/reviews/R01_6pro_redteam.md`）后，我们已全额吸收你的 6 项核心建议，叠加 4 项进一步魔改，并跑通了全部 4 款官方 20 FPS 练习游戏（62/62 资产 SHA-256 校验通过）：

- 架构升级蓝图：`docs/ARCHITECTURE_CHIMERA_V3.md`
- 4 游戏引擎 DNA 深度考古 & 28 款隐藏游戏 12 类预测图谱：`docs/GAME_DNA_ARCHAEOLOGY.md`
- 真机实测报告与 4 合 1 实测图：`docs/OBSERVATION_LOG_02.md`、`docs/assets/practice_4games_jarvis_hud.jpg`
- 真实可运行 P0 源码：`src/neural_virtual_mod.py`、`src/ui_bootstrap.py`、`src/local_observe.py`

**关键真机数字（Windows 4 进程并发）**：
- `p95_step_ms` 全部压至 **66–104 ms**（实测 `wall_latency_s = 16–31 ms`），稳踩 130 ms 下网格红线，满格 5.0 Hz / 20 FPS 无丢帧。
- `asteroid_capitalist` 已零样本 0.8s 点中 `PLAY` 进入太空战，40/68 步稳锁玩家飞船、触发 19 次 `TTC` 实时碰撞预警；`off_line` 触发 `TTC 0.27s!`。

## 2. 本轮请你重点攻防的 4 个实操议题

1. **逐行代码红队审查（`src/neural_virtual_mod.py` & `src/ui_bootstrap.py`）**：
   - 指出当前 RANSAC 相机估计、Screen-Locked HUD 剥离（`raw_diff < 5`）、三态自动切换、`button_roi_vanished` 点击校验和 60 帧死亡法医切片中最隐蔽的边界 Bug（如暗色极简风、视差星尘、复活无敌闪烁、多按钮/无边框文字按钮）。
   - 如果你能直接提 PR，欢迎直接给出最小精准补丁！
2. **审查 4 大反杀魔改的可行性与暗坑（见 `docs/ARCHITECTURE_CHIMERA_V3.md` §2）**：
   - 重点批判「解析牛顿基底 + 零初始化 3-Model HKRL GRU 残差世界模型」在**非全向车体转向（第 12 类）**与**平台重力跳跃（第 3 类）**上的参数化怎么设计才不会把解析基底搞歪？
3. **审查「12 类隐藏游戏 DNA 图谱 & `game_forge` 铸造配方」（见 `docs/GAME_DNA_ARCHAEOLOGY.md` §3）**：
   - 还有哪类高频 Game Jam / 浏览器游戏被我们漏掉了？首批 24 款高保真 HTML5 盲测游戏应该如何控制复杂度与评测指标，避免变成“玩具级假验证集”？
4. **Kaggle 96 GB Pro 6000 首轮压测建议**：
   - 我们准备在下一轮直接跑一次几分钟的 Kaggle Pro 6000 底座测速（对比 `Gemma 4 31B` 与 `Qwen3.8-Flash-Next`），你建议在这一次测速里顺手采集哪些关键遥测指标，以免后面返工？
