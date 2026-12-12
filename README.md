# Generalist Gaming Agent

主线从 ozertuu 的公开 Notebook 演进而来。0.429 是作者报告的原版公榜成绩，当前通用版需单独计分。通用策略保留在单文件 `agent.py` 中，默认关闭样例专用路由。

## 从截图到输入

1. 模型就绪后，Actor 直接观察当前画面。预热期间，只有操作说明明确给出开始键时才试按一次。
2. Coach 在后台规划。实时模式由 Actor 或控制器操作，回合模式由 Coach 决定下一步。切换场景或裁剪范围后会丢弃旧回复。若规划期间有输入执行，发送回合动作前还会比较目标附近的像素。目标变化时，后续动作要等到一条目标仍有效的独立拖拽才会恢复。这是启发式检查，动画也可能影响判断。
3. 所有输入共用 SDK 的程序时间线。拖拽和定时按键等待必要步骤完成，持续按键允许及时转向。滚轮与其他动作分段发送。切换控制来源后，尚未发送的旧片段作废。
4. 下一帧回执用来区分获准、拒绝、替换与丢失。Coach 可以看到输入来源、实际开始时间和画面变化。画面变化不能证明得分增加，模型对 HUD 的读数也仅作估计。真实计分只留在评测端。

## 样例路由开关

默认使用通用 Agent。要启用作者的四个样例解法，在评测命令前加 `GGA_SAMPLE_ROUTES=1`，例如把下面命令的游戏换成 `off_line`。设为 `0` 或取消该环境变量即可切回通用版。

启用后，分发器按作者原有的公开游戏 ID 或样例说明开头识别 `asteroid_capitalist`、`blarglike`、`cavebots` 和 `off_line`。其他游戏仍走通用 Agent。启用时需保留相邻的 `reference/` 目录；运行时从原版 Notebook 读取样例模块。官方公开数据缺少计分读取器时，本地样例只核验动作和录像，分数记为空。

## 复现一局

1. 在 Kaggle Linux 环境中，按 `reference/kernel-metadata.json` 挂载比赛数据、Pennyroyal v2.5.3、缓存、Qwen3.8-Flash-Next W4A16 和 MTP 草稿模型。另挂载 14 游戏练习包 `teddybrown414/gga-practice-pack`，包内有 `gga_practice/` 和 `games.json`。
2. 按原版 Notebook 的 **Config and common setup** 和 **Launch Qwen3.8-Flash-Next** 两节准备环境、启动服务。准备好官方 SDK 对应的 Playwright Chromium 和录像用 FFmpeg。保留 `CHUNK=8192`、`MAMBA_CACHE=16`，等 `http://127.0.0.1:8001/health` 返回 200。Agent 默认请求模型 `flashnext`，复用已启动的服务。
3. 在仓库根目录执行以下命令。把 `PACK` 设为练习包的实际挂载目录，每局使用一个新的仓库外输出目录。本机运行记录统一放在 `D:/Codex/Artifacts/` 的任务子目录。

```bash
python evaluate.py --game canvas_cruiser --seed 42 --minutes 5 \
  --harness-dir /kaggle/input/competitions/generalist-gaming-agent \
  --pack-dir "$PACK" --out /kaggle/working/gga-runs/canvas-s42-01
```

比较时固定 SDK、模型服务、游戏、seed 和时长。练习包的归一化参考值是暂定值，尚无人类实测基线。

### 读懂结果

- `RESULT.json` 中的 `ok` 表示本地验收通过。失败原因在 `fail_reasons`。程序检查有效时长、可解码的非纯色截图、非空录像、协议与回执。至少一次非 skip 输入须获准且未同时报告同工具丢失。通用局还需收到局内正式模型回复，预热和终局后回包不计。纯样例脚本免模型检查。模型 HTTP 出错即使重试成功，也会标记本地验收失败。
- `score` 为 SDK 分数，`raw_best` 为原始峰值，`raw_terminal` 和 `terminal_state` 来自结束时 SDK 保留的最后一次读数。最后一次采样失败时，它可能早于终帧。没有读取器的公开样例允许空分数。
- `actions.jsonl` 每行对应一次决策。对照 `frame`、`mode`、`command`、`program_left_s` 和 `receipt` 检查交接。`raw_peak` 在回执时记录，`peak_observed_s` 是观察时间，不能据此把变化归给某个动作。
- `coach_stats.calls` 按逻辑轮次计数，`http_requests` 和 token 用量按实际请求汇总，含续写、回退与兼容重试。`wire/` 保留请求与响应，`frames/` 和 `video/` 用于复查画面。

### 离线回归

使用 Python 3.11 或更新版本，安装比赛 SDK 的依赖、Pillow 与 NumPy。从仓库根目录运行以下命令。测试使用合成画面和模拟回复，无需游戏包、模型服务或 GPU。

```bash
GGA_SAMPLE_ROUTES=0 PYTHONPATH=/kaggle/input/competitions/generalist-gaming-agent \
  python -B -m unittest discover -s tests
```

## 对照

`reference/` 原样保存作者的 Notebook 和挂载配置。迁入时通用 Agent 的 SHA-256 为 `84f438ad2d39a04d28134c1593a64d1eb653014f659864bbeac5a7d18639ea1f`。旧 CHIMERA 主线保存在 Git 提交 `cc67f172fd3a6ff2b93eef66a0f2708c8d6961c2`。[ozertuu 原作](https://www.kaggle.com/code/ozertuu/gga-agent-0-429)
