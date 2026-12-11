# Generalist Gaming Agent

主线以 ozertuu 公开的 0.429 Notebook 为基线。日常只修改 `agent.py`。它保留作者的通用开局、Actor、Coach、控制器和 live/turns 逻辑，默认关闭样例专用路由。0.429 是作者报告的原版公榜成绩，通用版单独计分。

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

比较时固定 SDK、模型服务、游戏、seed 和时长。先看归一化分，再看原始最高分、动作回执、模型回复和录像。练习包的归一化参考值是暂定值，尚无人类实测基线。

## 对照

`reference/` 原样保存作者的 Notebook 和挂载配置。迁入时通用 Agent 的 SHA-256 为 `84f438ad2d39a04d28134c1593a64d1eb653014f659864bbeac5a7d18639ea1f`。旧 CHIMERA 主线保存在 Git 提交 `cc67f172fd3a6ff2b93eef66a0f2708c8d6961c2`。[ozertuu 原作](https://www.kaggle.com/code/ozertuu/gga-agent-0-429)
