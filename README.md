# Generalist Gaming Agent

主线基于 ozertuu 公开的 0.429 Notebook，保留 [nihilisticneuralnet 的 QwenFN](https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent?scriptVersionId=373376666) 及通用开局、Actor、Coach、控制器和 live/turns 流程。0.429 是原作者报告的公榜成绩，通用版单独计分。

## 按任务读源码

| 要追查的问题 | 入口 |
| --- | --- |
| 这一拍谁能发动作，何时接收异步回复 | [agent.py](agent.py) 的 `Agent.step` 和 `QwenAgent._step` |
| 开局点击、菜单识别 | [opening.py](player/opening.py) |
| 动作解析、时长、SDK 编译 | [actions.py](player/actions.py) |
| 画面窗口与试玩归属 | [history.py](player/history.py) |
| 提示词、HTTP 追问、上下文和 Python 工具 | [model.py](player/model.py) |
| 控制器编译、运行与反馈 | [live.py](player/live.py) |
| 落定、读盘、路径和重复执行 | [turns.py](player/turns.py) 与 `QwenAgent._check_search` |
| 实时与分析共用的像素接口 | [vision.py](player/vision.py) 和 [tracking.py](player/tracking.py) |
| 隔离执行环境与共用权限 | [worker.py](player/worker.py) 和 [sandbox.py](player/sandbox.py) |

实时控制器可用 `CODE: keep` 继续、`CODE: none` 交回 Actor、`CODE: rollback` 恢复上一份有 SDK 接受记录且换下时未报错的源码。回退时重新校验源码，重建计时和记忆。本局只留一份，换游戏后清空。

仓库内直接运行 `evaluate.py`。只接收一个文件的环境用 `python export_agent.py /path/to/submission.py` 生成可改名的单文件。交付文件不入库。模块版的 `agent_sha256` 覆盖入口和全部模块，可用 `python export_agent.py --sha256` 复核。用 `--agent /path/to/submission.py` 评测独立文件时，记录该文件的实际 SHA-256。

## 样例路由开关

默认使用通用 Agent。要启用作者的四个样例解法，在评测命令前加 `GGA_SAMPLE_ROUTES=1`，例如把下面命令的游戏换成 `off_line`。设为 `0` 或取消该环境变量即可切回通用版。

启用后，分发器按作者原有的公开游戏 ID 或样例说明开头识别 `asteroid_capitalist`、`blarglike`、`cavebots` 和 `off_line`。其他游戏仍走通用 Agent。启用时需保留相邻的 `reference/` 目录；运行时从原版 Notebook 读取样例模块。官方公开数据缺少计分读取器时，本地样例只核验动作和录像，分数记为空。

## 复现一局

1. 在 Kaggle Linux 环境中，按 `reference/kernel-metadata.json` 挂载比赛数据、Pennyroyal v2.5.3、缓存、Qwen3.8-Flash-Next W4A16 和 MTP 草稿模型。另挂载 14 游戏练习包 `teddybrown414/gga-practice-pack`，包内有 `gga_practice/` 和 `games.json`。
2. 在 Kaggle 环境的仓库根目录运行 `python launch_sglang.py`，并准备好录像用 FFmpeg。脚本校验原版 Notebook 后只执行环境准备和模型服务两节，以 `--context-length 98304`、`MAMBA_CACHE=32`、`CHUNK=8192`、`MAXREQ=2` 启动或核验服务。看到 `SGLang ready` 后再评测。直接运行原版 Notebook 会使用它自己的旧配置。
3. 在仓库根目录执行以下命令。把 `PACK` 设为练习包的实际挂载目录，每局使用一个新的仓库外输出目录。本机运行记录统一放在 `D:/Codex/Artifacts/` 的任务子目录。

```bash
python evaluate.py --game canvas_cruiser --seed 42 --minutes 5 \
  --harness-dir /kaggle/input/competitions/generalist-gaming-agent \
  --pack-dir "$PACK" --out /kaggle/working/gga-runs/canvas-s42-01
```

Agent 默认请求本机 8001 端口的 `flashnext`。Coach 使用 96K 窗口，预留本轮图片、输入与续答空间，裁剪时保留约 36K 的最近完整对话。已有服务配置不符时，启动脚本会报错并保留原进程。

比较时固定 SDK、模型服务、游戏、seed 和时长。先看归一化分，再看原始最高分、动作回执、模型回复和录像。练习包的归一化参考值是暂定值，尚无人类实测基线。

## 对照

`reference/` 原样保存作者的 Notebook 和挂载配置。迁入时通用 Agent 的 SHA-256 为 `84f438ad2d39a04d28134c1593a64d1eb653014f659864bbeac5a7d18639ea1f`。旧 CHIMERA 主线保存在 Git 提交 `cc67f172fd3a6ff2b93eef66a0f2708c8d6961c2`。[ozertuu 原作](https://www.kaggle.com/code/ozertuu/gga-agent-0-429)
