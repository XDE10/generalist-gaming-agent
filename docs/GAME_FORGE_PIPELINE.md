# Game Forge 本地管线（Lockstep + Registry + OOD Holdout）

## 一键准备

```powershell
cd D:\Projects\generalist-gaming-agent
.\.venv\Scripts\python.exe src\game_forge\merge_registry.py
```

在 `D:\Codex\Artifacts\generalist-ggc-registry\` 生成合并 registry。Linux 默认输出到 `runs/forge_registry/`。官方 registry 只读。

## 1) Lockstep + `__GGA_BENCH__` 回归

```powershell
$env:GGA_HEADLESS="1"
$env:GGA_GAMES_JSON="D:\Codex\Artifacts\generalist-ggc-registry\games.forge_merged.json"
.\.venv\Scripts\python.exe scripts\run_forge_lockstep.py --seconds 10
```

产物：`runs/forge_regress/<game_id>/summary.json` + `frame_*.jpg` + `all_summary.json`。

## 2) 本地评测 registry

- 官方：`data/games.json`
- Forge 合并：将 `GGA_GAMES_JSON` 指向生成的 `games.forge_merged.json`
- `forge/` 前缀 entry 由 `gga/spec.py` 解析到仓库根 `games/`
- HTML 在 serve 时注入 `__ggaGroundTruthRead`（`data/gga/forge_bridge.py`）

用官方 runner 跑 Forge 单局示例：

```powershell
$env:GGA_GAMES_JSON="D:\Codex\Artifacts\generalist-ggc-registry\games.forge_merged.json"
$env:GGA_HEADLESS="1"
python -m gga.runner --game s03_drift_dodge --agent random --minutes 0.5
```

（需在 `data/` 目录下或 `PYTHONPATH` 含 `data`）

## 3) OOD `mutate=1` holdout

清单：`games/forge_holdout_mutate.json`（20 款 × `?seed=42&mutate=1`）

```powershell
.\.venv\Scripts\python.exe scripts\run_forge_holdout_mutate.py
```

内部通过 `GGA_PAGE_QUERY` 追加 URL 查询串。

## 午睡后快速验收

1. `all_summary.json` 中 `failures == 0`
2. 随机打开 `runs/forge_regress/s07_spire_climb/frame_02_play.jpg` 确认 lockstep 截图
3. `summary.json` 的 `last_probe.reader.state` 应为合法 GGA 状态
