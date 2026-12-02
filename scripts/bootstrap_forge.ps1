# One-shot Forge pipeline bootstrap (Windows)
$ErrorActionPreference = "Stop"
$Root = "D:\Projects\generalist-gaming-agent"
Set-Location $Root
$env:GGA_HEADLESS = "1"
$env:GGA_GAMES_JSON = "D:\Codex\Artifacts\generalist-ggc-registry\games.forge_merged.json"
& "$Root\.venv\Scripts\python.exe" "$Root\src\game_forge\merge_registry.py"
& "$Root\.venv\Scripts\python.exe" "$Root\scripts\run_forge_lockstep.py" --seconds 8
Write-Host "Done. See runs/forge_regress/all_summary.json"
