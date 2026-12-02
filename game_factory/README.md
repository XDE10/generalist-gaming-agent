# Game Factory resource catalog and Wave 10

Base: `main @ 2cce36909bec127c1791e4943f18df7ed7833bd2`

## What this is

`catalog.csv` is the normalized, de-duplicated union of four user-provided research reports:
- `report.txt` (corrected AutoPILOT / js13k / GameWorld report)
- `deep-research-report.md`
- `report2.txt`
- `report3.md`

It contains 244 unique named resources (game titles plus benchmark/environment references) after normalization/alias merging. Source-group counts are not additive because a title can appear in multiple reports:
- 54 js13k substitute games (not the hidden GGA leaderboard)
- 40 AutoPILOT benign-real-time games
- 47 unique names from the 48-row FredyGames candidate table (one duplicate merged)
- 23 explicitly named GameWorld snapshot examples (the report says 34 snapshots exist but only names these 23)
- 4 public GGA practice games
- 26 author/mechanism-neighbor candidates
- 5 additional named external candidates
- 3 additional browser/demo candidates from report2
- 30 nearest-neighbor game titles from report3
- 24 benchmark/environment references from report3 (not all are runnable games)
- 2 source repositories with license evidence but not imported (Off Line is already a public practice game; Mazocarta still needs offline WASM packaging)
- overlaps are retained as multiple source-group tags, not duplicate rows

## Status semantics

- `metadata_only`: title/benchmark reference only; no acquisition or license claim.
- `source_repo_verified`: a GitHub source repository and its license metadata/file were checked, but the browser artifact is not yet packaged and verified.
- `source_files_imported`: upstream source files and required license were copied into this repository.
- `playable` is not inferred from a source tree: the local game still needs offline browser and GGA lockstep smoke.

Only PULSE is imported as a new external source game in Wave 10. Off Line is already one of the four public practice games and is not duplicated. Mazocarta has a verified MIT source but requires a Rust/WASM build and offline dependency audit before it can be imported as a playable artifact.

## Wave 10 playable batch

- `games/external/pulse/`: upstream PULSE, pinned to `js13kGames/pulse@14d871211aab320df1d3c1e781d17590c289473d`, MIT. Local GGA adapter exposes score, best score, phase, health, and hero position.
- `games/S31_tidegrid/`: original deterministic grid-survival game.
- `games/S32_foundry_loop/`: original incremental/economy clicker.
- `games/S33_slipstream_mile/`: original non-holonomic lane-driving game.
- `games/S34_circuit_loom/`: original pointer-drag path puzzle.

The four S31–S34 games are original implementations inspired by mechanism families in the reports; they do not copy game art, source code, maps, or level layouts.

## Run

Build a separate Wave 10 overlay against your local official registry (output stays under runs/, never data/):

```bash
python scripts/build_game_factory_registry.py --official data/games.json --out runs/game_factory/games.wave10.json
```

The output preserves official entries and adds the five Wave 10 IDs as unpublished local_factory games. It does not modify the official registry. Use the local GGA API 1.3 harness with this overlay to run lockstep episodes.

Serve the repository root over localhost for manual browser inspection (do not open file:// because browser storage and pointer semantics vary):

```bash
python -m http.server 8765
```

Open:
- `http://127.0.0.1:8765/games/external/pulse/index.html`
- `http://127.0.0.1:8765/games/S31_tidegrid/index.html?seed=42`
- `http://127.0.0.1:8765/games/S32_foundry_loop/index.html?seed=42`
- `http://127.0.0.1:8765/games/S33_slipstream_mile/index.html?seed=42`
- `http://127.0.0.1:8765/games/S34_circuit_loom/index.html?seed=42`

Each local game exposes `window.__GGA_BENCH__`. This is a local test adapter, not a hidden-game API or permission to read game internals in the Kaggle Agent. The scored Agent must still act from pixels and official observation fields.

## Safety and data boundaries

- Unknown license means no source download/copy/redistribution.
- Public practice / substitute / benchmark titles are not evidence of hidden-game identity.
- `data/` is read-only; this PR does not modify it.
- This Wave 10 manifest is separate from the frozen 20-game Forge scoring catalog. It does not silently expand the existing 20-case benchmark or change official registry semantics.
- Do not use the catalog to write game-title-specific Agent policies. Use it for mechanism coverage, data acquisition and held-out evaluation.
