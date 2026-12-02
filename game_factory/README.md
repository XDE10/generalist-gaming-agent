# Game Factory resource catalog and Wave 10

This batch turns four supplied research reports into an auditable acquisition queue and five local browser games. It is separate from the frozen S01–S20 Forge scoring catalog.

Original branch base: `main @ 2cce36909bec127c1791e4943f18df7ed7833bd2`.

## Resource catalog

`catalog.csv` contains **273 named resource records** reconciled from `report.txt`, `deep-research-report.md`, `report2.txt`, and `report3.md`: 218 individual game records, 7 game-series references, 1 game mod, and 47 benchmark, environment, dataset, competition, platform, or research references. These are resource records, not a claim that 273 independent playable games have been acquired.

The CSV retains aliases, resource type, source groups, report names, source links, repository identity, license evidence status, acquisition status, and notes. Multi-value fields use `|`. Report-provided links remain discovery leads until independently verified.

`catalog_audit.json` records the four source-file SHA-256 hashes, report text locations, alias decisions, excluded references, and reproducible counts. For JSON reports, evidence line numbers refer to the decoded `full_report` field. The source reports themselves are not republished here.

Important source groups overlap; their counts must not be added together:

| Source group | Records |
| --- | ---: |
| js13k substitute games | 54 |
| AutoPILOT benign real-time games | 40 |
| FredyGames candidate table | 47 |
| Explicitly named GameWorld snapshot examples | 23 |
| Public GGA practice games | 4 |
| Author/mechanism neighbors from earlier reports | 26 |
| Report 3 nearest-neighbor games and series | 37 |
| Report 3 benchmark/environment references | 37 |
| Report 3 dataset references | 4 |
| Report 3 research-game examples | 7 |

The other source groups and complete type counts are in the audit file. The GameWorld report claims 34 snapshots but only names 23; the remaining 11 are not invented. The FredyGames table repeats Freaky Towers, leaving 47 unique reported names. The former title *Holy Invasion of Privacy, Badman!* is an alias of *What Did I Do to Deserve This, My Lord?*, not a second game.

The imported **PULSE** is identified by `js13kGames/pulse`. The reports do not establish that the FredyGames title **Pulse** is the same implementation, so `Pulse (FredyGames reference)` remains a separate unverified record. Its license does not inherit the imported source's MIT license. Other generic or series names also require implementation-level identity checks before acquisition.

## Acquisition status and licensing

| Status | Count | Meaning |
| --- | ---: | --- |
| `metadata_only` | 267 | Named reference; license remains unknown and no source is copied. |
| `source_repo_verified` | 5 | Repository/license evidence is recorded, but this batch does not import or certify a browser artifact. |
| `source_files_imported` | 1 | PULSE source and its MIT LICENSE are included. |

Only six repository records currently have verified MIT license evidence in `acquisition_manifest.json`. The four existing public practice games are not duplicated. Mazocarta still needs a reproducible Rust/WASM build and an offline dependency audit before import.

Source availability, license evidence, browser interaction, and official GGA evaluation are separate checks. Neither a catalog row nor a source import is evidence of hidden-game identity or Kaggle score improvement.

## First browser batch

| ID | Game and mechanism | Score | Variation |
| --- | --- | --- | --- |
| `w10_pulse` | PULSE: pointer steering, charge and release combat | Upstream kill/pulse score | Upstream randomness; deterministic seed not supported |
| `s31_tidegrid` | Tidegrid: turn-based grid survival and pursuit | 100 points per beacon | `?seed=42` controls beacon respawn; same seed resets on retry |
| `s32_foundry_loop` | Foundry Loop: mining, selling and investment | Current held credits; spending reduces current score | Fixed economy; seed does not change rules |
| `s33_slipstream_mile` | Slipstream Mile: inertial steering, throttle and traffic avoidance | Distance survived | `?seed=42` controls traffic; same seed resets on retry |
| `s34_circuit_loom` | Circuit Loom: continuous orthogonal pointer paths through ordered checkpoints | 100 points per valid circuit | Two fixed alternating puzzles; seed does not change layouts |

PULSE is pinned to `js13kGames/pulse@14d871211aab320df1d3c1e781d17590c289473d` with its MIT license and a local adapter. S31–S34 are original mechanism exercises; no source, art, maps, or level layouts were copied from the catalog's commercial games.

All five expose `window.__GGA_BENCH__`. Best score is the highest score reached **within the current page session**, including retries. It updates during play; page reload starts a fresh benchmark session. Saved browser leaderboards do not seed the benchmark result. Adapter phases are `loading`, `menu`, `playing`, and `gameover`; metadata includes the existing Forge bridge's `seed_id` and `human_reference` fields.

The adapter is for local test instrumentation. A scored Agent must continue to use pixels and official observation fields; the catalog does not justify title-specific policies.

## Run and validate

Serve the repository root:

```bash
python -m http.server 8765
```

Open the corresponding local page:

- `http://127.0.0.1:8765/games/external/pulse/index.html`
- `http://127.0.0.1:8765/games/S31_tidegrid/index.html?seed=42`
- `http://127.0.0.1:8765/games/S32_foundry_loop/index.html?seed=42`
- `http://127.0.0.1:8765/games/S33_slipstream_mile/index.html?seed=42`
- `http://127.0.0.1:8765/games/S34_circuit_loom/index.html?seed=42`

Static catalog/license/JavaScript validation and registry protection checks:

```bash
python scripts/validate_game_factory.py
python -m unittest discover -s tests -p 'test_game_factory_registry.py' -v
```

Real browser interaction smoke, with the static server still running:

```bash
npm install --no-save playwright@1.57.0
npx playwright install --with-deps chromium
node scripts/smoke_game_factory_browser.mjs
```

The browser smoke checks all five entry points, live score adapters, isolation from old browser scores, refresh reset, and absence of external requests or browser/HTTP errors during the exercised interactions. It also checks Tidegrid movement, reward, terminal/retry and same-seed replay; Foundry spending and retry peaks; Slipstream throttle; and Circuit Loom valid/invalid/out-of-bounds paths and retry. It does not exercise every game state or certify full-duration offline operation.

Set `GAME_FACTORY_SCREENSHOTS` to an output directory to retain five inspection screenshots. CI uses Ubuntu 24.04 and uploads these screenshots as a workflow artifact. `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` can select an already installed compatible Chromium binary for local use.

## Official registry overlay

With the official local data bundle present, create a separate overlay:

```bash
python scripts/build_game_factory_registry.py --official data/games.json --out runs/game_factory/games.wave10.json
```

The builder preserves existing registry rows and top-level metadata, adds five unpublished `local_factory` entries, rejects ID collisions and invalid game paths, and refuses to overwrite the input or write under `data/`. The frozen `games/forge_games.json` is unchanged.

This overlay prepares the five entries for the local GGA integration. **Official GGA API 1.3 lockstep evaluation and ten-minute multi-seed regressions remain unverified**; the browser smoke is not a substitute for those runs. The official data bundle is not present in GitHub CI.

The repository-wide CHIMERA workflow also has five existing failures on main `bca9a458c5660a1daad091567607d4305baa369c` (three R07 `irrevocable_prefix_unproven` checks and two Wave 8 evidence-lifetime checks). The matching baseline is [run 46881556005](https://github.com/XDE10/generalist-gaming-agent/actions/runs/46881556005). Current Wave 10 and full-suite results are attached to [PR #6](https://github.com/XDE10/generalist-gaming-agent/pull/6).

