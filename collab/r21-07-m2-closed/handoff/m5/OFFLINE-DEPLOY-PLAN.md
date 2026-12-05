# R21-07 offline B deploy plan

Static preparation in `D:/Codex/Artifacts/gga-r21-07/deploy` only. No Colab/Kaggle allocation, no sealed assets, no repo writes.

## Trust closure

| Role | Path | SHA256 (pinned) |
|------|------|-----------------|
| Production `g4-game.py` | `gga-r21-02/.../borrowed-eyes/g4-game.py` | `e655a718…0d65d30` |
| Coordinator overlay base | `gga-r19-gates/.../argon-overlay.zip` | `02e1f94d…ec6e4e` |
| Clean B bootstrap | `gga-composer-dispatch/.../b-r2.zip` | `92ab7fae…dd27e2` |
| Model attach (cell 06) | `gga-r21-06/build/frozen/.../cell_06.py` | `b4f81baa…11fee2` |
| Flash-Next launch (cell 10) | same tree `cell_10.py` | `8ff828a4…0925c` |
| Declarations index | `gga-r21-05/static/m5/r21-05-inventory.json` | `3a37f318…6d6bcf0` |

Packer: hardened `build_r21_07_b_card.py` (from R21-06). **Reject** `gga-b-r21-06-card.zip` (`70ec5ac4…`).

## Five gates (all must pass on one candidate SHA)

1. **G1** — `builder/`: `build_review.py` + `test_build_attestation`
2. **G2** — `tests/`: authorized G2/G23 copies
3. **G3** — `evidence/m3/`: verified JSON + hash closure
4. **G4** — `timing/`: perf + M2 UI68 harness dry-check
5. **G5** — this dir: `verify_pins_offline.py` then `--pack`

## Layout policy

- Remote root `/content/gga-b-r21-07`, lane `r21-07`, argv `argon-coordinate.py r21-07` (never `b`).
- Symlink only `prep.json`, `drive.conf`, `harness`, `official`, `browsers` from `gga-public-pair`.
- **Never** `upstream` / `upstream/o1` / `GGA_O1_DIR`.
- Games only: `s22_sigil_deck`, `asteroid_capitalist`, `s21_survivor_draft`, `blarglike` (seed 42, 12000 frames, 31 HUD).

## Commands

See `recovery-release-commands.json` and `prepare_offline_deploy.ps1`.

## Blockers (current)

- Canonical **R21-07 M2 rebuild** export dir not pinned yet (`<R21-07_M2_REBUILD_DIR>`).
- **G1–G4** not all green on that candidate.
- **Warm** Cell20 serving receipt (AutoRound INT4 + NEXTN/EAGLE) not capturable offline.
- **Controller** release authorization and durable four-game mirror absent.
- Do **not** pack until G5 dry pins pass without error.