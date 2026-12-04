# CPU perception check

Ran the E v2 source on all 68 archived current JPEGs from 34 approved development games, using four CPU workers. Inputs are only the 15 s and 20 s snapshots. Real game-area crop state was initialized once per game and advanced over the two sampled frames. This is a sampled crop/tracker audit, not a replay of live frame history or movement evidence.

The current controller API does not define a literal `s.blobs`. The test ran the real `CtlTracker.update` and counted `CtlTracker._objects` outputs, while the supported controller APIs for blob queries include `s.find` and `s.moving`. Tracker object counts ranged 23–91. The actual crop removed part of the screen in 62/68 frames.

## Baseline

- At least one zero-button snapshot in 11/34 games, both snapshots zero in 10/34 games, 21/68 frames zero.
- 0/68 above 25, because production returns at most 14. Exactly 2/68 hit the 14 cap.
- 24/68 in the suggested count band of 3–16. This band measures count, not precision.
- The image batch completed in 2.705 s.

Visual spot-check of both snapshots for each target:

- 2048: zero boxes. The keyboard-driven board provides no evidence that tile boxes should be treated as buttons.
- Minesweeper: zero boxes despite visible covered cells and the restart-face control.
- Gomoku: zero boxes despite a visible board. The intended targets are intersections and are not independent rectangular controls.
- Cruel Mines: zero boxes. Neither archived scene exposes an identifiable tile outline, so visible counter text is not evidence of a clickable cell.
- Hanafuda Koi-Koi: one box on the HUD title/score at each time. Both visible card rows are missed.
- S39 Relic Draft: four boxes per frame. Both sampled scenes are game-over and the detected boxes target text/scene decoration, leaving the visible Retry control undetected. No active draft-card scene is present.

## Isolated rectangle variant

Added full-crop channel edge contours, a normalized area/shape filter and overlapping-box suppression, retaining the existing 14 cap. No runtime or package files changed.

- 5/68 frames empty, 3/34 games with any empty, and 45/68 in the count band.
- 27/68 hit the 14 cap, up from 2/68, so the gain in count is accompanied by saturation.
- The broader variant found visibly aligned Hanafuda cards and S39 Retry, and some Minesweeper cells. It also picked Minesweeper digit glyphs, keyboard-only 2048 cells, Cruel Mines HUD text, and irregular pseudo-boxes formed at Gomoku intersections.
- Conclude that this variant is too noisy to promote. There are no offline verified click receipts or labeled target classes supporting a universal count quota. Visual target judgments above are qualitative spot-checks.

Grok 4.7 High was dispatched via its CLI. It identified the current half-resolution edge components, three-side closure and 14 cap, then hit the 100 s budget before returning a complete result. The measured batch, overlays and comparison are Codex fallback work. E remains pinned.
