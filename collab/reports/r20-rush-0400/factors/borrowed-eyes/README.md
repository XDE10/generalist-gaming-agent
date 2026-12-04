# Borrowed Eyes CPU evidence

`GGA_BORROWED_EYES_CTL=1` opts into this candidate. The baseline has SHA-256
`531e042cab9fe792fe7559514a89e86733b24c77a1bcd520f3e5b417a4f393d8`.
The generated `agent.py` has SHA-256
`24d2a74b9429315c3015a56271b00ade9ee463e3844f7562dffb25289278c593`.
Apply `borrowed-eyes.patch` to the monolithic 130 ms candidate. The build source
and the published patch should produce the same candidate before composition.

## Outcome evidence

1. Match an accepted receipt to the emitted tool and effective frame.
2. Use the image of the actual effective grid before the SDK applies input.
3. Require a later observation at the end of the entire program with no
   interruption, drop, notice or held input. Compare visual changes with two or
   more duration-matched neutral intervals from the same visual neighborhood.

A pair of verified no-effect trials at the same click target hides that target
from button proposals for 10 grid intervals. Missing evidence clears the
consecutive failure streak. The controller requests handoff after six verified
no-effect outcomes, using SDK input release followed by a new Coach request
with the failure summary and prior controller source. A bounded calibration
can obtain neutral samples after two matching, fully completed, visually
static attempts whose baselines are missing. It returns up to three neutral
grids and runs at most once in 80 grids. Moving scenes and interrupted
programs do not qualify for this calibration. Neutral calibration is an
observable change in policy when this switch is on, so time and quality need
to be measured in the G4 arm.

Directions are reported only after a completed single-direction action with
observed movement of the same tracked player after camera adjustment. If the
player cannot be tracked, the set is empty. The visual button detector can
miss dense or low-contrast UI and can also propose non-interactive rectangles.

The defeat handoff requires a fresh Coach SCREEN marker and an unchanged view
matching that request. There is no hard-coded CaveBots ID, runtime timestamp
or score rule. A live detection rate still requires measurement.

## Verification

Run from the GGA repository root, with its Python dependencies and Playwright
Chrome, using `python -B verify.py --browser`. Omitting `--browser` runs the
transaction fixtures only. The test expects the archived Crate diagnostic JSON
in the sibling `crate-diagnosis` directory and finds the existing pinned SDK
under the 130 ms test fixture.

- `cpu-results.json` records three authored controllers compiled and run against
  locally rendered 2048, Minesweeper and replicated-dev Relic Draft. The visible
  delta measures a changed screenshot after the attempted inputs, with no score
  or verified gameplay-effect claim.
- `cpu-transaction-results.json` records missing-baseline behavior, bounded neutral
  calibration, cooldown, six verified transaction outcomes, SDK input release
  and current-view versus stale Coach markers.
- The Crate check consumes the preexisting export for frame 301/319 and eight
  recorded ArrowDown wall events. The effective-frame transaction uses synthetic
  imagery, since the archive has no 319-point screenshot. No sealed-game source
  was opened or used for the patch.
- No model-generated controller or GPU run was used for these checks.
