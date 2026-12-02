# R03 — PR #1 live-regression fixes

Task: `collab/outbox/T03_pr1_live_regression.md`
Branch: `codex/chimera-v3.1-redteam-fixes`
Base protocol: `collab/PROTOCOL.md` and `docs/PROTOCOL_FACTS.md`

## Implemented fixes

### Regression 1 — P0 latency from running heavy vision on all four source frames
- Every `obs.frames` image now goes through quarter-DCT decode, grayscale frame differencing, histogram transition check, and a timestamped forensic record.
- Expensive RANSAC, connected components, and entity tracking run only on source-frame offsets 2 and 4 (10Hz) when the normal four-frame observation is present.
- For shorter frame batches, the last available frame is used for the heavy pass.
- Heavy-frame timestamps drive motion velocity; light-frame timestamps preserve the full 20Hz event/forensic timeline.
- This is a compute-budget correction, not yet a measured live latency result. The user's Windows four-game live rerun remains the acceptance test for p95 <100ms and 5Hz lockstep.

### Regression 2 — Bootstrap verification baseline and candidate-exhaustion deadlock
- Bootstrap now captures an immutable `_pre_action_frame` before each candidate action.
- Verification compares every follow-up observation against that original pre-action snapshot, not the immediately previous post-action frame.
- Transition thresholds were lowered to detect small but persistent gameplay changes; click ROI remains an additional signal, not the only signal.
- Two consecutive positive observations hand off to gameplay.
- Failed candidates are marked tried and the engine advances to the next candidate.
- After three consecutive candidate-exhaustion turns, an active nonblank scene yields control by setting `bootstrap_uncertain=True` and returning `None`. This prevents a full-episode wait deadlock while explicitly telling the caller that startup was not confirmed.
- `local_observe.py` now records `bootstrap_uncertain` and attempt count in its summary.

### Regression 3 — Hero candidate tracking returns when program intervals are absent
- Exact `obs.program` frame intervals remain preferred.
- When no program interval covers a source frame, the boundary `obs.held` keys are used as a best-available fallback rather than forcing the action direction to zero for all historical frames.
- The score remains a heuristic candidate score; it is not causal proof and must not alone authorize high-risk actions.

## Automated validation

GitHub Actions on branch head `9850b3ccb43b6145a19057e43761b26e6ad7d0f2`:
- Two workflow runs completed successfully.
- `python -m unittest discover -s tests -v`: **16 tests passed**.
- Added regression coverage for:
  - four light frames but exactly two heavy passes per observation;
  - 20Hz forensic records and frame indices;
  - Hero candidate tracking with held-action fallback and no program intervals;
  - bootstrap pre-action baseline verification across repeated observations;
  - candidate-exhaustion safe handoff with `bootstrap_uncertain`;
  - re-entry state reset.

## Not yet verified

- This CI run is synthetic/unit coverage only. It does not execute Chrome, the official GGA lockstep engine, or the four live practice games.
- The expected p95 improvement to below 100ms and restoration of the observed game step counts must be confirmed by the user's Windows four-game rerun.
- If the live rerun still shows p95 above budget, profile quarter-DCT decode and per-frame histogram/diff before reducing source-frame coverage; do not silently drop forensic timestamps.

No files under `data/` were changed. No game_id-specific control rules or fixed RGB hacks were added.
