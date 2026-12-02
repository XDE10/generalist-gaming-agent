# CHIMERA v3.1 implementation notes

Base: `4cef5b5eef411030fcede7bfcd2b60474c6bf9ad`
Working branch: `codex/chimera-v3.1-redteam-fixes`

## Implemented in this branch

### Neural Virtual Mod
- Processes every supplied `obs.frames` image instead of dropping all but the last two.
- Associates each sampled frame with an estimated frame index and looks up the scheduled keys in `obs.program`.
- Does not backfill current `obs.held` keys into historical frames when no matching program interval exists.
- RANSAC ego-motion now returns a conservative confidence derived from inlier ratio, reprojection residual, scale, and rotation checks. Low-confidence estimates are not used for camera compensation.
- Removed the rule that treated every raw-stationary pixel as HUD; stationarity alone cannot distinguish HUD from static scenery.
- Scene-cut detection now combines histogram discontinuity with changed-pixel ratio. It remains a heuristic, not a death detector.
- Forensic records are appended per processed source-frame transition and pruned by elapsed time to a three-second window. Scene-cut proximity only creates unconfirmed hazard candidates; it never marks an entity as a confirmed lethal cause.

### Hero candidate scoring
- Per-frame scheduled actions are used for motion/action alignment.
- The resulting score remains a heuristic candidate score, not proof of player identity. The current visual pipeline still lacks semantic hero confirmation and a full lagged causal estimator; use it as a candidate-ranking feature only.

### Lifecycle and Bootstrap
- Added `GameLifecycle`; scene cuts are orthogonal to death and respawn.
- Death requires repeated explicit health-zero or death-UI evidence. Respawn requires repeated post-death hero/gameplay evidence.
- The visual-only Neural Virtual Mod does not yet produce authoritative health-zero/death-UI signals; therefore death/respawn remain unconfirmed until an OCR/HUD adapter feeds those signals.
- Bootstrap re-entry resets attempt state while preserving a re-entry counter.
- Re-entry mode is explicit; elapsed game time is no longer used as a proxy for death.
- Bootstrap transition verification requires sustained global change evidence. Candidate exhaustion and prolonged blank/loading states do not silently declare success or issue blind clicks.
- Local observation no longer treats a scene cut as a confirmed death/re-entry trigger.

### Dynamics Identifier
- Added a conservative online classifier for instantaneous velocity, inertial motion, discrete-grid motion, and pointer-driven response.
- It consumes already-observed probes only; it does not issue exploratory actions.
- It rejects invalid or insufficiently aligned samples and reports UNKNOWN until enough evidence exists.

### Game Forge
- Added a 20-entry deterministic mechanism seed catalog spanning 18 families and multiple control/dynamics types.
- These are seed specifications and randomization axes, not 20 finished playable HTML5 games.
- Holdout is defined by mechanism family group to discourage train/test leakage.

### Tests
- Added deterministic unit tests for dynamics classification, lifecycle separation, and catalog integrity.
- Added synthetic OpenCV tests for per-frame forensic sampling, low-feature camera confidence, bootstrap re-entry reset, and candidate exhaustion.
- Added GitHub Actions workflow to run the test suite on this branch and PRs to main.

## Known limitations / follow-up before merge

1. `frame_idx` for entries in `obs.frames` is reconstructed from the current frame and sequence length. Confirm the official runtime's exact timestamp/frame semantics and dropped-frame behavior before relying on it for production causal labels.
2. Hero lock is not yet a full lagged cross-correlation model over all entities. The score is explicitly heuristic and must not authorize high-risk control by itself.
3. Scene-cut detection is still a visual heuristic. Death and respawn require an OCR/HUD or other independent lifecycle signal.
4. RANSAC confidence is a conservative engineering score, not a calibrated probability. Validate on camera pan, parallax, rotation, zoom, and foreground-dominant scenes.
5. DynamicsIdentifier is not yet wired into the production Agent policy. Integrate it only after safe probe scheduling and per-game scoring-mode constraints are available.
6. The 20 Game Forge entries are experiment specifications. The HTML5 renderer, automatic game generation, scoring adapters, and OOD benchmark runner remain future work.
7. Local four-game score and end-to-end Kaggle latency tests have not been run by this change. The CI suite covers synthetic/unit behavior only.

## Acceptance gates
- CI unit/synthetic ablation tests pass.
- Run local protocol replay on all four practice games; verify frame indices and forensic retention against actual observation metadata.
- Compare Hero candidate precision/recall with and without scheduled-action alignment.
- Measure camera compensation error on fixed-camera, translation, parallax, rotation, and low-texture clips.
- Measure bootstrap false-success rate, not only successful startup time.
- Do not enable model-based MPC or lethal-prototype reflexes until these gates pass.
