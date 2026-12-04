# R19 Kaggle paired evaluation

- Baseline: official submission source `21b22b1abdb7dbef0847f31a7b346bc41fa2f24f`.
- Candidate: PR #17 head `9610f893e7ecf437c904721ed20016e4dafb9b0e`.
- Kaggle notebook v1 uses one offline RTX PRO 6000 with the pinned W4A16 and drafter mounts, Pennyroyal and prebuilt SGLang cache. The private source dataset carries the two exact source archives.
- This diagnostic uses three Forge blindspot cases and seed 42. Both arms run for 12,000 frames at 20 FPS, with the same production model route and the original 16-consult, 6-second budget. Pair order alternates.
- The shared action-receipt counters and normalized scores are directly comparable. The candidate's causal visual-effect telemetry is additional instrumentation. Its absence on the baseline is recorded as null.
- Local preflight checks, the isolated CPU official-loader gate and the short 32-game lifecycle run are kept separately from real inference results.
- The Kaggle watcher archives status and actual outputs when the job reaches a terminal state. This job does not submit to the official competition leaderboard.