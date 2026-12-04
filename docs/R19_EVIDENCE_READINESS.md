# R19 evidence and readiness audit

## What the new evidence does establish

This read-only audit compared `codex/r16-g4-evidence` from `da189d8579faabec0f741c28e104ad1e88cb652f` to **`ded4412753c31be5ac045f7ad5231912066eae8a`** through the existing GitHub connection. The branch was one commit ahead and contained exactly two newly added files, both in `collab/reports/r16-g4/colab-factor-ab-20261203/`. They establish a hardware inventory and an initial transfer snapshot, not a completed experiment.

| New artifact | Observed contents | Evidence boundary |
| --- | --- | --- |
| `hardware.json` | NVIDIA RTX PRO 6000 Blackwell Server Edition; reported compute capability 12.0, memory 97,887 MiB, driver 580.82.07; 48 CPUs in affinity; Python 3.13.16 | Inventory of that captured host; no model-serving or score result |
| `initial-transfer-snapshot.json` | `collected_utc=2026-12-03T15:54:34Z`; `browser_ready=true`; `serving_ready=false`; `qualified=false`; `rows=0`; `phase=running`; 12 incomplete model files and 0 complete model files reported | Archived transfer status at 2026-12-03 23:54:34 UTC+8; it is not a current cloud-task status |

The transfer snapshot reports `model_bytes=18480103424`, not a verified complete model. No code in this development task starts, stops, repairs, or otherwise changes that cloud job. No current job state is inferred from this archived JSON.

Sources are pinned to the inspected evidence commit:

- [New hardware inventory](https://github.com/XDE10/generalist-gaming-agent/blob/ded4412753c31be5ac045f7ad5231912066eae8a/collab/reports/r16-g4/colab-factor-ab-20261203/hardware.json).
- [Initial transfer snapshot](https://github.com/XDE10/generalist-gaming-agent/blob/ded4412753c31be5ac045f7ad5231912066eae8a/collab/reports/r16-g4/colab-factor-ab-20261203/initial-transfer-snapshot.json).

## Official submission 59306034

The existing official receipt at `qwen-offline-smoke-followup/official-v1/competition-submission-attempt.json` records a successful submission command, return code 0, and reference **59306034**, for `xuedinge223/gga-r16-chimera-qwen-official`, kernel version 1, competition `generalist-gaming-agent`.

The followup README inspected at the same evidence commit still contains the archived **PENDING** status from **2026-12-03 22:24:04 UTC+8**. Neither the receipt nor the newly added transfer files supplies an official public score. This audit did not obtain a new authenticated Kaggle result, so it does not assert that PENDING remains the current platform state. `kaggle_public_score` and `official_target_met` remain null in R19 reports.

- [Submission receipt](https://github.com/XDE10/generalist-gaming-agent/blob/ded4412753c31be5ac045f7ad5231912066eae8a/collab/reports/r16-g4/qwen-offline-smoke-followup/official-v1/competition-submission-attempt.json).
- [Archived followup status](https://github.com/XDE10/generalist-gaming-agent/blob/ded4412753c31be5ac045f7ad5231912066eae8a/collab/reports/r16-g4/qwen-offline-smoke-followup/README.md).

The official score target is greater than 0.400. The public comparison point 0.388 and local development scores do not substitute for a Kaggle receipt containing the actual score.

## Drive inventory checked

The existing authorized project Drive was read through its connector. The project root, handoff folder, all ten `g4_stage2` run folders, all seven nested telemetry/anti-shortcut folders, and `w13_results` were inspected by metadata. The six telemetry folders contained 184 files in total; the anti-shortcut folder contained two. They were reports/logs, not a new official CPU source kit or dependency archive.

The handoff ZIP remains the earlier 63,411-byte package, last modified 2026-12-03T15:23:58Z. The associated 3,425-byte prompt remains the earlier file. No new official kit was present in that folder. `w13_results` still contained two JSON reports.

Targeted metadata searches for recently modified names associated with GGA, wheel packages, CPU kits, preflight, submissions, the submission reference, and R19 returned no additional relevant package. This is a statement about the searched authorized folders and metadata, not a claim that no official kit exists elsewhere.

The small `gga_local_game_pool.tar.gz` inspected in the prior round contains 1,515 members under `local_game_pool`. It is a game pool, not the `gga` Python package. It was not repurposed as an official harness. No asset over 50 MB was downloaded, no game assets were copied into `data/`, and credentials stayed in their original environments.

Relevant authorized folder sources:

- [Project root](https://drive.google.com/drive/folders/1f__dJChXpgQ3cetZRMijZx08fipdK14F).
- [Handoff folder](https://drive.google.com/drive/folders/1qBX3V6HnAu7aTjHQsZWfQ3L5oz9II5pB).
- [g4_stage2](https://drive.google.com/drive/folders/1PmACEOyQ0WeJzLcJ6z22_vQ0TbhMWn1g).
- [w13_results](https://drive.google.com/drive/folders/1hL82wYxPllfISDq3NDWmJYRYkjlRHFLM).

## Official source lookup

The official [competition data page](https://www.kaggle.com/competitions/generalist-gaming-agent/data), [benchmark site](https://generalistgaming.org/), and [FAQ](https://generalistgaming.org/faq/) were checked for a fixed, lightweight public official GGA source/CPU-kit link. No readable fixed-version official source package was obtained through these pages. The Kaggle data page did not expose a readable package listing to the read-only lookup. Third-party harnesses are not accepted as an official GGA API 1.3 substitute and were not downloaded.

A legitimate official kit and required preflight assets may be supplied later through the existing project permissions, with pinned identity and package provenance. That would remove an asset-access blocker; it would not itself constitute a passing official entry or 32-game run.

## Remaining and removed blockers

| Item | Status at this audit | Consequence |
| --- | --- | --- |
| Isolated pytest / pytest-subtests / OpenCV CPU test dependencies | User separately authorized only these three preparation downloads; owner installed pytest 8.3.5, pytest-subtests 0.14.1, opencv-python-headless 4.11.0.86 in `/workspace/scratch/7dd9e43cab10/r19-test-env` | New schema and CPU regressions can use that isolated interpreter; it does not supply GGA/model assets |
| Offline test isolation | Actual `unshare --user --map-root-user --net` execution works in this host | Tests can run without external network access; local-only transport tests may enable loopback |
| Official `gga` API 1.3 / browser kit | Not obtained from the new evidence or authorized Drive inventory | No claim of a passing official protocol entry |
| `data/games.json` and required catalog inputs | Missing in the observed checkout; no changes made to `data/` | Real hardcoding preflight cannot complete |
| `runs/cpg_eval_48.tar.gz` | Missing in the observed checkout | Real Blackwell-artifact preflight cannot complete |
| All five preflight gates | Prior committed run passed 3 of 5; owner recheck reports the same two missing-asset blockers | No bypass; live entry and short soak remain blocked until the actual required inputs exist |
| Real Qwen readonly snapshot on the validator mount | Must be bound by the hardware owner; a small unit fixture is not that proof | R19 live tasks reject missing/invalid proof before model loading; no full-weight-hash fallback |
| Actual 120-second paired screen | No R19 gameplay artifact collected here | No factor promoted by this development environment |
| Death/stuck observation denominators | Controller intentionally reports null pending trustworthy labels | B is blocked unless real full-episode telemetry or hash-bound original-frame/manual labels supply these quantities |
| 600-second confirmation / budget matrix | Not executed here | No performance or contribution result claimed |
| Kaggle public score | Not present in the inspected official receipt or new evidence | The >0.400 goal remains unverified |

The earlier complete machine reports remain under `collab/reports/r18-cpu/committed-validation/`; they explicitly record `BLOCKED_PREFLIGHT` for the official entry and the 32-game short soak. The R19 owning validator produces a separate actual machine report after code freeze. It must preserve these boundaries and cannot convert schema-test fixtures into official results.

## What is now reproducible without missing game assets

`scripts/run_r19_evidence_ablation.py --plan` creates the exact staged protocol without importing GGA, loading a model, or inventing a score. The new CPU regression suite validates the Q0 baseline, the 120/600-second boundary, preflight ordering, 16-cell fault-report completeness, missing-effect/tail handling, independent factor selection, the ≤4-arm C bound, same-accounting D budgets, game-cluster bootstrap, and original-evidence hash binding. Commands and full data contracts are in [R19_EVIDENCE_ABLATION.md](R19_EVIDENCE_ABLATION.md).

These are implementation and audit deliverables. Real-host operation, the official entry, short soak, the 600-second comparisons, frozen Gemma C0, and the official public score still require their corresponding actual artifacts.
