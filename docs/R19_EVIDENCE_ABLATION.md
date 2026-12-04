# R19 staged evidence experiments

## Scope and current result

R19 adds an executable experiment protocol for the new control/evidence work. It reuses the official C0/Wave16 driver, source-family validation, model contract checks, shared real-frame warmup, submission ZIP verification, and R18 readonly Qwen asset guard. It does not start a GPU, change cloud jobs, submit to Kaggle, train a model, or download dependencies.

No R19 game score, 600-second comparison, GPU measurement, or Kaggle result has been produced in this development environment. The checked-in plan is explicitly `PLAN_ONLY_INPUTS_UNBOUND`. Unit-test artifact fixtures test the audit rules and statistics; they are not game results. The archived official submission reference `59306034` has no score in the evidence inspected for this revision; see [R19_EVIDENCE_READINESS.md](R19_EVIDENCE_READINESS.md).

The first score objective remains **Kaggle official public score greater than 0.400**, followed by the user's top-ten objective. Neither objective is guaranteed by these changes, and the current official rank/threshold has not been verified in this environment. The published 0.388 is a whole-system comparison point, not a local acceptance threshold or a component ablation. Development scores only guide the next experiment. All unmeasured reports retain `kaggle_public_score: null` and do not certify that either objective has been met.

Code baseline for this round: `5afb5bcc7d40df1faaf3c35ca4262f3465ea93b9`. The exact candidate code identity comes from the committed submission ZIP, which must agree with the CPU fault report's `code_commit`. Results and logs may be committed afterward in a separate artifact commit; that does not relabel the tested code.

## Frozen arms and stage boundaries

The R19 baseline is the explicit Q0 feature configuration. The full R18 candidate has not been silently promoted to baseline. Existing `configs/r16_c0.json`, `configs/r18_control_ablation.json`, and the R18 Q0/QH/QB/QHB/QC/QT/QM/QP/GEMMA_C0 definitions remain the frozen anchors.

Every R19 arm uses the same Qwen W4A16 + NEXTN model, route, sampling parameters, 384-token output limit, runtime, source catalog, frame cadence, and paired seeds. `GGC_CONSULT_EFFECT_AUDIT=1` is common measurement instrumentation. Ambient `GGC_*` and `CHIMERA_*` values are cleared by the existing evaluator environment helper and the complete arm environment is recorded in the run identity.

| Arm | Explicit changes from the R19 baseline | Budget |
| --- | --- | --- |
| baseline | `GGC_HERO_FINE_GRID=0`; R18 control recovery, temporal evidence, episode memory, and program runtime all 0; R19 queue context, temporal motion, typed fact memory, and causal tracking all 0 | 16 calls / 6 charged seconds |
| hero_only | `GGC_HERO_FINE_GRID=1` | Same |
| temporal_only | `GGC_TEMPORAL_EVIDENCE=1` and `GGC_TEMPORAL_MOTION=1` | Same |
| queue_only, optional | `GGC_QUEUE_CONTEXT=1` | Same |
| recovery_only, optional | `GGC_CONTROL_RECOVERY=1` | Same |
| memory_only, optional | `GGC_EPISODE_MEMORY=1` | Same |
| typed_memory_only, optional | `GGC_EPISODE_MEMORY=1`, `GGC_TYPED_FACT_MEMORY=1` | Same |
| program_only, optional | `GGC_PROGRAM_RUNTIME=1` | Same |
| tracking_only, optional | `GGC_CAUSAL_TRACKING=1` | Same |
| combined, confirmation only | Exactly the selected two screened factors | Same |
| nested_1/2/3, optional confirmation design | The first one/two/three factors in the predeclared ordered selection | Same |

`temporal_only` is one declared temporal treatment containing the existing R18 real-frame path and the new motion evidence. It does not isolate the incremental motion field from the R18 path. `typed_memory_only` similarly tests the complete typed-memory path against no memory; it does not isolate typed memory from legacy memory. A predeclared nested `memory_only` then `typed_memory_only` comparison can measure that conditional increment. None of these mechanisms is hidden in `hero_only`.

The default screen remains baseline/hero/temporal. A copied config may predeclare one to three factors from this whitelist before any inputs or observations are bound. This permits independent screens of queue, tracking, memory, recovery, and programs without testing all combinations in one GPU run. Adding a factor after observing a screen requires a new config and a new screen; an untested factor cannot enter confirmation or the budget study. Identical effective architectures are rejected.

Original and expanded R19 budgets both use `backend_reported` accounting and an emergency reserve of 0.25. Stage D changes only the limits from **16 / 6** to **32 / 180**. This differs from the legacy R18 QB intervention, which also used `request_wall` accounting. The separate frozen Gemma BF16 C0 still uses its original 32 / 180 request-wall contract. Reports retain actual backend charge, total request wall time, accepted calls, and whole-game elapsed time.

| Stage | Design | Acceptance or interpretation |
| --- | --- | --- |
| A: CPU faults | Delays 0.5, 1.5, 3, 6 seconds × scene switch, receipt loss, camera-only motion, held input: all 16 cells | Actual offline regression results, same code commit; no gameplay score |
| B: diagnostic | 6–8 games, two paired seeds, 120 seconds; baseline + one to three predeclared single factors; default hero/temporal; ≤4 arms | Effective-action rate +10% relative **or** idle −20% relative, with observed death and stuck tails not worse |
| C: confirmation | 8 or 12 sealed games, two seeds, 600 seconds; either baseline + two single factors + their combination, or baseline + up to three nested additions; ≤4 arms | Equal-game score summaries and game-cluster confidence intervals; development evidence only |
| D: budget | Best observed C architecture; 10 predeclared games, two seeds, 600 seconds; 16/6 versus 32/180 | Same paired analysis, counts, and actual costs; no architecture changes |
| E: pilot contract | Read-only data provenance, real frame pairs, exact receipts, typed action/outcome records | No training, no inferred sample adequacy, no score claim |

All games for B, C, and D are selected and hashed **before B starts**. B uses `val_unseen_family`; C and D use `wild_holdout`. The existing source graph rejects family leakage across train/validation/holdout. Warmup comes from a source-grouped train family. Game IDs are evaluator join keys and never policy switches; private titles, IDs, score references, and labels are not passed to the agent.

### What can promote a factor from B

The effective-action denominator is `effect_eligible_accepted_count`, not a proposal count or JSON-valid count. It excludes accepted skip/wait/neutral release decisions. The numerator is `verified_effect_count`, with `effect_unit=decision_id`. `accepted_non_skip_count` retains its wider literal meaning and is reported separately. A consultation's trace is associated with its first verified effect, while counters are per decision, so repeated actions and consultations are not conflated.

For each game, the two seed rates are averaged first. The screen then compares equal-game means. Relative improvement is undefined when the baseline denominator/rate is unavailable or zero. A factor passes only if one declared relative improvement is measurable and meets its threshold, and both tail checks are measurable and non-worsening. Death/stuck tail checks use the empirical 95th percentile of seed-averaged game rates. These are engineering observations from a small 120-second screen, not significance tests, guarantees, or normalized-score selection.

Idle means known neutral keyboard/button exposure during consecutive confirmed gameplay observations in the same scene/document. Its denominator is `idle_eligible_frames` (alias of `eligible_observed_frames`), with separate `idle_known_frames` and `idle_unknown_frames`. Any unknown exposure makes `idle_fraction` null. An absent counter cannot become zero. Scene/menu time is not silently counted as known gameplay idle.

Current controller telemetry intentionally leaves death/stuck fields null until a trustworthy observation source exists. A detector's `death_suspected` flag is not a death label. Without complete tail evidence, a screen report is `DIAGNOSTIC_BLOCKED` and cannot construct C. Hash-bound real-host or manual per-frame evidence can fill these missing quantities without overwriting raw telemetry; the contract is described below.

### Confirmation statistics

The observation unit for the bootstrap is the **game**, not a seed. The code averages both seeds within each game, forms paired candidate-minus-baseline deltas, and resamples those game deltas with replacement. The default is 4,000 draws and bootstrap seed 1901. It reports `n_games`, seed repetitions, baseline/candidate means, mean and median paired deltas, separate 95% percentile intervals for both, wins/losses/ties, and the empirical 5th percentile of baseline, candidate, and delta values. Ties use absolute tolerance `1e-12`.

The 5% tail is a linear empirical quantile, not a claim that a sample of 8 or 12 games estimates extreme outcomes precisely. Source-family relatedness and small game counts further limit generalization. The frozen local wild-game normalization is `round(max(0, best_score) / positive_reference, 6)`; it is not clipped to 1 and must use the bound 600-second reference calibration. It is not the Kaggle leaderboard aggregation.

The architecture entering D is the highest equal-game mean among the tested C arms, with ties preferring fewer factors and then the name. This is an explicit development selection rule, not a promotion to official submission or evidence of a statistically established winner. The report records all tested architectures and comparisons.

`confirm.design="factorial"` is the default two-factor design. `confirm.design="nested"` permits an ordered screen-approved sequence such as temporal, program, typed memory: baseline, T, T+P, T+P+M. Its report includes both comparisons against baseline and each adjacent increment. Those increments are conditional on the preceding architecture; they are not independent marginal effects and cannot establish a full interaction model. The design and all screen factors must be fixed before B.

## Reproduction inputs

The CPU preparer provides a local `r19_bindings_v1` document. Paths are resolved relative to that document. No fabricated source manifests, warmup images, calibration files, or model proofs are supplied by this repository.

```json
{
  "schema": "r19_bindings_v1",
  "sources": "/abs/sources.json",
  "normalization": "/abs/normalization-600.json",
  "qwen_arm": "/abs/qwen-arm.json",
  "bundle": "/abs/submission.zip",
  "warmup": "/abs/shared-real-warmup.json",
  "game_selections": {
    "screen": ["<eight bound validation entry IDs>"],
    "confirm": ["<eight bound holdout entry IDs>"],
    "budget": ["<ten bound holdout entry IDs>"]
  }
}
```

The angle-bracket arrays illustrate the contract and are deliberately invalid until replaced with the actual number of catalog entries. A 6- or 7-game screen, optional factor selection, nested design, or 12-game confirmation must be declared in a copied config before any plan is bound. The config validator rejects hidden flag changes, short confirmation horizons, unregistered or more than three screen factors, and expanded budget before D. Pass the same copied file using `--config` when building each stage.

The Qwen arm uses the existing `r16_c0_arm_v1` schema and **both** `readonly_snapshot` and `readonly_snapshot_sha256` in the route. Prepare that proof on CPU against the actual read-only asset mount:

```bash
python scripts/prepare_r18_readonly_assets.py \
  --manifest /abs/qwen-assets.json \
  --expected-manifest-sha256 "$R19_MANIFEST_SHA" \
  --output /abs/qwen-readonly-snapshot.json
```

This CPU preparation may perform the existing complete verification. Live R19 tasks require the already-bound readonly proof and use the fast verifier; they never fall back to hashing approximately 181 GB of model weights. Path/size/mtime/inode/device/read-only mount changes invalidate the proof and require fresh CPU preparation. Headers, metadata, runtime proofs, and preflight checks remain mandatory. Assets above 50 MB remain on the authorized cloud transfer path.

The normalization document and its actual calibration artifacts use the existing R18 schemas. Entries must cover exactly the union of the C and D selections; each artifact must demonstrate the real 12,000-frame, 600-second horizon. Relabeling a 120-second score does not pass. The official GGA API must be `1.3`, FPS `20`, cadence `4`, and the official browser's actual seed and terminal frame must match.

## Commands

These commands are for the already authorized CPU or real-host owner. The runner provides no GPU launch, installation, cloud-task mutation, or Kaggle submission command.

An unbound plan is safe without model assets or the official harness:

```bash
python scripts/run_r19_evidence_ablation.py --plan \
  --output /abs/r19/screen-unbound.json
```

Validate A and freeze B after the real source inputs exist:

```bash
python scripts/run_r19_evidence_ablation.py \
  --audit-faults /abs/r19/cpu-fault-report.json \
  --output /abs/r19/cpu-fault-audit.json

python scripts/run_r19_evidence_ablation.py --plan --stage screen \
  --bindings /abs/r19/inputs.json \
  --output /abs/r19/screen-plan.json
```

A's report schema is `r19_cpu_fault_report_v1`, with `scope=cpu_fault_injection`, `passed=true`, `gpu_used=false`, `offline_network_verified=true`, `source_dirty=false`, `source_unchanged_during_run=true`, `unit_regressions_passed=true`, the tested `code_commit`, hashes of the source set and actual test log, and exactly 16 `{delay_s, scenario, passed}` cases. A passing delay matrix cannot excuse other failed CPU regressions, and an uncommitted source tree cannot claim the ZIP's code identity. The enclosing CPU summary may still be `BLOCKED_PREFLIGHT` when the development host lacks official assets; real-host execution independently requires all five preflight gates. A genuinely isolated CPU network namespace can leave only loopback available for local transport tests. A mock declaration of offline status is not evidence.

Run every task listed in the frozen B plan, on the separately provisioned real host. The first task is shown; remaining task IDs come from the plan:

```bash
python scripts/run_r19_evidence_ablation.py \
  --run-task screen-seed-0-baseline \
  --frozen-plan /abs/r19/screen-plan.json \
  --fault-report /abs/r19/cpu-fault-report.json \
  --output /abs/r19/screen-tasks/seed-0-baseline.json

python scripts/run_r19_evidence_ablation.py \
  --compare /abs/r19/screen-tasks/*.json \
  --frozen-plan /abs/r19/screen-plan.json \
  --tail-audits /abs/r19/tail-audits.json \
  --output /abs/r19/screen-report.json
```

Omit `--tail-audits` only when controller telemetry already contains trustworthy complete tail measurements or when intentionally producing a blocked diagnostic report. A blocked report returns exit code 2 and preserves measured quantities and missingness. An incomplete live run is preserved with its audit error; it does not become a complete comparison.

Only after B's complete observed gate passes can the selected factors enter C:

```bash
python scripts/run_r19_evidence_ablation.py --plan --stage confirm \
  --bindings /abs/r19/inputs.json \
  --prior-report /abs/r19/screen-report.json \
  --selected-factors hero_only temporal_only \
  --output /abs/r19/confirm-plan.json
```

Use only the eligible factors recorded in the real report; the command is rejected otherwise. Run every listed C task and compare those artifacts with the C plan. Then construct D using the audited C report:

```bash
python scripts/run_r19_evidence_ablation.py --plan --stage budget \
  --bindings /abs/r19/inputs.json \
  --prior-report /abs/r19/confirm-report.json \
  --output /abs/r19/budget-plan.json
```

CPU binding is separate from live startup. `--run-task` accepts only the frozen plan and never reparses an unbound arm through the legacy full-weight verifier. Every live task executes all five preflight gates before the model verifier or game evaluation. Official entry and 32-game short soak remain separate required validation evidence; their absence is not waived by schema tests.

Gemma BF16 validation continues through the existing frozen C0/R18 procedure in [R16_QWEN_C0_G4.md](R16_QWEN_C0_G4.md) and [R18_CONTROL_ABLATION.md](R18_CONTROL_ABLATION.md). The R19 plan records the C0 config SHA and the exact GEMMA_C0 variant, with status `SEPARATE_FROZEN_C0_VALIDATION_REQUIRED`; it does not manufacture a Gemma result.

## Optional real/manual tail evidence

`--tail-audits` takes `r19_tail_audits_v1` with the exact `plan_sha256` and entries keyed by task ID, game ID, seed, and `task_artifact_sha256`. The artifact SHA uses `c0._sha(c0._canonical(artifact))`, not the pretty-printed JSON bytes. Each entry points to a byte-hashed label document and at least one separately hashed original frame archive, video, or official event trace. Every evidence item includes an explicit `frame_mapping`; a label document cannot cite itself as its original observation.

The `r19_tail_labels_v1` document repeats the episode identity and actual horizon and names a `source` (`manual_frame_review` or `official_frame_audit`), `reviewer`, `death_definition`, and `stuck_definition`. `frame_labels` contains unique frames from 0 through horizon minus 1. Each item is exactly:

```json
{"frame": 0, "death_event": null, "stuck": null}
```

Each label is true, false, or null; missing frames remain unknown. `death_event=true` denotes one distinct, explicitly defined death event at its observed onset, not every frame of a death animation. `stuck` is an explicit per-frame label under the declared operational definition. The data collector/reviewer remains responsible for the correctness of those labels and mapping to the original observations; a SHA proves byte identity, not semantic correctness.

The audit reports per-field known-frame coverage. Only complete full-episode labels can fill a missing tail rate for promotion. Partial observations remain visible but blocked, never scaled up or filled with false values. Supplemental measurements must agree with any existing non-null controller quantities. The raw `controller.control_metrics` snapshot remains unchanged; supplementary `tail_audit_envelopes` preserve provenance, coverage, counts, and their own hash.

## Pilot data contract; no training

`--pilot-check /abs/dataset.json --frozen-plan ...` checks `r19_pilot_dataset_v1`. The document binds `sources_sha256` and a nonempty `records` list. Each record contains a unique `record_id`, a source-grouped **train** entry and its full `source_provenance`, episode/scene/document epochs, decision ID, source/action/post frames, the actual typed `{tool, params}` action, and its exact matched accepted input receipt. `pre_image` and `post_image` must be existing, byte-hashed full-viewport images at the declared frames. A separate byte-hashed `evidence` artifact supports the label.

Outcomes are `verified_effect`, `accepted_no_effect`, or `ambiguous`; sources are `progress_ledger` or `manual_frame_review`. `accepted_no_effect` means no verified effect observed in the stated window, not proof of no causal effect. The output reports counts and family coverage and explicitly keeps `training_executed=false` and `training_authorized=false`. Passing integrity validation establishes neither sufficient training data nor a learned policy's value.

## Metrics and failure handling

Artifacts retain the exact original four-key `request_features` mapping for R18 compatibility and add a separate five-key `r19_features` mapping. Both the controller and actual completion telemetry must match the frozen arm. Existing action receipts, guards, arbitration, schema validation, token limits, budget ceilings, and serving identity checks remain in force.

The actual coach context is limited to 8 KiB for legacy memory and 16 KiB for the complete typed fact snapshot. Temporal motion arms may explicitly label an image `during_action` when it precedes completion; the frozen C0/R18 completion checks continue to reject that role unless the causal-temporal contract is enabled. Neither an incomplete action interval nor a missing receipt is relabeled as an after-action effect.

The new effect audit is distinct from both policy availability and receipt-confirmed input exposure. Reports preserve the legacy `effective_policy_coverage` as availability and separately require `receipt_confirmed_model_frames / observed_episode_frames` with its real denominator. Neither quantity alone proves progress. Exact matched receipts and the existing ProgressLedger evidence produce a conservative effect count; unknown, stale, evicted, or late unmatched evidence is not promoted to a positive result.

Latency chains preserve actual local monotonic timestamps and nulls. A client request start or TTFT cannot be substituted for the model server's admission timestamp. This implementation has no trustworthy cross-clock admission observation, so `server_admit_mono_s` stays null. Worker counters are explicit before/after lifetime deltas after the final drain; queue gauges are never subtracted to invent per-episode counts. Zero-consult episodes remain in the paired matrix with their actual result and zero cost, while missing scores remain missing and block C/D.

Offline schema tests can be run with the independently prepared test interpreter:

```bash
unshare --user --map-root-user --net \
  /workspace/scratch/7dd9e43cab10/r19-test-env/bin/python \
  -m pytest tests/test_r19_evidence_ablation.py -q
```

The machine report from the owning CPU validation runner records the final tested code identity, environment, fault matrix, official-entry status, and short-soak status. Those actual statuses, not this protocol document, determine which gates have been satisfied.
