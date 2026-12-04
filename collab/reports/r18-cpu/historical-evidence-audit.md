# R18 implementation evidence audit and minimal contribution design

This is a read-only evidence audit prepared for the implementation owner. It contains no new gameplay result, GPU run, or Kaggle score. Repository paths and line numbers refer to the initial implementation HEAD unless stated otherwise.

## 1. Fixed source identities and material read

- Implementation branch: `XDE10/generalist-gaming-agent`, `codex/r16-6pro-next`.
- Initial HEAD: `06dc4b19913cee8c4124206934d8050a4a7806cc`; tree: `d105e03f2c5cc3d6a5381716e0d0904b11b6b81f`. These identities were independently read from the GitHub branch API.
- Latest evidence branch: `codex/r16-g4-evidence` at `da189d8579faabec0f741c28e104ad1e88cb652f`.
- Original R16 implementation used by official v1: `21b22b1abdb7dbef0847f31a7b346bc41fa2f24f`.
- Initial HEAD already contains PR #15's hero discovery refinement, cherry-picked from `1fb5df9` according to the handoff. It does not globally change the original production consultation budget.

Read in full: `collab/reviews/R18_6pro_development_handoff.md`, `docs/R16_QWEN_OFFLINE_PROFILE.md`, `docs/R16_QWEN_C0_G4.md`, `collab/reviews/R17_6pro_qwen_c0_implementation.md`, `collab/reports/r16-g4/README.md`, `collab/reports/r16-g4/qwen-offline-smoke-followup/README.md`, the official-v1 gate, `collab/reports/WAVE15_G4_LIVE_VERIFICATION.md`, `collab/reviews/R12_no_hero_root_cause.md`, `collab/reviews/R13_section6_stale_plan_and_queue_audit.md`, and `collab/reviews/R14_wave16_pr1_pr3_implementation.md`.

Drive handoff additionally inspected: `PROMPT_FOR_6PRO.md`, `research/R16_6pro_final_plan_after_grok_crosscheck.md` (mechanism, contracts, runtime, ablation, and gates sections), `evidence/hero-discovery-soak.json`, and `evidence/c0-prepared-bindings.json`.

## 2. What has actually been measured

| Evidence | Actual observation | Interpretation boundary |
|---|---|---|
| Official v1 entry gate | Model ready 462.455 s; whole gate 466.525 s; production policy valid; 195 output tokens; TTFT 338.842 ms; request wall 1.533256596 s; charged backend time 1.483691322 s | One production compile and one official action check, not a game contribution result |
| Official v1 NEXTN | 225 draft tokens, 120 accepted, 0.533333 acceptance | Actual speculative token activity; no controlled speedup claim |
| Official v1 predict | `skip`, reason `wait_fresh_ocr`, boot active, hero null | Protocol compatible; no verified-control or score evidence |
| Official v1 budget | 16 consults, 6.0 s, 25% emergency reserve, backend_reported | Normal pool 12 consults and 4.5 s; the single measured request suggests only roughly 3 similar normal calls fit. This is an estimate, not observed episode use. |
| Independent budget candidate | 32 consults, 180 s, 25% reserve, request_wall; notebook generated and CPU tested | Candidate not launched or scored in the supplied evidence |
| Historical Wave15 Gemma runs | Final Wild mean normalized 0.1937; policy dispatched on 5/14; verified control on 0/14. Forge raw sum 110; dispatch 11/20; verified control 2/20 | Older short runs, model and serving path differ; diagnostic only for this Qwen task |
| Historical early compile | Orchestrated first request median 720 frames versus no-orchestrator 64; range 700–1016 before the short-budget fix | Exposes schedule starvation; not a newly measured Qwen effect |
| Historical discovery | 1,997 `no_hero` rejects; 732 hero discovery transitions; zero heroes/controls promoted | Motivates discovery refinement; does not establish PR #15's gameplay benefit |
| Drive hero soak | One Agent, 32 synthetic episodes, 24 virtual s each, 3,840 steps, 3,872 valid actions, 32 clean boundaries, zero leaks/errors | Official API lifecycle smoke. Compiler completions high-water is zero. It does not exercise model-generated plans or establish game scores. |

Source: immutable evidence at [da189d8](https://github.com/XDE10/generalist-gaming-agent/tree/da189d8579faabec0f741c28e104ad1e88cb652f/collab/reports/r16-g4), and [historical Wave15 report](https://github.com/XDE10/generalist-gaming-agent/blob/06dc4b19913cee8c4124206934d8050a4a7806cc/collab/reports/WAVE15_G4_LIVE_VERIFICATION.md).

The supplied official receipt is `59306034`, accepted at 2026-12-03 22:24:04 UTC+8. The archived report says PENDING; this audit did not query the current Kaggle result. Do not convert that archived state into a current score or status.

## 3. Concrete control bottlenecks and preserved safeguards

### 3.1 Initial consultation depends on already verified control

`src/game_compiler/meta_scheduler.py:86-89` retains `bootstrap_end_s=35.0`, `min_bootstrap_s=8.0` for the 600 s budget. Early exit additionally requires `controls_verified` (`:670-674`). `competition_orchestrator.py:23` permits ordinary VLM compilation only in DISCOVERY and POLICY_SEARCH. The short-budget scaling repaired 30–60 s starvation without changing the full 600 s schedule.

For games where the local path cannot discover a hero/control, this delays model assistance until the 35 s deadline. An early consultation change should allow an individually bounded bootstrap request after a fresh playable observation and an elapsed no-control window; it should not assert verified control, bypass HIGH-urgency local handling, or globally move phase deadlines. Keep this as an explicit mechanism switch so its effect does not silently contaminate hero or budget arms.

### 3.2 Hero recognition and verified control are different evidence stages

The historical failure was the inability to isolate an actor among simultaneous motion. Current `hero_discovery.py:257-263` has PR #15's fine-grid fallback: when coarse detection produces exactly one candidate but zero valid trials, retry at twice the grid resolution; still require exactly one valid actor trial. Receipt alignment, fresh samples, neutral motion subtraction, and repeated independent effects remain required.

The current fine-grid test is `test_separates_nearby_blink_from_two_movement_receipts`; the existing 32-new-games test checks no prior evidence reuse. Do not relax hero/receipt/neutral gates merely to make `first_verified_control_frame` non-null. The valid outcome of an ambiguous synthetic trace is rejection.

### 3.3 Old output is already rejected; improve yield without reviving stale control

`compiler.py:678-740` implements one active request and one replaceable pending slot. `offer` takes a nonblocking lock; contention rejects the newest offer, leaving previous pending work. A new accepted request increments the global sequence. At completion, mismatched epoch or sequence is discarded (`:885-908`). The in-flight backend call is not interrupted; its actual cost is retained.

`poll_result` rejects mismatched episode/scene and source-anchored expiry (`:784-789`). `controller.py:1518-1524` requires ready, schema-valid, current policy before installation. Current picture roles and controls are revalidated downstream. These are safeguards to retain.

Possible yield improvement: report started-but-superseded separately from never-started replacement; avoid unnecessary new offers while an otherwise applicable active compile is in progress; retry contention later through the normal router. A result must never be granted a new source frame or fresh TTL merely because it finished late.

### 3.4 Installation is not effective coverage

`controller.record_action` (`:2238-2244`) marks a PolicyV2 executable only after a selected proposal is exactly accepted by protocol validation. Existing `PolicyAvailability` and orchestrator integration use source lifetime rather than install time. The sample in R14 covers 24 s when source=0, mount=6, TTL=30, not 30 s.

The temporal/program path must also use explicit provenance and this dispatch/receipt chain. A program must not masquerade as `cpg:` to bypass guard routing. Keep separate counts for generated, schema-valid, current, mounted, proposed, guard-accepted, selected, dispatched, receipt-matched, and effect-observed. Report per-stage reasons, not one combined rejection bucket.

### 3.5 Existing completion samples are bounded, aggregate counters must cover the episode

Controller `_completions` is a deque of 64. A p95 derived from it is the recent sample p95, not an episode-wide percentile. Preserve bounded memory by maintaining episode counters and fixed histogram buckets for state age, with a bounded detailed sample window. Include late completions after final drain in charged time and disposition counts.

## 4. Minimal paired design that separates contributions

Use the same Qwen checkpoint, route, NEXTN flags, game catalog, seeds 0/1/2, cadence 4, 20 FPS, 600 simulated s (12,000 frames), frozen 600 s normalization, and preflight across the candidate matrix. Use a single reviewed code tree with explicit switches where feasible; the baseline must reproduce the original behavior, including disabling the already-cherry-picked fine-grid refinement. Capture the effective switches from the real worker.

| Arm | Fine-grid hero | Consultation policy | New control scheduling | Temporal frames | Episode memory | State program |
|---|---:|---|---:|---:|---:|---:|
| Q0 | off | 16 / 6 s / backend_reported / 25% | off | off | off | off |
| QH | on | same as Q0 | off | off | off | off |
| QB | off | 32 / 180 s / request_wall / 25% | off | off | off | off |
| QHB | on | same as QB | off | off | off | off |
| QC | on | same as QB | on | off | off | off |
| QT | on | same as QB | on | on | off | off |
| QM | on | same as QB | on | on | on | off |
| QP | on | same as QB | on | on | on | on |

QH−Q0 estimates hero refinement, QB−Q0 the complete budget policy, and QHB−QH/QHB−QB show interaction. The QB treatment includes the accounting-mode switch; label it as the combined budget policy, not a pure extra-seconds effect. If that distinction matters after initial evidence, add the old limits with request_wall as a separate arm rather than changing Q0 after scores are seen.

QC−QHB estimates any initial-consult/refresh-yield scheduling change. QT−QC isolates information given to the model; old CPU history/ledger/freshness logic remains active in both. QM−QT isolates bounded memory. QP−QM isolates control expression using the same perception queries. If new visual query capabilities are added, use the original report's 2×2 perception/program comparison instead of assigning their joint gain entirely to the program.

Keep Gemma BF16 frozen C0 as a separate fixed control using the original `configs/r16_c0.json` contract. That C0 has common 32/180 request-wall budget and no temporal/program features. Its Qwen comparison uses the same C0 baseline settings and existing image/crop protocol. Do not replace the frozen Gemma control with each candidate's newly changing features, and do not interpret Qwen-versus-Gemma as pure weight effect: transport, processor, quantization, and serving kernels also differ.

Per row retain source and bundle commits, runtime map and ZIP SHA, route/manifest/process identity, source component and seed, score/raw/reference/normalization provenance, final frame, effective flags and budget, zero-fallback status, first verified control frame (null if absent), effective strategy coverage, consultations accepted/started/completed/consumed, actual charged inference time, request wall time, step and whole-run wall time, failure funnel, and resource maxima. Missing score/reference stays missing and blocks comparison; no zero imputation.

Average seeds within game and games within component, then components equally, as the existing C0 comparison does. Keep paired per-game/component deltas visible. A development result can choose next work; only Kaggle determines official >0.400 success. 120 s screens are deployment/control diagnostics and never substitutes for these 600 s rows.

## 5. Small deterministic tests that exercise the actual risks

### Temporal evidence

1. A matched single-key receipt plus known exposure and actual before/after JPEGs produces a bounded event with source/observed frame, epochs, transforms, action and receipt IDs. Verify the exact pixel bytes and message ordering reaching both native and HTTP backends.
2. Dropped/replaced/mismatched receipt, unknown or mixed input, repeated picture, scene cut, stale source, malformed JPEG/viewport, and missing after-frame must not become confirmed action-effect evidence.
3. Duplicate receipt and duplicate source frame cannot increase independent-evidence counts. Current+before+after stays within 3 images, and actual token accounting remains recorded.

### Memory

1. Host-verified control/effect writes a rule with evidence provenance; model hypothesis never sets verified controls. A receipt-backed failed expectation writes a counterexample and does not become a successful rule.
2. Capacity eviction is deterministic and observable. Repeated evidence cannot fill memory. State/targets invalidate on scene changes; permitted abstract same-game knowledge requires fresh bindings before execution. New game clears all game-specific state.
3. Snapshot returned to a worker is immutable; later loop changes do not mutate the in-flight request. No score adapter or evaluator identity enters the request.

### Bounded state program

1. A legal hand-authored program reacts differently to fresh observations and follows the same guard/arbitration/receipt path; this is a useful capability diagnostic before testing model generation.
2. Observation counters advance once per new source frame; action-success transitions wait for a matching accepted receipt/effect. Rejected, delayed, replaced and duplicate receipts do not commit success state.
3. Timeout, scene change, episode change, expired output, invalid intent, runtime budget exception, ownership change and shutdown cause explicit input release. Test these with no new picture as well, so visual dedup cannot block release or receipt processing.
4. Failed evaluation rolls back state updates. Bounds cover nodes, registers, transitions, candidate objects, steps, and numeric validity; reject NaN/inf and unsupported operations before installation. No eval/exec/import/file/network execution.
5. A late valid program from an earlier epoch cannot displace the current program. Atomic replacement records both hashes and preserves old execution only until the transition's release decision.

### Scheduler and metrics

1. With verified controls absent and fresh playable observations present, early-control mode admits only the bounded bootstrap consultation; old mode reproduces the 35 s phase behavior.
2. Exhausted normal budget, emergency reserve, HIGH urgency, in-flight work, queue rejection and lock contention preserve accounting and do not falsely increment accepted calls.
3. Source=0/mount=6/expiry=30 yields 24 s maximum coverage; no selected action or no resolved roles yields zero coverage. Rejecting or superseding a result must not increase coverage.
4. More than 64 completions preserves whole-episode count/time/failure totals while detailed trace storage remains bounded. Final drain includes errors and cost from unconsumed completions.

## 6. Current binding and execution limitations

Drive `c0-prepared-bindings.json` is `CONTENT_BOUND_NO_LIVE_ARMS`: shared warmup is not yet bound to an official train split; Gemma has file content hashes but no live runtime/engine/wheel binding; Qwen strict C0 current-process proof is unbound. The legacy source scorer uses 120 s calibration; its catalog, component split and 600 s normalization still need freezing.

The historical package did not contain `data/`, the official GGA kit, model assets, private games, or credentials. If those remain absent in the working environment, run available CPU regressions and the real preflight to record the exact blocked checks, but do not fabricate a gga module, source manifest or score. A new 32-episode synthetic lifecycle test should explicitly state that scope and exercise the new mechanisms; an official-kit soak remains pending when the kit is unavailable.

The original profile documents describe repeated full hashing, while the latest user instruction forbids GPU-startup rereads of approximately 181 GB. Preserve independently verified immutable-mount evidence and small metadata/runtime checks; leave cloud startup orchestration to the authorized real-machine Codex. This audit performed no GPU operation, no cloud-task change, no data mutation and no credential access.


## 7. Additional small Drive log audit

The later downloaded Wave16 and Wave17 summaries and Wild tables are historical Gemma BF16 runs at code `e765498`, with 60-second episodes. They report Wild mean normalized scores 0.2201 and 0.2111, zero verified-control games out of 14 for both, and PolicyV2 dispatch in six games out of 14 for both. Recomputed availability-coverage means are 0.22933588 and 0.23865265. They are not 600-second Qwen evidence and do not use the new receipt-confirmed exposure denominator.

Three raw per-game logs make the rejection accounting problem concrete. The lifetime `vlm_policy_v2_rejected` values increase across episodes (0, then 4, then 5); they must not be summed as independent per-game counts. The two boot-uncertain samples have 298 `gameplay_unconfirmed` rejections and no dispatch. Ready replies in those traces are already 92–116 source frames old. All three raw logs show 196 router `consult_cap` refusals with zero `budget_exhausted`, even though the configured quota is not spent: the orchestrator temporarily clamps the router cap to zero outside allowed phases. The new code reports `orchestrator_phase_suppressed_turns` separately and subtracts cumulative worker counters across each drained game.

See `ablation-readiness.json` for the exact downloaded evidence filenames, byte sizes, and SHA256 values. These files were read only; no historical outcome was recomputed into a new benchmark result.

## 8. Official dependency search and current execution boundary

Drive search covered project root `1f__dJChXpgQ3cetZRMijZx08fipdK14F`, every one of ten run folders under `g4_stage2` (`1PmACEOyQ0WeJzLcJ6z22_vQ0TbhMWn1g`), all nested telemetry/antishortcut folders there, and both JSON files under `w13_results` (`1hL82wYxPllfISDq3NDWmJYRYkjlRHFLM`). No official GGA source, wheel, runtime ZIP, or submission package containing that dependency was found.

The small `gga_local_game_pool.tar.gz` (Drive ID `1NRFQ4eE78cShZhzy6_oaos2gK80SfegT`) is 4,999,318 bytes, MD5 `5d071334fc4792c0dccf5825eb591f54`, and contains 1,515 entries entirely under `local_game_pool`; none is a `gga/` package member. It was listed without extraction. No asset over 50 MB was downloaded, including the 108 MB `open_gameworld.tar.gz`.

The local official GGA module is absent. Chromium, Playwright, numpy and Pillow are available, but cv2 and pytest are absent. Do not provide a fake GGA module, install into the repository, or replace the real official protocol with fixtures. The real preflight was run and remains blocked on absent catalogs/artifact files. The R18 plan is intentionally unbound and contains no real model, score, source, or GPU proof.

The implementation now includes the separately switched matrix, early bounded consultation, strict coach grant accounting, real temporal evidence, bounded memory, typed runtime, and receipt-confirmed lower-bound exposure metric. This audit motivates those changes; it does not establish their gameplay contribution. See `../../reviews/R18_6pro_control_implementation.md` and `../../../docs/R18_CONTROL_ABLATION.md` for measured CPU checks and the pending real-machine protocol.
