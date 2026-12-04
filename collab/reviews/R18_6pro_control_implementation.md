# R18 control implementation and reproducible experiment handoff

## Status and exact scope

Implemented and pushed as **`dc57d3e1048c464fa7eb7e29970a581f386820b5`** on
`codex/r16-6pro-next`, directly descended from handoff
`06dc4b19913cee8c4124206934d8050a4a7806cc`. The PR targets
`codex/r16-qwen-profile`. Validation was rerun on that exact committed code,
with `source_dirty=false`; reports are delivered in a following documentation
commit with no runtime changes. No verified submission ZIP was produced because
the actual preflight remained blocked.

## Final integrated CPU result

The committed run is
[`committed-validation/summary.json`](../reports/r18-cpu/committed-validation/summary.json),
with the complete
[`test outcomes`](../reports/r18-cpu/committed-validation/unit-tests.json) and
[`raw log`](../reports/r18-cpu/committed-validation/unit-tests.log).

| Check | Observed result |
|---|---|
| Focused new and existing regressions | 210 tests: **203 passed, 0 failures, 0 errors, 7 explicit skips** |
| Test wall time / full validation wall time | 3.083952 s / 5.245064 s |
| Source binding | 207 code/config/test files; digest `5f0a59701eb65b4a833a82b9bae84e747c1126acfc1834821bae4f4684e8b3a2`; unchanged during run |
| Real preflight | 3/5 passed; missing official catalog and Blackwell historical archive block two gates |
| Official entry / 32 × 120-step short soak | `BLOCKED_PREFLIGHT`, not executed by the final runner |
| `data/` | Metadata and tracked status unchanged; no files created or edited |
| GPU / new model scores / Kaggle score | Not run / null / null |

The seven skips are five real Chimera lifecycle/protocol checks requiring
`gga` + `cv2`, and two program schedule/click checks requiring real `gga`.
They are **unverified**, not successful integrations. The preflight failures
make the wrapper exit 1 even though the available focused tests pass.

Reproduce from the exact code commit, choosing a new empty output directory:

```bash
git checkout dc57d3e1048c464fa7eb7e29970a581f386820b5
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' \
python -B scripts/run_r18_cpu_validation.py --output-dir artifacts/r18/cpu-validation
```

`--full-suite` can expand discovery on the prepared host; blocked integration
modules remain explicitly listed when preflight fails. It was not used for the
final focused run. Earlier full discovery and the first integrated failure are
preserved in [the artifact index](../reports/r18-cpu/README.md), not relabeled as
final passing results. The first integration run caught explicit
`request_kind=None` being accepted as host cleanup. A separate omitted-argument
sentinel fixed that identity regression; the committed rerun passes the old
request-identity suite too.

The environment lacks the official package and CPU dependencies. Automatic
approval review rejected the attempted dependency download because the task is
offline; no alternate download or substituted protocol was used. The current
source still has to pass all real gates in the existing validation environment.

### Integration details worth reviewing

The actual code anchors below refer to the tested commit, not a moving branch:

- [Worker backpressure and stale-result accounting](https://github.com/XDE10/generalist-gaming-agent/blob/dc57d3e1048c464fa7eb7e29970a581f386820b5/src/game_compiler/compiler.py#L696).
- [Every-packet receipt/timeout/event housekeeping and owner handoff](https://github.com/XDE10/generalist-gaming-agent/blob/dc57d3e1048c464fa7eb7e29970a581f386820b5/src/game_compiler/controller.py#L970).
- [Immutable real event frames](https://github.com/XDE10/generalist-gaming-agent/blob/dc57d3e1048c464fa7eb7e29970a581f386820b5/src/game_compiler/event_evidence.py#L204) and [host-observed health/lives counterexamples](https://github.com/XDE10/generalist-gaming-agent/blob/dc57d3e1048c464fa7eb7e29970a581f386820b5/src/game_compiler/coach_context.py#L206).
- [Typed program validator](https://github.com/XDE10/generalist-gaming-agent/blob/dc57d3e1048c464fa7eb7e29970a581f386820b5/src/game_compiler/program_ir.py#L162), [one-time neutral handoff](https://github.com/XDE10/generalist-gaming-agent/blob/dc57d3e1048c464fa7eb7e29970a581f386820b5/src/game_compiler/program_runtime.py#L226), and [fresh-observation evaluator](https://github.com/XDE10/generalist-gaming-agent/blob/dc57d3e1048c464fa7eb7e29970a581f386820b5/src/game_compiler/program_runtime.py#L423).
- [Readonly Qwen verification](https://github.com/XDE10/generalist-gaming-agent/blob/dc57d3e1048c464fa7eb7e29970a581f386820b5/src/game_compiler/qwen_profile.py#L467) and [mandatory live experiment preflight](https://github.com/XDE10/generalist-gaming-agent/blob/dc57d3e1048c464fa7eb7e29970a581f386820b5/scripts/run_r18_control_ablation.py#L212).

Neutral release wins the current arbitration turn, including emergency or
bootstrap transitions; it is not queued behind a newly selected successor
action. Installing a program clears old option releases/inbox state and consumes
one observation for the handoff before new program decisions. Stopping a program
also retires its enclosing policy, so expired programs cannot block refresh or
be reused as cached authority. The short-soak harness checks new frame/memory
capacity bounds and cross-episode program cleanup when its gates become ready.

**No new 600-second Qwen/Gemma gameplay result or Kaggle score is claimed.**
The objective remains official public score >0.400. The reference 0.388 is not
an acceptance result for this code. The checked-in 27-task plan is deliberately
unbound because this host lacks the official GGA dependency, real model/runtime
bindings, and frozen 600-second source/calibration inputs. GPU execution and
official submission remain with the real-machine validation owner.

Read the full runnable procedure in
[`docs/R18_CONTROL_ABLATION.md`](../../docs/R18_CONTROL_ABLATION.md).
The historical evidence audit is
[`historical-evidence-audit.md`](../reports/r18-cpu/historical-evidence-audit.md).

## What the evidence changed

The 600-second scheduler retains a 35-second bootstrap deadline and allows its
existing early exit only after verified control. Before this change, the
production caller did not supply that verified-control signal to the scheduler.
Historical Wave15 first-compile median was 720 frames with orchestration versus
64 without it. The later short-budget scaling fixed short runs but preserved
the full-budget schedule. This makes early model help depend on local discovery
that may itself be failing. See the immutable
[Wave15 report](https://github.com/XDE10/generalist-gaming-agent/blob/06dc4b19913cee8c4124206934d8050a4a7806cc/collab/reports/WAVE15_G4_LIVE_VERIFICATION.md)
and the initial `meta_scheduler.py` / `competition_orchestrator.py` control flow.

The supplied official Qwen v1 gate measured one valid production output:
195 tokens, 1.533256596 seconds request wall, 1.483691322 seconds charged backend
time, and NEXTN acceptance 120/225. Its official predict action was `skip`
(`wait_fresh_ocr`), with no hero. The 16-call / 6-second / 25% reserve policy
leaves 4.5 seconds of normal charge; roughly three similarly expensive normal
requests would fit, but that is an estimate from one request, not measured
episode usage. The gate is at immutable evidence commit
[`da189d8579faabec0f741c28e104ad1e88cb652f`](https://github.com/XDE10/generalist-gaming-agent/tree/da189d8579faabec0f741c28e104ad1e88cb652f/collab/reports/r16-g4).

Additional Drive Wave16/17 logs are Gemma BF16 at `e765498`, 60 seconds per
episode. Their Wild mean normalized scores are 0.2201 and 0.2111, both have
0/14 verified-control games and only 6/14 with dispatched PolicyV2. These are
diagnostic historical observations, not 600-second Qwen comparisons. In the
sampled raw logs, stale/invalid counters grew across games; summing their
lifetime snapshots as per-game rejections would double-count them. Router
`consult_cap` could also reflect orchestrator phase suppression that temporarily
sets the local cap to zero, even when the configured budget is unspent.
The audit retains these scopes and source content hashes.

## Runtime changes

### Effective control and preserved authority

`GGC_CONTROL_RECOVERY=1` admits at most two worker-accepted bootstrap
consultations after the existing minimum bootstrap time (8 seconds for the
600-second configuration), only when the caller supplies a fresh playable
observation without verified control and the runtime guard permits model work.
It uses the normal router budget, creates no emergency/EXPLOIT grant, and does
not manufacture a control witness. Failed offers do not spend the two-request
cap. The old schedule remains the default with the flag off.

The caller now feeds existing host verification into the scheduler only for
this treatment. Once control is genuinely verified, the existing early-exit
rule can operate. `GGC_HERO_FINE_GRID` defaults to 1 to preserve the handoff;
Q0/QB/GEMMA_C0 explicitly set it to 0. The detector's independent movement,
receipt, neutral-motion, and ambiguity gates are unchanged.

The worker retains an applicable active request under control recovery while
preserving episode/scene/source TTL rejection. It does not refresh an old
response's source frame. Memory/program mode uses the one `coach` channel;
other variants retain `compile`. Orchestrator refresh settlement now freezes
the same channel, accepts only matching explicit worker events, and allows
host-only unaccepted-grant cleanup through that configured channel. This avoids
leaking a coach refresh grant while keeping the default C0 channel unchanged.

### Real temporal evidence and bounded memory

`EventEvidenceBuffer` retains at most 12 frames / 4 MiB, four receipt anchors,
and 16 exposure segments by default. Requests carry one to three real JPEG
frames, with current first and actual before/after stamps, source timestamps,
viewports, document/scene/episode identities, receipt provenance, and observed
input exposure. The image drawn at an action's target frame is not mislabeled
as an after-action image; later fresh observation and ledger exposure are
required. Repeated pictures can process receipts without becoming new visual
evidence.

`CoachContext` caps each episode at 24 entries / 8192 bytes by default. Current
host-verified rules, archived expired rules, execution/harm counterexamples,
and unverified model hypotheses are separate. The model cannot promote its own
text into verified control. Scene/document changes invalidate live bindings;
a new episode clears game-specific memory. Frozen request snapshots do not
change when the live loop updates its memory.

### Typed, bounded state execution

The outer response remains `ggc_policy_v2`; the optional program is
`params.program_v1` with schema `ggc_program_v1`. Static limits include 8 KiB
JSON, 192 nodes, depth 8, eight states, 24 rules, and eight typed registers.
Runtime evaluation is limited to 256 operations, 32 candidate targets, and a
5 ms default tick budget. The program can reevaluate new host observations;
observation updates and receipt-accepted updates are separate transactions.

It emits proposals through existing guard, arbitration, protocol validation,
and receipt paths. It does not execute Python, access files/network, accept
model-selected raw key bindings, or derive authority from a program prefix.
Timeout, stale source, document/scene/episode change, rejection, ownership
change, and terminal handling invalidate or release the owned input path.
The controller runs receipt/expiry housekeeping even on repeated images.

These are implemented capability and safety properties covered by CPU
regressions; there is no measured model-generated-program gameplay benefit
yet. The unchanged 384-token budget may be insufficient for some programs.
Actual generated, mounted, proposed, and dispatched counts are required before
attributing any later score difference to program execution.

## Experiment and measurement implementation

`scripts/run_r18_control_ablation.py` reuses `run_r16_c0_paired.py`, its isolated
ZIP worker, official clock, source graph, real common warmup, model-route
identity, and score collection. It does not create another simulator.

The nine arms are Q0 baseline, QH hero only, QB budget only, QHB both, then QC
control recovery, QT temporal evidence, QM memory, QP program, and frozen
Gemma BF16 C0. Three paired seeds give 27 tasks. Every scored episode must reach
12,000 official frames. The source graph and 600-second normalization must be
bound before execution; changing a 120-second calibration wrapper is rejected
when the underlying evidence does not match the observed 600-second horizon.

Each task must have all five real preflight gates passed. The audit checks
effective flags against the actual request, kept 384-token/schema/sampling
contract, no fallback, no fatal model identity faults, paired score reference,
per-game accepted/started/finished costs, first verified-control frame, and
actual wall times. Genuine zero-consult games remain in this mechanism
comparison instead of being dropped; they require full official gameplay,
valid shared warmup, real scores, and reconciled zero calls and cost. The
default C0 audit still requires valid output in each game.

The old `effective_policy_coverage` availability metric remains intact.
`receipt_confirmed_input_coverage` is separately audited against known model
input frames / observed episode frames, with unknown exposure reported. The
metric is a receipt-confirmed lower bound, not a game-success metric. Canonical
release/skip do not increase model-dispatch or executable-progress counts, and
a duplicate-frame late receipt does not become a matched witness. The
denominator must cover the episode except at most its first cadence interval.
Worker counters are per-game deltas after drain, while raw lifetime snapshots
remain labeled as such. Program-output counters include valid unconsumed
results; recent-completion samples are separately named.

The Qwen live path requires a CPU-frozen `readonly_snapshot` and digest bound
into the serving route, verifies the immutable mount and small files, and
never falls back to full weight hashing during GPU startup. No large model
asset was downloaded for this implementation. Real immutable-mount validation
remains a deployment gate, not an inference from tiny-file unit tests.

## Executed CPU checks and open gates

The earlier owned ablation, scheduler, old C0, hero-discovery and orchestrator
regression selection ran **56 tests, all passed**, with unittest reporting 6.216 seconds
(subprocess wall 6.538 seconds). Raw output and command/source SHA records are
[`ablation-tests.log`](../reports/r18-cpu/ablation-tests.log) and
[`ablation-tests.json`](../reports/r18-cpu/ablation-tests.json). Its 32-game
orchestrator endurance test is deterministic CPU scheduling coverage; it is
not the official 32-episode browser soak.

```bash
python -m unittest -v \
  tests.test_r18_control_ablation tests.test_r18_control_recovery \
  tests.test_r16_c0_paired tests.test_wave12_hero_discovery \
  tests.test_wave12_competition_orchestrator
```

The actual plan CLI exited 0 and emitted
[`ablation-plan.json`](../reports/r18-cpu/ablation-plan.json), with null source,
model, warmup, and normalization bindings. Trying to compare that unbound plan
exited 2 with `BLOCKED_INCOMPLETE_EVIDENCE`, retained in
[`ablation-audit-blocked.json`](../reports/r18-cpu/ablation-audit-blocked.json).
This is a successful refusal test, not a live experiment.

The actual [`preflight.json`](../reports/r18-cpu/preflight.json) records three
passing checks (offline runtime, tracked `data/` integrity, submission runtime)
and two blocked checks: missing `data/games.json` prevents complete game-ID/title
auditing; missing `runs/cpg_eval_48.tar.gz` prevents the Blackwell artifact gate.
Neither gate was disabled. This host has no importable `gga`, `cv2`, or
`pytest`; the official entrypoint and browser soak must not be reported passed.
The full discovery log is retained separately by the integration owner;
dependency-blocked tests are not counted as passing in this report.

Drive inspection covered the project root, all ten `g4_stage2` run directories
and their telemetry/antishortcut descendants, and both `w13_results` JSONs. No
official GGA wheel/source/runtime ZIP was found. The 4,999,318-byte
`gga_local_game_pool.tar.gz` contains 1,515 members under `local_game_pool` and
no `gga/` package; it was inspected without extraction. The 108 MB archive and
all model weights were left remote.

Remaining gates are the actual official package and offline CPU dependencies,
full preflight assets without any `data/` change, reviewed ZIP, source split and
600-second calibration, real immutable model mount/proofs, production Qwen
official entry and 32-episode soak, all 27 paired tasks, unseen-source
confirmation, and the responsible owner's Kaggle submission. Current cloud
tasks and credentials remain untouched. No merge from `main` was performed.
