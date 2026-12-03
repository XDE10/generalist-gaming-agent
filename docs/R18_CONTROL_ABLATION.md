# R18 control mechanism experiment

This is an executable experiment contract, not a score report. The checked-in
plan is `PLAN_ONLY_INPUTS_UNBOUND`: no real 600-second task, model contribution,
or Kaggle improvement has been measured in this CPU environment. A successful
audit of unit-test fixtures is not gameplay evidence.

The implementation starts from handoff commit
`06dc4b19913cee8c4124206934d8050a4a7806cc`. Q0 restores the coarse hero detector
and the original 16-call / 6-second accounting policy from
`21b22b1abdb7dbef0847f31a7b346bc41fa2f24f` through explicit switches in one
reviewed tree. The final submission ZIP and harness commit must be bound before
running. The official >0.400 target can only be established by Kaggle.

## Frozen comparisons

All Qwen variants use the same Qwen W4A16 + NEXTN assets, serving route,
production PolicyV2 schema, temperature 0, top-p 1, no thinking, and 384 output
tokens. Every variant uses the same selected games, seeds 0/1/2, 20 FPS,
cadence 4, and 12,000 actual official frames (600 simulated seconds).

| Arm | Hero fine grid | Budget | Control recovery | Temporal evidence | Episode memory | Program runtime |
|---|---:|---|---:|---:|---:|---:|
| Q0 | 0 | original | 0 | 0 | 0 | 0 |
| QH | 1 | original | 0 | 0 | 0 | 0 |
| QB | 0 | expanded | 0 | 0 | 0 | 0 |
| QHB | 1 | expanded | 0 | 0 | 0 | 0 |
| QC | 1 | expanded | 1 | 0 | 0 | 0 |
| QT | 1 | expanded | 1 | 1 | 0 | 0 |
| QM | 1 | expanded | 1 | 1 | 1 | 0 |
| QP | 1 | expanded | 1 | 1 | 1 | 1 |
| GEMMA_C0 | 0 | expanded | 0 | 0 | 0 | 0 |

Original budget is 16 accepted consultations / 6 charged seconds /
`backend_reported`; expanded is 32 / 180 / `request_wall`. Both retain the 25%
emergency reserve. This treatment changes both limits and accounting mode; its
effect must not be described as extra inference seconds alone. The config is
`configs/r18_control_ablation.json`; changes to the matrix, horizon, seeds,
budgets, and flags are rejected by the runner.

QH−Q0 measures hero refinement, QB−Q0 measures the complete budget policy,
QHB−QH and QHB−QB expose their interaction. QC−QHB, QT−QC, QM−QT, and QP−QM
add the new mechanisms one at a time. GEMMA_C0 versus QB retains the frozen
Gemma BF16 C0 controller, budget, and three-image request. It is a model and
serving-path comparison, not a pure weight comparison. The original
`configs/r16_c0.json` and the default C0 audit requirements remain unchanged.

There are 27 arm/seed tasks. Each task runs all selected games with one loaded
Agent. Task order reverses on alternate seeds. The runner never launches a
GPU, starts or changes a cloud task, downloads a model, or submits to Kaggle.
The real-machine owner provisions and validates the already authorized serving
process; only that owner runs the tasks below on GPU.

## Measurements and failure rules

Each game records the raw/reference/normalized score, actual final frame,
viewport, source component, first verified-control frame (null means absent),
accepted/started/finished/consumed consultations, charged inference time,
request wall time, actual game wall time, failure reasons, and program output,
mount, proposal, and dispatch counts. Report the full distribution of first
control frames with the absent count; do not replace absent control with zero.

Two coverage quantities remain separate:

* `effective_policy_coverage` is the existing fraction of observed grids with
  an available, executable policy. It is retained for continuity with the old
  reports.
* `receipt_confirmed_input_coverage` is known model-owned input exposure divided
  by observed episode frames. A matched successful receipt and the actual
  ActionLedger pre-input state are required. Unknown exposure stays separate;
  neither installation nor a valid model response grants exposure. This is a
  receipt-confirmed lower bound on model input exposure, not task success.
  Canonical release and skip do not count as model dispatch. A late receipt on
  a duplicate frame cannot retroactively manufacture a matched witness.

Worker lifetime counters are subtracted before/after each game **after drain**.
Queue depth and next-cost estimates are gauges and are not subtracted as event
counts. Router refusal reasons, orchestrator phase suppression, reply-age
histograms, and consumed completion statuses remain separate. The raw compiler
snapshot includes lifetime worker values and must not be summed as per-game
rejections. Detailed recent completions are bounded; `program_outputs` and
worker deltas also count valid but superseded/unconsumed outputs.

The mechanism runner keeps a genuine zero-consult game in the paired matrix if
it completed the full official episode with an observed score and reconciled
zero calls/cost. Dropping those games would remove the failure under study.
Every arm still requires a valid real shared warmup, actual compiler mode,
correct model/route/assets, no fallback, and zero fatal contract faults. The
original active-pipeline C0 script still requires valid output in every game.

Missing scores, unknown references, shortened episodes, missing source/route
provenance, budget overshoots, mismatched feature telemetry, and incomplete
pairing block comparison. No values are imputed. A failed task is preserved
with `BLOCKED_INCOMPLETE_EVIDENCE`; the collector must fix the cause and record
the rerun, not hand-edit the artifact.

## Freeze the external inputs

Six inputs must be supplied together: the reviewed ZIP, source catalog,
Gemma arm, Qwen arm, common warmup, and 600-second normalization evidence.
Source catalog, model arm, warmup and ZIP formats reuse
[R16 C0 documentation](R16_QWEN_C0_G4.md). The source graph checks full asset
inventory, evaluator fingerprints, and split leakage. No evaluator-only source
identity, score adapter, score, or normalization record is sent to the Agent.

The Qwen route additionally binds absolute `readonly_snapshot` and
`readonly_snapshot_sha256`. Create the proof on CPU before allocating the
serving GPU, with the actual assets already on the immutable mount that the
serving process will use:

```bash
python scripts/prepare_r18_readonly_assets.py \
  --manifest /absolute/deployment/qwen-assets.json \
  --expected-manifest-sha256 "$QWEN_MANIFEST_SHA" \
  --output /absolute/deployment/qwen-readonly-proof.json
```

The command performs the full CPU preparation and prints the snapshot digest.
Pin its output path and digest in the arm route. The mount must be genuinely
read-only (`ST_RDONLY`); chmod alone is insufficient. Subsequent startup checks
manifest bytes, all small metadata/header/index files, frozen file identities,
and runtime/process proof without rereading all weight payloads. A changed
mount, inode, size, mtime, missing proof, or writable mount fails closed. It
does not fall back to a full hash on GPU. A real deployment still has to verify
this path; the CPU tiny-file tests do not establish real mount acceptance.

`load_arm` uses an explicitly supplied snapshot when present. A legacy arm
without one retains its old full CPU verification behavior; R18 live execution
additionally rejects any Qwen arm lacking both snapshot fields. The task runner
does not call `load_arm` on GPU: it consumes the already frozen route and uses
the strict snapshot verifier.

Normalization is a separate `r18_normalization_v1` JSON object:

```text
schema: r18_normalization_v1
sources_sha256: actual source catalog hash
episode_seconds: 600
fps: 20
entries: map from every selected source entry_id to
  reference: actual positive frozen reference
  calibration_seconds: 600
  normalization_sha256: matching source normalization fingerprint
  calibration_artifact: real calibration JSON path
  calibration_sha256: SHA256 of that file
```

Each calibration artifact must itself have
`schema: r18_reference_calibration_v1`, the matching `source_entry_id`,
`sources_sha256`, `normalization_sha256`, and `reference`, plus
`episode_seconds: 600`, `fps: 20`, and `actual_terminal_frame: 12000`.
Retain the underlying real calibration trace with that record. The parser
checks the duration in the evidence file, not just a new wrapper label. It
does not manufacture a 600-second reference from the legacy 120-second one.
This is a binding check of supplied evidence, not proof that a collector never
omitted a related source or misreported calibration provenance.

## Reproduce

For CPU preparation and gate diagnostics, use the common validation wrapper.
It runs the real preflight, records test outcomes and source SHA values, and
starts official entry/32-episode checks only if all five gates pass:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' \
python -B scripts/run_r18_cpu_validation.py --output-dir artifacts/r18/cpu-validation
```

Choose a new empty output directory; existing logs are never overwritten. A
nonzero exit and `BLOCKED_PREFLIGHT` preserve the actual blocked state, even
when the available unit regressions pass. The committed CPU result and explicit
skips are in `collab/reports/r18-cpu/committed-validation/`.

The following first command is fully runnable on a CPU without models or the
official GGA package. It emits only the unbound plan:

```bash
python scripts/run_r18_control_ablation.py --plan \
  --output artifacts/r18/plan-only.json
```

On the prepared offline validation host, run the actual preflight and official
entrypoint/soak gates. Do not bypass failures or create a replacement `gga`
module. The bundle command below verifies the official submission import in
isolation; the short soak drives one Agent through 32 synthetic episodes using
the real official API. It is lifecycle evidence, not 32 scored benchmark games:

```bash
python scripts/verify_blackwell_preflight.py \
  --json-out artifacts/r18/preflight.json
CHIMERA_MODE=rule python scripts/build_submission_bundle.py \
  --out artifacts/r18/bundle --zip artifacts/r18/submission.zip --verify-isolated
GGC_HERO_FINE_GRID=1 GGC_CONTROL_RECOVERY=1 GGC_TEMPORAL_EVIDENCE=1 \
GGC_EPISODE_MEMORY=1 GGC_PROGRAM_RUNTIME=1 \
python scripts/run_32game_soak_check.py --games 32 --steps-per-game 120 \
  --json-out artifacts/r18/official-short-soak.json
```

The 32-game short soak does not replace a production Qwen entry check or the
paired 600-second comparison. Preserve the serving owner's actual Qwen cold
startup, production warmup, official entrypoint, and resource evidence too.
Existing cloud jobs remain unchanged throughout preparation.

Bind the real files on CPU; do not substitute the checked-in audit fixtures:

```bash
python scripts/run_r18_control_ablation.py --plan \
  --config configs/r18_control_ablation.json \
  --bundle artifacts/r18/submission.zip \
  --sources /absolute/evaluator/sources.json \
  --warmup /absolute/evaluator/warmup.json \
  --normalization /absolute/evaluator/normalization-600.json \
  --gemma-arm /absolute/deployment/gemma-arm.json \
  --qwen-arm /absolute/deployment/qwen-arm.json \
  --output artifacts/r18/frozen-plan.json
```

The real-machine owner runs each task in the frozen order on the existing
verified serving setup; the example is the first task, not the full matrix:

```bash
python scripts/run_r18_control_ablation.py --run-task seed-0-Q0 \
  --config configs/r18_control_ablation.json \
  --frozen-plan artifacts/r18/frozen-plan.json \
  --sources /absolute/evaluator/sources.json \
  --output artifacts/r18/seed-0-Q0.json
```

Every live task repeats the five real preflight gates before evaluation. The
isolated ZIP worker, official API 1.3, seed/cadence checks, source graph, common
warmup, model identity, and C0 backend validation are reused. Final comparison
accepts all 27 task artifacts, whose filenames begin with `seed-`:

```bash
python scripts/run_r18_control_ablation.py --compare artifacts/r18/seed-*.json \
  --config configs/r18_control_ablation.json \
  --frozen-plan artifacts/r18/frozen-plan.json \
  --output artifacts/r18/comparison.json
```

Average seeds within game, then games within source component, then weight
components equally. The bootstrap resamples whole components; one component
produces no between-component confidence interval. Keep per-game and per-source
deltas visible. Validation selects next work; use a separately preregistered
`wild_holdout` plan for confirmation. A 120-second screen is only for diagnosis.

Program output remains optional and capped by the same 384-token request.
Inspect actual generated/mounted/dispatched counts before attributing any QP
gain to program execution. If output truncation is a bottleneck, preregister a
separate output-budget treatment after measuring it; do not change this matrix
after seeing scores.
