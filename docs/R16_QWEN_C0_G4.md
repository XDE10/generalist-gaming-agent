# R16 C0: frozen Gemma / Qwen comparison and G4 checklist

## Scope and current evidence

This PR prepares an offline model-and-serving-path comparison. It does not claim
a score improvement, an executed G4, or a pure model-weight causal effect.
Gemma uses the existing native Transformers BF16 backend. Qwen uses the pinned
offline HTTP profile `qwen38_flash_next_w4a16_pennyroyal253`. Native PIL inputs,
HTTP JPEG transport, processors, tokenization, quantization and serving kernels
are intrinsic differences in this treatment. The production screenshot/crop
selection procedure, prompt/schema, sampling settings, executor, agent flags,
and inference budget are held fixed.

The relevant prior live evidence is
`collab/reports/WAVE15_G4_LIVE_VERIFICATION.md`: its 60-second experiments often
made only 1–3 consults per game; verified control was absent on all 14 Wild games.
Those observations motivate an observable C0, not an expected Qwen score gain.
The new 600-second experiment uses an initial preregistered budget, not a tuned optimum.

No GPU/Colab/Kaggle run is part of this PR. CPU fixtures exercise evidence gates
only. They do not substitute a fake `gga` module, simulate the official protocol,
or produce candidate gameplay scores.

## Frozen contract

| Item | Both arms |
|---|---|
| Submission | The same verified ZIP, with the same runtime file map and source commit |
| Game run | Full 600 simulated seconds, 20 FPS, cadence 4, terminal frame 12,000 |
| Seeds | Predeclared 0, 1, 2; identical game order within each arm/seed |
| Source split | `val_unseen_family` by default; source components never cross train/validation/holdout |
| Warmup | One shared frozen production request before each arm/seed's first game; train source only |
| Images | Existing `_visual_inputs`: one full frame and two production crops |
| Prompt | Existing three-shot production compiler prompt, `ggc_policy_v2` |
| Sampling | Greedy, temperature 0, top-p 1, thinking disabled, output cap 384 |
| Episode budget | 32 accepted consults, 180-second measured request-wall admission threshold |
| Emergency reserve | Existing 25% reserve: 24 normal consults, 8 reserved; normal time ceiling 135 s |
| Accounting | Backend compile through schema validation; queue time is separate; warmup excluded |
| Common flags | Orchestrator, hero discovery, V11 perception, brief controls enabled |
| Additional features | Option executor and learned evidence shadow explicitly disabled |

`configs/r16_c0.json` freezes these settings. Ambient `GGC_*` and `CHIMERA_*`
variables are removed while spawning a task and restored in the caller afterward.
The worker must report the exact expected flag map. This prevents a notebook's
old temporal/coach/experimental settings from entering one arm.

The time budget governs admission using measured/estimated request costs. It
does not forcibly interrupt an in-flight native generation at exactly 180 s.
Every row therefore retains actual charged time, accepted consults, and any
overshoot after the final drain. The comparison audit rejects a row charged
above 180 s (1e-6 s numerical tolerance), or more than 32 accepted consults.
Such a run may already have consumed its runtime and still cannot qualify;
its real row is retained and no partial score mean is published. This gate
does not change the production router's first-request prior or admission
strategy. Do not describe the scheduler itself as a hard wall-clock cutoff.

Paired seeds fix the starting conditions. Subsequent gameplay observations
naturally diverge when the models choose different actions; the experiment
does not claim byte-identical screenshots across different trajectories.
The separate common warmup does use identical frozen source pixels/crops.

The runner reuses `EvalRunSpec/run_bundle_evaluation` from the unified evaluator,
`_evaluate_game/_drive/_terminal_truth` from the Wave 16–18 harness, the existing
official Wild browser adapter, the benchmark model fingerprint helpers, and the
existing device/host resource sampler. It does not use Wave 18's baseline=all
flags off / candidate=all flags on transformation or its fixed suite counts.

## 1. CPU-only plan check

This command is executable without models, the official game package, a GPU,
or game assets:

```bash
python scripts/run_r16_c0_paired.py \
  --plan --config configs/r16_c0.json \
  --output artifacts/r16_c0/unbound-plan.json
python -m pytest -q tests/test_r16_c0_paired.py
```

The first command emits `PLAN_ONLY_INPUTS_UNBOUND`, `live_executed: false`, and
the six task IDs. It contains no scores. An unbound plan cannot run or compare.
Dependencies for tests are the repository's normal CPU test dependencies; the
warmup image validation uses Pillow. Do not install a mock official protocol to
make missing `data/gga` pass.

## 2. Prepare real deployment and source artifacts

All following files are external deployment/evaluator inputs. Do not commit
model assets, evaluation games, game titles, paths, scores, or known-game routes
to runtime policy code. Example field names below describe schemas; they are not
usable model or source fingerprints.

### Gemma arm

A `gemma-arm.json` object supplies:

```json
{
  "schema": "r16_c0_arm_v1",
  "arm": "gemma",
  "profile_id": "gemma4_26b_a4b_bf16_native",
  "model": "google/gemma-4-26B-A4B-it",
  "model_dir": "/absolute/offline/gemma-model",
  "native_files": {"relative/model-or-processor-file": "actual-sha256"},
  "provenance": {
    "model_revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
    "processor_sha": "actual-sha256",
    "engine_binary_sha": "actual-sha256",
    "wheel_lock_sha": "actual-sha256"
  }
}
```

`native_files` is the complete existing benchmark `_model_files` inventory:
weights plus JSON/Jinja/model files. `load_arm` recomputes every fingerprint with
the existing benchmark helpers and rejects changed/incomplete inventories.
This proves that the prepared local files remain frozen. The operator must
still establish that the inventory came from the stated model revision. A
Gemma4 family name or a supplied commit string alone does not certify that fact.
`verify_frozen_gemma_config` also checks the pinned official configuration,
and the completion audit checks its actual file/canonical digests and revision
against the frozen arm. These config checks supplement the full local inventory;
they do not replace the weight-source provenance review.
The configuration source is the [official pinned Gemma config](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json).
The three other provenance hashes are bound deployment records; the runner does
not claim to independently reconstruct a package/environment hash from a label.

### Qwen arm

A `qwen-arm.json` object supplies `schema: r16_c0_arm_v1`, `arm: qwen`, the same
four provenance fields, and `backend_route_spec`. Use the existing
`BackendRouteSpec` serialization with every ordinary route field explicit:
endpoint, served model alias, three-shot/policy-v2/stream flags, timeout,
384-token cap, engine metadata, and `chat_template_kwargs` equal to
`{"enable_thinking": false}`. Add the profile fields:

```json
{
  "profile_id": "qwen38_flash_next_w4a16_pennyroyal253",
  "asset_manifest": "/absolute/deployment/qwen-assets.json",
  "asset_manifest_sha256": "independently-reviewed-actual-sha256",
  "runtime_proof": "/absolute/deployment/qwen-startup.json",
  "strict_model_identity": true
}
```

These fields are part of `backend_route_spec`, not a second competing route
configuration. The manifest must identify the exact offline base/draft/processor
assets and patched engine accepted by `src/game_compiler/qwen_profile.py`.
The local server must be started through the reviewed profile workflow and its
startup proof must bind the same manifest and served alias. A model-list response
or a server process alone does not count as model-output evidence. Each actual
completion must identify the requested served model; wrong/missing identities or
unexpected reasoning are fatal even if another request succeeded.

`GGC_VLM_ENGINE=vllm` selects the repository's existing OpenAI-compatible HTTP
backend; it does not rename the actual Pennyroyal/SGLang engine in the proof.
Only a loopback endpoint is accepted. No runtime download is required.
See [the offline profile guide](R16_QWEN_OFFLINE_PROFILE.md) for the asset manifest,
offline installation and reviewed launcher workflow. The paired runner performs
the same full asset verification while binding each plan/task; this can consume
substantial disk I/O but does not load a model on the GPU.

### Source catalog

The `r16_c0_sources_v1` JSON has an `entries` array containing **all supplied
train/development/holdout sources**, including siblings, reskins and variants
that could share a component. Each entry contains the existing
`SourceProvenance` identity fields:

```text
entry_id, upstream_url, revision, identity_cluster, engine_lineage,
template_lineage, mechanics[], license_id,
adapter_sha256, clock_contract_sha256, normalization_sha256, split
```

It additionally supplies:

```text
asset_root: absolute path or path relative to the source manifest
entry_path: HTML path relative to asset_root
files: complete map of relative runtime filenames to actual SHA256 hashes
viewport: [width, height]
description, controls: public task text only
audit_artifacts: map of the three evaluator hash fields to actual local files
```

All files under an asset root must appear in `files`; symlinks and path escapes
are rejected. The runner reads the bytes, verifies every digest and evaluator
artifact, then calls the existing `build_source_graph` and
`validate_no_leakage(strict=True)`. It does not repartition sources after seeing
scores. Shared ancestry, templates, runtime trees, core JavaScript, distinctive
assets and near-identical core code can connect source components. Public text
and viewport also enter the frozen catalog hash. The graph checks the supplied
catalog; it cannot discover intentionally omitted siblings or prove a collector
listed every training source in existence.

The official browser still needs the game's evaluator-only
`__GGA_BENCH__` score adapter. The final score/reference must be observed at frame
12,000. Missing scores remain missing and block comparison. No reference or
score is inferred from HUD text or supplied to the agent.

### Common warmup

The `r16_c0_warmup_v1` JSON contains:

```text
source_entry_id: a train entry in the verified source catalog
image_path, image_sha256: a real frozen capture at that source's full viewport
request: the existing benchmark request_from_row fields, plus two crop_boxes
```

The request fields are `request_id`, `stamp`, `brief_description`,
`brief_controls`, `viewport`, `facts`, `targets`, `recent_progress`,
`allowed_skills`, `category`, and optional capabilities/scene hash/evidence.
Use an actual representative production capture from the train component.
The runner rejects thumbnails, altered pixels, private game identity fields,
and a warmup source in validation/holdout. Provenance identifies the capture for
the evaluator; `source_entry_id` is not put in the compiler prompt.

Both backends receive this same frozen request through their production image
preparation and the existing worker compile/validator primitive. Warmup happens
before the first episode and does not enqueue a plan, reserve router credit,
or charge episode counters. The actual output, token count, input contract,
profile and measured time are retained. An empty/invalid/fatal warmup blocks the
task; a loader-only success cannot qualify.

## 3. Freeze, run, and compare on the prepared G4 host

Use a verified ZIP built from the reviewed commit. These commands intentionally
do not start a server, fetch weights, or launch Colab/Kaggle themselves. Set up
the existing official GGA package and browser dependencies before a live task.

```bash
CHIMERA_MODE=rule python scripts/build_submission_bundle.py \
  --out artifacts/r16_c0/bundle --zip artifacts/r16_c0/submission.zip --verify-isolated

python scripts/run_r16_c0_paired.py --plan \
  --config configs/r16_c0.json \
  --bundle artifacts/r16_c0/submission.zip \
  --sources /absolute/evaluator/sources.json \
  --warmup /absolute/evaluator/warmup.json \
  --gemma-arm /absolute/deployment/gemma-arm.json \
  --qwen-arm /absolute/deployment/qwen-arm.json \
  --output artifacts/r16_c0/frozen-plan.json

python scripts/run_r16_c0_paired.py --run-task seed-0-gemma \
  --config configs/r16_c0.json \
  --frozen-plan artifacts/r16_c0/frozen-plan.json \
  --bundle artifacts/r16_c0/submission.zip \
  --sources /absolute/evaluator/sources.json \
  --warmup /absolute/evaluator/warmup.json \
  --gemma-arm /absolute/deployment/gemma-arm.json \
  --qwen-arm /absolute/deployment/qwen-arm.json \
  --output artifacts/r16_c0/seed-0-gemma.json
```

Repeat the last command with the task IDs in the plan's declared order:
`seed-0-gemma`, `seed-0-qwen`, `seed-1-qwen`, `seed-1-gemma`, `seed-2-gemma`,
`seed-2-qwen`. Change both the task argument and output filename. Stop the Qwen
server before loading Gemma so the native model and remote server do not share
GPU memory. Start/revalidate the same Qwen profile and update the same proof
path before the next Qwen task. Each task owns one submission worker and one
loaded agent across its complete selected game list; there is no per-game
model reload. Respect the recorded order and log any necessary rerun.

```bash
python scripts/run_r16_c0_paired.py --compare \
  artifacts/r16_c0/seed-0-gemma.json artifacts/r16_c0/seed-0-qwen.json \
  artifacts/r16_c0/seed-1-qwen.json artifacts/r16_c0/seed-1-gemma.json \
  artifacts/r16_c0/seed-2-gemma.json artifacts/r16_c0/seed-2-qwen.json \
  --config configs/r16_c0.json \
  --frozen-plan artifacts/r16_c0/frozen-plan.json \
  --output artifacts/r16_c0/paired-comparison.json
```

A failed task keeps its actual rows and returns exit code 2 with
`BLOCKED_INCOMPLETE_EVIDENCE`. A startup/worker failure preserves any available
run identity. Do not hand-edit it into a passing artifact or remove a difficult
game. A full, valid comparison is `AUDITED_COMPLETE`, with
`promotion: NOT_EVALUATED_G4_REQUIRED`; it is not an automatic deployment gate.

The paired score first averages seeds within a game, then games within the
source component, then components equally. The descriptive 95% bootstrap
resamples whole source components, not independent game-seed rows. With one
component, between-family uncertainty is null. This avoids giving a source with
many reskins extra weight. Per-game and per-component deltas remain visible.
An equal-game mean is also reported for comparison. These are local normalized
suite statistics; neither is labeled as an observed Kaggle leaderboard score.
The default validation split can select a candidate. A separately preregistered
`wild_holdout` config/plan is needed for final unseen-source confirmation; do not
keep tuning against that confirmation set.

## G4 validation checklist and interpretation limits

1. **Assets and route:** reviewed manifest, all frozen Gemma files, pinned
   model revisions, real processor/engine/lock provenance, real loaded model
   identity, current Qwen startup proof and completion identities agree.
2. **Production wiring:** actual worker reports compiler/VLM mode, zero fallback
   and step faults, identical common flags, expected profile, identical
   three-image/schema/sampling contract and measured common budget. No coach,
   actor, temporal or additional option-executor treatment is active.
3. **Startup and warmup:** record cold server startup and native cold load,
   first output and warm output, actual visual/token sizes and available GPU
   memory. The common warmup must pass on both paths before gameplay. Treat an
   OOM, unsupported kernel, missing dependency, timeout, or invalid warmup as
   evidence to fix the deployment, not an assumed score.
4. **Full paired gameplay:** every predefined source/seed/arm reaches frame
   12,000 using the official clock and validated actions. Both arms must have
   real nonempty valid completions in every included game. A game with no VLM
   use is blocked for this active-pipeline C0; it is retained as a diagnostic,
   not silently dropped from the mean. Fatal contract counters include stale,
   superseded or unconsumed completions after drain, so one successful response
   cannot mask a later wrong-model or reasoning-output fault.
5. **Mechanism and resources:** inspect real generation errors, schema validity,
   request/TTFT and agent-step latency, output token counts, mounted/dispatched
   policy, verified control, budget exhaustion, per-source score deltas, and
   device/host peaks. A low CPU `step` p95 alone is not a fast VLM result.
6. **Decision:** require complete paired evidence, source-level uncertainty and
   practical resource feasibility before any promotion. No score claim can be
   made from this PR's CPU tests or an unbound plan. A 120-second smoke may catch
   deployment failures; it cannot replace the declared 600-second comparison.

Resource sampling observes the whole visible GPU and host every 250 ms; isolate
the host and retain that scope in reports. A short-lived peak may occur between
samples. The unified worker wall includes native cold load, common warmup,
all game runs and teardown. It excludes Qwen's separately started server load.
Record that launcher cost separately before comparing total startup or runtime
efficiency. Scores under the same episode budget remain the primary C0 outcome;
the runner does not claim that these asymmetric wall totals are equivalent
end-to-end efficiency measurements.
