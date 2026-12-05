# R21-07 CPU closure evidence

`handoff/` contains the 90 original ZIP members: 89 SHA256-listed members and
the original manifest itself. Only the 68 positively admitted image paths were
opened. The original ZIP ingestion digest is recorded in the evidence report.

`evidence/` contains independent M1/M3/profile recomputation and the verified
viewport metadata for the 68 admitted packs. Every viewport is 960×540; each
pack was read on the authorized device only after its ID/split was positively
admitted, and its complete bytes matched the original manifest SHA256.

## Recompute historical evidence offline

From the repository root:

```sh
python collab/r21-07-m2-closed/recompute_handoff_evidence.py
python -O collab/r21-07-m2-closed/recompute_handoff_evidence.py
```

The verifier binds all 68 frame identities and hashes before opening image
bytes. It verifies the original 89 member hashes, then recomputes M1 timing and
M3 missing-grid counts. It does not treat old notebook/agent SHA256 identities
as the new candidate Git SHA.

## Run the frozen candidate's M2 and paired CPU benchmark

Set `CANDIDATE_SHA` to the exact frozen 40-character commit. The committed
`evidence/wip-23c9ea-entry.ipynb` is the reconstructed historical notebook with SHA256
`23c9ea539d09a9b063e685792c2d669bae078a13431d54e90f18795c38fd16d3`.

```sh
python collab/r21-02-6pro-review/review-fixes/benchmark_r21_07.py \
  collab/r21-02-6pro-review/review-fixes/eyes-r4-fix/entry.ipynb \
  --repo . --candidate-sha "$CANDIDATE_SHA" \
  --wip collab/r21-07-m2-closed/evidence/wip-23c9ea-entry.ipynb \
  --wip-detector collab/r21-07-m2-closed/handoff/be_ui_candidates-137.py \
  --legacy-verifier collab/r21-02-6pro-review/frozen-source/eyes-r4/verify_r4.py \
  --handoff collab/r21-07-m2-closed/handoff \
  --out collab/r21-07-m2-closed/results/frozen-run
```

The output directory must not already exist. Registration and all three exact
notebooks are written before candidate loading or timing. The baseline is read
directly from Git commit `0aca786d82c85077809b7ad34b66ac287003dd1e`; the candidate
notebook must match the supplied frozen commit byte for byte.

M2 uses the original helper's actual path:
`new_agent → CROP default → _update_crop → ctl_view → _be_observe`.
All proposals, crop rectangles and centers mapped back to the original image
are retained. Evaluation-only, frame-hash-bound annotations require at least
three distinct strictly interior cell centers on each Minesweeper/Gomoku image,
within the central half of the cell on both axes. The two Cruel Mines frames
must each produce zero candidates. No asset identity or annotation
is passed into the detector. M2 is an image geometry check, not a live action or
game scoring receipt.

The CPU run retains 270 observations per mode/size case: 10 explicitly cold
and 260 warm. Each observation runs both cycle branches and all three arms,
rotating arm order by sample ID. Thus there are 1080 registered input rows,
6480 full production-boundary measurements, and 12960 detector cache-miss
measurements including mandatory uncropped views. No warm sample is trimmed,
retried, or replaced.

The original small JPEG family remains 320×240. Its uncropped production view
is 120×160, the D1 stress size. Actual production cropping is retained in the
main path and recorded separately. The worst family is independently generated
1920×1080 noise on every decision. Input generation and encoding are outside
the perception boundary, and identical input bytes are used across all arms.

The main pipeline contains no monkeypatch/instrumentation wrappers. Separate
runtime namespaces time real `be_production_ui_candidates` misses on the exact
main `ctl_view` pixels, then on the uncropped view. Production and sidecar
proposal bytes must match for the production-view call. Both main and sidecar
cache hits are rejected.

## Independently validate saved performance bytes

```sh
python collab/r21-02-6pro-review/review-fixes/r21_07_performance_gate.py \
  collab/r21-07-m2-closed/results/frozen-run
python -O collab/r21-02-6pro-review/review-fixes/r21_07_performance_gate.py \
  collab/r21-07-m2-closed/results/frozen-run
python -O collab/r21-02-6pro-review/review-fixes/r21_07_performance_gate.py \
  collab/r21-07-m2-closed/results/frozen-run --negative-controls \
  --output collab/r21-07-m2-closed/results/frozen-run/negative-controls-O.json
```

The gate rechecks source and notebook hashes, the complete registered
denominator, integer nanosecond arithmetic, input uniqueness, scene modes,
zero cache hits and every warm p95. It uses nearest-rank p95 with `ceil`, which
is stricter than truncation for a denominator where `0.95*n` is nonintegral.

Candidate detector p95 must be strictly below 0.80 ms for both production and
uncropped views; evidence_ui p95 must be strictly below 1.50 ms. Each full
perception p95 must be no greater than the same-run frozen baseline. A single
candidate sample at or above the 200 ms total decision boundary fails,
including a lone 999 ms poisoned row which would not move p95. Goals of
0.35 ms, 1.15 ms and 6× speedup are reported separately without loosening the
hard thresholds.

`synthetic_gate_fixture()` in the validator is clearly labeled invented test
data and is used only to challenge the validator. The file gate rejects it as
measurement evidence. CPU PASS still requires a new-SHA local M1 59-grid rerun
and G4 four-game rerun before any broader release claim.
