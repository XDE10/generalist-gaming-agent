# R21-08 G4 readiness

Base: `46dedd2648b42a45c06964d5a4a58da45771931f` (Arm B0). Arm A remains
`0aca786d82c85077809b7ad34b66ac287003dd1e`. This branch contains the readiness
layer and its CPU contracts. GPU startup and competition submission are separate.

## Production changes

1. C1 applies the detached Coach turn, revision admission and controller crop lease
   patch. Workers cannot commit after trim or scene/revision invalidation. A current
   request commits only after main-thread admission.
2. C2 additionally projects all 14 candidate IDs and crop-local centers to the
   Fast Actor, plus the latest four causal records in at most 800 ASCII characters.
   Optional command prefixes use the remaining serialized budget; candidates and
   events are never sliced out. UNKNOWN and INSUFFICIENT_EVIDENCE remain explicit.
   The Slow Coach retains the complete geometry and four unacknowledged records.
3. The readiness builder defaults to this branch's byte-pinned B0 bundle at
   `collab/r21-02-6pro-review/review-fixes/eyes-r4-fix`. It changes only Cells 10
   and 13. **Cell 20 remains byte-identical to B0.** Its historical prefix list
   describes B0; `manifest.json/readiness_proof` binds the current prefix and the
   frozen Cell 20 externally. All four emitted modules and the detector/evidence/
   frame-hash functions remain byte-identical.
4. Gate-0 uses three 4 MiB shard samples for files at least 64 MiB, while retaining
   an explicit full-shard option. Configuration, code, index and wheel bytes retain
   full hashes. Non-strict venv closure records ambient packages without weakening
   registered wheel payload checks. MTP combines SSE and before/after server/metric
   counters; absent evidence needs Neon review, while measured inactivity or zero
   acceptance blocks. Conditional CPU release is retained verbatim in the receipt.

## Contract migrations and why they are necessary

- `test_r21_architecture.py`: trim invalidates an in-flight old revision, preserving
  six history entries. A fresh revision is adopted on the main thread and commits
  six to eight. Structure uses zero legacy wrappers, zero runtime class writes,
  unique direct methods and at most 32 glue nodes, replacing a historical ratio.
- `test_g23.py` and `test_r21_07_invariants.py`: C2 Coach transport is the complete
  structured 14-row packet. Tests check exact zero-based IDs, order, all geometry
  and `CURRENT_CROP_0_999`; B0/C1 retain the original ten-row legacy contract.
  Controller fixtures establish an observation/crop before installing a lease.
- `test_build_attestation.py`: runs every original B0 attestation, then independently
  rebuilds C1/C2 twice and compares their complete file closures. It checks the
  current external prefix proof and frozen Cell 20 instead of requiring Cell 20
  to contain rewritten hashes. Actual export tamper rejection is retained.
- `run_r21_regressions.py`: additionally pins the readiness builder, frozen B0
  bundle and candidate modules to the tested commit. `checked_unittest_runner.py`
  preserves test/fixture assertions under `-O` while candidate code remains optimized;
  zero discovered tests and skipped required tests cannot become PASS.
- `benchmark_r21_07.py`: the candidate notebook gets an explicit, restricted
  repository path for the committed C2 artifact. Arm A keeps its original path;
  all candidate and benchmark bytes remain bound to the frozen Git commit. The
  closeout selects only `--mode m2`, never the laptop performance sample suite.

## Evaluation boundaries

The round-one registry is restricted to the four explicitly approved IDs. Paths
are screened before traversal and byte hashing. Game source is never parsed or
displayed. Historical inventory classification conflicts are retained as metadata
and attributed to the newer explicit four-ID authorization. No other split is
admitted by this record. The original laptop performance receipt is unchanged;
`CONDITIONAL_CPU_RELEASE.json` records the newer conditional decision separately.

## Release

All builds, regression exits, M2 drift and official Windows M1 numbers belong to
the final frozen commit and its external closeout receipt. This changelog does
not claim those gates passed before execution. The R21-08 branch may be pushed
only after every required CPU gate passes.


## Final test-contract and scored-game closeout (parent c557714)

Production code, all patches/builders/Gate-0, both generated bundles, four o1
modules, Cell 20 and frozen runtime parameters are unchanged.

- G23 now exercises an independent pre-observation mount negative: SDK epoch
  (None, None) -> (0, 0) invalidates the lease, makes zero controller calls and
  emits the real all-input release. A separate positive fixture observes first,
  mounts second and retains the exact sequence/two-key/positive-duration checks.
- R21-07 invariants compare every original Ledger field with zero omissions.
  Notebook identity selects exactly the five declared C2 delivery attributes;
  A/B0/C1 permit no extras. All original snapshot/idle/baseline/pending-before/
  window/24 MiB ownership assertions remain. Separate 200-trial properties
  check independent containers, bidirectional deep copies, raw UNKNOWN,
  duplicate suppression at 12, exact eviction counts and host/convo ack ownership.
- S21/S22: case B, removed. Manifest commit a4e6984 is later than the CSV, but
  holdout:false has no explicit lawful reclassification approval source.
- Round 1 is grid_garden / asteroid_capitalist / a_dance_of_fire_and_ice /
  typing_is_fishing, order AB/BA/BA/AB, seed 42, game 600s and wall 660s.
  Three scored games have raw historical Chrome getState menu and playing
  receipts bound to the identical current entry SHA. Asteroid is explicitly
  mechanism_telemetry_only with score=null. Public reader data stays evaluator-side.
- Registration is READY_FOR_G4_30S_SMOKE: mandatory 30 seconds per game before
  any full episode; a scored null/nonfinite/missing reader or closure drift
  blocks all full episodes. Comparisons are paired raw scores per game;
  historical human_reference is not an official normalized-score calibration.
- No new browser/game probe was run: automatic review rejected loading game
  HTML/JS under the initial source-read restriction. The approved safer path
  used structured exact-entry searches and exact runtime metadata ranges.
  Historical execution did not record its generator SHA; current generic
  evaluator audit and historical input/runtime evidence remain separate.
- Final formal CPU results belong to the single post-migration frozen commit.
  If C1/C2 rebuilds match c557714 byte for byte, Neon-authorized M2/M1 waiver
  carries the prior same-artifact receipts; no 1,080-sample benchmark rerun.
