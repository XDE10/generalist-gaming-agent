# R21-07 assertion migration review

Base: `0aca786d82c85077809b7ad34b66ac287003dd1e`. Only the original `g23` and `r21_hotpath` UI implementation-bound assertions were replaced; their existing case names and all other suites remain. The new M2 suite is additional. Ordinary and `python -O` use the same explicit `require` checks.

## Exact original suite denominator

Per mode: RTC 19; causal 25; source identity 6; build attestation 9; G23 8; G4 13; admission 39; evidence gate 45; legacy performance gate 15; R21 properties 5; R21 causality 10; R21 hotpath 6; R21 architecture 7. Sum **207** per mode, **414** across modes, **13 × 2 = 26** original suites. These counts were independently read from the frozen baseline's per-suite reports, including causal's `passes`/`cases` naming. Adding the M2 test gives **28 total suites**, with `baseline_suites` explicitly retaining the 26 denominator.

## `tests/test_g23.py` line-by-line replacements

Line numbers below refer to the original pinned file; replacement locations are shown by the committed diff.

| Original lines | Original assertion/mechanism | Replacement and additional obligation |
|---|---|---|
| 117–124 | `CountingNumpy.zeros` allocation counting | Removed allocation proxy. The detector may remove allocations; that is an intended optimization. The real `_rgb_abs_max` operations are instrumented instead. |
| 126–131 | `checked_scan` returned count of zeros allocations | Each invocation must call the real three-channel difference kernel **exactly twice**, in vertical then horizontal order; their shapes follow the prescribed ceiling divisors and must fit `64 × 96`; the two result arrays must not alias. This runs on both strict and relaxed fixtures. |
| 140 | Low contrast required `passes == 2` (two allocations) | The exact same positive one-/two-button fixtures still require recall, now with one shared directional pair. No extra difference kernel invocation can hide in fallback. |
| 147 | One/two strict proposals plus relaxed additions required three proposals and two allocations | The same three-proposal deficit oracle remains; shared two-gradient work replaces allocation inference. |
| 155–165 | HUD and delta-22/23 checks | **Unchanged** semantic assertions. Their helper now checks actual directional work. Delta 22 must still produce no proposals; delta 23 must produce proposals. The body candidate and top-HUD exclusion remain required. |
| 167–169 | Three strict boxes and `passes == 1` | The same strict three-box fixture must retain all three actual button centers. A raising sentinel on `ctl_blobs` proves no foreground recovery runs after sufficient strict proposals. The real gradient count is exactly two. No extra full gradient scan is permitted. |
| 173 | Cache miss tracked via allocation count | A production miss must perform exactly two actual gradient kernels and equal direct uncached candidate tuples. |
| 176 | Hit reused tuple and no allocations | Still requires the **same tuple object**, a true cache-hit flag, and now **zero additional gradient operations**. |
| 179–181 | Each visual/crop/episode drift added one allocation | All original invalidation inputs remain; each must force one new directional pair and return exact direct-output tuples. |
| 183–186 | Cleanup and allocation-specific report fields | Restores the real kernel, clears the production cache, reports actual directional work. It does not claim these counts are timing measurements. |
| 190 onward | One internal row/column line, two-row exclusion, exact corners, ten-box cap, 35-cell dedup and 0..999 | **Unchanged** assertions and fixtures. |

The new gradient shape check replaces a fixed old canvas implementation assumption with a per-input, mathematically bounded work contract. It does not permit omitted image computation. The three strict-button oracle plus foreground-recovery sentinel replaces allocator behavior with current output quality and executed-path behavior.

## `tests/test_r21_hotpath.py` replacements

| Original lines | Original mechanism | Replacement |
|---|---|---|
| 132–143 | 220 deterministic random views | Same fixed-seed random family retained. |
| 144–147 | `old['be_ui_candidates'](view) == new[...]` against obsolete detector | Two independently invoked candidate runs on equal/copied pixels must produce exactly equal ordered tuples. Each run must execute exactly two directional differences at prescribed bounded shapes, with distinct buffers. Every proposal must be an immutable six-integer tuple, within 0..999, contain its center, and respect the 14-proposal hard bound. |
| 148–149 | Report claimed baseline tuple equivalence | Report now states the narrower honest claim: deterministic candidate tuples and shared magnitudes. Each of the 220 seeds additionally generates a **true rectangle before detection**, with independently known bounds and delta >22; a returned center must lie strictly inside it. Empty output cannot pass. |
| All other properties | Exact resampling/crop/objects/tracks/FFT/threshold equivalence | **Unchanged**. Existing zero-threshold-flip checks retain exact source comparisons. |

The detector is intentionally allowed to improve obsolete candidate geometry; preserving exact obsolete tuples would prohibit the requested Gomoku/Minesweeper fixes. Its replacement is backed by the new M2 truth-based families below, which retain every generated counterexample and require 100% success. It is not replaced by determinism alone.

## New `tests/test_r21_m2_properties.py`

Every property runs all **200 explicit fixed seeds**, even if earlier seeds fail. A seed's exception produces a FAIL record rather than being silently ignored. The report retains per-trial status, seed, geometry/output errors, exact record digest and actual passed/failed denominator.

1. Dense grids 5–20 with explicit 15 and 16 grids in every trial; require at least three distinct strictly interior cell centers, not merely nonempty proposals.
2. Single-pixel lattice lines with stride-phase variation and translated images; independently known cell-center oracle is unchanged.
3. Uniform body plus randomized title/header details; require no title or phantom candidates.
4. Single low-contrast button: delta 22 negative; every delta 23–33 positive.
5. Two low-contrast buttons: same complete contrast sweep, separate true-button recall.
6. Button crossed by one internal horizontal line: each positive contrast must recover the full button height, not a half-button substitute.
7. Every seed covers 1080p white noise, each blank dtype (uint8/int16/float32/float64), 1×1/2×2 and both directions of extreme aspect ratio, including 1×N/2×N; exact integer-valued dtype conversion must preserve bytes.
8. NaN/±Inf inputs must have a bounded valid result or explicitly reject with ValueError. Accidental exceptions fail.
9. All coordinates satisfy range/enclosure; 1–50-pixel translations preserve true-button recall and structure within one bounded work sample's coordinate quantization.
10. Production direct/miss/hit outputs must be byte equivalent; cache hits must perform no gradient work; episode/crop/visual invalidation must perform the real pair; pixel fallback identity must distinguish equal bytes with different shape/dtype and equate identical strided pixels.
11. The real new performance validator rejects a consistent single 999 ms poisoned value at every generated seed.
12. The real new performance validator rejects 1.51 ms evidence-ui p95 contamination at every generated seed. At least 14 of 260 warm rows are changed, so the test uses the correct percentile quantifier rather than treating p95 as maximum.

### Explicit requirement conflict

The user requests both preservation of all prior zero-threshold-flip checks and “delta 22..33 100% recall.” The pinned G23 check explicitly requires delta 22 rejection (`>22`), so those two statements conflict for the identical image. The tests preserve the existing hard invariant and test all of delta 22..33: **22 is the negative boundary, 23..33 require 100% recall**. This is recorded in every M2 report; no threshold flip is hidden.

## Runner updates

`run_r21_regressions.py` original lines 47, 56, and 113 gain the new M2 plan entry, pin the actual M2 validator source, and report baseline/new-suite counts separately. The original 13-suite plan, optimization modes, byte-drift detection, checked assertion runner, candidate optimization sentinel, and all existing suite arguments remain intact.
