# C2 rectangle scan candidate: equivalence argument and scoped evidence

## Identity and integration boundary

- Candidate: `/workspace/scratch/e877fab8152f/c2_rect_variant.py`.
- SHA256: `a6a660e2b23659059f79766039c8e925c6141e8a982957f4a7452112653c88cc`.
- Integration-only extraction: `/workspace/scratch/e877fab8152f/c2_be_ui_candidates.py`, exactly the tested main function plus a final newline, 95 lines, file SHA256 `f1f02daf02405c4bae9d390a632ea85e2b4f3dfb62136ce2e2f52c3164954138`. Its function segment without the trailing newline has SHA256 `0b4669ba6a6a95704d5d4b06f7f38308af60a340c5e7fee0fbf377d9248274c8`.
- Frozen reference: commit `a4e6984d8e0c2589c960d0a452ca667bf5a38ae1` (C1), loaded independently for old/new namespaces from `results/frozen-run-a4e6984/frozen/candidate.ipynb`, notebook SHA256 `58fb17523eb7db9c0cda078976a44fe90588cc91799a4c5a6187bad67e2d0239`.
- The candidate contains all three definitions solely so it can run against C1 independently. Its grid and foreground helpers are the original C1 definitions, 114 and 56 physical lines. **Integrate only `be_ui_candidates`; preserve the separate C2 grid improvement already in the working tree.**
- `be_ui_candidates` is 95 physical lines, 175–269 inclusive. No logic was moved into another helper to reach this number. One ordinary empty-boundary early return occupies one line. Nested scan/dedup bodies remain included in the 95 lines.
- Main detector setup, two gradient arrays, raw-grid validation, thresholds, geometry limits, 12-row/12-column caps, 10 rectangle cap, 14 grid cells, foreground 512 buckets, foreground size/aspect/fill gates, and cooldown distance are unchanged.
- This file is a scratch implementation/evidence candidate, not a release or performance PASS. Final integrated C2 still requires the root's frozen full gates.

## Exact changes, by candidate lines

| Candidate lines | Change | Equivalence requirement |
|---|---|---|
| 190–205 | Keep raw rectangle bounds until greedy dedup chooses a row; normalize all centers but normalize only retained bounds. | Same integer center formula and same greedy order, cap, and Chebyshev `<=35` blocking. |
| 208–215 | Replace padded projections and repeated positive-index arrays with fresh projection arrays, zero invalid positions, stable top-12 selection, then a necessary support bound. | Top-12 selection occurs before the support prune; removed positions are never replaced by lower-ranked rows/columns. |
| 212–214 | Reject selected boundaries whose total edge count cannot support even the smallest legal interval. | Only rows/columns with `hs`/`vs` false for every legal interval can disappear. No candidate or internal support run is removed. |
| 221–227 | Use unpadded selected cumulative sums and one-dimensional interval endpoints. | All endpoints are positive; old inclusive prefix difference `I[r+1]-I[l]` equals new `J[r]-J[l-1]`. |
| 228–236 | Encode endpoint support and internal-run constraints with bounded prefix labels and disjoint sentinels, before expanding accepted pairs. | Both edge supports and exactly the original 0/1 internal-run allowance are required. |
| 238–245 | Cancel a common positive factor 999 in aspect comparisons; reuse exact integer deltas for support ranking and area order. | No float division, threshold change, ranking change, or tie-order change. |
| 247 | Return ranked raw rectangles to the delayed normalizer. | One-to-one ordered correspondence with old packed rectangles. |
| 269 | When no foreground box passes the existing gates, return the already deduplicated `second` directly. | Greedy dedup is idempotent on its own output, with the same cap and order. |

## 1. Projection selection and necessary support prune

Let a horizontal edge row have total count `P`; this is the sum of its full binary support row, after the same identical-consecutive-mask suppression used by C1. C1 constructs only positive candidates, takes their first 12 by stable descending `P`, and sorts their coordinates. C2 zeros suppressed or above-HUD entries in its fresh sum array, stably sorts the entire array, then discards zero entries. Since every positive `-P` sorts before every zero, the selected positive entries, including ties, are identical before the new prune. The vertical argument is identical. C2 does not mutate `dv`, `dh`, source pixels, or a shared projection.

For a horizontal interval, put `d = r-l`. Existing geometry requires both `d >= 3` and `d*sx*999 >= 32*W`. Therefore every legal inclusive width is at least

```
min_width = max(3, ceil(32*W/(sx*999))) + 1.
```

The horizontal support test is exactly `100*hc >= percent*width`, where `hc <= P`. Consequently `P < ceil(percent*min_width/100)` proves that the row cannot support any legal interval. C2's integer ceilings implement this formula exactly. The vertical test uses the unchanged normalized minimum height 22 and the corresponding `sy,H` formula.

The prune happens **after** the top-12 selection. It cannot admit a boundary that C1 excluded. Every pruned row has horizontal support false for every legal column interval; every pruned column has vertical support false for every legal row interval. Such positions cannot be rectangle endpoints or contribute a true support run.

Removing a false support position cannot accidentally merge two separated true runs. If the remaining true rows have actual coordinate difference 1, no row existed between them. If at least one position was removed between them, their coordinate difference is greater than 1, and the unchanged coordinate-gap clause starts a new run. Thus local run counts remain exact after reindexing. Pair generation and stable ranking retain the same relative order of every surviving valid rectangle.

## 2. Inclusive integral bounds, shapes and integer limits

All selected rows and columns are derived from gradient indices plus one. Thus `1 <= row <= sh-1` and `1 <= col <= sw-1`; in particular, every `l-1` and `t-1` is nonnegative. The original selected prefix array has a zero at index 0 and satisfies `I[k+1] = sum(edge[:k+1])`. The new array satisfies `J[k] = sum(edge[:k+1])`. For every legal interval:

```
I[r+1] - I[l] == J[r] - J[l-1] == sum(edge[l:r+1]).
```

The vertical formula is identical. This preserves the original inclusive right/bottom endpoints and avoids the historical one-cell shift. The row prefix array has shape `(number_of_selected_rows, sw)`; column prefixes have shape `(sh, number_of_selected_columns)`. `hc` has shape `(number_of_selected_rows, number_of_column_intervals)` and `vc` has shape `(number_of_row_intervals, number_of_selected_columns)`. The later broadcasts explicitly use `height[:,None]`.

The bounded work image remains at most 64×96. Prefix sums fit int16, as do `100*hc`, `percent*width`, `100*vc`, and their vertical counterparts. Run-prefix values are between 0 and 12. The geometry/aspect products retain the existing integer domain; cancelling 999 reduces intermediate magnitude. Input sanitation and the complete raw-grid helper are unchanged, so float, NaN/Inf, int16, tiny-frame, and raw-grid input semantics are inherited rather than approximated.

## 3. Combined endpoint/run labels

Fix one horizontal interval and enumerate the selected rows. Let `S[k]` be its Boolean support, `R[k]` its unchanged run-start flag, and `P[k] = sum(R[:k+1])`. For top `a` and bottom `b`, with `a < b`, C1 requires

```
S[a] and S[b] and P[b-1] - P[a] <= relaxed,
```

where `relaxed` is 0 for strict and 1 for relaxed. The new labels are:

```
low[a]  = P[a]       if S[a] else -16
high[b] = P[b]-R[b]  if S[b] else  16
```

For supported endpoints, `P[b]-R[b] == P[b-1]`, so `high[b] <= low[a]+relaxed` is exactly the old internal-run inequality. For an unsupported top, `low+relaxed <= -15`, below any valid high label. For an unsupported bottom, `high=16`, above every valid `low+relaxed <=13`. With both endpoints unsupported, the inequality also fails. Sentinel intervals are disjoint because the retained boundary cap is still 12. The same construction applies vertically. Combining the two inequalities before `nonzero()` eliminates large temporary index lists, while evaluating the same full row-interval × column-interval candidate matrix.

This proof requires the unchanged cap and 0/1 internal allowance. Neither was generalized silently. The implementation remains a vectorized matrix evaluation; no Python loop over rectangle combinations was introduced.

## 4. Aspect, priority and tie order

Let `dx=r-l`, `dy=b-t`. Old aspect comparisons include a common positive factor 999 on both sides. Cancelling that factor yields precisely

```
10*(dx*sx*H) >= 3*(dy*sy*W)
2*(dx*sx*H)  <= 19*(dy*sy*W).
```

No division or new rounding is involved. Strong-edge priority still compares the same integer support counts with `3*max(1,dx-relaxed)` and `3*max(1,dy-relaxed)`. Area remains `dy*dx`. The same `lexsort((negative_area,negative_strong))` receives the same surviving rectangles in the same row-major pair order. Moving independent filters earlier cannot permute surviving valid pairs. Therefore strong/weak ordering, descending-area priority, and equal-key tie order are preserved.

## 5. Delayed normalization and bounded greedy dedup

For a work-coordinate box, multiplying raw centers by `(sx*999,sy*999)` before dividing by `(2*W,2*H)` is algebraically identical to first multiplying both endpoints by the strides and then adding them. Bounds are normalized with the original integer products/divisors, only after selection. Integer raw edges satisfy `0 <= x*sx < W` and `0 <= y*sy < H`, so the old `[0,999]` clip was a no-op for rectangle bounds and centers; removing that temporary array does not alter outputs.

Greedy dedup still selects the first unblocked row, emits its exact six Python integers, and blocks every center with Chebyshev distance at most 35 in normalized units. It does not use a pixel-radius reinterpretation. It accepts at most 10 rows and every accepted row blocks itself, preserving termination. Packed foreground rows use `packed=True` and their coordinates are not rescaled. Rectangle normalization changes no endpoint ownership or UI_BUTTONS coordinate transport.

If no foreground rows survive the existing dimensional/aspect/fill gates, C1 repeats dedup on `second`. Every two retained entries in `second` are already more than 35 apart in at least one normalized axis, in their original retained order, and the length already meets the same cap. Applying dedup again therefore returns the same tuple. C2 returns that tuple directly. If any foreground row survives, the old merge order and the full dedup still execute.

## 6. Preserved fast-path and cost boundary

Strict scan still performs precisely `dv > 34` and `dh > 34`. If strict dedup yields at least three entries, it returns before any `>22` scan or foreground call. The strengthened G23 ndarray-subclass sentinel exercises the actual comparisons and raises if either the legacy or dedicated foreground helper is reached. It passed for this candidate.

No cross-frame cache, persistent detector state, frame subsampling, TTL, delayed work, executor, or external allocation was added. Every rectangle operation above remains inside `be_ui_candidates`. Existing grid and foreground work remains inside the same complete detector boundary. The trial exact-support cache and proposed filled-cell certificate were rejected after diagnostic counters showed no useful production-view hits; neither is present in the delivered candidate.

## 7. Validation scope

The independent scratch driver `c2_rect_quality.py` creates separate old/new runtime namespaces from the immutable C1 notebook before replacing detector definitions only in the new namespace. This matters: shallow namespace copies are sufficient for direct function comparisons but would leave Agent method globals pointing at the old namespace for full production-chain tests. The delivered full-chain evidence does not use that shortcut.

Reports are written next to the source as `c2_rect_variant-*-quality.json`, bind its full SHA256 and the immutable C1 notebook SHA256, and explicitly set `release_evidence_eligible=false`. The 68-frame path calls the existing admission loader, validates manifest bindings first, and compares the full `ui68_frame` result, not just candidate counts. The admitted set is unchanged; no sealed collection is read.

Finite randomized properties are evidence for the enumerated domains, not a machine-checked proof over arbitrary Python objects or every possible image. The mathematical equivalences above cover the ordinary numeric ndarray input domain used by production, provided the existing integer shape/product limits hold. Final integrated C2 regression, performance, and release identity must be established separately on the root's frozen SHA. Old C1 quality scores and scratch diagnostics cannot substitute for that run.

### Completed candidate validation

The final aggregate receipt is `/workspace/scratch/e877fab8152f/c2_rect_variant-quality-summary.json`. It binds all six detailed report hashes, the immutable C1 notebook, the exact candidate, the scratch driver, and the three test source files. At the end of the batch those test files were still byte-identical to their C1 versions; no test was weakened for this optimization.

| Completed check | Result |
|---|---|
| 1,000 fixed-seed mixed synthetic images plus 80 actual production views | 1,080/1,080 full ordered outputs byte-equivalent to C1 |
| All admitted frames through independent full old/new production namespaces | 68/68 full `ui68_frame` results identical; zero-candidate count remains 2/68 |
| Strengthened G23 strict, low-contrast, and internal-line/bounds checks | 3/3 PASS; actual shared-gradient comparisons `[34,34]`; both foreground sentinels untouched on the strict early return |
| M2 properties | 16/16 families × 200 fixed seeds PASS |
| Invariant properties | 8/8 families × 200 fixed seeds PASS |
| Detailed rectangle geometry | 14 subfamilies × 200, including exact full boxes, intersecting projection interference, and two-internal-line negatives, PASS |
| Foreground differential | 4,000 masks, all 13 fields and tie order, including 200 over-cap ties and 200 row-wrap negatives, PASS |
| Evidence thresholds | 1,800 checks, zero flips; 2,400 fused/domain-fallback resize comparisons, PASS |
| Cache/cooling/consumers | 600 exact misses and 600 exact hits; 1,301 variable-pitch plus 4,930 sparse-14 visible-neighbor edges; 2,266 pair and 6,711 shop emissions under the existing conditions, PASS |

These scratch batches ran in **ordinary Python mode only**. In particular, each validator poison family rejected all 200 inputs in that mode; its function does not itself spawn `python -O`. C1's previous optimized run cannot be attributed to C2. Both normal and optimized C2 runs remain part of the root's final frozen validation. No timing was taken in these quality batches, and no p95 or hard-gate PASS is claimed in this note.
