# R21-07 evidence and UI consumer audit

## Scope and source read

The independent consumer audit read all 4,800 lines of the `0aca786d82c85077809b7ad34b66ac287003dd1e` exported `review-fixes/eyes-r4-fix/agent.py`. The complete text of Cells 10, 13 and 19 occurs byte-for-byte within that export after normal text newline decoding; their independent files were checked against the corresponding notebook/export content. There was no omitted section of the assigned source.

| Source | Lines | SHA-256 |
|---|---:|---|
| `cells/cell_10.py` | 503 | `17b4f95e6221e7b295f26235eedf7b6ea18ce34e5e9c6515f34ab3590447dcc9` |
| `cells/cell_13.py` | 4,142 | `a99d3633fff0e29fb0426d91d653c49474770a720042ffbb9c17ddf48ba92bda` |
| `cells/cell_19.py` | 119 | `454fa2cccdad2519b8ff9883ceeae3cb8bb88a502cfeab8c4ffaf8a32645c82c` |

Additional reads covered the actual runtime loader, G23, the causal cycle tests, the new randomized causal properties, and the build-time `r21_hotpath`/`r21_refactor` transformations. This audit did not access any game assets, sealed collections, model server, GPU, Colab or Kaggle.

The following line references are to that exact baseline export, not to a later regenerated file: `be_frame_hashes` 2317–2351; `EvidenceLedger.begin` 2432–2450, `finish` 2452–2505, `observe` 2511–2582 and `_spatial_observe` 2655–2698; `be_ui_candidates` 2851–2898; production visual/cache helpers 2928–2951; default adjacency 3085–3109 and explicit adjacency 3127–3144; `pair_interact_cycle` 3226–3301; `work_and_shop_cycle` 3326–3375; `_evidence_pixels` 3578–3600; `CtlState.__init__` 3810–3823; Coach `_plan_request` 4338–4397; observer hook `_be_observe` 4629–4642; `Compiler.pix` 1750–1752.

## Findings and repairs

### E1 — fallback visual cache had a real shape/dtype alias

Before the repair, `be_production_ui_visual_id` returned `('pixels', view.tobytes())` whenever the current frame lacked a trusted JPEG digest. Two arrays containing identical C-order bytes could have different shapes or dtypes. The cache key did not distinguish those representations, although `be_ui_candidates` interprets shape and dtype.

Concrete baseline counterexample: a 40×56×3 int16 image containing one rectangle produces `(205,399,89,299,321,499)`; reshaping the same buffer to 56×40×3 produces no candidates. Both fallback visual keys were identical. Calling the production wrapper in that order could return the first array's candidate for the second geometry.

The repair includes `tuple(cur.shape)` and `cur.dtype.str` in both the fallback visual identity and the production cache key. Direct `cur.tobytes()` has the same default C-order semantics as the former contiguous-copy-then-`tobytes()` path, including noncontiguous input, and removes that redundant intermediate copy. For JPEG-keyed calls the production key also carries shape and dtype. Episode, crop and encoded visual identity remain part of the key. Cooling is still applied after cache retrieval by the current ledger observation.

The correctness condition is explicit: the producer's visual identifier must identify the current immutable pixels. A caller that supplies an unrelated or deliberately stale identifier violates that interface. The production JPEG path derives its identifier from actual frame hashing; the fallback derives it from actual pixel bytes, shape and dtype.

### E2 — fixed-pitch adjacency skipped both sparse and dense cells

The old `_r4_grid_adjacent_edges` used a 35-unit bucket graph. When that graph had no edges, it paired the first half of the point list with the second half. For the 3×3 grid `(100+70*x,200+70*y)`, that fallback produced diagonal edges and one edge with length `sqrt(8)*70`, despite direct axis neighbours being present.

An additional dense-grid counterexample was found during integration. For the full supplied 2×5 lattice `(100+20*x,200+20*y)`, the 35-unit buckets merged distinct visible cells and returned `(120,220)->(160,220)`, skipping the visible `(140,220)`. Merely repairing the no-edge fallback was insufficient.

The final repair removes assumed pitch from default adjacency. In deterministic x/y order, each visible point selects its nearest visible right neighbour in the same row, or its nearest visible lower neighbour in the same column. If the complete point set has no axis structure, nearest-point proposals remain available with no lattice claim. The former ordinary 35-pitch three-point sequence retains its exact two edges; dense and sparse pitches now obey the same geometric rule.

The explicit overlapping-grid role path is repaired as well. It groups the union of source and target points by actual row/column, sorts them, creates consecutive visible edges in both directions, then filters by the source/target roles with the existing 14-edge cap. This avoids both skipping visible cells and rejecting neighbours merely because their pitch differs from 35. The role-overlap branch condition and cycle ownership/state machine are unchanged.

Default adjacency checks at most 14 points against 13 others and retains at most 14 edges. Explicit adjacency groups at most 28 points and checks at most 196 role combinations. There is no unbounded loop or persistent geometric cache. Translation preserves equality of rows/columns, relative distances and deterministic tie order, provided translated points stay within the declared coordinate domain. These statements concern visible supplied points; a sparse sample that contains no actual adjacent board cells cannot acquire that missing information through a consumer repair.

The detector's earlier `linspace` selection exhibited this information limit: 202 of the 256 board-size combinations from 5×5 through 20×20 had no true board-adjacent pair among the selected 14 cells. The 15×15 example contained `(0,0),(2,1),(4,2),(6,3),(8,4),(11,5),(13,6),(0,8),(2,9),(5,10),(7,11),(9,12),(11,13),(14,14)`. Detector integration must preserve a contiguous observed cell group while filling remaining coverage slots. A consumer must not invent missing cells.

### D5 — duplicate endpoint copies removed without changing evidence

`EvidenceLedger.observe` previously copied the same current pixel array separately into `previous`, `idle`, accepted-action `before`, every neutral baseline ending on that observation, and often the spatial cache. The new observer creates one privately owned array copy and immediately makes it read-only. All retained references to that observation share this snapshot. Caller-owned input can still be mutated after the call without changing the ledger's retained history.

`_spatial_observe` receives an explicit private `_owned=True` marker from `observe`; independent direct calls retain the original defensive copy. Existing spatial-cache raw-byte/digest checks and bounded eviction remain unchanged. `_classify` retains its independent defensive-copy behavior. No value, dtype, shape, timestamp, hash, threshold, causal result, cooldown or event decision is changed by sharing immutable endpoint storage.

`_evidence_pixels` omits Pillow `reduce(1)`, whose only effect was an intermediate image copy. A crop exactly equal to the full frame also avoids its copy, without changing the cache key. A reduced image already sized 112×80 avoids a same-size resize copy. All other factors use the exact original box reduction and bilinear resampling. The output remains int16. The transform does not replace reduction with striding or use tracker max-contrast pixels as evidence. The added comparison covers 800 exact full-frame/no-crop and same-size cases per 200-trial run, across ordinary caller-owned and owned decoded images at one through four times the target size.

An initially considered per-channel rewrite of `EvidenceLedger.mask` was rejected after a diagnostic local microcheck showed slower execution. The final additional optimization reuses only newly allocated subtraction and maximum arrays: absolute writes back into the fresh delta, and the second maximum writes back into the fresh first maximum. Inputs are never written; dtype conversion and strict `>16` output are unchanged. Two hundred extra comparisons use the real baseline with the full int16 range, mixed dtypes, read-only inputs, identity cases and the int16 minimum. They verify exact bool bytes and output/input memory independence. Such functional checks and earlier microdiagnostics are not the final exclusive performance gate.

Three remaining allocations were removed under exact existing conditions. `_window` computes completeness once and uses count-of-first-digest equality instead of constructing a set, preserving empty/missing/conflicted/static/dynamic window results for internal string digests. `_spatial_observe` sorts for oldest-frame eviction only when its raw-byte total exceeds 24 MiB; the original loop otherwise broke before removing anything. Empty cooling accepts the current button tuple directly while nonempty cooling uses the original predicate. Baseline differential checks cover 5,600 windows and 600 spatial retention cases below, exactly at, and above 24 MiB, including expired, future and conflicted frames, retained order and direct-call ownership.

`be_frame_hashes` was deliberately left semantically unchanged: immutable-byte identity entries keep strong references, mutable buffers are rehashed, and contradictory encodings for one frame remain missing evidence. No hash shortcut is inferred from UI geometry, perceived staticness or a reduced image.

## Coordinate contract and cooling semantics

The detector's six fields are `(cx,cy,x0,y0,x1,y1)` on the 0..999 view-relative grid. `EvidenceLedger.observe` retains entire tuples. `CtlState.__init__` exports the first two values unchanged. `_plan_request` exports the first ten current tuples as `(cx,cy,x1-x0,y1-y0)`, preserving the centers exactly. The controller can see all host candidates while the Coach prompt has the pre-existing ten-entry cap; there is no hidden rescaling between the two.

`pair_interact_cycle` and `work_and_shop_cycle` emit those same normalized points. `parse_program` verifies integral in-range click/drag coordinates. The only screen-pixel conversion is `Compiler.pix`:

`round(crop_origin + normalized_coordinate * (crop_size - 1) / 999)`.

This maps 0 and 999 exactly to the first and last pixel of a nonempty crop. Extents and crop origin are not applied twice. The proof establishes coordinate transport, not that every visual proposal corresponds to an intended game action.

**The existing cooling constant is 35 normalized units, not 35 physical pixels.** On a repeated completed attributable `NO_EFFECT` for a single non-shop click, the ledger stores `(x//35,y//35)`. During observation it removes candidates whose bucket has Chebyshev distance at most one from a retained cooled bucket. This covers the 3×3 neighbouring-bucket region. The maximum per-axis displacement from a click to an excluded candidate can be 69 normalized units, depending on its position inside the bucket. Its physical span depends on crop size. The regular 30-grid release bucket may clear a penalty before its ten-grid timestamp expires; that pre-existing policy is unchanged.

The test compares the actual retained candidates to that exact integer-bucket predicate, including 0, 34, 35, 69 and 70-unit boundary witnesses. It then checks the actual `CtlState`, mounted Coach request and `Compiler` conversion. No test relabels this behavior as an exact 35-pixel-radius exclusion.

## Bounded cycle invariants and their assumptions

### Pair interaction

1. A returned command is a proposal only. It cannot increment host sequence or consume a sweep attempt until `EvidenceLedger.begin` binds the actual emitted command, previous sequence, epoch and crop.
2. Pending accepted work suppresses another proposal. The target is frozen with its source pair and remains available even if current proposals disappear.
3. Only this target/drag's completed accepted `EFFECT` enables `end_btn`; a successful sequence can send the end action at most once.
4. A completed or rejected attempt increments a monotone attempt counter. `INSUFFICIENT_EVIDENCE` advances without a negative penalty. An unsent proposal does not consume an attempt.
5. The first nonempty candidate sweep fixes `sweep_budget`. It is at most 196 for explicit role cross-products and at most 14 for default adjacency. `point_anchors` has at most 28 entries. Candidate jitter and candidate-set changes do not reset these bounds.
6. Under the explicit fairness condition that proposals are eventually sent and pending actions eventually settle, a nonempty finite sweep reaches handoff. No unconditional liveness claim is made while the environment supplies no candidates, never sends a proposal, or leaves an action pending forever. Those cases are bounded waits without negative evidence, and no function call itself contains an unbounded wait loop.

### Work/shop interaction

1. Work bursts are clipped to 1..8; counts decrease only after an actual host send, not proposal generation.
2. The shop list contains at most 14 normalized points. Each next-shop search checks at most that many entries.
3. A settled unknown shop increments the cursor once and resumes work with no cooldown. An unsent shop retries the same command and cursor.
4. Confirmed shop `NO_EFFECT` cools that exact command for exactly 15 decision grids. It is kept out of generic neighbouring-bucket cooling through `cycle_kind='shop'`.
5. The strict predicate `cooldown > now` rejects a shop at expiry−1 and accepts it at exact expiry. While all shops cool, work resumes; the scheduler does not spin waiting for them.

## Added independent properties

`tests/test_r21_07_invariants.py` has eight named properties, each with at least 200 fixed-seed trials. Its rectangle property contains fourteen separately generated subfamilies, each with at least 200 trials. They use explicit `check`/`AssertionError` branches that remain active under `python -O`.

| Property | Coverage per 200-trial run |
|---|---|
| Exact evidence and thresholds | 1,800 mask threshold comparisons over uint8/int16/float32 at deltas 15/16/17; 400 original exact evidence-resize cases; 800 added full-crop/exact-size cases; 200 full-signed-domain/mixed-dtype/read-only mask ownership cases |
| Ledger snapshots | 3,600 baseline/candidate observations, 22,800 shared baseline endpoints, 200 accepted-action settlements, mutation isolation and all ledger-field value equality; 5,600 exact window comparisons and 600 below/equal/above-24-MiB retention cases |
| Production cache | 600 exact misses and 600 exact hits, shape aliases and dtype aliases |
| Coordinate consumers | Cooling bucket boundaries, exact controller centers, mounted Coach prompt, and randomized nonempty crop endpoint conversion |
| Dense/sparse adjacency | Random 2..4 by 2..3 lattices, pitches 15..250, 1..50 normalized-unit translations, bounded distinct immediate axis neighbours; explicit overlapping roles included. Another 200 larger 5..20-board samples retain 14 supplied cells including a contiguous 3×3 core; both consumers preserve a true board-neighbour pair, invent no missing cells, and skip no supplied intermediate axis point |
| Pair/shop liveness | Actual parse/compile/begin ownership, pending suppression, finite sweeps, all-shop polling, unsent retries, exact cooldown and expiry boundaries |
| Rectangle projection geometry | Six low-contrast single/double-control families with plain, one internal horizontal, or one internal vertical line; four strong-contrast single/double horizontal/vertical-line families; interleaved two strict plus one relaxed controls; two-internal-line horizontal/vertical negative families; noisy-header/solid-body negatives. Exact full outer rectangles are required for low controls, single strong controls and the interleaved controls. Double strong controls preserve true interior centers under the existing strict three-result early-return contract |
| Foreground component equivalence | 200 independently seeded sets of twenty mask densities (4,000 masks), compared to actual baseline `ctl_blobs` across all thirteen Blob fields and exact output order; twenty-four tied components beyond the fourteen cap; explicit forbidden row wrapping; read-only and strided inputs |

The existing 25-case causal suite and 10-case `r21_causality` suite passed against the evidence-only patched notebook after the dense and sparse adjacency repairs. All seven independent properties subsequently passed in ordinary and optimized modes on intermediate notebook SHA-256 `9c122cf9e11dc961da91f56f852e3980f8761992ef6b7cf3666be0fbe2a81d82`, with detector source SHA-256 `c57bd2861c53b60a9d2b92ded5332211c20915c85896f05f0b45e5825a6a63e4`. Every property and every geometry subfamily ran 200 trials. The independent report deliberately does not claim that this intermediate notebook is the final frozen candidate or that these synthetic settlements constitute a production M1 or G4 run. Parent integration must rerun these properties and all required suites on the same final source SHA and record the exclusive performance measurement separately.

After the five additional D5 optimizations, the nine affected definitions from the new patch were transplanted into a frozen copy of `integration-grid-preview/entry.ipynb` (preview bytes SHA-256 `327ba19d377a86145b5167da48a77b7c0a7b3b726015ccc612b7f181a3cc60c1`), retaining that preview's detector/helper. The resulting temporary notebook SHA-256 is `86f3e16a0956a2632004804e32847c276948f75b97f9120928043e0741574dc5`. The expanded seven properties passed 7/7 in both ordinary and optimized modes; the causal and r21_causality suites passed 25/25 and 10/10. Reports are `invariants-d5-preview-normal.json`, `invariants-d5-preview-optimized.json`, `invariants-d5-preview-causal.json` and `invariants-d5-preview-r21-causality.json`. No timing PASS is inferred, and these reports remain pre-freeze integration evidence.

## Independent rectangle implementation review

The all-pair scan has at most 12 selected horizontal and 12 selected vertical boundaries, so each orientation has at most 66 ordered intervals and its rectangle matrix has at most 4,356 entries. In that earlier reviewed core, horizontal integrals had shape `(sh,sw+1)` and vertical integrals `(sh+1,sw)`; the later exact selected-integral variant is described below. With a boundary at `y`, `iv[y,r+1]-iv[y,l]` equals the independently computed sum `ev[y-1,l:r+1]`; with a boundary at `x`, `ih[b+1,x]-ih[t,x]` equals `eh[t:b+1,x-1]`. Selected boundaries are positive and within their gradient dimensions, so all those accesses are valid. Rectangle coordinate packing multiplies by the original sampling strides, normalizes monotonically, then clips to 0..999; midpoint containment is preserved by integer floor and monotone clipping.

The independent scalar oracle recomputes support directly from raw gradient slices and recomputes internal-run starts with scalar booleans and actual row/column adjacency, without using the implementation's prefix sums. On frozen detector `647b6ed9a86569ab59f9e4d2991a1df6372d8e8d9c2eed89b98fe9a07689674a`, 240 instrumented scans and 19,389 rectangle comparisons gave zero integral/index/run errors. This is a bounded differential oracle, not a universal formal proof that every game control is detected.

Three separate semantic defects were exposed during the detector iterations:

1. Scalar row/column peak suppression merged adjacent boundaries belonging to disjoint controls. Two rectangles offset by one row could lose a complete control. Suppressing only consecutive identical support masks repaired those counterexamples.
2. Two gradient sides of one physical internal line could survive that global suppression when another control altered one global support mask. Counting global peaks then mislabelled one local internal line as two. Local true-support run starts within each candidate interval repaired 115 of 240 double-button/full-outer-box failures without allowing either of the two-internal-line negative families.
3. Large-area-first relaxed rectangles could combine a real horizontal boundary with an unrelated weakly supported vertical boundary, then suppress the smaller true full rectangle through the 35-unit center deduplicator. Seed 7210806 has three rectangles `(8,36,27,44)`, `(33,31,45,38)`, `(63,25,81,34)` on a 64×96 background of 149, with respective contrasts 52, 49, 31. The false first rectangle extends to x=33. A subsequent fixed 0.75 edge-quality priority repaired that pattern but split a five-pixel-tall button with one internal line, because the complete rectangle has support 4/6 while one half has 3/4. Ranking by support compensated for the boundary sample and permitted one-line gap repaired both counterexamples. Both are retained in the seventh property and pass on the stated c57 intermediate detector.

A further ranking-only numerical boundary was reported for integration: `(15/22)*22/20` evaluates to `0.7499999999999999`, although the intended corrected support is exactly `15/20 = 0.75`. Keeping integral support counts as integers and testing `4*count >= 3*corrected_span` avoids this classification-rounding problem and removes unnecessary divisions. The integer button core `d2975be08e7267d5e207348165a401acd13dd893274ee87050463fd4e3769d58` incorporates integer support, dimension and ranking comparisons. Its fourteen seventh-property subfamilies each passed 200 trials in the lightweight independent recheck recorded as `invariants-integer-detector-buttons.json`. This is an intermediate button-core check; it does not certify the final helper integration, 68 admitted real frames, full regressions or performance.

The low-contrast families cover integer deltas 23..33. The original G23 contract uses the strict predicate `delta > 22`, so delta exactly 22 remains excluded. This report does not misstate that as 100% recall over a closed 22..33 interval. After the initial endpoint conflict was raised explicitly, the user authorized delta 22 as a negative case and full recall for deltas 23..33. That specification conflict is resolved; the actual negative and positive tests remain required on the frozen candidate.

## Strict-fastpath assertion migration strengthened

During final CHANGELOG review, the first G23 migration was found to prove only three true centers, two magnitude kernels and no `ctl_blobs`. It would still accept an implementation that redundantly evaluates relaxed masks before returning the strict result. The old early-return obligation therefore needed an additional semantic check.

`strict_fastpath_and_cache` now views the real `dv/dh` arrays through a small NumPy ndarray subclass that records actual `>threshold` comparisons and delegates the same calculation to an ordinary array. It requires exactly `[34,34]`, so no `>22` mask can be computed on the three-strict-button path. The kernel-count, nonaliasing, true-center, foreground sentinel and production-cache assertions are all retained. Original G23 case names, order and eight-case denominator remain unchanged.

The real integer button core passed this targeted check in ordinary and `python -O` modes. An independent mutant inserts `scan(22,22,True)` immediately before the strict return while returning the identical original tuple. Both modes reject it specifically at the new threshold-sequence condition. Scratch reports are `strict-comparison-sentinel-normal.json` and `strict-comparison-sentinel-optimized.json`; tested G23 source SHA-256 is `1a088ce1fd2ad0141c4c7a666fec4da7d6c6bf6a8bd36905d28b71978e18da36`. These targeted checks are not substituted for the final frozen G23 suite.

The hotpath migration also retains the original 220 random scene inputs. New ground-truth rectangles use a separate `SEED+6` generator; an AST comparison confirms that the original `SEED+5` initialization and per-trial scene generator are identical to the baseline, with no additional use of that generator after detection. The checked hotpath source SHA-256 is `8f62bf8e22bafcd12b161c184f181087c87706502fb7d56c92f3471f7df393a3`; scratch evidence is `hotpath-scene-sequence-audit.json`.


## Final exact rectangle/foreground optimization proposal

The delivered scratch source `ui_fast_final.py` has SHA-256 `bccb76b52a54f62c9fa2a663cf834901b15dc115ed4dc0bab6b430ffeed0c77c`: main 95 physical lines, grid helper 114, foreground helper 56. Its AST is identical to functionally checked `ui_fast_edge_pruned.py` (`c2d66d9829ecd8a546bf0b27c5b9137040f9d2795f6d082428f61dd1817951da`); only two simple early returns were placed on single lines. The proposal does not change the twelve-per-axis cap, any threshold, ranking, internal-line limit or result cap.

Selected horizontal integrals now have shape `(len(rows), sw+1)` and contain exactly the old full integral at `rows`; selected vertical integrals have shape `(sh+1, len(cols))` and contain exactly the old full integral at `cols`. `int16` is exact because each prefix is at most 96 or 64. Four-side support is a necessary conjunct of the original rectangle acceptance predicate. Obtaining its row-major nonzero `(i,j)` pairs and applying the unchanged aspect and internal-run conjuncts preserves both the accepted set and its pre-sort order. Ranking only accepted pairs is consequently equivalent, including equal-key tie ordering. Greedy deduplication chooses the first unblocked Boolean entry, which is the same choice as the original sequential skip loop; it uses the same <=35 Chebyshev suppression and cap.

The private foreground primitive is specialized only by the already guaranteed bounded Boolean mask and fixed CTL cell geometry. Mask shape is at most 32 by 48 (the actual HUD-trimmed maximum height is smaller), so CTL_CELL=4 gives at most 96 occupied cells. First/last-column masks prevent a one-bit horizontal shift from joining different rows; subsequent vertical shifts include all diagonal neighbours. Repeated union is monotone inside the remaining occupied-cell set and therefore terminates after finitely many expansions. Multiple components retain the original tuple-set seed iteration and stable count ordering. When one connected component contains all occupied cells, its output order is unique and coordinate sums are small exact integers; integer reduction followed by the unchanged float64 normalization agrees with the original weighted bincount. No input array is modified.

Scratch functional evidence `ui_fast_edge_pruned-differential.json` compares all thirteen Blob fields and order on 4,000 random/structured masks, compares whole detector outputs on 408 synthetic inputs, and runs both source variants through separately loaded actual production runtimes on all 68 positively admitted frames. Every corresponding production result is identical and each variant has two zero-candidate frames. The fourteen independently generated rectangle subfamilies each pass 200 trials, as do the targeted existing G23 strict/cache, low-contrast and internal-line checks. This is an intermediate proposal check and is not a frozen release result.

The formal eighth property is now registered in `tests/test_r21_07_invariants.py`: twenty densities per seed, 200 seeds, all thirteen fields, exact ties, an explicit row-wrap negative, and input ownership. It includes 24 isolated three-pixel CTL components, requiring exactly the first 14 under the baseline tie order. It compares actual baseline `ctl_blobs`, not another newly written component implementation. G23 now installs its raising foreground sentinel for both `ctl_blobs` and `_be_foreground_components`, restores both in `finally`, and still requires the real comparison sequence `[34,34]`. These newly registered checks were syntax-compiled after the differential check; parent integration must actually run them together with all frozen gates. Diagnostic cProfile observations do not constitute a p95 measurement or performance PASS.
