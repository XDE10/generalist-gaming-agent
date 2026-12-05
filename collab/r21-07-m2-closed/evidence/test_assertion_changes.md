# R21-07 assertion migration review

Frozen executable C1: **`a4e6984d8e0c2589c960d0a452ca667bf5a38ae1`**. Notebook SHA-256: `58fb17523eb7db9c0cda078976a44fe90588cc91799a4c5a6187bad67e2d0239`. Base: `0aca786d82c85077809b7ad34b66ac287003dd1e`. Only the original `g23` and `r21_hotpath` UI implementation-bound assertions were replaced; their existing case names and all other suites remain. The M2 and invariant suites are additional. This final document review reads frozen source and retained results only; it reruns no tests and changes no executable source. Ordinary and `python -O` use the same explicit `require` checks.

## Exact original suite denominator

Per mode: RTC 19; causal 25; source identity 6; build attestation 9; G23 8; G4 13; admission 39; evidence gate 45; legacy performance gate 15; R21 properties 5; R21 causality 10; R21 hotpath 6; R21 architecture 7. Sum **207** per mode, **414** across modes, **13 × 2 = 26** original suites. These counts were independently read from the frozen baseline's per-suite reports, including causal's `passes`/`cases` naming. Adding M2 and invariants in both modes gives **30 total suites**, with `baseline_suites` explicitly retaining the 26 denominator. C1 has **16 M2 families and 8 invariant families** per mode, hence **462 = 414 + 32 + 16 named checks**. The earlier 28-suite/12-M2-family statements were intermediate counts, not the final registration.



The [C1 summary](../results/regression-a4e6984/summary.json) reports **30/30 PASS_SCOPED**, with no source changes during the run. The [independent count audit](../results/regression-a4e6984/independent_count_audit.json) finds all 207 original names in identical order per mode, zero missing cases, eleven original scripts byte-identical to the baseline, and only the documented G23/hotpath changes. New top-level properties account for 9,600 trial executions over both modes; normal and optimized modes repeat deterministic schedules, so that is not a count of unique seeds. Nested cases are not added to the 462 denominator.

The [source registration](../results/frozen-run-a4e6984/registration.json) binds the **95-line** main detector and both helpers: **114-line** grid and **56-line** foreground. All execute inside the measured detector boundary. Smaller allocation counts, separate helper names and cached geometry cannot exempt their CPU cost.

## `tests/test_g23.py` line-by-line replacements

Original lines refer to `0aca786d`; new lines refer to C1 `tests/test_g23.py`, SHA-256 `02182ecf2d8ee1236b0b25de9d45b3f6b87630cdb68742aa6bc213f8edf7455e`. All eight original case names and their order remain.

| Original lines and obligation | C1 lines | Replacement and additional semantic obligation |
|---|---|---|
| 117–124: `CountingNumpy.zeros` allocation proxy | 117–135 | Instrument the real `_rgb_abs_max` kernel. Exactly two directional results, in vertical/horizontal order, must have prescribed ceiling-stride shapes within 64×96 and must not share storage. The actual kernel still executes. |
| 126–131: return allocation count | 117–135 | Return the actual directional-operation count; restore the wrapper in `finally`. Removing allocator calls cannot satisfy the test by omitting pixels. |
| 139–140: single/double low-contrast recall and two allocations | 143–144 | Preserve both original positive fixtures and their recall counts; require one shared directional pair. |
| 143–147: one/two strict controls must allow relaxed recovery | 147–151 | Preserve the original three-result deficit oracle and fixtures; relaxed work may reuse but not recompute directional magnitudes. |
| 155–160: top HUD and delta 22/23 | 159–164 | Semantic conditions remain: restored body control is found, header is excluded, delta 22 is empty, delta 23 is positive. |
| 167–168: three strict controls and one allocation | 169–193 | Keep the original three controls, require each real center and exactly two magnitude kernels. The ndarray comparison sentinel at 173–178 records real `dv/dh > threshold`; line 189 requires exactly `[34,34]`. This disallows evaluating the relaxed two-dimensional masks and then returning an unchanged strict tuple. |
| Same strict early-return obligation | 171, 179–188 | Both `ctl_blobs` and `_be_foreground_components` receive raising sentinels and are restored in `finally`. Extracting the foreground primitive cannot bypass the original no-recovery obligation. |
| 169–170: cache counter setup/clear | 194–198 | Count real directional kernels while retaining cache clear and eventual cleanup. |
| 173–174: miss is not a hit | 201–202, 206 | Miss must report false, execute exactly two kernels, and equal direct uncached full ordered tuples. |
| 175–177: hit reuses tuple without new allocation | 203–206 | Preserve **same tuple object** and true-hit requirements; add zero extra real gradient operations. |
| 178–181: visual/crop/episode invalidation | 207–211 | Keep all three invalidation inputs; each must compute a fresh directional pair and equal the direct output. |
| 183: restore and clear | 212–213 | Restore the actual kernel and clear cache, preventing leakage into another case. |
| 184–186: allocation-specific report | 214–218 | Report real directional count, exact comparison sequence, both recovery sentinel names, hit work and invalidation inputs; explicitly not a latency claim. |
| 190–215: internal lines, corners, cap and coordinate semantics | 222–247 | Retain every original fixture and assertion: one horizontal/vertical internal line, two-line negative, full corners, ten-result rectangle cap, normalized 35-cell uniqueness and 0..999. |

Both [normal G23](../results/regression-a4e6984/normal/g23.json) and [optimized G23](../results/regression-a4e6984/optimized/g23.json) pass 8/8 and report `[34,34]`, the two foreground sentinel names and zero extra cache-hit gradients. The comparison check concerns shared **two-dimensional** `dv/dh`; raw-grid strip verification remains real independent work with its geometric contrast tiers and is included in timing.

An earlier mutation check inserted `scan(22,22,True)` before strict return while preserving the returned tuple. Both ordinary and optimized modes rejected it at the comparison-sequence condition. That targeted intermediate check explains why the stronger obligation was added; it is not substituted for the actual C1 G23 receipts.

## `tests/test_r21_hotpath.py` replacements

| Original lines | Original mechanism | Replacement |
|---|---|---|
| 132–143 | 220 deterministic random views | C1 135–148 retain the original `SEED+5` scene-generation statements exactly. New truth fixtures use a separate `SEED+6` RNG at line 136; its five draws cannot alter the original 220 inputs. |
| 144–147 → C1 149–168 | `old['be_ui_candidates'](view) == new[...]` against obsolete detector | Two independently invoked candidate runs on equal/copied pixels must produce exactly equal ordered tuples. Each run must execute exactly two directional differences at prescribed bounded shapes, with distinct buffers. Every proposal must be an immutable six-integer tuple, within 0..999, contain its center, and respect the 14-proposal hard bound. |
| 148–149 → C1 172–182 | Report claimed baseline tuple equivalence | Report now states the narrower honest claim: deterministic candidate tuples and shared magnitudes. Each of the 220 seeds additionally generates a **true rectangle before detection**, with independently known bounds and delta >22; a returned center must lie strictly inside it. Empty output cannot pass. |
| All other properties | Exact resampling/crop/objects/tracks/FFT/threshold equivalence | **Unchanged**. Existing zero-threshold-flip checks retain exact source comparisons. |

The frozen hotpath script SHA-256 is `8f62bf8e22bafcd12b161c184f181087c87706502fb7d56c92f3471f7df393a3`. Both [normal](../results/regression-a4e6984/normal/r21_hotpath.json) and [optimized](../results/regression-a4e6984/optimized/r21_hotpath.json) reports pass 6/6. The retained UI name reports 880 directional operations across 220 twins, 220 independent true-button recalls and a maximum observed ten proposals. Other source comparisons remain exact, including zero FROZEN_EPS/BIG_CHANGE flips.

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

13. Nine RGB polarities per seed with unrelated randomized title/side clutter; require actual interior cell centers rather than grid-line points.
14. Full 1080p pitch-3 lattices at every seed; verify actual cross tensors are at most 16×16, contain RGB probes, and produce fourteen candidates inside the true board.
15. Known 5..20/15/16-cell lattices at contrasts 3..22, with the independently known cells and randomized RGB polarity; exact delta 2 remains a negative. These strong periodic-grid semantics do not change the existing delta-22 negative for isolated buttons.
16. Observe actual RGB `np.diff` inputs across both contrast tiers. An identical strip must not be recomputed within one call, while a repeated frame must still perform fresh raw differences in the next call. Ordered output bytes must agree; a static frame cache cannot satisfy this check.

Both [normal M2](../results/regression-a4e6984/normal/r21_m2_properties.json) and [optimized M2](../results/regression-a4e6984/optimized/r21_m2_properties.json) pass all **16/16 families ×200 seeds**, including both real-validator negative families. These are synthetic property results; actual production M2 is separately [PASS on the 68 admitted frames](../results/frozen-run-a4e6984/m2_report.json), with 2/68 empty outputs and independent interior-cell/title oracles.

## Eight independent invariant families

Both [normal invariants](../results/regression-a4e6984/normal/r21_07_invariants.json) and [optimized invariants](../results/regression-a4e6984/optimized/r21_07_invariants.json) pass 8/8, each at 200 trials, against the actual `0aca786d` baseline for the differential cases. Final test source SHA-256 is `220a7ad6290073616ca9ec79c89662abaaa6ae918340b6134df609b1baacc499`.

| Added family | Per-mode executed obligation |
|---|---|
| Evidence pixels/thresholds | 1,800 threshold comparisons, 400 original resize cases, 800 full-frame/exact-size cases, 2,400 fused-domain/fallback JPEG/PNG cases, 200 full-signed-domain ownership cases; zero threshold flips |
| Ledger snapshot ownership | 3,600 observations, 22,800 shared baseline endpoints, 200 settlements, 5,600 hash windows and 600 24-MiB retention cases; all values equal and input mutation isolated |
| Cache identity | 600 misses and 600 hits, full byte/order equality, shape/dtype alias negatives |
| Coordinate consumers | Actual cooling, controller, mounted Coach request and Compiler mapping; 2,972 kept and 828 cooled outputs matched the exact normalized-bucket oracle |
| Dense/sparse adjacency | 1,301 geometry edges plus 4,930 supplied sparse-grid edges, pitches 15..250, translation and no invented or skipped supplied intermediate axis point |
| Pair/shop bounded liveness | 2,266 pair and 6,711 shop emissions, proposal/send ownership, 196-attempt/28-anchor bounds, 200 exact cooldown/expiry checks under explicit eventual-send/eventual-settle assumptions |
| Rectangle projection geometry | Fourteen separately generated subfamilies, each 200 trials; full outer rectangles where required, one-line positives, two-line negatives and header negatives |
| Foreground components | 4,000 masks over twenty densities per seed, all thirteen Blob fields and output order versus actual baseline `ctl_blobs`, 200 over-cap tied cases and 200 forbidden row-wrap cases, read-only/strided inputs |

### Delta-22 requirement resolved by user authorization

The initial request combined preservation of all prior zero-threshold-flip checks and “delta 22..33 100% recall.” The pinned G23 check explicitly requires delta 22 rejection (`>22`), so those two statements conflict for the identical image. After that identical-input conflict was identified, the user explicitly authorized the existing hard boundary. The C1 tests check all of delta 22..33: **22 is the negative boundary, 23..33 require 100% recall**. Both modes pass the retained negative and all required positives. This conflict is resolved, not an outstanding BLOCK, and no threshold flip is hidden.

## Runner updates

`run_r21_regressions.py` adds both M2 and invariant plan entries, pins their actual tests and the M2 validator source, and reports baseline/M2/invariant suite counts separately. The original 13-suite plan, optimization modes, byte-drift detection, checked assertion runner, candidate optimization sentinel, and all existing suite arguments remain intact.


Under `python -O`, the candidate inherits optimization while the checked test runner compiles test/fixture assertion bodies with optimization disabled; assertion and candidate-optimization sentinels are both required. New property `check`/`require` branches also raise explicitly. Thus optimized execution does not silently remove the acceptance conditions.

The formal receipts certify the C1 source identity and the stated functional claims, not unconditional perception completeness, real-game M1/G4, or performance. The separate [C1 performance report](../results/frozen-run-a4e6984/performance_report.json) records **BLOCK**; passing the functional suites does not override its timing gates. A remaining source-help wording mismatch is recorded in [the invariant audit](invariants_audit.md): actual controller candidates may number fourteen, Coach exports ten, but C1 `BE_HELP` still says controller “up to 10.” Runtime bounds and coordinate values are not changed to make that stale sentence true. No frozen code was edited during this document review.

## C2 addendum: additional exact optimizations; formal gates await freezing

This addendum concerns the post-C1 optimization candidate. All earlier source hashes, line maps and PASS receipts in this document remain explicitly **C1**. C1's performance BLOCK is retained. At the time of this document update, the combined C2 source still requires a new frozen Git identity, ordinary/optimized regressions, admitted M2 and exclusive full-boundary timing. After the empty-PIL guard revision, the [C2 construction receipt](build_reproducibility-c2.json) records two independent clean builds with all 16 artifacts equal and both actual `git apply` results byte-identical. The resulting notebook SHA256 is `942decfd853e7b40815190f7ae48605eb8ebb09d722215b40483d71b7817a40c`, agent SHA256 is `422d884de3488e35f63b2f61c16ebad72a590c2dde7d23f00d45814abace82e3`, and Cell20 SHA256 is `a9e74e942ea38e0e5c6fcd85c15b61672b14e44e3a9da525018d2c08f1d816f9`. Earlier intermediate build hashes do not identify this source. This is pre-freeze construction evidence; the formal suite still repeats build attestation on the frozen identity. This document-only update does not execute tests or timing and does not declare C2 CPU_READY.

### Production changes do not replace another semantic assertion

The integrated detector has a **95-line main function, 117-line grid helper and unchanged 56-line foreground helper**. Their entire execution remains inside the detector/perception cost boundary. The main function segment, without a final newline, is SHA256 `0b4669ba6a6a95704d5d4b06f7f38308af60a340c5e7fee0fbf377d9248274c8`.

| C2 source location | Change and exact obligation retained |
|---|---|
| `r21_07_ui_detector.py:14–26` | The per-call strip key uses `(axis,indices.tobytes())` and one `dict.get`. The internally constructed one-dimensional indices have a common integer dtype. The local dictionary does not survive the call; the existing dual-tier property still requires fresh differences on the next frame. |
| Same file, 28–35 | Fuse the original peak predicates after the exact integer ceiling of `start`. Fewer than six nonzero eligible projection values is a necessary failure condition, since every valid peak in a nonnegative count projection is nonzero. Six peaks, gap checks, longest-run selection, polarity and cross-axis grid validation are unchanged. |
| Same file, 193–208 | Delay bound normalization until greedy dedup keeps a rectangle. Compute every center with the same integer formula; retain the same cap, order and normalized `<=35` blocking. Packed foreground coordinates are not rescaled. |
| Same file, 211–219 | Select the original stable top 12 before pruning boundaries that cannot support even the minimum legal span. Removed rows/columns have no true support for any legal interval; no replacement boundary is admitted. Actual coordinate gaps retain separate local runs. |
| Same file, 224–239 | Replace padded selected integrals with the exact inclusive identity `I[r+1]-I[l] = J[r]-J[l-1]`, possible because endpoints are positive. Encode supported endpoints plus the original 0/1 internal-run constraint in disjoint prefix-label ranges. The complete rectangle matrix is still evaluated. |
| Same file, 241–250 | Cancel only the common positive factor 999 in aspect inequalities and reuse unchanged integer deltas for strong priority and area. Valid pair order and stable tie order remain identical. |
| Same file, 272 | If the original foreground gates accept no new box, return the already deduplicated second list. If any box is added, the original combined greedy operation still runs. |

The [main-function proof](../diagnostics/c2/c2_rect_proof.md) gives the interval, sentinel, ordering, normalization and termination arguments. Its [scratch quality index](../diagnostics/c2/c2_rect_variant-quality-summary.json) binds 1,080 exact ordered-output comparisons, all 68 manifest-bound full-chain comparisons, strengthened G23, 16×200 M2 and 8×200 invariant families. Those batches were **ordinary Python only**, with unchanged C1 test files and no performance sampling. The [grid quality record](../diagnostics/c2/c2_grid_quality.json) separately binds 2,000 periodic-equivalence cases, seven 200-seed grid families, 80 production views and 68 full chains. Neither component record substitutes for the final integrated C2 gates.

G23 is not changed again for C2. Its actual `[34,34]` shared-gradient comparison sentinel, both raising foreground sentinels, true-button centers, cache work/equality obligations and all original eight names remain in force. There is no new exception permitting relaxed work on the strict early return, and no acceptance of determinism in place of independent geometry.

### Integer crop/tracker optimization: guarded domains and retained counterexamples

`patches/r21_07_perception.py`, SHA256 `161674bcb7ddc60ea7353b39062c0cc450e2656fc3440f3a6c081a23a27c490b`, replaces the original top-level `content_box` and `CtlTracker._objects` at build time only after verifying unique definitions and their pinned predecessor hashes. Runtime ownership, feature flags and dependencies do not change.

The crop fast path at lines 31–33 requires nonempty `H×W×3 uint8`, PIL RGB, an ordinary Python `int` tolerance and the range 0..255. Its integer closed interval is exactly the original strict RGB-difference threshold, including half-integer medians. The endpoints fit int16. All other modes, materializations and tolerance types use the original arithmetic/conversion path. An empty PIL ring can have a NaN median; the nonempty guard preserves the old return and warning sequence rather than introducing a NaN-to-int16 cast warning. Border proportion, row/column count gates, reduction, mapping and owned-image cache are unchanged.

The tracker still performs the same quantization, component labeling, stable color/component ordering, minimum count, per-color top 12, large-component rejection, static counting and geometry-cache updates. Vectorizing final fields does not impose a new global cap: the existing stop after a completed color when at least 80 survived, including its possible overshoot, remains. At line 134, dtypes whose item size is at least `intp` retain original scalar Python `int` construction.

That fallback fixes an actual failed proposal: a `20×30×3 uint64` image with a 3×3 red patch at `2**63+32` produces an accepted original Blob whose red field is `+2**63`. Unconditional `astype(intp)` instead produced `-2**63` and a cast warning. The failing source and exact mismatch are retained in the [domain counterexample](../diagnostics/c2/c2-domain-counterexample.json); the final guard and its range argument are documented in the [input-domain audit](../diagnostics/c2/c2_perception_domain_audit.md). Production uint8/int16 still use the vector path. Previously unsupported floating tracker inputs still raise their original `TypeError`; this tracker contract does not weaken the separate UI detector's floating-input properties.

### Exact C2 hotpath addition: 219 fixed subchecks, no denominator reduction

This line map binds `tests/test_r21_hotpath.py` SHA256 **`35f099af9a03532423f76d5bb427c0cfe49fb4af13612202c5c04bcc9df01c8c`**. The original six named cases, their order, `TRIALS=220`, source comparisons and **220×8** tracker update schedule remain. The helper adds details to the existing `colour_buckets_components_matches_and_static_clocks` case; it does not replace that case, move it to a synthetic-only oracle or add 219 to the top-level denominator.

| C1 location → C2 location | Exact additional obligation / preserved obligation |
|---|---|
| New helper, 59–70 | Explicit raising `require`; compare actual returns or exception classes and all Blob slots. Conditions remain active under `python -O`. |
| New helper, 72–81 | Four signed/unsigned large-integer cases. The uint64 fixture must actually emit one Blob with original RGB exceeding `intp`; both a vacuous empty result and a narrowed integer fail. |
| New helper, 82–101 | Three empty axes, two distinct empty-selection paths and eight float32/float64 cases including NaN/±Inf. Empty results must be exactly `[]`; original unsupported floating inputs must raise `TypeError`. |
| New helper, 102–119 | Seven PIL modes × two owned states × fourteen tolerances = 196 fixed comparisons. Old/new receive fresh independent images so one result cache cannot satisfy both calls. Return values and exception classes must agree. |
| New helper, 120–136 | Three empty PIL sizes × two owned states = six cases. Compare complete warning category/message sequences as well as outcomes; restore both tolerances in `finally`. |
| C1 95–115 → C2 177–197 | Preserve the original `SEED+1` generator, every one of 220 views, eight updates per view, all track fields, global history, shifts and static masks. No new RNG draw is inserted. |
| C1 report at 116 → C2 198–207 | Keep the original randomized **5fcdf1a** oracle. Load the separately pinned **`history/0aca786d/entry.ipynb`** only for the new domain subchecks, clean it in `finally`, and add count plus full records to existing details. |
| C1 UI 132–182 → C2 223–273 | Only line numbers move. Keep `SEED+5` scene generation, independent `SEED+6` truth generation, 220 twins, actual two-direction shape/nonalias checks, full tuple contracts and independent true-button recall. |

The new fixed count is **219 = 4 large integers + 3 empty axes + 2 empty selections + 8 floating inputs + 196 crop-domain combinations + 6 empty-PIL cases**. The earlier 213-item draft did not cover the extra empty-median cast warning and is superseded by this explicit addition. These are fixed domain counterexamples, not 219 claimed randomized families. The existing 200-seed M2/invariant requirements and the original named **414** checks remain; the registered complete denominator stays **462 across 30 executions**, pending actual C2 receipts.

The two oracles have deliberately different roles. The original suite's `old` is `history/5fcdf1a`, and all original random comparisons continue against it. The new domain reference is 0aca, whose owned-image path already converts non-RGB materializations to RGB. Reusing 5fc for those extra inputs would incorrectly demand removal of a previously reviewed 0aca behavior. The domain audit records equal pre-change ASTs for 0aca and C1 `content_box` and `_objects`. This addition strengthens the input domain while retaining the earlier oracle on its original schedule.

### C1 help-text discrepancy repaired in C2 source

`patches/r21_07_evidence.py:171–173` changes only the `BE_HELP` controller sentence from `s.ui_buttons: up to 10` to **up to 14**, matching the actual existing controller output. Coach `UI_BUTTONS` still exports at most ten. No coordinate conversion, candidate cap, cooling predicate or pair/shop bound changes to satisfy the wording. The earlier discrepancy remains documented as a fact about C1; it is not an outstanding C2 source-text mismatch.

All source edits above must be included before the new notebook/exports/Cell20 hashes and patch bytes are frozen. Ordinary/-O, admission, performance, and the preserved original names must be verified on that single identity. Development PASS, source-equivalence arguments, early build hashes and short diagnostic means cannot be substituted for those receipts. New-SHA local M1 59-grid and G4 rechecks remain pending.


## 12. C3：将旧帮助文字断言绑定到实际 14 / 10 坐标链

C2 `bc624bae8d2b89e9d848940b32cba49dddd24851` 的完整 30 套结果是 **28 PASS / 2 FAIL**，运行期间源码零漂移；两个失败均为 G23 `generic_examples` 的旧 `up to 10` 帮助文字。原始失败结果保存在 `results/regression-bc624ba/`，不会回写为 PASS。C3 只升级测试及说明，生产 notebook / agent / 四导出 / Cell20 / builder / detector / harness 均保持 C2 字节；完整 30 套与正式性能仍必须在 C3 冻结身份上执行。


旧行号绑定C2上述旧测试，新行号绑定候选 `3015d5ff…`。

| C2旧位置 | C3新位置 | 更强语义义务与保留范围 |
|---|---|---|
| 99–112：generic导航指导、两段通用示例、真实编译及0..999常量范围 | 99–112 | **原AST逐项相同。** Reset/Credits/Quit/screenshot提示、pair/shop唯一示例、compile和全部坐标断言不删。 |
| 113：仅要求帮助字符串 `up to 10 candidate center pairs` | 113调用，313–315核验 | 改为执行完整 `generic_candidate_bounds`；帮助中必须存在且仅存在一行完整十四候选/0..999声明。数字不从当前检测返回数反推。 |
| 无 | 316–337 | 独立生成15×15棋盘，真实detector恰好十四合法候选；独立格心oracle要求十四不同内部格，不以空输出、框线或重复候选凑数。 |
| 无 | 338–349 | 实际 `_ctl_advice → Agent.step → ledger → Controller.call/CtlState`；view字节、完整boxes及十四中心/顺序逐项保持。仅用普通控制器mem观察真实公开 `s.ui_buttons`，不覆盖候选或状态。 |
| 原first-ten语义另在 `current_coach_request` 已检查 | 350–356追加真实十四来源检查 | 保留原current_coach_request全部AST；新增真实grid来源 `_plan_request` 的唯一UI字段、精确前十中心/宽高，与CtlState逐项一致。 |
| 无 | 357–359 | 实际system prompt包含已核实声明，且构造Coach请求不能改写或截断原十四候选。 |
| 114：generic case报告 | 114–115、360–364 | 保留原报告字段并增加真实十四格、CtlState、Coach前十项和entry path；仍明确不声称真实模型调用或真实游戏mount rate。 |
| 其余13个原函数及8项 `CASES` | 其余函数、367–376的同一注册 | 函数AST与case注册AST完全相同。G23原八个名字及顺序、原414及完整462命名检查分母不变。 |

原严格路径的 `[34,34]` 比较观测、双foreground raising sentinel、缓存逐字节/工作量、低对比delta22/23、内部线、十框矩形cap、方法allowlist及拒绝用例均不改。新helper仅属于测试，不增加生产感知成本或任何性能豁免。


独立预检为普通和 `python -O` 各 8/8；四种真实源码 mutation（CtlState 截十、倒序，Coach 扩十四、中心偏一）在两个模式都触发指定语义失败。这是新增断言有实质约束的证据，不替代正式全套。完整身份、逐行论证及收据见 `evidence/g23-c3-migration.md` 与 `diagnostics/c3/`。
