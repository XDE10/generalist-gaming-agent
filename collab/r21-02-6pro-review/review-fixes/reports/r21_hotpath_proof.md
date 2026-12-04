# R21 perception: exact transformations and remaining timing failures

This note describes `patches/r21_hotpath.py` and the real-source CPU tests. It
does not declare the performance gate passed. The authoritative timing result
must come from the frozen candidate's `benchmark_r21.py` run and its independent
`r21_performance_gate.py` validation. Exploratory profiles retain their own
candidate hashes and must not be presented as measurements of a later build.

## 1. One current-observation decode and exact motion endpoints

`QwenAgent._frame_for(obs)` owns the current observation's decoded RGB PIL
image. The wrapper's menu detector and `QwenAgent._step` call this same method.
For an immutable `bytes` object, an identical observation frame number and raw
object return that exact image object. A new observation performs one current
JPEG decode. `_frame_rgb` materializes its NumPy RGB array once; every later
consumer receives the same read-only array. PIL reduction/conversion methods
operate on the already decoded image, so they do not reopen its JPEG.

The summary function is the original operation sequence, exactly:

```python
np.asarray(decoded_rgb.convert('L').resize((96, 54), BILINEAR),
           dtype=np.float32) / 255.0
```

Both motion endpoints call this function, or reuse a result previously produced
by this exact function for byte-identical input. No endpoint uses JPEG `draft`,
RGB resizing before grayscale conversion, or a different reduction kernel.
The `a != b` condition encloses both history-endpoint calls. Thus `a == b`
leaves `motion` at the literal floating-point value `0.0` without decoding either
history endpoint. This statement concerns history endpoints: the current image
still has its one shared decode because other perception consumers need it.

For distinct endpoints, the executed floating-point subtraction, absolute value
and mean are the same operations on the same float32 arrays as the reference.
Consequently the error against that reference is zero, including at 0.004 and
0.22. This is stronger than an empirical tolerance bound. The randomized tests
also execute the historical threshold cases and equal-history/noncurrent-image
cases with an endpoint decoder that raises if called.

An unrelated, previously unseen history JPEG cannot reuse the current or prior
decision summary. The exact path then decodes that history image too. The
diagnostic script explicitly constructs this case and counts one current decode
plus one history decode; it is not concealed by the one-current-JPEG contract.

## 2. Evidence area statistics retain the original reduction chain

The evidence image is constructed from the shared decoded RGB PIL image:

```python
cur = frame.crop(fbox) if fbox else frame
cur.reduce(max(1, min(cur.size) // 80)).resize((112, 80), BILINEAR)
```

The conversion to the ledger's int16 array follows the resize. This is the
original evidence representation, including the intermediate integer box
reduction and its rounding. `ctl_vnow` is never consulted. The shared PIL image
and shared RGB array represent the same one decoded frame; retaining PIL's
native reduction avoids an unnecessary RGB-array-to-PIL allocation.

Therefore every evidence channel, changed-pixel mask and area count is equal to
the original chain. The two dim vertical-line counterexample has zero changed
ledger pixels, below G1's 134-pixel threshold, instead of the polluted 160.
An attempted NumPy integer box implementation was rejected: 167 of 240 generated
cases differed by one intensity unit. Those failures are retained as exploratory
evidence, and that implementation is absent from production.

## 3. Max-contrast view: no block transpose-copy and exact ties

For each RGB channel, the decoded intensity and integer background lie in
`[0,255]`. Subtraction in int16 therefore lies in `[-255,255]`, and its absolute
value lies in `[0,255]`. Storing the channel maximum in uint8 loses no value and
cannot wrap. The implementation uses only a signed two-dimensional channel
temporary, rather than a full three-channel int16 frame.

Let a block's contrast values be `D[y,x]`, with `0 <= y,x < k`. The original
flattened argmax returns the lexicographically first pair `(y,x)` maximizing D.
Define `M[y] = max_x D[y,x]`. The first row maximizing M must be the row of that
lexicographically first pair; the first maximizing column within that row must
be its column. Hence the decomposition

```python
b4 = d.reshape(H2 // k, k, W2 // k, k)
by = b4.max(3).argmax(1)
bx = b4[row, by, col, :].argmax(2)
```

is exact, including all ties. `b4` shares storage with `d`; there is no full
`transpose(...).reshape(...)` copy. The implemented last-axis maximum uses k
`maximum` ufunc passes because the generic uint8 tiny-axis reducer was slower on
this CPU. Integer maximum is associative and exact, so this changes no value.
For k=2, the first argmax of two elements is precisely the strict comparison
`second > first`; this specialized expression preserves ties while avoiding two
generic short-axis reductions. It is a general size-based kernel choice.

Contiguous RGB crops use a flat `take` at the resulting pixel indices.
Noncontiguous crops retain their true parent row stride through two-dimensional
indexing. Fractional or out-of-image crop coordinates still use PIL's original
rounding/padding behavior. Background-mode ties retain the lowest color code.

The randomized test compares every output channel, every crop box and all block
factors 1 through 16 against the old representation, rather than comparing only
aggregate motion or a downstream label.

## 4. Color buckets and exact connected components

Color quantization, selected color order, count gates and the per-color top-12
limit are unchanged. One stable integer sort groups the candidate pixels;
there are no 24 separate full-image `code == c` scans.

The original blobs are components of the 8-neighbor `CTL_CELL` occupancy grid,
not components of individual source pixels. Every horizontal run is already
connected, so replacing each run by one graph vertex preserves connectivity.
The only edges remaining between distinct runs connect adjacent rows at offsets
zero or plus/minus one column. The new batched graph includes all three cases
for every selected color. Removing consecutive duplicate pairs removes repeated
copies of the same edge and therefore cannot change a component.

Union steps link a larger root to a smaller root. Parent labels strictly
decrease when changed, so pointer compression terminates. A union connects only
the endpoints of an original edge. Once no distinct-root edge remains, all and
only vertices connected by an original path have the same root. Colors have
disjoint label intervals and no cross-color edge, so their component lists can
be obtained from disjoint count-array slices without per-color `unique` sorts.

Raw numeric root labels do not define the externally visible order. Equal-count
ties use the exact original tuple-set seed order. The first seed position of a
component is computed by `minimum.at`; sorting by descending count and ascending
first seed position reproduces the old stable ordering. When the first 13 counts
contain no tie, this seed reconstruction cannot affect the first 12 entries and
is skipped. Geometry filters remain after the top-12 selection, and the original
complete-color stopping rule at 80 objects remains unchanged.

Pixel sums are integer-valued and far below float64's exact-integer limit at the
bounded tracker resolution. The same counts, sums, extrema, RGB averages,
integer conversions and static thresholds therefore produce the same Blob
fields. Equivalent views can reuse immutable geometry, but each call constructs
fresh Blobs and recomputes static flags against the current `static_mask()`.
Tracker time, changed-pixel clocks, histories and matching still advance.

## 5. Matching and phase correlation

Matching constructs one pairwise matrix of coordinate differences, size ratios
and color distances. Its first distance filter is Chebyshev distance. For every
finite pair, `max(abs(dx), abs(dy)) <= hypot(dx,dy)`; taking the minimum of the
unshifted and scene-shifted lower bounds preserves this inequality. Therefore a
pair rejected by the vectorized radius test cannot pass the original Euclidean
test. Surviving pairs use the original scalar `math.hypot`, original radius
comparison, pair sort and ambiguity logic. This avoids relying on NumPy and
libm having identical hypot rounding at the radius boundary.

Phase correlation reuses the already computed zero-shift change mask for each
overlap window. A slice of that mask is exactly the former comparison of the
same two image slices. FFT sizes, dtypes, normalization, window values, peak
candidate order and tie handling are unchanged. Changing FFT size or precision
was deliberately not used to manufacture a speed result with different peaks.

## 6. UI edge reuse

Strict and relaxed UI scans threshold the same horizontal and vertical RGB
edge magnitudes. Those magnitudes are now computed once using the exact
three-channel absolute-max kernel. Thresholds, row/column grouping, geometric
filters, candidate ordering, deduplication and ten-candidate bound are unchanged.
Both the independent 240-case probe and the 220-case frozen property compare
complete proposal tuples and order.

## 7. Validation boundary and timing honesty

`tests/test_r21_hotpath.py` runs six seeded properties, 220 generated trials each:
view/crop equivalence, object/tracker/history/static-clock equivalence, phase
correlation equivalence, UI proposal equivalence, exact sampling/thresholds and
one-current-decode ownership. The tracker property contains 1,760 consecutive
updates and crosses the five-second static threshold. Checks are explicit and
remain active under `python -O`.

The primary timing protocol uses 270 paired observations for each of two modes
and two image families: 1,080 raw rows and 2,160 measured branches. Each decision
has newly generated JPEG bytes, with true 1920x1080 full noise for worst. The
fixed generator and seed schedule are registered before candidate import. The
gate requires 540 distinct hashes and identical `(box,sample)` bytes across the
two modes, exact stage arithmetic, and all samples retained. Ten cold and 260
warm samples are reported separately. A 999 ms poisoning run must fail.

The first stage includes the actual one-current decode plus menu sentinel or
Scene, and records separate `decode_rgb_ns` and `menu_scene_ns`. The second stage
contains the exact luminance summary/motion/key. No decoding cost is omitted
because its stage name changed. Full p95 is the quantile of whole-observation
totals, not a sum of unrelated stage quantiles.

`profile_r21_hotpath.py` distinguishes cached calls from uncached computation,
including an uncached view with fresh PIL-to-NumPy materialization.
`profile_r21_dynamic.py` uses independent 1080p decision images to measure view,
objects, scene shift, matching and full tracker update. Line traces are inclusive
and carry tracer overhead; they identify work but are not acceptance timings.
`diagnostic_r21_perception.py` separately records the identical-byte best case
and the unseen-history counterexample. Neither is substituted for the dynamic
primary benchmark.

Exploratory results already show why a performance PASS cannot be assumed:
the exact current RGB decode, exact full-image evidence reduction and genuine
changing-view reconstruction remain substantial work. The retained static case
is much faster, but it does not satisfy the dynamic requirement. All unmet
1.5/5/25/35 ms limits must remain FAIL/BLOCK in the final audit. No GPU, model,
remote game runtime, new native dependency or sealed game source is used here.
