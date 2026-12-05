# C2: exact crop and tracker arithmetic reductions

**Revision note:** the hashes and short timings below identify the first
measured proposal. The subsequent domain audit reproduced and fixed a large
integer field-cast counterexample. Use the final hashes and merge instructions
in `c2_perception_domain_audit.md`; the pre-fix failure is retained in
`c2-domain-counterexample.json`.

These two scratch variants target the frozen C1 source at
`a4e6984d8e0c2589c960d0a452ca667bf5a38ae1`. They do not edit the shared repository,
change a threshold, reduce observations, reuse a result from another frame, or
move work outside perception. Their measurements are brief local diagnostics,
not the preregistered performance gate.

## Findings and bounded diagnostic

A full-perception cProfile used 24 original small dynamic JPEGs: 12 opening
observations, 12 gameplay observations, with cycles alternated. The full local
window, including preparation, was 0.546 seconds. `_objects` and `content_box`
were plausible optimization targets outside UI/evidence extraction. The cProfile
file combines separately compiled notebook namespaces with identical filenames;
its formatted per-function counts must not be interpreted as a complete
per-namespace call accounting. It is used only to locate work.

A separate differential and process-CPU diagnostic took 0.656 seconds. Its
timing portion alternated the old/new order on each of 24 actual production
inputs, using fresh trackers for `_objects` and non-owned images for the crop
estimator so no cached result could bypass either implementation.

| Function | C1 mean CPU milliseconds | Variant mean CPU milliseconds | Difference |
|---|---:|---:|---:|
| `content_box` | 0.427086 | 0.356496 | -0.070590 |
| `CtlTracker._objects` | 1.299116 | 1.037129 | -0.261987 |

The sum of these short-run differences is approximately 0.333 ms. This is a
reason to consider integration, not a claim about full-perception p95, the
paired baseline gate, or a new frozen SHA. The integrated full boundary must be
measured again under the registered protocol.

## 1. Exact crop interval membership

File: `c2_content_box_variant.py`

SHA256: `3cfcc907f07edc17404d5ec7f1bbd44095fadadb113b18ed79c924d666f417af`

The fast path is guarded by all of the following: the materialized array has
dtype `uint8`, the PIL mode is RGB, and `CROP_TOL` is an integer in `[0,255]`.
Every other dtype/tolerance retains the original `int16` conversion and
floating difference computation. In particular, an owned image whose cached
RGB materialization is `int16` or fractional `float32` takes that fallback.

The original median of each integer channel is an integer or half-integer.
Changing the input ring from `int16` to `uint8` does not change any value or its
median. Let the channel median be `b`, the integer pixel be `p`, and the integer
tolerance be `t`. All these arithmetic values are exactly representable. Then:

`abs(p-b) > t` if and only if
`p < ceil(b-t)` or `p > floor(b+t)`.

The interval endpoints range from -255 to 510 and therefore fit `int16`.
The implementation evaluates that exact predicate channel by channel and ORs
the results. This equals the old maximum-over-RGB strict comparison at every
pixel, including equality and half-integer boundaries. It avoids the full RGB
`int16` copy and the image-sized `float64` difference temporaries. Ring order,
median, the 3% border criterion, the count of at least two foreground pixels in
each selected row/column, original PIL reduction, coordinate arithmetic and
per-owned-image result caching remain the same.

Validation in the bounded diagnostic:

- 200 seeds `2107202608..2107202807`; arbitrary RGB, uniform borders, and five
  images crossing the original factor-four PIL-reduction boundary.
- The first 150 use production tolerance 20; the last 50 vary the integer
  tolerance through `[0,255]`.
- 20 independently owned-image pairs are compared before and after result
  cache reuse; the same 20 cases also compare cached `int16` and fractional
  `float32` materializations, with original `int16` fallback preserved.
- All 24 actual small dynamic JPEG crop results agree exactly.

Scope: these are finite deterministic cases plus the algebra above. No claim is
made that the tests enumerate every PIL mode or invalid input.

## 2. Vectorized final Blob fields

File: `c2_tracker_objects_variant.py`

SHA256: `546633a8ea0e225bd4114ceba3238e8799bfdec3ceac5e020f8ea5250ad5a5b0`

The variant preserves all source pixel grouping, 512-bin color quantization,
24-color selection and its stable ties, graph component labeling, `bincount`
statistics, min/max accumulation, static pixel counts and geometry-cache
contents. It also retains the exact existing per-color component selection:
minimum two pixels, top 12, original set-seed ordering when counts tie. The
large-object rejection is applied after choosing those same top-12 labels.

Only the final scalar-per-Blob arithmetic changes location. Width and height
are computed once as arrays, with the same multiply, truncation and minimum of
one. A Boolean array encodes the unchanged count/width/height rejection. Each
color's surviving labels are appended in their original order; the loop still
stops only after completing a color when at least 80 have survived, preserving
the original possible overshoot beyond 80. No new global truncation is added.

For the selected labels, coordinates and RGB means use the same float64
operations in the same order. Each operation remains a separate NumPy ufunc;
there is no fused/reassociated expression. Casting finite values to `intp`
performs the same truncation toward zero as the original scalar `int(...)`.
The `[x,y,w,h,n,x0,y0,x1,y1,r,g,b]` field order is unchanged. `tolist()` converts
the resulting integer fields to actual Python integers before construction.
The original `Blob` constructor and static comparison are still used.

Validation in the bounded diagnostic:

- 200 independent seeds, each with two calls. Arbitrary small RGB color fields
  alternate with fields containing 85% common background pixels.
- Every field in `Blob.__slots__`, list order, geometry-cache field tuples,
  retained view/pixel/label arrays and component count agree exactly.
- The second call is a genuine geometry-cache hit with the static clock
  advanced from 6 to 7 seconds; static flags are not frozen with geometry.
- A chronological sequence of 24 actual production controller views executes
  full `CtlTracker.update`, alternating left/right commands and including
  scene resets. Every track dictionary field, Blob, history, shift, global
  history and static mask agrees exactly.

Scope: no model, dispatch, receipt, scene-shift threshold or tracker matching
algorithm changes are proposed. Existing 220-trial, eight-step hot-path
regressions should be rerun on the integrated frozen artifact before adoption.

## Evidence files

- `c2_other_perception_diagnostic.py`, SHA256
  `6bfa3e1a0a801c74d33eb187d77b87a8161317e3daf5c4f40433b1b9c18011bd`
- `c2-other-perception-diagnostic.json`, SHA256
  `4ee6d4c9fd223f4bfe9e1653339039ee12dec4ab7a2155237554db72c3b44677`
- `c2-other-perception-profile.json`, SHA256
  `70da20eddbc9ba855fc83ba9b728a7b80444166bb783200b49edd1f4a677e413`

The bounded diagnostic encountered no differential failures. Both variants
remain scratch proposals until the parent agent deliberately integrates them
and runs the same-source construction, exact regression and paired timing gates.
