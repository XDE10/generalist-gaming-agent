# C2 perception candidates: input-domain audit

## Result

The static audit found a real non-production integer-domain regression in the
first tracker proposal. It is now fixed by retaining the original scalar field
construction for integer dtypes whose item size is at least the platform's
`intp` size. The production `int16` and `uint8` paths retain the vectorized
calculation. The final crop fast path is additionally limited to ordinary
Python `int` tolerances; all other tolerance types use the original arithmetic.

The final files are:

| Function | Scratch file | SHA256 |
|---|---|---|
| `content_box` | `c2_content_box_variant.py` | `5103f745f2db18288b6e64e8620c431f83acbcad068bc3f90ff739463175e878` |
| `CtlTracker._objects` | `c2_tracker_objects_variant.py` | `90800851caade5dc75c7f7446e16bee51b70b9187ec3f87f1e55069f41762a24` |

No production file was edited during this audit. The final revision needs the
normal frozen-build regressions and performance gate; the earlier short
timings refer to the pre-guard source hashes and must not be relabeled as a
measurement of this final revision.

## Reproduced counterexample and repair

Input: a `(20,30,3)` `uint64` array of zeros, with the red channel of one 3x3
patch set to `2**63 + 32`. The original quantization `(view >> 5).astype(int16)`
wraps the high bits into a legitimate color bucket. This is unusual but was
accepted by the original code.

The patch produces one accepted Blob. The original float64 mean is converted
to an unbounded Python integer and yields red `9223372036854775808`. The first
vector proposal's `.astype(intp)` instead yielded `-9223372036854775808` and
reported `invalid value encountered in cast`.

The failing source was reconstructed byte for byte and retained as
`c2_tracker_objects_before_intp_guard.py`, SHA256
`546633a8ea0e225bd4114ceba3238e8799bfdec3ceac5e020f8ea5250ad5a5b0`.
The actual failure, expected value, wrong value and warning are recorded in
`c2-domain-counterexample.json`; this failure is not removed from the record.

The repair uses the original scalar `int(...)` field construction when
`view.dtype.itemsize >= np.dtype(np.intp).itemsize`. The previous color,
component, tie, order and rejection decisions remain identical. On a 64-bit
host, all integer dtypes reaching the fast path have at most 32 value bits, so
their RGB means are far inside `intp`. On a 32-bit host, that same condition
retains the scalar path for 32-bit integer input. No 32-bit execution was
performed; this part is a range argument.

## Count, empty selection and numerical audit

- Counts are from `np.bincount` over component labels and cannot be negative
  for a valid array accepted by the existing component implementation. The
  variant does not introduce signed arithmetic on those counts. Any existing
  failure from invalid component labels remains before the new code.
- Every selected component already passed `cnt >= 2`. Therefore the vector
  division denominators are positive. Empty input axes leave the original
  `order == []` early return intact.
- A nonempty color order can still have no selected components. Both isolated
  one-pixel components and a component rejected by the original large-object
  predicate were explicitly tested. Empty selected arrays lead to a `(0,12)`
  field matrix, an empty output and the same empty geometry cache; no divide by
  zero is evaluated.
- Width, height and coordinate intermediates depend only on valid image
  indices. They are finite and bounded by approximately 1000 in magnitude;
  discarded zero-count labels may have a negative raw span, which the original
  `max(1, int(...))` expression and vector expression both map to one.
- Pixel counts fit the array's native index domain. There is no new conversion
  of a count to an index dtype narrower than that used by the array itself.
- Selected center/edge calculations retain separate multiply/divide/add
  operations in the original order. There is no reassociation or fused
  arithmetic. `tolist()` converts every final integer field to Python `int`.
- Ordinary floating views, including finite float32/float64, NaN and both
  infinities, were already unsupported by `_objects`: `view >> 5` raises
  `TypeError`. The candidate preserves that same early exception. NaN/inf
  cannot reach the new field casts through an accepted ordinary integer
  ndarray; its statistics are sums of finite integer pixels/indices within an
  addressable array. No claim is made about malicious ndarray subclasses or
  monkeypatched NumPy accumulators.

This tracker input-domain statement is distinct from the UI detector's
float/uint8/int16 and nonfinite properties; those detector tests remain intact.

## Crop-domain audit

The optimized predicate is entered only when the actual materialization is
nonempty `H x W x 3` `uint8`, the image mode is RGB, `type(CROP_TOL) is int`, and
the tolerance is in `[0,255]`. The ordinary production value 20 and its real
nonempty controller images meet this guard. Empty PIL images retain the old
path; their empty-ring medians can be NaN, so the new guard also prevents an
extra NaN-to-int16 cast warning.

The median of integer channels is an exact integer or half-integer. Under this
guard, closed-interval endpoints are exact, finite half-integers and their
ceil/floor values lie in `[-255,510]`. They fit int16 without overflow.
Integer interval membership therefore preserves equality and strict threshold
behavior for every pixel, rather than relying on approximate float algebra.

NumPy scalar tolerances, bool, floating values, fractions outside the allowed
range, NaN/inf, complex values, None and nonstandard tolerance types take the
original difference path. Non-uint8 owned materializations also retain the
original int16 conversion. Non-RGB images retain the original materialization
and failure/return behavior; an owned non-RGB image may be converted to RGB by
the already-existing `_frame_rgb`, exactly as in 0aca and C1.

## Fixed regressions

`c2_perception_fixed_domains.py` contains a directly reusable
`fixed_domain_checks(old, new)` helper. It uses explicit `require`, so its
checks are active under `python -O`. SHA256:
`f84684ac70c64d5f9e2cd33b22f98956a57877c0fdd3528c0ff2ebc12871dd52`.

The following 219 fixed checks passed against the original C1 functions and
the final candidates, with no new warnings:

- Four large-integer fixtures: unsigned 64-bit overflow counterexample,
  negative and positive signed 64-bit values, and a large unsigned 32-bit
  value. The unsigned 64-bit fixture explicitly requires the expected original
  red field to exceed the platform's maximum `intp`.
- Three empty-axis shapes, two distinct empty-selection paths, and eight
  floating-view cases covering float32/float64 with zero, NaN, +inf and -inf.
- Seven PIL modes (`RGB`, `RGBA`, `L`, `P`, `1`, `I`, `CMYK`), each owned and
  unowned, crossed with 14 ordinary/nonstandard tolerances. Return values and
  exception classes are compared. These flat-image fixtures exercise domain
  dispatch and failure preservation, not every non-RGB pixel arrangement.
- Three empty PIL sizes, each owned and unowned. Their return values and
  complete warning category/message sequences match the original. Existing
  empty-median warnings are retained, with no extra integer-cast warning.

The full local fixed-check process took approximately 0.18 seconds; that duration is only a
record of the bounded functional check and is not performance evidence.

## Correct integration and oracle selection

Replace the existing top-level `content_box` and the existing
`CtlTracker._objects` in notebook Cell 13 through the builder's source patch
module. Require each target to occur exactly once. Do this before the notebook
hash, Cell 20 manifest and exported `agent.py`/`o1_*.py` artifacts are built.
No runtime monkeypatch is required.

The existing hotpath suite's `old` namespace is **history/5fcdf1a**, not 0aca.
That earlier crop estimator does not have the owned RGB materialization path.
Consequently its owned non-RGB behavior is not the correct oracle for this
C2 change. Keep all existing 220-trial/eight-step comparisons against 5fcdf1a
unchanged, and load the already pinned `history/0aca786d/entry.ipynb` as a
separate `domain_reference` for the new fixed subchecks. Add the fixed checks
as a subitem of the existing object/crop property, reporting the 219 records;
do not reduce the original trials or replace any of the original checks.

A static AST comparison confirms that both target functions in 0aca and
frozen C1 are identical before this proposal:

| Function | AST SHA256 shared by 0aca and C1 |
|---|---|
| `content_box` | `b9b2ab0de4ef85e3293916081b62eea6bca6198abcca4dc2c2961fda28bf1b11` |
| `_objects` | `dc24e42f1bd13e55e1549ac6c7ff59425962e2c5e82208b9e047a1361770f595` |

The fixed checks capture known important boundary cases. They do not constitute
an exhaustive proof over arbitrary Python objects, custom ndarray subclasses,
or injected replacement NumPy implementations.
