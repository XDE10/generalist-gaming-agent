"""Bounded CPU diagnostic, exact outputs; no acceptance timing claim."""
from pathlib import Path
import hashlib, io, json, sys, time, types
import numpy as np
from PIL import Image

ROOT = Path('/workspace/scratch/e877fab8152f')
RF = ROOT / 'repo/collab/r21-02-6pro-review/review-fixes'
sys.path.insert(0, str(RF)); sys.path.insert(0, str(RF/'tests'))
import benchmark_r21_07 as b
from runtime_loader import cleanup, load_notebook

def require(ok, context):
    if not ok:
        raise AssertionError(context)

def blobs(values):
    return [tuple(getattr(blob, field) for field in blob.__slots__) for blob in values]

def tracks(tracker):
    return [dict((k, tuple(getattr(v, f) for f in v.__slots__) if k == 'blob'
                     else list(v) if k == 'hist' else v) for k, v in tr.items())
            for tr in tracker.tracks]

notebook = ROOT/'repo/collab/r21-07-m2-closed/results/frozen-run-a4e6984/frozen/candidate.ipynb'
ns = load_notebook(notebook)
old_content = ns['content_box']; old_objects = ns['CtlTracker']._objects
exec(compile((ROOT/'c2_content_box_variant.py').read_text(), 'content_box_variant', 'exec'), ns)
new_content = ns['content_box']
exec(compile((ROOT/'c2_tracker_objects_variant.py').read_text(), 'tracker_objects_variant', 'exec'), ns)
new_objects = ns['_objects']
views_file = np.load(ROOT/'c1-diagnostic/small-views.npz')
views = [views_file[str(i)] for i in range(24)]
boxes, _ = b.frozen_boxes(RF.parent/'frozen-source/eyes-r4/verify_r4.py')
raws = [b.generated_raw('small', i, boxes['small']['image']) for i in range(24)]
images = [Image.open(io.BytesIO(raw)).convert('RGB') for raw in raws]
result = {'diagnostic_only': True, 'seed': 2107202608, 'frame_count': 24}
start = time.perf_counter()
def deadline():
    require(time.perf_counter()-start < 3, '3-second diagnostic window exceeded')

try:
    content_count = object_count = 0
    for i in range(200):
        rng = np.random.default_rng(2107202608+i)
        h, w = (int(rng.integers(17, 180)), int(rng.integers(17, 240)))
        if i % 40 == 0:
            h, w = 408, 413
        pixels = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        if i % 3 != 0:
            bg = rng.integers(0, 256, 3, dtype=np.uint8)
            pixels[:3] = pixels[-3:] = bg
            pixels[:, :3] = pixels[:, -3:] = bg
        frame = Image.fromarray(pixels)
        ns['CROP_TOL'] = 20 if i < 150 else int(rng.integers(0, 256))
        require(old_content(frame) == new_content(frame), ('crop', i))
        content_count += 1
        if i % 10 == 0:
            frame_a, frame_b = frame.copy(), frame.copy()
            frame_a._r21_decoded = frame_b._r21_decoded = True
            require(old_content(frame_a) == new_content(frame_b), ('owned crop', i))
            require(old_content(frame_a) == new_content(frame_b), ('owned crop cache', i))
            # Non-uint8 materializations must preserve the original int16 cast.
            for dtype in (np.int16, np.float32):
                frame_a, frame_b = frame.copy(), frame.copy()
                frame_a._r21_decoded = frame_b._r21_decoded = True
                cached_pixels = pixels.astype(dtype)
                if dtype == np.float32:
                    cached_pixels += .75
                frame_a._r21_rgb = frame_b._r21_rgb = cached_pixels
                require(old_content(frame_a) == new_content(frame_b), ('non-uint8 crop fallback', i, str(dtype)))
        h, w = int(rng.integers(20, 65)), int(rng.integers(30, 95))
        view = rng.integers(0, 256, (h, w, 3), dtype=np.int16)
        if i % 2:
            view[rng.random((h, w)) < .85] = 30
        ta, tb = ns['CtlTracker'](), ns['CtlTracker']()
        times = rng.uniform(0, 6, (h, w)).astype(np.float32)
        for tracker in (ta, tb):
            tracker.changed_t = times.copy(); tracker.t = 6.
        for j in range(2):
            # Second call crosses static clocks while retaining geometry cache.
            ta.t = tb.t = 6.+j
            a, z = old_objects(ta, view), new_objects(tb, view)
            require(blobs(a) == blobs(z), ('blob fields/order/static/cache', i, j))
            ca, cb = ta._r21_object_geometry, tb._r21_object_geometry
            require((ca is None) == (cb is None), ('cache presence', i, j))
            if ca is not None:
                require(ca[1] == cb[1] and ca[-1] == cb[-1], ('cache fields', i, j))
                require(all(np.array_equal(ca[k], cb[k]) for k in (0, 2, 3, 4)), ('cache arrays', i, j))
            object_count += 1
        deadline()
    ns['CROP_TOL'] = 20
    # Existing dynamic production views, with full chronological tracker update.
    ta, tb = ns['CtlTracker'](), ns['CtlTracker']()
    ta._objects = types.MethodType(old_objects, ta)
    tb._objects = types.MethodType(new_objects, tb)
    for i, view in enumerate(views):
        args = (view, i*.4, ('hold ArrowLeft', 'hold ArrowRight')[i % 2])
        ta.update(*args, scene_change=i in (0, 11))
        tb.update(*args, scene_change=i in (0, 11))
        require(tracks(ta) == tracks(tb), ('actual tracks', i))
        require(ta.shift == tb.shift and list(ta.ghist) == list(tb.ghist), ('actual history', i))
        require(np.array_equal(ta.static_mask(), tb.static_mask()), ('actual static', i))
        require(old_content(images[i]) == new_content(images[i]), ('actual crop', i))
    deadline()
    timing = {}
    for name, funcs, inputs in [('content_box', (old_content, new_content), images),
                                ('objects', (old_objects, new_objects), views)]:
        samples = [[], []]
        for i, value in enumerate(inputs):
            for j in (i % 2, 1-i % 2):
                tracker = ns['CtlTracker']() if name == 'objects' else None
                tick = time.process_time_ns()
                got = funcs[j](tracker, value) if tracker is not None else funcs[j](value)
                samples[j].append(time.process_time_ns()-tick)
        timing[name] = {'old_mean_ms': float(np.mean(samples[0]))/1e6,
                        'variant_mean_ms': float(np.mean(samples[1]))/1e6,
                        'sample_count_each': 24}
    result.update(decision='PASS', content_random=content_count, objects_random_calls=object_count,
                  full_tracker_actual_frames=24, production_crop_frames=24,
                  all_Blob_fields_order_cache_and_static_exact=True, diagnostic_cpu=timing,
                  window_seconds=time.perf_counter()-start)
    require(result['window_seconds'] < 3, '3-second diagnostic window exceeded')
finally:
    cleanup(ns)
(ROOT/'c2-other-perception-diagnostic.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
