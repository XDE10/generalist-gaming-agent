"""Small, frozen-C1 full-perception cProfile; diagnostic only, not a gate."""
from pathlib import Path
import cProfile, io, json, pstats, sys, time

ROOT = Path('/workspace/scratch/e877fab8152f')
RF = ROOT / 'repo/collab/r21-02-6pro-review/review-fixes'
sys.path.insert(0, str(RF)); sys.path.insert(0, str(RF / 'tests'))
import benchmark_r21_07 as b
from runtime_loader import load_notebook, cleanup

notebook = ROOT / 'repo/collab/r21-07-m2-closed/results/frozen-run-a4e6984/frozen/candidate.ipynb'
boxes, _ = b.frozen_boxes(RF.parent / 'frozen-source/eyes-r4/verify_r4.py')
image = boxes['small']['image']
buffer = io.BytesIO(); image.save(buffer, format='JPEG', quality=85)
raws = [b.generated_raw('small', i, image) for i in range(24)]
profile = cProfile.Profile()
records = []
start = time.perf_counter()
for mode, count in [('opening_scene', 12), ('gameplay_scene_skipped', 12)]:
    ns = load_notebook(notebook)
    try:
        wrapper, info = b.prepare(ns, notebook, image, buffer.getvalue(), mode)
        for i in range(count):
            raw = raws[i + (12 if mode == 'gameplay_scene_skipped' else 0)]
            profile.enable()
            result = b.perception(ns, wrapper, b.sample_obs(raw, 32 + i * 4, info), cycles=bool(i % 2))
            profile.disable()
            records.append({'mode': mode, 'id': i, 'stage_ns': result['stage_ns']})
    finally:
        cleanup(ns)
seconds = time.perf_counter() - start
profile.dump_stats(str(ROOT / 'c2-other-perception.prof'))
reports = {}
for order in ('cumulative', 'tottime'):
    stream = io.StringIO()
    pstats.Stats(profile, stream=stream).strip_dirs().sort_stats(order).print_stats(65)
    reports[order] = stream.getvalue()
(ROOT / 'c2-other-perception-profile.json').write_text(json.dumps({
    'diagnostic_only': True, 'frozen_commit': 'a4e6984d8e0c2589c960d0a452ca667bf5a38ae1',
    'frames': 24, 'window_seconds': seconds, 'profile': reports, 'records': records}, indent=2))
print(json.dumps({'frames': 24, 'window_seconds': seconds, 'profile': reports}, indent=2))
