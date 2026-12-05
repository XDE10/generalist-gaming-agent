from pathlib import Path
import hashlib, json, sys, time, warnings
ROOT = Path('/workspace/scratch/e877fab8152f')
RF = ROOT/'repo/collab/r21-02-6pro-review/review-fixes'
sys.path.insert(0, str(RF/'tests'))
from runtime_loader import load_notebook, cleanup
from c2_perception_fixed_domains import fixed_domain_checks

notebook = ROOT/'repo/collab/r21-07-m2-closed/results/frozen-run-a4e6984/frozen/candidate.ipynb'
start = time.perf_counter()
old = load_notebook(notebook)
new = dict(old)
old_cls = old['CtlTracker']
new_cls = type('VariantTracker', (old_cls,), {})
new['CtlTracker'] = new_cls
source = (ROOT/'c2_tracker_objects_variant.py').read_text()
exec(compile(source, 'tracker_objects_variant', 'exec'), new)
new_cls._objects = new['_objects']
exec(compile((ROOT/'c2_content_box_variant.py').read_text(), 'content_box_variant', 'exec'), new)
# Reconstruct the previously measured no-guard function, retaining its exact bytes.
begin = source.index('    if view.dtype.itemsize')
split = source.index('    else:\n', begin)
end = source.index('    geometry = ', split)
body = ''.join(line[4:] for line in source[source.index('\n', begin)+1:split].splitlines(keepends=True))
before = source[:begin] + body + source[end:]
(ROOT/'c2_tracker_objects_before_intp_guard.py').write_text(before)
bug = dict(old); bug_cls = type('BeforeGuardTracker', (old_cls,), {}); bug['CtlTracker'] = bug_cls
exec(compile(before, 'before_intp_guard', 'exec'), bug)
bug_cls._objects = bug['_objects']
try:
    import numpy as np
    view = np.zeros((20, 30, 3), dtype=np.uint64); view[5:8, 5:8, 0] = (1 << 63)+32
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        want = old_cls()._objects(view)[0].rgb
        wrong = bug_cls()._objects(view)[0].rgb
    if want == wrong:
        raise AssertionError('required pre-fix overflow counterexample did not reproduce')
    with warnings.catch_warnings(record=True) as guard_warnings:
        warnings.simplefilter('always')
        records = fixed_domain_checks(old, new)
    result = {'decision': 'PASS', 'diagnostic_only': True,
              'pre_fix_sha256': hashlib.sha256(before.encode()).hexdigest(),
              'pre_fix_counterexample': {'dtype': 'uint64', 'shape': [20, 30, 3], 'pixel': (1 << 63)+32,
                                         'original_rgb': want, 'pre_fix_rgb': wrong,
                                         'warnings': [str(w.message) for w in caught]},
              'fixed_checks': len(records), 'records': records,
              'captured_warning_count': len(guard_warnings),
              'window_seconds': time.perf_counter()-start}
finally:
    cleanup(old)
(ROOT/'c2-domain-counterexample.json').write_text(json.dumps(result, indent=2))
print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))
