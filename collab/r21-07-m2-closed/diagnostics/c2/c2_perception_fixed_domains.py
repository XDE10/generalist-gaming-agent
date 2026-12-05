"""Tiny fixed domain checks, intended as a subcheck of the existing hotpath suite."""
import numpy as np
from PIL import Image
import warnings

def fixed_domain_checks(old, new):
    def require(ok, context):
        if not ok:
            raise AssertionError(context)
    def outcome(fn):
        try:
            return ('return', fn())
        except Exception as error:
            return ('raise', type(error).__name__)
    def fields(ns, view):
        return [tuple(getattr(blob, field) for field in blob.__slots__)
                for blob in ns['CtlTracker']()._objects(view)]
    records = []
    for dtype, value in ((np.uint64, (1 << 63)+32), (np.int64, -(1 << 63)+32),
                         (np.int64, (1 << 62)+32), (np.uint32, (1 << 31)+32)):
        view = np.zeros((20, 30, 3), dtype=dtype)
        view[5:8, 5:8, 0] = value
        a, b = outcome(lambda: fields(old, view)), outcome(lambda: fields(new, view))
        require(a == b, ('large_integer_Blob_fields', str(dtype), a, b))
        require(a[0] == 'return' and len(a[1]) == 1, ('large_integer_fixture_requires_blob', str(dtype), a))
        if dtype == np.uint64:
            require(a[1][0][9] > np.iinfo(np.intp).max, 'uint64 must exercise original unbounded Python RGB int')
        records.append({'name': 'large_integer_Blob_fields', 'dtype': str(dtype), 'result': a[0], 'rgb': a[1][0][9:12]})
    examples = []
    for shape in ((0, 0, 3), (0, 4, 3), (1, 0, 3)):
        examples.append(('empty_axis_'+str(shape), np.zeros(shape, dtype=np.int16)))
    isolated = np.zeros((20, 30, 3), dtype=np.int16)
    isolated[[1, 9, 17], [1, 12, 24], 0] = 32
    examples.append(('empty_ix_isolated_components', isolated))
    rejected = np.zeros((20, 30, 3), dtype=np.int16)
    rejected[5:10, 5:11, 0] = 32
    examples.append(('empty_ix_original_large_component_rejection', rejected))
    for dtype in (np.float32, np.float64):
        for value in (0., np.nan, np.inf, -np.inf):
            examples.append(('unsupported_float_'+str(dtype)+'_'+str(value), np.full((5, 6, 3), value, dtype=dtype)))
    for name, view in examples:
        a, b = outcome(lambda: fields(old, view)), outcome(lambda: fields(new, view))
        require(a == b, (name, a, b))
        if name.startswith('empty_'):
            require(a == ('return', []), (name, a))
        if name.startswith('unsupported_float_'):
            require(a == ('raise', 'TypeError'), (name, a))
        records.append({'name': name, 'result': a[0], 'exception': a[1] if a[0] == 'raise' else None})
    tolerances = [20, 20., 20.5, -1, 256, True, np.int16(20), np.uint64(20),
                  np.nan, np.inf, -np.inf, None, complex(20, 1), np.array(20)]
    old_tolerance, new_tolerance = old['CROP_TOL'], new['CROP_TOL']
    try:
        for mode in ('RGB', 'RGBA', 'L', 'P', '1', 'I', 'CMYK'):
            for owned in (False, True):
                for tolerance in tolerances:
                    old['CROP_TOL'] = new['CROP_TOL'] = tolerance
                    # Fresh images prevent the old result cache satisfying the new call.
                    fa, fb = Image.new(mode, (30, 21)), Image.new(mode, (30, 21))
                    if owned:
                        fa._r21_decoded = fb._r21_decoded = True
                    a = outcome(lambda: old['content_box'](fa))
                    b = outcome(lambda: new['content_box'](fb))
                    require(a == b, ('crop_domain', mode, owned, repr(tolerance), a, b))
                    records.append({'name': 'crop_domain', 'mode': mode, 'owned': owned,
                                    'tolerance': repr(tolerance), 'result': a[0],
                                    'exception': a[1] if a[0] == 'raise' else None})
        old['CROP_TOL'] = new['CROP_TOL'] = 20
        for size in ((0, 0), (0, 4), (4, 0)):
            for owned in (False, True):
                answers = []
                for namespace in (old, new):
                    frame = Image.new('RGB', size)
                    if owned:
                        frame._r21_decoded = True
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        result = outcome(lambda: namespace['content_box'](frame))
                    answers.append((result, [(w.category.__name__, str(w.message)) for w in caught]))
                require(answers[0] == answers[1], ('empty_crop_original_warnings', size, owned, answers))
                records.append({'name': 'empty_crop_original_warnings', 'size': list(size),
                                'owned': owned, 'result': answers[0][0][0], 'warnings': answers[0][1]})
    finally:
        old['CROP_TOL'], new['CROP_TOL'] = old_tolerance, new_tolerance
    return records
