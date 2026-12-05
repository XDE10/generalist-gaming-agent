"""Offline, deterministic reproduction of the exact attached D1--D4 defects.

No image assets are read. D5 is covered by the separate complete-ledger value
and input-ownership properties; timing is measured by the registered benchmark.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def run():
    source = HERE / 'handoff/be_ui_candidates-137.py'
    body = source.read_bytes()
    require(hashlib.sha256(body).hexdigest() == '461a990b7ddc9017b60a2e218db3934e8e4bc5245511919a02cc50305bbddf63', 'attached detector changed')
    tree = ast.parse(body.decode())
    periodic = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'periodic')
    calls = []
    def counted_sorted(values):
        calls.append(len(values))
        return builtins.sorted(values)
    namespace = {'sorted': counted_sorted}
    exec(compile(ast.Module(body=[periodic], type_ignores=[]), 'attached-periodic', 'exec'), namespace)
    complexity = []
    for size in (8, 16, 32):
        calls.clear()
        points = np.arange(size) * 3 + 2
        result = namespace['periodic'](points, 128)
        require(result == points.tolist(), 'periodic reproduction failed')
        complexity.append({'peaks': size, 'sorted_calls': len(calls), 'total_sorted_items': sum(calls),
                           'max_sort_length': max(calls)})
    h, w = 120, 160
    old_sy, old_sx = max(1, h//72), max(1, w//128)
    new_sy, new_sx = (h+63)//64, (w+95)//96
    field = np.zeros((40, 56, 3), dtype=np.int16); field[12:20, 8:18] = 80
    dv = np.abs(field[1:]-field[:-1]).max(2) > 20
    dh = np.abs(field[:,1:]-field[:,:-1]).max(2) > 20
    raw_rows, raw_cols = np.flatnonzero(dv.sum(1)), np.flatnonzero(dh.sum(0))
    require(raw_rows.tolist() == [11, 19] and raw_cols.tolist() == [7, 17], 'difference origin witness')
    # Even dimensions make the historical fourfold fill error exact.
    sh, sw, hud = 50, 80, 6
    qh, qw = len(range(hud, sh, 2)), len(range(0, sw, 2))
    bw, bh = 300, 250
    old_area = bw*sw/1000.0 * bh*(sh-hud)/1000.0
    actual_area = bw*qw/1000.0 * bh*qh/1000.0
    require(old_area/actual_area == 4.0, 'area witness must be exactly fourfold')
    return {
        'scope': 'attached source and synthetic arithmetic counterexamples; not a new candidate timing result',
        'attached_detector_sha256': hashlib.sha256(body).hexdigest(),
        'D1': {'input_shape': [h,w], 'old_stride': [old_sy,old_sx], 'old_work_pixels': h*w,
               'ceiling_stride': [new_sy,new_sx], 'new_work_shape': [(h+new_sy-1)//new_sy,(w+new_sx-1)//new_sx],
               'new_work_pixels': ((h+new_sy-1)//new_sy)*((w+new_sx-1)//new_sx)},
        'D2': {'counted_actual_attached_periodic': complexity,
               'reason': 'Every start/end interval repeatedly sorts its growing gap list; each gap list is also scanned for min/max.'},
        'D3': {'raw_difference_rows': raw_rows.tolist(), 'actual_boundary_rows': (raw_rows+1).tolist(),
               'raw_difference_columns': raw_cols.tolist(), 'actual_boundary_columns': (raw_cols+1).tolist(),
               'small_width_counterexample': {'work_width': 16, 'maximum_row_support': 16, 'old_minimum': 20,
                                              'old_acceptance_possible': False}},
        'D4': {'full_body_shape': [sh-hud,sw], 'actual_q_shape': [qh,qw],
               'historical_box_area': old_area, 'actual_box_area': actual_area,
               'threshold_inflation': old_area/actual_area, 'old_effective_fill_fraction': .48,
               'correct_fill_fraction': .12, 'old_bins': 4096, 'new_bins': 512,
               'odd_dimensions_note': 'Production uses actual q.shape; odd sample counts are not approximated as exactly fourfold.'},
        'D5': {'proof_source': 'review-fixes/tests/test_r21_07_invariants.py',
               'policy': 'One private immutable endpoint snapshot; exact evidence pixels and causal decisions are compared to 0aca786d.'}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'D1': result['D1'], 'D2': result['D2'], 'D4': result['D4']}, indent=2))
