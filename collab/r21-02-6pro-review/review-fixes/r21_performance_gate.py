"""Strict R21 ultimate CPU timing gate over every registered paired sample.

The historical 2 ms gate is unchanged in performance_gate.py. This gate freezes
the new 1.5/5/25/35 ms p95 limits and the 200 ms per-observation decision budget.
A single 999 ms poisoned row therefore fails even when it cannot alter p95.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

SCHEMA = 'r21-ultimate-performance-v1'
MODES = ('opening_scene', 'gameplay_scene_skipped')
BOXES = ('small', 'worst')
BRANCHES = ('without_cycle_calls', 'with_cycle_calls')
STAGES = ('scene', 'decode_motion_small', 'crop_view_tracker', 'evidence_ui', 'state_and_cycles')
DYNAMIC_SEED = 21061205
DYNAMIC_INPUT_SCHEDULE = ('sample i uses PCG64 default_rng(21061205+i); identical i inputs across both modes/branches; '
                          'worst independently generated 1920x1080 full noise; small changes32 seeded pixels')
HISTORY_SCHEDULE = ('four dense20FPS records contain current decision JPEG; unseen distinct history JPEG tested '
                    'separately; delta compares independent decision frames')
BUDGETS = {
    'eyes_r4_p95_ms_lt': 1.5,
    'full_opening_scene_small_p95_ms_lt': 35.0,
    'full_opening_scene_worst_p95_ms_lt': 35.0,
    'full_gameplay_scene_skipped_small_p95_ms_lt': 5.0,
    'full_gameplay_scene_skipped_worst_p95_ms_lt': 25.0,
    'per_sample_total_ms_lt': 200.0,
}
HASH_FIELDS = ('candidate_sha256', 'benchmark_sha256', 'loader_sha256', 'gate_sha256',
               'fixture_helper_sha256', 'legacy_verifier_sha256', 'make_boxes_function_sha256',
               'dynamic_generator_sha256')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def statistics(values):
    require(bool(values), 'empty timing series')
    require(all(type(x) is int and x >= 0 for x in values), 'timing must be nonnegative integer ns')
    ordered = sorted(values)
    n = len(ordered)
    middle = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    return dict(samples=n, p50_ms=middle / 1e6,
                p95_ms=ordered[max(0, int(.95 * n) - 1)] / 1e6,
                max_ms=ordered[-1] / 1e6)


def validate_registration(reg):
    require(isinstance(reg, dict) and reg.get('schema') == SCHEMA, 'registration schema')
    for key in HASH_FIELDS:
        require(isinstance(reg.get(key), str) and re.fullmatch(r'[0-9a-f]{64}', reg[key]), 'invalid hash: ' + key)
    require(reg.get('modes') == list(MODES) and reg.get('boxes') == list(BOXES), 'registered modes/boxes')
    require(reg.get('branch_order') == list(BRANCHES), 'registered branch order')
    require(reg.get('sample_ids') == list(range(270)), 'registered sample IDs')
    require(reg.get('temperature_order') == ['cold'] * 10 + ['warm'] * 260, 'registered temperatures')
    require(reg.get('iterations_per_case') == 270 and reg.get('cold_per_case') == 10
            and reg.get('warm_per_case') == 260, 'registered sample counts')
    require(reg.get('budgets') == BUDGETS, 'budget drift')
    require(reg.get('p95_definition') == 'sorted[int(0.95*n)-1]', 'quantile drift')
    require(reg.get('release_evidence_eligible') is False and reg.get('protocol_stub') is True,
            'synthetic timing evidence cannot authorize production')
    require(reg.get('dynamic_inputs') is True, 'independently changing decision JPEGs required')
    require(type(reg.get('dynamic_seed')) is int and reg['dynamic_seed'] == DYNAMIC_SEED,
            'dynamic input seed drift')
    require(reg.get('input_schedule') == DYNAMIC_INPUT_SCHEDULE, 'dynamic input schedule drift')
    require(reg.get('history_schedule') == HISTORY_SCHEDULE, 'dense history schedule drift')
    require(type(reg.get('jpeg_quality')) is int and reg['jpeg_quality'] == 85, 'JPEG encoding drift')
    require(reg.get('input_generation_timed') is False, 'input generation must precede measured perception')
    images = reg.get('images')
    require(isinstance(images, dict) and set(images) == set(BOXES), 'registered input image families')
    for box in BOXES:
        info = images[box]
        require(isinstance(info, dict), 'registered image description')
        size = info.get('size')
        require(isinstance(size, list) and len(size) == 2 and all(type(x) is int and x > 0 for x in size),
                'registered image dimensions')
        for key in ('rgb_sha256', 'jpeg_sha256'):
            require(isinstance(info.get(key), str) and re.fullmatch(r'[0-9a-f]{64}', info[key]),
                    'registered image hash: ' + key)
    require(images['worst']['size'] == [1920, 1080], 'worst must be true full-resolution 1080p')


def evaluate(reg, rows):
    validate_registration(reg)
    require(isinstance(rows, list) and len(rows) == 1080, 'incomplete raw denominator')
    profiles, checks, input_identities, unique_inputs = {}, [], {}, set()
    offset = 0
    for mode in MODES:
        profiles[mode] = {}
        for box in BOXES:
            group = rows[offset:offset + 270]
            offset += 270
            for i, row in enumerate(group):
                require(isinstance(row, dict) and type(row.get('sample_id')) is int
                        and type(row.get('frame')) is int, 'raw row/frame/sample ID types')
                require((row.get('mode'), row.get('box'), row.get('sample_id'), row.get('frame'), row.get('temperature'))
                        == (mode, box, i, 32 + 4 * i, 'cold' if i < 10 else 'warm'), 'sample identity/order/temperature')
                jpeg_sha = row.get('jpeg_sha256')
                jpeg_size = row.get('jpeg_size_bytes')
                require(isinstance(jpeg_sha, str) and re.fullmatch(r'[0-9a-f]{64}', jpeg_sha),
                        'raw decision JPEG hash')
                require(type(jpeg_size) is int and jpeg_size > 0, 'raw decision JPEG byte count')
                identity = (jpeg_sha, jpeg_size)
                if mode == MODES[0]:
                    require(jpeg_sha not in unique_inputs, 'decision JPEG reused across samples/image families')
                    unique_inputs.add(jpeg_sha)
                    input_identities[(box, i)] = identity
                else:
                    require(input_identities.get((box, i)) == identity, 'paired modes use different decision JPEGs')
                branches = row.get('branches')
                require(isinstance(branches, dict) and list(branches) == list(BRANCHES), 'paired branches missing/reordered')
                for label in BRANCHES:
                    value = branches[label]
                    require(isinstance(value, dict), 'raw branch object')
                    stages, times = value.get('stage_ns'), value.get('stage_boundaries_ns')
                    require(isinstance(stages, dict) and list(stages) == list(STAGES), 'stage coverage/order')
                    require(all(type(x) is int and x >= 0 for x in stages.values()), 'stage ns type/range')
                    require(isinstance(times, list) and len(times) == 6 and
                            all(type(x) is int and x > 0 for x in times), 'clock boundaries')
                    require(all(times[j + 1] - times[j] == stages[s] for j, s in enumerate(STAGES)),
                            'stage boundary arithmetic')
                    total = value.get('total_ns')
                    require(type(total) is int and total > 0 and total == sum(stages.values())
                            == times[-1] - times[0], 'full-boundary arithmetic')
                    require(type(value.get('eyes_r4_ns')) is int and
                            value['eyes_r4_ns'] == stages['evidence_ui'] + stages['state_and_cycles'],
                            'Eyes boundary arithmetic')
                    require(value.get('scene_constructed') is (mode == 'opening_scene'), 'Scene mode mismatch')
                    decode_ns, menu_ns = value.get('decode_rgb_ns'), value.get('menu_scene_ns')
                    require(type(decode_ns) is int and decode_ns >= 0 and
                            type(menu_ns) is int and menu_ns >= 0 and
                            decode_ns + menu_ns == stages['scene'], 'shared RGB decode/Scene sub-boundary arithmetic')
            result = profiles[mode][box] = {}
            for label in BRANCHES:
                result[label] = {}
                for temperature in ('cold', 'warm'):
                    samples = [r['branches'][label] for r in group if r['temperature'] == temperature]
                    result[label][temperature] = dict(
                        full=statistics([v['total_ns'] for v in samples]),
                        eyes_r4=statistics([v['eyes_r4_ns'] for v in samples]),
                        stages={s: statistics([v['stage_ns'][s] for v in samples]) for s in STAGES})
                warm = result[label]['warm']
                maximum = max(r['branches'][label]['total_ns'] for r in group) / 1e6
                values = (
                    ('eyes_r4', warm['eyes_r4']['p95_ms'], BUDGETS['eyes_r4_p95_ms_lt']),
                    ('full', warm['full']['p95_ms'], BUDGETS[f'full_{mode}_{box}_p95_ms_lt']),
                    ('per_sample_total_max', maximum, BUDGETS['per_sample_total_ms_lt']),
                )
                checks.extend(dict(mode=mode, box=box, branch=label, metric=metric,
                                   value_ms=value, strict_limit_ms=limit, passed=value < limit)
                              for metric, value, limit in values)
                result[label]['historical_full_under_2ms'] = warm['full']['p95_ms'] < 2.0
    return dict(schema=SCHEMA, candidate_sha256=reg['candidate_sha256'],
                decision='PASS_SCOPED' if all(c['passed'] for c in checks) else 'FAIL_SCOPED',
                release_evidence_eligible=False, sample_count=len(rows), paired_branch_timings=2 * len(rows),
                unique_decision_jpegs=len(unique_inputs), dynamic_inputs=True,
                profiles=profiles, checks=checks,
                formal_gate_decision='UNVERIFIED: synthetic CPU timing does not close official SDK or production/B evidence',
                quantile_note='p95 is an order statistic of per-sample sums, never a sum of stage p95 values; isolated 2.01 ms samples can be below the 95th percentile.',
                poison_note='Any single total >=200 ms fails the decision budget, including 999 ms poisoning.')


def validate_files(directory, candidate=None):
    root = Path(directory)
    reg_bytes, raw_bytes = (root / 'registration.json').read_bytes(), (root / 'raw_samples.json').read_bytes()
    reg = json.loads(reg_bytes)
    entry = Path(candidate) if candidate else root / 'entry-under-test.ipynb'
    here = Path(__file__).resolve().parent
    paths = {'candidate_sha256': entry, 'gate_sha256': Path(__file__),
             'benchmark_sha256': here / 'benchmark_r21.py',
             'fixture_helper_sha256': here / 'benchmark_full_perception.py',
             'loader_sha256': here / 'tests/runtime_loader.py'}
    for key, path in paths.items():
        require(sha(path.read_bytes()) == reg.get(key), key + ' bytes drift')
    benchmark_source = (here / 'benchmark_r21.py').read_text()
    function = next(n for n in ast.parse(benchmark_source).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'generated_raw')
    generator_source = ''.join(benchmark_source.splitlines(keepends=True)[function.lineno - 1:function.end_lineno])
    require(sha(generator_source.encode()) == reg.get('dynamic_generator_sha256'), 'dynamic generator source drift')
    result = evaluate(reg, json.loads(raw_bytes))
    result.update(registration_sha256=sha(reg_bytes), raw_samples_sha256=sha(raw_bytes))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = validate_files(args.directory, args.candidate)
    body = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(body)
    print(body)
    raise SystemExit(result['decision'] != 'PASS_SCOPED')
