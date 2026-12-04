"""Deterministic randomized source-entry contracts, with checks active under -O.

Only synthetic observations and the declared SDK surface are used. The timing
fixtures validate validators and are never reported as measured latency.
"""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import traceback
import types

import numpy as np
from PIL import Image

from runtime_loader import Action, Observation, TOOLS, cleanup, load_notebook, new_agent

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import performance_gate as old_gate
import r21_performance_gate as new_gate

SEED = 21022026
TRIALS = 240


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(value).hexdigest()


def command(rng, *, finite=True):
    key = rng.choice(('ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Space', 'a', 'd'))
    x, y, x2, y2 = [rng.randrange(40, 960) for _ in range(4)]
    kind = rng.choice(('tap', 'click', 'clicks', 'drag', 'hold', 'wait'))
    if not finite:
        return 'hold ' + key
    return {'tap': f'tap {key} {rng.randrange(1, 4)}', 'click': f'click {x} {y}',
            'clicks': f'clicks {x} {y} {rng.randrange(1, 5)}',
            'drag': f'drag {x} {y} {x2} {y2}',
            'hold': f'hold {key} {rng.randrange(1, 10) * 50}',
            'wait': f'wait {rng.randrange(1, 6) * 50}'}[kind]


def schedule(action, start, fps=20):
    """Declared synthetic SDK: ceil positive ms to frames; terminal release is not a commitment."""
    result, at = [], start
    if action.tool == 'sequence':
        for s in action.arguments['steps']:
            ms = s.get('duration_ms', 0)
            if ms <= 0:
                continue
            length = max(1, (int(ms) * fps + 999) // 1000)
            result.append(dict(start_frame=at, end_frame=at + length,
                               keys=s.get('keys', []), buttons=s.get('buttons', []),
                               x=s.get('x'), y=s.get('y')))
            at += length
    else:
        length = 8 if action.tool == 'drag' else 2
        args = action.arguments
        result.append(dict(start_frame=at, end_frame=at + length,
                           keys=[args['key']] if action.tool == 'press_key' else [],
                           buttons=['left'] if action.tool in ('click', 'drag') else [],
                           x=args.get('x', args.get('x2')), y=args.get('y', args.get('y2'))))
        at += length
    return result, at


def rtc_fixture(ns, text, rng, *, sent=400):
    info = dict(fps=20, grid_frames=4, width=112, height=80)
    host = types.SimpleNamespace(epoch=rng.randrange(1000), seq=rng.randrange(1000))
    agent = types.SimpleNamespace(box=None, _be_host=host,
                                 _rtc_obs=Observation(sent, b'', info, sent / 20), _rtc_program=None)
    compiler = ns['Compiler'](112, 80, ns['ToolTable'](TOOLS), None)
    action = compiler.compile(ns['parse_program'](text), True)
    ns['_rtc_record_action'](agent, action, compiler)
    received = sent + rng.randrange(1, 8)
    start = (received // 4 + 1) * 4
    program, end = schedule(action, start)
    receipt = dict(tool=action.tool, ok=True, received_frame=received, frame=start,
                   host_seq=host.seq + 1, arguments=copy.deepcopy(action.arguments))
    host.seq += 1
    return agent, info, compiler, action, program, end, receipt


def rtc_obs(info, frame, program, end, receipt=None):
    return Observation(frame, b'', info, frame / 20,
                       receipt or dict(tool='skip', ok=True, received_frame=frame - 1, frame=frame),
                       max(0, end - frame) / info['fps'], tuple(program))


def finite_and_open(ns, trials):
    rng = random.Random(SEED + 1)
    cases, checks, early_replacements = [], 0, 0
    for i in range(trials):
        commands = [command(rng) for _ in range(rng.randrange(1, 9))]
        if i % 2:
            commands.append(command(rng, finite=False))
        text = '; '.join(commands)
        a, info, c, action, program, end, receipt = rtc_fixture(ns, text, rng, sent=400 + 4 * i)
        start = receipt['frame']
        finite_end = program[-1]['start_frame'] if c.open_tail_ms else end
        states = []
        for frame in range(start, end + 4, 4):
            obs = rtc_obs(info, frame, program, end, receipt if frame == start else None)
            left = ns['committed_left_s'](a, obs)
            replace = ns['is_open_tail_replaceable'](a, obs)
            required = max(0, finite_end - frame) / info['fps']
            require(left + 1e-12 >= min(obs.program_left_s, required),
                    f'finite prefix truncated in trial {i} frame {frame}: {text}')
            require(not replace or (c.open_tail_ms > 0 and frame >= finite_end),
                    f'open replacement lacks its tail boundary in trial {i}')
            if c.open_tail_ms and frame < end:
                require(abs(left - required) < 1e-12, f'valid owned tail not recognized: {i} {frame}')
                require(replace is (frame >= finite_end), 'open-tail replacement grid mismatch')
            early_replacements += int(replace and frame < finite_end)
            states.append([frame, left, replace]); checks += 1
        cases.append(dict(trial=i, command=text, tool=action.tool, finite_end=finite_end,
                          end=end, emitted_finite_ms=c.committed_ms, open_tail_ms=c.open_tail_ms,
                          trace_sha256=digest(states)))
    return dict(seed=SEED + 1, randomized_sequences=trials, decision_grids_checked=checks,
                finite_prefix_early_replacements=early_replacements, cases=cases,
                scope='Real Compiler/ownership functions; declared ceil-to-frame SDK, no official SDK claim.')


def receipt_mutations(ns, trials):
    rng = random.Random(SEED + 2)
    variants = ('valid', 'tail_clip', 'prefix_clip', 'overlap_one_frame', 'gap_one_frame',
                'merge', 'refused', 'received_offset', 'payload_mismatch', 'sequence_mismatch',
                'crop_jump', 'epoch_jump', 'state_mismatch', 'reordered', 'missing_program',
                'zero_length', 'bool_frame', 'notice', 'post_bind_boundary_shift')
    results, total = [], 0
    for i in range(trials):
        finite_ms = rng.randrange(1, 13) * 50
        first_key = rng.choice(('ArrowRight', 'ArrowLeft', 'ArrowUp', 'ArrowDown'))
        tail_key = rng.choice(('ArrowRight', 'ArrowLeft', 'ArrowUp', 'ArrowDown'))
        text = f'hold {first_key} {finite_ms}; hold {tail_key}'
        trace = []
        for variant in variants:
            a, info, c, action, p, end, receipt = rtc_fixture(ns, text, rng)
            start = receipt['frame']
            valid = variant in ('valid', 'tail_clip')
            if variant == 'tail_clip':
                p[-1]['end_frame'] = end = p[-1]['start_frame'] + rng.randrange(1, 33)
            elif variant == 'prefix_clip':
                p[0]['end_frame'] -= 1; p[1]['start_frame'] -= 1; p[1]['end_frame'] -= 1; end -= 1
            elif variant == 'overlap_one_frame':
                p[1]['start_frame'] -= 1; p[1]['end_frame'] -= 1; end -= 1
            elif variant == 'gap_one_frame':
                p[1]['start_frame'] += 1; p[1]['end_frame'] += 1; end += 1
            elif variant == 'merge':
                p = [dict(p[-1], start_frame=start)]
            elif variant == 'refused':
                receipt['ok'] = False
            elif variant == 'received_offset':
                receipt['received_frame'] = start
            elif variant == 'payload_mismatch':
                receipt['arguments']['steps'][0]['keys'] = ['Escape']
            elif variant == 'sequence_mismatch':
                receipt['host_seq'] += 1
            elif variant == 'crop_jump':
                a.box = (1, 0, 112, 80)
            elif variant == 'epoch_jump':
                a._be_host.epoch += 1
            elif variant == 'state_mismatch':
                p[-1]['keys'] = ['Escape']
            elif variant == 'reordered':
                p.reverse()
            elif variant == 'missing_program':
                p = []
            elif variant == 'zero_length':
                p[0]['end_frame'] = p[0]['start_frame']
            elif variant == 'bool_frame':
                p[0]['start_frame'] = True
            elif variant == 'notice':
                receipt['notice'] = 'synthetic SDK clipped state'
            elif variant == 'post_bind_boundary_shift':
                first = rtc_obs(info, start, p, end, receipt)
                ns['committed_left_s'](a, first)
                p[-1]['start_frame'] += 1; p[0]['end_frame'] += 1
                p[-1]['end_frame'] += 1; end += 1
                receipt = dict(tool='skip', ok=True, received_frame=start + 3, frame=start + 4)
                start += 4
            obs = rtc_obs(info, start, p, end, receipt)
            left = ns['committed_left_s'](a, obs)
            if valid:
                wanted = (p[-1]['start_frame'] - start) / 20
                require(abs(left - wanted) < 1e-12, f'valid {variant} did not bind {i}')
            else:
                require(left == obs.program_left_s and not ns['is_open_tail_replaceable'](a, obs),
                        f'ambiguous {variant} relinquished finite input in trial {i}: {left} < {obs.program_left_s}')
            trace.append([variant, left, valid]); total += 1
        results.append(dict(trial=i, command=text, variants=len(trace), trace_sha256=digest(trace)))
    # Exact historical counterexample: a 1-frame overlap crosses the next 200ms boundary.
    a, info, c, action, p, end, receipt = rtc_fixture(ns, 'hold ArrowRight 250; hold ArrowLeft', random.Random(4))
    start = receipt['frame']; p[1]['start_frame'] = start + 4; p[1]['end_frame'] = end = start + 36
    ns['committed_left_s'](a, rtc_obs(info, start, p, end, receipt))
    obs = rtc_obs(info, start + 4, p, end)
    require(ns['committed_left_s'](a, obs) == obs.program_left_s,
            'one finite frame was lost at the next decision grid')
    return dict(seed=SEED + 2, randomized_sequences=trials, mutated_receipts=total,
                variants=list(variants), cases=results,
                one_frame_overlap_counterexample=dict(finite_end=start + 5, premature_tail=start + 4,
                    checked_frame=start + 4, finite_frames_remaining=1, replacement_allowed=False))


def discrete_delivery(ns, trials):
    rng = random.Random(SEED + 3)
    counts, cases = dict(discrete=0, finite_holds=0, open_sent=0, open_deduplicated=0), []
    for i in range(trials):
        agent, info = new_agent(ns, command='', start=20)
        q = agent.gemma
        previous = None
        stream = []
        for step in range(28):
            if previous and rng.random() < .48:
                text = previous
            else:
                text = command(rng) if rng.random() < .7 else command(rng, finite=False)
            previous = text
            elapsed = 20 + step * .2
            q._rtc_obs = Observation(400 + step * 4, b'', info, elapsed)
            q.ctl_vnow = np.full((16, 20, 3), 30 + 50 * (step % 2), dtype=np.int16)
            q.ctl.fn = lambda s, text=text: text
            ops = ns['parse_program'](text)
            normalized = ns['fmt_program'](ops)
            opened = len(ops) == 1 and ops[0]['op'] == 'hold' and ops[0].get('ms') is None
            suppressed = opened and normalized == q.ctl.last and elapsed - q.ctl.last_t < ns['CTL_RESEND_S']
            got = q._ctl_step(Image.new('RGB', (20, 16)), elapsed, 0, '', 112, 80, 'synthetic')
            require(got is not None, f'controller unexpectedly stopped in stream {i}')
            action = got[0]
            require((action.tool == 'skip') is bool(suppressed),
                    f'discrete or open hold throttling mismatch: stream {i} {text} {action.tool}')
            if opened:
                counts['open_deduplicated' if suppressed else 'open_sent'] += 1
            elif ops[0]['op'] == 'hold':
                counts['finite_holds'] += 1
            else:
                counts['discrete'] += 1
            stream.append([text, action.tool])
        cases.append(dict(trial=i, calls=28, trace_sha256=digest(stream)))
    require(counts['open_deduplicated'] > 0 and counts['discrete'] > trials, 'generator did not exercise both gates')
    return dict(seed=SEED + 3, randomized_sequences=trials, controller_calls=trials * 28,
                counts=counts, cases=cases,
                scope='Real Controller.call/_ctl_step/_send at eligible dispatch instants; finite protection tested independently.')


def ast_safety(ns, trials):
    rng = random.Random(SEED + 4)
    rejected, legal, traces = {}, 0, []
    state = types.SimpleNamespace(mem={}, t=2.0, n=3, last='', ui_buttons=((100, 200),), unblocked_dirs=())
    for i in range(trials):
        n = rng.randrange(100000, 10000000000)
        private = rng.choice(('_cur', '_tracker', '__class__', '__dict__', '__getattribute__'))
        alias = rng.choice(('abs', 'str', 'int', 'max', 'repr', 'len'))
        key = 'value' + str(rng.randrange(1000000))
        fmt = ('prefix' + str(rng.randrange(1000000)) + '{0.' + private + '}')
        mapped_fmt = '{' + key + '.' + private + '}'
        attacks = {
            'private_attribute': f'def control(s):\n    return str(s.{private})',
            'format_direct': f'def control(s):\n    return {fmt!r}.format(s)',
            'format_map_direct': f'def control(s):\n    return {mapped_fmt!r}.format_map({{{key!r}:s}})',
            'format_alias_builtin': f'def control(s):\n    {alias} = {fmt!r}.format\n    return {alias}(s)',
            'format_higher_order': f'def control(s):\n    return list(map({fmt!r}.format, [s]))',
            'format_map_higher_order': f'def control(s):\n    return list(map({mapped_fmt!r}.format_map, [{{{key!r}:s}}]))',
            'indirect_subscript': f'def control(s):\n    return s.mem[{key!r}]()',
            'indirect_lambda': f'def control(s):\n    return (lambda: {key!r})()',
            'indirect_alias': f'def control(s):\n    f=s.pixel\n    return str(f({n % 999},0))',
            'protected_comprehension': f'def control(s):\n    return [{alias}(s) for {alias} in [{fmt!r}.format]]',
            'protected_argument': f'def control(s, {alias}=lambda: {key!r}):\n    return {alias}()',
            'TryStar': "def control(s):\n    try:\n        int('bad')\n    except* Exception:\n        s.mem.clear()\n    return ''",
            'power_operator': f'def control(s):\n    return str(2 ** {n})',
            'power_builtin': f'def control(s):\n    return str(pow(2, {n}))',
            'power_alias': f'def control(s):\n    {alias}=math.pow\n    return str({alias}(2, {n}))',
            'power_higher_order': f'def control(s):\n    return str(list(map(math.pow, [2], [{n}])))',
            'namespace_alias': f'def control(s):\n    m=math\n    return str(list(map(m.factorial, [{n}])))',
            'kwonly_annotation': "def control(s, *, x: print('annotation')=0):\n    return ''",
            'posonly_annotation': "def control(s: print('annotation'), /):\n    return ''",
            'vararg_annotation': "def control(s, *args: print('annotation')):\n    return ''",
            'kwarg_annotation': "def control(s, **kwargs: print('annotation')):\n    return ''",
        }
        for name, source in attacks.items():
            ast.parse(source)  # syntax errors cannot masquerade as a sandbox rejection
            fn, why = ns['ctl_compile'](source)
            require(fn is None and bool(why), f'AST accepted {name} trial {i}: {source}')
            rejected[name] = rejected.get(name, 0) + 1
        x, y = rng.randrange(100, 900), rng.randrange(100, 900)
        k1, k2 = rng.sample(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'], 2)
        safe = [
            f"def control(s):\n    keys=['{k1}','{k2}']\n    return 'hold ' + '+'.join(keys)",
            f"def control(s):\n    x,y={x},{y}\n    return f'click {{x}} {{y}}'",
            f"def control(s):\n    v=math.sqrt({x}) + abs(-{y})\n    return 'tap {k1}' if math.isfinite(v) else ''",
            f"def control(s):\n    keys=set(['{k1}'])\n    keys.add('{k2}')\n    keys.discard('Space')\n    return 'hold ' + '+'.join(sorted(keys))",
            f"def control(s):\n    d={{'x':{x}}}\n    d.update({{'y':{y}}})\n    return 'click %d %d' % (d.get('x'), d.get('y'))",
            f"def helper(v):\n    return min(999,max(0,int(v)))\ndef control(s):\n    return f'click {{helper({x})}} {{helper({y})}}'",
            f"def control(s):\n    s.mem.setdefault('v', []).append({x})\n    s.mem['v']=s.mem['v'][-4:]\n    return 'tap {k1}'",
            f"def control(s):\n    words='  {k1}  '.strip().lower().upper().split()\n    return 'tap {k2}' if words[0].startswith('ARROW') else ''",
            f"def control(s):\n    values=[i+{x} for i in range({rng.randrange(1, 12)})]\n    return f'click {{sum(values)%999}} {y}'",
            f"def control(s):\n    values=list(map(abs,[-{x},-{y}]))\n    return 'click %d %d' % tuple(values)",
            f"def control(s):\n    pairs=list(zip([1,2],[3,4]))\n    return 'tap {k1}' if all(a < b for a,b in pairs) else ''",
            f"def control(s):\n    a,b=divmod({x},7)\n    return f'click {{a}} {{b}}'",
        ]
        for source in safe:
            fn, why = ns['ctl_compile'](source)
            require(fn is not None, f'AST rejected legal trial {i}: {why}: {source}')
            out = ns['_limited'](fn, (state,))
            require(isinstance(out, str), 'legal controller did not return a command string')
            legal += 1
        traces.append(digest({'attacks': attacks, 'safe': safe}))
    return dict(seed=SEED + 4, randomized_sequences=trials, rejected_by_family=rejected,
                malicious_programs=sum(rejected.values()), legal_programs=legal,
                generator_trace_sha256=digest(traces), all_legal_programs_executed=True,
                scope='Static controller subset; not a claim of operating-system resource isolation.')


def timing_fixture(gate):
    reg = dict(schema=gate.SCHEMA, modes=list(gate.MODES), boxes=list(gate.BOXES),
               branch_order=list(gate.BRANCHES), sample_ids=list(range(270)),
               temperature_order=['cold'] * 10 + ['warm'] * 260,
               iterations_per_case=270, cold_per_case=10, warm_per_case=260,
               p95_definition='sorted[int(0.95*n)-1]', budgets=copy.deepcopy(gate.BUDGETS),
               release_evidence_eligible=False, protocol_stub=True,
               dynamic_inputs=True, dynamic_seed=new_gate.DYNAMIC_SEED,
               input_schedule=new_gate.DYNAMIC_INPUT_SCHEDULE, history_schedule=new_gate.HISTORY_SCHEDULE,
               jpeg_quality=85, input_generation_timed=False,
               images={box: dict(size=[1920, 1080] if box == 'worst' else [320, 240],
                                 rgb_sha256=digest(['fixture-rgb', box]),
                                 jpeg_sha256=digest(['fixture-jpeg', box])) for box in gate.BOXES})
    for key in new_gate.HASH_FIELDS:
        reg[key] = 'a' * 64
    rows = []
    for mode in gate.MODES:
        for box in gate.BOXES:
            for i in range(270):
                row = dict(mode=mode, box=box, sample_id=i, frame=32 + 4 * i,
                           temperature='cold' if i < 10 else 'warm', branches={},
                           jpeg_sha256=digest(['simulated-decision-jpeg', box, i]), jpeg_size_bytes=1000 + i)
                for branch in gate.BRANCHES:
                    row['branches'][branch] = dict(stage_ns=dict.fromkeys(gate.STAGES, 100000),
                        stage_boundaries_ns=[1 + j * 100000 for j in range(6)], total_ns=500000,
                        eyes_r4_ns=200000, scene_constructed=mode == 'opening_scene',
                        decode_rgb_ns=50000, menu_scene_ns=50000)
                rows.append(row)
    return reg, rows


def set_stage(row, branch, stage, value):
    sample = row['branches'][branch]
    sample['stage_ns'][stage] = value
    times = [1]
    for key in new_gate.STAGES:
        times.append(times[-1] + sample['stage_ns'][key])
    sample['stage_boundaries_ns'] = times
    sample['total_ns'] = times[-1] - times[0]
    sample['eyes_r4_ns'] = sample['stage_ns']['evidence_ui'] + sample['stage_ns']['state_and_cycles']


def timing_properties(trials):
    rng = random.Random(SEED + 5)
    records, rejected_p95, rejected_single_poison = [], 0, 0
    for gate in (old_gate, new_gate):
        reg, rows = timing_fixture(gate)
        require(gate.evaluate(reg, rows)['decision'] == 'PASS_SCOPED', 'valid timing fixture rejected')
        for i in range(trials):
            base = rng.randrange(4) * 270
            branch = rng.choice(gate.BRANCHES)
            count = rng.randrange(15, 261)  # >=15 of 260 necessarily crosses sorted[246].
            chosen = rng.sample(range(base + 10, base + 270), count)
            eyes_ns = [2010000, 999000000, 1500000 if gate is new_gate else 2000000][i % 3]
            if i % 4 == 3:
                eyes_ns += rng.randrange(1, 10000000)
            for at in chosen:
                set_stage(rows[at], branch, 'state_and_cycles', eyes_ns - 100000)
            result = gate.evaluate(reg, rows)
            require(result['decision'] == 'FAIL_SCOPED', f'{gate.SCHEMA}: poisoned p95 passed trial {i}')
            rejected_p95 += 1
            records.append([gate.SCHEMA, i, base // 270, branch, count, eyes_ns])
            for at in chosen:
                set_stage(rows[at], branch, 'state_and_cycles', 100000)
    reg, rows = timing_fixture(new_gate)
    for i in range(trials):
        at, branch = rng.randrange(1080), rng.choice(new_gate.BRANCHES)
        set_stage(rows[at], branch, 'state_and_cycles', 999000000)
        result = new_gate.evaluate(reg, rows)
        require(result['decision'] == 'FAIL_SCOPED', f'single 999ms poison passed trial {i}')
        require(any(c['metric'] == 'per_sample_total_max' and not c['passed'] for c in result['checks']),
                'single poison did not fail the independent 200ms decision budget')
        rejected_single_poison += 1
        set_stage(rows[at], branch, 'state_and_cycles', 100000)
    # A single 2.01ms row is not p95 failure: explicitly preserve the correct
    # quantifier instead of claiming that a percentile is a maximum.
    set_stage(rows[10], new_gate.BRANCHES[0], 'state_and_cycles', 1910000)
    require(new_gate.evaluate(reg, rows)['decision'] == 'PASS_SCOPED',
            'isolated 2.01ms diagnostic must not be misrepresented as a p95 exceedance')
    malformed = {}
    kinds = ('missing_row', 'duplicate_row', 'frame_offset', 'bool_sample', 'temperature',
             'missing_branch', 'branch_order', 'missing_stage', 'bad_ns', 'boundary_sum',
             'total_sum', 'eyes_sum', 'scene_flag', 'schema', 'budget', 'hash', 'quantile', 'scope')
    for i in range(trials):
        reg, rows = timing_fixture(new_gate)
        kind, at, branch = kinds[i % len(kinds)], rng.randrange(1080), rng.choice(new_gate.BRANCHES)
        row, sample = rows[at], rows[at]['branches'][branch]
        if kind == 'missing_row': rows.pop(at)
        elif kind == 'duplicate_row': rows[at] = copy.deepcopy(rows[(at + 1) % 1080])
        elif kind == 'frame_offset': row['frame'] += rng.randrange(1, 5)
        elif kind == 'bool_sample': row['sample_id'] = bool(i % 2)
        elif kind == 'temperature': row['temperature'] = 'warm' if row['temperature'] == 'cold' else 'cold'
        elif kind == 'missing_branch': row['branches'].pop(branch)
        elif kind == 'branch_order': row['branches'] = dict(reversed(list(row['branches'].items())))
        elif kind == 'missing_stage': sample['stage_ns'].pop(rng.choice(new_gate.STAGES))
        elif kind == 'bad_ns': sample['stage_ns'][rng.choice(new_gate.STAGES)] = rng.choice((True, -1, 1.5, float('nan'), float('inf')))
        elif kind == 'boundary_sum': sample['stage_boundaries_ns'][rng.randrange(1, 5)] += 1
        elif kind == 'total_sum': sample['total_ns'] += 1
        elif kind == 'eyes_sum': sample['eyes_r4_ns'] += 1
        elif kind == 'scene_flag': sample['scene_constructed'] = not sample['scene_constructed']
        elif kind == 'schema': reg['schema'] = 'wrong-' + reg['schema']
        elif kind == 'budget': reg['budgets']['eyes_r4_p95_ms_lt'] += rng.random() + 1
        elif kind == 'hash': reg[rng.choice(new_gate.HASH_FIELDS)] = 'unverified'
        elif kind == 'quantile': reg['p95_definition'] = 'median'
        elif kind == 'scope': reg['release_evidence_eligible'] = True
        try:
            new_gate.evaluate(reg, rows)
        except ValueError:
            malformed[kind] = malformed.get(kind, 0) + 1
        else:
            raise AssertionError(f'malformed timing evidence passed: {kind} trial {i}')
    dynamic_malformed = {}
    dynamic_kinds = ('dynamic_disabled', 'dynamic_seed', 'input_schedule', 'history_schedule',
                     'jpeg_quality', 'generation_timed', 'worst_not_1080', 'duplicate_jpeg',
                     'mode_jpeg_mismatch', 'invalid_jpeg_hash', 'missing_jpeg_hash', 'jpeg_byte_count',
                     'mode_jpeg_size_mismatch', 'decode_boundary_sum', 'decode_boundary_type')
    for i in range(trials):
        reg, rows = timing_fixture(new_gate)
        kind, at, branch = dynamic_kinds[i % len(dynamic_kinds)], rng.randrange(1080), rng.choice(new_gate.BRANCHES)
        if kind == 'dynamic_disabled': reg['dynamic_inputs'] = False
        elif kind == 'dynamic_seed': reg['dynamic_seed'] += rng.randrange(1, 100000)
        elif kind == 'input_schedule': reg['input_schedule'] = 'static shared JPEG'
        elif kind == 'history_schedule': reg['history_schedule'] = 'different unmeasured endpoints'
        elif kind == 'jpeg_quality': reg['jpeg_quality'] = rng.choice((True, 84, 86, 100))
        elif kind == 'generation_timed': reg['input_generation_timed'] = True
        elif kind == 'worst_not_1080': reg['images']['worst']['size'] = [1280, 720]
        elif kind == 'duplicate_jpeg':
            duplicate = rng.randrange(540)
            rows[duplicate]['jpeg_sha256'] = rows[(duplicate + 1) % 540]['jpeg_sha256']
        elif kind == 'mode_jpeg_mismatch': rows[540 + rng.randrange(540)]['jpeg_sha256'] = digest(['wrong-mode', i])
        elif kind == 'invalid_jpeg_hash': rows[at]['jpeg_sha256'] = 'unverified-jpeg'
        elif kind == 'missing_jpeg_hash': rows[at].pop('jpeg_sha256')
        elif kind == 'jpeg_byte_count': rows[at]['jpeg_size_bytes'] = rng.choice((True, 0, -1, 1000.0))
        elif kind == 'mode_jpeg_size_mismatch': rows[540 + rng.randrange(540)]['jpeg_size_bytes'] += 1
        elif kind == 'decode_boundary_sum': rows[at]['branches'][branch]['decode_rgb_ns'] += 1
        elif kind == 'decode_boundary_type': rows[at]['branches'][branch]['menu_scene_ns'] = True
        try:
            new_gate.evaluate(reg, rows)
        except ValueError:
            dynamic_malformed[kind] = dynamic_malformed.get(kind, 0) + 1
        else:
            raise AssertionError(f'malformed dynamic timing evidence passed: {kind} trial {i}')
    return dict(seed=SEED + 5, randomized_sequences=trials,
                p95_contamination_cases=rejected_p95, single_999ms_poison_cases=rejected_single_poison,
                malformed_evidence_cases=sum(malformed.values()), malformed_rejected_by_family=malformed,
                malformed_dynamic_cases=sum(dynamic_malformed.values()),
                dynamic_rejected_by_family=dynamic_malformed, unique_input_hashes_per_fixture=540,
                old_and_new_gates_both_executed=True, strict_equal_boundary_rejected=True,
                p95_contamination_minimum=15, warm_denominator=260, sorted_p95_index=246,
                generator_trace_sha256=digest(records), isolated_2_01ms_below_p95_is_valid=True,
                scope='Validator property evidence only. These are injected values, not measured runtime.')


def run(candidate, output, *, trials=TRIALS, apply_contracts=False):
    require(trials >= 200, 'each randomized property family requires at least 200 sequences')
    candidate, output = Path(candidate).resolve(), Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    original_sha = digest(candidate.read_bytes())
    with tempfile.TemporaryDirectory(prefix='r21-contracts-') as directory:
        tested = candidate
        if apply_contracts:
            spec = importlib.util.spec_from_file_location('r21_contracts', HERE / 'patches/r21_contracts.py')
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            notebook = module.apply(json.loads(candidate.read_bytes()))
            tested = Path(directory) / 'entry.ipynb'
            tested.write_text(json.dumps(notebook, ensure_ascii=False))
        rows = []
        for name, fn in (('finite_prefix_and_open_tail', finite_and_open),
                         ('SDK_receipt_mutations', receipt_mutations),
                         ('discrete_delivery', discrete_delivery), ('AST_sandbox', ast_safety),
                         ('timing_validators', None)):
            ns = None
            try:
                if fn is None:
                    details = timing_properties(trials)
                else:
                    ns = load_notebook(tested, eyes=False)
                    details = fn(ns, trials)
                row = dict(name=name, status='PASS', details=details)
            except Exception as exc:
                row = dict(name=name, status='FAIL', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
            finally:
                if ns is not None:
                    cleanup(ns)
            rows.append(row); print(name, row['status'], row.get('error', ''), flush=True)
        result = dict(candidate_sha256=digest(tested.read_bytes()), source_candidate_sha256=original_sha,
                      contract_overlay_applied=apply_contracts, test_sha256=digest(Path(__file__).read_bytes()),
                      patch_sha256=digest((HERE / 'patches/r21_contracts.py').read_bytes()),
                      new_gate_sha256=digest((HERE / 'r21_performance_gate.py').read_bytes()),
                      executed_at_utc=datetime.now(timezone.utc).isoformat(), optimization=sys.flags.optimize,
                      fixed_seed=SEED, trials_per_family=trials, official_SDK_verified=False,
                      scope='CPU synthetic source-entry randomized contracts; no model/GPU/competition assets.',
                      tests=rows, passed=sum(r['status'] == 'PASS' for r in rows),
                      failed=sum(r['status'] == 'FAIL' for r in rows))
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--trials', type=int, default=TRIALS)
    parser.add_argument('--apply-contracts', action='store_true')
    args = parser.parse_args()
    result = run(args.candidate, args.output, trials=args.trials, apply_contracts=args.apply_contracts)
    raise SystemExit(bool(result['failed']))
