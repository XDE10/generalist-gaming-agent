"""R21 receipt ownership and controller AST contracts; deterministic transforms.

This applies directly to definitions. It adds no runtime wrapper or monkeypatch.
"""
from __future__ import annotations

import ast


CALL_CHECK = '''def _ctl_call_error(tree):
    helpers = {n.name for n in tree.body if isinstance(n, _ast.FunctionDef)}
    callable_names = set(_SAFE_BUILTINS) | _CTL_MATH_CALLS | helpers
    protected = callable_names | {'math', 'random'}
    fields = {'mem', 't', 'n', 'last', 'W', 'H', 'seen', 'shift', 'ui_buttons',
              'unblocked_dirs', 'x', 'y', 'w', 'h', 'x0', 'y0', 'x1', 'y1',
              'r', 'g', 'b', 'rgb', 'static'}
    value_attributes = fields | _CTL_CONTAINER_CALLS | _CTL_STATE_CALLS
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.Try, _ast.TryStar, _ast.Raise)):
            return 'exception handlers and raises are not in the controller subset'
        if isinstance(node, _ast.FunctionDef):
            if node.decorator_list or node.returns is not None:
                return 'decorators and annotations are not in the controller subset'
            if node.name in set(_SAFE_BUILTINS) | _CTL_MATH_CALLS | {'math', 'random'}:
                return 'protected call targets cannot be rebound'
        if isinstance(node, _ast.arg):
            if node.annotation is not None:
                return 'decorators and annotations are not in the controller subset'
            if node.arg in protected:
                return 'protected call targets cannot be rebound'
        if isinstance(node, _ast.AnnAssign):
            return 'annotations are not in the controller subset'
        if isinstance(node, _ast.Name) and isinstance(node.ctx, (_ast.Store, _ast.Del)) and node.id in protected:
            return 'protected call targets cannot be rebound'
        if isinstance(node, _ast.Attribute):
            if isinstance(node.ctx, (_ast.Store, _ast.Del)):
                return 'controller attributes are read-only; write s.mem entries instead'
            # Check attributes in every context, including function values passed
            # to map/filter or assigned to an otherwise allowlisted call name.
            if isinstance(node.value, _ast.Name) and node.value.id == 'math':
                ok = node.attr in _CTL_MATH_CALLS | {'pi', 'e', 'tau', 'inf', 'nan'}
            elif isinstance(node.value, _ast.Name) and node.value.id == 'random':
                ok = node.attr in _CTL_RANDOM_CALLS
            else:
                ok = node.attr in value_attributes
            if not ok:
                return 'attribute value is not allowed'
        if isinstance(node, _ast.BinOp) and isinstance(node.op, _ast.Pow):
            return 'unbounded exponentiation is not in the controller subset'
        if not isinstance(node, _ast.Call):
            continue
        f = node.func
        if isinstance(f, _ast.Name):
            if f.id not in callable_names:
                return 'call target is not allowed'
        elif isinstance(f, _ast.Attribute):
            if isinstance(f.value, _ast.Name) and f.value.id == 'math':
                ok = f.attr in _CTL_MATH_CALLS
            elif isinstance(f.value, _ast.Name) and f.value.id == 'random':
                ok = f.attr in _CTL_RANDOM_CALLS
            elif isinstance(f.value, _ast.Name) and f.value.id == 's':
                ok = f.attr in _CTL_STATE_CALLS
            else:
                ok = f.attr in _CTL_CONTAINER_CALLS
            if not ok:
                return 'method call is not allowed'
        else:
            return 'indirect callable expressions are not allowed'
    return ''
'''


RECORD_ACTION = '''def _rtc_record_action(agent, action, compiler):
    if action.tool == 'skip':
        return
    agent._rtc_program = None
    obs = getattr(agent, '_rtc_obs', None)
    if obs is None or action.tool != 'sequence' or compiler.open_tail_ms <= 0:
        return
    payload = json.loads(json.dumps(_rtc_action_payload(action), sort_keys=True))
    states = [dict(s) for s in payload.get('steps', ()) if float(s.get('duration_ms', 0)) > 0]
    if not states:
        return
    host = getattr(agent, '_be_host', None)
    agent._rtc_program = dict(sent_frame=int(obs.frame), tool=action.tool,
        epoch=getattr(host, 'epoch', None), crop=agent.box, payload=payload,
        host_seq=(host.seq + 1 if host is not None else None),
        states=states, tail_s=compiler.open_tail_ms / 1000.0,
        start_frame=None, end_frame=None, tail_start_frame=None, checked_frame=None)
'''


COMMITTED_LEFT = '''def committed_left_s(agent, obs):
    """Protect every finite frame; only an owned, contiguous open suffix is replaceable.

    Binding requires the first effective receipt and all emitted state segments.
    An ambiguous merged run, rejected receipt, explicit identity mismatch, gap,
    overlap, or shifted bound preserves the SDK's entire remaining commitment.
    Tail clipping is safe: the observed boundary, never requested duration, wins.
    """
    raw = max(0.0, float(getattr(obs, 'program_left_s', 0) or 0))
    r = getattr(agent, '_rtc_program', None)
    if not RTC_OPEN_HOLD_FIX or not r or raw <= 0:
        return raw
    r['checked_frame'] = None
    receipt = getattr(obs, 'last_action', None) or {}
    bad = bool(receipt.get('ok') is not True or receipt.get('dropped')
           or receipt.get('notice') or receipt.get('replaced') or receipt.get('error')
           or agent.box != r['crop']
           or getattr(getattr(agent, '_be_host', None), 'epoch', None) != r['epoch'])
    if receipt.get('tool') == r['tool']:
        bad |= any(k in receipt and receipt[k] != r['payload'] for k in ('arguments', 'params', 'payload'))
        if 'host_seq' in receipt and r['host_seq'] is not None:
            bad |= receipt['host_seq'] != r['host_seq']
    if bad:
        agent._rtc_program = None
        return raw
    frame = int(obs.frame)
    fps = int((getattr(obs, 'info', {}) or {}).get('fps', 20))
    grid = int((getattr(obs, 'info', {}) or {}).get('grid_frames', 4))
    if fps <= 0 or grid <= 0:
        return raw
    if r['start_frame'] is None:
        got, start = receipt.get('received_frame'), receipt.get('frame')
        if not (type(got) is int and type(start) is int and receipt.get('tool') == r['tool']
                and r['sent_frame'] <= got < start == frame
                and start == (got // grid + 1) * grid):
            return raw
    elif receipt.get('tool') not in ('skip', None) and receipt.get('frame') != r['start_frame']:
        agent._rtc_program = None
        return raw
    end = frame + round(raw * fps)
    program = getattr(obs, 'program', ()) or ()
    if any(type(s.get(k)) is not int for s in program for k in ('start_frame', 'end_frame')):
        return raw
    actual = [s for s in program if s['end_frame'] > frame and s['start_frame'] < end]
    if (not actual or actual[0]['start_frame'] > frame or actual[-1]['end_frame'] != end
            or any(s['end_frame'] <= s['start_frame'] for s in actual)
            or any(a['end_frame'] != b['start_frame'] for a, b in zip(actual, actual[1:]))):
        agent._rtc_program = None
        return raw
    expected = r['states']
    if len(actual) > len(expected) or any(not _rtc_step_matches(a, b)
            for a, b in zip(reversed(actual), reversed(expected))):
        return raw
    tail_start, tail_end = actual[-1]['start_frame'], actual[-1]['end_frame']
    if not tail_start < tail_end or tail_end - tail_start > round(r['tail_s'] * fps):
        return raw
    if r['end_frame'] is not None and (end != r['end_frame'] or tail_start != r['tail_start_frame']):
        agent._rtc_program = None
        return raw
    if r['start_frame'] is None:
        # SDK merging loses the finite/open boundary, so it cannot earn the
        # exception. The first submitted segment starts at the effective frame.
        if len(actual) != len(expected) or actual[0]['start_frame'] != frame:
            return raw
        # The prefix must represent every emitted finite frame. A different
        # SDK rounding/clipping convention is protected conservatively; it
        # cannot be mistaken for authorization to remove a finite input.
        if any(a['end_frame'] - a['start_frame'] != max(1, int(_math.ceil(b['duration_ms'] * fps / 1000.0)))
               for a, b in zip(actual[:-1], expected[:-1])):
            return raw
        r['start_frame'], r['end_frame'] = frame, end
        r['tail_start_frame'] = tail_start
    r['checked_frame'] = frame
    return min(raw, max(0.0, (r['tail_start_frame'] - frame) / fps))
'''


def _replace_definition(source: str, name: str, replacement: str) -> str:
    matches = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(matches) != 1:
        raise ValueError(f'R21 contract definition count: {name}: {len(matches)}')
    node = matches[0]
    lines = source.splitlines(keepends=True)
    lines[node.lineno - 1:node.end_lineno] = [replacement.rstrip() + '\n']
    return ''.join(lines)


def apply(nb):
    source = ''.join(nb['cells'][13]['source'])
    for name, replacement in (('_ctl_call_error', CALL_CHECK), ('_rtc_record_action', RECORD_ACTION),
                              ('committed_left_s', COMMITTED_LEFT)):
        source = _replace_definition(source, name, replacement)
    nb['cells'][13]['source'] = source.splitlines(keepends=True)
    return nb
