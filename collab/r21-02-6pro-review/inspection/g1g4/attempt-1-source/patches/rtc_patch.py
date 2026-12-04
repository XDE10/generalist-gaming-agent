"""Review fixes to the frozen r4 notebook; no GPU or network execution.

Source nodes are replaced only after the exact pinned-source anchors match.
The caller owns candidate identity, serialization, and release-gate decisions.
"""
import ast
import textwrap


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError('RTC review anchor mismatch: ' + old[:100])
    return src.replace(old, new, 1)


def node_source(src, name):
    hits = [n for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name]
    if len(hits) != 1:
        raise ValueError('RTC review node mismatch: ' + name)
    n = hits[0]
    return ''.join(src.splitlines(keepends=True)[n.lineno-1:n.end_lineno])


SUPPORT = r'''
RTC_OPEN_HOLD_FIX = os.environ.get('GGA_RTC_OPEN_HOLD_FIX', '0') == '1'
CONTROLLER_AUDIT = os.environ.get('GGA_CONTROLLER_AUDIT', '0') == '1'
_CTL_AUDIT_PATH = os.environ.get('GGA_CONTROLLER_AUDIT_PATH', '/kaggle/working/controller-audit.jsonl')


def _rtc_action_payload(action):
    for key in ('arguments', 'args', 'payload', 'parameters'):
        value = getattr(action, key, None)
        if isinstance(value, dict):
            return value
    return {}


def _rtc_step_matches(state, wanted):
    return (tuple(sorted(state.get('keys', ()))) == tuple(sorted(wanted.get('keys', ())))
            and tuple(sorted(state.get('buttons', ()))) == tuple(sorted(wanted.get('buttons', ())))
            and all(wanted.get(k) is None or state.get(k) == wanted[k] for k in ('x', 'y')))


def _rtc_record_action(agent, action, compiler):
    if action.tool == 'skip':
        return
    agent._rtc_program = None
    obs = getattr(agent, '_rtc_obs', None)
    if obs is None or action.tool != 'sequence' or compiler.open_tail_ms <= 0:
        return
    steps = _rtc_action_payload(action).get('steps', ())
    states = [dict(s) for s in steps if float(s.get('duration_ms', 0)) > 0]
    if not states:
        return
    agent._rtc_program = dict(sent_frame=int(obs.frame), tool=action.tool,
        epoch=getattr(getattr(agent, '_be_host', None), 'epoch', None), crop=agent.box,
        states=states, tail_s=compiler.open_tail_ms / 1000.0,
        start_frame=None, end_frame=None, tail_start_frame=None, checked_frame=None)


def committed_left_s(agent, obs):
    """Subtract only the recorded and receipt-bound open tail of our own action.

    An unknown owner, rejected input, incompatible program, crop or epoch keeps
    the entire SDK commitment protected. SDK seq is not assumed: ledger seq is
    internal; received/effective frame and actual program states bind ownership.
    """
    raw = max(0.0, float(getattr(obs, 'program_left_s', 0) or 0))
    r = getattr(agent, '_rtc_program', None)
    if not RTC_OPEN_HOLD_FIX or not r or raw <= 0:
        return raw
    r['checked_frame'] = None
    receipt = getattr(obs, 'last_action', None) or {}
    bad = (receipt.get('ok') is not True or receipt.get('dropped')
           or receipt.get('notice') or receipt.get('replaced') or receipt.get('error')
           or agent.box != r['crop']
           or getattr(getattr(agent, '_be_host', None), 'epoch', None) != r['epoch'])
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
    actual = [s for s in (getattr(obs, 'program', ()) or ())
              if int(s.get('end_frame', -1)) > frame and int(s.get('start_frame', end)) < end]
    if not actual or not _rtc_step_matches(actual[-1], r['states'][-1]):
        return raw
    # The observed future must be a suffix of the submitted sequence. A neutral
    # watchdog segment beginning at the effective end is deliberately excluded.
    expected = r['states']
    if len(actual) > len(expected) or any(not _rtc_step_matches(a, b)
            for a, b in zip(reversed(actual), reversed(expected))):
        return raw
    tail_start = int(actual[-1].get('start_frame', end))
    tail_end = min(end, int(actual[-1].get('end_frame', end)))
    if not tail_start < tail_end or tail_end - tail_start > round(r['tail_s'] * fps):
        return raw
    if r['end_frame'] is not None and (end != r['end_frame'] or tail_start != r['tail_start_frame']):
        agent._rtc_program = None
        return raw
    if r['start_frame'] is None:
        # A merged run of identical states cannot distinguish a finite prefix
        # from an open tail. Require the full emitted state sequence at bind.
        if len(actual) != len(expected):
            return raw
        r['start_frame'], r['end_frame'] = frame, end
        r['tail_start_frame'] = tail_start
    r['checked_frame'] = frame
    # Use the observed tail boundary. SDK clipping must never turn a shortened
    # open tail into permission to subtract the originally requested 1.6 s.
    return min(raw, max(0.0, (r['tail_start_frame'] - frame) / fps))


def is_open_tail_replaceable(agent, obs):
    left = committed_left_s(agent, obs)
    r = getattr(agent, '_rtc_program', None)
    return bool(float(getattr(obs, 'program_left_s', 0) or 0) > 0 and left <= 1e-9
                and r and r.get('checked_frame') == int(obs.frame))


class _RTCCommittedObservation:
    def __init__(self, obs, left):
        self._obs, self.program_left_s = obs, left

    def __getattr__(self, name):
        return getattr(self._obs, name)


def _rtc_committed_obs(agent, obs):
    return _RTCCommittedObservation(obs, committed_left_s(agent, obs))


def _rtc_cancel_owned_coach(agent):
    pending = getattr(agent, 'pending_plan', None)
    if pending is None:
        return
    token = getattr(pending, '_gga_rtc_token', None)
    if token is None and getattr(BACKGROUND_COACH, 'current', None) is pending:
        token = getattr(BACKGROUND_COACH, 'rtc_token', None)
    if token is not None:
        token.cancel()
    pending.cancel()


def _ctl_start_coach(agent, request, obs, el):
    future = BACKGROUND_COACH.start(request)
    future._gga_issued_frame = int(obs.frame)
    future._gga_issued_elapsed = el
    future._gga_scene_epoch = getattr(getattr(agent, '_be_host', None), 'epoch', None)
    future._gga_ctl_generation = agent._ctl_generation
    return future


def _ctl_handoff_coach(agent, el):
    pending = agent.pending_plan
    old_generation = agent._ctl_generation
    agent._ctl_generation += 1
    if pending is None:
        agent.plan_t = None
        return
    obs = getattr(agent, '_rtc_obs', None)
    now_frame = getattr(obs, 'frame', None)
    issued = getattr(pending, '_gga_issued_elapsed', agent.plan_t)
    issued_frame = getattr(pending, '_gga_issued_frame', None)
    epoch = getattr(getattr(agent, '_be_host', None), 'epoch', None)
    issued_epoch = getattr(pending, '_gga_scene_epoch', epoch)
    generation = getattr(pending, '_gga_ctl_generation', None)
    old_context = (generation is not None and generation <= old_generation
                   and type(issued_frame) is int and type(now_frame) is int
                   and issued_frame < now_frame)
    stale = (type(issued) in (int, float) and el - issued > COACH_STALE_S)
    expired = old_context or issued_epoch != epoch or stale
    if expired:
        _rtc_cancel_owned_coach(agent)
        agent.pending_plan = None
        agent.plan_t = None
        agent.convo = CoachConvo()
    elif generation is None or generation <= old_generation:
        # Keep a same-grid new transport and its one-flight slot alive. Its old
        # controller context may not remount after handoff; drain, then replan.
        pending._gga_discard_after_handoff = True
        agent.plan_t = None
        agent.convo = CoachConvo()


def _ctl_open_hold(ops):
    return (len(ops) == 1 and ops[0].get('op') == 'hold' and ops[0].get('ms') is None)


class ControllerAudit:
    """Bounded in-memory records plus optional JSONL; no raw source/error values."""
    def __init__(self):
        self.events = deque(maxlen=128)
        self.write_errors = 0

    def emit(self, event, agent, **fields):
        row = dict(event=event, frame=getattr(getattr(agent, '_rtc_obs', None), 'frame', None),
                   elapsed_s=getattr(agent, 'last_elapsed', None),
                   epoch=getattr(getattr(agent, '_be_host', None), 'epoch', None))
        row.update({k: v for k, v in fields.items() if k in ('source_sha256', 'error_type', 'none_count')})
        self.events.append(row)
        if CONTROLLER_AUDIT:
            try:
                with open(_CTL_AUDIT_PATH, 'a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
            except (OSError, ValueError):
                self.write_errors += 1


def _ctl_audit(agent, event, **fields):
    if not hasattr(agent, 'controller_audit'):
        agent.controller_audit = ControllerAudit()
    agent.controller_audit.emit(event, agent, **fields)


def _ctl_observe_progress(agent, obs):
    # No SDK score is invented. An integration may supply a separately audited,
    # trusted reader; absent or failed readers leave the value unknown (None).
    reader = getattr(agent, 'trusted_score_reader', None)
    if not callable(reader):
        return
    try:
        value = reader(obs)
    except Exception:
        return
    if type(value) not in (int, float) or not _math.isfinite(value):
        return
    old = getattr(agent, '_ctl_trusted_score', None)
    agent._ctl_trusted_score = float(value)
    if old is not None and value > old:
        agent._ctl_progress_generation += 1
        agent._ctl_none_count = 0


def _ctl_record_none(agent):
    generation = agent._ctl_progress_generation
    if coach_reads_menu(agent.notes) or generation != agent._ctl_none_progress_seen:
        agent._ctl_none_count = 0
    else:
        agent._ctl_none_count += 1
    agent._ctl_none_progress_seen = generation
    _ctl_audit(agent, 'none', none_count=agent._ctl_none_count)


_CTL_GENERIC_EXAMPLES = ''' + '"""' + r'''
Controller examples use the current UI, action syntax and causal feedback only.
Coordinates from s.ui_buttons and every command are on the 0..999 screenshot grid.
def control(s): return s.grid_explore_step()
def control(s): return s.pair_interact_cycle() if s.ui_buttons else ''
def control(s): return s.work_and_shop_cycle('click %d %d' % s.ui_buttons[0], shop_buttons=s.ui_buttons[1:]) if s.ui_buttons else ''
''' + '"""' + r'''


def _ctl_stall_prompt(agent):
    if getattr(agent, '_ctl_none_count', 0) < 2:
        return ''
    return ('STALL ESCALATION: Two non-menu CODE:none replies without trusted progress. '
            'Reconsider a bounded, observation-grounded controller; identify missing evidence if none is safe. '
            'Unknown score remains unknown.\n' + _CTL_GENERIC_EXAMPLES)
'''


SANDBOX = r'''
_CTL_MATH_CALLS = {'sqrt', 'hypot', 'sin', 'cos', 'tan', 'atan', 'atan2', 'asin', 'acos',
                   'fabs', 'floor', 'ceil', 'trunc', 'copysign', 'isfinite', 'isinf', 'isnan',
                   'degrees', 'radians', 'fmod', 'remainder', 'log', 'log2', 'log10', 'exp'}
_CTL_RANDOM_CALLS = {'random', 'uniform', 'randint', 'randrange', 'choice'}
_CTL_STATE_CALLS = {'find', 'moving', 'me', 'dist', 'nearest', 'pixel', 'grid_explore_step',
                    'step_macro', 'request_handoff', 'pair_interact_cycle', 'work_and_shop_cycle'}
_CTL_CONTAINER_CALLS = {'get', 'setdefault', 'update', 'pop', 'append', 'extend', 'clear',
                        'count', 'index', 'keys', 'values', 'items', 'copy', 'sort', 'reverse'}
_BAD_NAMES.update({'pow', 'format'})
for _ctl_removed in ('pow', 'format'):
    _SAFE_BUILTINS.pop(_ctl_removed, None)


def _ctl_call_error(tree):
    helpers = {n.name for n in tree.body if isinstance(n, _ast.FunctionDef)}
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.Try, _ast.Raise)):
            return 'exception handlers and raises are not in the controller subset'
        if isinstance(node, _ast.FunctionDef) and (node.decorator_list or node.returns
                or any(a.annotation is not None for a in node.args.args)):
            return 'decorators and annotations are not in the controller subset'
        if isinstance(node, _ast.Attribute) and isinstance(node.ctx, (_ast.Store, _ast.Del)):
            return 'controller attributes are read-only; write s.mem entries instead'
        if isinstance(node, _ast.BinOp) and isinstance(node.op, _ast.Pow):
            return 'unbounded exponentiation is not in the controller subset'
        if not isinstance(node, _ast.Call):
            continue
        f = node.func
        if isinstance(f, _ast.Name):
            if f.id not in set(_SAFE_BUILTINS) | _CTL_MATH_CALLS | helpers:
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


RELEASE = r'''
def _be_release(self, W, H, el, skey):
    h = self._be_host
    obs = self._be_obs
    if obs is not None and committed_left_s(self, obs) > 0:
        return Action('skip'), 0.0
    if self.table.has('wait') and 'release_inputs' in self.table.props('wait'):
        action = Action('wait', {'duration_ms': 0, 'release_inputs': True})
    elif self.table.has('sequence'):
        fields = self.table.step_fields
        duration = 'duration_ms' if not fields or 'duration_ms' in fields else 'duration_frames'
        if fields and duration not in fields:
            h.handoff = 'release unavailable; no duration field in sequence schema'
            return Action('skip'), 0.0
        action = Action('sequence', {'steps': [{'keys': [], 'buttons': [], duration: 0}]})
    else:
        h.handoff = 'release unavailable; retain handoff request'
        return Action('skip'), 0.0
    reason, h.handoff = h.handoff or 'controller handoff', ''
    old = self.ctl.src if self.ctl else ''
    self._ctl_stop(reason, el, drop=True)
    self.ctl_note = reason + '\n' + h.feedback() + '\nPrevious controller:\n' + old[:1400]
    h.macro = None
    if h.pending is not None:
        h.finish('INSUFFICIENT_EVIDENCE', 'handoff before causal completion', False)
    _ctl_handoff_coach(self, el)
    self._rtc_program = None
    self.mode = 'ctl-handoff'
    self.last_action = '[ctl] handoff: ' + reason
    # Actor owns an independent single-flight slot: handoff never cancels it.
    return action, 0.0
'''


def apply(nb):
    s = ''.join(nb['cells'][13]['source'])
    compiler = node_source(s, 'Compiler')
    new = once(compiler, '        self.committed_ms = 0               # timed part of the last compiled program (not its open-ended hold)',
        '        self.committed_ms = 0\n        self.open_tail_ms = 0')
    new = once(new, "                if last and o['ms'] is None:\n                    open_ms = ms                  # runs until the next reply: not part of the committed time\n                add(o['keys'], o['buttons'], ms, self.pix(o['xy']) if o['xy'] else None)",
        '                prior_count = len(steps)\n                add(o["keys"], o["buttons"], ms, self.pix(o["xy"]) if o["xy"] else None)\n                if last and o["ms"] is None and len(steps) > prior_count:\n                    open_ms = steps[-1]["duration_ms"]')
    new = once(new, '        self.committed_ms = max(0, total - open_ms)',
        '        self.committed_ms = max(0, total - open_ms)\n        self.open_tail_ms = open_ms')
    new = once(new, '    def compile(self, ops, use_sequence):\n        if not ops:',
        '    def compile(self, ops, use_sequence):\n        self.committed_ms = 0\n        self.open_tail_ms = 0\n        if not ops:')
    s = once(s, compiler, new)

    # Explicit invalid grammar is rejected; 21 clicks must not silently become 20.
    parser = node_source(s, 'parse_program')
    parser_new = once(parser, '            elif verb == \'clicks\' and len(nums) >= 2:\n                n = int(nums[2]) if len(nums) >= 3 else 10\n                ops.append({\'op\': \'clicks\', \'xy\': xy(), \'n\': _clamp(n, 1, 40)})',
        "            elif verb == 'clicks':\n                if len(args) not in (2, 3) or len(nums) != len(args):\n                    continue\n                n = nums[2] if len(nums) == 3 else 10\n                if (any(not v.is_integer() or not 0 <= v <= 999 for v in nums[:2])\n                        or not float(n).is_integer() or not 1 <= n <= 20):\n                    continue\n                ops.append({'op': 'clicks', 'xy': xy(), 'n': int(n)})")
    parser_new = once(parser_new, "            if verb in ('click', 'lclick') and len(nums) >= 2:",
        "            if verb in ('click', 'lclick') and len(nums) == len(args) == 2 and all(v.is_integer() and 0 <= v <= 999 for v in nums):")
    parser_new = once(parser_new, "            elif verb in ('drag', 'swipe') and len(nums) >= 4:",
        "            elif verb in ('drag', 'swipe') and len(nums) == len(args) == 4 and all(v.is_integer() and 0 <= v <= 999 for v in nums):")
    parser_new = once(parser_new, '        except (ValueError, IndexError):', '        except (ValueError, IndexError, OverflowError, TypeError):')
    s = once(s, parser, parser_new)
    s = once(s, 'N up to 40, about 16 per second', 'integer N from 1 to 20, about 16 per second')

    s = once(s, '\ndef ctl_compile(src):', '\n' + SANDBOX + '\ndef ctl_compile(src):')
    s = once(s, '    g = dict(_MATH_NAMES)',
        "    call_error = _ctl_call_error(tree)\n    if call_error:\n        return None, call_error\n    g = {k: v for k, v in _MATH_NAMES.items() if k in _CTL_MATH_CALLS or k in ('pi', 'e', 'tau', 'inf', 'nan')}")
    s = once(s, "        return None, f'{type(e).__name__}: {str(e)[:80]}'", "        return None, type(e).__name__")
    s = once(s, "            out, why = None, f'{type(e).__name__}: {str(e)[:100]}'", "            out, why = None, type(e).__name__")
    s = once(s, '\nclass QwenAgent:', '\n' + SUPPORT + '\nclass QwenAgent:')
    s = once(s, '            self.current = self.pool.submit(rtc_owned_call, self.rtc_token, self.client.generate, *request)',
        '            self.current = self.pool.submit(rtc_owned_call, self.rtc_token, self.client.generate, *request)\n            self.current._gga_rtc_token = self.rtc_token')

    q = node_source(s, 'QwenAgent')
    n = once(q, "            token = getattr(BACKGROUND_COACH, 'rtc_token', None)\n            if token is not None:\n                token.cancel()", '            _rtc_cancel_owned_coach(self)')
    n = once(n, "        print('coach thinking so far:', COACH_STATS)",
        "        self._rtc_program = self._rtc_obs = None\n        self._ctl_none_count = 0\n        self._ctl_generation = 0\n        self._ctl_trusted_score = None\n        self._ctl_progress_generation = self._ctl_none_progress_seen = 0\n        print('coach thinking so far:', COACH_STATS)")
    n = once(n, "        info = getattr(obs, 'info', None) or {}", "        info = getattr(obs, 'info', None) or {}")
    n = once(n, '        self.last_elapsed = el\n        if id(tools)',
        '        self.last_elapsed = el\n        self._rtc_obs = obs\n        _ctl_observe_progress(self, obs)\n        if id(tools)')
    n = once(n, '            self._be_observe(obs, frame)',
        "            self._be_observe(obs, frame)\n            if self._be_host.pending is not None and is_open_tail_replaceable(self, obs):\n                self._be_host.finish('INSUFFICIENT_EVIDENCE', 'replaceable open tail; not a completed causal trial', False)")
    n = n.replace('float(getattr(obs, \'program_left_s\', 0) or 0)', 'committed_left_s(self, obs)')
    n = n.replace('self.rtc_actor.observe(obs, self.box,', 'self.rtc_actor.observe(_rtc_committed_obs(self, obs), self.box,')
    n = n.replace('self.rtc_actor.poll(obs, self.box)', 'self.rtc_actor.poll(_rtc_committed_obs(self, obs), self.box)')
    n = once(n, '            prefix = rtc_program(obs)', '            prefix = rtc_program(_rtc_committed_obs(self, obs))')
    n = once(n, '                    and 0 < obs.program_left_s <= RTC_LEAD_S', '                    and 0 < committed_left_s(self, obs) <= RTC_LEAD_S')
    n = once(n, '            if obs.program_left_s > 0 or self._be_host.pending is not None:', '            if committed_left_s(self, obs) > 0 or self._be_host.pending is not None:')
    n = once(n, '        if self.pending_plan is not None and self.pending_plan.done():\n            try:',
        "        if self.pending_plan is not None and self.pending_plan.done():\n            discard_advice = getattr(self.pending_plan, '_gga_discard_after_handoff', False)\n            try:")
    n = once(n, '            if advice and el - self.plan_t <= COACH_STALE_S:',
        '            if advice and not discard_advice and self.plan_t is not None and el - self.plan_t <= COACH_STALE_S:')
    n = once(n, '        if need_plan and self.pending_plan is None and BACKGROUND_COACH.available():',
        "        if (need_plan and self.pending_plan is None and BACKGROUND_COACH.available()\n                and not getattr(getattr(self, '_be_host', None), 'handoff', '')):")
    n = once(n, '            self.pending_plan = BACKGROUND_COACH.start(self._plan_request(info, el, refused))',
        '            self.pending_plan = _ctl_start_coach(self, self._plan_request(info, el, refused), obs, el)')
    n = once(n, '        action = comp.compile(ops, self.use_sequence)',
        '        action = comp.compile(ops, self.use_sequence)\n        _rtc_record_action(self, action, comp)')
    n = once(n, "            elif not text or (text == c.last and el - c.last_t < CTL_RESEND_S):", '            elif not text:')
    n = once(n, '                    c.last, c.last_t = text, el\n                    return self._send(ops, W, H, el, skey), 0.0',
        "                    if _ctl_open_hold(ops) and fmt_program(ops) == c.last and el - c.last_t < CTL_RESEND_S:\n                        self.last_action = '[ctl] (keep) ' + c.last\n                        return Action('skip'), 0.0\n                    action = self._send(ops, W, H, el, skey)\n                    if action.tool != 'skip':\n                        c.last, c.last_t = fmt_program(ops), el\n                    return action, 0.0")
    n = once(n, '            if fail:\n                if c.errors',
        "            if fail:\n                _ctl_audit(self, 'runtime_failed', error_type=fail.split(':', 1)[0][:64])\n                if c.errors")
    n = once(n, "        if not m:\n            return\n        rest = out[m.end():]",
        "        if not m:\n            _ctl_audit(self, 'not_generated')\n            return\n        rest = out[m.end():]")
    n = once(n, "        if 'def control' not in rest:\n            if head.startswith('keep')", 
        "        if 'def control' not in rest:\n            if head.startswith(('none', 'no', 'stop', 'n/a', '-')):\n                _ctl_record_none(self)\n            if head.startswith('keep')")
    n = once(n, '        if fn is None:\n            self.ctl_note',
        "        if fn is None:\n            _ctl_audit(self, 'compile_failed', source_sha256=hashlib.sha256(code.encode()).hexdigest(), error_type='rejected')\n            self.ctl_note")
    n = once(n, '        if self.ctl is not None and self.ctl.src == code:',
        "        self._ctl_none_count = 0\n        self._ctl_none_progress_seen = self._ctl_progress_generation\n        self._ctl_generation += 1\n        _ctl_audit(self, 'mounted', source_sha256=hashlib.sha256(code.encode()).hexdigest())\n        if self.ctl is not None and self.ctl.src == code:")
    n = once(n, '        return (SYSTEM_PLAN, [im for _, im in imgs],',
        "        stall = _ctl_stall_prompt(self)\n        if stall:\n            text.append(stall)\n        return (SYSTEM_PLAN + _CTL_GENERIC_EXAMPLES, [im for _, im in imgs],")
    s = once(s, q, n)
    s = once(s, node_source(s, '_be_release'), textwrap.dedent(RELEASE).lstrip())
    ast.parse(s)
    nb['cells'][13]['source'] = s.splitlines(keepends=True)
    s19 = ''.join(nb['cells'][19]['source'])
    s19 = once(s19, "not (RTC_PREFETCH and getattr(obs, 'program_left_s', 0) > 0)",
                    'not (RTC_PREFETCH and committed_left_s(self.gemma, obs) > 0)')
    s19 = once(s19, '(obs.program_left_s > 0 or self.gemma._be_host.pending is not None)',
                    '(committed_left_s(self.gemma, obs) > 0 or self.gemma._be_host.pending is not None)')
    ast.parse(s19)
    nb['cells'][19]['source'] = s19.splitlines(keepends=True)
    return nb
