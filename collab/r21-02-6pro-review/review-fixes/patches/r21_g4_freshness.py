"""Bind Coach adoption to its observation and commit conversation turns afterwards.

Pure, late build-time transforms of cells 10 and 13. No candidate import, model
request, environment change, detector edit, runtime monkeypatch or scheduler.
"""
from __future__ import annotations

import ast
import textwrap


CONVERSATION = r'''
class CoachConvo:
    """Accepted Coach exchanges; a network worker only owns a detached turn."""
    def __init__(self):
        self.messages, self.turns, self.trims, self.tokens = [], 0, 0, 0
        self._lock = threading.RLock()
        self._closed = False
        self._revision = 0

    def snapshot(self, *, for_wire=False):
        import copy
        with self._lock:
            history = copy.deepcopy(self.messages)
        return _coach_wire_history(history, for_wire)

    def begin(self):
        import copy
        with self._lock:
            if self._closed:
                raise RuntimeError('Coach conversation is closed')
            return CoachTurn(self, self._revision, copy.deepcopy(self.messages))

    def close(self):
        with self._lock:
            self._closed = True
            self._revision += 1

    def mark_error(self):
        with self._lock:
            if not self._closed:
                self.tokens = 10 ** 9

    def add(self, user, out, thought, size):
        a = {'role': 'assistant', 'content': out}
        if thought and CONVO_THINK_IN_CONTENT:
            a['content'] = '<think>\n' + thought + '\n</think>\n\n' + out
        elif thought:
            a['reasoning_content'] = thought
        with self._lock:
            if self._closed:
                return False
            self.messages += [user, a]
            self.turns += 1
            self.tokens = size
            self._revision += 1
            return True

    def owns(self, turn):
        with self._lock:
            return (isinstance(turn, CoachTurn) and turn.parent is self
                    and not self._closed and not turn.committed
                    and turn.revision == self._revision)

    def commit(self, turn, out):
        """Recheck ownership under the same short lock as the only live append."""
        with self._lock:
            if not self.owns(turn) or turn.exchange is None:
                return False
            user, text, thought, size = turn.exchange
            if text != out or not text:
                return False
            if not self.add(user, text, thought, size):
                return False
            turn.committed = True
            return True

    def commit_error(self, turn):
        with self._lock:
            if self.owns(turn) and turn.error:
                self.tokens = 10 ** 9
                return True
            return False


def _coach_wire_history(history, for_wire):
    if for_wire and CONVO_THINK_IN_CONTENT:
        for message in history:
            thought = message.pop('reasoning_content', None)
            if thought:
                message['content'] = '<think>\n' + thought + '\n</think>\n\n' + message['content']
    return history


class CoachTurn:
    """One immutable history snapshot plus one uncommitted worker result.

    The existing single-flight Future publishes the result. Its worker never
    mutates the parent conversation, including when a request fails late.
    """
    def __init__(self, parent, revision, history):
        self.parent, self.revision, self.history = parent, revision, history
        self.exchange, self.error, self.committed = None, False, False

    def snapshot(self, *, for_wire=False):
        import copy
        return _coach_wire_history(copy.deepcopy(self.history), for_wire)

    def mark_error(self):
        self.error = True

    def add(self, user, out, thought, size):
        import copy
        if self.exchange is not None or self.committed:
            return False
        self.exchange = (copy.deepcopy(user), out, thought, size)
        return True
'''


HELPERS = r'''
def _coach_clock():
    return _time.monotonic()


def _coach_crop(agent):
    return (tuple(agent.box) if agent.box is not None else None,
            tuple(agent.fbox) if agent.fbox is not None else None)


def _coach_scene(agent):
    return (getattr(getattr(agent, '_be_host', None), 'epoch', None),
            getattr(agent, '_coach_scene_serial', 0), _coach_external_epoch(agent))


def _coach_external_epoch(agent):
    info = getattr(getattr(agent, '_rtc_obs', None), 'info', None) or {}
    return (info.get('scene_epoch'), info.get('reset_epoch'))


def _coach_admit(agent, pending, obs, el, *, generation=None, allow_handoff=False):
    """Current observation lineage, not pixel change, determines freshness."""
    ticket = getattr(pending, '_gga_coach_ticket', None)
    required = ('episode', 'scene', 'crop', 'generation', 'source_frame',
                'elapsed', 'wall', 'fps', 'convo', 'evidence')
    if not isinstance(ticket, dict) or any(key not in ticket for key in required):
        return False, 'missing_ticket'
    if getattr(pending, '_gga_adopted', False):
        return False, 'already_adopted'
    if getattr(pending, '_gga_discard_after_handoff', False):
        return False, 'handoff_discard'
    if ticket['episode'] != agent._coach_episode:
        return False, 'episode'
    if ticket['scene'] != _coach_scene(agent):
        return False, 'scene'
    if ticket['crop'] != _coach_crop(agent):
        return False, 'crop'
    expected_generation = agent._ctl_generation if generation is None else generation
    if ticket['generation'] != expected_generation:
        return False, 'controller_generation'
    if not allow_handoff and getattr(getattr(agent, '_be_host', None), 'handoff', ''):
        return False, 'handoff_pending'
    frame = getattr(obs, 'frame', None)
    if type(frame) is not int or type(ticket['source_frame']) is not int:
        return False, 'source_frame_missing'
    if frame < ticket['source_frame']:
        return False, 'source_frame_reversed'
    fps = (getattr(obs, 'info', None) or {}).get('fps', ticket['fps'])
    if type(fps) not in (int, float) or not _math.isfinite(fps) or fps <= 0 or fps != ticket['fps']:
        return False, 'source_clock'
    ages = (el - ticket['elapsed'], _coach_clock() - ticket['wall'],
            (frame - ticket['source_frame']) / fps)
    if any(not _math.isfinite(age) or age < 0 for age in ages):
        return False, 'clock_reversed'
    if max(ages) > COACH_STALE_S:
        return False, 'age'
    turn = getattr(pending, '_gga_coach_turn', None)
    if ticket['convo'] is not agent.convo or not agent.convo.owns(turn):
        return False, 'conversation'
    return True, 'accepted'


def _coach_record(agent, pending, obs, accepted, reason):
    ticket = getattr(pending, '_gga_coach_ticket', {})
    key = 'admitted' if accepted else 'rejected'
    COACH_STATS[key] = COACH_STATS.get(key, 0) + 1
    if not accepted:
        reasons = COACH_STATS.setdefault('admission_reasons', {})
        reasons[reason] = reasons.get(reason, 0) + 1
    agent._coach_last_decision = dict(accepted=accepted, reason=reason,
        source_frame=ticket.get('source_frame'), frame=getattr(obs, 'frame', None),
        history_committed=bool(getattr(pending, '_gga_adopted', False)))


def _ctl_adopt_coach(agent, pending, obs, el):
    """Validate, commit the exchange, then expose advice and acknowledge evidence."""
    if not pending.done():
        return False
    accepted, reason = _coach_admit(agent, pending, obs, el)
    if not accepted:
        _coach_record(agent, pending, obs, False, reason)
        return False
    turn = pending._gga_coach_turn
    ticket = pending._gga_coach_ticket
    try:
        advice = pending.result()
    except Exception as error:
        agent.convo.commit_error(turn)
        _coach_record(agent, pending, obs, False, 'worker_error')
        print('coach error:', type(error).__name__)
        return False
    if not isinstance(advice, str) or not advice or not agent.convo.commit(turn, advice):
        _coach_record(agent, pending, obs, False, 'exchange')
        return False
    pending._gga_adopted = True
    try:
        agent._read_advice(advice, ticket['elapsed'])
    except Exception as error:
        _coach_record(agent, pending, obs, False, 'advice_error')
        print('coach advice error:', type(error).__name__)
        return False
    try:
        agent._coach_evidence_accepted(ticket['evidence'])
    except Exception as error:
        COACH_STATS['evidence_ack_errors'] = COACH_STATS.get('evidence_ack_errors', 0) + 1
        _coach_record(agent, pending, obs, True, 'evidence_ack_error')
        print('coach evidence acknowledgement error:', type(error).__name__)
        return True
    _coach_record(agent, pending, obs, True, 'accepted')
    return True


def _controller_context(agent):
    # A reactive controller may legitimately see moving pixels. Its coordinate
    # contract expires at episode/crop or explicit SDK epoch boundaries. Pixel
    # change alone does not expire a reactive controller; its existing TTL stays.
    return (agent._coach_episode, _coach_crop(agent), _coach_external_epoch(agent))


def _ctl_context_guard(agent, obs, el):
    ctl = agent.ctl
    if ctl is None or not ctl.on:
        return False
    current = _controller_context(agent)
    bound = getattr(ctl, '_gga_context', None)
    if bound is None:
        # Directly constructed controllers acquire a first-observation scope.
        # Every production Coach mount is already bound in _ctl_advice.
        ctl._gga_context = current
        return False
    if bound == current and not getattr(ctl, '_gga_context_blocked', False):
        return False
    if not getattr(ctl, '_gga_context_blocked', False):
        COACH_STATS['controller_context_invalidations'] = COACH_STATS.get('controller_context_invalidations', 0) + 1
    ctl._gga_context_blocked = True
    host = getattr(agent, '_be_host', None)
    if host is not None:
        # Existing release arbitration protects every finite program frame.
        host.handoff = host.handoff or 'controller episode/crop/explicit epoch context changed'
    else:
        agent._ctl_stop('controller episode/crop/explicit epoch context changed', el, drop=True)
    return True
'''


START = r'''
def _ctl_start_coach(agent, request, obs, el):
    if len(request) != 8 or request[-1] is not agent.convo:
        raise ValueError('Coach request conversation ownership mismatch')
    frame = getattr(obs, 'frame', None)
    fps = (getattr(obs, 'info', None) or {}).get('fps', 20)
    if type(frame) is not int or type(fps) not in (int, float) or not _math.isfinite(fps) or fps <= 0:
        raise ValueError('Coach request source clock is unavailable')
    turn = agent.convo.begin()
    ticket = dict(episode=agent._coach_episode, scene=_coach_scene(agent),
        crop=_coach_crop(agent), generation=agent._ctl_generation,
        source_frame=frame, elapsed=el, wall=_coach_clock(), fps=fps,
        convo=agent.convo, evidence=agent._coach_evidence_ticket())
    request = tuple(request[:-1]) + (turn,)
    future = BACKGROUND_COACH.start(request)
    future._gga_coach_ticket, future._gga_coach_turn = ticket, turn
    # Retain existing diagnostic names; all decisions use the full ticket.
    future._gga_issued_frame, future._gga_issued_elapsed = frame, el
    future._gga_scene_epoch = ticket['scene'][0]
    future._gga_ctl_generation = ticket['generation']
    return future
'''


HANDOFF = r'''
def _ctl_handoff_coach(agent, el):
    pending = agent.pending_plan
    old_generation = agent._ctl_generation
    agent._ctl_generation += 1
    agent.plan_t = None
    if pending is None:
        return
    obs = getattr(agent, '_rtc_obs', None)
    admitted, reason = _coach_admit(agent, pending, obs, el,
        generation=old_generation, allow_handoff=True)
    pending._gga_handoff_admission = (admitted, reason)
    issued_frame = getattr(pending, '_gga_issued_frame', None)
    now_frame = getattr(obs, 'frame', None)
    same_grid = (type(issued_frame) is int and type(now_frame) is int
                 and issued_frame == now_frame)
    if same_grid:
        # Transport retention is not advice admission. Even an unknown ticket
        # may drain in its same-grid single-flight slot, but is permanently
        # discarded. An old-episode frame-number collision cannot remount it.
        pending._gga_discard_after_handoff = True
    else:
        _rtc_cancel_owned_coach(agent)
        agent.pending_plan = None
    _ctl_reset_convo(agent)
'''


def _node(code, name, owner=None):
    nodes = ast.parse(code).body
    if owner is not None:
        classes = [n for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner]
        if len(classes) != 1:
            raise ValueError('freshness owner mismatch: ' + owner)
        nodes = classes[0].body
    matches = [n for n in nodes if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name]
    if len(matches) != 1:
        raise ValueError('freshness definition mismatch: ' + str(owner) + '.' + name)
    return matches[0]


def _replace(code, name, replacement, owner=None):
    node = _node(code, name, owner)
    lines = code.splitlines(keepends=True)
    replacement = textwrap.dedent(replacement).strip() + '\n'
    if owner is not None:
        replacement = textwrap.indent(replacement, '    ')
    lines[node.lineno - 1:node.end_lineno] = [replacement]
    return ''.join(lines)


def _edit(code, name, callback, owner=None):
    node = _node(code, name, owner)
    body = textwrap.dedent(''.join(code.splitlines(keepends=True)[node.lineno - 1:node.end_lineno]))
    return _replace(code, name, callback(body), owner)


def _once(code, old, new):
    if code.count(old) != 1:
        raise ValueError('freshness source anchor changed: ' + old[:100])
    return code.replace(old, new, 1)


def apply(nb):
    c10 = ''.join(nb['cells'][10]['source'])
    if 'class CoachTurn:' in c10:
        raise ValueError('freshness transform was already applied')
    c10 = _replace(c10, 'CoachConvo', CONVERSATION)
    # The wire protocol and string-returning backend remain unchanged. The
    # request-scoped CoachTurn implements snapshot/add/mark_error without live
    # conversation writes, and is installed before dispatch by _ctl_start_coach.
    c10 = _once(c10,
        '"""A coach call inside the game\'s conversation (STATEFUL); the turn and reply are appended to it."""',
        '"""A stateful Coach call; its detached turn waits for main-thread admission."""')
    compile(c10, 'r21_g4_freshness:cell10', 'exec')

    c13 = ''.join(nb['cells'][13]['source'])
    c13 = _replace(c13, '_ctl_start_coach', START)
    c13 = _replace(c13, '_ctl_handoff_coach', HANDOFF)
    c13 = _once(c13, 'def _ctl_start_coach(agent, request, obs, el):',
                textwrap.dedent(HELPERS).strip() + '\n\n\ndef _ctl_start_coach(agent, request, obs, el):')

    def new_game(code):
        return _once(code, 'def _new_game(self):\n',
            'def _new_game(self):\n'
            '    self._coach_episode = getattr(self, "_coach_episode", 0) + 1\n'
            '    self._coach_scene_serial = 0\n'
            '    self._coach_last_decision = None\n')
    c13 = _edit(c13, '_new_game', new_game, 'QwenAgent')

    def step(code):
        code = _once(code, '    self._update_crop(frame, W, H)\n',
            '    self._update_crop(frame, W, H)\n'
            '    if delta > BIG_CHANGE:\n'
            '        self._coach_scene_serial += 1\n')
        start = code.index('    if self.pending_plan is not None and self.pending_plan.done():\n')
        end = code.index('    if (need_plan and self.pending_plan is None', start)
        code = code[:start] + (
            '    if self.pending_plan is not None and self.pending_plan.done():\n'
            '        pending = self.pending_plan\n'
            '        self.pending_plan = None\n'
            '        if not _ctl_adopt_coach(self, pending, obs, el):\n'
            '            self.plan_t = None\n'
            '            need_plan = True\n') + code[end:]
        marker = '    if RTC_PREFETCH:\n        self.rtc_actor.observe('
        code = _once(code, marker, '    _ctl_context_guard(self, obs, el)\n\n' + marker)
        return code
    c13 = _edit(c13, '_step', step, 'QwenAgent')

    c13 = _edit(c13, '_convo_trim', lambda code: _once(code, '        c.trims += 1\n',
        '        c.trims += 1\n        c._revision += 1\n'), 'QwenAgent')

    def ctl_step(code):
        return _once(code, '    c = self.ctl\n',
            '    if _ctl_context_guard(self, getattr(self, "_rtc_obs", None), el):\n'
            '        if hasattr(self, "_be_host"):\n'
            '            return self._be_release(W, H, el, skey)\n'
            '        return None\n'
            '    c = self.ctl\n')
    c13 = _edit(c13, '_ctl_step', ctl_step, 'QwenAgent')

    def ctl_advice(code):
        code = _once(code, "        if head.startswith('keep') and self.ctl is not None:\n",
            "        if head.startswith('keep') and self.ctl is not None:\n"
            "            if (getattr(self.ctl, '_gga_context', _controller_context(self)) != _controller_context(self)\n"
            "                    or getattr(self.ctl, '_gga_context_blocked', False)):\n"
            "                self._ctl_stop('controller keep crossed its coordinate context', el, drop=True)\n"
            "                return\n"
            "            self.ctl._gga_context = _controller_context(self)\n")
        code = _once(code, '    if self.ctl is not None and self.ctl.src == code:\n',
            '    if self.ctl is not None and self.ctl.src == code:\n'
            '        self.ctl._gga_context = _controller_context(self)\n'
            '        self.ctl._gga_context_blocked = False\n')
        return _once(code, '    self.ctl = Controller(fn, code, el)\n',
            '    self.ctl = Controller(fn, code, el)\n'
            '    self.ctl._gga_context = _controller_context(self)\n')
    c13 = _edit(c13, '_ctl_advice', ctl_advice, 'QwenAgent')

    qwen = _node(c13, 'QwenAgent')
    lines = c13.splitlines(keepends=True)
    lines[qwen.end_lineno:qwen.end_lineno] = [
        '\n    def _coach_evidence_ticket(self):\n'
        '        return None\n\n'
        '    def _coach_evidence_accepted(self, evidence):\n'
        '        pass\n']
    c13 = ''.join(lines)
    compile(c13, 'r21_g4_freshness:cell13', 'exec')
    nb['cells'][10]['source'] = c10.splitlines(keepends=True)
    nb['cells'][13]['source'] = c13.splitlines(keepends=True)
    return nb
