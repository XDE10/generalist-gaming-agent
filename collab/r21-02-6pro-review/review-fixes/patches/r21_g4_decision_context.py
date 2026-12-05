"""Bounded UI/evidence delivery for the frozen R21 production notebook.

Apply after r21_g4_freshness.  This transform changes consumers only: detector
geometry, evidence classification, action compilation and frozen flags remain
the source of truth.  The Actor is stateless and receives recent evidence on
every request.  The Coach acknowledges exact events only after the freshness
gate has committed and adopted its reply on the main thread.
"""
from __future__ import annotations

import ast
import textwrap


def _once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("R21 G4 decision-context anchor drift: " + repr(old))
    return source.replace(old, new, 1)


def _rewrite(source, owner, name, edit):
    tree = ast.parse(source)
    owners = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner]
    if len(owners) != 1:
        raise ValueError("R21 G4 decision-context class drift: " + owner)
    methods = [node for node in owners[0].body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(methods) != 1:
        raise ValueError("R21 G4 decision-context method drift: " + owner + "." + name)
    node = methods[0]
    lines = source.splitlines(keepends=True)
    original = textwrap.dedent("".join(lines[node.lineno - 1:node.end_lineno]))
    replacement = edit(original)
    if replacement == original:
        raise ValueError("R21 G4 decision-context unchanged method: " + name)
    compile(replacement, "r21_g4_decision_context:" + name, "exec")
    lines[node.lineno - 1:node.end_lineno] = [textwrap.indent(replacement.rstrip() + "\n", " " * node.col_offset)]
    return "".join(lines)


HELPERS = r'''
# This is a delivery history, not a new causal classifier or score reader.
_R21_CONTEXT_HISTORY_LIMIT = 12
_R21_CONTEXT_BATCH_LIMIT = 4
_R21_ACTOR_CONTEXT_LIMIT = 800


def _r21_remember_evidence(host):
    result = host.result
    if not isinstance(result, dict):
        return
    event_id = (result.get('scene_epoch'), result.get('seq'))
    history = host._r21_evidence_history
    if any((r['scene_epoch'], r['seq']) == event_id for r in history):
        return
    # Copy the actual four-layer result after finish() has downgraded any
    # unsupported NO_EFFECT.  An interrupted window remains completed=False.
    fields = ('scene_epoch', 'seq', 'crop_box', 'sent_frame', 'effective_frame',
              'end_frame', 'input_accepted', 'visual_response',
              'attributable_action_effect', 'score_or_progress_delta',
              'completed', 'command', 'reason', 'frame_coverage', 'calibration')
    row = json.loads(json.dumps({key: result.get(key) for key in fields}, allow_nan=False))
    if len(history) == _R21_CONTEXT_HISTORY_LIMIT:
        host._r21_evidence_evicted += 1
        oldest = history[0]
        old_id = (oldest['scene_epoch'], oldest['seq'])
        if old_id not in host._r21_coach_acked:
            host._r21_evidence_evicted_before_ack += 1
    history.append(row)
    live_ids = {(r['scene_epoch'], r['seq']) for r in history}
    host._r21_coach_acked.intersection_update(live_ids)


def _r21_ui_context(agent):
    host = agent._be_host
    buttons = tuple(host.buttons)
    # Preserve detector order and every center/bound.  Do not sort, deduplicate,
    # infer roles, or map these crop-local coordinates into the full viewport.
    rows = [[i, *button] for i, button in enumerate(buttons[:_R4_MAX_UI])]
    packet = dict(scene_epoch=host.epoch, observation_frame=host.frame,
                  crop_box_frame_px=host.crop, coordinate_space='CURRENT_CROP_0_999',
                  id_base=0, order='CtlState.ui_buttons',
                  columns=['id', 'cx', 'cy', 'x0', 'y0', 'x1', 'y1'], rows=rows,
                  overflow=max(0, len(buttons) - _R4_MAX_UI))
    return ('UI_CANDIDATES ' + json.dumps(packet, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
            + '\nCandidate centers and bounds use the NOW screenshot crop and the command 0..999 grid. '
              'IDs apply only to this frame/epoch; older screenshots and full-viewport pixels are different coordinates.')


def _r21_actor_number(value):
    # Render exact bounded scalars only.  Unrepresentable diagnostic values are
    # explicitly unshown (null), never rounded into invented progress/effect.
    if type(value) is int:
        return value if -999999999 <= value <= 999999999 else None
    if type(value) is float and _math.isfinite(value):
        return value if len(json.dumps(value, allow_nan=False)) <= 12 else None
    return None


def _r21_actor_context(agent):
    host = agent._be_host
    rows = []
    for i, button in enumerate(host.buttons[:_R4_MAX_UI]):
        # The detector already owns the geometry.  Do not clamp or reproject a
        # center; retain its zero-based slot even if a future schema is invalid.
        center = [int(v) if isinstance(v, (int, _np.integer)) and not isinstance(v, bool)
                  and 0 <= v <= 999 else None for v in button[:2]]
        rows.append([i, *center])
    chosen = list(host._r21_evidence_history)[-_R21_CONTEXT_BATCH_LIMIT:]
    events = []
    for result in chosen:
        raw = result['attributable_action_effect']
        # Preserve all production raw states, especially INSUFFICIENT_EVIDENCE.
        # Unknown future enums cannot be upgraded into EFFECT or NO_EFFECT.
        raw = raw if raw in ('EFFECT', 'NO_EFFECT', 'INSUFFICIENT_EVIDENCE', 'UNKNOWN') else 'UNKNOWN'
        accepted, completed = result['input_accepted'], result['completed']
        events.append([raw, accepted if type(accepted) is bool else None,
                       _r21_actor_number(result['visual_response']),
                       _r21_actor_number(result['score_or_progress_delta']),
                       completed if type(completed) is bool else None,
                       result['scene_epoch'] == host.epoch
                       and result['crop_box'] == (list(host.crop) if host.crop is not None else None), ''])
    packet = dict(space='CURRENT_CROP_0_999', ui=rows, ev=events)
    legend = ('\nui=[id,cx,cy] NOW;ev=latest4 oldest-first[raw_effect,accepted,visual,score,completed,same_scene,cmd_prefix]. '
              'UNKNOWN/INSUFFICIENT_EVIDENCE!=NO_EFFECT;visual!=score;null=unknown/unshown;old scene=history.')

    def render():
        return 'ACTOR_CONTEXT ' + json.dumps(packet, separators=(',', ':'), ensure_ascii=True, allow_nan=False) + legend

    # The fixed schema fits with all fourteen centers and four raw events.  Only
    # optional command prefixes spend the remaining serialized ASCII budget;
    # never slice the JSON, discard an event, or drop the final UI candidates.
    remaining = _R21_ACTOR_CONTEXT_LIMIT - len(render())
    if remaining < 0:
        raise ValueError('Actor context fixed schema exceeds its ASCII budget')
    for index, (row, result) in enumerate(zip(events, chosen)):
        budget = remaining // (len(events) - index)
        command = result['command'] if isinstance(result['command'], str) else ''
        prefix, used = [], 0
        for char in command[:64]:
            width = len(json.dumps(char, ensure_ascii=True)) - 2
            if used + width > budget:
                break
            prefix.append(char)
            used += width
        row[-1] = ''.join(prefix)
        remaining -= used
    text = render()
    if not text.isascii() or len(text) > _R21_ACTOR_CONTEXT_LIMIT:
        raise ValueError('Actor context serialization escaped its ASCII budget')
    return text


def _r21_evidence_context(host, consumer):
    if consumer not in ('actor', 'coach'):
        raise ValueError('unknown evidence consumer')
    history = list(host._r21_evidence_history)
    if consumer == 'coach':
        eligible = [r for r in history if (r['scene_epoch'], r['seq']) not in host._r21_coach_acked]
        chosen = eligible[:_R21_CONTEXT_BATCH_LIMIT]
    else:
        # Actor requests have no conversation memory.  Seeing an event once
        # must not remove it from the next Actor request.
        eligible = history
        chosen = eligible[-_R21_CONTEXT_BATCH_LIMIT:]
    ids = tuple((r['scene_epoch'], r['seq']) for r in chosen)
    rows = []
    for result in chosen:
        raw_state = result['attributable_action_effect']
        # Do not copy arbitrary nested diagnostic fields into model prompts.
        # The retained ledger row is exact; this is an explicit projection.
        row = dict(event_id=[result['scene_epoch'], result['seq']],
                   frames=[result['sent_frame'], result['effective_frame'], result['end_frame']],
                   input_accepted=result['input_accepted'], visual_response=result['visual_response'],
                   attributable_action_effect=raw_state,
                   effect_state=raw_state if raw_state in ('EFFECT', 'NO_EFFECT') else 'UNKNOWN',
                   score_or_progress_delta=result['score_or_progress_delta'], completed=result['completed'],
                   current_scene=(result['scene_epoch'] == host.epoch
                                  and result['crop_box'] == (list(host.crop) if host.crop is not None else None)))
        score = row['score_or_progress_delta']
        if score is not None and (type(score) not in (int, float) or not _math.isfinite(score)):
            # Current production results are null.  A future structured score
            # needs its own bounded, trusted schema; never turn it into pixels.
            row['score_or_progress_delta'] = None
            row['score_or_progress_not_rendered'] = True
        if consumer == 'coach':
            coverage = result['frame_coverage']
            row['frame_coverage'] = ({key: coverage.get(key) for key in ('expected', 'present', 'full')}
                                     if isinstance(coverage, dict) else None)
            row['crop_box'] = result['crop_box']
            row['calibration'] = result['calibration']
        # Bound model-facing text only; the retained result keeps exact values.
        limits = (('command', 96), ('reason', 96)) if consumer == 'actor' else (('command', 160), ('reason', 180))
        for key, limit in limits:
            value = str(result[key] or '')
            row[key] = value[:limit]
            if len(value) > limit:
                row[key + '_truncated'] = True
        rows.append(row)
    packet = dict(consumer=consumer, events=rows, retained=len(history),
                  pending_not_shown=max(0, len(eligible) - len(chosen)),
                  history_evicted_total=host._r21_evidence_evicted,
                  evicted_before_coach_ack_total=host._r21_evidence_evicted_before_ack)
    text = ('FINALIZED_ACTION_EVIDENCE ' + json.dumps(packet, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
            + '\nKeep input acceptance, visible pixels, attributable effect and score/progress separate. '
              'UNKNOWN (including INSUFFICIENT_EVIDENCE) is not NO_EFFECT. '
              'Visual response is not score/progress; null score/progress is unknown. '
              'An event from an older scene/crop is historical evidence, not a current click target.')
    return text, (host, ids)


def _r21_coach_evidence_ticket(agent):
    snapshot = getattr(agent, '_r21_coach_evidence_snapshot', None)
    if (snapshot is None or snapshot[0] is not getattr(agent, '_be_host', None)
            or snapshot[2] is not agent.convo):
        return None
    return snapshot


def _r21_coach_evidence_context(agent):
    host = agent._be_host
    if host._r21_coach_convo is not agent.convo:
        # An accepted reply belonged to the old conversation.  A new, empty
        # conversation must be able to see the retained evidence again.
        host._r21_coach_convo = agent.convo
        host._r21_coach_acked.clear()
    text, (_, ids) = _r21_evidence_context(host, 'coach')
    agent._r21_coach_evidence_snapshot = (host, ids, agent.convo)
    return text


def _r21_ack_coach_evidence(agent, snapshot):
    if snapshot is None:
        return False
    host, ids, convo = snapshot
    if host is not getattr(agent, '_be_host', None) or convo is not agent.convo:
        return False
    # A reply may race with later finalized events.  Acknowledge only the IDs
    # actually rendered into its request, never the current history frontier.
    live_ids = {(r['scene_epoch'], r['seq']) for r in host._r21_evidence_history}
    host._r21_coach_acked.update(event_id for event_id in ids if event_id in live_ids)
    return True
'''


def _ledger_init(code):
    return _once(code, '    self.result, self.handoff, self.macro = None, "", None\n',
                 '    self.result, self.handoff, self.macro = None, "", None\n'
                 '    self._r21_evidence_history = _BEDeque(maxlen=_R21_CONTEXT_HISTORY_LIMIT)\n'
                 '    self._r21_coach_acked = set()\n'
                 '    self._r21_coach_convo = None\n'
                 '    self._r21_evidence_evicted = self._r21_evidence_evicted_before_ack = 0\n')


def _ledger_finish(code):
    return _once(code, '    return self.result\n',
                 '    _r21_remember_evidence(self)\n    return self.result\n')


def _warnings(code):
    return _once(code,
                 "        return ('Input refused: '+refused+'\\n' if refused else '') + self._be_host.feedback()",
                 "        return ('Input refused: '+refused if refused else '')")


def _actor(code):
    return _once(code, "    text.append('The screenshot is NOW. Your commands:')",
                 "    if BORROWED_EYES_CTL:\n"
                 "        text.append(_r21_actor_context(self))\n"
                 "    text.append('The screenshot is NOW. Your commands:')")


def _coach(code):
    old = ("        buttons = [(cx, cy, x1-x0, y1-y0) for cx, cy, x0, y0, x1, y1 in self._be_host.buttons[:10]]\n"
           "        args[2] += '\\nUI_BUTTONS(0..999): ' + repr(buttons)\n"
           "        args[2] += '\\nUNBLOCKED_DIRS: ' + repr(list(self._be_host.dirs))\n"
           "        args[2] += '\\nCompleted action evidence:\\n' + self._be_host.feedback()")
    new = ("        args[2] += '\\n' + _r21_ui_context(self)\n"
           "        args[2] += '\\nUNBLOCKED_DIRS: ' + repr(list(self._be_host.dirs))\n"
           "        evidence = _r21_coach_evidence_context(self)\n"
           "        args[2] += '\\n' + evidence")
    return _once(code, old, new)


def apply(nb):
    source = ''.join(nb['cells'][13]['source'])
    if '_R21_CONTEXT_HISTORY_LIMIT' in source:
        raise ValueError('R21 G4 decision context was already applied')
    for owner, name, edit in (
        ('EvidenceLedger', '__init__', _ledger_init),
        ('EvidenceLedger', 'finish', _ledger_finish),
        ('QwenAgent', '_warnings', _warnings),
        ('QwenAgent', '_act_prompt', _actor),
        ('QwenAgent', '_plan_request', _coach),
        ('QwenAgent', '_coach_evidence_ticket', lambda code: _once(code, '    return None',
             '    return _r21_coach_evidence_ticket(self)')),
        ('QwenAgent', '_coach_evidence_accepted', lambda code: _once(code, '    pass',
             '    _r21_ack_coach_evidence(self, evidence)')),
    ):
        source = _rewrite(source, owner, name, edit)
    source = source.rstrip() + '\n\n' + HELPERS.strip() + '\n'
    compile(source, 'r21_g4_decision_context:cell13', 'exec')
    nb['cells'][13]['source'] = source.splitlines(keepends=True)
    return nb
