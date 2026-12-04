"""[提案] Notebook integration; installed only by GGA_BORROWED_EYES_CTL=1."""
BE_HELP = """
Host interfaces (screen-derived proposals, never game internals):
s.ui_buttons: up to 14 candidate center pairs (x,y), each coordinate on 0..999.
s.unblocked_dirs: only directions with a completed, calibrated attributable displacement.
s.grid_explore_step(): one bounded direction tap; rotates after verified NO_EFFECT.
s.step_macro(cmds): 3..8 single-command steps, each <=300ms; host advances only after
the step's receipt and complete interval. It hands back on verified blockage,
interruption, completion, or an 8-second TTL. Repeated calls retain its cursor.
s.request_handoff(reason): finish the active program, release inputs, ask Coach.
Unknown evidence never bans an action. Pixel motion is not a score/progress claim.
"""

_be_ui_cache = None
_be_ui_cache_last_hit = False


def be_production_ui_cache_clear():
    global _be_ui_cache, _be_ui_cache_last_hit
    _be_ui_cache = None
    _be_ui_cache_last_hit = False


def be_production_ui_episode(obs, host):
    info = getattr(obs, 'info', None) or {}
    return (info.get('scene_epoch'), info.get('reset_epoch'), host.epoch)


def be_production_ui_visual_id(obs, cur, frame_hashes):
    if cur is None:
        return None
    digest = (frame_hashes or {}).get(int(obs.frame))
    if digest:
        return ('jpeg', digest)
    view = cur if getattr(cur, 'flags', None) is None or cur.flags.c_contiguous else cur.copy()
    return ('pixels', view.tobytes())


def be_production_ui_candidates(cur, *, episode, crop, visual_id):
    """UI candidates only; ledger click cooling remains in observe()."""
    global _be_ui_cache, _be_ui_cache_last_hit
    if cur is None:
        _be_ui_cache_last_hit = False
        return ()
    key = (episode, crop, visual_id)
    if _be_ui_cache is not None and _be_ui_cache['key'] == key:
        _be_ui_cache_last_hit = True
        return _be_ui_cache['buttons']
    _be_ui_cache_last_hit = False
    buttons = be_ui_candidates(cur)
    _be_ui_cache = dict(key=key, buttons=buttons)
    return buttons


def _be_after_view(self, obs, frame, frame_hashes):
    h = self._be_host
    crop = tuple(self.fbox or (0, 0, *frame.size))
    episode = be_production_ui_episode(obs, h)
    visual = be_production_ui_visual_id(obs, self.ctl_vnow, frame_hashes)
    return be_production_ui_candidates(
        self.ctl_vnow, episode=episode, crop=crop, visual_id=visual)


def _be_state_init(self, *args, **kwargs):
    _be_old_state_init(self, *args, **kwargs)
    h = getattr(self._tracker, '_be_host', None)
    self._be_host = h
    self.ui_buttons = tuple(b[:2] for b in h.buttons) if h else ()
    self.unblocked_dirs = h.dirs if h else ()


def _be_grid(self):
    h = self._be_host
    if h is None:
        return ''
    r = h.result
    if r and r['attributable_action_effect'] == 'NO_EFFECT' and getattr(h, '_rotated_seq', None) != r['seq']:
        h.explore = (h.explore+1) % 4; h._rotated_seq = r['seq']
    return 'tap ' + h.DIRECTIONS[h.explore]


def _be_macro(self, cmds):
    h = self._be_host
    if h is None:
        return ''
    if not isinstance(cmds, (list, tuple)) or not 3 <= len(cmds) <= 8:
        raise ValueError('macro requires 3..8 bounded single commands')
    normalized = []
    for cmd in cmds:
        if not isinstance(cmd, str) or len(cmd) > 90 or any(c in cmd for c in '\n;|'):
            raise ValueError('single command required')
        ops = parse_program(cmd)
        if len(ops) != 1 or ops[0]['op'] not in ('tap','click','wait','hold'):
            raise ValueError('tap/click/wait/hold only')
        op = ops[0]
        if (op['op'] == 'tap' and op['n'] != 1) or ('ms' in op and (op['ms'] is None or not 0 <= op['ms'] <= 300)):
            raise ValueError('one tap, at most 300ms')
        normalized.append(fmt_program(ops))
    if h.handoff or h.pending:
        return ''
    if h.macro is None:
        h.macro = dict(commands=normalized, index=0, seq=None, until=h.frame+40*h.grid)
    elif h.macro['commands'] != normalized:
        h.handoff = 'macro changed before completion'
        return ''
    return h.macro['commands'][h.macro['index']]


def _be_request(self, reason):
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('a nonempty handoff reason is required')
    if self._be_host:
        self._be_host.handoff = ' '.join(reason.split())[:180]
    return ''


def _be_new_game(self):
    epoch = getattr(getattr(self, '_be_host', None), 'epoch', -1)+1
    _be_old_new_game(self)
    be_production_ui_cache_clear()
    self._be_host = EvidenceLedger(epoch)
    self._be_obs = None


def _be_observe(self, obs, frame):
    self._be_obs = obs
    h = self._be_host
    self.ctl_track._be_host = h
    cur = frame.crop(self.fbox) if self.fbox else frame
    reduced = cur.reduce(max(1,min(cur.size)//80))
    pixels = _BENP.asarray(reduced.resize((112, 80), Image.Resampling.BILINEAR), dtype=_BENP.int16)
    tracker = self.ctl_track
    t = tracker.me_track()
    player = (t['blob'].x, t['blob'].y, id(t)) if t and t['seen'] == tracker.t else None
    prior_seq = h.result['seq'] if h.result else None
    hashes = be_frame_hashes(obs)
    h.observe(obs, pixels, tuple(self.fbox or (0,0,*frame.size)), player, tracker.shift,
              _be_after_view(self, obs, frame, hashes), hashes)
    if h.result and h.result['seq'] != prior_seq:
        self.ctl_events.append('evidence ' + json.dumps(h.result, separators=(',',':')))


def _be_release(self, W, H, el, skey):
    h = self._be_host
    if self._be_obs is not None and self._be_obs.program_left_s > 0:
        return Action('skip'), 0.0
    reason, h.handoff = h.handoff or 'controller handoff', ''
    old = self.ctl.src if self.ctl else ''
    self._ctl_stop(reason, el, drop=True)
    self.ctl_note = reason + '\n' + h.feedback() + '\nPrevious controller:\n' + old[:1400]
    h.macro = None
    if self.pending_plan is not None:
        self.pending_plan.cancel()
        self.pending_plan = None
        self.convo = CoachConvo()
    self.plan_t = None
    self.mode = 'ctl-handoff'
    self.last_action = '[ctl] handoff: ' + reason
    # Coach starts on the next standard grid via the existing budgeted planner.
    if self.table.has('wait') and 'release_inputs' in self.table.props('wait'):
        return Action('wait', {'duration_ms':50, 'release_inputs':True}), 0.0
    if self.table.has('sequence'):
        return Action('sequence', {'steps':[{'keys':[], 'buttons':[], 'duration_frames':0}]}), 0.0
    self.ctl_note += '\nrelease_unavailable: tool schema has no full release operation'
    h.handoff = 'release unavailable; retain handoff request'
    return Action('skip'), 0.0


def _be_send(self, ops, W, H, el, skey):
    h, obs = self._be_host, self._be_obs
    if obs is not None and (obs.program_left_s > 0 or h.pending):
        return Action('skip')
    command = fmt_program(ops)
    if h.blocked(command):
        h.handoff = 'two calibrated completed NO_EFFECT trials: ' + command
        return self._be_release(W,H,el,skey)[0]
    action = _be_old_send(self,ops,W,H,el,skey)
    if obs is not None:
        h.begin(obs,action,ops,command)
    return action


def _be_plan(self, info, el, refused):
    args = list(_be_old_plan(self,info,el,refused))
    old = ('Menus, puzzles that need thought, idle / clicker and management games: CODE: none '
           '(2048-like merge puzzles are the exception: a controller cycling the keys plays them fast).')
    args[0] = args[0].replace(old,
        'For puzzles, cards, menus and management, first reason about the next bounded interaction. '
        'Use a short state machine through the host interfaces when its observations and transitions are defined. '
        'Request handoff on completion, blocked input or missing evidence. Use CODE: none when no grounded '
        'controller can yet be written; explain the missing observation.')
    args[0] = args[0].replace('(fast real-time games only)', '(all mechanisms; bounded and observation-grounded)')
    args[0] += BE_HELP
    args[2] += '\nCompleted action evidence:\n' + self._be_host.feedback()
    return tuple(args)


def _be_warnings(self, refused, skey):
    return ('Input refused: '+refused+'\n' if refused else '') + self._be_host.feedback()


if os.environ.get('GGA_BORROWED_EYES_CTL') == '1':
    _be_old_state_init = CtlState.__init__
    CtlState.__init__ = _be_state_init
    CtlState.grid_explore_step, CtlState.step_macro, CtlState.request_handoff = _be_grid, _be_macro, _be_request
    _be_old_new_game, _be_old_send, _be_old_plan = QwenAgent._new_game, QwenAgent._send, QwenAgent._plan_request
    QwenAgent._new_game, QwenAgent._send, QwenAgent._plan_request = _be_new_game, _be_send, _be_plan
    QwenAgent._be_observe, QwenAgent._be_release = _be_observe, _be_release
    QwenAgent._warnings = _be_warnings
    QwenAgent._finish = lambda self, entry: None  # uncalibrated pixel thresholds cannot penalize
