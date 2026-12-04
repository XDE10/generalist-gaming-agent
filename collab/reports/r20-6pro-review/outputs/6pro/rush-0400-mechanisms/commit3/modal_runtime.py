"""[提案] Independent modal recovery: calibrated outcomes + fresh semantic corroboration.

No pixel-only game classification, no title matching, no reload or budget reset.
"""
MODAL_HANDOFF = os.environ.get('GGA_DEFEAT_MODAL_HANDOFF', '0') == '1'
MODAL_HELP = '''
Add SCREEN_STATE: PLAYING, MODAL, DEFEAT, or UNKNOWN for the CURRENT screenshot.
Use DEFEAT only for a visible ended run and MODAL only for a blocking dialog.
If uncertain use UNKNOWN. This field is a screen-grounded hint, not proof of failure.
'''


class ModalGate:
    def __init__(self):
        self.armed_epoch = None
        self.armed_frame = -1
        self.count = 0
        self.last_seq = None
        self.hint = None
        self.request = None
        self.previous = None
        self.release_sent = None
        self.cool_until = -1
        self.open_until = -1
        self.reason = ''
        self.request_seq = 0
        self.release_view = None

    def observe(self, host, obs, pixels, crop):
        frame = int(obs.frame)
        if self.previous is not None and self.previous[1] == crop:
            jump = float(EvidenceLedger.mask(self.previous[0], pixels).mean())
            if jump > .45:
                self.armed_epoch, self.armed_frame = host.epoch, frame
                self.count, self.hint = 0, None
        self.previous = pixels.copy(), crop
        if host.epoch != self.armed_epoch or frame-self.armed_frame > 600:
            self.count = 0
        result = host.result
        if result and result['seq'] != self.last_seq:
            self.last_seq = result['seq']
            if (result['scene_epoch'] == self.armed_epoch and result['completed']
                    and result['input_accepted'] and result['attributable_action_effect'] == 'NO_EFFECT'):
                self.count += 1
            else:
                self.count = 0

    def capture_request(self, host, request_elapsed):
        if self.previous is not None:
            pixels, crop = self.previous
            self.request_seq += 1
            self.request = (host.frame, host.epoch, crop, pixels.copy(), request_elapsed, self.request_seq)

    def advice(self, text, host, request_elapsed):
        match = re.search(r'(?m)^SCREEN_STATE:\s*(PLAYING|MODAL|DEFEAT|UNKNOWN)\s*$', text)
        req = self.request
        self.hint = None
        if not match or req is None or self.previous is None:
            return
        frame, epoch, crop, pixels, elapsed, request_seq = req
        current, current_crop = self.previous
        if (match.group(1) in ('MODAL','DEFEAT') and elapsed == request_elapsed and epoch == host.epoch
                and crop == current_crop and 0 <= host.frame-frame <= 100
                and EvidenceLedger.same(pixels,current)):
            self.hint = frame, epoch, match.group(1), crop, pixels, request_seq

    def eligible(self, host, obs):
        return (self.count >= 6 and self.hint is not None and self.hint[1] == host.epoch
                and host.epoch == self.armed_epoch and obs.frame >= self.cool_until
                and 0 <= obs.frame-self.hint[0] <= 100 and self.previous is not None
                and self.hint[3] == self.previous[1]
                and EvidenceLedger.same(self.hint[4], self.previous[0])
                and float(EvidenceLedger.mask(self.hint[4], self.previous[0]).mean()) <= .01
                and obs.program_left_s <= 0
                and host.pending is None)

    def released(self, obs):
        if self.release_sent is None:
            return False
        sent, tool = self.release_sent
        r = obs.last_action or {}
        received, effective = r.get('received_frame'), r.get('frame')
        ok = (EvidenceLedger.accepted(r) and r.get('tool') == tool
              and isinstance(received,int) and isinstance(effective,int)
              and sent <= received < effective == obs.frame
              and effective == (received//4+1)*4
              and not obs.held.get('keys') and not obs.held.get('buttons')
              and obs.program_left_s <= 0)
        if not ok:
            self.release_sent = None
            self.reason = 'release acknowledgement missing; no restart probe'
        return ok


def _md_host(agent):
    return getattr(agent, '_be_host', None) or agent._modal_evidence


def _md_same_release_view(gate, obs):
    if gate.release_view is None:
        return False
    reference, crop = gate.release_view
    frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
    if crop[2] > frame.size[0] or crop[3] > frame.size[1]:
        return False
    current = np.asarray(frame.crop(crop).resize((112,80),Image.Resampling.BILINEAR),dtype=np.int16)
    return (EvidenceLedger.same(reference,current)
            and float(EvidenceLedger.mask(reference,current).mean()) <= .01)


def _md_new_game(self):
    _md_old_new_game(self)
    self._modal_evidence = EvidenceLedger()
    self._modal_gate = ModalGate()
    self._modal_obs = None


def _md_observe(self, obs, frame):
    self._modal_obs = obs
    host = _md_host(self)
    cur = frame.crop(self.fbox) if self.fbox else frame
    pixels = np.asarray(cur.resize((112,80),Image.Resampling.BILINEAR),dtype=np.int16)
    crop = tuple(self.fbox or (0,0,*frame.size))
    if not hasattr(self, '_be_host'):
        tracker = self.ctl_track
        t = tracker.me_track()
        player = (t['blob'].x,t['blob'].y,id(t)) if t and t['seen']==tracker.t else None
        host.observe(obs,pixels,crop,player,tracker.shift,frame_hashes=be_frame_hashes(obs))
    self._modal_gate.observe(host,obs,pixels,crop)


def _md_send(self, ops, W, H, el, skey):
    obs = self._modal_obs
    host = _md_host(self)
    if obs is not None and (obs.program_left_s > 0 or host.pending is not None):
        return Action('skip')
    action = _md_old_send(self,ops,W,H,el,skey)
    if not hasattr(self,'_be_host') and obs is not None:
        host.begin(obs,action,ops,fmt_program(ops))
    return action


def _md_plan(self, info, el, refused):
    self._modal_gate.capture_request(_md_host(self),el)
    args = list(_md_old_plan(self,info,el,refused))
    args[0] += MODAL_HELP
    return tuple(args)


def _md_advice(self, out, el):
    _md_old_advice(self,out,el)
    self._modal_gate.advice(out,_md_host(self),el)


if MODAL_HANDOFF:
    _md_old_new_game, _md_old_send = QwenAgent._new_game, QwenAgent._send
    _md_old_plan, _md_old_advice = QwenAgent._plan_request, QwenAgent._read_advice
    QwenAgent._new_game, QwenAgent._send = _md_new_game, _md_send
    QwenAgent._plan_request, QwenAgent._read_advice = _md_plan, _md_advice
    QwenAgent._modal_observe = _md_observe
