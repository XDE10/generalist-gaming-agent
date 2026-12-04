"""R21 independent causal repairs; exact baseline AST-node anchors, no asset reads."""
import ast
import hashlib

REPLACEMENTS = {
    'EvidenceLedger': {
        "sha256": 'ed2eb76a12a6f0cc0a8bfbd7cf45399c7490cf2bc6ee6c64148d335dd53ee7b3',
        "source": r'''class EvidenceLedger:
    DIRECTIONS = ("ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft")

    def __init__(self, epoch=0):
        self.epoch, self.seq, self.grid, self.frame = epoch, 0, 4, -1
        self.crop = self.previous = self.pending = None
        self.idle, self.baselines = _BEDeque(maxlen=18), _BEDeque(maxlen=48)
        self.bad, self.cooling = {}, {}
        self.dirs, self.buttons = (), ()
        self.result, self.handoff, self.macro = None, "", None
        self.explore = 0
        self._release_bucket = -1
        self._external_epoch = None
        self._hashes = {}
        self._hash_conflicts = set()
        self.no_effect_streak = 0
        self._missing_trial = None
        self._calibration = None
        self._last_calibration = -1000000000
        self.calibration_log = []
        self.decision_gaps = 0

    @staticmethod
    def mask(a, b):
        if a.shape == b.shape:
            if a is b or _BENP.array_equal(a, b):
                return _BENP.zeros(a.shape[:2], dtype=bool)
        if a.dtype == _BENP.int16 and b.dtype == _BENP.int16:
            delta = _BENP.abs(a - b)
        else:
            delta = _BENP.abs(a.astype(_BENP.int16, copy=False) - b.astype(_BENP.int16, copy=False))
        return _BENP.maximum(_BENP.maximum(delta[:, :, 0], delta[:, :, 1]), delta[:, :, 2]) > 16

    @staticmethod
    def same(a, b):
        if a.shape != b.shape:
            return False
        if a is b or _BENP.array_equal(a, b):
            return True
        if a.dtype == _BENP.int16 and b.dtype == _BENP.int16:
            return float(_BENP.abs(a - b).mean()) <= 2
        delta = _BENP.abs(a.astype(_BENP.int16, copy=False) - b.astype(_BENP.int16, copy=False))
        return float(delta.mean()) <= 2

    @staticmethod
    def accepted(receipt):
        # SDK game.py:_resolve omits dropped when empty; normalize that schema.
        return (receipt.get("ok") is True and receipt.get("dropped", []) == []
                and not receipt.get("notice") and not receipt.get("replaced") and not receipt.get("error"))

    def invalidate(self, reason, *, bump=True, preserve_scene=False):
        if self.pending:
            self.finish("INSUFFICIENT_EVIDENCE", reason, False)
        self.idle.clear()
        self.previous = None
        self._calibration = None
        self._missing_trial = None
        if not preserve_scene:
            if bump:
                self.epoch += 1
            self.baselines.clear()
            self.bad.clear(); self.cooling.clear(); self.dirs = ()
            self._hashes.clear(); self._hash_conflicts.clear()
            self.no_effect_streak = 0
            self._last_calibration = -1000000000
            if "_r4_reset_host" in globals():
                _r4_reset_host(self)
        if self.macro:
            self.handoff = "macro interrupted: " + reason
            self.macro = None

    def begin(self, obs, action, ops, command, *, calibration=False):
        if action.tool == "skip":
            return
        if self.pending:
            self.invalidate("overlapping host action")
        self.seq += 1
        neutral = bool(ops) and all(o["op"] == "wait" for o in ops)
        self.pending = dict(seq=self.seq, sent=int(obs.frame), tool=action.tool,
                            command=command, ops=ops, epoch=self.epoch, crop=self.crop,
                            start=None, before=None, player=None, shift=[0., 0.], neutral=neutral,
                            calibration=calibration, fps=int(obs.info.get("fps", 20)),
                            action_identity=_be_action_identity(action),
                            representation_complete=_be_representation_complete(action, ops, int(obs.info.get("fps",20))))
        if self.macro:
            self.macro["seq"] = self.seq
        self.idle.clear()
        if "_r4_bind_sent" in globals():
            _r4_bind_sent(self, self.pending)
        return self.seq

    def finish(self, state, reason, completed, visual=None, net=None):
        p = self.pending
        self.pending = None; self.idle.clear()
        if p is None:
            return None
        self.result = dict(seq=p["seq"], scene_epoch=p["epoch"], crop_box=p["crop"],
                           sent_frame=p["sent"], effective_frame=p["start"], end_frame=self.frame,
                           input_accepted=p["start"] is not None, visual_response=visual,
                           attributable_action_effect=state, score_or_progress_delta=None,
                           completed=completed, command=p["command"], reason=reason, net_pixels=net,
                           action_identity=p.get("action_identity"),
                           calibration=bool(p.get("calibration")))
        if p['start'] is not None:
            expected = self.frame-p['start']+1
            present = sum(f in self._hashes for f in range(p['start'],self.frame+1))
            self.result['frame_coverage'] = dict(expected=expected,present=present,
                                                 full=present==expected)
        else:
            self.result['frame_coverage'] = None
        if state != "EFFECT":
            self.dirs = ()
        key = p["command"]
        if state == "NO_EFFECT" and not (completed and p["start"] is not None
                and self.result["frame_coverage"] and self.result["frame_coverage"]["full"]
                and p["epoch"] == self.epoch and p["crop"] == self.crop
                and p.get("representation_complete", True)):
            state = self.result["attributable_action_effect"] = "INSUFFICIENT_EVIDENCE"
            self.result["reason"] = "negative evidence lacks complete accepted action binding"
        if state == "NO_EFFECT":
            self.no_effect_streak += 1
            if self.no_effect_streak == 6:
                self.handoff = "six completed attributable NO_EFFECT actions"
            self.bad[key] = self.bad.get(key, 0) + 1
            if self.bad[key] >= 2 and p.get("cycle_kind") != "shop" and len(p["ops"]) == 1 and p["ops"][0]["op"] == "click":
                x, y = p["ops"][0]["xy"]
                self.cooling[(x//35, y//35)] = self.frame + 10*self.grid
        elif state == "EFFECT":
            self.no_effect_streak = 0
            self.bad.pop(key, None)
        # Unknown neither creates nor erases a verified negative count.
        self._calibration_result(p, self.result)
        if self.macro and self.macro.get("seq") == p["seq"]:
            if not completed or state == "NO_EFFECT":
                self.handoff = "macro blocked/uncertain: " + reason
                self.macro = None
            else:
                self.macro["index"] += 1
                if self.macro["index"] >= len(self.macro["commands"]):
                    self.handoff = "macro completed"
                    self.macro = None
        return self.result

    def _window(self, first, last):
        hashes = [self._hashes.get(f) for f in range(first,last+1)]
        return bool(hashes) and all(hashes), bool(hashes) and all(hashes) and len(set(hashes)) == 1

    def observe(self, obs, pixels, crop, player=None, shift=(0., 0., 0.), buttons=(), frame_hashes=None):
        now = int(obs.frame); self.grid = int(obs.info.get("grid_frames", 4))
        self.frame = now; old = self.previous; receipt = obs.last_action or {}
        external_epoch = (obs.info.get('scene_epoch'), obs.info.get('reset_epoch'))
        if self._external_epoch is not None and external_epoch != self._external_epoch:
            self.invalidate('explicit epoch boundary'); old = None
        self._external_epoch = external_epoch
        bucket = now//(30*self.grid)
        if bucket != self._release_bucket:
            self.cooling.clear(); self.bad.clear(); self._release_bucket = bucket
        self.cooling = {k:v for k,v in self.cooling.items() if v > now}
        if old and (crop != self.crop or now <= old[0]
                    or self.mask(old[1], pixels).sum() > .45 * (pixels.shape[0] * pixels.shape[1])):
            self.invalidate("scene/crop boundary")
            old = None
        elif old and now-old[0] != self.grid:
            self.decision_gaps += max(0, (now-old[0])//max(1,self.grid)-1)
            self.invalidate("decision-grid gap: pending window discarded", bump=False, preserve_scene=True)
            old = None
        self.crop = crop
        for f,v in (frame_hashes or {}).items():
            f = int(f)
            if not now-30*self.grid <= f <= now: continue
            if not v or (f in self._hashes and self._hashes[f] != v):
                self._hash_conflicts.add(f); self._hashes.pop(f,None)
            elif f not in self._hash_conflicts:
                self._hashes[f] = str(v)
        self._hashes = {f:v for f,v in self._hashes.items() if now-30*self.grid <= f <= now}
        self._hash_conflicts = {f for f in self._hash_conflicts if now-30*self.grid <= f <= now}
        p = self.pending
        if p:
            if not _be_receipt_identity_matches(p, receipt):
                self.finish("INSUFFICIENT_EVIDENCE", "explicit receipt action mismatch", False)
            elif p["epoch"] != self.epoch or p["crop"] != crop or not self.accepted(receipt):
                self.finish("INSUFFICIENT_EVIDENCE", "receipt or view mismatch", False)
            elif p["start"] is None:
                received, start = receipt.get("received_frame"), receipt.get("frame")
                exact = (type(received) is int and type(start) is int
                         and p["sent"] <= received < start == now
                         and start == (received//self.grid+1)*self.grid
                         and receipt.get("tool") == p["tool"])
                if exact:
                    p.update(start=start, before=pixels.copy(), player=player)
                else:
                    self.finish("INSUFFICIENT_EVIDENCE", "no unique effective-frame receipt", False)
            else:
                if receipt.get("tool") != "skip" and receipt.get("frame") != p["start"]:
                    self.finish("INSUFFICIENT_EVIDENCE", "another input owns the interval", False)
                elif now > p["start"]:
                    if shift[2] >= .5:
                        p["shift"][0] += shift[0]; p["shift"][1] += shift[1]
                    if obs.program_left_s <= 0:
                        if obs.held.get("keys") or obs.held.get("buttons"):
                            self.finish("INSUFFICIENT_EVIDENCE", "input is still held", False)
                        else:
                            self._classify(p, pixels, player, now-p["start"])
        elif (self.accepted(receipt) and receipt.get("tool") in ("skip", "wait")
              and not obs.held.get("keys") and not obs.held.get("buttons") and obs.program_left_s == 0):
            for at, a in self.idle:
                if now-at <= 12*self.grid:
                    self.baselines.append((at, now, a, pixels.copy(), self.epoch, crop, self._window(at,now)[1]))
            self.idle.append((now, pixels.copy()))
        else:
            self.idle.clear()
        self.previous = (now, pixels.copy())
        self.baselines = _BEDeque((b for b in self.baselines if now-b[1] <= 30*self.grid), maxlen=48)
        if self.macro and now > self.macro["until"]:
            self.macro = None; self.handoff = "macro TTL expired"
        self.buttons = tuple(b for b in buttons if not any(
            max(abs(b[0]//35-k[0]), abs(b[1]//35-k[1])) <= 1 for k in self.cooling))
        return self.result

    def _classify(self, p, pixels, player, duration):
        self.dirs = ()
        changed = self.mask(p["before"], pixels)
        visual = int(changed.sum())
        covered, static_window = self._window(p['start'],self.frame)
        if not covered:
            return self.finish("INSUFFICIENT_EVIDENCE", "missing continuous 20FPS window frames", True, visual)
        if not p.get("representation_complete", True):
            return self.finish("INSUFFICIENT_EVIDENCE", "compiled action only partially represents requested command", True, visual)
        if p.get("neutral"):
            self.baselines.append((p["start"], self.frame, p["before"], pixels.copy(), self.epoch, self.crop,
                                   self._window(p["start"],self.frame)[1]))
            return self.finish("INSUFFICIENT_EVIDENCE", "neutral calibration, not a tested action", True, visual)
        covered, static_window = self._window(p['start'],self.frame)
        if not covered:
            return self.finish("INSUFFICIENT_EVIDENCE", "missing continuous 20FPS window frames", True, visual)
        candidates = [b for b in self.baselines if b[4:6] == (self.epoch, self.crop) and b[6]
                      and self.frame-b[1] <= 30*self.grid and b[1] < p["start"]
                      and b[1]-b[0] == duration and self.same(b[2], p["before"])]
        pair = next(((a,b) for a in candidates for b in candidates if a[1] < b[0]), None)
        if pair is None or len(p["ops"]) != 1:
            return self.finish("INSUFFICIENT_EVIDENCE", "missing independent background or mixed actions",
                               True, visual)
        background = self.mask(pair[0][2], pair[0][3]) | self.mask(pair[1][2], pair[1][3])
        net = int((changed & ~background).sum())
        if background.any():
            return self.finish("INSUFFICIENT_EVIDENCE", "dynamic baseline cannot mask an action", True, visual, net)
        op = p["ops"][0]; before_player = p["player"]
        key = op.get("key") if op["op"] == "tap" else None
        if key in self.DIRECTIONS and player and before_player and player[2] == before_player[2]:
            dx = player[0]-before_player[0]-p["shift"][0]
            dy = player[1]-before_player[1]-p["shift"][1]
            ux, uy = ((0,-1),(1,0),(0,1),(-1,0))[self.DIRECTIONS.index(key)]
            height,width = changed.shape
            px0,py0 = before_player[0]*width/1000,before_player[1]*height/1000
            px1,py1 = player[0]*width/1000,player[1]*height/1000
            x0,x1 = max(0,int(min(px0,px1))-2),min(width,int(max(px0,px1))+3)
            y0,y1 = max(0,int(min(py0,py1))-2),min(height,int(max(py0,py1))+3)
            local_witness = bool((changed & ~background)[y0:y1,x0:x1].any())
            if dx*ux+dy*uy >= 6 and abs(dx*uy-dy*ux) <= 3 and net and local_witness:
                self.dirs = (key,)
                return self.finish("EFFECT", "aligned tracked-object displacement above neutral baseline",
                                   True, visual, net)
        if net == 0 and static_window:
            return self.finish("NO_EFFECT", "complete raw-frame window unchanged after two static neutral windows",
                               True, visual, net)
        return self.finish("INSUFFICIENT_EVIDENCE", "visual change without attributable state witness",
                           True, visual, net)

    def _calibration_result(self, pending, result):
        plan = self._calibration
        if pending.get("calibration"):
            full = bool(result.get("frame_coverage") and result["frame_coverage"]["full"])
            start, end = result.get("effective_frame"), result.get("end_frame")
            valid = bool(plan and result["completed"] and result["input_accepted"] and full
                         and plan["epoch"] == self.epoch and plan["crop"] == self.crop
                         and start is not None and end-start == plan["duration"]
                         and end <= plan["until"]
                         and (plan["last_end"] is None or start > plan["last_end"]))
            self.calibration_log.append(dict(start=start, end=end, valid=valid, full=full,
                                              seq=result["seq"], epoch=self.epoch, crop=self.crop))
            del self.calibration_log[:-16]
            if valid:
                plan["remaining"] -= 1
                plan["last_end"] = end
                if plan["remaining"] <= 0:
                    self._calibration = None
            else:
                self._calibration = None
            return
        if (result["attributable_action_effect"] != "INSUFFICIENT_EVIDENCE"
                or result["reason"] != "missing independent background or mixed actions"
                or not result["completed"] or not result["input_accepted"]
                or len(pending["ops"]) != 1 or pending.get("neutral")):
            if not pending.get("neutral"):
                self._missing_trial = None
            return
        op = pending["ops"][0]
        short = (op["op"] == "click" or (op["op"] == "tap" and op.get("n",1) == 1)
                 or (op["op"] == "hold" and op.get("ms") is not None and 0 < op["ms"] <= 300))
        duration = self.frame-pending["start"]
        fps = max(1,pending.get("fps",20))
        if (not short or duration <= 0 or duration*1000 > 300*fps
                or (result.get("visual_response") or 0) > .02*pending["before"].shape[0]*pending["before"].shape[1]):
            self._missing_trial = None
            return
        key = (pending["command"], self.epoch, self.crop, duration)
        prior = self._missing_trial
        count = prior[1]+1 if prior and prior[0] == key and self.frame-prior[2] <= 15*self.grid else 1
        self._missing_trial = (key,count,self.frame)
        if count >= 2 and self._calibration is None and self.frame-self._last_calibration >= 30*self.grid:
            self._last_calibration = self.frame
            self._calibration = dict(remaining=2,duration=duration,fps=fps,last_end=None,
                                     epoch=self.epoch,crop=self.crop,until=self.frame+12*self.grid)
            self._missing_trial = None

    def calibration_command(self):
        plan = self._calibration
        if plan is None or self.pending is not None or self.handoff:
            return None
        earliest_end = self.frame + plan["remaining"]*(self.grid+plan["duration"])
        if (plan["epoch"] != self.epoch or plan["crop"] != self.crop or earliest_end > plan["until"]):
            self._calibration = None
            return None
        return "wait %d" % ((plan["duration"]*1000+plan["fps"]-1)//plan["fps"])

    def blocked(self, command):
        return self.bad.get(command, 0) >= 2

    def feedback(self):
        if not self.result:
            return "No completed attributable-action window yet."
        r = self.result
        return (f"Action {r['command']!r}; seq {r['seq']}; epoch {r['scene_epoch']}; "
                f"receipt {r['effective_frame']}; end {r['end_frame']}; "
                f"{r['attributable_action_effect']}: {r['reason']}. "
                "NO_EFFECT concerns observable state only; hidden progress is unknown. "
                "For repeated verified failure, revise the controller's assumption and next bounded action.")''',
    },
    '_be_send': {
        "sha256": '26375456f3f877a820ca245be151b470c4b03bdd291cb9565b72b72dc1fe5b51',
        "source": r'''def _be_send(self, ops, W, H, el, skey):
    h, obs = self._be_host, self._be_obs
    left = committed_left_s(self,obs) if obs is not None and "committed_left_s" in globals() else (obs.program_left_s if obs is not None else 0)
    if obs is not None and left > 0:
        return Action("skip")
    if h.pending:
        replaceable = (obs is not None and "is_open_tail_replaceable" in globals()
                       and is_open_tail_replaceable(self,obs))
        if not replaceable:
            return Action("skip")
        h.finish("INSUFFICIENT_EVIDENCE","replaced accepted open hold tail",False)
    if h.handoff:
        return self._be_release(W,H,el,skey)[0]
    command = fmt_program(ops)
    calibration_command = h.calibration_command()
    if calibration_command:
        ops = parse_program(calibration_command)
        command = fmt_program(ops)
        h._r4_proposal = None
    action = _be_old_send(self,ops,W,H,el,skey)
    if obs is not None:
        h.begin(obs,action,ops,command,calibration=bool(calibration_command))
    if calibration_command and action.tool == "skip":
        h._calibration = None
    return action''',
    },
    '_r4_settled_effect': {
        "sha256": '09dbe66c769662cb3f46baa90fc2776c08c8a86538a637e14df39d39d2fb8ff9',
        "source": r'''def _r4_settled_effect(h, expect_cmd, expect_seq, state=None):
    if h is None or not expect_cmd:
        return "unresolved"
    if expect_seq is None:
        return "unsent"
    p = getattr(h,"pending",None)
    if p and p.get("seq") == expect_seq:
        return "wait"
    r = getattr(h,"result",None)
    if (not isinstance(r,dict) or r.get("command") != expect_cmd or r.get("seq") != expect_seq
            or r.get("scene_epoch") != h.epoch):
        return "unresolved"
    if state and (r.get("scene_epoch") != state.get("sent_epoch")
                  or r.get("crop_box") != state.get("sent_crop")):
        return "unresolved"
    if r.get("input_accepted") is not True:
        return "rejected"
    if not r.get("completed"):
        return "insufficient"
    return {"EFFECT":"effect","NO_EFFECT":"no_effect",
            "INSUFFICIENT_EVIDENCE":"insufficient"}.get(r.get("attributable_action_effect"),"unresolved")''',
    },
    '_r4_record_send': {
        "sha256": '098c5bc30a2db0788a13bddca139ef394d77eb9917959cdd3db082b5737ae6e2',
        "source": r'''def _r4_record_send(h, st, cmd):
    # A returned string is a proposal. Only EvidenceLedger.begin binds actual send.
    st["last_cmd"],st["last_seq"] = cmd,None
    st["after_seq"] = h.seq
    st["proposed_at"] = h.frame
    h._r4_proposal = dict(state=st,command=cmd,after_seq=h.seq,epoch=h.epoch,crop=h.crop)''',
    },
    'pair_interact_cycle': {
        "sha256": '331d32326c0935fbe445bd76c8787c3db94eea1b5d539f2240e594c5de68432e',
        "source": r'''def pair_interact_cycle(self, sources=None, targets=None, end_btn=None, use_drag=False):
    h = getattr(self,"_be_host",None)
    if h is None or h.handoff or h.pending:
        return ""
    st = _r4_bucket(h,"pair")
    phase = st.get("phase","source")
    if st.get("last_cmd"):
        seq = st.get("last_seq")
        gate = _r4_settled_effect(h,st["last_cmd"],seq,st)
        if gate == "wait":
            return ""
        r = h.result if isinstance(h.result,dict) else {}
        accepted_complete = bool(r.get("input_accepted") is True and r.get("completed")
                                 and gate in ("effect","no_effect","insufficient"))
        if phase == "source" and accepted_complete:
            _r4_clear_pending(st,"target")
        elif phase in ("target","drag") and gate == "effect":
            st["target_success_seq"] = seq
            if _r4_is_point(end_btn):
                _r4_clear_pending(st,"end")
            else:
                _r4_pair_finished(st)
        else:
            _r4_pair_finished(st,attempted=gate != "unsent")
        phase = st.get("phase","source")
    if phase == "target":
        frozen = st.get("pair")
        if not frozen:
            _r4_pair_finished(st)
            return ""
        cmd = _r4_click_cmd(*frozen[1])
        _r4_record_send(h,st,cmd)
        return cmd
    if phase == "end":
        if (not _r4_is_point(end_btn) or st.get("target_success_seq") is None
                or st.get("end_sent_for") == st.get("target_success_seq")):
            _r4_pair_finished(st)
            return ""
        cmd = _r4_click_cmd(*end_btn)
        _r4_record_send(h,st,cmd)
        return cmd
    buttons = tuple(getattr(self,"ui_buttons",()) or ())
    srcs = _r4_resolve_role(sources,buttons,"source")
    tgts = _r4_resolve_role(targets,buttons,"target")
    if sources is None and targets is None and _r4_board_shaped_defaults(buttons):
        choices = _r4_grid_adjacent_edges(buttons)
    elif sources is not None and targets is not None and _r4_overlap_same_grid(srcs,tgts):
        choices = _r4_explicit_adjacent_edges(srcs,tgts)
    else:
        choices = [(s,t) for s in srcs for t in tgts if s != t][:_R4_MAX_UI*_R4_MAX_UI]
    if not choices:
        return ""
    tried = set(st.get("attempted",()))
    available = [p for p in choices if p not in tried]
    if not available:
        h.handoff = "r4 pair completed one candidate sweep"
        return ""
    (sx,sy),(tx,ty) = available[0]
    st["pair"] = ((sx,sy),(tx,ty))
    st["pair_tx"],st["pair_ty"] = tx,ty
    if use_drag and _r4_drag_supported():
        cmd = "drag %d %d %d %d" % (sx,sy,tx,ty)
        parsed = parse_program(cmd)
        if len(parsed)==1 and parsed[0].get("op")=="drag":
            st["phase"] = "drag"
            cmd=fmt_program(parsed)
            _r4_record_send(h,st,cmd)
            return cmd
    st["phase"] = "source"
    cmd = _r4_click_cmd(sx,sy)
    _r4_record_send(h,st,cmd)
    return cmd''',
    },
    'work_and_shop_cycle': {
        "sha256": 'f8ed135fff26273841f00862ba3c0c0c2b3817ced16b627a544d5c98b75ebee2',
        "source": r'''def work_and_shop_cycle(self, primary_cmd, shop_buttons=None, work_burst=8):
    h = getattr(self,"_be_host",None)
    if h is None or h.handoff or h.pending or not isinstance(primary_cmd,str):
        return ""
    try:
        ops=parse_program(primary_cmd)
        if len(ops)!=1 or ops[0]["op"] not in ("tap","click","clicks","wait","hold"):
            return ""
        if ops[0]["op"]=="clicks" and not 1<=ops[0].get("n",0)<=20:
            return ""
        burst=max(1,min(int(work_burst),8))
        command=fmt_program(ops)
    except (TypeError,ValueError,OverflowError,KeyError):
        return ""
    ui=tuple(getattr(self,"ui_buttons",()) or ())
    shops=_r4_shop_points(shop_buttons,ui)
    st=_r4_bucket(h,"shop")
    now=int(h.frame); grid=max(1,int(h.grid or 4))
    cd={k:v for k,v in (getattr(h,"_r4_shop_cd",{}) or {}).items() if v>now}
    _r4_shop_cooldown_touch(self,h,cd)
    if st.get("last_cmd"):
        last_cmd,phase=st["last_cmd"],st.get("phase")
        gate=_r4_settled_effect(h,last_cmd,st.get("last_seq"),st)
        if gate=="wait":
            return ""
        _r4_clear_pending(st,phase)
        if phase=="shop":
            st["shop_i"]=st.get("shop_i",0)+1
            if gate=="no_effect":
                cd[last_cmd]=now+_R4_SHOP_COOLDOWN_GRIDS*grid
                _r4_shop_cooldown_touch(self,h,cd)
            if gate in ("effect","no_effect"):
                st["work_left"]=burst
                st["phase"]="work"
            # Unknown only rotates the poll cursor. It never starts a cooldown.
    if st.get("primary")!=command:
        st["primary"],st["work_left"],st["phase"]=command,burst,"work"
    if st.get("work_left") is None:
        st["work_left"],st["phase"]=burst,"work"
    if st.get("phase")=="work" and st["work_left"]>0:
        _r4_record_send(h,st,command)
        return command
    if shops:
        index,cmd=_r4_next_shop(shops,st.get("shop_i",0)%len(shops),cd,now)
        if cmd is not None:
            st["shop_i"],st["phase"]=index,"shop"
            _r4_record_send(h,st,cmd)
            return cmd
    st["work_left"],st["phase"]=burst,"work"
    _r4_record_send(h,st,command)
    return command''',
    },
    '_r4_reset_host': {
        "sha256": '637a83c6099c2fe884fc60799baecc8ccf412e949aa35c9360e93eff68bd37fd',
        "source": r'''def _r4_reset_host(h):
    if h is None:
        return
    h._r4 = None
    if hasattr(h, "_r4_shop_cd"):
        h._r4_shop_cd.clear()
    h._r4_proposal = None''',
    },
    '_r4_int': {
        "sha256": '1f7769fedff61453d84ee248fa167cf5d56aac1cfa07c72d01accc03c814974f',
        "source": r'''def _r4_int(v, default=None):
    if isinstance(v,bool):
        return default
    try:
        return int(round(float(v)))
    except (TypeError,ValueError,OverflowError):
        return default''',
    },
    '_r4_norm_buttons': {
        "sha256": '13256caabe8cac3434adb552826c995cf2d38de4b4997e47d13d0904b2cdf642',
        "source": r'''def _r4_norm_buttons(buttons):
    if not isinstance(buttons,(list,tuple)):
        return []
    out=[]
    for b in buttons[:_R4_MAX_UI]:
        if not isinstance(b,(list,tuple)) or len(b)<2:
            continue
        x,y=_r4_int(b[0]),_r4_int(b[1])
        if x is not None and y is not None and 0<=x<=999 and 0<=y<=999:
            out.append((x,y))
    return sorted(set(out),key=lambda p:(p[1],p[0]))''',
    },
    '_r4_expand_spec': {
        "sha256": '1b18315a6dc24a415904aa731e9b3ecc65d72a171aa73c8605cfb8fda2d19119',
        "source": r'''def _r4_expand_spec(spec, buttons):
    if _r4_yband(spec) is not None or _r4_is_point(spec):
        spec=(spec,)
    if not isinstance(spec,(list,tuple)):
        return []
    out=[]
    for item in spec[:_R4_MAX_UI]:
        if _r4_is_point(item):
            points=[(_r4_int(item[0]),_r4_int(item[1]))]
        else:
            band=_r4_yband(item)
            points=[p for p in _r4_norm_buttons(buttons) if band[0]<=p[1]<=band[1]] if band else []
        for point in points:
            if point not in out:
                out.append(point)
            if len(out)>=_R4_MAX_UI:
                return out
    return out''',
    },
    '_r4_shop_points': {
        "sha256": '3bb8fb2fdac10e319a047f4e5be2741caef19d9d370f664034e245f23618f0b6',
        "source": r'''def _r4_shop_points(shop_buttons, ui_buttons):
    if shop_buttons is None:
        return _r4_norm_buttons(ui_buttons)
    return _r4_expand_spec(shop_buttons,ui_buttons)''',
    },
    '_r4_is_yband': {
        "sha256": '3996bc1bb805d97381d8d88d678165955935f79260486602aa541b00a6cc2757',
        "source": r'''def _r4_is_yband(item):
    return _r4_yband(item) is not None''',
    },
    '_r4_grid_cell_key': {
        "sha256": '4fc9530dc886cad36390697e4659eb54f0ae43ecefde3e38f37d84df9ba65642',
        "source": r'''def _r4_grid_cell_key(p, origin=(0,0)):
    return ((p[0]-origin[0])//_R4_GRID_CELL,(p[1]-origin[1])//_R4_GRID_CELL)''',
    },
    '_r4_grid_by_cell': {
        "sha256": '5db9812073701080f0bdd71bebbcc995f34e0cdc4c88603bc99d526cbf399e97',
        "source": r'''def _r4_grid_by_cell(pts):
    if not pts:
        return {}
    origin=(min(p[0] for p in pts),min(p[1] for p in pts))
    buckets={}
    for point in pts:
        buckets.setdefault(_r4_grid_cell_key(point,origin),[]).append(point)
    return {cell:min(points,key=lambda p:(p[0]-origin[0]-(cell[0]+.5)*_R4_GRID_CELL)**2
                     +(p[1]-origin[1]-(cell[1]+.5)*_R4_GRID_CELL)**2)
            for cell,points in buckets.items()}''',
    },
    '_r4_grid_points_adjacent': {
        "sha256": 'fa4a8818165c44ebea9fb14f9ca9dff75c5a6dac13ff56df7ea2f22073d6fd20',
        "source": r'''def _r4_grid_points_adjacent(a, b, origin=(0,0)):
    ca,cb=_r4_grid_cell_key(a,origin),_r4_grid_cell_key(b,origin)
    return abs(ca[0]-cb[0])+abs(ca[1]-cb[1])==1''',
    },
    '_r4_board_shaped_defaults': {
        "sha256": '3468f34a075d70698b754514e7db2c0cedfcd589f1769bd44c03e3719b266e74',
        "source": r'''def _r4_board_shaped_defaults(buttons):
    # No absolute screen band implies a game role. With no explicit role
    # selectors, use the same bounded geometric pairs at every screen position.
    return len(_r4_norm_buttons(buttons))>=2''',
    },
    '_r4_overlap_same_grid': {
        "sha256": '5f27d353a559b183636ad62d09aa9e8437c7b0ed22b22aed6927abc0a37a87a2',
        "source": r'''def _r4_overlap_same_grid(srcs, tgts):
    if not srcs or not tgts:
        return False
    points=srcs+tgts
    origin=(min(p[0] for p in points),min(p[1] for p in points))
    return bool({_r4_grid_cell_key(p,origin) for p in srcs}
                & {_r4_grid_cell_key(p,origin) for p in tgts})''',
    },
    '_r4_explicit_adjacent_edges': {
        "sha256": 'be20d7c56e64171db46403e2b01104605fe45936387c2b8d6566348b2d1ce656',
        "source": r'''def _r4_explicit_adjacent_edges(srcs, tgts):
    if not srcs or not tgts:
        return []
    points=srcs+tgts
    origin=(min(p[0] for p in points),min(p[1] for p in points))
    edges, seen = [], set()
    for s in srcs:
        for t in tgts:
            if s == t or not _r4_grid_points_adjacent(s, t, origin):
                continue
            pair = (s, t)
            if pair in seen:
                continue
            seen.add(pair)
            edges.append(pair)
            if len(edges) >= _R4_MAX_UI:
                return edges
    return edges''',
    },
    '_r4_default_sources': {
        "sha256": '97aa60bec504ec2a657b08e025a97a608c9512087d4979b43833ca23b74cd83f',
        "source": r'''def _r4_default_sources(buttons):
    edges=_r4_grid_adjacent_edges(buttons)
    return [edge[0] for edge in edges]''',
    },
    '_r4_default_targets': {
        "sha256": '9e952eacdda48083f2c02a1ac398c5adb9d77e5dbb8e7eb0a282650f1a00613d',
        "source": r'''def _r4_default_targets(buttons):
    edges=_r4_grid_adjacent_edges(buttons)
    return [edge[1] for edge in edges]''',
    },
    '_r4_resolve_role': {
        "sha256": '966b6c0f587f3f19356e5ac7deabcfe04e1f19fb8569d777f182903395174fe5',
        "source": r'''def _r4_resolve_role(spec, buttons, role):
    if spec is not None:
        out = _r4_expand_spec(spec, buttons)
        return out if out else []
    if role == "source":
        return _r4_default_sources(buttons)
    return _r4_default_targets(buttons)''',
    },
    '_R4_BE_HELP': {
        "sha256": '6c5c437bd7ad1724d12c4021ad64c7a9550fb26f2dbe7f7f359fa8635e2ee6a0',
        "source": r'''_R4_BE_HELP = """
r4 host cycles (GGA_EYES_R4=1, bounded, one proposal per call):
s.pair_interact_cycle(sources=None, targets=None, end_btn=None, use_drag=False):
  Ordinary (x,y) points keep point semantics on the 0..999 screenshot grid.
  Select visible candidates in a y band explicitly: {"yband":[lo,hi]} or ("yband",lo,hi).
  A list/tuple of these selectors is accepted; empty explicit selectors select no points.
  Without role selectors, use bounded geometric pairs; screen height never implies a game role.
  A returned command is only a proposal. Host send/receipt binds its command, sequence, epoch and crop.
  Unknowns advance without negative penalties; end_btn requires this target/drag's confirmed EFFECT.
s.work_and_shop_cycle(primary_cmd, shop_buttons=None, work_burst=8):
  Work counts only actual emitted operations; clicks allows 1..20.
  Unknown shops poll onward; confirmed NO_EFFECT cools only that exact point for 15 decision grids.
An exhausted pair sweep hands back explicitly. Empty candidates produce no click or negative evidence.
"""''',
    },
}


HELPERS = r'''def _be_action_identity(action):
    payload = next((getattr(action,name) for name in ("arguments","payload","params","args")
                    if isinstance(getattr(action,name,None),dict)), {})
    return dict(tool=action.tool, params=json.loads(json.dumps(payload,sort_keys=True)))


def _be_representation_complete(action, ops, fps=20):
    if action.tool == "sequence":
        counts = {"click":3,"move":1,"drag":10,"hold":1,"wait":1}
        expected = sum((1+2*o.get("n",0) if o["op"] == "clicks" else
                        2*o.get("n",1) if o["op"] == "tap" else
                        2*len(o.get("text","")) if o["op"] == "type" else
                        counts.get(o["op"],1000000)) for o in ops)
        steps = _be_action_identity(action)["params"].get("steps",())
        def requested_ms(op,index):
            kind=op["op"]
            if kind=="click": return 110
            if kind=="clicks": return 20+60*op["n"]
            if kind=="tap": return 110*op.get("n",1)
            if kind=="move": return max(40,op.get("ms",0))
            if kind=="drag": return 360
            if kind=="hold": return op["ms"] if op.get("ms") is not None else (TRAIL_HOLD_MS if index==len(ops)-1 else 300)
            if kind=="wait": return op["ms"]
            if kind=="type": return 80*len(op.get("text",""))
            return -1000000
        wanted=sum(requested_ms(op,i) for i,op in enumerate(ops))
        observed=sum(s.get("duration_ms",s.get("duration_frames",0)*1000/max(1,fps)) for s in steps)
        keys={k for s in steps for k in s.get("keys",())}
        buttons={b for s in steps for b in s.get("buttons",())}
        for op in ops:
            if op["op"]=="tap" and op["key"] not in keys: return False
            if op["op"]=="hold" and (not set(op["keys"])<=keys or not set(op["buttons"])<=buttons): return False
            if op["op"] in ("click","clicks","drag") and op.get("b","left") not in buttons: return False
        return len(steps)>=expected+1 and abs(observed-wanted)<.001
    if len(ops) != 1:
        return False
    op = ops[0]
    return ((op["op"] == "click" and action.tool == "click")
            or (op["op"] == "tap" and op.get("n",1) == 1 and action.tool == "press_key")
            or (op["op"] == "drag" and action.tool == "drag")
            or (op["op"] == "move" and not op.get("ms") and action.tool == "move")
            or (op["op"] == "wait" and action.tool == "wait")
            or (op["op"] == "hold" and action.tool == "hold_keys"))


def _be_receipt_identity_matches(pending, receipt):
    # SDK 1.3 evidence has no seq/command. Local seq belongs to the actual
    # non-skip action; optional explicit identity is checked if a runner adds it.
    if "command" in receipt and receipt["command"] != pending["command"]:
        return False
    if "host_seq" in receipt and receipt["host_seq"] != pending["seq"]:
        return False
    if receipt.get("tool") == pending["tool"]:
        for key in ("arguments","params","payload"):
            if key in receipt and receipt[key] != pending["action_identity"]["params"]:
                return False
    return True


def _r4_bind_sent(host, pending):
    proposal = getattr(host,"_r4_proposal",None)
    if not proposal:
        return
    host._r4_proposal = None
    st = proposal["state"]
    if (proposal["command"] != pending["command"] or proposal["after_seq"] != pending["seq"]-1
            or proposal["epoch"] != pending["epoch"] or proposal["crop"] != pending["crop"]):
        return
    st["last_seq"] = pending["seq"]
    st["sent_epoch"],st["sent_crop"] = pending["epoch"],pending["crop"]
    pending["cycle_kind"] = ("shop" if st is (getattr(host,"_r4",{}) or {}).get("shop")
                              and st.get("phase")=="shop" else "other")
    if st.get("phase") == "work":
        st["work_left"] = max(0,st.get("work_left",0)-1)
    if st.get("phase") == "end":
        st["end_sent_for"] = st.get("target_success_seq")


def _r4_pair_finished(st, attempted=True):
    pair = st.get("pair")
    if pair is not None and attempted:
        st.setdefault("attempted",[]).append(pair)
        st["attempted"] = st["attempted"][-196:]
    st.pop("pair",None)
    st.pop("target_success_seq",None)
    st.pop("end_sent_for",None)
    _r4_pair_clear_frozen(st)
    _r4_clear_pending(st,"source")


def _r4_yband(item):
    if isinstance(item,dict) and set(item)=={"yband"}:
        band=item["yband"]
    elif isinstance(item,(list,tuple)) and len(item)==3 and item[0]=="yband":
        band=item[1:]
    else:
        return None
    if not isinstance(band,(list,tuple)) or len(band)!=2:
        return None
    low,high=_r4_int(band[0]),_r4_int(band[1])
    return (low,high) if low is not None and high is not None and 0<=low<=high<=999 else None
'''

def apply(nb):
    source=''.join(nb['cells'][13]['source'])
    lines=source.splitlines(keepends=True)
    nodes={}
    for node in ast.parse(source).body:
        if getattr(node,'name',None): nodes[node.name]=node
        elif isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name): nodes[target.id]=node
    edits=[]
    for name,spec in REPLACEMENTS.items():
        if name not in nodes:
            raise ValueError('missing causal anchor: '+name)
        node=nodes[name]
        original=ast.get_source_segment(source,node)
        actual=hashlib.sha256(original.replace('\r\n','\n').encode()).hexdigest()
        if actual!=spec['sha256']:
            raise ValueError('changed causal source anchor: '+name+' '+actual)
        edits.append((node.lineno-1,node.end_lineno,spec['source']+'\n'))
    for first,last,replacement in sorted(edits,reverse=True):
        lines[first:last]=[replacement]
    source=''.join(lines)+'\n\n'+HELPERS+'\n'
    compile(source,'R21:cell13:causal','exec')
    nb['cells'][13]['source']=source.splitlines(keepends=True)
    return nb
