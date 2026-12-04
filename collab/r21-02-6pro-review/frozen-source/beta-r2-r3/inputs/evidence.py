"""[提案] Bounded screen evidence, with explicit unknowns; no game-state access.

NO_EFFECT means zero NET OBSERVABLE change over a completed, uniquely bound
window, after two independent recent no-input windows. Hidden progress remains
unknown. This module never reads a title, URL, game source or scoring hook.
"""
from collections import deque as _BEDeque
import numpy as _BENP
import hashlib as _BEHashlib


def be_frame_hashes(obs):
    """Dense SDK frame evidence; contradictory images for one frame stay missing."""
    fps = int(obs.info.get('fps',20)); end = int(obs.frame)
    if fps <= 0: return {}
    hashes, conflicts = {}, set()
    previous_raw = previous_digest = None
    samples = [*getattr(obs,'history',()), *getattr(obs,'frames',()), (end/fps,obs.image)]
    for timestamp, raw in samples:
        frame = round(timestamp*fps)
        if not end-120 <= frame <= end or frame in conflicts: continue
        if previous_raw is not None and raw == previous_raw:
            digest = previous_digest
        else:
            digest = _BEHashlib.sha256(raw).hexdigest()
            previous_raw, previous_digest = raw, digest
        if frame in hashes and hashes[frame] != digest:
            conflicts.add(frame); hashes[frame] = None
        else:
            hashes[frame] = digest
    return hashes


class EvidenceLedger:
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
                and not receipt.get("notice") and not receipt.get("replaced"))

    def invalidate(self, reason, *, bump=True):
        if self.pending:
            self.finish("INSUFFICIENT_EVIDENCE", reason, False)
        if bump:
            self.epoch += 1
        self.idle.clear(); self.baselines.clear()
        self.bad.clear(); self.cooling.clear(); self.dirs = ()
        self.previous = None
        self._hashes.clear()
        self._hash_conflicts.clear()
        if self.macro:
            self.handoff = "macro interrupted: " + reason
            self.macro = None

    def begin(self, obs, action, ops, command):
        if action.tool == "skip":
            return
        if self.pending:
            self.invalidate("overlapping host action")
        self.seq += 1
        neutral = bool(ops) and all(o["op"] == "wait" for o in ops)
        self.pending = dict(seq=self.seq, sent=int(obs.frame), tool=action.tool,
                            command=command, ops=ops, epoch=self.epoch, crop=self.crop,
                            start=None, before=None, player=None, shift=[0., 0.], neutral=neutral)
        if self.macro:
            self.macro["seq"] = self.seq
        self.idle.clear()

    def finish(self, state, reason, completed, visual=None, net=None):
        p = self.pending
        self.pending = None; self.idle.clear()
        if p is None:
            return None
        self.result = dict(seq=p["seq"], scene_epoch=p["epoch"], crop_box=p["crop"],
                           sent_frame=p["sent"], effective_frame=p["start"], end_frame=self.frame,
                           input_accepted=p["start"] is not None, visual_response=visual,
                           attributable_action_effect=state, score_or_progress_delta=None,
                           completed=completed, command=p["command"], reason=reason, net_pixels=net)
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
        if state == "NO_EFFECT":
            self.bad[key] = self.bad.get(key, 0) + 1
            if self.bad[key] >= 2 and len(p["ops"]) == 1 and p["ops"][0]["op"] == "click":
                x, y = p["ops"][0]["xy"]
                self.cooling[(x//35, y//35)] = self.frame + 10*self.grid
        else:
            self.bad.pop(key, None)  # unknown is never a negative label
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
        if old and (crop != self.crop or now <= old[0] or now-old[0] != self.grid
                    or self.mask(old[1], pixels).sum() > .45 * (pixels.shape[0] * pixels.shape[1])):
            self.invalidate("scene/crop/gap boundary")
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
            if p["epoch"] != self.epoch or p["crop"] != crop or not self.accepted(receipt):
                self.finish("INSUFFICIENT_EVIDENCE", "receipt or view mismatch", False)
            elif p["start"] is None:
                received, start = receipt.get("received_frame"), receipt.get("frame")
                exact = (isinstance(received, int) and isinstance(start, int)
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
        if p.get("neutral"):
            self.baselines.append((p["start"], self.frame, p["before"], pixels.copy(), self.epoch, self.crop,
                                   self._window(p["start"],self.frame)[1]))
            return self.finish("INSUFFICIENT_EVIDENCE", "neutral calibration, not a tested action", True, visual)
        covered, static_window = self._window(p['start'],self.frame)
        if not covered:
            return self.finish("INSUFFICIENT_EVIDENCE", "missing continuous 20FPS window frames", True, visual)
        candidates = [b for b in self.baselines if b[4:6] == (self.epoch, self.crop) and b[6]
                      and b[1]-b[0] == duration and self.same(b[2], p["before"])]
        pair = next(((a,b) for a in candidates for b in candidates if a[1] <= b[0]), None)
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
            if dx*ux+dy*uy >= 6 and abs(dx*uy-dy*ux) <= 3 and net:
                self.dirs = (key,)
                return self.finish("EFFECT", "aligned tracked-object displacement above neutral baseline",
                                   True, visual, net)
        if net == 0 and static_window:
            return self.finish("NO_EFFECT", "complete raw-frame window unchanged after two static neutral windows",
                               True, visual, net)
        return self.finish("INSUFFICIENT_EVIDENCE", "visual change without attributable state witness",
                           True, visual, net)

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
                "For repeated verified failure, revise the controller's assumption and next bounded action.")


def be_ui_candidates(cur):
    """Bounded row/column edge pairs; candidates, never asserted buttons."""
    rgb = cur[::max(1, cur.shape[0]//40), ::max(1, cur.shape[1]//56)].astype(_BENP.int16)
    edge = _BENP.zeros(rgb.shape[:2], dtype=bool)
    edge[1:] |= _BENP.max(_BENP.abs(rgb[1:]-rgb[:-1]), axis=2) > 38
    edge[:,1:] |= _BENP.max(_BENP.abs(rgb[:,1:]-rgb[:,:-1]), axis=2) > 38
    def centers(indices):
        if not len(indices): return []
        groups = _BENP.split(indices,_BENP.flatnonzero(_BENP.diff(indices)>1)+1)
        return [int((g[0]+g[-1])//2) for g in groups[:20]]
    h,w = edge.shape; result=[]
    rows=centers(_BENP.flatnonzero(edge.sum(axis=1)>=max(4,w//14)))
    for top,bottom in zip(rows,rows[1:]):
        if not 26 <= (bottom-top)*1000/h <= 480: continue
        cols=centers(_BENP.flatnonzero(edge[top:bottom+1].sum(axis=0)>=max(3,(bottom-top)*.5)))
        for left,right in zip(cols,cols[1:]):
            if (not 38 <= (right-left)*1000/w <= 510 or
                    not .35 <= ((right-left)/w)/((bottom-top)/h) <= 9): continue
            if min(edge[top,left:right+1].mean(),edge[bottom,left:right+1].mean()) < .35: continue
            result.append(((left+right)*999//(2*w),(top+bottom)*999//(2*h),
                           left*999//w,top*999//h,right*999//w,bottom*999//h))
            if len(result)==14:return tuple(result)
    return tuple(result)
