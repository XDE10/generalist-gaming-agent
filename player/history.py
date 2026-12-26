import hashlib
import re
import numpy as np
from PIL import Image
from collections import Counter, deque
from .tracking import _history_image
from .vision import ctl_blobs

BIG_CHANGE = 0.22


def _small(img):
    return np.asarray(img.convert('L').resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0


def _screen_key(small):
    q = (small[::6, ::6] * 7).astype(np.uint8)
    return hashlib.md5(q.tobytes()).hexdigest()[:12]


def _jpeg_of(item):
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, (tuple, list)):
        for v in item:
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    for name in ('image', 'jpeg', 'data'):
        v = getattr(item, name, None)
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
    return None
CROP = True
CROP_TOL = 20
CROP_MIN_CUT = 0.15
CROP_MIN_SIDE = 0.2
CROP_MARGIN = 0.03
UPSCALE_TO = 448


def content_box(frame):
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    a = np.asarray(frame.reduce(k) if k > 1 else frame, dtype=np.int16)
    h, w, _ = a.shape
    ring = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3),
                           a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    if (np.abs(ring - bg).max(1) > CROP_TOL).mean() > 0.03:
        return None
    mask = np.zeros((h,w),dtype=bool)
    for i in range(3):
        mask |= np.abs(a[:,:,i]*2-int(bg[i]*2)) > 2*CROP_TOL
    rows = np.flatnonzero(mask.sum(1) >= 2)
    cols = np.flatnonzero(mask.sum(0) >= 2)
    if rows.size == 0 or cols.size == 0:
        return (fw * 0.5, fh * 0.5, fw * 0.5, fh * 0.5)
    sx, sy = fw / w, fh / h
    return (cols[0] * sx, rows[0] * sy, (cols[-1] + 1) * sx, (rows[-1] + 1) * sy)
DIFF_EPS = 24
DIFF_MIN_SHARE = 0.0005


class PlayHistory:
    def __init__(self):
        self.recent = deque(maxlen=48)
        self.anchors = []
        self.jumps = deque(maxlen=47)
        self.refs = np.empty((600, 3, 24*43), np.uint8)
        self.order = np.arange(24*43).reshape(-1,8).T.ravel()
        self.sampled = -1.0
        self.reported = -1.0
        self.last_event = None

        self.saved_event = None
        self.returns = deque(maxlen=2)
        self.last_scan = -1.
        self.last_command = None
        self.plan_id = 0
        self.plan = ''
        self.issued = None

    def publish(self, plan, now):
        self.plan = plan
        self.issued = now
        self.plan_id += 1

    def actor_window(self, ran, started, obs, boundary, box):
        tick = getattr(obs, 'frame', None)
        receipt = getattr(obs, 'last_action', None) or {}
        fps = (getattr(obs,'info',None) or {}).get('fps',20)
        edge = (getattr(obs,'elapsed_s',None),None)
        if (started and started.get('ack') == 'accepted' and started.get('tool') != 'skip'
                and tick is not None and started.get('start') is not None and started['start'] <= tick
                and (started.get('source') == 'Actor' or ran and 'before' in ran and 'after' not in ran)):
            edge = next((s for window in ('frames','history') for s in reversed(getattr(obs,window,None) or ())
                         if isinstance(s,(tuple,list)) and len(s)==2 and round(s[0]*fps) < started['start'] and s[1]),None)
            request = started.get('actor_frame')
            if (started.get('source') == 'Actor' and request is not None and request < started['start']
                    and started.get('t') is not None and started.get('actor_crop') == box):
                before = edge if edge and round(edge[0]*fps)>request else (started['t'],None)
                started.update(before=before,crop=box)
        for entry in (ran,started):
            if not entry or 'before' not in entry or 'after' in entry:
                continue
            if (boundary is not False or tick is None or entry['crop'] != box or entry.get('ack') != 'accepted'
                    or receipt.get('notice') or receipt.get('dropped') or not obs.image):
                entry.pop('before')
                continue
            age = tick - entry['start']
            if age > 0 and ((entry is ran and started) or not getattr(obs,'program_left_s',0)
                            or age >= round(fps*entry['commit'])):
                after = edge if entry is ran else (obs.elapsed_s,None)
                if not after:
                    continue
                observed = tick if after[1] is None else round(after[0]*fps)
                if observed > entry['start']:
                    entry.update(after=after, observed_frame=observed, observed_dt=(observed-entry['start'])/fps)

    def trials(self, log, frames, since, box):
        trials = [e for e in log if e.get('plan_id') == self.plan_id and 'after' in e
                  and e['crop'] == box and all(jpeg or t in frames for t,jpeg in (e['before'],e['after']))
                  and e['t'] >= since and e['ack'] == 'accepted']
        if not trials:
            return []

        def mentioned(cmd):
            parts = cmd.split()
            if not parts or not self.plan:
                return False
            if parts[0] == 'hold' and len(parts) in (3, 5):
                parts.pop()
            if re.search(r'(?<!\w)' + re.escape(' '.join(parts)) + r'(?!\w)', self.plan, re.I):
                return True
            return any(re.search(rf'(?<!\d){x}\s*[, ]\s*{y}(?!\d)', self.plan)
                       for x,y in re.findall(r'\b(\d+) (\d+)\b', ' '.join(parts)))

        def channel(e):
            return re.sub(r'\s+\d+', '', e['cmd'])

        frequency = Counter(map(channel, trials))
        def rank(e):
            actions = e['cmd'].split('; ')
            return (not any(map(mentioned, actions)), e['cmd'].startswith('wait'), len(actions),
                    -frequency[channel(e)] if not self.plan else 0, e['t'])

        first = min(trials, key=rank)
        rest = [e for e in trials if channel(e) != channel(first)]
        if not rest:
            rest = [e for e in trials if e['cmd'] != first['cmd']]
        if not rest:
            return [first]
        return sorted((first, min(rest, key=rank)), key=lambda e: e['t'])

    def observe(self, t, frame, jpeg, box, held, receipt, command=None, preview=None):
        if self.recent and self.recent[-1][4] != box:
            self.recent.clear()
            self.anchors.clear()
            self.jumps.clear()
            self.sampled, self.last_event = -1.0, None
            self.saved_event = self.last_command = None
            self.returns.clear()
        if self.recent and self.recent[-1][2] == jpeg:
            small = self.recent[-1][1]
        else:
            small = preview.result() if preview else _history_image(frame,box)
        down = tuple(held.get('keys') or ()) + tuple(held.get('buttons') or ())
        status = ('dropped' if receipt.get('dropped') else 'refused' if receipt.get('ok') is False
                  else 'ok' if receipt.get('ok') is True and not receipt.get('notice') else 'unconfirmed')
        ack = f"{receipt.get('tool','?')} {status} grid_frame={receipt.get('frame','?')}"
        if command:
            self.last_command = (t,command[:90],ack)
        if self.last_command and t-self.last_command[0] <= 2:
            at,cmd,result = self.last_command
            ack += f' previous command observed@{at:.2f}s={cmd} ({result})'
        if held.get('pointer') and held.get('buttons'):
            x,y = held['pointer']
            l,t0,r,b = box or (0,0,*frame.size)
            if l<=x<r and t0<=y<b:
                ack += f" pointer_0_999=({round((x-l)*999/max(1,r-l-1))},{round((y-t0)*999/max(1,b-t0-1))})"
            else:
                ack += " pointer outside view"
        if self.recent:
            delta = np.abs(small[3:-3,5:-5].astype(np.int16)-self.recent[-1][1][3:-3,5:-5])
            self.jumps.append(((delta[...,0]>32) | (delta[...,1]>32) | (delta[...,2]>32)).mean())
        self.recent.append((t, small, jpeg, (down, ack), box))
        if t-self.sampled >= 1:
            self.remember(t, small)
        if len(self.recent)==self.recent.maxlen and t-self.last_scan >= 4:
            self.last_scan = t
            event = self.event(self.reported)
            if event:
                self.saved_event = self._prefer(self.saved_event,event)

    @staticmethod
    def _prefer(a,b):
        return max((e for e in (a,b) if e),default=None,
                   key=lambda e: ('resembles earlier' in e[3],e[1][0]))

    def take_event(self,since,action):
        old,self.saved_event = self.saved_event,None
        if old and old[0][0]<since:
            old = None
        return self._prefer(old,self.event(since,action))

    def remember(self, t, small):
        self.sampled = t
        if self.anchors:
            delta = np.abs(self.anchors[-1][1].astype(np.int16)-small)
            if delta.max() <= 2:
                return
        if len(self.anchors) == len(self.refs):
            self.anchors.pop(1)
            self.refs[1:-1] = self.refs[2:]
        self.refs[len(self.anchors)] = small[3:-3:2,5:-5:2].reshape(-1,3)[self.order].T
        self.anchors.append((t, small))

    def _nearest(self, refs, target, limit):
        q = target[::2,::2].reshape(-1,3)[self.order].T.astype(np.int16, order='C')
        lo, hi = np.maximum(q-32,0).astype(np.uint8), np.minimum(q+32,255).astype(np.uint8)
        def counts(x, l, h):
            bad = (x < l) | (x > h)
            return (bad[:,0] | bad[:,1] | bad[:,2]).sum(axis=1, dtype=np.int32)
        n = q.shape[1]
        lower = counts(refs[:,:,:129],lo[:,:129],hi[:,:129])
        if not len(lower) or lower.min() >= limit*n:
            return None
        best = int(lower.argmin())
        bound = counts(refs[best:best+1], lo, hi)[0]
        if bound == 0:
            return 0., best
        keep = np.flatnonzero((lower <= bound) & (lower < limit*n))
        errors = counts(refs[keep], lo, hi)
        i = int(errors.argmin())
        if errors[i]/n < limit:
            return float(errors[i]/n), int(keep[i])

    def followup(self):
        if not self.last_event or not self.recent:
            return ''
        stamp, panel = self.last_event
        self.last_event = None
        old = sum(t < stamp-1 for t, _ in self.anchors)
        now = self.recent[-1][1]
        if np.mean(np.abs(now.astype(np.int16)-panel).max(-1)>32) < .005:
            return f'View from {stamp:.1f}s persists. No new outcome established.'
        match = self._nearest(self.refs[:old], now[3:-3,5:-5], .04)
        state = (f'resembles pre-event layout at {self.anchors[match[1]][0]:.1f}s'
                 if match else 'has no verified pre-event match')
        return (f'Recheck previous NOW at {stamp:.1f}s against subsequent inputs. Current view {state}. '
                'If the attempt ended, check whether your revised action got farther. Use current controls.')

    @staticmethod
    def _return_patch(old, during, after):
        first, mid, last = [im.transpose(2,0,1).astype(np.int16, order='C') for im in (old, during, after)]
        changed = np.abs(mid - first).max(0) > 55
        same = np.abs(last - first).max(0) < DIFF_EPS
        contrast = np.abs(first - np.asarray(Image.fromarray(old).resize((16,9)).resize((old.shape[1],old.shape[0]))).transpose(2,0,1)).max(0)
        def local(axis):
            return np.minimum(*(np.abs(first-np.roll(first,k,axis+1)).max(0) for k in (-3, 3)))
        mask = changed & same & (contrast > 45) & (local(0) > 35) & (local(1) > 35)
        mask[:3] = mask[-3:] = False
        mask[:,:3] = mask[:,-3:] = False
        patches = [f'{b.x},{b.y}' for b in ctl_blobs(mask, min_n=2, limit=8, cell=1)
                   if max(b.w, b.h) < 160 and 100 < b.y < 900]
        if patches:
            return 'Contrasting patches changed then restored near ' + ' / '.join(patches[:3]) + ' (identity uncertain).'
        return 'No reliable local reappearance.'

    def event(self, since, action=None):
        rows = list(self.recent)
        if len(rows) < 3 or rows[-1][0] <= since:
            return
        a = [r[1][3:-3,5:-5] for r in rows]
        def distance(x,y):
            d = np.abs(np.asarray(x, dtype=np.int16)-y)
            return ((d[...,0]>32) | (d[...,1]>32) | (d[...,2]>32)).mean(axis=(-1,-2))
        jumps = np.asarray(self.jumps)
        lower = max(since, self.reported)
        start = next((i for i, row in enumerate(rows) if row[0] >= lower), len(rows))
        first = start + 2 if start + 2 < len(rows) else None
        if first is None:
            return
        j = first + int(jumps[first-1:].argmax())
        peak = jumps[j-1]
        abrupt = peak > max(0.025, 2*np.median(jumps))
        if abrupt:
            candidates = np.flatnonzero(jumps[first-1:] >= max(.75*peak, .025, 2*np.median(jumps)))
            j = first + int(candidates[-1])
            peak = jumps[j-1]
            i, k = j-1, max(start, j-4)
        else:
            k, j = first-2, len(rows)-1
            away = distance(a[k+1:j], a[k])
            i = k+1+int(away.argmax())
            peak = away.max()
            if peak <= max(2*distance(a[k],a[j]),DIFF_MIN_SHARE):
                return
        old = [(t,f) for t,f in self.anchors if t < rows[k][0]-1]
        refs = self.refs[:len(old)]
        extra = [(r[0],r[1]) for r in rows[:k] if r[0]<rows[k][0]-1]
        banks = [(refs, 0)]
        if extra:
            tail = np.stack([f[3:-3:2,5:-5:2].reshape(-1,3)[self.order].T for _, f in extra])
            banks.append((tail, len(refs)))
            old.extend(extra)
        match = None
        if old:
            limit = min(0.04,peak/3)
            for post in range(j,min(j+4,len(rows))):
                for bank, offset in banks:
                    found = self._nearest(bank, a[post], limit)
                    if found:
                        limit, pos = found
                        idx = offset+pos
                        match = limit, old[idx][0], post, idx
                if limit == 0:
                    break
        if match:
            err,stamp,post,idx = match
            patch = self._return_patch(old[idx][1],rows[i][1],rows[post][1])
            result = (f'Layout at {rows[post][0]:.1f}s resembles earlier t={stamp:.1f}s '
                      f'({err:.1%} differing interior samples). {patch}')
            if abrupt and patch.startswith('Contrasting'):
                result += ' Possible restart or recurrent scene.'
        else:
            result = 'No earlier match verified. ' + self._return_patch(rows[k][1],rows[i][1],rows[j][1])
        if not abrupt and not match and peak < 0.01:
            return
        return rows[start if action is not None else k], rows[i], rows[post if match else j], result

    def describe(self, event, now):
        before, transient, after, evidence = event
        lines = [f'New visual event at {transient[0]:.2f}s, NOW {now:.2f}s. {evidence}',
                 'SDK samples (keys/buttons down at that instant, not proof of cause):']
        for t, _, _, (down, ack), _ in (before, transient, after):
            lines.append(f'{t:.2f}s {ack} held={",".join(down) or "none"}')
        lines.append('Check the visible objective and counters for progress, restart or a temporary effect. '
                     'Keep useful actions. What does the evidence support?')
        return '\n'.join(lines)


def change_report(before, after):
    if before.size != after.size:
        return 'Viewport changed. Compare the new layout separately.'
    def sample(im):
        return np.asarray(im.resize((192,108), Image.BILINEAR), dtype=np.int16)
    a, b = sample(before), sample(after)
    mask = np.abs(a-b).max(-1) > DIFF_EPS
    inner = mask[6:-6, 10:-10]
    if not mask.any():
        return 'No visible change at sample resolution.'
    if not inner.any():
        return 'Change confined to edges. Check HUD or edge objects.'
    if mask.mean() > BIG_CHANGE:
        return 'Large change. Verify a new layout or restart before reusing earlier coordinates.'
    blobs = ctl_blobs(mask, limit=3, min_n=3, img=b)
    parts = []
    for blob in blobs:
        x0, y0 = blob.x0 * 192 // 1000, blob.y0 * 108 // 1000
        x1, y1 = (blob.x1+1)*192//1000+1, (blob.y1+1)*108//1000+1
        sl = np.s_[y0:y1, x0:x1]
        if not mask[sl].any():
            continue
        rgb = tuple(map(int, a[sl][mask[sl]].mean(0)))
        parts.append(f'{blob.x},{blob.y} {blob.w}x{blob.h} {rgb}->{blob.rgb}')
    return 'Changed patches (center size RGB): ' + ' | '.join(parts) if parts else 'Only isolated pixels changed.'
