import collections as _collections
import io
import math as _math
import re as _re
from concurrent.futures import ThreadPoolExecutor

import numpy as _np
from PIL import Image

from .vision import (
    CTL_CELL, CTL_SHIFT_MIN, CTL_TOL, _blob_order, _blob_stats, _near_rgb, ctl_blobs, ctl_motion_mask,
)

try:
    import cv2 as _cv
except ImportError:
    _cv = None

CTL_SIDE = 256
CTL_STILL_PX = 4
CTL_STATIC_S = 5.0
CTL_TRACK_R = 120
CTL_ME_N = 10
CTL_ME_EV = 3
CTL_ME_R = 0.75
_LIVE_DECODE = ThreadPoolExecutor(max_workers=3)


def ctl_view(frame, fbox=None):
    im = frame.crop(fbox) if fbox else frame
    pixels = _np.asarray(im if im.mode=='RGB' else im.convert('RGB'))
    return _reduce_pixels(pixels)


def _reduce_pixels(pixels):
    h, w, _ = pixels.shape
    k = max(1, min(h, w, -(-max(w, h) // CTL_SIDE)))
    if k == 1:
        return pixels.astype(_np.int16)
    H2, W2 = (h // k) * k, (w // k) * k
    pixels = pixels[:H2, :W2]
    sample = pixels[::2 * k, ::2 * k].reshape(-1, 3).astype(_np.int16)
    q = sample >> 4
    code = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    bg = sample[code == _np.bincount(code).argmax()].mean(0).astype(_np.int16)
    if _cv is not None:
        r,g,b = _cv.split(_cv.absdiff(pixels, tuple(map(int,bg))))
        distance = _cv.max(_cv.max(r,g),b)
    else:
        distance = _np.empty((H2, W2), dtype=_np.int16)
        scratch = _np.empty_like(distance)
        _np.subtract(pixels[..., 0], bg[0], dtype=_np.int16, out=distance)
        _np.abs(distance, out=distance)
        for channel in (1, 2):
            _np.subtract(pixels[..., channel], bg[channel], dtype=_np.int16, out=scratch)
            _np.abs(scratch, out=scratch)
            _np.maximum(distance, scratch, out=distance)
    blocks = distance.reshape(H2 // k, k, W2 // k, k).transpose(0, 2, 1, 3).reshape(H2 // k, W2 // k, k * k)
    peak = (_cv.reduceArgMax(blocks.reshape(-1, k*k), axis=1).reshape(blocks.shape[:2])
            if hasattr(_cv, 'reduceArgMax') else blocks.argmax(-1))
    by, bx = _np.divmod(peak, k)
    yy = _np.arange(H2 // k)[:, None] * k + by
    xx = _np.arange(W2 // k)[None, :] * k + bx
    return pixels[yy, xx].astype(_np.int16)


def _history_image(frame,box):
    view = frame.crop(box) if box else frame
    return _np.asarray(view.resize((96,54), Image.BILINEAR), dtype=_np.uint8)

def _prepare_live(data, box):
    if hasattr(_cv,'IMREAD_COLOR_RGB') and data[:2]==b'\xff\xd8':
        pixels = _cv.imdecode(_np.frombuffer(data,_np.uint8),_cv.IMREAD_COLOR_RGB | _cv.IMREAD_IGNORE_ORIENTATION)
        if pixels is not None:
            area = pixels
            if box:
                x,y,r,b = box
                area = pixels[y:b,x:r]
            return _LIVE_DECODE.submit(_reduce_pixels,area), Image.fromarray(pixels)
    frame = _live_frame(data)
    return _LIVE_DECODE.submit(ctl_view,frame,box), frame


def _live_frame(data):
    im = Image.open(io.BytesIO(data))
    if im.mode != 'RGB': return im.convert('RGB')
    im.load()
    return im


def ctl_still(cur, prev):
    if cur is None or prev is None or cur.shape != prev.shape:
        return False
    return int((_np.abs(cur - prev).max(-1) > CTL_TOL).sum()) < CTL_STILL_PX


_DIRS = {'a': (-1, 0), 'arrowleft': (-1, 0), 'left': (-1, 0), 'd': (1, 0), 'arrowright': (1, 0), 'right': (1, 0),
         'w': (0, -1), 'arrowup': (0, -1), 'up': (0, -1), 's': (0, 1), 'arrowdown': (0, 1), 'down': (0, 1)}


def ctl_keys_dir(cmd):
    if not cmd:
        return None
    dirs = {_DIRS[t] for t in _re.split(r'[\s;+,]+', str(cmd).lower()) if t in _DIRS}
    ux, uy = sum(d[0] for d in dirs), sum(d[1] for d in dirs)
    if ux == 0 and uy == 0:
        return None
    m = _math.hypot(ux, uy)
    return (ux / m, uy / m)


def _gray(v):
    return v[..., 0] * 0.299 + v[..., 1] * 0.587 + v[..., 2] * 0.114


_WIN = {}


def ctl_scene_shift(prev, cur, static=None):
    if prev is None or cur is None or prev.shape != cur.shape:
        return 0, 0, 0.0
    h, w = cur.shape[:2]
    area = h * w
    live = _np.ones((h, w), bool) if static is None or static.shape != (h, w) else ~static
    def changes(a,b):
        d = _np.abs(a-b)
        return (d[:,:,0]>CTL_TOL) | (d[:,:,1]>CTL_TOL) | (d[:,:,2]>CTL_TOL)
    changed = changes(cur,prev) & live
    c0 = int(changed.sum())
    if c0 < max(20, 0.03 * area):
        return 0, 0, 1.0
    big = 0.0 if c0 >= 0.25 * area else 1.0
    a, b = _gray(prev).astype(_np.float32), _gray(cur).astype(_np.float32)
    if not live.all():
        a[~live] = a[live].mean()
        b[~live] = b[live].mean()
    win = _WIN.get((h, w))
    if win is None:
        win = _WIN[(h, w)] = _np.outer(_np.hanning(h), _np.hanning(w)).astype(_np.float32)
    F = _np.fft.rfft2((a - a.mean()) * win)
    G = _np.fft.rfft2((b - b.mean()) * win)
    R = G * _np.conj(F)
    R /= _np.abs(R) + 1e-9
    r = _np.fft.irfft2(R, s=(h, w))
    r[0, 0] = -1.0
    best = None
    for i in _np.argpartition(r.ravel(), -5)[-5:]:
        dy, dx = divmod(int(i), w)
        dy, dx = (dy - h if dy > h // 2 else dy), (dx - w if dx > w // 2 else dx)
        if abs(dx) >= w // 3 or abs(dy) >= h // 3:
            continue
        ys, xs = slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx))
        ys0, xs0 = slice(max(0, -dy), h + min(0, -dy)), slice(max(0, -dx), w + min(0, -dx))
        c, m = cur[ys, xs], live[ys, xs]
        cg = int((changes(c,prev[ys0,xs0]) & m).sum())
        cz = int(changed[ys,xs].sum())
        if cg <= 0.5 * cz and cz - cg >= 0.03 * area and (best is None or cz - cg > best[0]):
            best = (cz - cg, dx, dy, 1.0 - cg / max(1, cz))
    if best is None:
        return 0, 0, big
    return best[1], best[2], best[3]


def _key_events(h):
    return sum(1 for p, q in zip(h, list(h)[1:]) if (p[0], p[1]) != (q[0], q[1]))


def _responses(h):
    h = list(h)
    n = 0
    for i in range(1, len(h)):
        ux, uy = h[i][0], h[i][1]
        if (ux, uy) == (h[i - 1][0], h[i - 1][1]) or (ux, uy) == (0.0, 0.0):
            continue


        if any(h[j][2] * ux + h[j][3] * uy >= max(3.0, abs(h[j][2] * uy - h[j][3] * ux))
               for j in (i, i + 1) if j < len(h) and (h[j][0], h[j][1]) == (ux, uy)):
            n += 1
    return n


def _sprite(b):
    return max(b.w, b.h) <= 3.5 * min(b.w, b.h) and max(b.w, b.h) <= 180


def _worldly(h):
    mov = [s for s in h if abs(s[2]) + abs(s[3]) >= 3]
    shr = sum(1 for s in mov if len(s) > 6 and s[6])
    return shr >= 3 and shr >= 0.4 * len(mov)


def update_motion(track, blob, t, ambiguous):
    dt = t - track['seen']
    last = track.pop('sample_velocity', None)
    track.pop('velocity', None)
    if ambiguous or dt < 0.08 or dt > 0.85:
        return
    v = ((blob.x - track['x']) / dt, (blob.y - track['y']) / dt)
    track['sample_velocity'] = v
    if last and _math.dist(v, last) <= max(24, 0.55 * _math.hypot(*v)):
        track['velocity'] = tuple((2 * x + y) / 3 for x, y in zip(v, last))


class CtlTracker:
    def __init__(self):
        self.prior = None
        self.reset()

    def reset(self):
        self.view = self.prev = None
        self.dt = 0.
        self.changed_t = None
        self.tracks = []
        self.t = 0.0
        self.moves = 0
        self.u_prev = (0.0, 0.0)
        self.shift = (0.0, 0.0, 0.0)
        self.ghist = _collections.deque(maxlen=40)
        self.follow = False
        self.follow_known = False
        self.me_ref = None
        self._me = (None, None)

    def static_mask(self):
        if self.changed_t is None:
            return None
        return (self.t - self.changed_t) >= CTL_STATIC_S

    def update(self, view, t, cmd=None, scene_change=False):
        if view is None:
            return
        if self.view is not None and view.shape != self.view.shape:
            self.reset()
        static = self.static_mask()
        self.dt = float(t)-self.t if self.view is not None and t>self.t and not scene_change else 0.
        self.prev, self.view, self.t = self.view if self.dt else None, view, float(t)
        if self.changed_t is None:
            self.changed_t = _np.full(view.shape[:2], self.t, _np.float32)
        elif self.prev is not None:
            self.changed_t[ctl_motion_mask(view,self.prev,CTL_TOL)] = self.t
        if scene_change:
            self.tracks = []
            self.ghist.clear()
            self.follow = self.follow_known = False
        self.last_cmd, self.last_scene = cmd, bool(scene_change)
        u = ctl_keys_dir(cmd) or (0.0, 0.0)
        self.moves += u != (0.0, 0.0)
        h, w = view.shape[:2]
        if self.prev is not None and not scene_change:
            shift = _LIVE_DECODE.submit(ctl_scene_shift,self.prev,view,static)
            objects = self._objects(view)
            dx, dy, pk = shift.result()
            self.shift = (dx * 1000.0 / w, dy * 1000.0 / h, pk)
        else:
            self.shift = (0.0, 0.0, 0.0)
            objects = self._objects(view)
        gx, gy, pk = self.shift
        if pk >= CTL_SHIFT_MIN:
            self.ghist.append((u[0], u[1], -gx, -gy, self.u_prev[0], self.u_prev[1]))
            if len(self.ghist) >= 10 and _key_events(self.ghist) >= CTL_ME_EV:
                r, gain = self._fit(self.ghist)

                self.follow = (r >= 0.6 and gain >= 2.0) or (self.follow and r >= 0.35)
                self.follow_known = True
        self._match(objects, u)
        self.u_prev = u

    def _objects(self, view):
        h, w, _ = view.shape
        q = (view >> 5).astype(_np.int32)
        code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
        counts = _np.bincount(code.ravel(), minlength=512)
        total = float(h * w)
        order = _np.argsort(-counts, kind='stable')
        out, static = [], self.static_mask()
        colors = [c for c in order[:24] if 3<=counts[c]<=.2*total]
        if not colors:
            return []
        if _cv is None:
            groups = (ctl_blobs(code==c,limit=12,min_n=2,img=view,static=static) for c in colors)
        else:
            rank = _np.full(512,-1,_np.int32)
            rank[colors] = _np.arange(len(colors))
            group = rank[code]
            y,x = _np.nonzero(group>=0)
            width = -(-w//CTL_CELL)+1
            cm = _np.zeros((-(-h//CTL_CELL),len(colors)*width),_np.uint8)
            rows,cols = y//CTL_CELL, x//CTL_CELL+group[y,x]*width
            cm[rows,cols] = 1
            n,lab = _cv.connectedComponents(cm)
            labels = lab[rows,cols]
            cnt = _np.bincount(labels,minlength=n)
            by_color = [[] for _ in colors]

            owner = _np.empty(n,_np.int32)
            owner[labels] = group[y,x]
            for label in (_np.flatnonzero(cnt[1:]>=2)+1).tolist():
                by_color[owner[label]].append(label)
            selected,ends = [],[0]
            for r,ids in enumerate(by_color):
                if ids:
                    sl = slice(r*width,(r+1)*width-1)
                    selected.extend(_blob_order(cnt,cm[:,sl],lab[:,sl],12,2,True,_np.asarray(ids)))
                ends.append(len(selected))
            blobs = _blob_stats(h,w,labels,x,y,cnt,selected,view,static)
            groups = (blobs[a:b] for a,b in zip(ends,ends[1:]))
        for group_blobs in groups:
            out.extend(b for b in group_blobs if b.n <= 0.04*total and b.w<=300 and b.h<=300)
            if len(out)>=80:
                break
        return out

    def _match(self, objs, u):
        t, cand = self.t, {}
        gx, gy, pk = self.shift
        known_shift = pk >= CTL_SHIFT_MIN
        if objs and self.tracks:
            ox,oy,on,orr,og,ob = _np.asarray([(r['x'],r['y'],r['n'],*r['rgb']) for r in self.tracks],_np.int32).T[:,:,None]
            x,y,n,red,green,blue = _np.asarray([(b.x,b.y,b.n,*b.rgb) for b in objs],_np.int32).T
            mask = (n*2>=on)&(n<=on*2)
            dx,dy = x-ox,y-oy
            near = (_np.abs(dx)<=CTL_TRACK_R)&(_np.abs(dy)<=CTL_TRACK_R)
            if known_shift:
                near |= (_np.abs(dx-gx)<=CTL_TRACK_R)&(_np.abs(dy-gy)<=CTL_TRACK_R)
            mask &= near & (_np.abs(red-orr)<=48)&(_np.abs(green-og)<=48)&(_np.abs(blue-ob)<=48)
            ii,jj = _np.nonzero(mask)
            for i,j in zip(ii.tolist(),jj.tolist()):
                tr,b = self.tracks[i],objs[j]
                d = _math.hypot(b.x-tr['x'],b.y-tr['y'])
                if known_shift:
                    d = min(d,_math.hypot(b.x-tr['x']-gx,b.y-tr['y']-gy))
                if d <= CTL_TRACK_R:
                    cand.setdefault(i,[]).append((d,j))
        pairs = []
        for i, lst in cand.items():
            lst.sort()
            pairs.extend((d, i, j) for d, j in lst)
        pairs.sort()
        ti, oj = set(), set()
        matched = []
        for d, i, j in pairs:
            if i in ti or j in oj:
                continue
            ti.add(i)
            oj.add(j)
            lst = cand[i]

            amb = len(lst) > 1 and lst[1][0] < max(1.5 * lst[0][0], lst[0][0] + 15)
            matched.append((self.tracks[i], objs[j], amb))


        mv = [(b.x, b.y, b.x - tr['x'], b.y - tr['y'], max(b.w, b.h)) for tr, b, amb in matched if not b.static]
        mv = _np.array(mv, _np.float32).reshape(-1, 5)
        for tr, b, amb in matched:
            if not amb and known_shift:
                dx, dy = b.x - tr['x'], b.y - tr['y']
                rx, ry = dx - gx, dy - gy
                shared = False
                m = _math.hypot(dx, dy)
                if m >= 4 and len(mv) > 2:
                    far = _np.hypot(mv[:, 0] - b.x, mv[:, 1] - b.y) > _np.maximum(120.0, 0.75 * (mv[:, 4] + max(b.w, b.h)))
                    same = _np.hypot(mv[:, 2] - dx, mv[:, 3] - dy) <= max(5.0, 0.25 * m)
                    shared = int((far & same).sum()) >= 2
                tr['hist'].append((u[0], u[1], rx, ry, self.u_prev[0], self.u_prev[1], shared))
                if u != (0.0, 0.0) and rx * u[0] + ry * u[1] >= 3:
                    tr['mt'] = t
            update_motion(tr, b, t, amb)
            tr.update(x=b.x, y=b.y, n=b.n, rgb=b.rgb, blob=b, seen=t)
        pr = self.prior
        for j, b in enumerate(objs):
            if j in oj:
                continue
            known = pr is not None and _near_rgb(b.rgb, pr[0]) and 0.5 <= b.n / max(1, pr[1]) <= 2.0
            self.tracks.append({'x': b.x, 'y': b.y, 'n': b.n, 'rgb': b.rgb, 'blob': b, 'seen': t, 'known': known,
                                'hist': _collections.deque(maxlen=24), 'mt': -1e9})
        self.tracks = [tr for tr in self.tracks if t - tr['seen'] <= 1.0][-150:]

    @staticmethod
    def _fit(h):
        n = len(h)
        best = (0.0, 0.0)
        for k in (0, 4):
            mux = sum(s[k] for s in h) / n
            muy = sum(s[k + 1] for s in h) / n
            mdx = sum(s[2] for s in h) / n
            mdy = sum(s[3] for s in h) / n
            cov = vu = vd = 0.0
            for s in h:
                ax, ay, bx, by = s[k] - mux, s[k + 1] - muy, s[2] - mdx, s[3] - mdy
                cov += ax * bx + ay * by
                vu += ax * ax + ay * ay
                vd += bx * bx + by * by
            if vu < 0.5 or vd < 1e-6:
                continue
            r = cov / _math.sqrt(vu * vd)
            if r > best[0]:
                best = (r, cov / vu)
        return best

    def me_track(self):
        if self._me[0] == self.t:
            return self._me[1]
        best = None
        scrolls = sum(1 for g in self.ghist if g[2] or g[3])
        if not self.follow and (self.follow_known or scrolls < 2):
            cands = []
            for tr in self.tracks:
                h, kn, b = tr['hist'], tr['known'], tr['blob']
                tr['r'] = 0.0
                if (tr['seen'] != self.t or b.static or len(h) < (4 if kn else CTL_ME_N)
                        or _key_events(h) < (1 if kn else CTL_ME_EV) or _responses(h) < (1 if kn else 2)
                        or not _sprite(b) or _worldly(h)):
                    continue
                r, gain = self._fit(h)
                tr['r'] = r
                if r >= (CTL_ME_R - 0.1 if kn else CTL_ME_R) and gain >= 2.0:
                    cands.append(tr)
            if cands:
                best = max(cands, key=lambda tr: tr['r'])

                near = [tr for tr in cands if _math.hypot(tr['x'] - best['x'], tr['y'] - best['y']) < 60]
                best = max(near, key=lambda tr: tr['n'])
                self.prior = (best['rgb'], best['n'])
            else:
                last = self.me_ref
                if (last is not None and self.t - last['seen'] <= 0.6 and not last['blob'].static
                        and _sprite(last['blob']) and not _worldly(last['hist'])
                        and any(tr is last for tr in self.tracks)):
                    h = last['hist']
                    if _key_events(h) < CTL_ME_EV or self._fit(h)[0] >= 0.3:
                        best = last
        self.me_ref = best
        self._me = (self.t, best)
        return best

    def me(self):
        tr = self.me_track()
        return tr['blob'] if tr is not None else None

    def describe(self):
        tr = self.me_track()
        if tr is not None:
            b = tr['blob']
            return (f'  player (its motion followed your movement keys over {len(tr["hist"])} observations): {b!r} '
                    f'rgb({b.r},{b.g},{b.b}) = s.me()')
        if self.moves < 8:
            return '  player: not identified yet (s.me() is None until movement keys have moved it)'
        if self.follow:
            return ('  player: the scene scrolls against your movement keys, so the camera follows the player, who '
                    'keeps its place on screen (usually near the middle; s.me() is None: steer by the scene)')
        return '  player: no object followed the movement keys (s.me() is None; find it by colour)'


def ctl_palette(cur, prev=None, k=9, tracker=None):
    h, w, _ = cur.shape
    static = tracker.static_mask() if tracker is not None else None
    q = (cur >> 5).astype(_np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    counts = _np.bincount(code.ravel(), minlength=512)
    total = float(h * w)
    lines, shown, bg = [], 0, None
    for c in _np.argsort(-counts, kind='stable'):
        nc = counts[c]
        if nc < max(4, total * 0.0002) or shown >= k:
            break
        mask = code == c
        r, g, b = (int(v) for v in cur[mask].mean(0))
        share = nc / total
        if not lines and share >= 0.25:
            lines.append(f'  background ({r},{g},{b}) {share:.0%}')
            bg = (r, g, b)
            continue
        if bg is not None and max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) < CTL_TOL:
            continue
        bl = ctl_blobs(mask, limit=999, min_n=2, static=static)
        if not bl:
            continue
        shown += 1
        more = f' (+{len(bl) - 6} more)' if len(bl) > 6 else ''
        lines.append(f'  ({r},{g},{b}) {100 * share:.1f}%: ' + ' '.join(map(repr, bl[:6])) + more)
    if prev is not None and prev.shape == cur.shape:
        mv = ctl_blobs(_np.abs(cur - prev).max(-1) > CTL_TOL, limit=6, min_n=2)
        lines.append('  moving now: ' + (' '.join(map(repr, mv)) if mv else 'nothing'))
    if tracker is not None:
        lines.append(tracker.describe())
    return '\n'.join(lines)


class _TrialView:
    def __init__(self, tr, t):
        import copy
        self.t, self.view, self.prev, self.dt = t, tr.view, tr.prev, tr.dt
        self.shift, self.mask, self.player = tr.shift, tr.static_mask(), copy.copy(tr.me())
        self.sources = tuple(p for p in getattr(tr,'sources',()) if p[0] is tr.view or p[0] is tr.prev)

        self.tracks = [dict(seen=t, x=b['x'], y=b['y'], rgb=b['rgb'], velocity=b.get('velocity'))
                       for b in getattr(tr,'tracks',()) if b['seen']==tr.t]

    def me(self):
        return self.player

    def static_mask(self):
        return self.mask
