import collections as _collections
import io
import numpy as np
import re
from PIL import Image, ImageDraw, ImageFont
from collections import deque
from .actions import _command_line, fmt_program, norm_key, parse_program


class _GridPlan(str):
    policy = pending = memory = None

    def __new__(cls, plan, grid, board, note):
        steps = []
        for action, expected in plan:
            if isinstance(action,list) and len(action)==2 and all(type(x) is int for x in action):
                cmd = _map_cells('cell %d %d'%tuple(action),grid)
            elif isinstance(action,list) and len(action)==4 and all(type(x) is int for x in action):
                ends = [_map_cells('cell %d %d'%tuple(pair),grid).split(' ',1)[1]
                        for pair in (action[:2],action[2:])]
                if ends[0]==ends[1]:
                    raise ValueError('drag needs different endpoints')
                cmd = 'drag '+' '.join(ends)
            elif isinstance(action,str) and re.fullmatch(r'\w+',action) and norm_key(action):
                cmd = 'tap '+norm_key(action)
            else:
                raise ValueError('expected (col,row), (col,row,col2,row2) or key name. '
                                 'For UI outside the board reply MODE: turns and ACT: click X Y (screen 0..999).')
            ops = parse_program('ACT: '+cmd)
            if len(ops)!=1 or ops[0]['op'] not in ('click','tap','drag'):
                raise ValueError('unsupported move')
            if expected is not None and not (isinstance(expected,list) and len(expected)==len(board)
                    and all(isinstance(row,list) and len(row)==len(board[0]) and
                            all(type(v) is int for v in row) for row in expected)):
                raise ValueError('each prediction must match board dimensions and contain integer IDs')
            steps.append((ops[0],expected))
        obj = super().__new__(cls,'Python proposed '+(f'{len(steps)} steps. '+note[:180]+' ' if len(steps)>64 else '')+fmt_program([op for op,_ in steps[:64]])+
                              ('. '+note if note and note!='No output; use print or result.' else ''))
        obj.steps, obj.start = steps,board
        return obj

    def batch(self):
        return [op for op,_ in self.steps[self.index:self.index+64]]

    def progress(self):
        return (f'Plan: {self.sent} sent, {self.index} checked, '
                f'{len(self.steps)-self.sent} unsent of {len(self.steps)}.')


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()
_GRID_CACHE = {}


def _line_board(im):
    a=im
    if min(a.shape[:2])<120:return
    axes=[]
    for b in (a,a.transpose(1,0,2)):
        gray=b[::max(1,len(b)//96),:,1].astype(np.int16)
        sig=np.r_[0.,(np.abs(np.diff(gray,axis=1))>10).mean(0)]
        v=np.maximum(0,sig-np.convolve(sig,np.ones(9)/9,'same'))
        power=v@v
        if power<.05:return
        ac=np.correlate(v,v,'full')[len(v)-1:]/power
        axes.append((sig,v,ac))
    n=min(240,min(a.shape[:2])//4)
    ac=axes[0][2][:n]*axes[1][2][:n]
    k=20+int(np.argmax(ac[20:]))
    if ac[k]<.045:return
    def fit(sig,v,p):
        offsets=np.arange(round(p))[:,None]
        seq=np.arange(int(len(v)/p)+1)
        loc=np.rint(offsets+p*seq).astype(int)
        vals=np.where(loc<len(v),v[loc.clip(max=len(v)-1)],0)
        cost=vals.sum(1)
        j=cost.argmax()
        return cost[j],j,vals[j]
    candidates=[k/i+d/20 for i in (1,2,3) if k/i>=19 for d in range(-10,11)]
    def merit(p):
        return p*fit(*axes[0][:2],p)[0]*fit(*axes[1][:2],p)[0]
    p=max(candidates,key=merit)
    sparse = []
    for sig,_,_ in axes:
        edges=np.flatnonzero(sig>.20)
        if len(edges)<2:
            break
        lo,hi = edges[0],edges[-1]
        count = round((hi-lo)/p)
        if count<6 or abs(hi-lo-count*p)>p*.08:
            break
        lines = np.linspace(lo,hi,count+1)
        if np.mean([max(sig[max(0,round(x)-1):round(x)+2])>.15 for x in lines])<.65:
            break
        sparse.append(tuple(lines))
    def centered(pairs, pitch):
        return all(abs(e[0]+e[-1]-len(sig))<pitch*.5 for e,(sig,_,_) in zip(pairs,axes))
    if len(sparse)==2 and any(sig.max()<.6 for sig,_,_ in axes) and centered(sparse,p):
        return tuple(sparse)
    edges = [np.flatnonzero(sig>.6) for sig,_,_ in axes]
    if all(len(e)>=2 for e in edges):
        spans = np.array([e[-1]-e[0] for e in edges])
        for j in np.argsort(ac[40:])[::-1][:3]+40:
            counts = np.rint(spans/(j/2)).astype(int)
            if min(counts)<6 or max(counts)>48 or ac[j]<.15:
                continue
            pitch = spans/counts
            if (np.ptp(pitch)<.2 and abs(pitch.mean()*2-j)<.5 and ac[round(pitch.mean())]>.1
                    and centered(edges,pitch.mean())):
                return tuple(tuple(np.linspace(e[0],e[-1],n+1)) for e,n in zip(edges,counts))
    result=[]
    for sig,v,_ in axes:
        score,j,z=fit(sig,v,p)
        good=np.flatnonzero(z>max(.035,.25*np.quantile(z,.9)))
        if len(good)<5 or len(good)<.6*(good[-1]-good[0]+1):return
        lo,hi=good[0],good[-1]
        lines=j+p*np.arange(lo,hi+1)
        inner=np.array([np.mean(sig[round(x)+3:round(y)-2]) for x,y in zip(lines,lines[1:])])
        lim=max(.03,3*np.median(inner))
        lines=lines[int(inner[0]>lim):len(lines)-int(inner[-1]>lim)]
        if len(lines)<5:return
        if np.median(inner) > .05:
            edges=np.flatnonzero(sig > .6)
            if len(edges)<2:return
            bounds=edges[0],edges[-1]
            if max(abs(x-y) for x,y in zip(bounds, (lines[0],lines[-1])))>p*1.25:return
            n=round((bounds[1]-bounds[0])/p)
            if abs(bounds[1]-bounds[0]-n*p)>p*.15:return
            lines=np.linspace(*bounds,n+1)
        def strength(x):
            return max(sig[max(0,round(x)-3):round(x)+4])
        if min(strength(lines[0]), strength(lines[-1])) < .25:return
        if any(strength(lines[i]) >= .95 * strength(lines[j]) for i,j in ((1,0),(-2,-1))):
            return
        result.append(tuple(lines))
    return tuple(result)


def _find_flat_board(arr: np.ndarray) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None]:
    h, w, _ = arr.shape
    s = 4
    small = arr[::s, ::s, :]
    sh, sw, _ = small.shape
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    q = (small // 16).astype(np.int32)
    keys = q[:, :, 0] * 256 + q[:, :, 1] * 16 + q[:, :, 2]
    vals, cnts = np.unique(keys, return_counts=True)
    for idx in np.argsort(-cnts)[:8]:
        if cnts[idx] < sh * sw * 0.12 or cnts[idx] > sh * sw * 0.85:
            continue
        k = int(vals[idx])
        c_est = np.array([(k // 256) * 16 + 8, ((k // 16) % 16) * 16 + 8, (k % 16) * 16 + 8], dtype=np.float32)
        if np.abs(c_est - bg).max() < 16:
            continue
        mask = np.abs(small.astype(np.float32) - c_est).max(axis=2) <= 18
        ys, xs = np.where(mask)
        if len(xs) < 100:
            continue
        x0, x1 = int(np.percentile(xs, 1)), int(np.percentile(xs, 99))
        y0, y1 = int(np.percentile(ys, 1)), int(np.percentile(ys, 99))
        if (x1 - x0 + 1) < sw * 0.25 or (y1 - y0 + 1) < sh * 0.25:
            continue
        sub_m = mask[y0:y1 + 1, x0:x1 + 1]
        ry = np.where(sub_m.mean(axis=1) >= 0.40)[0]
        rx = np.where(sub_m.mean(axis=0) >= 0.40)[0]
        if len(rx) < 20 or len(ry) < 20:
            continue
        bx0, bx1 = (x0 + int(rx[0])) * s, min(w, (x0 + int(rx[-1]) + 1) * s)
        by0, by1 = (y0 + int(ry[0])) * s, min(h, (y0 + int(ry[-1]) + 1) * s)
        sub_full = arr[by0:by1:2, bx0:bx1:2]
        m_full = np.abs(sub_full.astype(np.float32) - c_est).max(axis=2) <= 20
        if m_full.mean() < 0.45:
            continue
        bcol = np.median(sub_full[m_full], axis=0).astype(np.float32)
        strict = np.abs(sub_full.astype(np.float32) - bcol).max(axis=2) <= 8
        ry2 = np.where(strict.mean(axis=1) >= 0.45)[0]
        rx2 = np.where(strict.mean(axis=0) >= 0.45)[0]
        if len(rx2) < 40 or len(ry2) < 40:
            continue
        return (bx0 + 2*int(rx2[0]), by0 + 2*int(ry2[0]), bx0 + 2*int(rx2[-1]) + 2, by0 + 2*int(ry2[-1]) + 2), bcol
    return None, None


def _connected_blobs(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    h, w = mask.shape
    vis = np.zeros((h, w), dtype=bool)
    blobs = []
    ys, xs = np.where(mask)
    for y, x in zip(ys, xs):
        yi, xi = int(y), int(x)
        if vis[yi, xi]:
            continue
        q = deque([(yi, xi)])
        vis[yi, xi] = True
        x0 = x1 = xi
        y0 = y1 = yi
        area = 0
        while q:
            cy, cx = q.popleft()
            area += 1
            if cx < x0: x0 = cx
            if cx > x1: x1 = cx
            if cy < y0: y0 = cy
            if cy > y1: y1 = cy
            if cy > 0 and mask[cy - 1, cx] and not vis[cy - 1, cx]:
                vis[cy - 1, cx] = True; q.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not vis[cy + 1, cx]:
                vis[cy + 1, cx] = True; q.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not vis[cy, cx - 1]:
                vis[cy, cx - 1] = True; q.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not vis[cy, cx + 1]:
                vis[cy, cx + 1] = True; q.append((cy, cx + 1))
        blobs.append((x0, y0, x1 + 1, y1 + 1, area))
    return blobs


def _detect_implicit_board_grid(arr: np.ndarray):
    box, bcol = _find_flat_board(arr)
    if box is None or bcol is None:
        return None
    bx0, by0, bx1, by1 = box
    bw, bh = bx1 - bx0, by1 - by0
    pad = max(4, min(bw, bh)//40)
    outside = [arr[by0:by1:4, x] for x in (max(0,bx0-pad), min(arr.shape[1]-1,bx1+pad))
               if x < bx0 or x >= bx1]
    outside += [arr[y, bx0:bx1:4] for y in (max(0,by0-pad), min(arr.shape[0]-1,by1+pad))
                if y < by0 or y >= by1]
    if sum((np.abs(strip-bcol).max(1) <= 22).mean() > .35 for strip in outside) >= 2:
        return None
    sub = arr[by0:by1, bx0:bx1]
    s = 4
    fg = np.abs(sub[::s, ::s].astype(np.float32) - bcol).max(axis=2) > 22
    fg[:1, :] = fg[-1:, :] = fg[:, :1] = fg[:, -1:] = False
    blobs = _connected_blobs(fg)
    raw = []
    for x0, y0, x1, y1, area in blobs:
        tw, th = (x1 - x0) * s, (y1 - y0) * s
        fill = area / max(1, (x1 - x0) * (y1 - y0))
        if tw >= 24 and th >= 24 and tw <= bw * 0.75 and th <= bh * 0.75 and fill >= 0.55:
            raw.append((x0 * s, y0 * s, x1 * s, y1 * s, tw, th, fill))
    if not raw:
        return None
    singles = [r for r in raw if max(r[4], r[5]) / max(1, min(r[4], r[5])) <= 1.35 and r[4] <= bw * 0.45 and r[5] <= bh * 0.45 and r[6] >= 0.65]
    if singles:
        unit = float(np.median([min(r[4], r[5]) for r in singles]))
    else:
        unit = float(np.median([min(r[4], r[5]) for r in raw]))
    tiles = [r for r in singles if abs(min(r[4], r[5]) - unit) <= unit * 0.25]
    pts = [((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5) for r in tiles]
    for r in raw:
        if r in tiles:
            continue
        x0, y0, x1, y1, tw, th, fill = r
        nx_m = int(round(tw / (unit * 1.12)))
        ny_m = int(round(th / (unit * 1.12)))
        if 1 <= nx_m <= 4 and 1 <= ny_m <= 4 and (nx_m > 1 or ny_m > 1) and fill >= 0.60:
            if abs(tw / nx_m - unit) <= unit * 0.35 and abs(th / ny_m - unit) <= unit * 0.35:
                for ix in range(nx_m):
                    for iy in range(ny_m):
                        pts.append((x0 + (ix + 0.5) * tw / nx_m, y0 + (iy + 0.5) * th / ny_m))

    is_sq = 0.95 <= bw / max(1, bh) <= 1.05
    min_pts = 2 if is_sq else 3
    if len(pts) < min_pts or len(tiles) < 1:
        return None
    max_err = 0.10 if len(pts) == 2 else 0.14
    cxs = np.array([p[0] for p in pts], dtype=np.float64)
    cys = np.array([p[1] for p in pts], dtype=np.float64)

    best = None
    for cols in range(3, 17):
        dx = bw / cols
        if dx < unit * 0.95 or dx > unit * 1.50:
            continue
        err_x = float(np.abs((cxs / dx - 0.5) - np.round(cxs / dx - 0.5)).max())
        if err_x > max_err:
            continue
        for rows in ([cols] if is_sq else range(3, 17)):
            dy = bh / rows
            if dy < unit * 0.95 or dy > unit * 1.50 or max(dx, dy) / min(dx, dy) > 1.25:
                continue
            err_y = float(np.abs((cys / dy - 0.5) - np.round(cys / dy - 0.5)).max())
            if err_y > max_err:
                continue
            cells = {(int(round(cx / dx - 0.5)), int(round(cy / dy - 0.5))) for cx, cy in zip(cxs, cys)}
            if len(cells) != len(pts):
                continue
            score = err_x + err_y
            if best is None or score < best[0]:
                best = (score, cols, rows, dx, dy, err_x, err_y)
    if best is None:
        return None
    _, cols, rows, dx, dy, err_x, err_y = best
    return tuple(np.linspace(bx0, bx1, cols+1)), tuple(np.linspace(by0, by1, rows+1))


def _tile_lattice(a):
    small = a[::3,::3].astype(np.int16)
    rim = np.concatenate((small[0],small[-1],small[:,0],small[:,-1]))
    bg = rim[0]
    if (np.abs(rim-bg).max(1)>12).mean()>.02:
        return None
    mask = np.abs(small-bg).max(2)>32
    axes = []
    for dim in (0,1):
        edges = np.flatnonzero(np.diff(np.pad(mask.any(axis=dim).astype(int),1)))
        if not 6<=len(edges)<=32:
            return None
        left,right = edges[::2],edges[1::2]
        mid = (left+right)*1.5
        pitch = (mid[-1]-mid[0])/(len(mid)-1)
        if pitch<22 or np.max(abs(np.diff(mid)-pitch))>pitch*.07 or not np.all(
                (3*(right-left)>.72*pitch) & (3*(right-left)<pitch)):
            return None
        lines = mid[0]+(np.arange(len(mid)+1)-.5)*pitch
        if lines[0]<0 or lines[-1]>a.shape[1-dim]:
            return None
        axes.append(lines)
    xs,ys = axes
    dx,dy = xs[1]-xs[0],ys[1]-ys[0]
    if abs(dx-dy)>.12*dx:
        return None
    fill = [mask[round(y/3):round((y+dy)/3),round(x/3):round((x+dx)/3)].mean()
            for y in ys[:-1] for x in xs[:-1]]
    if np.mean(np.array(fill)>.48)>=.8 and all(v<.05 or v>.48 for v in fill):
        return xs,ys


class _SpriteGrid(tuple):
    pass


def _sprite_grid(a):
    stride=max(1,round(max(a.shape[:2])/220))
    z=a[::stride,::stride].astype(np.int16)
    hue=np.where(np.ptp(z,2)>55,1+3*z.argmax(2)+z.argmin(2),0)
    pts=[]
    for k in np.unique(hue):
        if not k: continue
        for l,t,r,b,n in _connected_blobs(hue==k):
            w,h=r-l,b-t
            if min(w,h)>=4 and max(w,h)<=min(w,h)*1.7 and n>.43*w*h:
                pts.append(((l+r-1)/2,(t+b-1)/2,max(w,h),k))
    if not 12<=len(pts)<=320: return
    xy=np.array(pts)
    x,y,size,color=xy.T
    dx,dy=np.abs(x-x[:,None]),np.abs(y-y[:,None])
    d=np.maximum(dx,dy)
    near=(np.minimum(dx,dy)<.16*d)&(size>.58*d)&(size<1.12*d)
    votes=d[near & near.T]
    if len(votes)<16: return
    pitch=np.bincount(np.rint(votes*2).astype(int)).argmax()/2
    pitch=np.mean(votes[abs(votes-pitch)<pitch*.14])
    good=(size>.56*pitch)&(size<1.15*pitch)
    for _ in range(2):
        fits=[]
        for axis in (x,y):
            phase=np.angle(np.exp(2j*np.pi*axis[good]/pitch).mean())/(2*np.pi)
            idx=np.rint(axis/pitch-phase)
            fits.append((idx,(idx+phase)*pitch))
        good &= np.maximum(abs(x-fits[0][1]),abs(y-fits[1][1]))<.2*pitch
        if good.sum()<12: return
        axes=[]
        for axis,(idx,_) in zip((x,y),fits):
            bins,count=np.unique(idx[good],return_counts=True)
            keep=bins[count>=2]
            if not 4<=len(keep)<=16 or keep[-1]-keep[0]>=16: return
            valid=good&(idx>=keep[0])&(idx<=keep[-1])
            centers=[np.median(axis[valid&(idx==k)]) for k in keep]
            p,offset=np.polyfit(keep-keep[0],centers,1)
            axes.append((offset+p*(np.arange(keep[-1]-keep[0]+2)-.5))*stride)
            good=valid
        pitch=np.mean([v[1]-v[0] for v in axes])/stride
    xs,ys=axes
    if any(v[0]<0 or v[-1]>n or abs((v[1]-v[0])/stride-pitch)>.05*pitch
           for v,n in zip(axes,a.shape[1::-1])): return
    occupied=set(zip(fits[0][0][good],fits[1][0][good]))
    if len(occupied)<.35*(len(xs)-1)*(len(ys)-1) or len(set(color[good]))<2:
        return
    def samples(lines,limit):
        pitch=lines[1]-lines[0]
        centers=lines[0]+(np.arange(-1,len(lines))+.5)*pitch
        return np.clip(np.rint(centers[:,None]+np.linspace(-.3,.3,5)*pitch).astype(int),0,limit-1)
    ix,iy=samples(xs,a.shape[1]),samples(ys,a.shape[0])
    chips=a[iy[:,None,:,None],ix[None,:,None,:]].astype(np.int16)
    inside=chips[1:-1,1:-1].reshape(-1,5,5,3)
    colored=np.ptp(inside,axis=3).mean((1,2))>55
    if colored.sum()<.5*len(inside): return
    refs=inside[colored].reshape(-1,75)
    def repeats(edge):
        return sum(np.abs(refs-c.reshape(75)).mean(1).min()<24 for c in edge)>=2
    for j,(lines,limit,tiles) in enumerate(zip(axes,a.shape[1::-1],(chips.swapaxes(0,1),chips))):
        step=lines[1]-lines[0]
        if lines[0]>=step and repeats(tiles[0,1:-1]):
            lines=np.r_[lines[0]-step,lines]
        if lines[-1]+step<=limit and repeats(tiles[-1,1:-1]):
            lines=np.r_[lines,lines[-1]+step]
        axes[j]=lines
    return tuple(axes)


class _GutterGrid(tuple):

    def visible(self, frame):
        a = np.asarray(frame)
        for image,(edges,minimum) in zip((a,a.transpose(1,0,2)),self.edges):
            d = image[::3,edges].astype(np.int16) - image[::3,edges-1]
            if (np.abs(d).max(2)>8).sum(0).min() < minimum:
                return False
        return True


def _gutter_grid(a, description):
    from itertools import combinations
    m = re.search(r'\b(\d+)\s*[x×]\s*(\d+)\s+(?:grid|board)\b', description or '', re.I)
    if not m or not all(3 <= int(n) <= 20 for n in m.groups()):
        return
    axes, pitches, checks = [], [], []
    for image, n in zip((a, a.transpose(1, 0, 2)), map(int, m.groups())):
        diff = np.diff(image[::3].astype(np.int16), axis=1)
        strength = np.r_[0, (np.abs(diff).max(2) > 8).sum(0)]
        edges = sorted(i for i in strength.argsort()[-8*n:] if strength[i] > .12*len(diff))
        if len(edges) < 2*n:
            return
        left, right = np.array(list(combinations(edges, 2))).T
        pitch = (right-left)[:, None]/n
        widths = np.arange(2, round(.24*pitch.max())+1)
        pair, index = np.where((widths >= .05*pitch) & (widths <= .24*pitch) & (pitch >= 24))
        if not len(pair):
            return
        gap = widths[index]
        step = (right[pair]-left[pair]-gap)/n
        starts = np.rint(np.arange(n+1)*step[:, None]+left[pair, None]).astype(int)
        peak = np.lib.stride_tricks.sliding_window_view(np.pad(strength, 2), 5).max(1)
        votes = peak[np.c_[starts, starts+gap[:, None]]]
        scores = votes.sum(1)*(votes.min(1) >= .26*step*n/3)
        k = scores.argmax()
        if not scores[k]:
            return
        target = np.r_[starts[k],starts[k]+gap[k]]
        nearby = (target[:,None]+np.arange(-2,3)).clip(1,len(strength)-1)
        checks.append((nearby[np.arange(len(target)),strength[nearby].argmax(1)],.26*step[k]*n/3))
        axes.append(starts[k]+gap[k]/2)
        pitches.append(step[k])
    if abs(pitches[0]/pitches[1]-1) < .08:
        grid = _GutterGrid(axes)
        grid.edges = checks
        return grid


def _board(frame, crop, cache, description=None):
    key = frame.size, crop
    sig = np.asarray(frame.resize((96, 64), Image.NEAREST), dtype=np.int16)
    if cache and key == cache[0]:
        delta = np.max(np.abs(sig-cache[1]), axis=2)
        if np.mean(delta > 24) < (.016 if cache[2] else .002):
            return cache[2], cache
    a = np.asarray(frame)
    gutters = _gutter_grid(a, description)
    raw = gutters or _line_board(a) or _detect_implicit_board_grid(a) or _tile_lattice(a)
    sprite = raw is None
    if sprite:
        raw = _sprite_grid(a)
    result = None
    if raw:
        l,t,r,b = crop or (0,0,*frame.size)
        xs,ys = raw
        if l <= xs[0] < xs[-1] <= r and t <= ys[0] < ys[-1] <= b:
            result = tuple(tuple((float(q)-lo)/(hi-lo) for q in lines)
                           for lines,lo,hi in ((xs,l,r),(ys,t,b)))
            if sprite:
                result = _SpriteGrid(result)
            elif gutters:
                result = _GutterGrid(result)
                result.edges = gutters.edges
    if result and cache and key == cache[0] and cache[2]:
        if any(len(a) == len(b) and abs(a[0]-b[0]) > (a[1]-a[0])/2
               for a,b in zip(result,cache[2])):
            return None, None
    return result, (key,sig,result)


class BoardReader:
    def __init__(self):
        self.tiles = []
        self.shape = None
        self.history = deque(maxlen=160)
        self.pending = deque(maxlen=3)
        self.moves = deque(maxlen=self.history.maxlen)
        self.boundaries = deque(maxlen=self.history.maxlen)
        self.comparison = ''

    def ingest(self,raw,box,grid):
        for command,before,after,old,new,crop in self.pending:
            if grid and box==crop and all(len(a)==len(b)==len(c) for a,b,c in zip(grid,old,new)):
                first,last = self.read(raw(before),old),self.read(raw(after),new)
                if first and last:
                    self.record(command,first,last,old)
        self.pending.clear()

    def record(self,cmd,before,after,grid,expected=None):
        move = None
        tap = re.fullmatch(r'tap (\S+)',cmd)
        pointer = re.fullmatch(r'(?:click (\d+) (\d+)|drag (\d+) (\d+) (\d+) (\d+))',cmd)
        if tap:
            move = tap[1]
        elif pointer and grid:
            coords = [v for v in pointer.groups() if v is not None]
            axes = tuple(grid)*(len(coords)//2)
            xy = tuple(int(np.searchsorted(axis,int(v)/999,side='right'))-1
                       for axis,v in zip(axes,coords))
            if all(0<=i<len(axis)-1 for i,axis in zip(xy,axes)):
                move = xy
        while before and len(self.history) >= max(1, 24000//max(1,len(before)*len(before[0]))):
            self.history.popleft()
            self.moves.popleft()
            self.boundaries.popleft()
        boundary = self._boundary(before, after, expected)
        self.boundaries.append(boundary)
        self.history.append((cmd,before,after))
        self.moves.append(move)
        if boundary:
            self.comparison = ''
        elif isinstance(move,tuple) and before and after:
            mismatch = expected is not None and expected!=after
            note = self.contrast(len(self.history)-1,mismatch)
            self.comparison = note

    def _boundary(self, before, after, expected):
        if not before or not after or before == after or expected == after:
            return False
        reset = any(after == old for _,old,_ in self.history)
        if not reset and expected is None:
            return False
        values = [v for row in before for v in row]
        bg, count = _collections.Counter(values).most_common(1)[0]
        if count*2 <= len(values):
            return False
        def occupied(b):
            return {(x,y) for y,row in enumerate(b) for x,v in enumerate(row) if v != bg}
        new, old = occupied(after), occupied(before)
        added = new - old
        if len(added)<2 or 2*len(added)<len(new):
            return False
        return (reset and len(new)>len(old)) or (expected is not None and
                len(new)>len(occupied(expected)) and len(new-occupied(expected))>=2 and
                any(before[y][x]!=after[y][x] for x,y in old))

    def contrast(self,index,mismatch):
        def sample(k,offset):
            x,y = self.moves[k]
            x,y = x+offset[0],y+offset[1]
            _,b,t = self.history[k]
            return (b[y][x],t[y][x]) if 0<=y<len(b) and 0<=x<len(b[y]) else ('edge','edge')
        def effect(k):
            _,b,t = self.history[k]
            x,y = self.moves[k]
            return {(i-x,j-y):(v,t[j][i]) for j,row in enumerate(b) for i,v in enumerate(row)
                    if v!=t[j][i]}
        if not isinstance(self.moves[index],tuple) or len(self.moves[index])!=2:
            return ''
        key = sample(index,(0,0))[0]
        now = effect(index)
        if len(now)>12:
            return ''
        other = None
        for j in range(index-1,-1,-1):
            if self.boundaries[j] or not isinstance(self.moves[j],tuple) or len(self.moves[j])!=2 or sample(j,(0,0))[0]!=key:
                continue
            old = effect(j)
            if old==now and not mismatch:
                return ''
            if old!=now and len(old)<=12 and other is None:
                other = j,old
                if mismatch:
                    break
        if other:
            j,old = other
            offsets = sorted(set(old)|set(now)|{(0,0)},key=lambda p:(abs(p[0])+abs(p[1]),p))[:6]
            def row(k):
                return ' '.join('%s>%s'%sample(k,p) for p in offsets)
            return (f'Same clicked ID {key}, different effects. Relative offsets {offsets}: '
                    f'history[{j}] {row(j)} vs history[{index}] {row(index)}. '
                    'Compare unchanged context too. Test a conditional rule, not the latest patch.')
        return ''

    def describe(self, board):
        groups = {}
        for y,row in enumerate(board):
            for x,k in enumerate(row):
                groups.setdefault(k,[]).append((x,y))
        poses = {}
        objects = {}
        for k,xy in sorted(groups.items()):
            tile = self.tiles[k]
            shape = tile[:-3].reshape(18,18)
            family,rot = k,0
            if shape.std()>10 and len(groups)<=32:
                ink = np.abs(shape-np.median(shape))
                yy,xx = np.where(ink>ink.max()*.5)
                glyph = ink[yy.min():yy.max()+1,xx.min():xx.max()+1]
                norm = np.asarray(Image.fromarray(glyph).resize((12,12),Image.BILINEAR))
                norm = norm / max(1,float(np.sqrt(np.mean(norm**2))))
                for other,template in poses.items():
                    errors = [np.mean((np.rot90(template,-i)-norm)**2) for i in range(4)]
                    if min(errors)<.16:
                        family,rot = other,90*int(np.argmin(errors))
                        break
                if family==k:
                    poses[k] = norm
            objects[k] = dict(cells=xy,rgb=tuple(map(round,tile[-3:])),shape=family,rotation=rot)
        return objects

    def read(self, image, grid):
        xs,ys = grid
        shape = (len(ys)-1,len(xs)-1)
        if self.shape != shape:
            self.tiles.clear()
            self.history.clear()
            self.moves.clear()
            self.boundaries.clear()
            self.comparison = ''
            self.shape = shape
        h,w = shape
        bounds = tuple(round(p*n) for p,n in zip((xs[0],ys[0],xs[-1],ys[-1]),image.size*2))
        im = image.crop(bounds).resize((w*24,h*24),Image.BILINEAR)
        cells = np.asarray(im,dtype=np.float32).reshape(h,24,w,24,3).transpose(0,2,1,3,4)
        if h*w<=144 and not isinstance(grid,_GutterGrid):
            bg = np.median(cells[:,:,::4,::4].reshape(-1,3),axis=0)
            if (np.abs(cells-bg).max(-1)<12).mean()>.35:
                cells = cells.copy()
                for j,i in np.argwhere((np.abs(cells-bg).max(-1)>18).mean((2,3))>.2):
                    bounds = (xs[i],ys[j],xs[i+1],ys[j+1])
                    l,t,r,b = (round(p*n) for p,n in zip(bounds,image.size*2))
                    dx,dy = (r-l)//8,(b-t)//8
                    tile = image.crop((l-dx,t-dy,r+dx,b+dy))
                    distance = np.abs(np.asarray(tile)-bg).max(2)
                    mask = distance>max(18, .4*np.median(distance[dy:dy+b-t,dx:dx+r-l]))
                    def central(axis):
                        indices = np.flatnonzero(mask.mean(axis)>.35)
                        return max(np.split(indices,np.flatnonzero(np.diff(indices)>1)+1),key=len)
                    x,y = central(0),central(1)
                    if len(x)>.4*tile.width and len(y)>.4*tile.height:
                        obj = tile.crop((x[0],y[0],x[-1]+1,y[-1]+1))
                        cells[j,i] = np.asarray(obj.resize((24,24),Image.BILINEAR))
        cores = cells[:,:,3:-3,3:-3].reshape(h*w,-1,3)
        patches = cores.mean(2)
        patches -= patches.mean(1,keepdims=True)
        if isinstance(grid,_GutterGrid):
            a = cells[:,:,2:-2,2:-2].mean(4)
            a = (a[:,:,:-2]+2*a[:,:,1:-1]+a[:,:,2:])*.25
            patches = ((a[:,:,:,:-2]+2*a[:,:,:,1:-1]+a[:,:,:,2:])*.25).reshape(h*w,-1)
            patches -= patches.mean(1,keepdims=True)
        colors = cores.mean(1)
        if isinstance(grid,_SpriteGrid):
            colors = cells[:,:,7:17,7:17].mean((2,3)).reshape(h*w,3)
            pooled = patches.reshape(-1,3,6,3,6).mean((2,4))
            patches = pooled.repeat(6,1).repeat(6,2).reshape(h*w,-1)
        bank = np.empty((1024,patches.shape[1]+3),np.float32)
        if self.tiles:
            bank[:len(self.tiles)] = self.tiles
        labels = []
        for p,col,contrast in zip(patches,colors,patches.std(1)):
            n = len(self.tiles)
            if n:
                candidates = np.flatnonzero(np.abs(bank[:n,-3:]-col).max(1)<20)
                if len(candidates):
                    templates = bank[candidates,:-3]
                    err = ((templates-p)**2).mean(1)
                    limit = max(18 if isinstance(grid,_SpriteGrid) else 5,contrast*.20)
                    if h*w<=144 and not isinstance(grid,_SpriteGrid) and contrast>3:
                        limit = max(2,contrast*.30)
                        if err.min()>limit**2:
                            shifts = np.lib.stride_tricks.sliding_window_view(p.reshape(18,18),(16,16))
                            if isinstance(grid,_GutterGrid):
                                shifts = np.concatenate((shifts,(shifts[1:]+shifts[:-1])*.5))
                                shifts = np.concatenate((shifts,(shifts[:,1:]+shifts[:,:-1])*.5),axis=1)
                            delta = templates.reshape(-1,18,18)[:,None,None,1:-1,1:-1]-shifts
                            err = (delta*delta).mean((-2,-1)).min((1,2))
                    best = int(err.argmin())
                    if err[best]<limit**2:
                        labels.append(int(candidates[best]))
                        continue
            if n==len(bank):
                return None
            bank[n,:-3],bank[n,-3:] = p,col
            self.tiles.append(bank[n].copy())
            labels.append(n)
        return [labels[i:i+w] for i in range(0,len(labels),w)]


def _marks(frame,grid):
    xs,ys = grid
    w,h = len(xs)-1,len(ys)-1
    box = tuple(round(q*n) for q,n in zip((xs[0],ys[0],xs[-1],ys[-1]),frame.size*2))
    im = frame.crop(box).resize((12*w,12*h),Image.BILINEAR)
    cells = np.asarray(im,dtype=np.int16).reshape(h,12,w,12,3).transpose(0,2,1,3,4)
    a = cells[:,:,1:-1,1:-1].reshape(-1,100,3)
    contrast = np.abs(a-np.median(a[:,::8],axis=(0,1))).max(2)
    hits = np.argpartition(contrast,-5,axis=1)[:,-5:]
    return a[np.arange(len(a))[:,None],hits].mean(1).round().astype(int)


def _probe_changes(a,b,w,events=None):
    if (np.abs(a-b).max(1)>45).mean()>.3:
        return 'broad change; do not infer a single transition'
    def xy(i):
        return f'{i%w},{i//w}'
    def local(ids,k):
        return ids[(abs(ids%w-k%w)<=1)&(abs(ids//w-k//w)<=1)]
    notes = []
    for i in np.argsort(-np.ptp(a,axis=1))[:16]:
        near = np.flatnonzero(np.abs(a-a[i]).max(1)<32)
        if len(near)>6:
            continue
        dst = local(np.flatnonzero(np.abs(b-a[i]).max(1)<32),i)
        if not len(dst):
            if events is not None:
                events.append((a[i], 'lost'))
            notes.append((False,len(near),f'{",".join(map(str,a[i]))}@{xy(i)}>lost'))
        elif len(dst)==1 and len(local(near,dst[0]))==1:
            j = dst[0]
            if events is not None:
                events.append((a[i], 'still' if i==j else 'moved'))
            notes.append((i==j,len(near),f'{",".join(map(str,a[i]))}@{xy(i)}>'+("same" if i==j else xy(j))))
    for i in np.argsort(-np.ptp(b,axis=1))[:16]:
        near = np.flatnonzero(np.abs(b-b[i]).max(1)<32)
        if len(near)<=6 and not len(local(np.flatnonzero(np.abs(a-b[i]).max(1)<32),i)):
            notes.append((False,len(near),f'new:{",".join(map(str,b[i]))}@{xy(i)}'))
    return ' '.join(t for _,_,t in sorted(notes,key=lambda r:(r[1],r[0]))[:10])


def _margin_delta(before, after, grid):
    w,h = before.size
    xs,ys = grid
    l,r = round(w*xs[0]),round(w*xs[-1])
    t,b = round(h*ys[0]),round(h*ys[-1])
    pairs = []
    for box in ((0,0,w,t),(0,b,w,h),(0,t,l,b),(r,t,w,b)):
        if min(box[2]-box[0],box[3]-box[1])<5:
            continue
        a,c = before.crop(box),after.crop(box)
        d = np.abs(np.asarray(a,dtype=np.int16)-np.asarray(c)).max(2)>55
        if d.sum()<4 or d.mean()>.18:
            continue
        y,x = np.nonzero(d)
        for group in np.split(np.arange(len(y)),np.flatnonzero(np.diff(y)>16)+1)[:3]:
            xx = np.sort(x[group])
            for cols in np.split(xx,np.flatnonzero(np.diff(xx)>245)+1):
                if len(cols)<4: continue
                rect = (max(0,int(cols[0])-175),max(0,int(y[group[0]])-9),
                        min(a.width,int(cols[-1])+50),min(a.height,int(y[group[-1]])+10))
                if rect[3]-rect[1]<=70:
                    pairs.append((len(cols),a.crop(rect),c.crop(rect)))
    return sorted(pairs,key=lambda z:-z[0])[:3]


class TurnExperience:
    def __init__(self):
        self.path = deque(maxlen=128)
        self.examples = deque(maxlen=24)
        self.probes = deque(maxlen=4)
        self.observations = deque(maxlen=24)
        self.contrasts = deque(maxlen=3)
        self.pending = []
        self.before = None

    @staticmethod
    def patches(frame, grid):
        xs, ys = grid
        cols, rows = len(xs)-1, len(ys)-1
        box = tuple(round(q*n) for q,n in zip((xs[0],ys[0],xs[-1],ys[-1]), frame.size*2))
        im = frame.crop(box).convert('L').resize((cols*12, rows*12), Image.BILINEAR)
        return np.asarray(im, dtype=np.int16).reshape(rows,12,cols,12).transpose(0,2,1,3)[:,:,1:-1,1:-1].copy()

    def feedback(self,frame,grid,crop):
        self.panel = None
        probes = list(self.probes)
        self.probes.clear()
        if not probes or not grid:
            return ''
        lines = []
        prev = frame.crop(crop) if crop else frame
        last = _marks(prev,grid)
        strips, batch = [], []
        for e,data,old,box in reversed(probes):
            if (box!=crop or not old or e.get('ack')!='accepted' or e.get('replaced')
                    or e.get('change') is None or e.get('accepted') is False
                    or any(len(a)!=len(b) or max(abs(x-y) for x,y in zip(a,b))>.01 for a,b in zip(old,grid))):
                break
            image = Image.open(io.BytesIO(data))
            if image.size!=frame.size:
                break
            view = (image.crop(box) if box else image).convert('RGB')
            first = _marks(view,grid)
            events = []
            diff = _probe_changes(first,last,len(grid[0])-1,events)
            batch.append((e['t'],events,e['cmd'],diff))
            pairs = _margin_delta(view,prev,grid)
            if pairs:
                strips.append((e['t'],pairs))
            if diff or pairs:
                lines.append(f"{e['t']:.1f}s {e['cmd']}: {diff}")
                if e.get('hypothesis'):
                    lines.append('Prior PLAN (untested; compare to the next observation): '+e['hypothesis'])
            last,prev = first,view
        for t,events,cmd,diff in reversed(batch):
            if '>lost' in diff:
                facts = sorted(diff.split(), key=lambda x: '>lost' not in x)[:4]
                self.contrasts.append(f"{t:.1f}s {cmd}: " + ' '.join(facts))
            if events:
                self.observations.append((t,events))
            else:
                self.observations.clear()
        if not lines:
            return ''
        if strips:
            rows = []
            for tm,pairs in reversed(strips):
                height = max(32,max(a.height for _,a,_ in pairs))
                row = Image.new('RGB',(1024,height*2+4),(36,36,36))
                draw = ImageDraw.Draw(row)
                for j,label in enumerate((f'{tm:.1f}s','after')):
                    draw.text((4,j*(height+4)),label,fill='white',font=ImageFont.load_default())
                x = 70
                for _,a,c in pairs:
                    width = min(round(a.width*height/a.height),940//len(pairs))
                    for j,im in enumerate((a,c)):
                        row.paste(im.resize((width,height)),(x,j*(height+4)))
                    x += width+4
                rows.append(row.crop((0,0,x,row.height)))
            self.panel = Image.new('RGB',(max(r.width for r in rows),sum(r.height+4 for r in rows)))
            y = 0
            for row in rows:
                self.panel.paste(row,(0,y))
                y += row.height+4
        evidence = []
        for rgb,_ in batch[0][1]:
            if any(np.max(abs(rgb-old))<32 for old,_ in evidence):
                continue
            seen = [(t,{kind for c,kind in marks if np.max(abs(c-rgb))<32})
                    for t,marks in self.observations]
            moves = [t for t,k in seen if 'moved' in k]
            lost = [t for t,k in seen if 'lost' in k]
            if moves or lost:
                evidence.append((rgb, f'{",".join(map(str,rgb))}: moved {len(moves)} turns, '
                                      + (f'last lost {lost[-1]:.1f}s' if lost else 'no loss seen')))
        if evidence:
            lines.insert(0,'Recent similar colours (not identities): ' + ' | '.join(s for _,s in evidence[:4])
                         + '. Compare a loss to ordinary motion on the indicated turns. If the effect is untested, '
                           'try a safe interaction rather than assuming danger or benefit.')
        return ('Accepted key probes, possible local matches RGB@col,row>next (same = same cell; '
                'lost/new = no nearby match, not proof of removal/spawn). Compare each action with its own '
                'outcome, even without displacement. Test competing explanations before repeating a failed plan.\n'
                + '\n'.join(reversed(lines)))

    def sent(self, entry, frame, grid, crop):
        if grid and entry.get('tool')=='press_key' and entry['cmd'].startswith('tap '):
            self.probes.append((entry,frame,grid,crop))
        else:
            self.probes.clear()
        if not self.pending:
            self.before = None
            if grid:
                image = Image.open(io.BytesIO(frame))
                self.before = self.patches(image.crop(crop) if crop else image, grid)
        self.pending.append(entry)

    def observe(self, frame, grid):
        entries, self.pending = self.pending, []
        old, self.before = self.before, None
        if not grid or old is None or not entries or any(
                e.get('ack') != 'accepted' or e.get('replaced') or e['change'] is None for e in entries):
            self.path.clear()
            return ''
        cur = self.patches(frame, grid)
        if cur.shape != old.shape:
            self.path.clear()
            return ''
        cols = cur.shape[1]
        def label(i):
            return f'({i%cols},{i//cols})'
        def fingerprint(a):
            return a.reshape(*a.shape[:2],5,2,5,2).mean((3,5)).astype(np.int16)
        state, now = fingerprint(old), fingerprint(cur)
        def same(a,b):
            if a.shape != b.shape:
                return False
            diff = np.abs(a-b)
            return diff.max() < 32 and diff.mean((2,3)).max() < 12
        if self.path and not same(self.path[-1][1],state):
            self.path.clear()
        actions = []
        for e in entries:
            cmd = e['cmd']
            drag = re.fullmatch(r'drag (\d+) (\d+) (\d+) (\d+)(?: \d+)?',cmd)
            if drag:
                x,y,u,v = map(int,drag.groups())
                cmd = f'drag dx={u-x:+} dy={v-y:+}'
            actions.append(cmd)
        cmd = '; '.join(actions)
        delta = np.abs(old-cur).mean((2,3)).ravel()
        changed = np.flatnonzero(delta > 16)
        effect = 'no clear cell change'
        if len(changed):
            effect = 'changed ' + ' '.join(map(label,changed[:8]))
            if len(changed)>8:
                effect += f' (+{len(changed)-8} more)'
        a,b = old.reshape(-1,100),cur.reshape(-1,100)
        if 1 < len(changed) <= 8 and len(entries) == 1 and 'target' in entries[0]:
            matches = []
            for i in changed:
                if a[i].std() <= 12:
                    continue
                hits = np.flatnonzero(np.abs(b[changed]-a[i]).mean(1)<16)
                if len(hits)==1:
                    j = changed[hits[0]]
                    if np.count_nonzero(np.abs(a[changed]-b[j]).mean(1)<16)==1:
                        matches.append(label(i)+'->'+label(j))
                        xy = entries[0]['target']
                        if (cmd.startswith('click ') and len(changed)==2
                                and all(axis[k] <= pos/999 < axis[k+1]
                                        for axis,k,pos in zip(grid,(i%cols,i//cols),xy))):
                            self.examples.append((a[i].copy(), (j%cols-i%cols,j//cols-i//cols)))
            if matches:
                effect += '; similar patches ' + ', '.join(matches[:4])
        self.path.append((state,now,cmd,effect))
        short = cmd if len(cmd)<=96 else cmd[:38]+' ... '+cmd[-50:]
        lines = [f'SDK accepted: {short}. Approximate visual changes (not a full ID diff): {effect}.']
        if not len(changed) and same(state,now):
            if re.fullmatch(r'wait(?: \d+)?',cmd):
                lines.append('Waiting left this board unchanged. Unless a timer or animation matters, '
                             'try a move or compute a plan now.')
            elif any(c==cmd and same(start,state) and same(end,state)
                     for start,end,c,_ in list(self.path)[:-1]):
                lines.append('Repeated input without visible effect. Recheck the rule or try a different '
                             'action; repeat only if timing or hidden state matters.')
        prior = [(i,c,r) for i,(start,_,c,r) in enumerate(self.path) if same(start,now)]
        if prior:
            lines.append('Similar layout before (not proof a move fails): ' + ' | '.join(
                f'{c[:48]}: {r[:80]}, back after {len(self.path)-i} plans' for i,c,r in prior[-3:]))
            route = [p[2][:45] for p in list(self.path)[prior[-1][0]:]]
            if len(route)>1:
                lines.append('Return path: '+' / '.join(route if len(route)<=4 else route[:2]+['...']+route[-2:]))
        if self.examples:
            seen = {}
            for patch,shift in self.examples:
                for i in np.flatnonzero(np.abs(b-patch).mean(1)<16):
                    seen.setdefault(i,set()).add(shift)
            hints = [f'{label(i)} {next(iter(shifts))}' for i,shifts in seen.items() if len(shifts)==1]
            if hints:
                lines.append('Past click on similar shape, observed (dc,dr): '+'; '.join(hints[:3]))
        return '\n'.join(lines)


def _map_cells(act, board):
    if not board:
        raise ValueError('no grid on NOW')
    parts = re.split(r'([;|])', _command_line(act))
    for i, part in enumerate(parts):
        if not re.search(r'\bcell\b', part, re.I):
            continue
        m = re.fullmatch(r'\s*cell\s+([0-9]+)\s+([0-9]+)\s*', part, re.I)
        if not m:
            raise ValueError('expected cell col row')
        xy = []
        for axis, idx in zip(board, map(int, m.groups())):
            if idx >= len(axis)-1:
                raise ValueError('cell outside grid')
            xy.append(round(999*(axis[idx]+axis[idx+1])/2))
        parts[i] = f'click {xy[0]} {xy[1]}'
    return ''.join(parts)


def _board_overlay(im, xs, ys):
    d = ImageDraw.Draw(im, 'RGBA')
    w,h = im.size
    xx,yy = [round(x*(w-1)) for x in xs], [round(y*(h-1)) for y in ys]
    font = _font(max(10,min(15,(xx[1]-xx[0])//2,(yy[1]-yy[0])//2)))
    for vertical, lines, a, b, extent in ((True,xx,yy[0],yy[-1],h),(False,yy,xx[0],xx[-1],w)):
        for i,v in enumerate(lines):
            d.line((v,a,v,b) if vertical else (a,v,b,v), (50,235,226,115))
            if i:
                mid = (v+lines[i-1])//2
                off = b+10 if b+19<extent else a-10
                d.text((mid,off) if vertical else (off,mid),str(i-1),font=font,anchor='mm',
                       fill='gold',stroke_width=1,stroke_fill='black')


def grid_overlay(img):
    im = img.convert('RGBA')
    w, h = im.size
    layer = _GRID_CACHE.get((w, h))
    if layer is None:
        if len(_GRID_CACHE) >= 8:
            _GRID_CACHE.pop(next(iter(_GRID_CACHE)))
        layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        fs = max(10, min(w, h) // 45)
        font = _font(fs)
        for v in range(100, 1000, 100):
            x = round(v * (w - 1) / 999)
            y = round(v * (h - 1) / 999)
            d.line([(x, 0), (x, h)], fill=(255, 0, 255, 46), width=1)
            d.line([(0, y), (w, y)], fill=(255, 0, 255, 46), width=1)
            for (tx, ty) in ((x + 2, 1), (1, y + 1)):
                d.rectangle([tx - 1, ty - 1, tx + 3 * fs * 0.62, ty + fs + 1], fill=(0, 0, 0, 120))
                d.text((tx, ty), str(v), fill=(255, 255, 255, 220), font=font)
        _GRID_CACHE[(w, h)] = layer
    return Image.alpha_composite(im, layer).convert('RGB')
TURN_SETTLE_S = 0.8
TURN_SETTLE_MAX_S = 3.0
TURN_QUIET_S = 3.0
TURN_LIVE_EPS = 0.008
