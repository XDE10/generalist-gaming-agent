def be_ui_candidates(cur):
    """Shared bounded gradients, validated grid cells, vector rectangles and foreground."""
    if cur is None or getattr(cur, 'ndim', 0) != 3 or cur.shape[2] < 3 or min(cur.shape[:2]) < 3:
        return ()
    H, W = cur.shape[:2]
    sy, sx = (H + 63) // 64, (W + 95) // 96
    sub = cur[::sy, ::sx, :3]
    if sub.dtype.kind == 'f':
        sub = _BENP.nan_to_num(_BENP.rint(sub), nan=0, posinf=255, neginf=0)
    sub = sub.clip(0, 255).astype(_BENP.int16, copy=False)
    sh, sw = sub.shape[:2]
    hud = sh * 12 // 100
    dv, dh = _rgb_abs_max(sub[1:], sub[:-1]), _rgb_abs_max(sub[:, 1:], sub[:, :-1])
    grid = _be_grid_candidates(cur)
    if grid: return grid
    def dedup(boxes, cap=10, packed=False):
        if not len(boxes): return []
        boxes = _BENP.asarray(boxes)
        centers = boxes[:,:2] if packed else (boxes[:,:2]+boxes[:,2:])*(sx*999,sy*999)//(2*W,2*H)
        out = []
        blocked = _BENP.zeros(len(boxes), dtype=bool)
        for _ in range(min(cap, len(boxes))):
            i = int(blocked.argmin())
            if blocked[i]: break
            b = tuple(boxes[i].tolist())
            out.append(b if packed else (int(centers[i,0]), int(centers[i,1]),
                b[0]*sx*999//W, b[1]*sy*999//H, b[2]*sx*999//W, b[3]*sy*999//H))
            if len(out) == cap:
                break
            blocked |= _BENP.maximum(abs(centers[:,0]-centers[i,0]), abs(centers[:,1]-centers[i,1])) <= 35
        return out
    def scan(threshold, percent, relaxed):
        ev, eh = dv > threshold, dh > threshold
        pr, pc = ev.sum(1), eh.sum(0)
        pr[:-1] *= (ev[:-1] != ev[1:]).any(1); pr[:max(0,hud-1)] = 0
        pc[:-1] *= (eh[:,:-1] != eh[:,1:]).any(0)
        rows, cols = (-pr).argsort(kind='stable')[:12], (-pc).argsort(kind='stable')[:12]
        min_width = max(3,(32*W+sx*999-1)//(sx*999))+1
        min_height = max(3,(22*H+sy*999-1)//(sy*999))+1
        rows, cols = rows[pr[rows]>=(percent*min_width+99)//100]+1, cols[pc[cols]>=(percent*min_height+99)//100]+1
        rows.sort(); cols.sort()
        if min(rows.size, cols.size) < 2: return []
        rh, cw = (rows-rows[:,None])*(sy*999), (cols-cols[:,None])*(sx*999)
        ri, rj = _BENP.nonzero((rh >= max(3*sy*999, 22*H)) & (rh <= 480*H))
        ci, cj = _BENP.nonzero((cw >= max(3*sx*999, 32*W)) & (cw <= 520*W))
        if not len(ri) or not len(ci): return []
        t, b, l, r = rows[ri], rows[rj], cols[ci], cols[cj]
        iv = ev[rows-1].cumsum(axis=1, dtype=_BENP.int16)
        ih = eh[:,cols-1].cumsum(axis=0, dtype=_BENP.int16)
        width, height = r-l+1, b-t+1
        hc = iv[:,r]-iv[:,l-1]
        vc = ih[b]-ih[t-1]
        hs, vs = 100*hc >= percent*width, 100*vc >= percent*height[:,None]
        hr, vr = hs.copy(), vs.copy()
        hr[1:] &= ~hs[:-1] | ((rows[1:]-rows[:-1])>1)[:,None]
        vr[:,1:] &= ~vs[:,:-1] | ((cols[1:]-cols[:-1])>1)
        hp, vp = hr.cumsum(axis=0, dtype=_BENP.int16), vr.cumsum(axis=1, dtype=_BENP.int16)
        hlow, hhigh = _BENP.where(hs,hp,-16), _BENP.where(hs,hp-hr,16)
        vlow, vhigh = _BENP.where(vs,vp,-16), _BENP.where(vs,vp-vr,16)
        htop, vleft = hlow[ri], vlow[:,ci]
        valid = (hhigh[rj] <= (htop+1 if relaxed else htop)) & (vhigh[:,cj] <= (vleft+1 if relaxed else vleft))
        i, j = valid.nonzero()
        if not len(i): return []
        dy, dx = height[i]-1, width[j]-1
        nh, nw = dy*(sy*W), dx*(sx*H)
        ok = (10*nw >= 3*nh) & (2*nw <= 19*nh)
        i, j, dy, dx = i[ok], j[ok], dy[ok], dx[ok]
        if not len(i): return []
        strong = ((4*_BENP.minimum(hc[ri[i],j],hc[rj[i],j]) >= 3*_BENP.maximum(1,dx-relaxed))
                  & (4*_BENP.minimum(vc[i,ci[j]],vc[i,cj[j]]) >= 3*_BENP.maximum(1,dy-relaxed)))
        order = _BENP.lexsort((-(dy*dx), -strong.astype(int)))
        i, j = i[order], j[order]
        return _BENP.column_stack((l[j], t[i], r[j], b[i]))
    strict = scan(34, 34, False)
    first = dedup(strict)
    if len(first) >= 3:
        return tuple(first)
    relaxed = scan(22, 22, True)
    combined = _BENP.concatenate((relaxed, strict)) if len(relaxed) and len(strict) else (relaxed if len(relaxed) else strict)
    second = dedup(combined)
    if len(second) >= 3:
        return tuple(second)
    q = sub[hud::2, ::2]
    code = ((q[...,0] >> 5) << 6) | ((q[...,1] >> 5) << 3) | (q[...,2] >> 5)
    bg = q[code == int(_BENP.bincount(code.ravel(), minlength=512).argmax())].mean(0).astype(_BENP.int16)
    distance = _BENP.maximum(_BENP.maximum(abs(q[...,0]-bg[0]), abs(q[...,1]-bg[1])), abs(q[...,2]-bg[2]))
    blobs = []
    for b in _be_foreground_components(distance > 22):
        if not (20 <= b.w <= 520 and 16 <= b.h <= 480 and .25 <= b.w/float(b.h) <= 10): continue
        area = b.w*q.shape[1]/1000. * b.h*q.shape[0]/1000.
        if b.n < max(3, .12*area):
            continue
        ys0 = [(hud*1000+v*(sh-hud))*999//(sh*1000) for v in (b.y, b.y0, b.y1)]
        blobs.append((min(999,b.x), ys0[0], min(999,b.x0), ys0[1], min(999,b.x1), ys0[2]))
    return tuple(dedup(second + blobs, packed=True)) if blobs else tuple(second)
