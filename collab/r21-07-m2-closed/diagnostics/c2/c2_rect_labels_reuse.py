def _be_grid_candidates(cur):
    """Validate lattice cells at contrast >22, then >2, sharing one-dimensional RGB strip differences. Only strong two-axis periodic grids qualify for the low-contrast tier."""
    strips = {}
    np = _BENP
    H, W = cur.shape[:2]
    probes = np.mod(np.arange(9) * 0.618033988749895 + 0.381966011250105, 1.0)
    ys = (H * 0.12 + probes * (H - H * 0.12)).astype(int)
    xs = (probes * W).astype(int)

    def signature(d):
        rg = np.where(abs(d[..., 0]) >= abs(d[..., 1]), d[..., 0], d[..., 1])
        return np.where(abs(rg) >= abs(d[..., 2]), rg, d[..., 2])

    def projection(indices, axis):
        key = (axis, tuple(indices))
        if key not in strips:
            strip = cur[:, indices, :3] if axis == 0 else cur[indices, :, :3]
            if strip.dtype.kind == 'f':
                strip = np.nan_to_num(np.rint(strip), nan=0, posinf=255, neginf=0)
            strips[key] = signature(np.diff(strip.astype(np.int16, copy=False), axis=axis))
        signed = strips[key]
        counts = (signed > contrast).sum(1 - axis)
        padded = np.empty(counts.size + 1, dtype=counts.dtype)
        padded[0] = 0
        padded[1:] = counts
        return (padded, signed)

    def periodic(p, start):
        ix = ((p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:])).nonzero()[0] + 1
        ix = ix[(p[ix] > 3 * np.minimum(p[ix - 1], p[ix + 1])) & (ix >= start)]
        if ix.size < 6:
            return np.empty(0, dtype=int)
        gap = ix[1:] - ix[:-1]
        ordered = gap.copy()
        left, right = ((gap.size - 1) // 2, gap.size // 2)
        ordered.partition((left, right))
        median = (float(ordered[left]) + float(ordered[right])) * 0.5
        tolerance = max(1.0, 0.25 * median)
        best_length, best_end, run = (1, 0, 1)
        for end, distance in enumerate(gap.tolist(), 1):
            run = run + 1 if distance >= 3 and abs(distance - median) <= tolerance else 1
            if run > best_length:
                best_length, best_end = (run, end)
        return ix[best_end - best_length + 1:best_end + 1] if best_length >= 6 else np.empty(0, dtype=int)
    for contrast in (22, 2):
        pr, nr = projection(xs, 0)
        pc, nc = projection(ys, 1)
        gy = periodic(pr, H * 0.12)
        gx = periodic(pc, 0)
        if len(gy) < 6 and len(gx) >= 6:
            left, right = gx[len(gx) // 2 - 1:len(gx) // 2 + 1]
            xi = np.linspace(left + 1, right - 1, min(13, right - left - 1), dtype=int)
            pr, nr = projection(xi, 0)
            gy = periodic(pr, H * 0.12)
        if len(gx) < 6 and len(gy) >= 6:
            top, bottom = gy[len(gy) // 2 - 1:len(gy) // 2 + 1]
            yi = np.linspace(top + 1, bottom - 1, min(13, bottom - top - 1), dtype=int)
            pc, nc = projection(yi, 1)
            gx = periodic(pc, 0)
        if min(len(gy), len(gx)) < 6:
            continue
        nrow, ncol = (len(gy) - 1, len(gx) - 1)
        center_r, center_c = ((nrow - 3) // 2, (ncol - 3) // 2)
        core = [(r, c) for r in range(max(1, center_r), min(nrow - 1, center_r + 3)) for c in range(max(1, center_c), min(ncol - 1, center_c + 3))]
        slots = np.linspace(0, (nrow - 2) * (ncol - 2) - 1, 14, dtype=int)
        extra = [(1 + int(z) // (ncol - 2), 1 + int(z) % (ncol - 2)) for z in slots]
        selected = list(dict.fromkeys(core + extra))[:14]
        ry, cx = np.asarray(selected).T

        def bounded(required, low, high):
            if high - low < 16:
                return np.arange(low, high + 1)
            return np.unique(np.r_[required, np.linspace(low, high, 16 - len(required), dtype=int)])
        rl = bounded(np.unique(np.r_[ry, ry + 1]), 1, len(gy) - 2)
        cl = bounded(np.unique(np.r_[cx, cx + 1]), 1, len(gx) - 2)
        rg = bounded(np.unique(ry), 0, nrow - 1)
        cg = bounded(np.unique(cx), 0, ncol - 1)
        vx = (gx[cg, None] + (gx[cg + 1] - gx[cg])[:, None] * np.array((0.25, 0.5, 0.75))).astype(int)
        vy = (gy[rg, None] + (gy[rg + 1] - gy[rg])[:, None] * np.array((0.25, 0.5, 0.75))).astype(int)
        rr = cur[gy[rl, None, None], vx[None, :, :], :3].astype(np.int16) - cur[gy[rl, None, None] - 1, vx[None, :, :], :3]
        cc = cur[vy[:, None, :], gx[None, cl, None], :3].astype(np.int16) - cur[vy[:, None, :], gx[None, cl, None] - 1, :3]
        horizontal = (signature(rr) > contrast).any(2)
        vertical = (signature(cc) > contrast).any(2)
        if np.median(horizontal.mean(1)) < 0.8 or np.median(vertical.mean(0)) < 0.8:
            continue
        top, bottom = (np.searchsorted(rl, ry), np.searchsorted(rl, ry + 1))
        left, right = (np.searchsorted(cl, cx), np.searchsorted(cl, cx + 1))
        rows, columns = (np.searchsorted(rg, ry), np.searchsorted(cg, cx))
        if not (horizontal[top, columns] & horizontal[bottom, columns] & vertical[rows, left] & vertical[rows, right]).all():
            continue
        y, x = (gy[rl, None], gx[None, cl])
        nw, ne = (cur[y - 1, x - 1, :3].astype(np.int16), cur[y - 1, x, :3].astype(np.int16))
        sw, se = (cur[y, x - 1, :3].astype(np.int16), cur[y, x, :3].astype(np.int16))

        def edge(a, b):
            return np.median(np.max(abs(a - b), axis=2))

        def line_centers(lines, negative, backwards):
            positions = np.arange(len(negative))
            if backwards:
                other = np.maximum.accumulate(np.where(negative > 0, positions, 0))[lines]
            else:
                other = np.minimum.accumulate(np.where(negative > 0, positions, len(negative))[::-1])[::-1][lines]
            return (lines + other) * 0.5
        nr = np.r_[0, (nr < -contrast).sum(1)]
        nc = np.r_[0, (nc < -contrast).sum(0)]
        gy2 = line_centers(gy, nr, edge(nw, ne) < edge(sw, se))
        gx2 = line_centers(gx, nc, edge(nw, sw) < edge(ne, se))
        boxes = np.column_stack((gx2[cx], gy2[ry], gx2[cx + 1], gy2[ry + 1]))
        centers = (boxes[:, :2] + boxes[:, 2:]) * 999 // (2 * np.array((W, H)))
        packed = np.column_stack((centers, boxes * 999 // (W, H, W, H))).clip(0, 999)
        result = tuple((tuple(map(int, b)) for b in packed))
        return result
    return ()


def _be_foreground_components(mask):
    """Exact CTL_CELL 8-connectivity for the bounded UI mask, with original tie order."""
    np = _BENP
    yb, xb = np.nonzero(mask)
    if len(yb) < 3: return []
    h, w = mask.shape; C = CTL_CELL
    gh, gw = (h+C-1)//C, (w+C-1)//C
    cy, cx = yb//C, xb//C
    cells = np.zeros((gh, gw), dtype=bool); cells[cy, cx] = True
    ys, xs = np.nonzero(cells)
    remaining = int.from_bytes(np.packbits(cells.ravel(), bitorder='little').tobytes(), 'little')
    first_column = ((1 << (gh*gw))-1) // ((1 << gw)-1)
    last_column = first_column << (gw-1)
    component = remaining & -remaining
    while True:
        spread = component | ((component & ~first_column) >> 1) | ((component & ~last_column) << 1)
        spread = (spread | (spread << gw) | (spread >> gw)) & remaining
        if spread == component: break
        component = spread
    if component == remaining:
        count = len(xb); gx, gy = 1000.0/w, 1000.0/h
        x0, y0, x1, y1 = xb.min(), yb.min(), xb.max(), yb.max()
        return [Blob(int((xb.sum()/count+0.5)*gx), int((yb.sum()/count+0.5)*gy),
                     max(1,int((x1-x0+1)*gx)), max(1,int((y1-y0+1)*gy)), count,
                     int(x0*gx), int(y0*gy), int((x1+1)*gx)-1, int((y1+1)*gy)-1, 0, 0, 0, static=False)]
    labels = np.zeros(gh*gw, dtype=np.int16); n = 0
    # This is the same tuple-set traversal used to prioritize equal-sized
    # components in _ctl_blob_pixels, independent of flood expansion order.
    for y, x in set(zip(ys.tolist(), xs.tolist())):
        component = 1 << (y*gw+x)
        if not remaining & component: continue
        while True:
            spread = component | ((component & ~first_column) >> 1) | ((component & ~last_column) << 1)
            spread = (spread | (spread << gw) | (spread >> gw)) & remaining
            if spread == component: break
            component = spread
        remaining ^= component; n += 1
        while component:
            bit = component & -component
            labels[bit.bit_length()-1] = n
            component ^= bit
    lb = labels[cy*gw+cx]
    cnt = np.bincount(lb, minlength=n+1)
    order = [int(i) for i in (-cnt[1:]).argsort(kind='stable')+1 if cnt[i] >= 3][:14]
    if not order: return []
    sx = np.bincount(lb, weights=xb, minlength=n+1)
    sy = np.bincount(lb, weights=yb, minlength=n+1)
    x0, y0 = np.full(n+1, w), np.full(n+1, h)
    x1, y1 = np.zeros(n+1, int), np.zeros(n+1, int)
    np.minimum.at(x0, lb, xb); np.minimum.at(y0, lb, yb)
    np.maximum.at(x1, lb, xb); np.maximum.at(y1, lb, yb)
    gx, gy = 1000.0/w, 1000.0/h
    return [Blob(int((sx[i]/cnt[i]+0.5)*gx), int((sy[i]/cnt[i]+0.5)*gy),
                 max(1,int((x1[i]-x0[i]+1)*gx)), max(1,int((y1[i]-y0[i]+1)*gy)), int(cnt[i]),
                 int(x0[i]*gx), int(y0[i]*gy), int((x1[i]+1)*gx)-1, int((y1[i]+1)*gy)-1,
                 0, 0, 0, static=False) for i in order]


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
            b = tuple(map(int, boxes[i]))
            out.append(b if packed else (int(centers[i,0]), int(centers[i,1]),
                b[0]*sx*999//W, b[1]*sy*999//H, b[2]*sx*999//W, b[3]*sy*999//H))
            if len(out) == cap:
                break
            blocked |= _BENP.maximum(abs(centers[:,0]-centers[i,0]), abs(centers[:,1]-centers[i,1])) <= 35
        return out
    scan_cache = []
    def scan(threshold, percent, relaxed):
        ev, eh = dv > threshold, dh > threshold
        if scan_cache and _BENP.array_equal(ev,scan_cache[0]) and _BENP.array_equal(eh,scan_cache[1]):
            rows, cols, ri, rj, ci, cj, t, b, l, r, width, height, hc, vc = scan_cache[2:]
        else:
            pr, pc = ev.sum(1), eh.sum(0)
            pr[:-1] *= (ev[:-1] != ev[1:]).any(1); pr[:max(0,hud-1)] = 0
            pc[:-1] *= (eh[:,:-1] != eh[:,1:]).any(0)
            rows, cols = (-pr).argsort(kind='stable')[:12], (-pc).argsort(kind='stable')[:12]
            rows, cols = rows[pr[rows]>0]+1, cols[pc[cols]>0]+1
            rows.sort(); cols.sort()
            if min(rows.size, cols.size) < 2:
                return []
            rh, cw = (rows-rows[:,None])*(sy*999), (cols-cols[:,None])*(sx*999)
            ri, rj = _BENP.nonzero((rh >= max(3*sy*999, 22*H)) & (rh <= 480*H))
            ci, cj = _BENP.nonzero((cw >= max(3*sx*999, 32*W)) & (cw <= 520*W))
            if not len(ri) or not len(ci): return []
            t, b, l, r = rows[ri,None], rows[rj,None], cols[None,ci], cols[None,cj]
            iv = _BENP.empty((len(rows), sw+1), dtype=_BENP.int16); iv[:,0] = 0
            ev[rows-1].cumsum(axis=1, out=iv[:,1:])
            ih = _BENP.empty((sh+1, len(cols)), dtype=_BENP.int16); ih[0] = 0
            eh[:,cols-1].cumsum(axis=0, out=ih[1:])
            width, height = r-l+1, b-t+1
            hc = iv[:,r[0]+1]-iv[:,l[0]]
            vc = ih[b[:,0]+1]-ih[t[:,0]]
            scan_cache[:] = [ev, eh, rows, cols, ri, rj, ci, cj, t, b, l, r, width, height, hc, vc]
        hs, vs = 100*hc >= percent*width, 100*vc >= percent*height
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
        dy, dx = height[i,0]-1, width[0,j]-1
        nh, nw = dy*(sy*W), dx*(sx*H)
        ok = (10*nw >= 3*nh) & (2*nw <= 19*nh)
        i, j, dy, dx = i[ok], j[ok], dy[ok], dx[ok]
        if not len(i): return []
        strong = ((4*_BENP.minimum(hc[ri[i],j],hc[rj[i],j]) >= 3*_BENP.maximum(1,dx-relaxed))
                  & (4*_BENP.minimum(vc[i,ci[j]],vc[i,cj[j]]) >= 3*_BENP.maximum(1,dy-relaxed)))
        order = _BENP.lexsort((-(dy*dx), -strong.astype(int)))
        i, j = i[order], j[order]
        return _BENP.column_stack((cols[ci[j]], rows[ri[i]], cols[cj[j]], rows[rj[i]]))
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
    return tuple(dedup(second + blobs, packed=True))
