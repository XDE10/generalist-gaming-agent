def _be_rgb_int16(rgb):
    """Round and saturate sampled RGB before any gradient arithmetic."""
    np = _BENP
    if rgb.dtype.kind == 'f':
        rgb = np.nan_to_num(np.rint(rgb), copy=False, nan=0, posinf=255, neginf=0)
    if rgb.dtype != np.uint8:
        rgb = rgb.clip(0, 255)
    return rgb.astype(np.int16, copy=False)


def _be_grid_candidates(cur):
    """Validate two-axis lattice cells, reusing sparse raw RGB differences."""
    np = _BENP
    H, W = cur.shape[:2]
    probes = tuple((i * 0.618033988749895 + 0.381966011250105) % 1.0 for i in range(9))
    ystart = H * 0.12
    ys = [int(ystart + p * (H - ystart)) for p in probes]
    xs = [int(p * W) for p in probes]

    def signature(d):
        # Equal-magnitude channels retain the first RGB channel's polarity.
        mag = abs(d)
        red, green, blue = mag[..., 0], mag[..., 1], mag[..., 2]
        rg = np.where(red >= green, d[..., 0], d[..., 1])
        return np.where(np.maximum(red, green) >= blue, rg, d[..., 2])

    def projection(indices, axis):
        strip = cur[:, indices, :3] if axis == 0 else cur[indices, :, :3]
        return signature(np.diff(_be_rgb_int16(strip), axis=axis))

    def offsets(signed, contrast, axis):
        counts = np.empty(signed.shape[axis] + 1, dtype=np.intp)
        counts[0] = 0
        np.add.reduce(signed > contrast, axis=1-axis, out=counts[1:])
        return counts

    def periodic(p, start):
        first = max(1, int(start) + (int(start) < start))
        center, before, after = (p[first:-1], p[first - 1:-2], p[first + 1:])
        if np.count_nonzero(center) < 6:
            return ()
        ix = ((center >= before) & (center > after) & (center > 3 * np.minimum(before, after))).nonzero()[0] + first
        if ix.size < 6:
            return ()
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
        return ix[best_end - best_length + 1:best_end + 1] if best_length >= 6 else ()
    base_rows = projection(xs, 0)
    base_cols = projection(ys, 1)
    recovery = ({}, {})
    for contrast in (22, 2):
        nr, nc = base_rows, base_cols
        gy = periodic(offsets(nr, contrast, 0), ystart)
        gx = periodic(offsets(nc, contrast, 1), 0)
        if not len(gy) and not len(gx):
            continue
        if len(gy) < 6:
            left, right = gx[len(gx) // 2 - 1:len(gx) // 2 + 1]
            key = (left, right)
            if key not in recovery[0]:
                xi = np.linspace(left + 1, right - 1, min(13, right - left - 1), dtype=int)
                recovery[0][key] = projection(xi, 0)
            nr = recovery[0][key]
            gy = periodic(offsets(nr, contrast, 0), ystart)
        if len(gx) < 6:
            top, bottom = gy[len(gy) // 2 - 1:len(gy) // 2 + 1]
            key = (top, bottom)
            if key not in recovery[1]:
                yi = np.linspace(top + 1, bottom - 1, min(13, bottom - top - 1), dtype=int)
                recovery[1][key] = projection(yi, 1)
            nc = recovery[1][key]
            gx = periodic(offsets(nc, contrast, 1), 0)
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
        ry_probe, cx_probe = gy[rl, None, None], gx[None, cl, None]
        rr = (_be_rgb_int16(cur[ry_probe, vx[None, :, :], :3])
              - _be_rgb_int16(cur[ry_probe - 1, vx[None, :, :], :3]))
        cc = (_be_rgb_int16(cur[vy[:, None, :], cx_probe, :3])
              - _be_rgb_int16(cur[vy[:, None, :], cx_probe - 1, :3]))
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
        nw = _be_rgb_int16(cur[y - 1, x - 1, :3])
        ne = _be_rgb_int16(cur[y - 1, x, :3])
        sw = _be_rgb_int16(cur[y, x - 1, :3])
        se = _be_rgb_int16(cur[y, x, :3])

        def edge(a, b):
            return np.median(np.max(abs(a - b), axis=2))

        def line_centers(lines, signed, axis, backwards):
            opposite = np.flatnonzero((signed < -contrast).any(axis=1-axis)) + 1
            if not opposite.size:
                return lines
            indices = opposite.searchsorted(lines)
            if backwards:
                indices -= 1
            in_bounds = (indices >= 0) & (indices < opposite.size)
            delta = opposite[indices.clip(0, opposite.size - 1)] - lines
            max_width = max(3, 0.35 * np.median(np.diff(lines)))
            return lines + np.where(in_bounds & (abs(delta) <= max_width), delta * 0.5, 0)

        gy2 = line_centers(gy, nr, 0, edge(nw, ne) < edge(sw, se))
        gx2 = line_centers(gx, nc, 1, edge(nw, sw) < edge(ne, se))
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
    if len(yb) < 3:
        return []
    h, w = mask.shape
    C = CTL_CELL
    gh, gw = (h+C-1)//C, (w+C-1)//C
    cy, cx = yb//C, xb//C
    cells = np.zeros((gh, gw), dtype=bool)
    cells[cy, cx] = True
    remaining = int.from_bytes(np.packbits(cells.ravel(), bitorder='little').tobytes(), 'little')
    first_column = ((1 << (gh*gw))-1) // ((1 << gw)-1)
    last_column = first_column << (gw-1)
    def expand(component, unassigned):
        while True:
            row = component | ((component & ~first_column) >> 1) | ((component & ~last_column) << 1)
            spread = (row | (row << gw) | (row >> gw)) & unassigned
            if spread == component:
                return component
            component = spread

    if expand(remaining & -remaining, remaining) == remaining:
        count = len(xb)
        gx, gy = 1000.0/w, 1000.0/h
        x0, y0, x1, y1 = xb.min(), yb.min(), xb.max(), yb.max()
        return [Blob(int((xb.sum()/count+0.5)*gx), int((yb.sum()/count+0.5)*gy),
                     max(1,int((x1-x0+1)*gx)), max(1,int((y1-y0+1)*gy)), count,
                     int(x0*gx), int(y0*gy), int((x1+1)*gx)-1, int((y1+1)*gy)-1, 0, 0, 0, static=False)]
    labels = np.zeros(gh*gw, dtype=np.int16)
    n = 0
    # This is the same tuple-set traversal used to prioritize equal-sized
    # components in _ctl_blob_pixels, independent of flood expansion order.
    ys, xs = np.nonzero(cells)
    for y, x in set(zip(ys.tolist(), xs.tolist())):
        component = 1 << (y*gw+x)
        if not remaining & component:
            continue
        component = expand(component, remaining)
        remaining ^= component
        n += 1
        while component:
            bit = component & -component
            labels[bit.bit_length()-1] = n
            component ^= bit
    lb = labels[cy*gw+cx]
    cnt = np.bincount(lb, minlength=n+1)
    order = [int(i) for i in (-cnt[1:]).argsort(kind='stable')+1 if cnt[i] >= 3][:14]
    if not order:
        return []
    sx = np.bincount(lb, weights=xb, minlength=n+1)
    sy = np.bincount(lb, weights=yb, minlength=n+1)
    x0, y0 = np.full(n+1, w), np.full(n+1, h)
    x1, y1 = np.zeros(n+1, int), np.zeros(n+1, int)
    np.minimum.at(x0, lb, xb)
    np.minimum.at(y0, lb, yb)
    np.maximum.at(x1, lb, xb)
    np.maximum.at(y1, lb, yb)
    gx, gy = 1000.0/w, 1000.0/h
    return [Blob(int((sx[i]/cnt[i]+0.5)*gx), int((sy[i]/cnt[i]+0.5)*gy),
                 max(1,int((x1[i]-x0[i]+1)*gx)), max(1,int((y1[i]-y0[i]+1)*gy)), int(cnt[i]),
                 int(x0[i]*gx), int(y0[i]*gy), int((x1[i]+1)*gx)-1, int((y1[i]+1)*gy)-1,
                 0, 0, 0, static=False) for i in order]


def _be_normalize_box(box, sx, sy, width, height):
    left, top, right, bottom = box
    x0, x1 = left * sx * 999, right * sx * 999
    y0, y1 = top * sy * 999, bottom * sy * 999
    return ((x0+x1) // (2*width), (y0+y1) // (2*height),
            x0 // width, y0 // height, x1 // width, y1 // height)


def be_ui_candidates(cur):
    """Shared bounded gradients, validated grid cells, vector rectangles and foreground."""
    if cur is None or getattr(cur, 'ndim', 0) != 3 or cur.shape[2] < 3 or min(cur.shape[:2]) < 3:
        return ()
    H, W = cur.shape[:2]
    sy, sx = (H + 63) // 64, (W + 95) // 96
    np = _BENP
    sub = _be_rgb_int16(cur[::sy, ::sx, :3])
    sh, sw = sub.shape[:2]
    hud = sh * 12 // 100
    dv, dh = _rgb_abs_max(sub[1:], sub[:-1]), _rgb_abs_max(sub[:, 1:], sub[:, :-1])
    grid = _be_grid_candidates(cur)
    if grid:
        return grid

    def dedup(boxes, packed=False):
        out = []
        for box in boxes:
            b = tuple(box) if packed else _be_normalize_box(box, sx, sy, W, H)
            if any(abs(b[0]-p[0]) <= 35 and abs(b[1]-p[1]) <= 35 for p in out):
                continue
            out.append(b)
            if len(out) == 10:
                break
        return out

    min_width = max(3, (32*W+sx*999-1)//(sx*999))+1
    min_height = max(3, (22*H+sy*999-1)//(sy*999))+1

    def peaks(edges, start, lower):
        edges = edges[start:]
        counts = edges.sum(1)
        counts[:-1] *= (edges[:-1] != edges[1:]).any(1)
        top = (-counts).argsort(kind='stable')[:12]
        return np.sort(top[counts[top] >= lower]) + start + 1

    def covered(support, lines, lo, hi, relaxed):
        # A supported endpoint and elapsed edge runs determine each border pair.
        starts = support.copy()
        starts[1:] &= ~support[:-1] | ((lines[1:]-lines[:-1]) > 1)[:, None]
        prefix = starts.cumsum(axis=0, dtype=np.int16)
        inner = prefix[hi] - prefix[lo] - starts[hi]
        return support[lo] & support[hi] & (inner <= relaxed)

    def scan(percent, relaxed):
        ev, eh = dv > percent, dh > percent
        rows = peaks(ev, max(0, hud-1), (percent*min_width+99)//100)
        if rows.size < 2:
            return []
        cols = peaks(eh.T, 0, (percent*min_height+99)//100)
        if cols.size < 2:
            return []
        rh, cw = (rows-rows[:,None])*(sy*999), (cols-cols[:,None])*(sx*999)
        ri, rj = _BENP.nonzero((rh >= max(3*sy*999, 22*H)) & (rh <= 480*H))
        ci, cj = _BENP.nonzero((cw >= max(3*sx*999, 32*W)) & (cw <= 520*W))
        if not ri.size or not ci.size:
            return []
        t, b, l, r = rows[ri], rows[rj], cols[ci], cols[cj]
        iv = ev[rows-1].cumsum(axis=1, dtype=_BENP.int16)
        ih = eh[:,cols-1].cumsum(axis=0, dtype=_BENP.int16)
        width, height = r-l+1, b-t+1
        hc = iv[:,r]-iv[:,l-1]
        vc = ih[b]-ih[t-1]
        horizontal = covered(100*hc >= percent*width, rows, ri, rj, relaxed)
        if not horizontal.any():
            return []
        vertical = covered(100*vc.T >= percent*height, cols, ci, cj, relaxed)
        nh, nw = (height-1)*(sy*W), (width-1)*(sx*H)
        valid = horizontal & vertical.T
        valid &= (10*nw >= 3*nh[:, None]) & (2*nw <= 19*nh[:, None])
        i, j = valid.nonzero()
        if not i.size:
            return []
        dy, dx = height[i]-1, width[j]-1
        strong = ((4*_BENP.minimum(hc[ri[i],j],hc[rj[i],j]) >= 3*_BENP.maximum(1,dx-relaxed))
                  & (4*_BENP.minimum(vc[i,ci[j]],vc[i,cj[j]]) >= 3*_BENP.maximum(1,dy-relaxed)))
        order = _BENP.lexsort((-(dy*dx), -strong.astype(int)))
        i, j = i[order], j[order]
        return zip(l[j].tolist(), t[i].tolist(), r[j].tolist(), b[i].tolist())
    strict = list(scan(34, False))
    first = dedup(strict)
    if len(first) >= 3:
        return tuple(first)
    relaxed = list(scan(22, True))
    second = dedup(relaxed + strict) if relaxed else first
    if len(second) >= 3:
        return tuple(second)
    q = sub[hud::2, ::2]
    code = ((q[..., 0] >> 4) << 8) | ((q[..., 1] >> 4) << 4) | (q[..., 2] >> 4)
    modal = np.bincount(code.ravel(), minlength=4096).argmax()
    bg = q[code == modal].mean(0).astype(np.int16)
    distance = _BENP.maximum(_BENP.maximum(abs(q[...,0]-bg[0]), abs(q[...,1]-bg[1])), abs(q[...,2]-bg[2]))
    blobs = []
    for b in _be_foreground_components(distance > 22):
        if not (20 <= b.w <= 520 and 16 <= b.h <= 480 and .25 <= b.w/float(b.h) <= 10):
            continue
        area = b.w*q.shape[1]/1000. * b.h*q.shape[0]/1000.
        if b.n < max(3, .12*area):
            continue
        ys0 = [(hud*1000+v*(sh-hud))*999//(sh*1000) for v in (b.y, b.y0, b.y1)]
        blobs.append((min(999,b.x), ys0[0], min(999,b.x0), ys0[1], min(999,b.x1), ys0[2]))
    return tuple(dedup(second + blobs, packed=True)) if blobs else tuple(second)
