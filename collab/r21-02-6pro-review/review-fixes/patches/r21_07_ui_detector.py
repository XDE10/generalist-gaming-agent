def _be_rgb_int16(rgb):
    """Round and saturate sampled RGB before any gradient arithmetic."""
    np = _BENP
    if rgb.dtype.kind == 'f':
        rgb = np.nan_to_num(np.rint(rgb), copy=False, nan=0, posinf=255, neginf=0)
    if rgb.dtype == np.int16 and int(rgb.view(np.uint16).max(initial=0)) <= 255:
        return rgb
    bounded = rgb if rgb.dtype == np.uint8 else rgb.clip(0, 255)
    return bounded.astype(np.int16, copy=False)


def _be_grid_candidates(cur):
    """Validate two-axis lattice cells, reusing sparse raw RGB differences."""
    np = _BENP
    H, W = cur.shape[:2]
    probes = [(i*0.618033988749895+0.381966011250105)%1.0 for i in range(9)]
    ystart = H*0.12
    xs, ys = [int(p*W) for p in probes], [int(ystart+p*(H-ystart)) for p in probes]

    def signature(d):
        # Equal-magnitude channels retain the first RGB channel's polarity.
        mag = abs(d)
        red, green, blue = mag[..., 0], mag[..., 1], mag[..., 2]
        rg = np.where(red >= green, d[..., 0], d[..., 1])
        return np.where(np.maximum(red, green) >= blue, rg, d[..., 2])

    def projection(indices, axis):
        strip = cur[:, indices, :3] if axis == 0 else cur[indices, :, :3]
        raw = _be_rgb_int16(strip)
        signed = signature(np.diff(raw, axis=axis))
        return signed if axis == 0 else signed.T

    def periodic(signed, start, contrast):
        first = max(1, int(np.ceil(start)))
        votes = np.count_nonzero(signed > contrast, axis=1)
        center, after = votes[first-1:-1], votes[first:]
        before = np.empty_like(center)
        if center.size:
            before[0] = votes[first-2] if first > 1 else 0
            before[1:] = votes[first-1:-2]
        ix = np.flatnonzero((center >= before) & (center > after)
                            & (center > 3*np.minimum(before, after))) + first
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
    base = [projection(xs, 0), projection(ys, 1)]
    aliased = np.count_nonzero(base[0].any(axis=1)) == 2
    if not aliased and all(np.count_nonzero((axis > 2).any(axis=1)) < 6 for axis in base):
        return ()
    recovery, starts = {}, (ystart, 0)
    primary_hits = False
    cached_x = {}
    for phase, contrast in ((0, 22), (0, 2), (1, 22), (1, 2)):
        if phase and contrast == 22:
            if primary_hits or not aliased:
                break
            base[0] = projection([min(x+1, W-1) for x in xs], 0)
        raw = base.copy()
        if contrast not in cached_x:
            cached_x[contrast] = periodic(raw[1], 0, contrast)
        lattice = [periodic(raw[0], ystart, contrast), cached_x[contrast]]
        if not any(map(len, lattice)):
            continue
        primary_hits = True
        for axis in range(2):
            if len(lattice[axis]) >= 6:
                continue
            opposite = lattice[1-axis]
            i = len(opposite)//2
            low, high = opposite[i-1:i+1]
            key = (axis, low, high)
            if key not in recovery:
                recovery[key] = projection(np.linspace(low+1, high-1, min(13, high-low-1), dtype=int), axis)
            raw[axis] = recovery[key]
            lattice[axis] = periodic(raw[axis], starts[axis], contrast)
        gy, gx = lattice
        nr, nc = raw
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

        def line_centers(lines, signed, backwards):
            opposite = np.flatnonzero((signed < -contrast).any(axis=1)) + 1
            if not opposite.size:
                return lines
            indices = opposite.searchsorted(lines)
            if backwards:
                indices -= 1
            in_bounds = (indices >= 0) & (indices < opposite.size)
            delta = opposite[indices.clip(0, opposite.size - 1)] - lines
            max_width = max(3, 0.35 * np.median(np.diff(lines)))
            return lines + np.where(in_bounds & (abs(delta) <= max_width), delta * 0.5, 0)

        gy2 = line_centers(gy, nr, edge(nw, ne) < edge(sw, se))
        gx2 = line_centers(gx, nc, edge(nw, sw) < edge(ne, se))
        boxes = np.column_stack((gx2[cx], gy2[ry], gx2[cx + 1], gy2[ry + 1]))
        centers = (boxes[:, :2] + boxes[:, 2:]) * 999 // (2 * np.array((W, H)))
        packed = np.column_stack((centers, boxes * 999 // (W, H, W, H))).clip(0, 999)
        return tuple(tuple(map(int, b)) for b in packed)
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
    ys, xs = np.nonzero(cells)
    remaining = int.from_bytes(np.packbits(cells.ravel(), bitorder='little').tobytes(), 'little')
    first_column = ((1 << (gh*gw))-1) // ((1 << gw)-1)
    last_column = first_column << (gw-1)
    component = remaining & -remaining
    while True:
        spread = component | ((component & ~first_column) >> 1) | ((component & ~last_column) << 1)
        spread = (spread | (spread << gw) | (spread >> gw)) & remaining
        if spread == component:
            break
        component = spread
    if component == remaining:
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
    for y, x in set(zip(ys.tolist(), xs.tolist())):
        component = 1 << (y*gw+x)
        if not remaining & component:
            continue
        while True:
            spread = component | ((component & ~first_column) >> 1) | ((component & ~last_column) << 1)
            spread = (spread | (spread << gw) | (spread >> gw)) & remaining
            if spread == component:
                break
            component = spread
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


def _be_rectangle_scan(dv, dh, hud, min_width, min_height, sx, sy, W, H, percent, relaxed, peaks):
    np = _BENP
    axes = []
    for gradient, start, minimum, scale, extent, low, high in (
        (dv, max(0, hud-1), min_width, sy, H, 22, 480),
        (dh.T, 0, min_height, sx, W, 32, 520),
    ):
        edges = gradient > percent
        lines = peaks(edges, start, (percent*minimum+99)//100)
        delta = (lines-lines[:, None]) * (scale*999)
        lo, hi = np.nonzero((delta >= max(3*scale*999, low*extent)) & (delta <= high*extent))
        if not lo.size:
            return ()
        axes.append((edges[lines-1], lines, lo, hi))
    (row_edges, rows, ri, rj), (col_edges, cols, ci, cj) = axes
    t, b, l, r = rows[ri], rows[rj], cols[ci], cols[cj]
    width, height = r-l+1, b-t+1

    def check(edges, lines, lo, hi, start, end):
        prefix = edges.cumsum(axis=1, dtype=np.int16)
        counts = prefix[:, end] - prefix[:, start-1]
        support = 100*counts >= percent*(end-start+1)
        starts = support.copy()
        starts[1:] &= ~support[:-1] | ((lines[1:]-lines[:-1]) > 1)[:, None]
        elapsed = starts.cumsum(axis=0, dtype=np.int16)
        return counts, support[lo] & support[hi] & (elapsed[hi]-elapsed[lo]-starts[hi] <= relaxed)

    hc, horizontal = check(row_edges, rows, ri, rj, l, r)
    nh, nw = (height-1)*(sy*W), (width-1)*(sx*H)
    horizontal &= (10*nw >= 3*nh[:, None]) & (2*nw <= 19*nh[:, None])
    live = np.flatnonzero(horizontal.any(axis=1))
    if not live.size:
        return ()
    vc, vertical = check(col_edges, cols, ci, cj, t[live], b[live])
    active, j = np.nonzero(horizontal[live] & vertical.T)
    if not active.size:
        return ()
    i = live[active]
    if len(i) > 1:
        dy, dx = height[i]-1, width[j]-1
        hmin = np.minimum(hc[ri[i], j], hc[rj[i], j])
        vmin = np.minimum(vc[ci[j], active], vc[cj[j], active])
        strong = (4*hmin >= 3*np.maximum(1, dx-relaxed)) & (4*vmin >= 3*np.maximum(1, dy-relaxed))
        order = np.lexsort((-(dy*dx), -strong.astype(int)))
        i, j = i[order], j[order]
    return l[j].tolist(), t[i].tolist(), r[j].tolist(), b[i].tolist()


def be_ui_candidates(cur):
    """Shared bounded gradients, validated grid cells, vector rectangles and foreground."""
    if cur is None or getattr(cur, 'ndim', 0) != 3 or cur.shape[2] < 3 or min(cur.shape[:2]) < 3:
        return ()
    H, W = cur.shape[:2]
    sy, sx = (H + 63) // 64, (W + 95) // 96
    np = _BENP
    sub = _be_rgb_int16(cur[::sy, ::sx, :3])
    sh = sub.shape[0]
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
        if counts.max(initial=0) < lower:
            return np.empty(0, dtype=np.intp)
        counts[:-1] *= (edges[:-1] != edges[1:]).any(1)
        top = (-counts).argsort(kind='stable')[:12]
        return np.sort(top[counts[top] >= lower]) + start + 1

    scan_args = (dv, dh, hud, min_width, min_height, sx, sy, W, H)
    strict = _be_rectangle_scan(*scan_args, 34, False, peaks)
    first = dedup(zip(*strict))
    if len(first) >= 3:
        return tuple(first)
    relaxed = _be_rectangle_scan(*scan_args, 22, True, peaks)
    ordered = (box for batch in (relaxed, strict) for box in zip(*batch))
    second = dedup(ordered) if relaxed else first
    if len(second) >= 3:
        return tuple(second)
    q = sub[hud::2, ::2]
    code = ((q[..., 0] >> 4) << 8) | ((q[..., 1] >> 4) << 4) | (q[..., 2] >> 4)
    histogram = np.bincount(code.ravel(), minlength=4096)
    modal = histogram.argmax()
    # Only a pixel outside the modal 16-level bin can exceed distance 22.
    if code.size - histogram[modal] < 3:
        return tuple(second)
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
