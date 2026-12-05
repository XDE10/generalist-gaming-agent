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
        key = (axis, indices.tobytes())
        signed = strips.get(key)
        if signed is None:
            strip = cur[:, indices, :3] if axis == 0 else cur[indices, :, :3]
            if strip.dtype.kind == 'f':
                strip = np.nan_to_num(np.rint(strip), nan=0, posinf=255, neginf=0)
            signed = strips[key] = signature(np.diff(strip.astype(np.int16, copy=False), axis=axis))
        counts = (signed > contrast).sum(1 - axis)
        padded = np.empty(counts.size + 1, dtype=counts.dtype)
        padded[0] = 0
        padded[1:] = counts
        return (padded, signed)

    def periodic(p, start):
        first = max(1, int(start) + (int(start) < start))
        center, before, after = (p[first:-1], p[first - 1:-2], p[first + 1:])
        if np.count_nonzero(center) < 6:
            return np.empty(0, dtype=int)
        ix = ((center >= before) & (center > after) & (center > 3 * np.minimum(before, after))).nonzero()[0] + first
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
