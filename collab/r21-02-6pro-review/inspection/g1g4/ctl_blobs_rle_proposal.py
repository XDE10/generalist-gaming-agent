"""Isolated exact-label RLE proposal; not yet the production patch."""
def ctl_blobs(mask, limit=40, min_n=1, img=None, static=None):
    """Blobs of a boolean (h, w) mask, largest first (8-connected 4 px cells, so fragments within a cell join);
    with img (h, w, 3) each blob also gets its mean colour; with static (h, w) bool, blob.static = at least 90% of
    its pixels are static."""
    h, w = mask.shape
    C = CTL_CELL
    # Keep the old cell-grid ordering and set insertion order: equal-sized
    # component ties depend on those label IDs. Only pixel aggregation is sparse.
    yb, xb = _np.nonzero(mask)
    if len(yb) == 0:
        return []
    cm = _np.zeros((-(-h // C), -(-w // C)), bool)
    cm[yb // C, xb // C] = True
    ys, xs = _np.nonzero(cm)
    if len(ys) == 0:
        return []
    # Label horizontal runs, union every 8-neighbour overlap, then restore
    # component IDs in the original tuple-set seed order (including size ties).
    seeds = list(set(zip(ys.tolist(), xs.tolist())))
    starts = cm.copy()
    starts[:, 1:] &= ~cm[:, :-1]
    ends = cm.copy()
    ends[:, :-1] &= ~cm[:, 1:]
    ry, rx = _np.nonzero(starts)
    _, ex = _np.nonzero(ends)
    left, right = rx.tolist(), ex.tolist()
    row_end = _np.cumsum(_np.bincount(ry, minlength=cm.shape[0])).tolist()
    parent = list(range(len(left)))
    rank = [0] * len(left)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous_start = previous_end = 0
    for row, current_end in enumerate(row_end):
        current_start = previous_end
        # A separate scan origin is retained for each current run. One broad
        # previous run can legitimately connect several disjoint current runs.
        scan = previous_start
        for current in range(current_start, current_end):
            lo, hi = left[current] - 1, right[current] + 1
            while scan < previous_end and right[scan] < lo:
                scan += 1
            overlap = scan
            while overlap < previous_end and left[overlap] <= hi:
                a, b = root(current), root(overlap)
                if a != b:
                    if rank[a] < rank[b]:
                        a, b = b, a
                    parent[b] = a
                    if rank[a] == rank[b]:
                        rank[a] += 1
                overlap += 1
        previous_start, previous_end = current_start, current_end
    roots = _np.asarray([root(i) + 1 for i in range(len(left))], dtype=_np.int32)
    run_ids = (_np.cumsum(starts, dtype=_np.int32) - 1).reshape(cm.shape)
    raw_lab = _np.zeros(cm.shape, _np.int32)
    raw_lab[ys, xs] = roots[run_ids[ys, xs]]
    seed_array = _np.asarray(seeds, dtype=_np.intp)
    in_seed_order = raw_lab[seed_array[:, 0], seed_array[:, 1]]
    components, first = _np.unique(in_seed_order, return_index=True)
    priority = components[_np.argsort(first, kind='stable')]
    n = len(priority)
    renumber = _np.zeros(len(left) + 1, _np.int32)
    renumber[priority] = _np.arange(1, n + 1, dtype=_np.int32)
    lab = renumber[raw_lab]
    lb = lab[yb // C, xb // C]
    cnt = _np.bincount(lb, minlength=n + 1)
    order = [int(i) for i in _np.argsort(-cnt[1:], kind='stable') + 1 if cnt[i] >= min_n][:limit]
    if not order:
        return []
    sx = _np.bincount(lb, weights=xb, minlength=n + 1)
    sy = _np.bincount(lb, weights=yb, minlength=n + 1)
    x0 = _np.full(n + 1, w)
    y0 = _np.full(n + 1, h)
    x1 = _np.zeros(n + 1, int)
    y1 = _np.zeros(n + 1, int)
    _np.minimum.at(x0, lb, xb)
    _np.minimum.at(y0, lb, yb)
    _np.maximum.at(x1, lb, xb)
    _np.maximum.at(y1, lb, yb)
    if img is not None and img.shape[:2] == (h, w):
        px = img[yb, xb]
        col = [_np.bincount(lb, weights=px[:, j], minlength=n + 1) for j in range(3)]
    else:
        col = None
    stc = (_np.bincount(lb, weights=static[yb, xb].astype(_np.float64), minlength=n + 1)
           if static is not None and static.shape == (h, w) else None)
    gx, gy = 1000.0 / w, 1000.0 / h
    out = []
    for i in order:
        c = cnt[i]
        rgb = (int(col[0][i] / c), int(col[1][i] / c), int(col[2][i] / c)) if col is not None else (0, 0, 0)
        out.append(Blob(int((sx[i] / c + 0.5) * gx), int((sy[i] / c + 0.5) * gy),
                        max(1, int((x1[i] - x0[i] + 1) * gx)), max(1, int((y1[i] - y0[i] + 1) * gy)), int(c),
                        int(x0[i] * gx), int(y0[i] * gy), int((x1[i] + 1) * gx) - 1, int((y1[i] + 1) * gy) - 1,
                        *rgb, static=bool(stc is not None and stc[i] >= 0.9 * c)))
    return out
