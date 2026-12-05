def _objects(self, view):
    """Original component/order semantics, with vectorized final Blob fields."""
    cached = getattr(self, '_r21_object_geometry', None)
    if cached is not None and cached[0].shape == view.shape and _np.array_equal(cached[0], view):
        return _ctl_geometry_objects(self, cached)
    h, w, _ = view.shape
    q = (view >> 5).astype(_np.int16)
    code = ((q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]).ravel()
    counts = _np.bincount(code, minlength=512)
    total = float(h*w)
    order = [int(c) for c in _np.argsort(-counts, kind='stable')[:24]
             if 3 <= counts[c] <= .2*total]
    if not order:
        self._r21_object_geometry = None
        return []
    grouped = _np.argsort(code, kind='stable')
    ends = _np.cumsum(counts)
    sizes = counts[order]
    flat = _np.concatenate([grouped[ends[c]-counts[c]:ends[c]] for c in order])
    yb, xb = _np.divmod(flat, w)
    colour = _np.repeat(_np.arange(len(order)), sizes)
    C = CTL_CELL
    cm = _np.zeros((len(order), -(-h//C), -(-w//C)), dtype=bool)
    cy, cx = yb//C, xb//C
    cm[colour, cy, cx] = True
    lab, size = _ctl_all_colour_components(cm)
    lb = lab[colour, cy, cx]
    cnt = _np.bincount(lb, minlength=size+1)
    sx = _np.bincount(lb, weights=xb, minlength=size+1)
    sy = _np.bincount(lb, weights=yb, minlength=size+1)
    x0, y0 = _np.full(size+1, w), _np.full(size+1, h)
    x1, y1 = _np.zeros(size+1, int), _np.zeros(size+1, int)
    _np.minimum.at(x0, lb, xb); _np.minimum.at(y0, lb, yb)
    _np.maximum.at(x1, lb, xb); _np.maximum.at(y1, lb, yb)
    pixels = view[yb, xb]
    rgb = [_np.bincount(lb, weights=pixels[:, j], minlength=size+1) for j in range(3)]
    static = self.static_mask()
    stc = (_np.bincount(lb, weights=static[yb, xb].astype(_np.float64), minlength=size+1)
           if static is not None else None)
    gx, gy = 1000./w, 1000./h
    bw = _np.maximum(1, ((x1-x0+1)*gx).astype(_np.intp))
    bh = _np.maximum(1, ((y1-y0+1)*gy).astype(_np.intp))
    eligible = (cnt <= .04*total) & (bw <= 300) & (bh <= 300)
    selected = []
    label_base = 1
    for c in range(len(order)):
        label_limit = int(lab[c].max()) + 1
        components = _np.flatnonzero(cnt[label_base:label_limit]) + label_base
        label_base = label_limit
        components = components[cnt[components] >= 2]
        rank = _np.argsort(-cnt[components], kind='stable')
        chosen = components[rank[:12]]
        top_counts = cnt[components[rank[:13]]]
        if len(top_counts) > 1 and (top_counts[1:] == top_counts[:-1]).any():
            ys, xs = _np.nonzero(cm[c])
            seeds = _np.asarray(list(set(zip(ys.tolist(), xs.tolist()))), dtype=_np.intp)
            seen = lab[c, seeds[:, 0], seeds[:, 1]]
            first = _np.full(size+1, seen.size, dtype=_np.int32)
            _np.minimum.at(first, seen, _np.arange(seen.size, dtype=_np.int32))
            chosen = components[_np.lexsort((first[components], -cnt[components]))][:12]
        selected.extend(chosen[eligible[chosen]].tolist())
        if len(selected) >= 80:
            break
    ix = _np.asarray(selected, dtype=_np.intp)
    n = cnt[ix]
    if view.dtype.itemsize < _np.dtype(_np.intp).itemsize:
        fields = _np.column_stack([
            ((sx[ix]/n+.5)*gx).astype(_np.intp), ((sy[ix]/n+.5)*gy).astype(_np.intp),
            bw[ix], bh[ix], n, (x0[ix]*gx).astype(_np.intp), (y0[ix]*gy).astype(_np.intp),
            ((x1[ix]+1)*gx).astype(_np.intp)-1, ((y1[ix]+1)*gy).astype(_np.intp)-1,
            *[(value[ix]/n).astype(_np.intp) for value in rgb]]).tolist()
    else:
        # The original unbounded Python ints also support large integer RGB
        # arrays whose quantization wraps into otherwise valid colour buckets.
        fields = [(int((sx[i]/count+.5)*gx), int((sy[i]/count+.5)*gy),
                   int(bw[i]), int(bh[i]), count, int(x0[i]*gx), int(y0[i]*gy),
                   int((x1[i]+1)*gx)-1, int((y1[i]+1)*gy)-1,
                   *(int(value[i]/count) for value in rgb))
                  for i in selected for count in (int(cnt[i]),)]
    geometry = tuple((i, tuple(values)) for i, values in zip(selected, fields))
    out = [Blob(*values, static=bool(stc is not None and stc[i] >= .9*values[4]))
           for i, values in geometry]
    self._r21_object_geometry = (view.copy(), geometry, yb, xb, lb, size)
    return out
