"""R21-07 exact integer crop tests and vectorized tracker Blob fields.

This is a build-time source replacement, with exact reviewed predecessor pins.
The emitted runtime keeps the original definitions and class ownership; no
wrapper, threshold, feature flag or dependency is added.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap

PREDECESSOR_DEFINITIONS = {'content_box': '4bd916315a1a1e136ed5d582b3256e00e5e822c1c6baa65a9e58d42eec23eecb', '_objects': '4824f0e6990360ca90bcb224aabc26fa4f6a5633ac817ebf905032e2f7abeaeb'}


def content_box(frame):
    """Same crop thresholds, expressed as integer interval membership.

    RGB samples and their per-channel median are integral or half-integral.
    With the production integer tolerance, an integer pixel is inside the
    original closed interval exactly when ceil(bg-tol) <= px <= floor(bg+tol).
    Non-integer/custom tolerances retain the original arithmetic path.
    """
    owned = getattr(frame, '_r21_decoded', False)
    if owned and hasattr(frame, '_r21_content_box'):
        return frame._r21_content_box
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    a = (np.asarray(frame.reduce(k)) if k > 1 else _frame_rgb(frame) if owned else np.asarray(frame))
    exact_integer = (a.dtype == _np.uint8 and a.ndim == 3 and a.shape[-1] == 3 and a.size > 0
                     and getattr(frame, 'mode', None) == 'RGB'
                     and type(CROP_TOL) is int and 0 <= CROP_TOL <= 255)
    if not exact_integer:
        a = a.astype(np.int16, copy=False)
    h, w, _ = a.shape
    ring = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3),
                           a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    if exact_integer:
        low = np.ceil(bg-CROP_TOL).astype(np.int16)
        high = np.floor(bg+CROP_TOL).astype(np.int16)
        def outside(pixels):
            value = (pixels[..., 0] < low[0]) | (pixels[..., 0] > high[0])
            for channel in (1, 2):
                value |= ((pixels[..., channel] < low[channel])
                          | (pixels[..., channel] > high[channel]))
            return value
    else:
        def outside(pixels):
            return (_rgb_abs_max(pixels, bg) if pixels.shape[-1] == 3
                    else np.abs(pixels-bg).max(-1)) > CROP_TOL
    if outside(ring).mean() > .03:
        result = None
    else:
        mask = outside(a)
        rows = np.flatnonzero(mask.sum(1) >= 2)
        cols = np.flatnonzero(mask.sum(0) >= 2)
        if rows.size == 0 or cols.size == 0:
            result = (fw*.5, fh*.5, fw*.5, fh*.5)
        else:
            sx, sy = fw/w, fh/h
            result = (cols[0]*sx, rows[0]*sy, (cols[-1]+1)*sx, (rows[-1]+1)*sy)
    if owned:
        frame._r21_content_box = result
    return result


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


def apply(nb):
    source = ''.join(nb['cells'][13]['source'])
    tree = ast.parse(source)
    tracker = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CtlTracker']
    if len(tracker) != 1:
        raise ValueError('R21-07 expected exactly one CtlTracker')
    edits = []
    for body, name, replacement in ((tree.body, 'content_box', content_box),
                                    (tracker[0].body, '_objects', _objects)):
        nodes = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == name]
        if len(nodes) != 1:
            raise ValueError('R21-07 perception definition count: '+name)
        node = nodes[0]
        original = textwrap.dedent(''.join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])).rstrip()+'\n'
        if hashlib.sha256(original.encode()).hexdigest() != PREDECESSOR_DEFINITIONS[name]:
            raise ValueError('R21-07 perception predecessor drift: '+name)
        new = textwrap.indent(inspect.getsource(replacement), ' '*node.col_offset)
        edits.append((node.lineno-1, node.end_lineno, new))
    lines = source.splitlines(keepends=True)
    for start, end, replacement in sorted(edits, reverse=True):
        lines[start:end] = [replacement]
    updated = ''.join(lines)
    compile(updated, 'r21_07_perception_cell13', 'exec')
    nb['cells'][13]['source'] = updated.splitlines(keepends=True)
    return nb
