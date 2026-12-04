"""R21 exact CPU perception rewrite, applied after the frozen G1--G4 patches.

Runtime dependencies remain Python, NumPy and Pillow.  The transform changes
definitions in place; it installs no runtime monkeypatch layer.
"""
from __future__ import annotations

import ast
import textwrap


RUNTIME = r'''
def _decode_rgb(raw):
    """One full image decode; derived PIL/NumPy representations share its pixels.

    Only frames created here are treated as immutable inside the perception
    pipeline.  Ordinary caller-owned PIL images retain uncached behavior.
    """
    image = Image.open(io.BytesIO(raw))
    image.load()
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image._r21_decoded = True
    return image


def _frame_rgb(frame):
    """The one uint8 NumPy RGB materialization of an owned decoded frame."""
    if isinstance(frame, _np.ndarray):
        return frame
    owned = getattr(frame, '_r21_decoded', False)
    cached = getattr(frame, '_r21_rgb', None) if owned else None
    if cached is None:
        cached = _np.asarray(frame if frame.mode == 'RGB' else frame.convert('RGB'))
        if owned:
            cached.flags.writeable = False
            frame._r21_rgb = cached
    return cached


def _small(img):
    """Exactly the original RGB->L->bilinear summary, for every endpoint."""
    owned = getattr(img, '_r21_decoded', False)
    cached = getattr(img, '_r21_small', None) if owned else None
    if cached is None:
        if isinstance(img, _np.ndarray):
            img = Image.fromarray(img)
        cached = np.asarray(img.convert('L').resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0
        if owned:
            cached.flags.writeable = False
            img._r21_small = cached
    return cached


def _small_jpeg(raw):
    """A history endpoint uses the identical full-decode luminance pipeline."""
    return _small(_decode_rgb(raw))


def content_box(frame):
    """Original crop estimator, sharing the owned RGB materialization."""
    owned = getattr(frame, '_r21_decoded', False)
    if owned and hasattr(frame, '_r21_content_box'):
        return frame._r21_content_box
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    a = (np.asarray(frame.reduce(k), dtype=np.int16) if k > 1 else
         _frame_rgb(frame).astype(np.int16, copy=False) if owned else np.asarray(frame,dtype=np.int16))
    h, w, _ = a.shape
    ring = np.concatenate([a[:2].reshape(-1,3),a[-2:].reshape(-1,3),
                           a[:,:2].reshape(-1,3),a[:,-2:].reshape(-1,3)])
    bg = np.median(ring,axis=0)
    if (_rgb_abs_max(ring,bg)>CROP_TOL).mean()>.03:
        result = None
    else:
        mask = (_rgb_abs_max(a,bg) if a.shape[-1]==3 else np.abs(a-bg).max(2))>CROP_TOL
        rows = np.flatnonzero(mask.sum(1)>=2)
        cols = np.flatnonzero(mask.sum(0)>=2)
        if rows.size==0 or cols.size==0:
            result = (fw*.5,fh*.5,fw*.5,fh*.5)
        else:
            sx, sy = fw/w,fh/h
            result = (cols[0]*sx,rows[0]*sy,(cols[-1]+1)*sx,(rows[-1]+1)*sy)
    if owned:
        frame._r21_content_box = result
    return result


def _small_motion(agent, obs, frame):
    """Identical bytes short-circuit before history decoding, with exact endpoints."""
    previous = agent.prev_small
    prior_raw = getattr(agent, '_prev_obs_bytes', None)
    if previous is not None and obs.image == prior_raw:
        small = previous
        if getattr(frame, '_r21_decoded', False):
            frame._r21_small = small
    else:
        small = _small(frame)
    delta = 1.0 if previous is None else float(np.abs(small - previous).mean())
    motion = 0.0
    recent = list(getattr(obs, 'frames', None) or [])
    if len(recent) >= 2:
        a, b = _jpeg_of(recent[0]), _jpeg_of(recent[-1])
        # Equality is tested before either endpoint can take a decoding path.
        if a and b and a != b:
            def endpoint(raw):
                if raw == obs.image:
                    return small
                if previous is not None and raw == prior_raw:
                    return previous
                return _small_jpeg(raw)
            motion = float(np.abs(endpoint(b) - endpoint(a)).mean())
    active = max(delta, motion) if previous is not None else 1.0
    agent._prev_obs_bytes = obs.image if isinstance(obs.image,bytes) else bytes(obs.image)
    return small, delta, motion, active


def _evidence_pixels(frame, fbox=None):
    """Original evidence area statistics: exact box reduction then bilinear.

    The PIL image is already RGB-decoded.  This performs no JPEG open/load and
    never reads the max-contrast tracker representation.
    """
    owned = getattr(frame, '_r21_decoded', False)
    key = tuple(fbox) if fbox else None
    cache = getattr(frame, '_r21_evidence', {}) if owned else {}
    if key in cache:
        return cache[key]
    if isinstance(frame, _np.ndarray):
        frame = Image.fromarray(frame)
    cur = frame.crop(fbox) if fbox else frame
    reduced = cur.reduce(max(1, min(cur.size) // 80))
    pixels = _BENP.asarray(reduced.resize((112, 80), Image.Resampling.BILINEAR), dtype=_BENP.int16)
    if owned:
        if len(cache) >= 4:
            cache = {}
        pixels.flags.writeable = False
        cache[key] = pixels
        frame._r21_evidence = cache
    return pixels


def ctl_view(frame, fbox=None):
    """Exact original max-contrast pixels, with uint8 arithmetic and a view.

    Row-major argmax first selects the first row attaining the block maximum,
    then the first maximum within that row. This preserves every tie exactly.
    """
    owned = getattr(frame, '_r21_decoded', False)
    cache = getattr(frame, '_r21_ctl_views', {}) if owned else {}
    cache_key = tuple(fbox) if fbox else None
    if cache_key in cache:
        return cache[cache_key]
    if fbox:
        # PIL rounds fractional crop endpoints and pads out-of-frame coordinates.
        # Production fbox is integral and in bounds; preserve generic PIL behavior.
        x0, y0, x1, y1 = fbox
        a = _frame_rgb(frame)
        if (all(type(v) is int for v in fbox) and 0 <= x0 <= x1 <= a.shape[1]
                and 0 <= y0 <= y1 <= a.shape[0]):
            a = a[y0:y1, x0:x1]
        else:
            a = _frame_rgb(frame.crop(fbox))
    else:
        a = _frame_rgb(frame)
    h, w, _ = a.shape
    k = max(1, -(-max(w, h) // CTL_SIDE))
    if k == 1:
        result = a.astype(_np.int16)
        if owned:
            result.flags.writeable = False
            cache[cache_key] = result
            frame._r21_ctl_views = cache
        return result
    H2, W2 = (h // k) * k, (w // k) * k
    a = a[:H2, :W2]
    sample = a[::2*k, ::2*k].reshape(-1, 3)
    q = sample.astype(_np.int16) >> 4
    code = (q[:,0] << 8) | (q[:,1] << 4) | q[:,2]
    if code.size == 0:
        _np.empty(0).argmax()
    mode = int(_np.bincount(code, minlength=4096).argmax())
    bg = sample[code == mode].mean(0).astype(_np.uint8)
    # One signed 2D channel temporary prevents uint8 wrap. The retained
    # difference image is uint8; no full-frame RGB int16 allocation exists.
    d = _np.abs(_np.subtract(a[...,0], bg[0], dtype=_np.int16)).astype(_np.uint8)
    for channel in (1, 2):
        delta = _np.abs(_np.subtract(a[...,channel], bg[channel], dtype=_np.int16))
        _np.maximum(d, delta, out=d, casting='unsafe')  # proven 0 <= delta <= 255
    b4 = d.reshape(H2 // k, k, W2 // k, k)
    # This is b4.max(3).argmax(1), factored into k contiguous ufunc passes.
    # NumPy's generic uint8 tiny-last-axis reduce was 8 ms on 1080p here.
    row_max = b4[:, :, :, 0].copy()
    for j in range(1, k):
        _np.maximum(row_max, b4[:, :, :, j], out=row_max)
    row = _np.arange(H2 // k)[:, None]
    col = _np.arange(W2 // k)[None, :]
    if k == 2:
        # Two-element first-argmax is a strict comparison. This avoids NumPy's
        # generic short-axis gather/reduce overhead without changing a tie.
        by = (row_max[:,1,:] > row_max[:,0,:]).astype(_np.intp)
        yy, xx0 = row*k + by, col*k
        bx = (d[yy,xx0+1] > d[yy,xx0]).astype(_np.intp)
    else:
        by = row_max.argmax(1)
        bx = b4[row, by, col, :].argmax(2)
    yy, xx = row*k + by, col*k + bx
    # A noncontiguous crop must retain its parent row stride. Contiguous full
    # frames use the much cheaper one-index take; both choose identical RGBs.
    if a.flags.c_contiguous:
        flat = (yy*W2 + xx).ravel()
        result = _np.take(a.reshape(-1,3),flat,axis=0).reshape(H2//k,W2//k,3).astype(_np.int16)
    else:
        result = a[yy,xx].astype(_np.int16)
    if owned:
        if len(cache) >= 4:
            cache = {}
        result.flags.writeable = False
        cache[cache_key] = result
        frame._r21_ctl_views = cache
    return result


def _ctl_blob_pixels(yb, xb, shape, limit=40, min_n=1, img=None, static=None):
    """8-connected CTL_CELL components from one already grouped pixel bucket.

    A NumPy union-find hooks larger component roots to smaller roots, then
    compresses all parents in parallel. Labels are finally ordered by the
    original tuple-set seed traversal, preserving equal-size blob ties.
    """
    h, w = shape
    if not len(yb):
        return []
    C = CTL_CELL
    gh, gw = -(-h // C), -(-w // C)
    cm = _np.zeros((gh, gw), dtype=bool)
    cy, cx = yb // C, xb // C
    cm[cy, cx] = True
    ys, xs = _np.nonzero(cm)
    size = len(ys)
    lab = _np.zeros(cm.shape, dtype=_np.int32)
    lab[ys, xs] = _np.arange(1, size + 1, dtype=_np.int32)
    left, right = [], []
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1], lab[1:]),
                 (lab[:-1, :-1], lab[1:, 1:]), (lab[:-1, 1:], lab[1:, :-1])):
        joined = (a != 0) & (b != 0)
        left.append(a[joined]); right.append(b[joined])
    edge_a, edge_b = _np.concatenate(left), _np.concatenate(right)
    parent = _np.arange(size + 1, dtype=_np.int32)
    while len(edge_a):
        a, b = parent[edge_a], parent[edge_b]
        different = a != b
        if not different.any():
            break
        a, b = a[different], b[different]
        _np.minimum.at(parent, _np.maximum(a, b), _np.minimum(a, b))
        while True:
            compressed = parent[parent]
            if _np.array_equal(compressed, parent):
                break
            parent = compressed
    seeds = _np.asarray(list(set(zip(ys.tolist(), xs.tolist()))), dtype=_np.intp)
    in_seed_order = parent[lab[seeds[:,0], seeds[:,1]]]
    components, first = _np.unique(in_seed_order, return_index=True)
    priority = components[_np.argsort(first, kind='stable')]
    n = len(priority)
    renumber = _np.zeros(size + 1, dtype=_np.int32)
    renumber[priority] = _np.arange(1, n + 1, dtype=_np.int32)
    lb = renumber[parent[lab[cy, cx]]]
    cnt = _np.bincount(lb, minlength=n + 1)
    order = [int(i) for i in _np.argsort(-cnt[1:], kind='stable') + 1 if cnt[i] >= min_n][:limit]
    if not order:
        return []
    sx = _np.bincount(lb, weights=xb, minlength=n + 1)
    sy = _np.bincount(lb, weights=yb, minlength=n + 1)
    x0, y0 = _np.full(n + 1, w), _np.full(n + 1, h)
    x1, y1 = _np.zeros(n + 1, int), _np.zeros(n + 1, int)
    _np.minimum.at(x0, lb, xb); _np.minimum.at(y0, lb, yb)
    _np.maximum.at(x1, lb, xb); _np.maximum.at(y1, lb, yb)
    if img is not None and img.shape[:2] == (h, w):
        px = img[yb, xb]
        colour = [_np.bincount(lb, weights=px[:, j], minlength=n + 1) for j in range(3)]
    else:
        colour = None
    stc = (_np.bincount(lb, weights=static[yb, xb].astype(_np.float64), minlength=n + 1)
           if static is not None and static.shape == (h, w) else None)
    gx, gy = 1000.0 / w, 1000.0 / h
    out = []
    for i in order:
        count = cnt[i]
        rgb = tuple(int(c[i] / count) for c in colour) if colour is not None else (0, 0, 0)
        out.append(Blob(int((sx[i] / count + 0.5) * gx), int((sy[i] / count + 0.5) * gy),
                        max(1, int((x1[i] - x0[i] + 1) * gx)), max(1, int((y1[i] - y0[i] + 1) * gy)), int(count),
                        int(x0[i] * gx), int(y0[i] * gy), int((x1[i] + 1) * gx) - 1, int((y1[i] + 1) * gy) - 1,
                        *rgb, static=bool(stc is not None and stc[i] >= .9 * count)))
    return out


def ctl_blobs(mask, limit=40, min_n=1, img=None, static=None):
    yb, xb = _np.nonzero(mask)
    return _ctl_blob_pixels(yb, xb, mask.shape, limit, min_n, img, static)


def _ctl_all_colour_components(cm):
    """Union all colours' horizontal-run graphs with vectorized compression.

    Horizontal adjacency is encoded by the run label itself. Only the three
    adjacent-row offsets can add an 8-neighbour edge. Consecutive duplicate
    run pairs represent the very same edge and are removed before union.
    """
    starts = cm.copy()
    starts[:, :, 1:] &= ~cm[:, :, :-1]
    lab = _np.cumsum(starts,dtype=_np.int32).reshape(cm.shape)
    size = int(lab.flat[-1]) if lab.size else 0
    lab *= cm
    left, right = [], []
    for a, b in ((lab[:, :-1], lab[:, 1:]),
                 (lab[:, :-1, :-1], lab[:, 1:, 1:]), (lab[:, :-1, 1:], lab[:, 1:, :-1])):
        joined = (a != 0) & (b != 0)
        joined[:, :, 1:] &= ((a[:, :, 1:] != a[:, :, :-1])
                            | (b[:, :, 1:] != b[:, :, :-1]))
        left.append(a[joined]); right.append(b[joined])
    ea, eb = _np.concatenate(left), _np.concatenate(right)
    parent = _np.arange(size + 1, dtype=_np.int32)
    while len(ea):
        a, b = parent[ea], parent[eb]
        different = a != b
        if not different.any():
            break
        a, b = a[different], b[different]
        ea, eb = a, b
        _np.minimum.at(parent, _np.maximum(a,b), _np.minimum(a,b))
        while True:
            compressed = parent[parent]
            if _np.array_equal(compressed,parent):
                break
            parent = compressed
    return parent[lab], size


def _ctl_geometry_objects(tracker, cache):
    """Reconstruct fresh Blobs; immutable geometry never freezes static clocks."""
    _, geometry, yb, xb, lb, size = cache
    static = tracker.static_mask()
    counts = (_np.bincount(lb, weights=static[yb, xb].astype(_np.float64), minlength=size+1)
              if static is not None else None)
    return [Blob(*fields, static=bool(counts is not None and counts[label] >= .9*fields[4]))
            for label, fields in geometry]
'''

FRAME_FOR = '''
def _frame_for(self, obs):
    """Share this observation's one full RGB decode across wrapper and agent."""
    cached = getattr(self, '_r21_frame_cache', None)
    raw = obs.image
    if (cached is not None and cached[0] == obs.frame and isinstance(raw, bytes)
            and cached[1] is raw):
        return cached[2]
    frame = _decode_rgb(raw)
    if (cached is not None and isinstance(raw, bytes) and isinstance(cached[1], bytes)
            and raw == cached[1]):
        # Equal immutable encoded bytes imply equal decoded RGB. Reuse only
        # pure representations; tracker clocks and state are still updated.
        for name in ('_r21_rgb', '_r21_small', '_r21_ctl_views', '_r21_evidence', '_r21_content_box'):
            if hasattr(cached[2], name):
                setattr(frame, name, getattr(cached[2], name))
    self._r21_frame_cache = (obs.frame, raw, frame)
    return frame
'''

OBJECTS = '''
def _objects(self, view):
    cached = getattr(self, '_r21_object_geometry', None)
    if cached is not None and cached[0].shape == view.shape and _np.array_equal(cached[0],view):
        return _ctl_geometry_objects(self,cached)
    h, w, _ = view.shape
    q = (view >> 5).astype(_np.int16)
    code = ((q[...,0] << 6) | (q[...,1] << 3) | q[...,2]).ravel()
    counts = _np.bincount(code, minlength=512)
    total = float(h*w)
    order = [int(c) for c in _np.argsort(-counts, kind='stable')[:24]
             if 3 <= counts[c] <= .2*total]
    if not order:
        self._r21_object_geometry = None
        return []
    # One stable integer bucket sort groups every colour; no code == c scans.
    grouped = _np.argsort(code, kind='stable')
    ends = _np.cumsum(counts)
    sizes = counts[order]
    flat = _np.concatenate([grouped[ends[c]-counts[c]:ends[c]] for c in order])
    yb, xb = _np.divmod(flat,w)
    colour = _np.repeat(_np.arange(len(order)), sizes)
    C = CTL_CELL
    cm = _np.zeros((len(order), -(-h//C), -(-w//C)), dtype=bool)
    cy, cx = yb//C, xb//C
    cm[colour,cy,cx] = True
    lab, size = _ctl_all_colour_components(cm)
    lb = lab[colour,cy,cx]
    cnt = _np.bincount(lb,minlength=size+1)
    sx = _np.bincount(lb,weights=xb,minlength=size+1)
    sy = _np.bincount(lb,weights=yb,minlength=size+1)
    x0, y0 = _np.full(size+1,w), _np.full(size+1,h)
    x1, y1 = _np.zeros(size+1,int), _np.zeros(size+1,int)
    _np.minimum.at(x0,lb,xb); _np.minimum.at(y0,lb,yb)
    _np.maximum.at(x1,lb,xb); _np.maximum.at(y1,lb,yb)
    pixels = view[yb,xb]
    rgb = [_np.bincount(lb,weights=pixels[:,j],minlength=size+1) for j in range(3)]
    static = self.static_mask()
    stc = (_np.bincount(lb,weights=static[yb,xb].astype(_np.float64),minlength=size+1)
           if static is not None else None)
    gx, gy = 1000./w, 1000./h
    out, geometry = [], []
    label_base = 1
    for c in range(len(order)):
        # Colours occupy disjoint increasing label intervals. Slice their
        # nonempty component counts directly, without sorting pixel labels.
        label_limit = int(lab[c].max()) + 1
        components = _np.flatnonzero(cnt[label_base:label_limit]) + label_base
        label_base = label_limit
        components = components[cnt[components] >= 2]
        rank = _np.argsort(-cnt[components],kind='stable')
        chosen = components[rank[:12]]
        # Seed order matters only when accepted component counts tie. Most
        # dense colour fields have one giant component and need no Python set.
        top_counts = cnt[components[rank[:13]]]
        if len(top_counts)>1 and (top_counts[1:] == top_counts[:-1]).any():
            ys, xs = _np.nonzero(cm[c])
            seeds = _np.asarray(list(set(zip(ys.tolist(),xs.tolist()))), dtype=_np.intp)
            seen = lab[c,seeds[:,0],seeds[:,1]]
            first = _np.full(size+1, seen.size, dtype=_np.int32)
            _np.minimum.at(first, seen, _np.arange(seen.size, dtype=_np.int32))
            chosen = components[_np.lexsort((first[components], -cnt[components]))][:12]
        for i in chosen:
            count = int(cnt[i])
            bw, bh = max(1,int((x1[i]-x0[i]+1)*gx)), max(1,int((y1[i]-y0[i]+1)*gy))
            if count > .04*total or bw>300 or bh>300:
                continue
            fields = (int((sx[i]/count+.5)*gx),int((sy[i]/count+.5)*gy),bw,bh,count,
                      int(x0[i]*gx),int(y0[i]*gy),int((x1[i]+1)*gx)-1,int((y1[i]+1)*gy)-1,
                      *(int(v[i]/count) for v in rgb))
            geometry.append((int(i),fields))
            out.append(Blob(*fields,static=bool(stc is not None and stc[i]>=.9*count)))
        if len(out) >= 80:
            break
    self._r21_object_geometry = (view.copy(),tuple(geometry),yb,xb,lb,size)
    return out
'''

MATCH_HEAD = '''
def _match(self, objs, u):
    t, cand = self.t, {}
    gx, gy, pk = self.shift
    known_shift = pk >= CTL_SHIFT_MIN
    if objs and self.tracks:
        # Form a conservative pairwise distance lower-bound matrix. Its
        # Chebyshev distance never exceeds hypot, so rejection cannot lose a
        # boundary match through a NumPy/libm rounding difference. Scalar hypot
        # retains all original distances, greedy ties and ambiguity checks.
        xy = _np.asarray([(b.x,b.y) for b in objs], dtype=_np.float64)
        old = _np.asarray([(tr['x'],tr['y']) for tr in self.tracks], dtype=_np.float64)
        dx, dy = xy[None,:,0] - old[:,None,0], xy[None,:,1] - old[:,None,1]
        distance = _np.maximum(_np.abs(dx), _np.abs(dy))
        if known_shift:
            _np.minimum(distance, _np.maximum(_np.abs(dx-gx),_np.abs(dy-gy)), out=distance)
        sizes = _np.asarray([b.n for b in objs], dtype=_np.float64)
        old_sizes = _np.asarray([max(1,tr['n']) for tr in self.tracks], dtype=_np.float64)
        ratio = sizes[None,:] / old_sizes[:,None]
        colours = _np.asarray([b.rgb for b in objs], dtype=_np.int16)
        old_colours = _np.asarray([tr['rgb'] for tr in self.tracks], dtype=_np.int16)
        eligible = ((ratio >= .5) & (ratio <= 2.)
                    & (_rgb_abs_max(colours[None,:,:],old_colours[:,None,:]) <= 48)
                    & (distance <= CTL_TRACK_R))
        rows, cols = _np.nonzero(eligible)
        for i0, j0 in zip(rows, cols):
            i, j = int(i0), int(j0)
            tr, b = self.tracks[i], objs[j]
            d = _math.hypot(b.x-tr['x'], b.y-tr['y'])
            if known_shift:
                d = min(d, _math.hypot(b.x-tr['x']-gx, b.y-tr['y']-gy))
            if d <= CTL_TRACK_R:
                cand.setdefault(i, []).append((d,j))
'''


def replace_definition(source, name, replacement, *, owner=None):
    tree = ast.parse(source)
    nodes = tree.body
    if owner:
        owners = [n for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner]
        if len(owners) != 1:
            raise ValueError('owner mismatch: ' + owner)
        nodes = owners[0].body
    matches = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name]
    if len(matches) != 1:
        raise ValueError('definition mismatch: ' + str(owner) + '.' + name)
    node = matches[0]
    lines = source.splitlines(keepends=True)
    body = textwrap.dedent(replacement).strip() + '\n'
    if owner:
        body = textwrap.indent(body, ' ' * node.col_offset)
    lines[node.lineno-1:node.end_lineno] = [body]
    return ''.join(lines)


def apply(nb):
    source = ''.join(nb['cells'][13]['source'])
    original = source
    runtime_tree = ast.parse(RUNTIME)
    for node in runtime_tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        body = ast.get_source_segment(RUNTIME, node)
        existing = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == node.name]
        if existing:
            source = replace_definition(source, node.name, body)
        else:
            source += '\n\n' + body + '\n'
    source = replace_definition(source, '_objects', OBJECTS, owner='CtlTracker')
    tracker = next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='CtlTracker')
    match = next(n for n in tracker.body if isinstance(n,ast.FunctionDef) and n.name=='_match')
    old_match = ast.get_source_segment(source, match)
    tail = old_match[old_match.index('        pairs = []'):]
    # The old match tail is an indented method block. Rebuild it unambiguously.
    match_body = textwrap.dedent(MATCH_HEAD).strip() + '\n' + textwrap.indent(textwrap.dedent(tail),'    ')
    source = replace_definition(source, '_match', match_body, owner='CtlTracker')
    qwen = next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='QwenAgent')
    lines = source.splitlines(keepends=True)
    lines[qwen.end_lineno:qwen.end_lineno] = ['\n' + textwrap.indent(textwrap.dedent(FRAME_FOR).strip()+'\n','    ')]
    source = ''.join(lines)
    source = source.replace('        frame = _decode_rgb(obs.image)\n', '        frame = self._frame_for(obs)\n', 1)
    source = source.replace('        self._prev_obs_bytes = None\n', '        self._prev_obs_bytes = None\n        self._r21_frame_cache = None\n', 1)
    begin = source.index('    if self.ctl_vnow is not None:\n', source.index('def _be_observe('))
    end = source.index('    tracker = self.ctl_track\n', begin)
    source = source[:begin] + '    pixels = _evidence_pixels(frame, self.fbox)\n' + source[end:]
    # Both UI scans use the same RGB edge magnitudes. Compute them once and
    # use the already exact three-channel kernel instead of four tiny-axis
    # max reductions; only each scan's threshold remains inside the closure.
    ui_node = next(n for n in ast.parse(source).body
                   if isinstance(n,ast.FunctionDef) and n.name=='be_ui_candidates')
    ui = ast.get_source_segment(source,ui_node)
    ui = ui.replace('    result, seen = [], set()\n',
                    '    result, seen = [], set()\n'
                    '    vertical = _rgb_abs_max(rgb[1:], rgb[:-1])\n'
                    '    horizontal = _rgb_abs_max(rgb[:,1:], rgb[:,:-1])\n',1)
    ui = ui.replace('_BENP.max(_BENP.abs(rgb[1:]-rgb[:-1]), axis=2)', 'vertical',1)
    ui = ui.replace('_BENP.max(_BENP.abs(rgb[:,1:]-rgb[:,:-1]), axis=2)', 'horizontal',1)
    source = replace_definition(source,'be_ui_candidates',ui)
    # Only exact redundancy is removed from phase correlation: dimensions and
    # FFT dtype/normalization/tie order remain the original algorithm.
    source = source.replace('    c0 = int(((_rgb_abs_max(cur, prev) > CTL_TOL) & live).sum())\n',
                            '    changed = _rgb_abs_max(cur, prev) > CTL_TOL\n    c0 = int(_np.count_nonzero(changed & live))\n',1)
    source = source.replace('        cz = int(((_rgb_abs_max(c, prev[ys, xs]) > CTL_TOL) & m).sum())\n',
                            '        cz = int(_np.count_nonzero(changed[ys, xs] & m))\n',1)
    if source == original:
        raise ValueError('hotpath transform did not change source')
    compile(source, 'r21_hotpath_cell13', 'exec')
    nb['cells'][13]['source'] = source.splitlines(keepends=True)
    return nb
