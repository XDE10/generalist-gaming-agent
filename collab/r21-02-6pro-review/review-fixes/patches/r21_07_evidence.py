"""R21-07 exact evidence snapshots and audited UI consumer repairs.

This build-time transform runs after r21_refactor. It preserves evidence pixels,
thresholds and causal decisions. No runtime wrapper, inference route or feature
flag is introduced. All replacements are anchored to one reviewed definition.
"""
from __future__ import annotations

import ast
import textwrap


def _rewrite(source, name, edit, owner=None):
    tree = ast.parse(source)
    body = tree.body if owner is None else next(
        n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    nodes = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(nodes) != 1:
        raise ValueError(f'R21-07 expected one {owner or "module"}.{name}')
    node = nodes[0]
    lines = source.splitlines(keepends=True)
    original = textwrap.dedent(''.join(lines[node.lineno-1:node.end_lineno]))
    replacement = edit(original)
    if replacement == original:
        raise ValueError(f'R21-07 no change in {name}')
    compile(replacement, 'r21_07_definition', 'exec')
    lines[node.lineno-1:node.end_lineno] = [textwrap.indent(replacement.rstrip()+'\n', ' '*node.col_offset)]
    return ''.join(lines)


def _once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('R21-07 evidence anchor count: '+repr(old))
    return source.replace(old, new, 1)


def _observe(code):
    anchor = '    now = int(obs.frame); self.grid = int(obs.info.get("grid_frames", 4))'
    code = _once(code, anchor,
        '    # One privately owned immutable snapshot per observed endpoint.\n'
        '    # All retained windows share it; caller mutation cannot alter history.\n'
        '    pixels = pixels.copy()\n'
        '    pixels.setflags(write=False)\n'+anchor)
    code = _once(code, 'self._spatial_observe(obs, pixels, crop, frame_hashes)',
                 'self._spatial_observe(obs, pixels, crop, frame_hashes, _owned=True)')
    if code.count('pixels.copy()') != 5:
        raise ValueError('R21-07 endpoint snapshot count drift')
    # Keep only the private entry copy; every former retained copy is read-only.
    head, tail = code.split('pixels = pixels.copy()', 1)
    code = head+'pixels = pixels.copy()'+tail.replace('pixels.copy()', 'pixels')
    code = _once(code,
        '    self._hashes = {f:v for f,v in self._hashes.items() if now-30*self.grid <= f <= now}\n'
        '    self._hash_conflicts = {f for f in self._hash_conflicts if now-30*self.grid <= f <= now}',
        '    lower = now - 30*self.grid\n'
        '    for stale in [f for f in self._hashes if f < lower or f > now]:\n'
        '        del self._hashes[stale]\n'
        '    if self._hash_conflicts:\n'
        '        self._hash_conflicts.difference_update(\n'
        '            [f for f in self._hash_conflicts if f < lower or f > now])')
    return _once(code, '    self.buttons = tuple(b for b in buttons if not any(',
                 '    self.buttons = tuple(buttons) if not self.cooling else tuple(b for b in buttons if not any(')


def _spatial(code):
    code = _once(code, 'def _spatial_observe(self, obs, pixels, crop, frame_hashes):',
                 'def _spatial_observe(self, obs, pixels, crop, frame_hashes, *, _owned=False):')
    code = _once(code, 'owned = pixels.copy()', 'owned = pixels if _owned else pixels.copy()')
    start = code.index("    samples = [")
    stop = code.index("\n    for frame in sorted(self._spatial_raw):", start) + 1
    code = code[:start] + '''    fps = int(obs.info.get('fps', 20))
    history = getattr(obs, 'history', ()) or ()
    frames = getattr(obs, 'frames', ()) or ()
    current = ((now / fps, raw_now),) if raw_now is not None and fps > 0 else ()
    evidence = self._spatial_raw
    conflicts = self._hash_conflicts
    for samples in (history, frames, current):
        for item in samples:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                continue
            timestamp, raw = item
            if not isinstance(raw, (bytes, bytearray)):
                continue
            frame = round(float(timestamp) * fps)
            dig = hashes.get(frame)
            if lower <= frame <= now and dig and frame not in conflicts:
                existing = evidence.get(frame)
                if existing is None or existing[0] != dig or existing[1] is not raw:
                    evidence[frame] = (dig, bytes(raw))
    stale = []
    raw_bytes = 0
    for frame, (_, raw) in evidence.items():
        if lower <= frame <= now and frame not in conflicts:
            raw_bytes += len(raw)
        else:
            stale.append(frame)
    for frame in stale:
        del evidence[frame]
''' + code[stop:]
    pressure = ('    for frame in sorted(self._spatial_raw):\n'
                '        if raw_bytes <= 24 * 1024 * 1024:\n'
                '            break\n'
                '        raw_bytes -= len(self._spatial_raw.pop(frame)[1])')
    return _once(code, pressure,
                 '    if raw_bytes > 24 * 1024 * 1024:\n'+textwrap.indent(pressure, '    '))


def _pixels(code):
    code = _once(code,
        '    cur = frame.crop(fbox) if fbox else frame\n'
        '    reduced = cur.reduce(max(1, min(cur.size) // 80))',
        '    # Integer in-bounds box reduction equals crop then reduce, without the full crop copy.\n'
        '    box = tuple(map(int, key)) if (frame.mode == "RGB" and key and len(key) == 4\n'
        '        and all(isinstance(v, (int, _BENP.integer)) and not isinstance(v, bool) for v in key)) else None\n'
        '    valid = box is not None and 0 <= box[0] < box[2] <= frame.width and 0 <= box[1] < box[3] <= frame.height\n'
        '    factor = max(1, min(box[2]-box[0], box[3]-box[1]) // 80) if valid else 1\n'
        '    if factor > 1:\n'
        '        reduced = frame.reduce(factor, box=box)\n'
        '    else:\n'
        '        cur = frame if not fbox or tuple(fbox) == (0, 0, *frame.size) else frame.crop(fbox)\n'
        '        factor = max(1, min(cur.size) // 80)\n'
        '        reduced = cur if factor == 1 else cur.reduce(factor)')
    return _once(code,
        '    pixels = _BENP.asarray(reduced.resize((112, 80), Image.Resampling.BILINEAR), dtype=_BENP.int16)',
        '    resized = reduced if reduced.size == (112, 80) else reduced.resize((112, 80), Image.Resampling.BILINEAR)\n'
        '    pixels = _BENP.asarray(resized, dtype=_BENP.int16)')


def _window(code):
    return _once(code,
        '    return bool(hashes) and all(hashes), bool(hashes) and all(hashes) and len(set(hashes)) == 1',
        '    complete = bool(hashes) and all(hashes)\n'
        '    return complete, complete and hashes.count(hashes[0]) == len(hashes)')


def _mask(code):
    code = _once(code, 'delta = _BENP.abs(a - b)', 'delta = a - b')
    code = _once(code,
        'delta = _BENP.abs(a.astype(_BENP.int16, copy=False) - b.astype(_BENP.int16, copy=False))',
        'delta = a.astype(_BENP.int16, copy=False) - b.astype(_BENP.int16, copy=False)')
    return _once(code,
        '    return _BENP.maximum(_BENP.maximum(delta[:, :, 0], delta[:, :, 1]), delta[:, :, 2]) > 16',
        '    _BENP.abs(delta, out=delta)\n'
        '    peak = _BENP.maximum(delta[:, :, 0], delta[:, :, 1])\n'
        '    _BENP.maximum(peak, delta[:, :, 2], out=peak)\n'
        '    return peak > 16')


def _visual(code):
    start = "    view = cur if getattr(cur, 'flags', None) is None or cur.flags.c_contiguous else cur.copy()\n    return ('pixels', view.tobytes())"
    return _once(code, start,
        '    # C-order bytes alone can alias a different shape or dtype.\n'
        "    return ('pixels', tuple(cur.shape), cur.dtype.str, cur.tobytes())")


def _cache(code):
    return _once(code, '    key = (episode, crop, visual_id)',
                 '    key = (episode, crop, visual_id, tuple(cur.shape), cur.dtype.str)')


def _adjacent(code):
    if 'by_cell = _r4_grid_by_cell(pts)' not in code:
        raise ValueError('R21-07 expected reviewed grid adjacency')
    return '''def _r4_grid_adjacent_edges(buttons):
    """Nearest visible right/down neighbours; no assumed normalized cell pitch."""
    pts = _r4_norm_buttons(buttons)
    if len(pts) < 2:
        return []
    edges = []
    for a in sorted(pts):
        right = [b for b in pts if b[1] == a[1] and b[0] > a[0]]
        down = [b for b in pts if b[0] == a[0] and b[1] > a[1]]
        neighbours = right or down
        if neighbours:
            b = min(neighbours, key=lambda p: (p[0]-a[0])**2+(p[1]-a[1])**2)
            edges.append((a, b))
    if edges:
        return edges[:_R4_MAX_UI]
    # With no observed axis structure, propose nearest points without claiming
    # an inferred lattice or inventing unobserved intermediate cell centres.
    seen = set()
    for a in pts:
        b = min((p for p in pts if p != a),
                key=lambda p: ((p[0]-a[0])**2+(p[1]-a[1])**2, p[1], p[0]))
        pair = tuple(sorted((a, b), key=lambda p: (p[1], p[0])))
        if pair not in seen:
            seen.add(pair)
            edges.append(pair)
    return edges[:_R4_MAX_UI]
'''


def _explicit_adjacent(code):
    if '_r4_grid_points_adjacent(s, t, origin)' not in code:
        raise ValueError('R21-07 expected reviewed explicit grid adjacency')
    return '''def _r4_explicit_adjacent_edges(srcs, tgts):
    """Role-filtered consecutive visible row/column points, at any cell pitch."""
    rows, cols, adjacent = {}, {}, set()
    for point in sorted(set(srcs + tgts)):
        rows.setdefault(point[1], []).append(point)
        cols.setdefault(point[0], []).append(point)
    for line in list(rows.values()) + list(cols.values()):
        for a, b in zip(line, line[1:]):
            adjacent.add((a, b))
            adjacent.add((b, a))
    return [(s, t) for s in srcs for t in tgts if (s, t) in adjacent][:_R4_MAX_UI]
'''


def apply(nb):
    source = ''.join(nb['cells'][13]['source'])
    source = _once(source,
        's.ui_buttons: up to 10 candidate center pairs (x,y), each coordinate on 0..999.',
        's.ui_buttons: up to 14 candidate center pairs (x,y), each coordinate on 0..999.')
    for name, edit, owner in (
        ('observe', _observe, 'EvidenceLedger'),
        ('_spatial_observe', _spatial, 'EvidenceLedger'),
        ('_window', _window, 'EvidenceLedger'),
        ('mask', _mask, 'EvidenceLedger'),
        ('_evidence_pixels', _pixels, None),
        ('be_production_ui_visual_id', _visual, None),
        ('be_production_ui_candidates', _cache, None),
        ('_r4_grid_adjacent_edges', _adjacent, None),
        ('_r4_explicit_adjacent_edges', _explicit_adjacent, None),
    ):
        source = _rewrite(source, name, edit, owner)
    compile(source, 'r21_07_evidence_cell13', 'exec')
    nb['cells'][13]['source'] = source.splitlines(keepends=True)
    return nb
