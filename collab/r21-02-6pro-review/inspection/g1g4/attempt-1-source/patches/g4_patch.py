"""G4 bounded perception optimizations on the frozen R21 source.

Apply after rtc/causal/G1/G2-G3. Exact structural optimizations preserve blob and
matching output; PIL reduce/draft/index resampling is explicitly approximate.
This patch does not edit UI candidates, causal classification, prompts or AST.
"""
import ast
import hashlib
import textwrap

REPLACEMENTS = {(13, 'ctl_view'): {'sha256': 'f73b3295ba1b4bd0ec5e269c2b18fc1af2c330356dba970db4c51591cb734992',
                    'source': 'def ctl_view(frame, fbox=None):\n'
                              '    """The game area (frame crop) shrunk by a whole factor to at most '
                              '~CTL_SIDE px on its long side, as an int16\n'
                              '    (h, w, 3) array. Each k x k block keeps its pixel that differs most from '
                              'the background colour, so thin or\n'
                              '    small sprites (bullets, rings, lines) survive the shrink with their exact '
                              'colours."""\n'
                              '    im = frame.crop(fbox) if fbox else frame\n'
                              "    a = _np.asarray(im.convert('RGB'), dtype=_np.int16)\n"
                              '    h, w, _ = a.shape\n'
                              '    k = max(1, -(-max(w, h) // CTL_SIDE))\n'
                              '    if k == 1:\n'
                              '        return a\n'
                              '    H2, W2 = (h // k) * k, (w // k) * k\n'
                              '    a = a[:H2, :W2]\n'
                              '    s = a[::2 * k, ::2 * k].reshape(-1, 3)\n'
                              '    q = s >> 4\n'
                              '    code = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]\n'
                              '    vals, cnt = _np.unique(code, return_counts=True)\n'
                              '    bg = s[code == vals[cnt.argmax()]].mean(0)\n'
                              '    bg = bg.astype(_np.int16)\n'
                              '    d = _rgb_abs_max(a, bg)\n'
                              '    blocks = d.reshape(H2 // k, k, W2 // k, k).transpose(0, 2, 1, '
                              '3).reshape(H2 // k, W2 // k, k * k)\n'
                              '    by, bx = _np.divmod(blocks.argmax(-1), k)\n'
                              '    yy = _np.arange(H2 // k)[:, None] * k + by\n'
                              '    xx = _np.arange(W2 // k)[None, :] * k + bx\n'
                              '    return a[yy, xx]'},
 (13, 'ctl_still'): {'sha256': '22b6a3052c330d37f0bc1fe09c3a8542b846667e59557b21c4d600366a0e08c6',
                     'source': 'def ctl_still(cur, prev):\n'
                               '    """True when (almost) no pixel of the game area changed between two '
                               'controller views."""\n'
                               '    if cur is None or prev is None or cur.shape != prev.shape:\n'
                               '        return False\n'
                               '    return int((_rgb_abs_max(cur, prev) > CTL_TOL).sum()) < CTL_STILL_PX'},
 (13, 'ctl_scene_shift'): {'sha256': 'b20b987b66b32e33c5000f7ee171ed60e82fed4de1e22280de9716164fbd28d0',
                           'source': 'def ctl_scene_shift(prev, cur, static=None):\n'
                                     '    """(dx, dy, strength): how far (px) the scene as a whole moved '
                                     'from prev to cur, i.e. the camera scrolling.\n'
                                     '    Candidate shifts are the top peaks of a phase correlation (static '
                                     'pixels, the HUD, left out); the one kept is\n'
                                     '    the shift that explains most of the change between the two views, '
                                     'and only if it explains most of it and a\n'
                                     '    sizeable part of the view (a few sprites moving together do not '
                                     'make a scroll).\n'
                                     '    (0, 0, 1.0) = the scene did not scroll; strength 0 = unknown (a '
                                     'flash, a fade, a new screen)."""\n'
                                     '    if prev is None or cur is None or prev.shape != cur.shape:\n'
                                     '        return 0, 0, 0.0\n'
                                     '    h, w = cur.shape[:2]\n'
                                     '    area = h * w\n'
                                     '    live = _np.ones((h, w), bool) if static is None or static.shape != '
                                     '(h, w) else ~static\n'
                                     '    c0 = int(((_rgb_abs_max(cur, prev) > CTL_TOL) & live).sum())\n'
                                     '    if c0 < max(20, 0.03 * area):                  # little changed: '
                                     'sprites moved, the scene did not scroll\n'
                                     '        return 0, 0, 1.0\n'
                                     '    big = 0.0 if c0 >= 0.25 * area else 1.0       # a large '
                                     'unexplained change = unknown\n'
                                     '    a, b = _gray(prev).astype(_np.float32), '
                                     '_gray(cur).astype(_np.float32)\n'
                                     '    if not live.all():\n'
                                     '        a[~live] = a[live].mean()\n'
                                     '        b[~live] = b[live].mean()\n'
                                     '    win = _WIN.get((h, w))\n'
                                     '    if win is None:\n'
                                     '        win = _WIN[(h, w)] = _np.outer(_np.hanning(h), '
                                     '_np.hanning(w)).astype(_np.float32)\n'
                                     '    F = _np.fft.rfft2((a - a.mean()) * win)\n'
                                     '    G = _np.fft.rfft2((b - b.mean()) * win)\n'
                                     '    R = G * _np.conj(F)\n'
                                     '    R /= _np.abs(R) + 1e-9\n'
                                     '    r = _np.fft.irfft2(R, s=(h, w))\n'
                                     '    r[0, 0] = -1.0                                 # no shift is the '
                                     'default, not a candidate\n'
                                     '    best = None\n'
                                     '    for i in _np.argpartition(r.ravel(), -5)[-5:]:\n'
                                     '        dy, dx = divmod(int(i), w)\n'
                                     '        dy, dx = (dy - h if dy > h // 2 else dy), (dx - w if dx > w // '
                                     '2 else dx)\n'
                                     '        if abs(dx) >= w // 3 or abs(dy) >= h // 3:\n'
                                     '            continue\n'
                                     '        ys, xs = slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), '
                                     'w + min(0, dx))\n'
                                     '        ys0, xs0 = slice(max(0, -dy), h + min(0, -dy)), slice(max(0, '
                                     '-dx), w + min(0, -dx))\n'
                                     '        c, m = cur[ys, xs], live[ys, xs]\n'
                                     '        cg = int(((_rgb_abs_max(c, prev[ys0, xs0]) > CTL_TOL) & '
                                     'm).sum())\n'
                                     '        cz = int(((_rgb_abs_max(c, prev[ys, xs]) > CTL_TOL) & '
                                     'm).sum())\n'
                                     '        if cg <= 0.5 * cz and cz - cg >= 0.03 * area and (best is None '
                                     'or cz - cg > best[0]):\n'
                                     '            best = (cz - cg, dx, dy, 1.0 - cg / max(1, cz))\n'
                                     '    if best is None:\n'
                                     '        return 0, 0, big\n'
                                     '    return best[1], best[2], best[3]'},
 (13, 'CtlTracker.update'): {'sha256': 'ad8cc13c3d7b4cb92c02ab4d3dde56252f22912f3e844ad52c3aa21ee1931a3d',
                             'source': 'def update(self, view, t, cmd=None, scene_change=False):\n'
                                       '    """view: ctl_view() of this observation; cmd: the command line '
                                       'whose inputs were held during the interval\n'
                                       '    that just ended (None when none or expired); scene_change: drop '
                                       'the tracks (the prior colour stays)."""\n'
                                       '    if view is None:\n'
                                       '        return\n'
                                       '    if self.view is not None and view.shape != self.view.shape:\n'
                                       '        self.reset()\n'
                                       '    static = self.static_mask()\n'
                                       '    self.prev, self.view, self.t = self.view, view, float(t)\n'
                                       '    if self.changed_t is None:\n'
                                       '        self.changed_t = _np.full(view.shape[:2], self.t, '
                                       '_np.float32)\n'
                                       '    elif self.prev is not None:\n'
                                       '        self.changed_t[_rgb_abs_max(view, self.prev) > CTL_TOL] = '
                                       'self.t\n'
                                       '    if scene_change:\n'
                                       '        self.tracks = []\n'
                                       '        self.ghist.clear()\n'
                                       '        self.follow = self.follow_known = False\n'
                                       '    self.last_cmd, self.last_scene = cmd, bool(scene_change)   # '
                                       '(for recordings)\n'
                                       '    u = ctl_keys_dir(cmd) or (0.0, 0.0)\n'
                                       '    self.moves += u != (0.0, 0.0)\n'
                                       '    h, w = view.shape[:2]\n'
                                       '    if self.prev is not None and not scene_change:\n'
                                       '        dx, dy, pk = ctl_scene_shift(self.prev, view, static)\n'
                                       '        self.shift = (dx * 1000.0 / w, dy * 1000.0 / h, pk)\n'
                                       '    else:\n'
                                       '        self.shift = (0.0, 0.0, 0.0)\n'
                                       '    gx, gy, pk = self.shift\n'
                                       '    if pk >= CTL_SHIFT_MIN:\n'
                                       '        self.ghist.append((u[0], u[1], -gx, -gy, self.u_prev[0], '
                                       'self.u_prev[1]))\n'
                                       '        if len(self.ghist) >= 10 and _key_events(self.ghist) >= '
                                       'CTL_ME_EV:\n'
                                       '            r, gain = self._fit(self.ghist)\n'
                                       '            # (hysteresis: once the camera is seen to follow, a few '
                                       'quiet observations do not undo it)\n'
                                       '            self.follow = (r >= 0.6 and gain >= 2.0) or (self.follow '
                                       'and r >= 0.35)\n'
                                       '            self.follow_known = True\n'
                                       '    self._match(self._objects(view), u)\n'
                                       '    self.u_prev = u'},
 (13, 'ctl_blobs'): {'sha256': '9c37bd1b5ff4757fadeca80310076008527d9895cd79902593731d6121a81556',
                     'source': 'def ctl_blobs(mask, limit=40, min_n=1, img=None, static=None):\n'
                               '    """Blobs of a boolean (h, w) mask, largest first (8-connected 4 px '
                               'cells, so fragments within a cell join);\n'
                               '    with img (h, w, 3) each blob also gets its mean colour; with static (h, '
                               'w) bool, blob.static = at least 90% of\n'
                               '    its pixels are static."""\n'
                               '    h, w = mask.shape\n'
                               '    C = CTL_CELL\n'
                               '    # Keep the old cell-grid ordering and set insertion order: equal-sized\n'
                               '    # component ties depend on those label IDs. Only pixel aggregation is '
                               'sparse.\n'
                               '    yb, xb = _np.nonzero(mask)\n'
                               '    if len(yb) == 0:\n'
                               '        return []\n'
                               '    cm = _np.zeros((-(-h // C), -(-w // C)), bool)\n'
                               '    cm[yb // C, xb // C] = True\n'
                               '    ys, xs = _np.nonzero(cm)\n'
                               '    if len(ys) == 0:\n'
                               '        return []\n'
                               '    on = set(zip(ys.tolist(), xs.tolist()))\n'
                               '    lab = _np.zeros(cm.shape, _np.int32)\n'
                               '    n = 0\n'
                               '    for cell in list(on):\n'
                               '        if cell not in on:\n'
                               '            continue\n'
                               '        n += 1\n'
                               '        on.discard(cell)\n'
                               '        stack = [cell]\n'
                               '        while stack:\n'
                               '            cy, cx = stack.pop()\n'
                               '            lab[cy, cx] = n\n'
                               '            for nb in ((cy - 1, cx - 1), (cy - 1, cx), (cy - 1, cx + 1), '
                               '(cy, cx - 1), (cy, cx + 1),\n'
                               '                       (cy + 1, cx - 1), (cy + 1, cx), (cy + 1, cx + 1)):\n'
                               '                if nb in on:\n'
                               '                    on.discard(nb)\n'
                               '                    stack.append(nb)\n'
                               '    lb = lab[yb // C, xb // C]\n'
                               '    cnt = _np.bincount(lb, minlength=n + 1)\n'
                               "    order = [int(i) for i in _np.argsort(-cnt[1:], kind='stable') + 1 if "
                               'cnt[i] >= min_n][:limit]\n'
                               '    if not order:\n'
                               '        return []\n'
                               '    sx = _np.bincount(lb, weights=xb, minlength=n + 1)\n'
                               '    sy = _np.bincount(lb, weights=yb, minlength=n + 1)\n'
                               '    x0 = _np.full(n + 1, w)\n'
                               '    y0 = _np.full(n + 1, h)\n'
                               '    x1 = _np.zeros(n + 1, int)\n'
                               '    y1 = _np.zeros(n + 1, int)\n'
                               '    _np.minimum.at(x0, lb, xb)\n'
                               '    _np.minimum.at(y0, lb, yb)\n'
                               '    _np.maximum.at(x1, lb, xb)\n'
                               '    _np.maximum.at(y1, lb, yb)\n'
                               '    if img is not None and img.shape[:2] == (h, w):\n'
                               '        px = img[yb, xb]\n'
                               '        col = [_np.bincount(lb, weights=px[:, j], minlength=n + 1) for j in '
                               'range(3)]\n'
                               '    else:\n'
                               '        col = None\n'
                               '    stc = (_np.bincount(lb, weights=static[yb, xb].astype(_np.float64), '
                               'minlength=n + 1)\n'
                               '           if static is not None and static.shape == (h, w) else None)\n'
                               '    gx, gy = 1000.0 / w, 1000.0 / h\n'
                               '    out = []\n'
                               '    for i in order:\n'
                               '        c = cnt[i]\n'
                               '        rgb = (int(col[0][i] / c), int(col[1][i] / c), int(col[2][i] / c)) '
                               'if col is not None else (0, 0, 0)\n'
                               '        out.append(Blob(int((sx[i] / c + 0.5) * gx), int((sy[i] / c + 0.5) * '
                               'gy),\n'
                               '                        max(1, int((x1[i] - x0[i] + 1) * gx)), max(1, '
                               'int((y1[i] - y0[i] + 1) * gy)), int(c),\n'
                               '                        int(x0[i] * gx), int(y0[i] * gy), int((x1[i] + 1) * '
                               'gx) - 1, int((y1[i] + 1) * gy) - 1,\n'
                               '                        *rgb, static=bool(stc is not None and stc[i] >= 0.9 '
                               '* c)))\n'
                               '    return out'},
 (13, 'CtlTracker._match'): {'sha256': 'c4b4cbb5cefe2f84c88e518624dc793833064009675c328b2f7983621c981288',
                             'source': 'def _match(self, objs, u):\n'
                                       '    t, cand = self.t, {}\n'
                                       '    gx, gy, pk = self.shift\n'
                                       '    known_shift = pk >= CTL_SHIFT_MIN\n'
                                       '    if len(objs):\n'
                                       '        # Vectorize only rejection. Surviving distances retain '
                                       'math.hypot,\n'
                                       '        # exact (distance, track index, object index) tie ordering '
                                       'and the\n'
                                       '        # original ambiguity/greedy assignment below.\n'
                                       '        xs = _np.asarray([b.x for b in objs], dtype=_np.float64)\n'
                                       '        ys = _np.asarray([b.y for b in objs], dtype=_np.float64)\n'
                                       '        sizes = _np.asarray([b.n for b in objs], dtype=_np.float64)\n'
                                       '        colours = _np.asarray([b.rgb for b in objs], '
                                       'dtype=_np.float64)\n'
                                       '        for i, tr in enumerate(self.tracks):\n'
                                       "            ratio = sizes / max(1, tr['n'])\n"
                                       '            eligible = ((ratio >= 0.5) & (ratio <= 2.0)\n'
                                       '                        & (_rgb_abs_max(colours, '
                                       "_np.asarray(tr['rgb'])) <= 48))\n"
                                       "            dx, dy = xs - tr['x'], ys - tr['y']\n"
                                       '            nearby = (_np.abs(dx) <= CTL_TRACK_R) & (_np.abs(dy) <= '
                                       'CTL_TRACK_R)\n'
                                       '            if known_shift:\n'
                                       '                nearby |= ((_np.abs(dx - gx) <= CTL_TRACK_R)\n'
                                       '                           & (_np.abs(dy - gy) <= CTL_TRACK_R))\n'
                                       '            for j0 in _np.flatnonzero(eligible & nearby):\n'
                                       '                j = int(j0)\n'
                                       '                b = objs[j]\n'
                                       '                # Retain scalar predicates too; NumPy rejection is '
                                       'not a\n'
                                       '                # replacement for the original acceptance '
                                       'calculation.\n'
                                       "                r = b.n / max(1, tr['n'])\n"
                                       "                if 0.5 <= r <= 2.0 and _near_rgb(b.rgb, tr['rgb']):\n"
                                       "                    d = _math.hypot(b.x - tr['x'], b.y - tr['y'])\n"
                                       '                    if known_shift:\n'
                                       "                        d = min(d, _math.hypot(b.x - tr['x'] - gx, "
                                       "b.y - tr['y'] - gy))\n"
                                       '                    if d <= CTL_TRACK_R:\n'
                                       '                        cand.setdefault(i, []).append((d, j))\n'
                                       '    pairs = []\n'
                                       '    for i, lst in cand.items():\n'
                                       '        lst.sort()\n'
                                       '        pairs.extend((d, i, j) for d, j in lst)\n'
                                       '    pairs.sort()\n'
                                       '    ti, oj = set(), set()\n'
                                       '    matched = []\n'
                                       '    for d, i, j in pairs:\n'
                                       '        if i in ti or j in oj:\n'
                                       '            continue\n'
                                       '        ti.add(i)\n'
                                       '        oj.add(j)\n'
                                       '        lst = cand[i]\n'
                                       '        # a look-alike nearly as close (textures, formations): the '
                                       'match may be wrong, so it is no evidence\n'
                                       '        amb = len(lst) > 1 and lst[1][0] < max(1.5 * lst[0][0], '
                                       'lst[0][0] + 15)\n'
                                       '        matched.append((self.tracks[i], objs[j], amb))\n'
                                       "    # this observation's raw moves: a move that objects far away "
                                       "made too is the world's (a scroll too faint\n"
                                       '    # to measure, e.g. a dark scene, or a formation), not one '
                                       "object's own\n"
                                       "    mv = [(b.x, b.y, b.x - tr['x'], b.y - tr['y'], max(b.w, b.h)) "
                                       'for tr, b, amb in matched if not b.static]\n'
                                       '    mv = _np.array(mv, _np.float32).reshape(-1, 5)\n'
                                       '    for tr, b, amb in matched:\n'
                                       '        if not amb and known_shift:\n'
                                       "            dx, dy = b.x - tr['x'], b.y - tr['y']\n"
                                       '            rx, ry = dx - gx, dy - gy          # its own move, the '
                                       "scene's taken out\n"
                                       '            shared = False\n'
                                       '            m = _math.hypot(dx, dy)\n'
                                       '            if m >= 4 and len(mv) > 2:\n'
                                       '                far = _np.hypot(mv[:, 0] - b.x, mv[:, 1] - b.y) > '
                                       '_np.maximum(120.0, 0.75 * (mv[:, 4] + max(b.w, b.h)))\n'
                                       '                same = _np.hypot(mv[:, 2] - dx, mv[:, 3] - dy) <= '
                                       'max(5.0, 0.25 * m)\n'
                                       '                shared = int((far & same).sum()) >= 2\n'
                                       "            tr['hist'].append((u[0], u[1], rx, ry, self.u_prev[0], "
                                       'self.u_prev[1], shared))\n'
                                       '            if u != (0.0, 0.0) and rx * u[0] + ry * u[1] >= 3:\n'
                                       "                tr['mt'] = t                   # last time it moved "
                                       'along the keys\n'
                                       '        tr.update(x=b.x, y=b.y, n=b.n, rgb=b.rgb, blob=b, seen=t)\n'
                                       '    pr = self.prior\n'
                                       '    for j, b in enumerate(objs):\n'
                                       '        if j in oj:\n'
                                       '            continue\n'
                                       '        known = pr is not None and _near_rgb(b.rgb, pr[0]) and 0.5 '
                                       '<= b.n / max(1, pr[1]) <= 2.0\n'
                                       "        self.tracks.append({'x': b.x, 'y': b.y, 'n': b.n, 'rgb': "
                                       "b.rgb, 'blob': b, 'seen': t, 'known': known,\n"
                                       "                            'hist': _collections.deque(maxlen=24), "
                                       "'mt': -1e9})\n"
                                       "    self.tracks = [tr for tr in self.tracks if t - tr['seen'] <= "
                                       '1.0][-150:]'},
 (13, '_small'): {'sha256': '12fc69475c2544d5dac40484a2e25d80c71ab084723c7524fc66efad1e8c4e43',
                  'source': 'def _small(img):\n'
                            '    """Reduced luminance summary; G4 changes resampling, not pixel '
                            'equivalence."""\n'
                            '    factor = max(1, min(img.size) // 54)\n'
                            '    # Pillow cannot reduce packed-bit/palette images; preserve their accepted\n'
                            '    # input modes through a luminance conversion before the same reduction.\n'
                            "    reduced = (img.convert('L') if img.mode in ('1', 'P') else "
                            'img).reduce(factor)\n'
                            "    return np.asarray(reduced.convert('L').resize((96, 54), Image.BILINEAR), "
                            'dtype=np.float32) / 255.0'},
 (13, 'QwenAgent._new_game'): {'sha256': 'a6332c1b87fa1f58e3bd302c6f28e3504dd8c544714092b80d715748493820d2',
                               'source': 'def _new_game(self):\n'
                                         '    if RTC_PREFETCH:\n'
                                         "        if hasattr(self, 'rtc_actor'):\n"
                                         '            self.rtc_actor.invalidate()\n'
                                         '        else:\n'
                                         '            self.rtc_actor = RTCActor()\n'
                                         '        _rtc_cancel_owned_coach(self)\n'
                                         '    self._rtc_program = self._rtc_obs = None\n'
                                         '    self._ctl_none_count = 0\n'
                                         '    self._ctl_generation = 0\n'
                                         '    self._ctl_trusted_score = None\n'
                                         '    self._ctl_progress_generation = self._ctl_none_progress_seen = '
                                         '0\n'
                                         "    print('coach thinking so far:', COACH_STATS)\n"
                                         '    self.steps = 0\n'
                                         "    self.notes = ''\n"
                                         '    self.big_before = None\n'
                                         '    self.convo = CoachConvo()\n'
                                         '    self.journal = []\n'
                                         '    self.plan_t = None\n'
                                         '    self.pending_plan = None\n'
                                         "    self.log = deque(maxlen=8)          # {'t', 'cmd', 'change', "
                                         "'active', 'key', 'ops', 'commit'}\n"
                                         '    self.frames = deque(maxlen=48)      # (elapsed, jpeg bytes)\n'
                                         '    self.prev_small = None\n'
                                         '    self._prev_obs_bytes = None\n'
                                         '    self.frozen = 0\n'
                                         '    self.scores = deque(maxlen=6)\n'
                                         '    self.pointer = None\n'
                                         '    self.use_sequence = True\n'
                                         '    self.seq_refusals = 0\n'
                                         '    self.last_tool = None\n'
                                         '    self.noop = {}                      # screen_key -> set of '
                                         'commands that changed nothing there\n'
                                         '    self.unstick_i = 0\n'
                                         "    self.last_action = 'none'\n"
                                         '    self.thought_s = 0.0\n'
                                         "    self.mode = ''\n"
                                         '    self.run_entry = None               # log entry whose program '
                                         'ran during the last interval\n'
                                         '    self.next_entry = None              # sent last step; it '
                                         'starts at the next observation\n'
                                         '    self.commit_until = -1.0\n'
                                         '    self.lat_est = 0.4                  # game seconds from a '
                                         "model step to its program's start\n"
                                         '    self.win_active = 0.0               # largest change since the '
                                         'last model step\n'
                                         '    self.union, self.full = None, False\n'
                                         '    self.box = self.fbox = None         # crop box in screen px / '
                                         'frame px, None = whole frame\n'
                                         '    self.view_box = None\n'
                                         "    self.ctl = None                     # the coach's running "
                                         'controller (Controller) or None\n'
                                         '    self.ctl_cur = self.ctl_prev = None # controller views of this '
                                         'and the previous observation\n'
                                         "    self.ctl_note = ''                  # why the last controller "
                                         'was rejected or dropped (told to the coach)\n'
                                         '    self.ctl_events = []                # start / stop / reject '
                                         'events (diagnostic logs)\n'
                                         '    self.ctl_track = CtlTracker()       # objects of the game '
                                         'area: the player (s.me()), static pixels\n'
                                         '    self.ctl_vnow = None'},
 (13, 'QwenAgent._step'): {'sha256': 'aa2fed6cc049c01d0f9e52846d2ae4a9b3aeacfe8cce412a7159847b2c6011cb',
                           'source': 'def _step(self, obs, tools):\n'
                                     "    el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)\n"
                                     "    info = getattr(obs, 'info', None) or {}\n"
                                     "    desc = str(info.get('description', ''))\n"
                                     '    if el < self.last_elapsed - 0.5 or (self.desc is not None and desc '
                                     '!= self.desc):\n'
                                     '        self._new_game()\n'
                                     '    self.desc = desc\n'
                                     '    self.last_elapsed = el\n'
                                     '    self._rtc_obs = obs\n'
                                     '    _ctl_observe_progress(self, obs)\n'
                                     '    if id(tools) != self._tools_id:\n'
                                     '        self.table, self._tools_id = ToolTable(tools), id(tools)\n'
                                     '\n'
                                     "    frame = Image.open(io.BytesIO(obs.image)).convert('RGB')\n"
                                     "    W = int(info.get('width') or frame.size[0])\n"
                                     "    H = int(info.get('height') or frame.size[1])\n"
                                     '\n'
                                     '    # screen change in the interval that just ended\n'
                                     '    small, delta, motion, active = _small_motion(self, obs, frame)\n'
                                     '    # A reply takes effect at the grid point of the NEXT observation, '
                                     'so the change seen now belongs to the\n'
                                     '    # program that was running before this point, not to the one sent '
                                     'last step (that one starts now).\n'
                                     '    if self.run_entry is not None and self.prev_small is not None:\n'
                                     '        e = self.run_entry\n'
                                     "        e['change'] = max(e['change'] or 0.0, delta)\n"
                                     "        e['active'] = max(e['active'], active)\n"
                                     '    ran = self.run_entry\n'
                                     '    if self.next_entry is not None:\n'
                                     '        self._finish(self.run_entry)\n'
                                     '        self.run_entry, self.next_entry = self.next_entry, None\n'
                                     '        self.lat_est = _clamp(0.7 * self.lat_est + 0.3 * (el - '
                                     "self.run_entry['t']), 0.2, 1.5)\n"
                                     "        self.commit_until = el + self.run_entry['commit']\n"
                                     '    self.win_active = max(self.win_active, active)\n'
                                     '    self.prev_small = small\n'
                                     '    skey = _screen_key(small)\n'
                                     '\n'
                                     "    refused = _refusal(getattr(obs, 'last_action', None))\n"
                                     "    if refused and self.last_tool == 'sequence':\n"
                                     '        self.seq_refusals += 1\n'
                                     '        if self.seq_refusals >= 3:\n'
                                     '            self.use_sequence = False      # harness keeps refusing '
                                     'programs: degrade to single tools\n'
                                     "    elif self.last_tool == 'sequence':\n"
                                     '        self.seq_refusals = 0\n'
                                     '\n'
                                     '    self._update_crop(frame, W, H)\n'
                                     '    if delta > BIG_CHANGE and self.frames and self.steps > 2:\n'
                                     '        self.big_before = (self.frames[-1][0], self.frames[-1][1], '
                                     'el)   # the screen just before a scene change\n'
                                     '    self.frames.append((el, obs.image))\n'
                                     '    # When there is neither a live controller nor advice to accept or '
                                     'start,\n'
                                     '    # this frame has no consumer for the controller representation.\n'
                                     '    tracking_needed = (not RTC_PREFETCH or (self.ctl is not None and '
                                     'self.ctl.on)\n'
                                     '                       or self.pending_plan is not None or '
                                     'BACKGROUND_COACH.available())\n'
                                     '    self.ctl_vnow = None\n'
                                     '    if tracking_needed:\n'
                                     '        try:\n'
                                     "            held = ran['cmd'] if ran is not None and el - ran['t'] < "
                                     '2.0 else None\n'
                                     '            self.ctl_vnow = ctl_view(frame, self.fbox)\n'
                                     '            self.ctl_track.update(self.ctl_vnow, el, held, '
                                     'scene_change=delta > BIG_CHANGE)\n'
                                     '        except Exception as e:\n'
                                     "            print('ctl tracker error:', repr(e)[:160])\n"
                                     '    else:\n'
                                     "        ACTOR_DEADLINE_STATS['tracker_skipped'] += 1\n"
                                     '    self.steps += 1\n'
                                     '    if hasattr(self, "_be_host"):\n'
                                     '        self._be_observe(obs, frame)\n'
                                     '        if self._be_host.pending is not None and '
                                     'is_open_tail_replaceable(self, obs):\n'
                                     "            self._be_host.finish('INSUFFICIENT_EVIDENCE', 'replaceable "
                                     "open tail; not a completed causal trial', False)\n"
                                     '\n'
                                     '    if RTC_PREFETCH:\n'
                                     '        self.rtc_actor.observe(_rtc_committed_obs(self, obs), '
                                     'self.box, changed=delta > BIG_CHANGE)\n'
                                     '        self.rtc_actor.poll(_rtc_committed_obs(self, obs), self.box) '
                                     'if self.rtc_actor.pending is not None and '
                                     "self.rtc_actor.pending['token'].cancelled.is_set() else None\n"
                                     '        if not MANAGER.ready() and committed_left_s(self, obs) > 0:\n'
                                     "            self.mode = 'commit'\n"
                                     "            return Action('skip'), 0.0\n"
                                     '\n'
                                     '    if not MANAGER.ready():   # model server still loading or '
                                     'restarting: cheap probes, no model\n'
                                     "        self.mode = 'no-model'\n"
                                     '        ops = parse_program(UNSTICK[self.unstick_i % len(UNSTICK)])\n'
                                     '        self.unstick_i += 1\n'
                                     '        return self._send(ops, W, H, el, None), 1.0\n'
                                     '\n'
                                     '    since = None if self.plan_t is None else el - self.plan_t\n'
                                     '    need_plan = (since is None or since >= (CTL_PLAN_EVERY_S if '
                                     'self.ctl is not None and self.ctl.on\n'
                                     "                                           else T('PLAN_EVERY_S'))\n"
                                     '                 or (self.frozen >= 3 and since >= '
                                     "T('PLAN_MIN_GAP_S'))\n"
                                     '                 or (delta > BIG_CHANGE and since >= '
                                     "T('PLAN_MIN_GAP_S'))\n"
                                     '                 or (self._looping() and since >= '
                                     "T('PLAN_MIN_GAP_S')))\n"
                                     '\n'
                                     '    if self.pending_plan is not None and self.pending_plan.done():\n'
                                     '        discard_advice = getattr(self.pending_plan, '
                                     "'_gga_discard_after_handoff', False)\n"
                                     '        try:\n'
                                     '            advice = self.pending_plan.result()\n'
                                     '        except Exception as e:\n'
                                     "            print('coach error:', repr(e)[:200])\n"
                                     "            advice = ''\n"
                                     '        self.pending_plan = None\n'
                                     '        if advice and not discard_advice and self.plan_t is not None '
                                     'and el - self.plan_t <= COACH_STALE_S:\n'
                                     '            self._read_advice(advice, self.plan_t)\n'
                                     '    if (need_plan and self.pending_plan is None and '
                                     'BACKGROUND_COACH.available()\n'
                                     "            and not getattr(getattr(self, '_be_host', None), "
                                     "'handoff', '')):\n"
                                     '        self.pending_plan = _ctl_start_coach(self, '
                                     'self._plan_request(info, el, refused), obs, el)\n'
                                     '        self.plan_t = el\n'
                                     '\n'
                                     '    if RTC_PREFETCH and committed_left_s(self, obs) > 0:\n'
                                     '        prefix = rtc_program(_rtc_committed_obs(self, obs))\n'
                                     '        controller_healthy = self.ctl is not None and self.ctl.on and '
                                     'self.ctl.errors < CTL_MAX_ERR\n'
                                     '        if (prefix is not None and not controller_healthy and not '
                                     'refused\n'
                                     '                and 0 < committed_left_s(self, obs) <= RTC_LEAD_S and '
                                     'self.rtc_actor.pending is None):\n'
                                     '            self.rtc_actor.submit(rtc_request(self, frame, info, el, '
                                     'refused, skey, prefix, obs.frame),\n'
                                     '                                  self.box, obs.frame, prefix)\n'
                                     "        self.mode = 'commit'\n"
                                     "        ACTOR_DEADLINE_STATS['protected'] += 1\n"
                                     "        return Action('skip'), 0.0\n"
                                     '\n'
                                     '    if hasattr(self, "_be_host"):\n'
                                     '        if committed_left_s(self, obs) > 0 or self._be_host.pending is '
                                     'not None:\n'
                                     '            return Action("skip"), 0.0\n'
                                     '        if self._be_host.handoff:\n'
                                     '            return self._be_release(W,H,el,skey)\n'
                                     '\n'
                                     "    # The coach's controller plays every grid point between model "
                                     'replies (variant C).\n'
                                     '    if self.ctl is not None and self.ctl.on:\n'
                                     '        res = self._ctl_step(frame, el, delta, refused, W, H, skey)\n'
                                     '        if res is not None:\n'
                                     "            if RTC_PREFETCH and res[0].tool != 'skip':\n"
                                     '                self.rtc_actor.invalidate()\n'
                                     '            return res\n'
                                     '\n'
                                     '    # Let the timed part of the running program finish: a reply now '
                                     'would cut it (the model plans\n'
                                     '    # "move, then jump"; without this only the first ~0.4 s of every '
                                     'program ever ran).\n'
                                     '    if (not RTC_PREFETCH and self.run_entry is not None and el + '
                                     'self.lat_est < self.commit_until - 0.05\n'
                                     '            and delta <= BIG_CHANGE and not refused):\n'
                                     "        self.mode = 'commit'\n"
                                     "        return Action('skip'), 0.0\n"
                                     '\n'
                                     '    self.frozen = self.frozen + 1 if self.win_active < FROZEN_EPS else '
                                     '0\n'
                                     '    self.win_active = 0.0\n'
                                     '\n'
                                     '    if (self.frozen >= UNSTICK_AFTER and self.frozen % 2 == 0\n'
                                     '            and (coach_reads_menu(self.notes) or (self.frozen >= 60 '
                                     'and self.frozen % 8 == 0))):\n'
                                     "        self.mode = 'unstick'\n"
                                     '        text = UNSTICK[self.unstick_i % len(UNSTICK)]\n'
                                     '        self.unstick_i += 1\n'
                                     '    else:\n'
                                     "        self.mode = 'act'\n"
                                     '        if RTC_PREFETCH:\n'
                                     '            text = self.rtc_actor.poll(_rtc_committed_obs(self, obs), '
                                     'self.box)\n'
                                     '            if text is None:\n'
                                     '                if self.rtc_actor.pending is None:\n'
                                     '                    self.rtc_actor.submit(rtc_request(self, frame, '
                                     'info, el, refused, skey, None, obs.frame),\n'
                                     '                                          self.box, obs.frame)\n'
                                     "                self.mode = 'rtc-pending'\n"
                                     "                return Action('skip'), 0.0\n"
                                     '        else:\n'
                                     '            img = self._view(frame)\n'
                                     '            try:\n'
                                     '                text = MANAGER.generate(SYSTEM_ACT, [img], '
                                     "self._act_prompt(info, el, refused, skey), '',\n"
                                     "                                        T('ACT_MAX_TOKENS'), 'line')\n"
                                     '            except Exception as e:\n'
                                     "                print('actor error:', repr(e)[:160])\n"
                                     "                text = ''\n"
                                     '\n'
                                     '    ops = parse_program(text)\n'
                                     "    if self.mode == 'act' and not ops and self.frozen < 3:\n"
                                     '        good = self._last_good()\n'
                                     '        if good:\n'
                                     "            ops, self.mode = good, 'repeat'   # no dead turn: keep "
                                     'playing what last moved the screen\n'
                                     '    action = self._send(ops, W, H, el, skey)\n'
                                     '    # Submit only after compiling the accepted Actor reply. Doing it '
                                     'before\n'
                                     '    # _send would invalidate this request as soon as the tap is '
                                     'issued.\n'
                                     "    if (RTC_PREFETCH and self.mode == 'act' and not refused and "
                                     'obs.frame is not None\n'
                                     '            and delta <= BIG_CHANGE and self.rtc_actor.pending is '
                                     'None\n'
                                     '            and (self.ctl is None or not self.ctl.on)\n'
                                     "            and action.tool == 'press_key' and "
                                     "self.next_entry['commit'] == 0\n"
                                     "            and len(ops) == 1 and ops[0]['op'] == 'tap'):\n"
                                     '        request = rtc_request(self, frame, info, el, refused, skey, '
                                     'None, obs.frame,\n'
                                     "                              tap=self.next_entry['cmd'])\n"
                                     '        if self.rtc_actor.submit(request, self.box, obs.frame):\n'
                                     "            ACTOR_DEADLINE_STATS['tap_prefetched'] += 1\n"
                                     "    return action, T('ACT_SECONDS')"},
 (13, 'be_frame_hashes'): {'sha256': 'fcbab78ae6404d64a7152f466f9204477d6f34558cb08795e9eb888d106525d5',
                           'source': 'def be_frame_hashes(obs):\n'
                                     '    """Dense SDK frame evidence; contradictory images for one frame '
                                     'stay missing.\n'
                                     '\n'
                                     '    Cache immutable byte objects by identity with a strong reference. '
                                     'Mutable\n'
                                     '    buffers are hashed on each use so in-place changes cannot borrow a '
                                     'digest.\n'
                                     '    """\n'
                                     "    fps = int(obs.info.get('fps',20)); end = int(obs.frame)\n"
                                     '    if fps <= 0: return {}\n'
                                     '    hashes, conflicts = {}, set()\n'
                                     '    previous_raw = previous_digest = None\n'
                                     "    samples = [*getattr(obs,'history',()), *getattr(obs,'frames',()), "
                                     '(end/fps,obs.image)]\n'
                                     '    for timestamp, raw in samples:\n'
                                     '        frame = round(timestamp*fps)\n'
                                     '        if not end-120 <= frame <= end or frame in conflicts: '
                                     'continue\n'
                                     '        immutable = isinstance(raw, bytes)\n'
                                     '        entry = _be_frame_hash_cache.get(id(raw)) if immutable else '
                                     'None\n'
                                     '        if entry is not None and entry[0] is raw:\n'
                                     '            digest = entry[1]\n'
                                     '            _be_frame_hash_cache.move_to_end(id(raw))\n'
                                     '        else:\n'
                                     '            if immutable and previous_raw is not None and raw == '
                                     'previous_raw:\n'
                                     '                digest = previous_digest\n'
                                     '            else:\n'
                                     '                digest = _BEHashlib.sha256(raw).hexdigest()\n'
                                     '            if immutable:\n'
                                     '                _be_frame_hash_cache[id(raw)] = (raw, digest)\n'
                                     '                _be_frame_hash_cache.move_to_end(id(raw))\n'
                                     '                while len(_be_frame_hash_cache) > 128:\n'
                                     '                    _be_frame_hash_cache.popitem(last=False)\n'
                                     '        previous_raw, previous_digest = (raw, digest) if immutable '
                                     'else (None, None)\n'
                                     '        if frame in hashes and hashes[frame] != digest:\n'
                                     '            conflicts.add(frame); hashes[frame] = None\n'
                                     '        else:\n'
                                     '            hashes[frame] = digest\n'
                                     '    return hashes'},
 (13, '_be_new_game'): {'sha256': '52e98501d083887d243c8b0c43439390efc28031838467c1b3bee609daaacb6e',
                        'source': 'def _be_new_game(self):\n'
                                  "    epoch = getattr(getattr(self, '_be_host', None), 'epoch', -1)+1\n"
                                  '    _be_old_new_game(self)\n'
                                  '    be_production_ui_cache_clear()\n'
                                  '    be_frame_hash_cache_clear()\n'
                                  '    self._be_host = EvidenceLedger(epoch)\n'
                                  '    self._be_obs = None'},
 (13, 'EvidenceLedger.invalidate'): {'sha256': '38af62fdbd54ccf0046a221a62a0d84a66f0c818a3510ff134027d6bc15dac1c',
                                     'source': 'def invalidate(self, reason, *, bump=True, '
                                               'preserve_scene=False):\n'
                                               '    if self.pending:\n'
                                               '        self.finish("INSUFFICIENT_EVIDENCE", reason, False)\n'
                                               '    self.idle.clear()\n'
                                               '    self.previous = None\n'
                                               '    self._calibration = None\n'
                                               '    self._missing_trial = None\n'
                                               '    if not preserve_scene:\n'
                                               '        be_frame_hash_cache_clear()\n'
                                               '        if bump:\n'
                                               '            self.epoch += 1\n'
                                               '        self.baselines.clear()\n'
                                               '        self.bad.clear(); self.cooling.clear(); self.dirs = '
                                               '()\n'
                                               '        self._hashes.clear(); self._hash_conflicts.clear()\n'
                                               '        self.no_effect_streak = 0\n'
                                               '        self._last_calibration = -1000000000\n'
                                               '        if "_r4_reset_host" in globals():\n'
                                               '            _r4_reset_host(self)\n'
                                               '    if self.macro:\n'
                                               '        self.handoff = "macro interrupted: " + reason\n'
                                               '        self.macro = None'},
 (13, '_be_observe'): {'sha256': 'fa100a70a92cf0d903c8491a0de4adc5fb5764c4fc4a977609757fe01d9f7538',
                       'source': 'def _be_observe(self, obs, frame):\n'
                                 '    self._be_obs = obs\n'
                                 '    h = self._be_host\n'
                                 '    self.ctl_track._be_host = h\n'
                                 '    if self.ctl_vnow is not None:\n'
                                 '        # Center-index nearest sampling reuses the exact cropped tracker '
                                 'view.\n'
                                 '        # This is intentionally not the previous PIL bilinear '
                                 'representation.\n'
                                 '        view = self.ctl_vnow\n'
                                 '        vh, vw = view.shape[:2]\n'
                                 '        yi = ((2 * _BENP.arange(80) + 1) * vh) // 160\n'
                                 '        xi = ((2 * _BENP.arange(112) + 1) * vw) // 224\n'
                                 '        pixels = view[yi[:, None], xi[None, :]].astype(_BENP.int16, '
                                 'copy=False)\n'
                                 '    else:\n'
                                 '        cur = frame.crop(self.fbox) if self.fbox else frame\n'
                                 '        reduced = cur.reduce(max(1,min(cur.size)//80))\n'
                                 '        pixels = _BENP.asarray(reduced.resize((112, 80), '
                                 'Image.Resampling.BILINEAR), dtype=_BENP.int16)\n'
                                 '    tracker = self.ctl_track\n'
                                 '    t = tracker.me_track()\n'
                                 "    player = (t['blob'].x, t['blob'].y, id(t)) if t and t['seen'] == "
                                 'tracker.t else None\n'
                                 "    prior_seq = h.result['seq'] if h.result else None\n"
                                 '    hashes = be_frame_hashes(obs)\n'
                                 '    h.observe(obs, pixels, tuple(self.fbox or (0,0,*frame.size)), player, '
                                 'tracker.shift,\n'
                                 '              _be_after_view(self, obs, frame, hashes), hashes)\n'
                                 "    if h.result and h.result['seq'] != prior_seq:\n"
                                 "        self.ctl_events.append('evidence ' + json.dumps(h.result, "
                                 "separators=(',',':')))"},
 (19, 'Agent.step'): {'sha256': '92f233112f74bce3124626b3e76eb1bb6c990be144c9282658e98c966aec1f44',
                      'source': 'def step(self, obs, tools):\n'
                                '    began = time.time()\n'
                                '    receipt = obs.last_action or {}\n'
                                "    restarted = any(drop.get('code') in {'reload', 'relaunch'}\n"
                                "                    for drop in (receipt.get('dropped') or ()))\n"
                                '    if restarted or obs.elapsed_s < self.last_elapsed:\n'
                                '        self._new_game(obs.info)\n'
                                '        if restarted:\n'
                                '            self.opening_started_at = obs.elapsed_s\n'
                                '        self.gemma.last_elapsed = obs.elapsed_s\n'
                                "        self.gemma.desc = str(obs.info.get('description', ''))\n"
                                '    self.last_elapsed = obs.elapsed_s\n'
                                '    menu_obs = (replace(obs, elapsed_s=obs.elapsed_s - '
                                'self.opening_started_at)\n'
                                '                if self.opening_started_at else obs)\n'
                                '    self.steps += 1\n'
                                '    scene = None\n'
                                '    if self._needs_menu_scene(menu_obs):\n'
                                '        scene = Scene(obs.image)\n'
                                '        self.static_steps = self.static_steps + 1 if (self.last_scene is '
                                'not None and\n'
                                '                                                      '
                                'scene.distance(self.last_scene) < STATIC_DISTANCE) else 0\n'
                                '        self.last_scene = scene\n'
                                '        self._menu_state(menu_obs, scene)\n'
                                '    else:\n'
                                '        self.on_menu = False\n'
                                "    ctl = getattr(self.gemma, 'ctl', None)\n"
                                '    if (self.on_menu and not (RTC_PREFETCH and committed_left_s(self.gemma, '
                                'obs) > 0)\n'
                                '            and not (hasattr(self.gemma, "_be_host") and\n'
                                '            (committed_left_s(self.gemma, obs) > 0 or '
                                'self.gemma._be_host.pending is not None))\n'
                                '            and not (ctl is not None and ctl.on)   # no menu probes while a '
                                'controller plays\n'
                                '            and (menu_obs.elapsed_s <= PROBE_OPEN_S or '
                                "coach_reads_menu(getattr(self.gemma, 'notes', '')))):\n"
                                '        option = self._start_candidate(menu_obs)\n'
                                '        if option is not None:\n'
                                '            if hasattr(self.gemma, "_be_host"):\n'
                                '                self.gemma._be_host.invalidate("external StartStep input")\n'
                                '            if RTC_PREFETCH:\n'
                                '                self.gemma.rtc_actor.invalidate()\n'
                                '            self.previous = option.label\n'
                                '            self.step_s = time.time() - began\n'
                                "            return self.inputs.play(option, obs.info['width'], "
                                "obs.info['height'], scene, self.world)\n"
                                '        if menu_obs.elapsed_s - self.menu_since < START_PATIENCE_S:\n'
                                '            self.step_s = time.time() - began\n'
                                "            return Action('skip')            # between two candidates: let "
                                'the last one take effect\n'
                                '    action = self.gemma.step(obs, tools)\n'
                                '    self.previous = self.gemma.last_action\n'
                                '    self.step_s = time.time() - began\n'
                                '    return action'}}

HELPERS = '\n\ndef _rgb_abs_max(a, b):\n    """Exact three-channel abs-difference maximum, including input dtype rules."""\n    a, b = _np.asarray(a), _np.asarray(b)\n    result = _np.abs(a[..., 0] - b[..., 0])\n    if _np.ndim(result) == 0:\n        return _np.maximum(_np.maximum(result, _np.abs(a[..., 1] - b[..., 1])), _np.abs(a[..., 2] - b[..., 2]))\n    _np.maximum(result, _np.abs(a[..., 1] - b[..., 1]), out=result)\n    _np.maximum(result, _np.abs(a[..., 2] - b[..., 2]), out=result)\n    return result\n\n\ndef _small_jpeg(raw):\n    """Use decoder draft for a motion-only summary; approximate resampling."""\n    with Image.open(io.BytesIO(raw)) as image:\n        image.draft(\'L\', (192, 108))\n        return _small(image)\n\n\ndef _small_motion(agent, obs, frame):\n    """Return summaries while preserving the caller\'s previous-small ordering.\n\n    _prev_obs_bytes is updated after both endpoints have been selected. The\n    caller updates prev_small only after attributing the just-finished interval.\n    """\n    previous = agent.prev_small\n    small = _small(frame)\n    delta = 1.0 if previous is None else float(np.abs(small - previous).mean())\n    motion = 0.0\n    recent = list(getattr(obs, \'frames\', None) or [])\n    if len(recent) >= 2:\n        a, b = _jpeg_of(recent[0]), _jpeg_of(recent[-1])\n        if a and b:\n            latest = small if b == obs.image else _small_jpeg(b)\n            first = (previous if previous is not None and a == getattr(agent, \'_prev_obs_bytes\', None)\n                     else _small_jpeg(a))\n            motion = float(np.abs(latest - first).mean())\n    active = max(delta, motion) if previous is not None else 1.0\n    agent._prev_obs_bytes = obs.image\n    return small, delta, motion, active\n\n\n_be_frame_hash_cache = _collections.OrderedDict()\n\n\ndef be_frame_hash_cache_clear():\n    _be_frame_hash_cache.clear()\n'

MENU_HELPER = '    def _needs_menu_scene(self, menu_obs):\n        """Always learn an opening; after that only menus can consume Scene."""\n        ctl = getattr(self.gemma, \'ctl\', None)\n        return (self.opening is None or\n                ((menu_obs.elapsed_s <= PROBE_OPEN_S or coach_reads_menu(getattr(self.gemma, \'notes\', \'\')))\n                 and not (ctl is not None and ctl.on)))\n\n'

def apply(nb):
    for cell in (13, 19):
        source = ''.join(nb['cells'][cell]['source'])
        lines = source.splitlines(keepends=True)
        edits = []
        for (which, path), spec in REPLACEMENTS.items():
            if which != cell:
                continue
            body = ast.parse(source).body
            for part in path.split('.'):
                hits = [n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part]
                if len(hits) != 1:
                    raise ValueError('G4 missing source anchor: ' + path)
                node = hits[0]
                body = node.body
            original = ast.get_source_segment(source, node)
            actual = hashlib.sha256(original.encode()).hexdigest()
            if actual != spec['sha256']:
                raise ValueError('G4 changed source anchor: ' + path + ' ' + actual)
            indent = ' ' * node.col_offset
            replacement = textwrap.indent(textwrap.dedent(spec['source']).strip(), indent) + '\n'
            edits.append((node.lineno-1, node.end_lineno, replacement))
        for first, last, replacement in sorted(edits, reverse=True):
            lines[first:last] = [replacement]
        source = ''.join(lines)
        if cell == 13:
            source += '\n' + HELPERS + '\n'
        else:
            needle = '    def step(self, obs, tools):'
            if source.count(needle) != 1:
                raise ValueError('G4 Agent.step helper insertion anchor mismatch')
            source = source.replace(needle, MENU_HELPER + needle, 1)
        compile(source, f'G4:cell{cell}', 'exec')
        nb['cells'][cell]['source'] = source.splitlines(keepends=True)
    return nb
