"""R21 observable-state certificates, bounded pair sweeps and external ownership.

Applied after r21_hotpath, before the final flat integration. No runtime overlays.
"""
from __future__ import annotations

import ast
import textwrap


def _replace_function(code, name, replacement, owner=None):
    tree = ast.parse(code)
    nodes = tree.body if owner is None else next(n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    node = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    lines = code.splitlines(keepends=True)
    value = textwrap.dedent(replacement).strip() + "\n"
    if owner:
        value = textwrap.indent(value, "    ")
    lines[node.lineno - 1:node.end_lineno] = [value]
    return "".join(lines)


SPATIAL_METHODS = '''
    def _spatial_observe(self, obs, pixels, crop, frame_hashes):
        """Retain bounded raw evidence; decode history only when a clock proof needs it.

        The current pixels come from the one shared current-frame decode. Raw
        hashes certify frame identity, never spatial constancy by themselves.
        """
        now = int(obs.frame)
        lower = now - 30 * self.grid
        hashes = frame_hashes or {}
        raw_now = getattr(obs, 'image', None)
        digest = hashes.get(now)
        if digest and isinstance(raw_now, (bytes, bytearray)):
            raw_now = bytes(raw_now)
            cached = self._spatial_cache.get(digest)
            if cached is None or cached[0] != raw_now:
                owned = pixels.copy()
                owned.setflags(write=False)
                self._spatial_cache[digest] = (raw_now, owned)
            self._spatial_cache.move_to_end(digest)
        samples = [*(getattr(obs, 'history', ()) or ()), *(getattr(obs, 'frames', ()) or ())]
        fps = int(obs.info.get('fps', 20))
        if raw_now is not None and fps > 0:
            samples.append((now / fps, raw_now))
        for item in samples:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                continue
            timestamp, raw = item
            if not isinstance(raw, (bytes, bytearray)):
                continue
            frame = round(float(timestamp) * fps)
            dig = hashes.get(frame)
            if lower <= frame <= now and dig and frame not in self._hash_conflicts:
                self._spatial_raw[frame] = (dig, bytes(raw))
        self._spatial_raw = {f: value for f, value in self._spatial_raw.items()
                             if lower <= f <= now and f not in self._hash_conflicts}
        # This bound is in addition to the 121-frame horizon. Under pressure a
        # missing spatial witness yields UNKNOWN; it never weakens a proof.
        raw_bytes = sum(len(value[1]) for value in self._spatial_raw.values())
        for frame in sorted(self._spatial_raw):
            if raw_bytes <= 24 * 1024 * 1024:
                break
            raw_bytes -= len(self._spatial_raw.pop(frame)[1])
        while len(self._spatial_cache) > 16:
            self._spatial_cache.popitem(last=False)

    def _spatial_window(self, first, last, *, limit=None):
        """Exact RGB support over every frame, or None if any proof is missing."""
        hashes = [self._hashes.get(f) for f in range(first, last + 1)]
        if not hashes or not all(hashes):
            return None
        images = []
        seen = {}
        for frame, digest in zip(range(first, last + 1), hashes):
            raw_entry = self._spatial_raw.get(frame)
            if raw_entry is None or raw_entry[0] != digest:
                return None
            raw = raw_entry[1]
            if digest in seen:
                if seen[digest] != raw:
                    return None
                continue
            seen[digest] = raw
            cached = self._spatial_cache.get(digest)
            if cached is not None and cached[0] == raw:
                pixels = cached[1]
                self._spatial_cache.move_to_end(digest)
            elif raw_entry is not None and raw_entry[0] == digest:
                try:
                    pixels = _evidence_pixels(_decode_rgb(raw_entry[1]), self.crop)
                except Exception:
                    return None
                self.spatial_history_decodes += 1
                pixels.setflags(write=False)
                self._spatial_cache[digest] = (raw_entry[1], pixels)
                while len(self._spatial_cache) > 16:
                    self._spatial_cache.popitem(last=False)
            else:
                return None
            images.append(pixels)
        reference = images[0]
        support = _BENP.zeros(reference.shape[:2], dtype=bool)
        for pixels in images[1:]:
            if pixels.shape != reference.shape:
                return None
            support |= _BENP.any(pixels != reference, axis=2)
            if limit is not None and int(support.sum()) > limit:
                return None
        return reference, support

    def _background_certificate(self, p, pixels, player, records):
        """Two disjoint dense neutral windows with identical small spatial support.

        This certifies observable locality, conditional on the documented
        exogeneity model. It cannot identify arbitrary hidden causal mechanisms.
        """
        area = pixels.shape[0] * pixels.shape[1]
        limit = int(.02 * area)
        roi = _be_action_roi(p, player, pixels.shape[:2])
        if roi is None:
            return None
        certified = []
        for record in records:
            if record[6]:
                continue
            if int(_BENP.any(record[2] != record[3], axis=2).sum()) > limit:
                continue
            window = self._spatial_window(record[0], record[1], limit=limit)
            if window is None:
                continue
            reference, support = window
            count = int(support.sum())
            if not 0 < count <= limit or (support & roi).any():
                continue
            if not _BENP.array_equal(reference[~support], p['before'][~support]):
                continue
            for previous, previous_support in certified:
                if (previous[1] < record[0] or record[1] < previous[0]) and _BENP.array_equal(previous_support, support):
                    action_window = self._spatial_window(p['start'], self.frame)
                    if action_window is None:
                        return None
                    _, action_support = action_window
                    return support, action_support, (previous[:2], record[:2])
            certified.append((record, support))
        return None
'''


CLASSIFY = '''
def _classify(self, p, pixels, player, duration):
    self.dirs = ()
    changed = self.mask(p['before'], pixels)
    visual = int(changed.sum())
    covered, static_window = self._window(p['start'], self.frame)
    if not covered:
        return self.finish('INSUFFICIENT_EVIDENCE', 'missing continuous 20FPS window frames', True, visual)
    if not p.get('representation_complete', True):
        return self.finish('INSUFFICIENT_EVIDENCE', 'compiled action only partially represents requested command', True, visual)
    if p.get('neutral'):
        self.baselines.append((p['start'], self.frame, p['before'], pixels.copy(), self.epoch, self.crop, static_window))
        return self.finish('INSUFFICIENT_EVIDENCE', 'neutral calibration, not a tested action', True, visual)
    records = [b for b in self.baselines if b[4:6] == (self.epoch, self.crop)
               and self.frame - b[1] <= 30 * self.grid and b[1] < p['start']
               and b[1] - b[0] == duration and (not b[6] or self.same(b[2], p['before']))]
    if len(p['ops']) != 1:
        return self.finish('INSUFFICIENT_EVIDENCE', 'missing independent background or mixed actions', True, visual)
    dynamic = any(not b[6] for b in records)
    certificate = self._background_certificate(p, pixels, player, records) if dynamic else None
    if dynamic and certificate is None:
        return self.finish('INSUFFICIENT_EVIDENCE', 'dynamic baseline lacks a complete isolated spatial certificate', True, visual)
    if certificate is not None:
        background, action_support, windows = certificate
        p['spatial_certificate'] = dict(neutral_windows=windows, mask_pixels=int(background.sum()),
            max_share=.02, roi_disjoint=True, dense_action_frames=True,
            scope='observable RGB state outside a recurring exogenous local mask')
        observable_static = not (action_support & ~background).any()
    else:
        candidates = [b for b in records if b[6]]
        pair = next(((a, b) for a in candidates for b in candidates if a[1] < b[0]), None)
        if pair is None:
            return self.finish('INSUFFICIENT_EVIDENCE', 'missing independent background or mixed actions', True, visual)
        background = self.mask(pair[0][2], pair[0][3]) | self.mask(pair[1][2], pair[1][3])
        if background.any():
            return self.finish('INSUFFICIENT_EVIDENCE', 'dynamic baseline cannot mask an action', True, visual, int((changed & ~background).sum()))
        observable_static = static_window
    net_mask = changed & ~background
    net = int(net_mask.sum())
    op = p['ops'][0]
    before_player = p['player']
    key = op.get('key') if op['op'] == 'tap' else None
    if key in self.DIRECTIONS and player and before_player and player[2] == before_player[2]:
        dx = player[0] - before_player[0] - p['shift'][0]
        dy = player[1] - before_player[1] - p['shift'][1]
        ux, uy = ((0, -1), (1, 0), (0, 1), (-1, 0))[self.DIRECTIONS.index(key)]
        height, width = changed.shape
        px0, py0 = before_player[0] * width / 1000, before_player[1] * height / 1000
        px1, py1 = player[0] * width / 1000, player[1] * height / 1000
        x0, x1 = max(0, int(min(px0, px1)) - 2), min(width, int(max(px0, px1)) + 3)
        y0, y1 = max(0, int(min(py0, py1)) - 2), min(height, int(max(py0, py1)) + 3)
        local_witness = bool(net_mask[y0:y1, x0:x1].any())
        if dx * ux + dy * uy >= 6 and abs(dx * uy - dy * ux) <= 3 and net and local_witness:
            self.dirs = (key,)
            return self.finish('EFFECT', 'aligned tracked-object displacement above neutral baseline', True, visual, net)
    if op['op'] in ('click', 'clicks', 'drag'):
        points = [op['xy']] + ([op['xy2']] if op['op'] == 'drag' else [])
        local_mask = _be_pointer_local_mask(changed.shape, points)
        local_area = int(local_mask.sum())
        local_net = int((net_mask & local_mask).sum())
        total_area = changed.shape[0] * changed.shape[1]
        if local_net >= max(8, int(.03 * local_area)) or net >= max(45, int(.015 * total_area)):
            reason = ('calibrated pointer transition outside certified neutral background' if certificate is not None
                      else 'calibrated click/drag visual transition above two static neutral windows')
            return self.finish('EFFECT', reason, True, visual, net)
    if net == 0 and observable_static:
        reason = ('complete observable window unchanged outside certified neutral background' if certificate is not None
                  else 'complete raw-frame window unchanged after two static neutral windows')
        return self.finish('NO_EFFECT', reason, True, visual, net)
    return self.finish('INSUFFICIENT_EVIDENCE', 'visual change without attributable state witness', True, visual, net)
'''


HELPERS = '''
def _be_action_roi(pending, player, shape):
    """Conservative local footprint; the complete swept drag corridor is included."""
    if len(pending['ops']) != 1:
        return None
    op = pending['ops'][0]
    if op['op'] in ('click', 'clicks'):
        return _be_pointer_local_mask(shape, [op['xy']])
    if op['op'] == 'drag':
        points = [op['xy'], op['xy2']]
    elif op['op'] == 'tap' and op.get('key') in EvidenceLedger.DIRECTIONS:
        before = pending.get('player')
        if not before or not player or before[2] != player[2] or any(pending['shift']):
            return None
        points = [before[:2], player[:2]]
    else:
        return None
    height, width = shape
    rx, ry = int(_BENP.ceil(.14 * width)), int(_BENP.ceil(.14 * height))
    xs = [round(x * (width - 1) / 999) for x, _ in points]
    ys = [round(y * (height - 1) / 999) for _, y in points]
    mask = _BENP.zeros(shape, dtype=bool)
    mask[max(0, min(ys) - ry):min(height, max(ys) + ry + 1),
         max(0, min(xs) - rx):min(width, max(xs) + rx + 1)] = True
    return mask


def _r4_pair_identity(st, pair, crop):
    """Anchor to the first sweep geometry, including a two-source-pixel tolerance.

    Anchors never drift with the observations. A monotone first-sweep budget also
    bounds adversarial accumulated drift and changing candidate sets.
    """
    width, height = (crop[2] - crop[0], crop[3] - crop[1]) if crop else (1000, 1000)
    rx, ry = max(2, 2 * 999 / max(1, width)), max(2, 2 * 999 / max(1, height))
    anchors = st.setdefault('point_anchors', [])
    result = []
    for point in pair:
        matches = [(abs(point[0] - anchor[0]) / rx + abs(point[1] - anchor[1]) / ry, index)
                   for index, anchor in enumerate(anchors)
                   if abs(point[0] - anchor[0]) <= rx and abs(point[1] - anchor[1]) <= ry]
        if matches:
            result.append(min(matches)[1])
        elif len(anchors) < 2 * _R4_MAX_UI:
            result.append(len(anchors))
            anchors.append(point)
        else:
            result.append(('unmatched', tuple(point)))
    return tuple(result)


def _r21_external_start(agent, obs, action):
    """One ownership boundary for StartStep actions outside QwenAgent._send."""
    host = getattr(agent, '_be_host', None)
    if host is not None:
        host.invalidate('external StartStep input')
        agent._be_obs = None
    if RTC_PREFETCH:
        agent.rtc_actor.invalidate()
    if RTC_PREFETCH or RTC_OPEN_HOLD_FIX or host is not None:
        agent._rtc_program = None
        agent._rtc_obs = obs
        agent.run_entry = agent.next_entry = None
        agent.commit_until = -1.0
        agent.last_tool = action.tool
        payload = _rtc_action_payload(action)
        final = (payload.get('steps') or [payload])[-1]
        if final.get('x') is not None and final.get('y') is not None:
            agent.pointer = (final['x'], final['y'])
'''


def apply(nb):
    s = ''.join(nb['cells'][13]['source']).replace('\r\n', '\n')
    s = s.replace('        self.decision_gaps = 0\n',
                  '        self.decision_gaps = 0\n'
                  '        self._spatial_raw = {}\n'
                  '        self._spatial_cache = _collections.OrderedDict()\n'
                  '        self.spatial_history_decodes = 0\n', 1)
    s = s.replace('        self._missing_trial = None\n        if not preserve_scene:',
                  '        self._missing_trial = None\n'
                  '        self.no_effect_streak = 0\n'
                  '        self._spatial_raw.clear()\n'
                  '        self._spatial_cache.clear()\n'
                  '        if not preserve_scene:', 1)
    s = s.replace('        # Unknown neither creates nor erases a verified negative count.',
                  '        else:\n'
                  '            self.no_effect_streak = 0  # an unknown interrupts a consecutive run\n'
                  '        # Historical bad counts remain; uncertainty never adds a penalty.', 1)
    anchor = "        if p['start'] is not None:\n"
    if s.count(anchor) != 1:
        raise ValueError('spatial result anchor drift')
    s = s.replace(anchor, '        self.result["spatial_certificate"] = p.get("spatial_certificate")\n' + anchor, 1)
    anchor = '        self._hash_conflicts = {f for f in self._hash_conflicts if now-30*self.grid <= f <= now}\n'
    if s.count(anchor) != 1:
        raise ValueError('spatial observe anchor drift')
    s = s.replace(anchor, anchor + '        self._spatial_observe(obs, pixels, crop, frame_hashes)\n', 1)
    s = _replace_function(s, '_classify', CLASSIFY, 'EvidenceLedger')
    point = '    def _calibration_result(self, pending, result):'
    if s.count(point) != 1:
        raise ValueError('spatial methods anchor drift')
    s = s.replace(point, SPATIAL_METHODS + '\n' + point, 1)
    old = '    tried = set(st.get("attempted",()))\n    available = [p for p in choices if p not in tried]'
    new = '''    st.setdefault("sweep_budget", len(choices))
    tried = set(st.get("attempted", ()))
    available = [(pair, _r4_pair_identity(st, pair, h.crop)) for pair in choices]
    available = [(pair, identity) for pair, identity in available if identity not in tried]
    if st.get("attempts", 0) >= st["sweep_budget"]:
        available = []'''
    if s.count(old) != 1:
        raise ValueError('pair sweep anchor drift')
    s = s.replace(old, new, 1).replace('    (sx,sy),(tx,ty) = available[0]',
        '    ((sx,sy),(tx,ty)), st["pair_identity"] = available[0]', 1)
    s = s.replace('        st.setdefault("attempted",[]).append(pair)\n        st["attempted"] = st["attempted"][-196:]',
        '        st.setdefault("attempted", []).append(st.get("pair_identity", pair))\n'
        '        st["attempts"] = st.get("attempts", 0) + 1', 1)
    s = s.replace('    st.pop("pair",None)', '    st.pop("pair",None)\n    st.pop("pair_identity",None)', 1)
    s += '\n' + HELPERS
    compile(s, 'r21_causality:cell13', 'exec')
    nb['cells'][13]['source'] = s.splitlines(keepends=True)
    s19 = ''.join(nb['cells'][19]['source']).replace('\r\n', '\n')
    old = '''                if hasattr(self.gemma, "_be_host"):
                    self.gemma._be_host.invalidate("external StartStep input")
                if RTC_PREFETCH:
                    self.gemma.rtc_actor.invalidate()
                self.previous = option.label
                self.step_s = time.time() - began
                return self.inputs.play(option, obs.info['width'], obs.info['height'], scene, self.world)'''
    new = '''                action = self.inputs.play(option, obs.info['width'], obs.info['height'], scene, self.world)
                _r21_external_start(self.gemma, obs, action)
                self.previous = option.label
                self.step_s = time.time() - began
                return action'''
    if s19.count(old) != 1:
        raise ValueError('external StartStep ownership anchor drift')
    s19 = s19.replace(old, new, 1)
    nb['cells'][19]['source'] = s19.splitlines(keepends=True)
    return nb
