"""Borrowed Eyes r4: pair-interact and work/shop bounded cycles (overlay after C2 integration)."""

import os

_R4_BE_HELP = """
r4 host cycles (opt-in GGA_EYES_R4=1; ledger-grounded, one command per call):
s.pair_interact_cycle(sources=None, targets=None, end_btn=None, use_drag=False):
  sources/targets: explicit (x,y) points (0..999) or y-band pairs (y0,y1) to pick from s.ui_buttons.
  Advances only after the prior step's completed result matches that command and seq; EFFECT required.
  Optional end_btn after a confirmed target step. use_drag emits one native drag when runner grammar validates.
s.work_and_shop_cycle(primary_cmd, shop_buttons=None, work_burst=8):
  Bounded primary_cmd burst, then one shop click per round. Confirmed completed NO_EFFECT cools 15 decision grids.
Empty candidates return ''. Cycles reset on new game, handoff, or macro/pending blockage.
"""

_R4_MAX_UI = 14
_R4_SHOP_COOLDOWN_GRIDS = 15
_R4_TARGET_Y0 = 250
_R4_TARGET_Y1 = 650
_R4_GRID_CELL = 35


def _r4_reset_host(h):
    if h is None:
        return
    h._r4 = None
    if hasattr(h, "_r4_shop_cd"):
        h._r4_shop_cd.clear()


def _be_r4_reset(st):
    _r4_reset_host(getattr(st, "_be_host", None))


def _r4_bucket(h, key):
    root = getattr(h, "_r4", None)
    if root is None:
        root = {}
        h._r4 = root
    if key not in root:
        root[key] = {}
    return root[key]


def _r4_int(v, default=None):
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return default


def _r4_is_point(item):
    if not isinstance(item, (list, tuple)) or len(item) != 2:
        return False
    a, b = _r4_int(item[0]), _r4_int(item[1])
    if a is None or b is None:
        return False
    return 0 <= a <= 999 and 0 <= b <= 999


def _r4_is_yband(item):
    if not isinstance(item, (list, tuple)) or len(item) != 2:
        return False
    a, b = _r4_int(item[0]), _r4_int(item[1])
    if a is None or b is None:
        return False
    return 0 <= a <= 999 and 0 <= b <= 999 and a <= b


def _r4_norm_buttons(buttons):
    if not buttons:
        return []
    out = []
    for b in buttons[:_R4_MAX_UI]:
        if len(b) < 2:
            continue
        x, y = _r4_int(b[0]), _r4_int(b[1])
        if x is None or y is None:
            continue
        if 0 <= x <= 999 and 0 <= y <= 999:
            out.append((x, y))
    out.sort(key=lambda p: (p[1], p[0]))
    return out


def _r4_expand_spec(spec, buttons):
    if not spec:
        return []
    out = []
    seen = set()
    for item in spec[:_R4_MAX_UI]:
        if _r4_is_point(item):
            p = (_r4_int(item[0]), _r4_int(item[1]))
            if p not in seen:
                seen.add(p)
                out.append(p)
        elif _r4_is_yband(item):
            y0, y1 = _r4_int(item[0]), _r4_int(item[1])
            for p in _r4_norm_buttons(buttons):
                if y0 <= p[1] <= y1 and p not in seen:
                    seen.add(p)
                    out.append(p)
        if len(out) >= _R4_MAX_UI:
            break
    return out


def _r4_grid_cell_key(p):
    return (p[0] // _R4_GRID_CELL, p[1] // _R4_GRID_CELL)


def _r4_grid_by_cell(pts):
    buckets = {}
    for p in pts:
        buckets.setdefault(_r4_grid_cell_key(p), []).append(p)
    by_cell = {}
    for ck, ps in buckets.items():
        cx = (ck[0] + 0.5) * _R4_GRID_CELL
        cy = (ck[1] + 0.5) * _R4_GRID_CELL
        by_cell[ck] = min(ps, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
    return by_cell


def _r4_grid_points_adjacent(a, b):
    ca, cb = _r4_grid_cell_key(a), _r4_grid_cell_key(b)
    return abs(ca[0] - cb[0]) + abs(ca[1] - cb[1]) == 1


def _r4_grid_adjacent_edges(buttons):
    """Bounded ordered adjacent (src, tgt) edge tuples on the UI grid."""
    pts = _r4_norm_buttons(buttons)
    if len(pts) < 2:
        return []
    by_cell = _r4_grid_by_cell(pts)
    edges, seen = [], set()
    for c in sorted(by_cell):
        for dx, dy in ((1, 0), (0, 1)):
            nb = (c[0] + dx, c[1] + dy)
            if nb not in by_cell:
                continue
            pair = (by_cell[c], by_cell[nb])
            if pair in seen:
                continue
            seen.add(pair)
            edges.append(pair)
            if len(edges) >= _R4_MAX_UI:
                return edges
            break
    if edges:
        return edges
    mid = max(1, len(pts) // 2)
    right = pts[mid:] or pts[:1]
    return list(zip(pts[:mid], right))[:_R4_MAX_UI]


def _r4_board_shaped_defaults(buttons):
    pts = _r4_norm_buttons(buttons)
    if len(pts) < 2:
        return False
    return not any(p[1] > 650 for p in pts) and not any(
        _R4_TARGET_Y0 <= p[1] <= _R4_TARGET_Y1 for p in pts
    )


def _r4_overlap_same_grid(srcs, tgts):
    if not srcs or not tgts:
        return False
    if set(srcs) & set(tgts):
        return True
    cs = {_r4_grid_cell_key(p) for p in srcs}
    ct = {_r4_grid_cell_key(p) for p in tgts}
    return bool(cs & ct)


def _r4_explicit_adjacent_edges(srcs, tgts):
    edges, seen = [], set()
    for s in srcs:
        for t in tgts:
            if s == t or not _r4_grid_points_adjacent(s, t):
                continue
            pair = (s, t)
            if pair in seen:
                continue
            seen.add(pair)
            edges.append(pair)
            if len(edges) >= _R4_MAX_UI:
                return edges
    return edges


def _r4_default_sources(buttons):
    pts = _r4_norm_buttons(buttons)
    band = [p for p in pts if p[1] > 650]
    if band:
        return band[:_R4_MAX_UI]
    edges = _r4_grid_adjacent_edges(buttons)
    if edges:
        return [e[0] for e in edges]
    return pts[: max(1, len(pts) // 2)]


def _r4_default_targets(buttons):
    pts = _r4_norm_buttons(buttons)
    band = [p for p in pts if _R4_TARGET_Y0 <= p[1] <= _R4_TARGET_Y1]
    if band:
        return band[:_R4_MAX_UI]
    edges = _r4_grid_adjacent_edges(buttons)
    if edges:
        return [e[1] for e in edges]
    mid = max(1, len(pts) // 2)
    return pts[mid:] or pts[:1]


def _r4_resolve_role(spec, buttons, role):
    if spec:
        out = _r4_expand_spec(spec, buttons)
        return out if out else []
    if role == "source":
        return _r4_default_sources(buttons)
    return _r4_default_targets(buttons)


def _r4_click_cmd(x, y):
    return "click %d %d" % (_r4_int(x), _r4_int(y))


def _r4_settled_effect(h, expect_cmd, expect_seq):
    if h is None or not expect_cmd:
        return "wait"
    r = getattr(h, "result", None)
    if not isinstance(r, dict):
        return "wait"
    if r.get("command") != expect_cmd:
        return "wait"
    if expect_seq is not None and r.get("seq") != expect_seq:
        return "wait"
    epoch = getattr(h, "epoch", None)
    if epoch is not None and r.get("scene_epoch") != epoch:
        return "wait"
    if not r.get("completed"):
        return "wait"
    ia = r.get("input_accepted")
    if ia is False:
        return "rejected"
    eff = r.get("attributable_action_effect")
    if eff == "INSUFFICIENT_EVIDENCE":
        return "insufficient"
    if eff in ("EFFECT", "NO_EFFECT") and "input_accepted" in r and ia is not True:
        return "wait"
    if eff == "EFFECT":
        return "effect"
    if eff == "NO_EFFECT":
        return "no_effect"
    return "wait"


def _r4_drag_supported():
    try:
        ops = parse_program("drag 0 0 1 1")
    except Exception:
        return False
    return (
        len(ops) == 1
        and isinstance(ops[0], dict)
        and ops[0].get("op") == "drag"
        and ops[0].get("xy")
        and ops[0].get("xy2")
    )


def _r4_record_send(h, st, cmd):
    st["last_cmd"] = cmd
    st["last_seq"] = h.seq + 1 if h else None


def _r4_clear_pending(st, phase_next):
    st["phase"] = phase_next
    st["last_cmd"] = None
    st["last_seq"] = None


def _r4_pair_clear_frozen(st):
    st.pop("pair_tx", None)
    st.pop("pair_ty", None)


def _r4_pair_advance(st, srcs, tgts, edges=None):
    _r4_pair_clear_frozen(st)
    if edges:
        pi = st.get("pi", 0) + 1
        if pi >= len(edges):
            pi = 0
        st["pi"] = pi
        st["need_end"] = False
        return
    ti = st.get("ti", 0) + 1
    if ti >= len(tgts):
        ti = 0
        st["si"] = st.get("si", 0) + 1
        if st.get("si", 0) >= len(srcs):
            st["si"] = 0
    st["ti"] = ti
    st["need_end"] = False


def _r4_pair_after_success(st, srcs, tgts, end_btn, edges=None):
    if end_btn is not None and st.get("need_end", True):
        _r4_clear_pending(st, "end")
        return
    _r4_pair_advance(st, srcs, tgts, edges)
    _r4_clear_pending(st, "source")


def pair_interact_cycle(self, sources=None, targets=None, end_btn=None, use_drag=False):
    h = getattr(self, "_be_host", None)
    if h is None or getattr(h, "handoff", "") or getattr(h, "pending", None):
        return ""
    buttons = tuple(getattr(self, "ui_buttons", ()) or ())
    srcs = _r4_resolve_role(sources, buttons, "source")
    tgts = _r4_resolve_role(targets, buttons, "target")
    edges = None
    if sources is None and targets is None and _r4_board_shaped_defaults(buttons):
        edges = _r4_grid_adjacent_edges(buttons)
    elif sources is not None and targets is not None and _r4_overlap_same_grid(srcs, tgts):
        edges = _r4_explicit_adjacent_edges(srcs, tgts)
    if edges is not None:
        if not edges:
            return ""
    elif not srcs or not tgts:
        return ""
    st = _r4_bucket(h, "pair")
    phase = st.get("phase", "source")
    last_cmd = st.get("last_cmd")
    last_seq = st.get("last_seq")
    if last_cmd:
        r = getattr(h, "result", None)
        if r is None:
            _r4_clear_pending(st, phase)
        else:
            gate = _r4_settled_effect(h, last_cmd, last_seq)
            if gate == "wait":
                return ""
            if gate in ("insufficient", "rejected"):
                if phase == "source" and h.result.get("completed") and h.result.get("input_accepted"):
                    _r4_clear_pending(st, "target");
                else:
                    h.handoff = "r4 pair result unresolved";
                    _r4_clear_pending(st,"source");
                return ""
            if gate == "no_effect":
                if phase in ("target", "drag"):
                    _r4_pair_after_success(st, srcs, tgts, end_btn, edges)
                elif phase == "source":
                    _r4_clear_pending(st, "target")
                elif phase == "end":
                    _r4_pair_advance(st, srcs, tgts, edges)
                    _r4_clear_pending(st, "source")
                else:
                    _r4_clear_pending(st, "source")
            elif gate == "effect":
                if phase == "source":
                    st["need_end"] = True
                    _r4_clear_pending(st, "target")
                elif phase == "target":
                    _r4_pair_after_success(st, srcs, tgts, end_btn, edges)
                elif phase == "end":
                    st["need_end"] = False
                    _r4_pair_advance(st, srcs, tgts, edges)
                    _r4_clear_pending(st, "source")
                elif phase == "drag":
                    _r4_pair_after_success(st, srcs, tgts, end_btn, edges)
        phase = st.get("phase", phase)
    if phase == "source":
        if edges:
            pi = st.get("pi", 0) % len(edges)
            (sx, sy), (tx, ty) = edges[pi]
        else:
            si = st.get("si", 0) % len(srcs)
            ti = st.get("ti", 0) % len(tgts)
            sx, sy = srcs[si]
            tx, ty = tgts[ti]
        st["pair_tx"], st["pair_ty"] = tx, ty
        if use_drag and _r4_drag_supported():
            cmd = "drag %d %d %d %d" % (sx, sy, tx, ty)
            try:
                ops = parse_program(cmd)
            except Exception:
                ops = []
            if len(ops) == 1 and ops[0].get("op") == "drag":
                cmd = fmt_program(ops)
                _r4_record_send(h, st, cmd)
                st["phase"] = "drag"
                return cmd
        cmd = _r4_click_cmd(sx, sy)
        _r4_record_send(h, st, cmd)
        st["phase"] = "source"
        return cmd
    if phase == "target":
        tx, ty = st.get("pair_tx"), st.get("pair_ty")
        if tx is None or ty is None:
            ti = st.get("ti", 0) % len(tgts)
            tx, ty = tgts[ti]
        cmd = _r4_click_cmd(tx, ty)
        _r4_record_send(h, st, cmd)
        st["phase"] = "target"
        return cmd
    if phase == "end" and end_btn is not None:
        ex, ey = _r4_int(end_btn[0]), _r4_int(end_btn[1])
        if ex is None or ey is None:
            _r4_clear_pending(st, "source")
            return ""
        cmd = _r4_click_cmd(ex, ey)
        _r4_record_send(h, st, cmd)
        st["phase"] = "end"
        return cmd
    if phase == "drag":
        return ""
    return ""


def _r4_shop_points(shop_buttons, ui_buttons):
    raw = shop_buttons if shop_buttons else ui_buttons
    if not raw:
        return []
    out = []
    for b in raw[:_R4_MAX_UI]:
        if _r4_is_point(b):
            out.append((_r4_int(b[0]), _r4_int(b[1])))
        elif _r4_is_yband(b):
            out.extend(_r4_expand_spec((b,), ui_buttons))
    if out:
        return out[:_R4_MAX_UI]
    return _r4_norm_buttons(raw)[:_R4_MAX_UI]


def _r4_shop_cooldown_touch(self, h, cd):
    h._r4_shop_cd = cd
    setattr(self, "_r4_shop_cooldown_until", dict(cd))


def _r4_next_shop(shops, start_i, cd, now):
    n = len(shops)
    for off in range(n):
        i = (start_i + off) % n
        cmd = _r4_click_cmd(shops[i][0], shops[i][1])
        if cd.get(cmd, 0) > now:
            continue
        return i, cmd
    return None, None


def work_and_shop_cycle(self, primary_cmd, shop_buttons=None, work_burst=8):
    h = getattr(self, "_be_host", None)
    if h is None or getattr(h, "handoff", "") or getattr(h, "pending", None):
        return ""
    if not isinstance(primary_cmd, str) or not primary_cmd.strip():
        return ""
    primary_cmd = " ".join(primary_cmd.split())
    try:
        pops = parse_program(primary_cmd)
        if not pops or len(pops) != 1 or pops[0]["op"] not in ("tap", "click", "wait", "hold"):
            return ""
    except Exception:
        return ""
    burst = max(1, min(int(work_burst), 8))
    ui = tuple(getattr(self, "ui_buttons", ()) or ())
    shops = _r4_shop_points(shop_buttons, ui)
    st = _r4_bucket(h, "shop")
    grid = max(1, int(getattr(h, "grid", 4) or 4))
    cd = getattr(h, "_r4_shop_cd", None)
    if cd is None:
        cd = {}
        h._r4_shop_cd = cd
    now = int(getattr(h, "frame", 0) or 0)
    cd = {k: v for k, v in cd.items() if v > now}
    last_cmd = st.get("last_cmd")
    last_seq = st.get("last_seq")
    if last_cmd and st.get("phase") == "shop":
        gate = _r4_settled_effect(h, last_cmd, last_seq)
        if gate == "wait":
            return ""
        if gate in ("insufficient", "rejected"):
            st["work_left"] = burst;
            _r4_clear_pending(st,"work");
            return ""
        if gate == "no_effect":
            cd[last_cmd] = now + _R4_SHOP_COOLDOWN_GRIDS * grid
            _r4_shop_cooldown_touch(self, h, cd)
            st["shop_i"] = st.get("shop_i", 0) + 1
            st["work_left"] = burst
            _r4_clear_pending(st, "work")
        elif gate == "effect":
            st["shop_i"] = st.get("shop_i", 0) + 1
            st["work_left"] = burst
            _r4_clear_pending(st, "work")
    if st.get("work_left") is None:
        st["work_left"] = burst
        st["phase"] = "work"
        st.setdefault("shop_i", 0)
    work_left = st.get("work_left", 0)
    if st.get("phase") == "work" and work_left > 0:
        st["work_left"] = work_left - 1
        return primary_cmd
    if not shops:
        return ""
    if st.get("phase") != "shop":
        st["phase"] = "shop"
    idx = st.get("shop_i", 0) % len(shops)
    pick_i, cmd = _r4_next_shop(shops, idx, cd, now)
    if cmd is None:
        st["work_left"] = burst
        st["phase"] = "work"
        return primary_cmd
    st["shop_i"] = pick_i
    _r4_record_send(h, st, cmd)
    st["phase"] = "shop"
    return cmd


if os.environ.get("GGA_BORROWED_EYES_CTL") == "1" and os.environ.get("GGA_EYES_R4") == "1":
    globals()["BE_HELP"] = globals().get("BE_HELP", "") + _R4_BE_HELP
    CtlState.pair_interact_cycle = pair_interact_cycle
    CtlState.work_and_shop_cycle = work_and_shop_cycle

    _be_r4_old_new_game = QwenAgent._new_game
    _be_r4_old_request = CtlState.request_handoff

    def _be_r4_new_game(self):
        _be_r4_old_new_game(self)
        _r4_reset_host(getattr(self, "_be_host", None))

    def _be_r4_request(self, reason):
        _r4_reset_host(getattr(self, "_be_host", None))
        return _be_r4_old_request(self, reason)

    QwenAgent._new_game = _be_r4_new_game
    CtlState.request_handoff = _be_r4_request