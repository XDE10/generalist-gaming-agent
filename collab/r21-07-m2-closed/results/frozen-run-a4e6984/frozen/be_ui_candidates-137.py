def be_ui_candidates(cur):
    """Strided edge boxes, else periodic lattice, else foreground blobs. Coordinates 0..999."""
    if cur is None or getattr(cur, "ndim", 0) < 3 or cur.shape[2] < 3 or min(cur.shape[0], cur.shape[1]) < 3:
        return ()
    H, W = int(cur.shape[0]), int(cur.shape[1])
    sy, sx = max(1, H // 72), max(1, W // 128)
    sub = cur[::sy, ::sx]
    if sub.dtype != _BENP.int16:
        sub = (_BENP.rint(sub) if sub.dtype.kind == "f" else sub).astype(_BENP.int16, copy=False)
    sh, sw = int(sub.shape[0]), int(sub.shape[1])
    if sh < 3 or sw < 3:
        return ()
    hud = sh * 12 // 100
    dv, dh = _rgb_abs_max(sub[1:], sub[:-1]), _rgb_abs_max(sub[:, 1:], sub[:, :-1])
    def nms(p):
        if p.size < 3: return _BENP.empty(0, _BENP.int32)
        m = p[1:-1]
        return _BENP.flatnonzero((m >= p[:-2]) & (m > p[2:])).astype(_BENP.int32) + 1
    def topk(ix, p, k):
        return ix if ix.size <= k else _BENP.sort(ix[_BENP.lexsort((ix, -p[ix]))[:k]])
    def pack(x0, y0, x1, y1):
        return ((x0 + x1) * 999 // (2 * W), (y0 + y1) * 999 // (2 * H),
                x0 * 999 // W, y0 * 999 // H, x1 * 999 // W, y1 * 999 // H)
    def dedup(bs, cap):
        out = []
        for b in bs:
            b = tuple(int(max(0, min(999, v))) for v in b)
            if any(max(abs(b[0] - u[0]), abs(b[1] - u[1])) <= 35 for u in out):
                continue
            out.append(b)
        if len(out) <= cap or cap < 2:
            return out[:cap]
        n = len(out)
        return [out[i * (n - 1) // (cap - 1)] for i in range(cap)]
    def periodic(peaks, dim):
        p, lo = [int(v) for v in peaks], max(2, dim * 14 // 1000)
        if len(p) < 3: return None
        hi = max(lo + 1, dim * 260 // 1000)
        segs, s = [], 0
        for k in range(1, len(p)):
            g = p[k] - p[k - 1]
            if g < lo or g > hi:
                if k - s >= 3: segs.append((s, k))
                s = k
        if len(p) - s >= 3: segs.append((s, len(p)))
        best, blen, bstart = None, 0, 10 ** 9
        for a, b in segs:
            seg = p[a:b]
            for i in range(len(seg) - 2):
                gaps = []
                for j in range(i + 1, len(seg)):
                    gaps.append(seg[j] - seg[j - 1])
                    if len(gaps) < 2: continue
                    srt, m = sorted(gaps), len(gaps) // 2
                    med = srt[m] if len(srt) % 2 else (srt[m - 1] + srt[m]) * 0.5
                    if not med: continue
                    gmin, gmax = min(gaps), max(gaps)
                    if max(med - gmin, gmax - med) > 0.35 * med: continue
                    n, st = j - i + 1, a + i
                    if n > blen or (n == blen and st < bstart):
                        best, blen, bstart = seg[i:j + 1], n, st
        return best
    def rects(thr, frac, relaxed, cap, seed):
        ev, eh = dv > thr, dh > thr
        ws = _BENP.zeros((2, sh, sw), _BENP.int32)
        pr, pc = ws[1, :, 0], ws[1, 0, :]
        pr[1:], pc[1:] = ev.sum(1, dtype=_BENP.int32), eh.sum(0, dtype=_BENP.int32)
        rows, cols = topk(nms(pr), pr, 12), topk(nms(pc), pc, 12)
        rows = rows[rows >= hud] if rows.size else rows
        if rows.size < 2 or cols.size < 2:
            return list(seed)
        ws[0, 1:] = ev; iv = _BENP.cumsum(ws[0], 1)
        ws[1, :, 1:] = eh; ws[1, :, 0] = 0; ih = _BENP.cumsum(ws[1], 0)
        ri, ci, out, skip = rows.tolist(), cols.tolist(), list(seed), 3 if relaxed else 2
        tb_t, tb_b, lr_l, lr_r = [], [], [], []
        for i, top in enumerate(ri):
            for bot in ri[i + 1:i + skip]: tb_t.append(top); tb_b.append(bot)
        for k, left in enumerate(ci):
            for right in ci[k + 1:k + skip]: lr_l.append(left); lr_r.append(right)
        if not tb_t or not lr_l:
            return dedup(out, cap)
        tp, bt = _BENP.asarray(tb_t, _BENP.int32)[:, None], _BENP.asarray(tb_b, _BENP.int32)[:, None]
        tl, tr = _BENP.asarray(lr_l, _BENP.int32)[None, :], _BENP.asarray(lr_r, _BENP.int32)[None, :]
        nh, nw = (bt - tp) * sy * 999 // H, (tr - tl) * sx * 999 // W
        wt, ht = tr - tl + 1, bt - tp + 1
        zl, zt = tl > 0, tp > 0
        tn, bn = iv[tp, tr] - _BENP.where(zl, iv[tp, tl - 1], 0), iv[bt, tr] - _BENP.where(zl, iv[bt, tl - 1], 0)
        ln, rn = ih[bt, tl] - _BENP.where(zt, ih[tp - 1, tl], 0), ih[bt, tr] - _BENP.where(zt, ih[tp - 1, tr], 0)
        asp = nw / nh.astype(_BENP.float64)
        ok = ((nh >= 22) & (nh <= 480) & (nw >= 32) & (nw <= 520) & (asp >= 0.3) & (asp <= 9.5)
              & ((tn + bn + ln + rn) >= frac * 2 * (wt + ht)))
        for r, c in zip(*_BENP.nonzero(ok)):
            out.append(pack(int(tl[0, c]) * sx, int(tp[r, 0]) * sy, int(tr[0, c]) * sx, int(bt[r, 0]) * sy))
        return dedup(out, cap)
    def tier2():
        ev, eh = dv > 20, dh > 20
        pr, pc = ev.sum(1), (eh[hud:] if hud < eh.shape[0] else eh).sum(0)
        rows, cols = nms(pr), nms(pc)
        if rows.size: rows = rows[(pr[rows] >= 20) & (rows >= hud)]
        cols = cols[pc[cols] >= 20] if cols.size else cols
        ys, xs = periodic(topk(rows, pr, 32), max(1, sh - hud)), periodic(topk(cols, pc, 32), sw)
        if not ys or not xs or len(ys) < 3 or len(xs) < 3: return []
        nr, nc = len(ys) - 1, len(xs) - 1
        slots = [((nr - 1) // 2, (nc - 1) // 2), (0, 0), (0, nc - 1), (nr - 1, 0), (nr - 1, nc - 1)]
        taken = set(slots)
        interior = [(r, c) for r in range(2, nr - 2) for c in range(2, nc - 2) if (r, c) not in taken]
        rest = [(r, c) for r in range(nr) for c in range(nc) if (r, c) not in taken]
        step, out, seen = max(1, len(rest) // max(1, 14 - len(taken))), [], set()
        for r, c in slots + interior + rest[::step]:
            if len(out) >= 14 or (r, c) in seen or not (0 <= r < nr and 0 <= c < nc): continue
            seen.add((r, c))
            out.append(tuple(int(max(0, min(999, v))) for v in pack(xs[c] * sx, ys[r] * sy, xs[c + 1] * sx, ys[r + 1] * sy)))
        return out
    def tier3():
        q = sub[hud::2, ::2]
        if min(q.shape[0], q.shape[1]) < 1: return []
        code = ((q[:, :, 0] >> 4).astype(_BENP.int32) << 8) | ((q[:, :, 1] >> 4).astype(_BENP.int32) << 4) | (q[:, :, 2] >> 4).astype(_BENP.int32)
        flat = code.ravel()
        bg = q.reshape(-1, 3)[flat == int(_BENP.bincount(flat, minlength=4096).argmax())].mean(0)
        d = _BENP.maximum(_BENP.maximum(_BENP.abs(q[:, :, 0] - int(bg[0])), _BENP.abs(q[:, :, 1] - int(bg[1]))), _BENP.abs(q[:, :, 2] - int(bg[2])))
        span, out = max(1, sh - hud), []
        ymap = lambda v, s=span: (hud * 1000 + int(v) * s) * 999 // (sh * 1000)
        for b in ctl_blobs(d > 22, limit=14, min_n=3, img=None):
            bw, bh = int(b.w), int(b.h)
            if bw < 20 or bw > 520 or bh < 16 or bh > 480 or not 0.25 <= bw / float(bh) <= 10: continue
            box_px = max(1.0, (bw * sw / 1000.0) * (bh * span / 1000.0))
            if int(b.n) < max(3, int(0.12 * box_px)): continue
            out.append((int(b.x), ymap(b.y), int(b.x0), ymap(b.y0), int(b.x1), ymap(b.y1)))
        return out
    t1 = rects(34, 0.34, False, 10, ())
    if len(t1) >= 3: return tuple(t1[:10])
    t1b = rects(22, 0.22, True, 10, t1)
    if len(t1b) >= 3: return tuple(t1b[:10])
    t2 = tier2()
    if len(t2) >= 3: return tuple(t2[:14])
    t3 = tier3()
    return tuple(dedup(t1b + t2 + t3, 10) if t3 else (t2[:14] if t2 else t1b[:10]))