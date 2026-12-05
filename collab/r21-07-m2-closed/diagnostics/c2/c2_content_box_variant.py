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
