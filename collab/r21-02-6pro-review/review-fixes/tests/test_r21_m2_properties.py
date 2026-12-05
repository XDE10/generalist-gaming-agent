"""Fixed-seed M2 geometry/caching/validator properties over actual notebook code.

The generated ground truth precedes detector execution. Each family runs all
200 seeds, retaining counterexamples instead of stopping after its first miss.
No external assets, models, network, or accelerator calls are performed.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from runtime_loader import cleanup, load_notebook

HERE = Path(__file__).resolve().parents[1]
SEED = 21072026
TRIALS = 200
sys.path.insert(0, str(HERE))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def byte_boxes(boxes):
    return json.dumps(boxes, separators=(',', ':'), allow_nan=False).encode()


def contract(boxes):
    require(isinstance(boxes, tuple) and len(boxes) <= 14, 'immutable bounded candidate contract')
    for b in boxes:
        require(isinstance(b, tuple) and len(b) == 6, 'six-field tuple')
        require(all(type(v) is int and 0 <= v <= 999 for v in b), 'integer coordinate outside [0,999]')
        require(b[2] <= b[0] <= b[4] and b[3] <= b[1] <= b[5], 'center outside its bounding box')


def color_pair(rng, delta=90):
    low = rng.integers(20, 155, 3).astype(np.int16)
    high = low + delta
    return low, high


def board(rng, n, *, thin=False, phase=0):
    pitch = int(rng.integers(5, 13))
    x0 = int(rng.integers(13, 30)) + phase
    y0 = int(rng.integers(25, 45)) + phase
    w = x0 + n * pitch + int(rng.integers(15, 36))
    h = y0 + n * pitch + int(rng.integers(15, 36))
    lo, hi = color_pair(rng, int(rng.integers(55, 95)))
    a = np.full((h, w, 3), lo, dtype=np.int16)
    thickness = 1 if thin else int(rng.integers(1, 4))
    for k in range(n + 1):
        x, y = x0 + k*pitch, y0 + k*pitch
        a[y:y+thickness, x0:x0+n*pitch+thickness] = hi
        a[y0:y0+n*pitch+thickness, x:x+thickness] = hi
    return a, dict(n=n, pitch=pitch, x0=x0, y0=y0, thickness=thickness, w=w, h=h)


def board_oracle(boxes, truth):
    contract(boxes)
    n,p,x0,y0,w,h = (truth[k] for k in ('n','pitch','x0','y0','w','h'))
    # At least three distinct cells strictly inside the outside ring. The
    # tolerance is less than half a cell; an edge/outer panel is not a center.
    points = [(r,c,(x0+(c+.5)*p)*999/w,(y0+(r+.5)*p)*999/h)
              for r in range(1,n-1) for c in range(1,n-1)]
    matched=set()
    for b in boxes:
        if not (x0*999/w < b[0] < (x0+n*p)*999/w and y0*999/h < b[1] < (y0+n*p)*999/h):
            continue
        nearest=min(points, key=lambda p0: ((b[0]-p0[2])*w)**2+((b[1]-p0[3])*h)**2)
        if abs(b[0]-nearest[2])*w/999 <= .40*p and abs(b[1]-nearest[3])*h/999 <= .40*p:
            matched.add(nearest[:2])
    require(len(matched) >= 3, f'only {len(matched)} distinct interior cell centers; geometry={truth}; boxes={boxes}')
    return len(matched)


def dense_grid(ns, rng, i):
    counts=[]
    for n in (5+i%16, 15, 16):
        a,truth=board(rng,n)
        counts.append(board_oracle(ns['be_ui_candidates'](a),truth))
    return dict(interior_matches=counts, explicit_sizes=[5+i%16,15,16])


def thin_phase_grid(ns, rng, i):
    a,truth=board(rng,(15,16,20)[i%3],thin=True,phase=i%7)
    first=ns['be_ui_candidates'](a)
    count=board_oracle(first,truth)
    # Translation changes line/stride phase without changing canvas size.
    dx=1+i%5;dy=1+(i//5)%5
    moved=np.full_like(a,a[0,0]);moved[dy:,dx:]=a[:-dy,:-dx]
    shifted=dict(truth,x0=truth['x0']+dx,y0=truth['y0']+dy)
    count2=board_oracle(ns['be_ui_candidates'](moved),shifted)
    return dict(matches=[count,count2],phase_translation=[dx,dy],line_width=1)


def title_bar(ns, rng, i):
    h,w=int(rng.integers(90,361)),int(rng.integers(110,641))
    a=np.full((h,w,3),rng.integers(50,170,3),dtype=np.int16)
    cutoff=max(3,int(.10*h));a[:cutoff]=rng.integers(0,30,3)
    for k in range(int(rng.integers(3,9))):
        x=int(rng.integers(2,max(3,w-20)));y=int(rng.integers(1,max(2,cutoff-4)))
        bw=int(rng.integers(4,min(20,w-x)+1));bh=int(rng.integers(1,max(2,cutoff-y)))
        a[y:y+bh,x:x+bw]=rng.integers(180,256,3)
    found=ns['be_ui_candidates'](a);contract(found)
    require(not found, f'pure body produced title-bar/phantom proposals shape={a.shape}: {found}')
    return dict(header_pixels=cutoff,proposals=0)


def low_contrast(ns, rng, i, *, count=1, internal=False):
    h,w=64,96
    lo=rng.integers(30,130,3).astype(np.int16)
    sign=-1 if i%2 else 1
    x0,y0=int(rng.integers(6,13)),int(rng.integers(14,25))
    a0,b0=x0+int(rng.integers(18,29)),y0+int(rng.integers(10,17))
    x1,y1=int(rng.integers(54,61)),int(rng.integers(41,46))
    a1,b1=x1+int(rng.integers(22,31)),y1+int(rng.integers(10,17))
    rectangles=[(x0,y0,a0,b0),(x1,y1,a1,b1)][:count]
    recalls=[]
    for delta in range(22,34):
        a=np.full((h,w,3),lo,dtype=np.int16)
        for x0,y0,x1,y1 in rectangles:
            a[y0:y1,x0:x1]=lo+sign*delta
            if internal:
                a[(y0+y1)//2,x0:x1]=lo
        found=ns['be_ui_candidates'](a);contract(found)
        if delta==22:
            require(not found, f'delta=22 strict threshold flipped: {found}')
        else:
            for x0,y0,x1,y1 in rectangles:
                hits=[b for b in found if x0*999/w < b[0] < x1*999/w and y0*999/h < b[1] < y1*999/h]
                require(hits, f'button missing delta={delta}, internal={internal}, target={(x0,y0,x1,y1)}, found={found}')
                if internal:
                    # Must span the internal line, rather than selecting just
                    # one half and calling any in-button point successful.
                    require(any(b[3] <= y0*999/h+1 and b[5] >= y1*999/h-1 for b in hits),
                            f'one-line button full height not recovered delta={delta}: {found}')
            recalls.append(delta)
    return dict(positive_deltas=recalls,buttons=count,delta22_rejected=True,internal_line=internal)


def adversarial_frames(ns, rng, i):
    cases=[]
    # Each seed includes 1080p white noise, all tiny-axis variants and each
    # supported dtype, rather than dividing 200 trials between those cases.
    noise=rng.integers(0,256,(1080,1920,3),dtype=np.uint8)
    cases.append(('1080p_white_noise',noise))
    for dtype in (np.uint8,np.int16,np.float32,np.float64):
        h,w=int(rng.integers(3,150)),int(rng.integers(3,200))
        cases.append(('blank_'+np.dtype(dtype).name,np.full((h,w,3),rng.integers(0,256,3),dtype=dtype)))
    for h,w in ((1,1),(2,2),(1,2500),(2500,1),(2,2500),(2500,2),(3,4000),(4000,3)):
        cases.append((f'axis_{h}x{w}',rng.integers(0,256,(h,w,3),dtype=np.int16)))
    sizes=[]
    for label,a in cases:
        found=ns['be_ui_candidates'](a);contract(found)
        if label.startswith('blank') or min(a.shape[:2])<3:
            require(not found,f'blank/tiny frame invented proposals: {label}')
        sizes.append((label,len(found)))
    finite=rng.integers(0,256,(40,56,3),dtype=np.int16)
    outputs=[byte_boxes(ns['be_ui_candidates'](finite.astype(dtype))) for dtype in (np.uint8,np.int16,np.float32,np.float64)]
    require(all(v==outputs[0] for v in outputs), 'exact integer-valued dtype conversion changes proposals')
    return dict(cases=sizes,dtype_equivalence=True)


def nonfinite_frames(ns, rng, i):
    accepted=[]
    for value in (float('nan'),float('inf'),float('-inf')):
        a=np.full((64,96,3),25,dtype=np.float32)
        a[int(rng.integers(64)),int(rng.integers(96)),int(rng.integers(3))]=value
        try:
            found=ns['be_ui_candidates'](a)
        except ValueError:
            accepted.append('explicit ValueError rejection')
        else:
            contract(found);accepted.append('bounded result')
    return dict(nonfinite_policy=accepted)


def translate_buttons(ns, rng, i):
    h,w=420,600
    lo,hi=color_pair(rng,int(rng.integers(25,95)))
    truth=[(75,140,195,190),(310,245,440,300)]
    def make(dx,dy):
        a=np.full((h,w,3),lo,dtype=np.int16)
        for x0,y0,x1,y1 in truth:a[y0+dy:y1+dy,x0+dx:x1+dx]=hi
        return a
    dx=(1+i%50)*(-1 if i%3==0 else 1)
    dy=(1+(i*17)%50)*(-1 if i%2 else 1)
    before,after=ns['be_ui_candidates'](make(0,0)),ns['be_ui_candidates'](make(dx,dy))
    contract(before);contract(after)
    require(len(before)==len(after),f'translation changed proposal structure: {len(before)}->{len(after)} dx/dy={dx,dy}')
    sy,sx=(h+63)//64,(w+95)//96
    matched=[]
    for x0,y0,x1,y1 in truth:
        old=[b for b in before if x0*999/w < b[0] < x1*999/w and y0*999/h < b[1] < y1*999/h]
        new=[b for b in after if (x0+dx)*999/w < b[0] < (x1+dx)*999/w and (y0+dy)*999/h < b[1] < (y1+dy)*999/h]
        require(old and new,f'translated true button missed dx/dy={dx,dy}; before={before},after={after}')
        xshift,yshift=dx*999/w,dy*999/h
        require(any(abs(b[0]+xshift-c[0])<=sx*999/w+2 and abs(b[1]+yshift-c[1])<=sy*999/h+2 for b in old for c in new),
                f'translation exceeds one bounded work sample dx/dy={dx,dy}')
        matched.append(1)
    return dict(translation_pixels=[dx,dy],matched_buttons=len(matched),count=len(before))


def production_cache(ns, rng, i):
    clear=ns['be_production_ui_cache_clear'];direct=ns['be_ui_candidates'];cached=ns['be_production_ui_candidates']
    a=np.full((40,56,3),int(rng.integers(10,70)),dtype=np.int16)
    a[12:22,8:29]+=int(rng.integers(23,140))
    obs=SimpleNamespace(frame=400+4*i)
    def visual(x):return ns['be_production_ui_visual_id'](obs,x,{})
    kwargs=dict(episode=(i,1,2),crop=(0,0,56,40),visual_id=visual(a))
    original=ns['_rgb_abs_max'];calls=[]
    def counted(x,y):
        out=original(x,y);calls.append(out);return out
    clear();ns['_rgb_abs_max']=counted
    try:
        want=byte_boxes(direct(a));calls.clear()
        miss=cached(a,**kwargs);contract(miss)
        require(not ns['_be_ui_cache_last_hit'] and len(calls)==2, 'cold production miss must perform two gradients')
        before=len(calls);hit=cached(a.copy(),**kwargs)
        require(hit is miss and ns['_be_ui_cache_last_hit'] and len(calls)==before, 'production cache hit reused work incorrectly')
        require(byte_boxes(hit)==byte_boxes(miss)==want,'cache hit/miss/direct byte mismatch')
        for change in ({'episode':(i+1,1,2)},{'crop':(1,0,56,40)},{'visual_id':('jpeg',hashlib.sha256(a.tobytes()+str(i).encode()).hexdigest())}):
            before=len(calls);out=cached(a,**{**kwargs,**change})
            require(not ns['_be_ui_cache_last_hit'] and len(calls)==before+2,'cache invalidation omitted computation')
            require(byte_boxes(out)==want,'cache invalidation proposal byte mismatch')
        # Equal byte streams can encode different shapes. Pixel fallback
        # identity must retain geometry/dtype, not just memory bytes.
        clear();first_id=visual(a);cached(a,**{**kwargs,'visual_id':first_id})
        reshaped=a.reshape(56,40,3);other_id=visual(reshaped)
        require(first_id!=other_id,'pixel fallback identity omits shape')
        out=cached(reshaped,**{**kwargs,'visual_id':other_id})
        require(not ns['_be_ui_cache_last_hit'] and byte_boxes(out)==byte_boxes(direct(reshaped)), 'shape alias caused stale cache output')
        reinterpret=a.view(np.uint8).reshape(40,112,3)
        require(visual(a)!=visual(reinterpret),'pixel fallback identity omits dtype')
        strided=np.repeat(a,2,axis=1)[:,::2]
        require(visual(a)==visual(strided),'equal pixels in strided view have unequal production identity')
    finally:
        ns['_rgb_abs_max']=original;clear()
    return dict(hit_miss_direct_bytes_equal=True,geometry_and_dtype_identity=True,strided_content_identity=True)


def validator_property(kind, rng, i):
    import r21_07_performance_gate as gate
    reg,rows=gate.synthetic_gate_fixture(SEED+i)
    require(gate.evaluate(reg,rows)['decision']=='PASS','synthetic valid timing fixture rejected')
    branch=rng.choice(gate.BRANCHES)
    base=int(rng.integers(0,4))*270
    chosen=[base+int(rng.integers(0,270))] if kind=='999ms' else (base+rng.choice(np.arange(10,270),size=int(rng.integers(14,31)),replace=False)).tolist()
    for j in chosen:
        value=rows[j]['branches'][branch]['arms']['candidate']
        gate.rewrite_stage(value,'evidence_ui',999000000 if kind=='999ms' else 1510000)
    result=gate.evaluate(reg,rows)
    require(result['decision']=='BLOCK',f'{kind} poison accepted trial={i}')
    return dict(poison=kind,changed_rows=len(chosen),branch=str(branch),decision='BLOCK',synthetic=True)


def chromatic_grid_polarity_header_independence(ns, rng, i):
    """200 seeds x nine RGB polarities; unrelated high-contrast HUD/side clutter."""
    source, truth = board(rng, 5 + i % 16, thin=(i % 3 == 0), phase=i % 5)
    mask = np.any(source != source[0, 0], axis=2)
    signs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
             (0, 0, 1), (0, 0, -1), (1, -1, 0), (-1, 1, -1), (1, 1, -1))
    for orientation in signs:
        base = rng.integers(90, 160, 3).astype(np.int16)
        color = base + np.asarray(orientation) * int(rng.integers(55, 85))
        frame = np.full(source.shape, base, dtype=np.int16)
        frame[mask] = color
        hud = max(3, int(.10 * frame.shape[0]))
        frame[:hud] = rng.integers(0, 256, frame[:hud].shape, dtype=np.int16)
        frame[frame.shape[0] // 3:frame.shape[0] // 2, 2:7] = rng.integers(0, 256, 3)
        got = ns['be_ui_candidates'](frame)
        contract(got)
        board_oracle(got, truth)
        clear = sum(not mask[min(frame.shape[0] - 1, int(b[1] * frame.shape[0] / 999)),
                             min(frame.shape[1] - 1, int(b[0] * frame.shape[1] / 999))]
                    for b in got)
        require(clear >= 3, 'RGB polarity selected grid lines instead of cell interiors')


def bounded_raw_grid_1080p_pitch3(ns, rng, i):
    """Every selected boundary is verified within <=16 x 16 crossing tensors."""
    h, w, pitch, nr, nc = 1080, 1920, 3, 280, 600
    x0, y0 = 30 + (i % 50), 150 + (i % 50)
    thickness = 1 + i % 2
    dtype = (np.uint8, np.float32, np.int16)[i % 3]
    base = rng.integers(100, 156, 3).astype(np.int16)
    signs = np.asarray(((1, 0, 0), (0, -1, 0), (1, -1, 1))[i % 3])
    line = base + signs * int(rng.integers(55, 101))
    frame = np.full((h, w, 3), base, dtype=dtype)
    view = frame[y0:y0 + nr * pitch + thickness, x0:x0 + nc * pitch + thickness]
    for offset in range(thickness):
        view[offset::pitch] = line
        view[:, offset::pitch] = line
    seen = []
    def observe(call, event, result):
        if event == 'return' and call.f_code.co_name == '_be_grid_candidates':
            state = call.f_locals
            seen.append({key: tuple(state[key].shape) for key in
                         ('rr', 'cc', 'nw', 'ne', 'sw', 'se') if key in state})
    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        got = ns['be_ui_candidates'](frame)
    finally:
        sys.setprofile(previous)
    contract(got)
    require(len(got) == 14, 'large periodic lattice lost its bounded proposals')
    require(len(seen) == 1 and len(seen[0]) == 6, 'large lattice bypassed cross verification')
    for name, shape in seen[0].items():
        require(shape[0] <= 16 and shape[1] <= 16,
                f'unbounded grid verification tensor {name}: {shape}')
        require(shape[-1] == 3 and (len(shape) == 3 or shape[2] == 3),
                f'RGB/cell-probe shape contract {name}: {shape}')
    for b in got:
        x, y = b[0] * w / 999, b[1] * h / 999
        require(x0 + pitch <= x <= x0 + (nc - 1) * pitch and
                y0 + pitch <= y <= y0 + (nr - 1) * pitch,
                'large-lattice candidate outside the true board interior')
    return {'shape': [h, w, 3], 'pitch': pitch, 'cells': [nr, nc],
            'candidate_count': len(got), 'verification_shapes': seen[0]}


def low_contrast_dense_lattices(ns, rng, i):
    """Three known grids per seed at delta 3..22; delta 2 remains absent."""
    outcomes = []
    signs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
             (0, 0, 1), (0, 0, -1), (1, -1, 0), (-1, 1, -1), (1, 1, -1))
    for n in (5 + i % 16, 15, 16):
        source, truth = board(rng, n, thin=(i % 2 == 0), phase=i % 5)
        mask = np.any(source != source[0, 0], axis=2)
        base = rng.integers(40, 211, 3).astype(np.int16)
        orientation = np.asarray(signs[i % len(signs)])
        delta = 3 + i % 20
        frame = np.full(source.shape, base, dtype=np.int16)
        frame[mask] = base + orientation * delta
        hud = max(3, int(.10 * frame.shape[0]))
        frame[:hud] = rng.integers(0, 256, frame[:hud].shape, dtype=np.int16)
        got = ns['be_ui_candidates'](frame)
        contract(got)
        matches = board_oracle(got, truth)
        clear = sum(not mask[min(frame.shape[0] - 1, int(b[1] * frame.shape[0] / 999)),
                             min(frame.shape[1] - 1, int(b[0] * frame.shape[1] / 999))]
                    for b in got)
        require(clear >= 3, f'low-contrast grid selected lines, delta={delta}, truth={truth}')
        negative = np.full(source.shape, base, dtype=np.int16)
        negative[mask] = base + orientation * 2
        require(not ns['be_ui_candidates'](negative), 'grid delta=2 strict threshold flipped')
        outcomes.append({'cells': n, 'delta': delta, 'interior_matches': matches})
    return outcomes


def dual_grid_tiers_share_per_call_differences(ns, rng, i):
    """Observe actual RGB np.diff inputs; no detector-local names are inspected."""
    source, truth = board(rng, 5 + i % 16, thin=True, phase=i % 5)
    mask = np.any(source != source[0, 0], axis=2)
    frame = np.full(source.shape, 110, dtype=np.int16)
    frame[mask] = 113 + i % 20
    original = ns['_BENP']
    counts, hashes, visits = [], [], []
    class Trace:
        def __getattr__(self, name):
            return getattr(original, name)
        def diff(self, array, *args, **kwargs):
            if getattr(array, 'ndim', 0) == 3 and array.shape[-1] == 3:
                axis = int(kwargs.get('axis', args[1] if len(args) > 1 else -1))
                order = int(kwargs.get('n', args[0] if args else 1))
                fingerprint = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
                key = (tuple(array.shape), array.dtype.str, axis, order, fingerprint)
                require(key not in seen, 'threshold tiers recomputed an identical RGB difference input')
                seen.add(key)
                axes.append(axis)
            return original.diff(array, *args, **kwargs)
    ns['_BENP'] = Trace()
    try:
        for repeat in range(2):
            seen, axes = set(), []
            found = ns['be_ui_candidates'](frame)
            contract(found)
            board_oracle(found, truth)
            require(len(seen) >= 2, 'grid skipped fresh raw differences on a repeated frame')
            counts.append(len(seen))
            hashes.append(byte_boxes(found))
            visits.append(axes)
    finally:
        ns['_BENP'] = original
    require(hashes[0] == hashes[1] and counts[0] == counts[1], 'per-call grid reuse changed frame semantics')
    return {'unique_strip_differences_per_call': counts, 'rgb_difference_axes': visits}


def ce1b_float_grid_cleaning(ns, rng, i):
    source, truth = board(rng, 6 + i % 15, thin=(i % 2 == 0), phase=i % 5)
    lines = np.any(source != source[0, 0], axis=2)
    base = np.float32(int(rng.integers(28, 150)) + (0.5 if i % 2 else 0.75))
    frame = np.full(source.shape, (base, 0, 255), dtype=np.float32)
    frame[lines, 0] = np.float32(rng.integers(256, 4097)) + np.float32(0.75)
    frame[lines & (rng.random(lines.shape) < 0.25), 0] = np.inf
    selector = rng.integers(0, 4, size=lines.shape)
    frame[selector == 0, 1] = np.nan
    frame[selector == 1, 1] = -np.inf
    frame[selector == 2, 1] = -np.float32(300.75)
    frame[selector == 3, 2] = np.inf

    reference = np.zeros(frame.shape, dtype=np.int16)
    finite = np.isfinite(frame)
    reference[finite] = np.rint(np.clip(frame[finite], 0, 255)).astype(np.int16)
    reference[np.isposinf(frame)] = 255

    cleaned = ns['_be_rgb_int16'](frame)
    require(cleaned.dtype == np.int16 and np.array_equal(cleaned, reference),
            'float32 RGB samples differ from the exact saturated, rounded reference')
    expected = ns['be_ui_candidates'](reference)
    actual = ns['be_ui_candidates'](frame)
    matches = board_oracle(expected, truth)
    contract(actual)
    require(byte_boxes(actual) == byte_boxes(expected),
            f'float32 grid changed proposals after cleaning; expected={expected}, actual={actual}')
    return dict(interior_matches=matches, proposals=len(actual))


def ce2_reverse_edge_range(ns, rng, i):
    h, w, n = 80, 96, 6
    pitch = int(rng.integers(6, 9))
    x0, y0 = int(rng.integers(10, 19)), int(rng.integers(14, 23))
    rise = int(rng.integers(24, 30))
    gap = int(rng.integers(6, 10))
    xs = x0 + pitch * np.arange(n + 1)
    ys = y0 + pitch * np.arange(n + 1)
    x_reset, y_reset = int(xs[-1]) + gap, int(ys[-1]) + gap
    xx, yy = np.arange(w), np.arange(h)
    red = rise * np.searchsorted(xs, xx, side='right')
    green = rise * np.searchsorted(ys, yy, side='right')
    red[x_reset:] = 0
    green[y_reset:] = 0
    frame = np.full((h, w, 3), 20, dtype=np.int16)
    frame[..., 0] += red
    frame[..., 1] += green[:, None]

    expected = set()
    for r in range(1, n - 1):
        for c in range(1, n - 1):
            l, t, right, bottom = map(int, (xs[c], ys[r], xs[c + 1], ys[r + 1]))
            expected.add(((l + right) * 999 // (2 * w), (t + bottom) * 999 // (2 * h),
                          l * 999 // w, t * 999 // h, right * 999 // w, bottom * 999 // h))

    grid = ns['_be_grid_candidates'](frame)
    truth = dict(n=n, pitch=pitch, x0=x0, y0=y0, w=w, h=h)
    matches = board_oracle(grid, truth)
    require(len(grid) == len(set(grid)) == 14 and set(grid) <= expected,
            f'distant reverse edges shifted lattice boundaries or centers; resets={(x_reset, y_reset)}, grid={grid}')
    require(ns['be_ui_candidates'](frame) == grid,
            'public detector did not return the verified lattice cells')
    return dict(interior_matches=matches, proposals=len(grid), reverse_edge_gap=gap)


def ce3_duotone_background(ns, rng, i):
    h, w = 64, 96
    dominant = np.array((30, rng.integers(40, 180), rng.integers(40, 180)), dtype=np.int16)
    secondary = dominant.copy()
    secondary[0] = 10
    yy, xx = np.indices((h, w))
    background = np.where((((xx // 2 + yy // 2 + i) % 3) != 0)[..., None],
                          dominant, secondary)
    x0, y0 = 12 + 2 * int(rng.integers(0, 13)), 25 + 2 * int(rng.integers(0, 7))
    x1, y1 = x0 + 30, y0 + 10
    original = ns['_BENP']
    histograms = []

    class Trace:
        def __getattr__(self, name):
            return getattr(original, name)

        def bincount(self, values, *args, **kwargs):
            result = original.bincount(values, *args, **kwargs)
            if kwargs.get('minlength') == 4096:
                histograms.append(result)
            return result

    def detect(delta, rectangle):
        frame = background.copy()
        left, top = (30, 10) if rectangle else (x0, y0)
        right, bottom = left + 30, top + 10
        frame[top - 2:bottom + 2, left - 2:right + 2] = dominant
        foreground = dominant.copy()
        foreground[0] += delta
        if rectangle:
            frame[top:bottom, left:right] = foreground
        else:
            frame[top, left:right] = foreground
            frame[top:bottom, left] = foreground

        histograms.clear()
        found = ns['be_ui_candidates'](frame)
        contract(found)
        require(len(histograms) == 1, f'tier 3 did not compute its RGB histogram at delta={delta}')
        q = frame[(h * 12 // 100)::2, ::2].astype(np.intp)
        bins = ((q[..., 0] // 16) * 256 + (q[..., 1] // 16) * 16 + q[..., 2] // 16)
        expected = np.bincount(bins.ravel(), minlength=4096)
        require(np.array_equal(histograms[0], expected),
                'tier 3 histogram differs from the actual sampled RGB background')
        return found

    ns['_BENP'] = Trace()
    try:
        control = detect(23, rectangle=True)
        negative = detect(22, rectangle=False)
        positive = detect(-23, rectangle=False)
    finally:
        ns['_BENP'] = original

    require(any(30 * 999 < b[0] * w < 60 * 999 and
                10 * 999 < b[1] * h < 20 * 999 for b in control),
            f'legitimate 30-by-10 rectangle at [30,10] was missed; boxes={control}')
    require(not negative, f'delta=22 nonrectangular foreground produced proposals: {negative}')
    require(any(abs(b[2] * w / 999 - x0) <= 3 and
                abs(b[3] * h / 999 - y0) <= 3 and
                abs(b[4] * w / 999 - x1) <= 3 and
                abs(b[5] * h / 999 - y1) <= 3 for b in positive),
            f'delta=23 foreground did not recover both arms on a duotone background; '
            f'target={(x0, y0, x1, y1)}, boxes={positive}')
    return dict(histogram_bins=4096, rectangle_proposals=len(control),
                delta22_proposals=len(negative), delta23_proposals=len(positive))


FAMILIES=(
    ('dense_grids_5_to_20_and_15_16',dense_grid),
    ('one_pixel_lattice_stride_phase_and_translation',thin_phase_grid),
    ('pure_board_title_bar_zero_false_candidates',title_bar),
    ('low_contrast_single_23_to_33_delta22_negative',lambda n,r,i:low_contrast(n,r,i)),
    ('low_contrast_double_23_to_33_delta22_negative',lambda n,r,i:low_contrast(n,r,i,count=2)),
    ('low_contrast_one_internal_line_full_recall',lambda n,r,i:low_contrast(n,r,i,internal=True)),
    ('blank_1080_noise_tiny_extreme_and_dtype',adversarial_frames),
    ('nonfinite_explicit_rejection_or_bounded_result',nonfinite_frames),
    ('coordinates_and_1_to_50px_translation_structure',translate_buttons),
    ('production_cache_hit_miss_direct_byte_equivalence',production_cache),
    ('validator_single_999ms_rejected',lambda n,r,i:validator_property('999ms',r,i)),
    ('validator_p95_1_51ms_rejected',lambda n,r,i:validator_property('1.51ms',r,i)),
    ('chromatic_grid_polarity_header_independence',chromatic_grid_polarity_header_independence),
    ('bounded_raw_grid_1080p_pitch3',bounded_raw_grid_1080p_pitch3),
    ('low_contrast_dense_lattices',low_contrast_dense_lattices),
    ('dual_grid_tiers_share_per_call_differences',dual_grid_tiers_share_per_call_differences),
    ('ce1b_float_grid_cleaning',ce1b_float_grid_cleaning),
    ('ce2_reverse_edge_range',ce2_reverse_edge_range),
    ('ce3_duotone_background',ce3_duotone_background),
)


def run(candidate,output,*,trials=TRIALS,only=()):
    require(trials>=200,'each M2 property requires >=200 fixed seeds')
    candidate,output=Path(candidate),Path(output)
    candidate_bytes=candidate.read_bytes()
    candidate_sha=hashlib.sha256(candidate_bytes).hexdigest()
    rows=[]
    fixed_name = 'dense_grid_fixed_seed_21102122'
    known = {name for name, _ in FAMILIES} | {fixed_name}
    require(not set(only) - known, 'unknown M2 property')
    ns=load_notebook(candidate)
    try:
        for family_index,(name,fn) in enumerate(FAMILIES):
            if only and name not in only:continue
            records=[];failures=[]
            for i in range(trials):
                seed=SEED+family_index*10000+i
                try:
                    detail=fn(ns,np.random.default_rng(seed),i)
                    record=dict(trial=i,seed=seed,status='PASS',details=detail)
                except Exception as exc:
                    record=dict(trial=i,seed=seed,status='FAIL',error=f'{type(exc).__name__}: {exc}')
                    failures.append(record)
                records.append(record)
            encoded=json.dumps(records,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            row=dict(name=name,status='PASS' if not failures else 'FAIL',trials=trials,
                     seeds=[SEED+family_index*10000+i for i in range(trials)],
                     passed=trials-len(failures),failed=len(failures),records_sha256=hashlib.sha256(encoded).hexdigest(),records=records)
            rows.append(row);print(name,row['passed'],row['failed'],flush=True)
        if not only or fixed_name in only:
            seed = 21102122
            try:
                detail = dense_grid(ns, np.random.default_rng(seed), 96)
                record = dict(trial=96, seed=seed, status='PASS', details=detail)
            except Exception as exc:
                record = dict(trial=96, seed=seed, status='FAIL', error=f'{type(exc).__name__}: {exc}')
            passed = int(record['status'] == 'PASS')
            encoded = json.dumps([record], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            rows.append(dict(name=fixed_name, status=record['status'], trials=1, seeds=[seed],
                             passed=passed, failed=1-passed, records_sha256=hashlib.sha256(encoded).hexdigest(),
                             records=[record]))
            print(fixed_name, passed, 1-passed, flush=True)
    finally:
        cleanup(ns)
    require(hashlib.sha256(candidate.read_bytes()).hexdigest()==candidate_sha,'candidate bytes changed during M2 properties')
    result=dict(candidate_sha256=candidate_sha,
                test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                executed_at_utc=datetime.now(timezone.utc).isoformat(),optimization=sys.flags.optimize,
                trials_per_family=trials,tests=rows,passed=sum(r['status']=='PASS' for r in rows),failed=sum(r['status']=='FAIL' for r in rows),
                scope='fixed-seed synthetic geometry and validator properties; no admission/SDK/performance measurement claim',
                delta22_conflict='Existing zero-threshold-flip invariant requires delta=22 rejection; delta=23..33 must have 100% recall. Both are explicitly checked.')
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('candidate',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--trials',type=int,default=TRIALS);p.add_argument('--only',nargs='*',default=())
    a=p.parse_args();result=run(a.candidate,a.output,trials=a.trials,only=a.only)
    raise SystemExit(bool(result['failed']))
