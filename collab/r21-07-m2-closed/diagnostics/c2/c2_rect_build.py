"""Scratch exact C2 rectangle variants; no production mutation."""
from pathlib import Path
import ast
import hashlib

ROOT=Path('/workspace/scratch/e877fab8152f')
base=(ROOT/'repo/collab/r21-02-6pro-review/review-fixes/patches/r21_07_ui_detector.py').read_text()
if hashlib.sha256(base.encode()).hexdigest() != 'bccb76b52a54f62c9fa2a663cf834901b15dc115ed4dc0bab6b430ffeed0c77c':
    raise ValueError('C1 source identity')

def replace(source, old, new):
    if source.count(old)!=1:raise ValueError(('anchor',old,source.count(old)))
    return source.replace(old,new,1)

s=replace(base,'''    def pack(box):
        a = _BENP.asarray(box, dtype=_BENP.int32).reshape(-1, 4) * (sx, sy, sx, sy)
        c = (a[:, :2] + a[:, 2:]) * 999 // ((2*W, 2*H))
        return _BENP.concatenate((c, a * 999 // (W, H, W, H)), axis=1).clip(0, 999)
    def dedup(boxes, cap=10):''', '''    def dedup(boxes, cap=10, packed=False):''')
s=replace(s,'''        boxes = _BENP.asarray(boxes)
        out = []''', '''        boxes = _BENP.asarray(boxes)
        centers = boxes[:,:2] if packed else (boxes[:,:2]+boxes[:,2:])*(sx*999,sy*999)//(2*W,2*H)
        out = []''')
s=replace(s,'''            b = boxes[i]
            out.append(tuple(map(int, b)))''', '''            b = tuple(map(int, boxes[i]))
            out.append(b if packed else (int(centers[i,0]), int(centers[i,1]),
                b[0]*sx*999//W, b[1]*sy*999//H, b[2]*sx*999//W, b[3]*sy*999//H))''')
s=replace(s,'''            blocked |= _BENP.maximum(abs(boxes[:,0]-b[0]), abs(boxes[:,1]-b[1])) <= 35''', '''            blocked |= _BENP.maximum(abs(centers[:,0]-centers[i,0]), abs(centers[:,1]-centers[i,1])) <= 35''')
s=replace(s,'''        return pack(_BENP.column_stack((cols[ci[j]], rows[ri[i]], cols[cj[j]], rows[rj[i]])))''', '''        return _BENP.column_stack((cols[ci[j]], rows[ri[i]], cols[cj[j]], rows[rj[i]]))''')
s=replace(s,'''    return tuple(dedup(second + blobs))''', '''    return tuple(dedup(second + blobs, packed=True))''')
(ROOT/'c2_rect_pack.py').write_text(s)
s=replace(s,'''        pr, pc = _BENP.concatenate(([0], ev.sum(1))), _BENP.concatenate(([0], eh.sum(0)))
        rows = ((pr[1:] > 0) & _BENP.concatenate(((ev[:-1] != ev[1:]).any(axis=1), [True]))).nonzero()[0] + 1
        cols = ((pc[1:] > 0) & _BENP.concatenate(((eh[:,:-1] != eh[:,1:]).any(axis=0), [True]))).nonzero()[0] + 1
        rows = rows[rows >= hud]
        rows = _BENP.sort(rows[(-pr[rows]).argsort(kind='stable')[:12]])
        cols = _BENP.sort(cols[(-pc[cols]).argsort(kind='stable')[:12]])''', '''        pr, pc = ev.sum(1), eh.sum(0)
        pr[:-1] *= (ev[:-1] != ev[1:]).any(1); pr[:max(0,hud-1)] = 0
        pc[:-1] *= (eh[:,:-1] != eh[:,1:]).any(0)
        rows, cols = (-pr).argsort(kind='stable')[:12], (-pc).argsort(kind='stable')[:12]
        rows, cols = rows[pr[rows]>0]+1, cols[pc[cols]>0]+1
        rows.sort(); cols.sort()''')
s=replace(s,'''        rh, cw = (rows-rows[:,None])*sy*999, (cols-cols[:,None])*sx*999''', '''        rh, cw = (rows-rows[:,None])*(sy*999), (cols-cols[:,None])*(sx*999)''')
s=replace(s,'''        nh, nw = (b[i,0]-t[i,0])*sy*999, (r[0,j]-l[0,j])*sx*999
        ok = ((10*nw*H >= 3*nh*W) & (2*nw*H <= 19*nh*W)''', '''        dy, dx = height[i,0]-1, width[0,j]-1
        nh, nw = dy*(sy*W), dx*(sx*H)
        ok = ((10*nw >= 3*nh) & (2*nw <= 19*nh)''')
s=replace(s,'''        i, j = i[ok], j[ok]
        if not len(i): return []
        strong = ((4*_BENP.minimum(hc[ri[i],j],hc[rj[i],j]) >= 3*_BENP.maximum(1,width[0,j]-1-relaxed))
                  & (4*_BENP.minimum(vc[i,ci[j]],vc[i,cj[j]]) >= 3*_BENP.maximum(1,height[i,0]-1-relaxed)))
        order = _BENP.lexsort((-((b-t)[i,0]*(r-l)[0,j]), -strong.astype(int)))''', '''        i, j, dy, dx = i[ok], j[ok], dy[ok], dx[ok]
        if not len(i): return []
        strong = ((4*_BENP.minimum(hc[ri[i],j],hc[rj[i],j]) >= 3*_BENP.maximum(1,dx-relaxed))
                  & (4*_BENP.minimum(vc[i,ci[j]],vc[i,cj[j]]) >= 3*_BENP.maximum(1,dy-relaxed)))
        order = _BENP.lexsort((-(dy*dx), -strong.astype(int)))''')
(ROOT/'c2_rect_arithmetic.py').write_text(s)
s=replace(s,'''    def scan(threshold, percent, relaxed):''', '''    bits = _BENP.array((1,2,4,8,16,32,64,128,256,512,1024,2048), dtype=_BENP.int16)
    def scan(threshold, percent, relaxed):''')
s=replace(s,'''        hr, vr = hs.copy(), vs.copy()
        hr[1:] &= ~hs[:-1] | ((rows[1:]-rows[:-1])>1)[:,None]
        vr[:,1:] &= ~vs[:,:-1] | ((cols[1:]-cols[:-1])>1)
        hp, vp = hr.cumsum(axis=0, dtype=_BENP.int16), vr.cumsum(axis=1, dtype=_BENP.int16)''', '''        hb, vb = bits[:len(rows)] @ hs, vs @ bits[:len(cols)]
        hr = hb & ~((hb << 1) & (bits[1:len(rows)] @ ((rows[1:]-rows[:-1])==1)))
        vr = vb & ~((vb << 1) & (bits[1:len(cols)] @ ((cols[1:]-cols[:-1])==1)))
        hu, vu = hr[j] & (bits[rj[i]]-2*bits[ri[i]]), vr[i] & (bits[cj[j]]-2*bits[ci[j]])''')
s=replace(s,'''              & (hp[rj[i]-1,j]-hp[ri[i],j] <= int(relaxed))
              & (vp[i,cj[j]-1]-vp[i,ci[j]] <= int(relaxed)))''', '''              & ((hu & (hu-int(relaxed))) == 0) & ((vu & (vu-int(relaxed))) == 0))''')
(ROOT/'c2_rect_bits.py').write_text(s)
for path in (ROOT/'c2_rect_pack.py',ROOT/'c2_rect_arithmetic.py',ROOT/'c2_rect_bits.py'):
 src=path.read_text();compile(src,path.name,'exec')
 print(path.name,hashlib.sha256(src.encode()).hexdigest(),{n.name:n.end_lineno-n.lineno+1 for n in ast.parse(src).body if isinstance(n,ast.FunctionDef)})
