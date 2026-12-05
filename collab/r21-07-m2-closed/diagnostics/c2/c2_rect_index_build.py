import ast,hashlib
from pathlib import Path
root=Path('/workspace/scratch/e877fab8152f')
source=(root/'c2_rect_labels_support.py').read_text()
old='''        t, b, l, r = rows[ri,None], rows[rj,None], cols[None,ci], cols[None,cj]
        iv = _BENP.empty((len(rows), sw+1), dtype=_BENP.int16); iv[:,0] = 0
        ev[rows-1].cumsum(axis=1, out=iv[:,1:])
        ih = _BENP.empty((sh+1, len(cols)), dtype=_BENP.int16); ih[0] = 0
        eh[:,cols-1].cumsum(axis=0, out=ih[1:])
        width, height = r-l+1, b-t+1
        hc = iv[:,r[0]+1]-iv[:,l[0]]
        vc = ih[b[:,0]+1]-ih[t[:,0]]
        hs, vs = 100*hc >= percent*width, 100*vc >= percent*height
'''
new='''        t, b, l, r = rows[ri], rows[rj], cols[ci], cols[cj]
        iv = ev[rows-1].cumsum(axis=1, dtype=_BENP.int16)
        ih = eh[:,cols-1].cumsum(axis=0, dtype=_BENP.int16)
        width, height = r-l+1, b-t+1
        hc = iv[:,r]-iv[:,l-1]
        vc = ih[b]-ih[t-1]
        hs, vs = 100*hc >= percent*width, 100*vc >= percent*height[:,None]
'''
assert source.count(old)==1;source=source.replace(old,new)
source=source.replace('dy, dx = height[i,0]-1, width[0,j]-1','dy, dx = height[i]-1, width[j]-1')
source=source.replace('return _BENP.column_stack((cols[ci[j]], rows[ri[i]], cols[cj[j]], rows[rj[i]]))','return _BENP.column_stack((l[j], t[i], r[j], b[i]))')
source=source.replace('b = tuple(map(int, boxes[i]))','b = tuple(boxes[i].tolist())')
source=source.replace('return tuple(dedup(second + blobs, packed=True))','return tuple(dedup(second + blobs, packed=True)) if blobs else tuple(second)')
path=root/'c2_rect_index.py';path.write_text(source)
tree=ast.parse(source);compile(source,path.name,'exec')
print(path.name,hashlib.sha256(path.read_bytes()).hexdigest(),[(n.name,n.end_lineno-n.lineno+1) for n in tree.body if isinstance(n,ast.FunctionDef)])
