import sys,time,json,ast
from pathlib import Path
import numpy as np
from PIL import Image
R=Path('/workspace/scratch/3dadeb32525d/gga-r21/collab/r21-02-6pro-review/review-fixes')
sys.path.insert(0,str(R/'tests'));sys.path.insert(0,str(R))
from runtime_loader import load_notebook,cleanup
from benchmark_r21 import generated_raw
N=R.parent/'inspection/r21-ultimate/hotpath-integration-2/entry.ipynb'
ns=load_notebook(N)
source=''.join(json.loads(N.read_bytes())['cells'][13]['source'])
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='ctl_view')
body=ast.get_source_segment(source,node)
by='''    best = row_max[:, 0, :].copy()
    by = _np.zeros(best.shape, dtype=_np.intp)
    for i in range(1,k):
        candidate = row_max[:, i, :]
        _np.copyto(by, i, where=candidate > best)
        _np.maximum(best, candidate, out=best)'''
bx='''    yy = row*k + by
    xx0 = col*k
    best = d[yy, xx0]
    bx = _np.zeros(best.shape, dtype=_np.intp)
    for j in range(1,k):
        candidate = d[yy, xx0+j]
        _np.copyto(bx, j, where=candidate > best)
        _np.maximum(best, candidate, out=best)'''
variants={'base':body,'by_loop':body.replace('    by = row_max.argmax(1)',by),
          'both_loop':body.replace('    by = row_max.argmax(1)',by).replace('    bx = b4[row, by, col, :].argmax(2)',bx)}
fns={}
for name,s in variants.items():
    target=dict(ns);exec(s,target);fns[name]=target['ctl_view']
rng=np.random.default_rng(21061205)
for i in range(220):
    h,w=int(rng.integers(17,700)),int(rng.integers(17,1100))
    a=rng.integers(0,256,(h,w,3),dtype=np.uint8)
    if i%3==0:a[:]=rng.integers(0,256,3,dtype=np.uint8);a[h//3,:,i%3]=255
    frame=Image.fromarray(a)
    crop=None if i%2 else (int(w*.07),int(h*.11),int(w*.95),int(h*.91))
    want=fns['base'](frame,crop)
    for name,fn in fns.items():
        if not np.array_equal(want,fn(frame,crop)):raise RuntimeError((name,i))
results={}
for box,shape in [('small',(320,240)),('worst',(1920,1080))]:
    frame=ns['_decode_rgb'](generated_raw(box,2011,Image.new('RGB',shape)))
    ns['_frame_rgb'](frame)
    vals={n:[] for n in fns}
    for i in range(45):
        for name,fn in fns.items():
            frame._r21_ctl_views={}
            t=time.perf_counter_ns();fn(frame);d=time.perf_counter_ns()-t
            if i>=5:vals[name].append(d)
    results[box]={name:{'p50_ms':float(np.median(v))/1e6,'p95_ms':sorted(v)[int(.95*len(v))-1]/1e6,'raw_ns':v} for name,v in vals.items()}
Path('/workspace/scratch/3dadeb32525d/argmax_probe.json').write_text(json.dumps({'equivalent_views':220,'profiles':results},indent=2))
print(json.dumps({box:{name:{k:v for k,v in d.items() if k!='raw_ns'} for name,d in data.items()} for box,data in results.items()},indent=2))
cleanup(ns)
