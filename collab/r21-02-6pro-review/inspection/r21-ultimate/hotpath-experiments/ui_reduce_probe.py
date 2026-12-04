"""Exact UI edge reuse and integer box-resampling experiments."""
import sys,io,json,time,ast,collections
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path('/workspace/scratch/3dadeb32525d/gga-r21/collab/r21-02-6pro-review')
sys.path.insert(0,str(ROOT/'review-fixes/tests'))
from runtime_loader import load_notebook,cleanup


def reduce_numpy(a,k,variant='loop'):
    h,w=a.shape[:2];h2=h//k*k
    vertical=a[:h2].reshape(h//k,k,w,3).sum(axis=1,dtype=np.uint16 if k<=256 else np.uint32)
    if h2<h:
        vertical=np.concatenate((vertical,a[h2:].sum(axis=0,dtype=vertical.dtype)[None]),axis=0)
    if variant=='reduceat':
        summed=np.add.reduceat(vertical,np.arange(0,w,k),axis=1,dtype=np.uint32)
    elif variant=='einsum':
        w2=w//k*k
        summed=np.einsum('hwkc->hwc',vertical[:,:w2].reshape(vertical.shape[0],w//k,k,3),dtype=np.uint32)
        if w2<w:
            summed=np.concatenate((summed,vertical[:,w2:].sum(axis=1,dtype=np.uint32)[:,None]),axis=1)
    else:
        summed=np.zeros((vertical.shape[0],-(-w//k),3),np.uint32)
        for j in range(k):
            part=vertical[:,j::k];summed[:,:part.shape[1]]+=part
    ys=np.full(vertical.shape[0],k,np.uint32);xs=np.full(summed.shape[1],k,np.uint32)
    ys[-1]=h-k*(len(ys)-1);xs[-1]=w-k*(len(xs)-1)
    areas=ys[:,None]*xs[None,:]
    return ((summed+areas[...,None]//2)//areas[...,None]).astype(np.uint8)


def timed(fn,repeat=60):
    values=[]
    for i in range(repeat+5):
        start=time.perf_counter_ns();fn();elapsed=time.perf_counter_ns()-start
        if i>=5:values.append(elapsed)
    return dict(p50_ms=float(np.median(values))/1e6,p95_ms=sorted(values)[int(.95*len(values))-1]/1e6,raw_ns=values)


def main():
    notebook=ROOT/'inspection/r21-ultimate/hotpath-integration-2/entry.ipynb'
    ns=load_notebook(notebook)
    code=''.join(json.loads(notebook.read_text())['cells'][13]['source'])
    node=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='be_ui_candidates')
    old=ast.get_source_segment(code,node)
    source=old.replace('    result, seen = [], set()',
       '''    result, seen = [], set()
    vertical = _rgb_abs_max(rgb[1:], rgb[:-1])
    horizontal = _rgb_abs_max(rgb[:, 1:], rgb[:, :-1])''').replace(
       '_BENP.max(_BENP.abs(rgb[1:]-rgb[:-1]), axis=2) > threshold','vertical > threshold').replace(
       '_BENP.max(_BENP.abs(rgb[:,1:]-rgb[:,:-1]), axis=2) > threshold','horizontal > threshold')
    ns_opt=dict(ns);exec(source,ns_opt)
    rng=np.random.default_rng(21022029);ui_matches=reduce_matches=0;reduce_error=[]
    for i in range(240):
        h,w=int(rng.integers(20,250)),int(rng.integers(20,400))
        a=rng.integers(0,256,(h,w,3),dtype=np.uint8)
        if i%3==0:
            a[:]=rng.integers(0,255,3)
            for _ in range(20):
                y,x=int(rng.integers(h-2)),int(rng.integers(w-2))
                a[y:y+int(rng.integers(1,50)),x:x+int(rng.integers(1,80))]=rng.integers(0,255,3)
        view=a.astype(np.int16)
        if ns['be_ui_candidates'](view)!=ns_opt['be_ui_candidates'](view):raise RuntimeError(('UI drift',i))
        ui_matches+=1
        k=int(rng.integers(1,18));want=np.asarray(Image.fromarray(a).reduce(k));got=reduce_numpy(a,k)
        mismatches=int(np.count_nonzero(want!=got))
        if mismatches:reduce_error.append(dict(trial=i,shape=[h,w],k=k,mismatches=mismatches,max_error=int(np.abs(want.astype(int)-got).max())))
        else:reduce_matches+=1
    a=rng.integers(0,256,(1080,1920,3),dtype=np.uint8);frame=Image.fromarray(a)
    view=ns['ctl_view'](frame)
    profiles={'PIL_reduce13':timed(lambda:frame.reduce(13)),
              'NumPy_vertical_horizontal_loop':timed(lambda:reduce_numpy(a,13)),
              'NumPy_vertical_horizontal_reduceat':timed(lambda:reduce_numpy(a,13,'reduceat')),
              'NumPy_vertical_horizontal_einsum':timed(lambda:reduce_numpy(a,13,'einsum')),
              'original_UI':timed(lambda:ns['be_ui_candidates'](view)),
              'edge_reuse_UI':timed(lambda:ns_opt['be_ui_candidates'](view))}
    result=dict(ui_matches=ui_matches,box_reduce_matches=reduce_matches,box_reduce_drift=reduce_error,
                profiles=profiles,UI_source=source)
    Path('/workspace/scratch/3dadeb32525d/ui_reduce_probe.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({**result,'profiles':{k:{n:v for n,v in d.items() if n!='raw_ns'} for k,d in profiles.items()},'UI_source':'see report'},indent=2))
    cleanup(ns)

if __name__=='__main__':main()
