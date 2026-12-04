"""Exact tuple-coordinate reuse and component-priority kernel experiments."""
import sys,io,time,json,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path('/workspace/scratch/3dadeb32525d/gga-r21/collab/r21-02-6pro-review/review-fixes')
sys.path.insert(0,str(ROOT/'tests'))
from runtime_loader import load_notebook,cleanup
COORDS={}
def seed_coordinates(mask):
    h,w=mask.shape
    if mask.shape not in COORDS:
        values=np.empty(h*w,dtype=object)
        for i in range(h*w):values[i]=(i//w,i%w)
        COORDS[mask.shape]=values
    return np.asarray(list(set(COORDS[mask.shape][mask.ravel()].tolist())),dtype=np.intp).reshape(-1,2)


def snap(blobs):return [tuple(getattr(b,s) for s in b.__slots__) for b in blobs]


def main():
    ns=load_notebook(Path('/workspace/scratch/3dadeb32525d/contracts-integration-latest/entry.ipynb'),eyes=False)
    spec=importlib.util.spec_from_file_location('hotpath',ROOT/'patches/r21_hotpath.py')
    patch=importlib.util.module_from_spec(spec);spec.loader.exec_module(patch)
    exec(patch.RUNTIME,ns)
    seed_old='''            ys, xs = _np.nonzero(cm[c])
            seeds = _np.asarray(list(set(zip(ys.tolist(),xs.tolist()))), dtype=_np.intp)'''
    seed_new='''            seeds = seed_coordinates(cm[c])'''
    comp_old='''    out, geometry, start = [], [], 0
    for c, end in enumerate(group_ends):
        components = _np.unique(lb[start:end])
        start = end'''
    comp_new='''    out, geometry, start = [], [], 0
    label_base = 1
    for c, end in enumerate(group_ends):
        label_limit = int(lab[c].max()) + 1
        components = _np.flatnonzero(cnt[label_base:label_limit]) + label_base
        label_base = label_limit'''
    prior_old='''            unique, first = _np.unique(seen,return_index=True)
            priority = unique[_np.argsort(first,kind='stable')]
            chosen = priority[_np.argsort(-cnt[priority],kind='stable')]
            chosen = chosen[cnt[chosen]>=2][:12]'''
    prior_new='''            first = _np.full(size+1, seen.size, dtype=_np.int32)
            _np.minimum.at(first, seen, _np.arange(seen.size, dtype=_np.int32))
            chosen = components[_np.lexsort((first[components], -cnt[components]))][:12]'''
    bucket_old='''    grouped = _np.argsort(code, kind='stable')
    ends = _np.cumsum(counts)
    sizes = counts[order]
    group_ends = _np.cumsum(sizes)
    flat = _np.concatenate([grouped[ends[c]-counts[c]:ends[c]] for c in order])
    yb, xb = _np.divmod(flat,w)
    colour = _np.repeat(_np.arange(len(order)), sizes)'''
    bucket_new='''    colour_lut = _np.full(512, -1, dtype=_np.int16)
    colour_lut[order] = _np.arange(len(order), dtype=_np.int16)
    colour_all = colour_lut[code]
    flat = _np.flatnonzero(colour_all >= 0)
    colour = colour_all[flat]
    yb, xb = _np.divmod(flat,w)
    group_ends = range(len(order))'''
    sources={'base':patch.OBJECTS,'seed_only':patch.OBJECTS.replace(seed_old,seed_new),
             'seed_and_components':patch.OBJECTS.replace(seed_old,seed_new).replace(comp_old,comp_new),
             'all_three':patch.OBJECTS.replace(seed_old,seed_new).replace(comp_old,comp_new).replace(prior_old,prior_new),
             'components_only':patch.OBJECTS.replace(comp_old,comp_new),
             'components_and_priority':patch.OBJECTS.replace(comp_old,comp_new).replace(prior_old,prior_new),
             'lut_components_priority':patch.OBJECTS.replace(comp_old,comp_new).replace(prior_old,prior_new).replace(bucket_old,bucket_new)}
    fns={}
    for name,source in sources.items():
        target=dict(ns,seed_coordinates=seed_coordinates);exec(source,target);fns[name]=target['_objects']
    rng=np.random.default_rng(21022028)
    seed_cases=0
    for _ in range(1000):
        shape=(int(rng.integers(1,35)),int(rng.integers(1,61)))
        mask=rng.random(shape)<rng.random();ys,xs=np.nonzero(mask)
        want=np.asarray(list(set(zip(ys.tolist(),xs.tolist()))),dtype=np.intp).reshape(-1,2)
        got=seed_coordinates(mask)
        if not np.array_equal(want,got):raise RuntimeError(('seed iteration drift',shape))
        seed_cases+=1
    views=[]
    for i in range(240):
        h,w=int(rng.integers(9,136)),int(rng.integers(9,241))
        palette=rng.integers(0,256,(int(rng.integers(2,100)),3),dtype=np.int16)
        view=palette[rng.integers(len(palette),size=(h,w))]
        if i%4==0:view[::2]=view[0]
        views.append(view)
    pixels=rng.integers(0,256,(1080,1920,3),dtype=np.uint8)
    out=io.BytesIO();Image.fromarray(pixels).save(out,format='JPEG',quality=85)
    views.append(ns['ctl_view'](ns['_decode_rgb'](out.getvalue())))
    for i,view in enumerate(views):
        tr=ns['CtlTracker']();tr.t=4.;tr.changed_t=rng.random(view.shape[:2])*5
        expected=snap(fns['base'](tr,view))
        for name,fn in fns.items():
            tr._r21_object_geometry=None
            actual=snap(fn(tr,view))
            if actual!=expected:raise RuntimeError(('objects drift',name,i))
    samples={}
    # Interleave candidates so host frequency drift does not favor a later block.
    tr=ns['CtlTracker']();tr.t=4.;tr.changed_t=np.zeros(view.shape[:2])
    for name in fns:samples[name]=[]
    for i in range(85):
        for name,fn in fns.items():
            tr._r21_object_geometry=None
            begin=time.perf_counter_ns();fn(tr,view);elapsed=time.perf_counter_ns()-begin
            if i>=5:samples[name].append(elapsed)
    result=dict(seed_equivalence=seed_cases,objects_equivalence=len(views),profiles={name:dict(p50_ms=float(np.median(vals))/1e6,p95_ms=sorted(vals)[int(.95*len(vals))-1]/1e6,raw_ns=vals) for name,vals in samples.items()})
    Path('/workspace/scratch/3dadeb32525d/objects_seed_probe.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({**result,'profiles':{k:{n:v for n,v in d.items() if n!='raw_ns'} for k,d in result['profiles'].items()}},indent=2))
    cleanup(ns)

if __name__=='__main__':main()
