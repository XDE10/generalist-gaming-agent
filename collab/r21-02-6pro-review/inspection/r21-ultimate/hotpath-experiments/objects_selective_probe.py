"""Aggregate only components able to survive the exact original selection."""
import sys
import io
import json
import time
import importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
from objects_run_probe import run_components_adjacent

ROOT=Path('/workspace/scratch/3dadeb32525d/gga-r21/collab/r21-02-6pro-review/review-fixes')
sys.path.insert(0,str(ROOT/'tests'))
from runtime_loader import load_notebook,cleanup


def selective_objects(self,view):
    h,w,_=view.shape
    q=(view>>5).astype(np.int16)
    code=((q[...,0]<<6)|(q[...,1]<<3)|q[...,2]).ravel()
    counts=np.bincount(code,minlength=512)
    total=float(h*w)
    order=[int(c) for c in np.argsort(-counts,kind='stable')[:24] if 3<=counts[c]<=.2*total]
    if not order:return []
    grouped=np.argsort(code,kind='stable')
    ends=np.cumsum(counts); sizes=counts[order];group_ends=np.cumsum(sizes)
    flat=np.concatenate([grouped[ends[c]-counts[c]:ends[c]] for c in order])
    yb,xb=np.divmod(flat,w);colour=np.repeat(np.arange(len(order)),sizes)
    C=4
    cm=np.zeros((len(order),-(-h//C),-(-w//C)),bool)
    cy,cx=yb//C,xb//C;cm[colour,cy,cx]=True
    lab,size=run_components_adjacent(cm)
    lb=lab[colour,cy,cx];cnt=np.bincount(lb,minlength=size+1)
    choices=[];start=0
    keep=np.zeros(size+1,bool)
    for c,end in enumerate(group_ends):
        components=np.unique(lb[start:end]);start=end
        components=components[cnt[components]>=2]
        rank=np.argsort(-cnt[components],kind='stable')
        chosen=components[rank[:12]]
        top_counts=cnt[components[rank[:13]]]
        if len(top_counts)>1 and (top_counts[1:]==top_counts[:-1]).any():
            ys,xs=np.nonzero(cm[c])
            seeds=np.asarray(list(set(zip(ys.tolist(),xs.tolist()))),dtype=np.intp)
            seen=lab[c,seeds[:,0],seeds[:,1]]
            unique,first=np.unique(seen,return_index=True)
            priority=unique[np.argsort(first,kind='stable')]
            chosen=priority[np.argsort(-cnt[priority],kind='stable')]
            chosen=chosen[cnt[chosen]>=2][:12]
        chosen=chosen[cnt[chosen]<=.04*total]
        choices.append(chosen);keep[chosen]=True
    selected=keep[lb];yb,xb,lb=yb[selected],xb[selected],lb[selected]
    sx=np.bincount(lb,weights=xb,minlength=size+1)
    sy=np.bincount(lb,weights=yb,minlength=size+1)
    x0,y0=np.full(size+1,w),np.full(size+1,h)
    x1,y1=np.zeros(size+1,int),np.zeros(size+1,int)
    np.minimum.at(x0,lb,xb);np.minimum.at(y0,lb,yb)
    np.maximum.at(x1,lb,xb);np.maximum.at(y1,lb,yb)
    pixels=view[yb,xb]
    rgb=[np.bincount(lb,weights=pixels[:,j],minlength=size+1) for j in range(3)]
    static=self.static_mask()
    stc=np.bincount(lb,weights=static[yb,xb].astype(np.float64),minlength=size+1) if static is not None else None
    gx,gy=1000./w,1000./h
    out=[]
    for chosen in choices:
        for i in chosen:
            count=int(cnt[i])
            bw,bh=max(1,int((x1[i]-x0[i]+1)*gx)),max(1,int((y1[i]-y0[i]+1)*gy))
            if bw>300 or bh>300:continue
            fields=(int((sx[i]/count+.5)*gx),int((sy[i]/count+.5)*gy),bw,bh,count,
                    int(x0[i]*gx),int(y0[i]*gy),int((x1[i]+1)*gx)-1,int((y1[i]+1)*gy)-1,
                    *(int(v[i]/count) for v in rgb))
            out.append(Blob(*fields,static=bool(stc is not None and stc[i]>=.9*count)))
        if len(out)>=80:break
    return out


def snap(blobs):return [tuple(getattr(b,s) for s in b.__slots__) for b in blobs]


def main():
    global Blob
    ns=load_notebook(Path('/workspace/scratch/3dadeb32525d/contracts-integration-latest/entry.ipynb'),eyes=False)
    module_spec=importlib.util.spec_from_file_location('current_hotpath',ROOT/'patches/r21_hotpath.py')
    patch=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(patch)
    exec(patch.RUNTIME,ns);exec(patch.OBJECTS,ns)
    baseline=ns['_objects']; Blob=ns['Blob']
    rng=np.random.default_rng(21022027)
    views=[]
    for i in range(240):
        h,w=int(rng.integers(9,136)),int(rng.integers(9,241))
        palette=rng.integers(0,256,(int(rng.integers(2,100)),3),dtype=np.int16)
        view=palette[rng.integers(len(palette),size=(h,w))]
        if i%4==0:view[::2]=view[0]
        views.append(view)
    pixels=rng.integers(0,256,(1080,1920,3),dtype=np.uint8)
    out=io.BytesIO();Image.fromarray(pixels).save(out,format='JPEG',quality=85)
    view=ns['ctl_view'](ns['_decode_rgb'](out.getvalue()))
    views.append(view)
    for i,view in enumerate(views):
        tr=ns['CtlTracker']();tr.t=4.0;tr.changed_t=rng.random(view.shape[:2])*5
        reference=snap(baseline(tr,view));tr._r21_object_geometry=None
        actual=snap(selective_objects(tr,view))
        if reference!=actual:raise RuntimeError(('drift',i,reference[:4],actual[:4]))
    ns_runs=dict(ns);ns_runs['_ctl_all_colour_components']=run_components_adjacent
    exec(patch.OBJECTS,ns_runs)
    samples={}
    for name,fn in (('original',baseline),('run_only',ns_runs['_objects']),('selective',selective_objects)):
        tr=ns['CtlTracker']();tr.t=4.;tr.changed_t=np.zeros(view.shape[:2])
        times=[]
        for i in range(65):
            tr._r21_object_geometry=None
            begin=time.perf_counter_ns();fn(tr,view);elapsed=time.perf_counter_ns()-begin
            if i>=5:times.append(elapsed)
        samples[name]=dict(p50_ms=float(np.median(times))/1e6,p95_ms=sorted(times)[int(.95*len(times))-1]/1e6,raw_ns=times)
    result=dict(equivalent_views=len(views),view_shape=view.shape,profiles=samples)
    Path('/workspace/scratch/3dadeb32525d/objects_selective_probe.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({**result,'profiles':{k:{n:v for n,v in d.items() if n!='raw_ns'} for k,d in samples.items()}},indent=2))
    cleanup(ns)


if __name__=='__main__':main()
