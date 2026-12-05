"""Exact reduction prototype and diagnostic only, never acceptance timing."""
import time, json
from pathlib import Path
import numpy as np
from PIL import Image

def finish(s,n):
    multiplier=int(np.float32(2.**24)/np.float32(n))
    return (((s+n//2)*multiplier)>>24).astype(np.uint8)

def reduce_rgb(a,f,method):
 h,w=a.shape[:2];oh,ow=h//f,w//f
 out=np.empty(((h+f-1)//f,(w+f-1)//f,3),np.uint8)
 if oh and ow:
  v=a[:oh*f,:ow*f].reshape(oh,f,ow,f,3)
  if method=='einsum':s=np.einsum('aibjc->abc',v,dtype=np.uint32,casting='unsafe',optimize=False)
  elif method=='sum2':s=v.sum(axis=1,dtype=np.uint32).sum(axis=2,dtype=np.uint32)
  elif method=='sum2u16':s=v.sum(axis=1,dtype=np.uint16).sum(axis=2,dtype=np.uint32)
  elif method=='sumtuple':s=v.sum(axis=(1,3),dtype=np.uint32)
  out[:oh,:ow]=finish(s,f*f)
 if w%f and oh:
  s=a[:oh*f,ow*f:].reshape(oh,f,w%f,3).sum(axis=(1,2),dtype=np.uint32)
  out[:oh,ow]=finish(s,f*(w%f))
 if h%f and ow:
  s=a[oh*f:,:ow*f].reshape(h%f,ow,f,3).sum(axis=(0,2),dtype=np.uint32)
  out[oh,:ow]=finish(s,(h%f)*f)
 if h%f and w%f:out[oh,ow]=finish(a[oh*f:,ow*f:].sum(axis=(0,1),dtype=np.uint32),(h%f)*(w%f))
 return out

result=[]
for h,w in ((1080,1920),(1081,1919),(240,320),(540,960)):
 a=np.random.default_rng(12).integers(0,256,(h,w,3),dtype=np.uint8);im=Image.fromarray(a);f=min(h,w)//80
 expected=np.asarray(im.reduce(f))
 funcs={'PIL':lambda:np.asarray(im.reduce(f))}
 for name in ('einsum','sum2','sum2u16','sumtuple'):funcs[name]=lambda name=name:reduce_rgb(a,f,name)
 for name,fn in funcs.items():
  got=fn();times=[]
  for _ in range(12):
   start=time.perf_counter_ns();v=fn();times.append((time.perf_counter_ns()-start)/1e6)
  row={'shape':[h,w],'factor':f,'method':name,'equal':bool(np.array_equal(got,expected)),'difference':int(np.count_nonzero(got!=expected)), 'p50':float(np.median(times)),'p95':float(np.percentile(times,95))};result.append(row);print(row,flush=True)
Path('c2_reduce_probe.json').write_text(json.dumps(result,indent=2))
