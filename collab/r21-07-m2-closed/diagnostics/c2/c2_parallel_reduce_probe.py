"""Parallel exact Pillow reductions diagnostic; no production installation."""
from concurrent.futures import ThreadPoolExecutor
import io,time,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image

pool=ThreadPoolExecutor(max_workers=5)
def split_reduce(im,f,count):
 w,h=im.size;rows=(h+f-1)//f
 bounds=[min(h,(i*rows//count)*f) for i in range(count+1)]
 work=[pool.submit(im.reduce,f,box=(0,bounds[i],w,bounds[i+1])) for i in range(count) if bounds[i]<bounds[i+1]]
 parts=[x.result() for x in work]
 out=Image.new('RGB',((w+f-1)//f,rows));y=0
 for part in parts:out.paste(part,(0,y));y+=part.height
 return out

a=np.random.default_rng(21).integers(0,256,(1080,1920,3),dtype=np.uint8)
im=Image.fromarray(a);buf=io.BytesIO();im.save(buf,format='JPEG',quality=85);raw=buf.getvalue();expected=np.asarray(im.reduce(13))
rows=[]
try:
 for n in (1,2,3,4):
  times=[];both=[];cpus=[]
  for i in range(50):
   start=time.perf_counter_ns();cpu=time.process_time_ns();out=split_reduce(im,13,n) if n>1 else im.reduce(13)
   times.append((time.perf_counter_ns()-start)/1e6);cpus.append((time.process_time_ns()-cpu)/1e6)
   start=time.perf_counter_ns();hf=pool.submit(hashlib.sha256,raw);out=split_reduce(im,13,n) if n>1 else im.reduce(13);hf.result()
   both.append((time.perf_counter_ns()-start)/1e6)
  row={'workers_reduce':n,'identical':bool(np.array_equal(np.asarray(out),expected)),'reduce_p50':float(np.median(times)),'reduce_p95':float(np.percentile(times,95)),'cpu_p50':float(np.median(cpus)),'reduce_and_sha_p50':float(np.median(both)),'reduce_and_sha_p95':float(np.percentile(both,95))};rows.append(row);print(row,flush=True)
finally:pool.shutdown()
Path('c2_parallel_reduce_probe.json').write_text(json.dumps(rows,indent=2))
