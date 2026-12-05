"""Diagnostic only: overlap independent CPU evidence work, inside be_observe."""
from pathlib import Path
import sys,io,json,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
ROOT=Path('/workspace/scratch/e877fab8152f');RF=ROOT/'repo/collab/r21-02-6pro-review/review-fixes'
sys.path.insert(0,str(RF));sys.path.insert(0,str(RF/'tests'))
import benchmark_r21_07 as b
from runtime_loader import load_notebook,cleanup
notebook=RF/'eyes-r4-fix/entry.ipynb'
image=Image.fromarray(np.random.default_rng(7).integers(0,256,(1080,1920,3),dtype=np.uint8));buf=io.BytesIO();image.save(buf,format='JPEG',quality=85)
raws=[b.generated_raw('worst',i,image) for i in range(80)]

def install(ns):
 pool=ThreadPoolExecutor(max_workers=4,thread_name_prefix='gga-evidence')
 def observe(self,obs,frame):
  self._be_obs=obs;h=self._be_host;self.ctl_track._be_host=h
  key=tuple(self.fbox) if self.fbox else None
  box=key or (0,0,*frame.size);x0,y0,x1,y1=box
  f=max(1,min(x1-x0,y1-y0)//80);oh=(y1-y0+f-1)//f
  button_future=pool.submit(ns['_be_after_view'],self,obs,frame,{})
  edges=[min(y1,y0+(i*oh//3)*f) for i in range(4)]
  parts=[pool.submit(frame.reduce,f,box=(x0,edges[i],x1,edges[i+1])) for i in range(3) if edges[i]<edges[i+1]]
  hashes=ns['be_frame_hashes'](obs)
  buttons=button_future.result()
  reduced=Image.new('RGB',((x1-x0+f-1)//f,oh));y=0
  for part in parts:
   p=part.result();reduced.paste(p,(0,y));y+=p.height
  pixels=np.asarray(reduced.resize((112,80),Image.Resampling.BILINEAR),dtype=np.int16)
  pixels.flags.writeable=False
  cache=getattr(frame,'_r21_evidence',{})
  if len(cache)>=4:cache={}
  cache[key]=pixels;frame._r21_evidence=cache
  tracker=self.ctl_track;t=tracker.me_track()
  player=(t['blob'].x,t['blob'].y,id(t)) if t and t['seen']==tracker.t else None
  prior_seq=h.result['seq'] if h.result else None
  h.observe(obs,pixels,box,player,tracker.shift,buttons,hashes)
  if h.result and h.result['seq']!=prior_seq:self.ctl_events.append('evidence '+json.dumps(h.result,separators=(',',':')))
 ns['QwenAgent']._be_observe=observe
 return pool

result={}
for arm in ('serial','parallel'):
 ns=load_notebook(notebook);pool=None
 try:
  if arm=='parallel':pool=install(ns)
  wrapper,info=b.prepare(ns,notebook,image,buf.getvalue(),'gameplay_scene_skipped')
  rows=[]
  for i,raw in enumerate(raws):
   row=b.perception(ns,wrapper,b.sample_obs(raw,32+4*i,info),cycles=False)
   h=wrapper.gemma._be_host
   row['evidence_sha']=b.sha(h.previous[1].tobytes())
   row['buttons']=h.buttons;row['hashes']=dict(h._hashes)
   rows.append(row)
  result[arm]=rows
  print(arm,{k:(float(np.median([r['stage_ns'][k] for r in rows])),float(np.percentile([r['stage_ns'][k] for r in rows],95))) for k in ('evidence_ui',)},flush=True)
 finally:
  if pool:pool.shutdown()
  cleanup(ns)
for i,(a,z) in enumerate(zip(result['serial'],result['parallel'])):
 for k in ('evidence_sha','buttons','hashes'):
  if a[k]!=z[k]:raise RuntimeError(('mismatch',i,k))
print('80 exact evidence/buttons/hash state and zero cache hits',sum(r['ui_cache_hit'] for r in result['parallel']))
(ROOT/'c2_evidence_parallel_probe_v2.json').write_text(json.dumps({'scope':'diagnostic only; current C1 detector; actual full be_observe CPU wall boundary','rows':result},indent=2))
