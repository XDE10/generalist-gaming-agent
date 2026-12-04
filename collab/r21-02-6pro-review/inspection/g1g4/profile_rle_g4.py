"""Local cProfile of actual crop/view/tracker only; not a paired gate run."""
import ast,cProfile,hashlib,io,json,pstats,sys,time,platform
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'review-fixes/tests'))
from runtime_loader import load_notebook,new_agent,cleanup
NB=ROOT/'inspection/g1g4/structural-v2-prototype.ipynb'
assert hashlib.sha256(NB.read_bytes()).hexdigest()=='aacdf91819064efdc1575101fec80f3555acf26bc8e22d46930b3eef43bd3b27'
legacy=(ROOT/'frozen-source/eyes-r4/verify_r4.py').read_text()
node=next(n for n in ast.parse(legacy).body if isinstance(n,ast.FunctionDef) and n.name=='make_boxes')
g={'np':np,'Image':Image,'ImageDraw':ImageDraw,'RNG':np.random.default_rng(7)}
exec(compile(ast.Module(body=[node],type_ignores=[]),'frozen_make_boxes','exec'),g)
OUT=ROOT/'inspection/g1g4/local-profile-rle';OUT.mkdir(exist_ok=False)
result={'scope':'Local cProfile UNATTESTED structural prototype plus explicit RLE override; same 32 warmup+20 calls as 7eb, not full paired benchmark or acceptance statistics','candidate_sha256':hashlib.sha256(NB.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'python':platform.python_version(),'numpy':np.__version__,'profiles':{}}
for name,spec in g['make_boxes']().items():
 ns=load_notebook(NB);proposal=ROOT/'inspection/g1g4/ctl_blobs_rle_proposal.py';exec(compile(proposal.read_text(),str(proposal),'exec'),ns);result['override_sha256']=hashlib.sha256(proposal.read_bytes()).hexdigest();a,info=new_agent(ns,start=0);q=a.gemma;ns['CROP']=True
 f=io.BytesIO();spec['image'].save(f,format='JPEG',quality=85);raw=f.getvalue();frame=Image.open(io.BytesIO(raw)).convert('RGB');W,H=frame.size
 def step(i):
  q._update_crop(frame,W,H)
  q.ctl_vnow=ns['ctl_view'](frame,q.fbox)
  q.ctl_track.update(q.ctl_vnow,i*.2,None,scene_change=False)
 try:
  for i in range(32):step(i)
  profiler=cProfile.Profile();profiler.enable()
  for i in range(32,52):step(i)
  profiler.disable();profiler.dump_stats(str(OUT/(name+'.pstats')))
  stream=io.StringIO();ps=pstats.Stats(profiler,stream=stream);ps.sort_stats('cumulative').print_stats(30);(OUT/(name+'.txt')).write_text(stream.getvalue())
  rows=[]
  for (file,line,func),(cc,nc,tt,ct,callers) in ps.stats.items():
   rows.append(dict(file=file,line=line,function=func,primitive_calls=cc,total_calls=nc,self_seconds=tt,cumulative_seconds=ct))
  rows.sort(key=lambda x:-x['cumulative_seconds'])
  result['profiles'][name]={'view_shape':list(q.ctl_vnow.shape),'crop':q.fbox,'tracks':len(q.ctl_track.tracks),'static_fraction':float(q.ctl_track.static_mask().mean()),'total_profile_seconds':ps.total_tt,'top_cumulative':rows[:35],'all_functions':rows}
  print(name,json.dumps(result['profiles'][name]['top_cumulative'][:14]),flush=True)
 finally:cleanup(ns)
(OUT/'profile.json').write_text(json.dumps(result,indent=2)+'\n')
