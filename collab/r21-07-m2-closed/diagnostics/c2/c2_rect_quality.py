"""Scratch C1-to-C2 functional evidence; no performance or release claim."""
import hashlib,json,sys,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path('/workspace/scratch/e877fab8152f');FIXES=ROOT/'repo/collab/r21-02-6pro-review/review-fixes'
sys.path[:0]=[str(FIXES),str(FIXES/'tests')]
from runtime_loader import load_notebook,cleanup
from benchmark_r21_07 import admitted_frames,ui68_frame
import test_r21_m2_properties as m2
import test_r21_07_invariants as inv
from test_g23 import strict_fastpath_and_cache,low_contrast,internal_lines_and_bounds
source=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'c2_rect_index.py')
mode=sys.argv[2] if len(sys.argv)>2 else 'diff'
frozen=ROOT/'repo/collab/r21-07-m2-closed/results/frozen-run-a4e6984/frozen/candidate.ipynb'
old,new=load_notebook(frozen),load_notebook(frozen)
exec(compile(source.read_text(),source.name,'exec'),new)
report=dict(diagnostic_only=True,release_evidence_eligible=False,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),baseline_notebook_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),mode=mode,cases=[])
def run(name,fn):
 try:
  detail=fn();report['cases'].append(dict(name=name,status='PASS',details=detail));print(name,'PASS',flush=True)
 except Exception as exc:
  report['cases'].append(dict(name=name,status='FAIL',error=repr(exc),traceback=traceback.format_exc()));print(name,'FAIL',traceback.format_exc(),flush=True)
def differential():
 n=0
 for case in range(1000):
  rng=np.random.default_rng(621075500+case)
  h,w=(int(rng.integers(3,241)),int(rng.integers(3,321)))
  bg=int(rng.integers(0,190));pixels=np.full((h,w,3),bg,np.int16)
  for k in range(int(rng.integers(0,9))):
   x0,x1=sorted(rng.integers(0,w,2));y0,y1=sorted(rng.integers(0,h,2))
   pixels[y0:y1,x0:x1]=rng.integers(0,256,3)
  if case%7==0:pixels=rng.integers(0,256,(h,w,3),dtype=np.int16)
  if case%5==0:pixels=pixels.astype(np.float32)+rng.random((h,w,3))*.5
  elif case%3==0:pixels=pixels.astype(np.uint8)
  expected=old['be_ui_candidates'](pixels);actual=new['be_ui_candidates'](pixels)
  if actual!=expected:raise AssertionError(('synthetic candidate mismatch',case,pixels.shape,actual,expected))
  n+=1
 for box in ('small','worst'):
  with np.load(ROOT/'c1-diagnostic'/(box+'-views.npz')) as z:
   for key in z.files:
    pixels=z[key];expected=old['be_ui_candidates'](pixels);actual=new['be_ui_candidates'](pixels)
    if actual!=expected:raise AssertionError(('dynamic mismatch',box,key,actual,expected))
    n+=1
 return {'exact_frames':n}
def admitted():
 rows=[]
 for row in admitted_frames(ROOT/'repo/collab/r21-07-m2-closed/handoff'):
  expected=ui68_frame(old,{'crop_enabled':True},row);actual=ui68_frame(new,{'crop_enabled':True},row)
  if actual!=expected:raise AssertionError(('admitted mismatch',row['asset_id'],actual,expected))
  rows.append(dict(asset_id=row['asset_id'],count=actual['candidate_count'],sha256=row['sha256']))
 return dict(rows=rows,zero=sum(r['count']==0 for r in rows))
try:
 if mode=='diff':
  run('whole_detector_1080_fixed_seed_and_dynamic_byte_equality',differential)
  run('all68_manifest_bound_full_production_chain_byte_equality',admitted)
  for name,fn in [('strict',strict_fastpath_and_cache),('low_contrast',low_contrast),('internal',internal_lines_and_bounds)]:run('g23_'+name,lambda f=fn:f(new))
 elif mode=='invariants':
  tests=[('exact_evidence_pixels_and_thresholds',lambda:inv.evidence_exact(old,new,200)),
   ('ledger_values_immutable_snapshot_ownership',lambda:inv.snapshots_exact(old,new,200)),
   ('cache_shape_dtype_and_byte_equivalence',lambda:inv.cache_contract(new,200)),
   ('cooling_controller_coach_and_compiler_coordinates',lambda:inv.coordinate_consumers(new,200)),
   ('sparse_grid_adjacency_and_translation',lambda:inv.sparse_adjacency(new,200)),
   ('pair_and_shop_bounded_liveness',lambda:inv.cycle_liveness(new,200)),
   ('local_rectangles_full_extent_and_projection_interference',lambda:inv.rectangle_projection_geometry(new,200)),
   ('foreground_components_all_fields_ties_and_no_row_wrap',lambda:inv.foreground_components_exact(old,new,200))]
  for name,fn in tests:run(name,fn)
 elif mode.startswith('m2'):
  part=int(mode[2:]);selection=range(part*4,min(len(m2.FAMILIES),(part+1)*4))
  for family_index in selection:
   name,fn=m2.FAMILIES[family_index]
   def family(fn=fn,fi=family_index):
    records=[]
    for i in range(200):
     seed=m2.SEED+fi*10000+i;records.append(dict(seed=seed,details=fn(new,np.random.default_rng(seed),i)))
    return dict(trials=200,records=records)
   run(name,family)
 else:raise ValueError(mode)
finally:
 cleanup(old);cleanup(new)
 report['status']='PASS' if all(r['status']=='PASS' for r in report['cases']) else 'FAIL'
 path=ROOT/(source.stem+'-'+mode+'-quality.json');path.write_text(json.dumps(report,indent=2)+'\n')
 print(report['status'],str(path),flush=True)
raise SystemExit(report['status']!='PASS')
