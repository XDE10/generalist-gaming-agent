import json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path('/workspace/scratch/e877fab8152f');FIXES=ROOT/'repo/collab/r21-02-6pro-review/review-fixes'
sys.path.insert(0,str(FIXES/'tests'))
from runtime_loader import load_notebook,cleanup
ns=load_notebook(ROOT/'repo/collab/r21-07-m2-closed/results/frozen-run-a4e6984/frozen/candidate.ipynb')
rows=[];stats=[];box='';variant=''
ns['_CLOCK']=time.process_time_ns
ns['_BLOCK']=lambda stage,threshold,t:rows.append(dict(box=box,variant=variant,stage=stage,threshold=threshold,cpu_ns=t))
def counts(threshold,hs,vs,ri,rj,ci,cj):
 h=[tuple(v) for v in np.packbits(hs,axis=0).T.tolist()]
 v=[tuple(v) for v in np.packbits(vs,axis=1).tolist()]
 stats.append(dict(box=box,variant=variant,threshold=threshold,rows=len(ri),cols=len(ci),hpatterns=len(set(h)),vpatterns=len(set(v)),edge_pairs=int((hs[ri]&hs[rj]&vs[:,ci]&vs[:,cj]).sum())))
ns['_COUNT']=counts
try:
 for source_path in (FIXES/'patches/r21_07_ui_detector.py',ROOT/'c2_rect_arithmetic.py'):
  variant=source_path.stem;s=source_path.read_text()
  s=s.replace('    def scan(threshold, percent, relaxed):','    def scan(threshold, percent, relaxed):\n        _clock = _CLOCK()')
  for old,stage in [
   ('        rh, cw =','peaks'),
   ('        t, b, l, r =','intervals'),
   ('        hs, vs =','integrals'),
   ('        strong =','validity'),
  ]:
   s=s.replace(old,f"        _BLOCK('{stage}',threshold,_CLOCK()-_clock); _clock = _CLOCK()\n"+old,1)
  s=s.replace('        i, j = i[order], j[order]',"        i, j = i[order], j[order]\n        _BLOCK('ranking',threshold,_CLOCK()-_clock)\n        _COUNT(threshold,hs,vs,ri,rj,ci,cj)",1)
  exec(compile(s,source_path.name+'-blocks','exec'),ns)
  for box in ('small','worst'):
   with np.load(ROOT/'c1-diagnostic'/(box+'-views.npz')) as z:
    for k in z.files:ns['be_ui_candidates'](z[k])
 summary={}
 for box in ('small','worst'):
  summary[box]={}
  for variant in ('r21_07_ui_detector','c2_rect_arithmetic'):
   summary[box][variant]={}
   for stage in ('peaks','intervals','integrals','validity','ranking'):
    a=[r['cpu_ns']/1e3 for r in rows if r['box']==box and r['variant']==variant and r['stage']==stage]
    summary[box][variant][stage]=dict(n=len(a),mean_us=sum(a)/len(a))
 print(json.dumps(summary,indent=2))
 print('PATTERN_SAMPLES',json.dumps(stats[:8]+stats[-8:]))
 (ROOT/'c2-scan-blocks.json').write_text(json.dumps(dict(diagnostic_only=True,summary=summary,stats=stats,rows=rows),indent=2)+'\n')
finally:cleanup(ns)
