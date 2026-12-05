"""One brief, rotated, process-CPU diagnostic. Never release timing evidence."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path('/workspace/scratch/e877fab8152f');FIXES=ROOT/'repo/collab/r21-02-6pro-review/review-fixes'
sys.path.insert(0,str(FIXES/'tests'))
from runtime_loader import load_notebook,cleanup
base_path=FIXES/'patches/r21_07_ui_detector.py'
names=sys.argv[1:] or ['pack','arithmetic','bits']
paths=[base_path]+[ROOT/('c2_rect_'+name+'.py') for name in names]
ns=load_notebook(ROOT/'repo/collab/r21-07-m2-closed/results/frozen-run-a4e6984/frozen/candidate.ipynb')
contexts=[];rows=[];diffs=[]
for path in paths:
 scope=dict(ns);exec(compile(path.read_text(),path.name,'exec'),scope);contexts.append(scope)
views={}
for box in ('small','worst'):
 with np.load(ROOT/'c1-diagnostic'/(box+'-views.npz')) as z:views[box]=[z[k] for k in z.files]
try:
 for box,items in views.items():
  for i,pixels in enumerate(items):
   outputs=[]
   for offset in range(len(paths)):
    k=(i+offset)%len(paths);start=time.process_time_ns();out=contexts[k]['be_ui_candidates'](pixels);elapsed=time.process_time_ns()-start
    rows.append(dict(box=box,variant=paths[k].stem,frame=i,cpu_ns=elapsed,count=len(out)))
    outputs.append((k,out))
   outputs.sort()
   for k,out in outputs[1:]:
    if out!=outputs[0][1]:diffs.append(dict(box=box,frame=i,variant=paths[k].stem,baseline=outputs[0][1],actual=out))
 summary={}
 for box in views:
  summary[box]={}
  for p in paths:
   times=sorted(r['cpu_ns']/1e6 for r in rows if r['box']==box and r['variant']==p.stem)
   summary[box][p.stem]=dict(n=len(times),mean_ms=sum(times)/len(times),median_ms=(times[(len(times)-1)//2]+times[len(times)//2])/2)
 report=dict(diagnostic_only=True,release_evidence_eligible=False,baseline_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),sources={p.stem:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},summary=summary,differences=diffs,rows=rows)
 (ROOT/('c2-rect-'+names[-1]+'-diagnostic.json')).write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(summary=summary,differences=diffs),indent=2))
finally:cleanup(ns)
