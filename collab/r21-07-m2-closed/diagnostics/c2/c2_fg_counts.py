import json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/workspace/scratch/e877fab8152f');FIXES=ROOT/'repo/collab/r21-02-6pro-review/review-fixes'
sys.path.insert(0,str(FIXES/'tests'))
from runtime_loader import load_notebook,cleanup
ns=load_notebook(ROOT/'repo/collab/r21-07-m2-closed/results/frozen-run-a4e6984/frozen/candidate.ipynb')
scope=dict(ns);exec(compile((ROOT/'c2_rect_labels.py').read_text(),'variant','exec'),scope)
orig=scope['_be_foreground_components'];rows=[];position={}
def collect(mask):
 y,x=mask.nonzero();C=scope['CTL_CELL'];cy,cx=y//C,x//C
 cells=set(zip(cy.tolist(),cx.tolist()))
 out=orig(mask)
 xmin,xmax=(int(cx.min()),int(cx.max())) if len(cx) else (0,0)
 ymin,ymax=(int(cy.min()),int(cy.max())) if len(cy) else (0,0)
 full=len(cells)==(xmax-xmin+1)*(ymax-ymin+1)
 boundw=int(max(1,C*(xmax-xmin)-C+2)*(1000./mask.shape[1]))
 boundh=int(max(1,C*(ymax-ymin)-C+2)*(1000./mask.shape[0]))
 rows.append(dict(position,shape=list(mask.shape),pixels=len(y),cells=len(cells),bbox=[xmin,ymin,xmax,ymax],filled_rectangle=full,width_lower=boundw,height_lower=boundh,certified=full and (boundw>520 or boundh>480),blobs=[dict(w=b.w,h=b.h,n=b.n) for b in out]))
 return out
scope['_be_foreground_components']=collect
try:
 for box in ('small','worst'):
  with np.load(ROOT/'c1-diagnostic'/(box+'-views.npz')) as z:
   for i,k in enumerate(z.files):
    position=dict(box=box,frame=i)
    scope['be_ui_candidates'](z[k])
 (ROOT/'c2-fg-counts.json').write_text(json.dumps(rows,indent=2)+'\n')
 print(json.dumps(dict(frames=len(rows),certified=sum(r['certified'] for r in rows),examples=rows[:3]),indent=2))
finally:cleanup(ns)
