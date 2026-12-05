import json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/workspace/scratch/e877fab8152f');F=ROOT/'repo/collab/r21-02-6pro-review/review-fixes';sys.path.insert(0,str(F/'tests'))
from runtime_loader import load_notebook,cleanup
ns=load_notebook(ROOT/'repo/collab/r21-07-m2-closed/results/frozen-run-a4e6984/frozen/candidate.ipynb')
rows=[];box='';frame=0

def record(threshold,cols,rows_,ri,rj,ci,cj,sx,sy,W,H,phase,ii=None,jj=None):
 if threshold!=34:return
 xc=(cols[ci]+cols[cj])*(sx*999)//(2*W);yc=(rows_[ri]+rows_[rj])*(sy*999)//(2*H)
 if ii is not None:xc,yc=xc[jj],yc[ii]
 if len(xc) and len(yc):
  upper=(int(xc.max()-xc.min())//36+1)*(int(yc.max()-yc.min())//36+1)
  rows.append(dict(box=box,frame=frame,phase=phase,upper=upper,nx=len(set(xc.tolist())),ny=len(set(yc.tolist()))))
ns['_CERT']=record
s=(ROOT/'c2_rect_arithmetic.py').read_text()
s=s.replace('        t, b, l, r =',"        _CERT(threshold,cols,rows,ri,rj,ci,cj,sx,sy,W,H,'geometry')\n        t, b, l, r =",1)
s=s.replace('        hr, vr =',"        _CERT(threshold,cols,rows,ri,rj,ci,cj,sx,sy,W,H,'edges',i,j)\n        hr, vr =",1)
exec(s,ns)
try:
 for box in ('small','worst'):
  with np.load(ROOT/'c1-diagnostic'/(box+'-views.npz')) as z:
   for frame,k in enumerate(z.files):ns['be_ui_candidates'](z[k])
 print(json.dumps(rows,indent=2))
 (ROOT/'c2-strict-certificate-counts.json').write_text(json.dumps(rows,indent=2)+'\n')
finally:cleanup(ns)
