from pathlib import Path
import ast,hashlib
ROOT=Path('/workspace/scratch/e877fab8152f')
base=(ROOT/'c2_rect_arithmetic.py').read_text()
def once(s,a,b):
 if s.count(a)!=1:raise ValueError(a)
 return s.replace(a,b)
s=once(base,'''        i, j = (hs[ri] & hs[rj] & vs[:,ci] & vs[:,cj]).nonzero()
        if not len(i): return []
''','')
s=once(s,'''        dy, dx = height[i,0]-1, width[0,j]-1''', '''        valid = (hs[ri] & hs[rj] & vs[:,ci] & vs[:,cj]
                 & (hp[rj-1]-hp[ri] <= int(relaxed)) & (vp[:,cj-1]-vp[:,ci] <= int(relaxed)))
        i, j = valid.nonzero()
        if not len(i): return []
        dy, dx = height[i,0]-1, width[0,j]-1''')
s=once(s,'''        ok = ((10*nw >= 3*nh) & (2*nw <= 19*nh)
              & (hp[rj[i]-1,j]-hp[ri[i],j] <= int(relaxed))
              & (vp[i,cj[j]-1]-vp[i,ci[j]] <= int(relaxed)))''', '''        ok = (10*nw >= 3*nh) & (2*nw <= 19*nh)''')
(ROOT/'c2_rect_matrix.py').write_text(s)
label=once(s,'''        valid = (hs[ri] & hs[rj] & vs[:,ci] & vs[:,cj]
                 & (hp[rj-1]-hp[ri] <= int(relaxed)) & (vp[:,cj-1]-vp[:,ci] <= int(relaxed)))''', '''        hlow, hhigh = _BENP.where(hs,hp,-16), _BENP.where(hs,hp-hr,16)
        vlow, vhigh = _BENP.where(vs,vp,-16), _BENP.where(vs,vp-vr,16)
        htop, vleft = hlow[ri], vlow[:,ci]
        valid = (hhigh[rj] <= (htop+1 if relaxed else htop)) & (vhigh[:,cj] <= (vleft+1 if relaxed else vleft))''')
(ROOT/'c2_rect_labels.py').write_text(label)
for src,name in ((s,'matrix'),(label,'labels')):
 void=once(src,'''        pr[:-1] *= (ev[:-1] != ev[1:]).any(1); pr[:max(0,hud-1)] = 0
        pc[:-1] *= (eh[:,:-1] != eh[:,1:]).any(0)''', '''        rowcodes = _BENP.ascontiguousarray(ev).view('V%d'%sw).ravel()
        colcodes = _BENP.ascontiguousarray(eh.T).view('V%d'%sh).ravel()
        pr[:-1] *= rowcodes[:-1] != rowcodes[1:]; pr[:max(0,hud-1)] = 0
        pc[:-1] *= colcodes[:-1] != colcodes[1:]''')
 (ROOT/('c2_rect_'+name+'_void.py')).write_text(void)
for name in ('matrix','labels','matrix_void','labels_void'):
 p=ROOT/('c2_rect_'+name+'.py');s=p.read_text();compile(s,p.name,'exec')
 print(p.name,hashlib.sha256(s.encode()).hexdigest(),next(n.end_lineno-n.lineno+1 for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='be_ui_candidates'))
