import ast,hashlib
from pathlib import Path
root=Path('/workspace/scratch/e877fab8152f')
for stem in ('labels','arithmetic'):
 source=(root/('c2_rect_'+stem+'.py')).read_text()
 source=source.replace('    def scan(threshold, percent, relaxed):\n','    scan_cache = []\n    def scan(threshold, percent, relaxed):\n',1)
 start=source.index('        pr, pc = ev.sum(1), eh.sum(0)\n')
 end=source.index('        hs, vs = 100*hc >= percent*width, 100*vc >= percent*height\n',start)
 prep=source[start:end]
 names='rows, cols, ri, rj, ci, cj, t, b, l, r, width, height, hc, vc'
 source=source[:start]+('        if scan_cache and _BENP.array_equal(ev,scan_cache[0]) and _BENP.array_equal(eh,scan_cache[1]):\n'
     '            '+names+' = scan_cache[2:]\n'
     '        else:\n'+''.join('    '+line if line.strip() else line for line in prep.splitlines(keepends=True))+
     '            scan_cache[:] = [ev, eh, '+names+']\n')+source[end:]
 path=root/('c2_rect_'+stem+'_reuse.py');path.write_text(source)
 tree=ast.parse(source);compile(source,path.name,'exec')
 print(path.name,hashlib.sha256(path.read_bytes()).hexdigest(),[(n.name,n.end_lineno-n.lineno+1) for n in tree.body if isinstance(n,ast.FunctionDef)])
