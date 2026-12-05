import ast,hashlib
from pathlib import Path
root=Path('/workspace/scratch/e877fab8152f')
for stem in ('labels','arithmetic'):
 source=(root/('c2_rect_'+stem+'.py')).read_text()
 old='        rows, cols = rows[pr[rows]>0]+1, cols[pc[cols]>0]+1\n'
 new=('        min_width = max(3,(32*W+sx*999-1)//(sx*999))+1\n'
      '        min_height = max(3,(22*H+sy*999-1)//(sy*999))+1\n'
      '        rows, cols = rows[pr[rows]>=(percent*min_width+99)//100]+1, cols[pc[cols]>=(percent*min_height+99)//100]+1\n')
 assert source.count(old)==1
 source=source.replace(old,new)
 path=root/('c2_rect_'+stem+'_support.py');path.write_text(source)
 tree=ast.parse(source);compile(source,path.name,'exec')
 print(path.name,hashlib.sha256(path.read_bytes()).hexdigest(),[(n.name,n.end_lineno-n.lineno+1) for n in tree.body if isinstance(n,ast.FunctionDef)])
