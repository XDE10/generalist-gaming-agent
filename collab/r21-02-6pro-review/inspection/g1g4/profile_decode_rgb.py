"""Local full-resolution decoder/copy attribution, not an acceptance run."""
import ast,cProfile,hashlib,io,json,pstats
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[2]
s=(R/'frozen-source/eyes-r4/verify_r4.py').read_text();node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='make_boxes')
g={'np':np,'Image':Image,'ImageDraw':ImageDraw,'RNG':np.random.default_rng(7)};exec(compile(ast.Module(body=[node],type_ignores=[]),'original_boxes','exec'),g)
f=io.BytesIO();g['make_boxes']()['worst']['image'].save(f,format='JPEG',quality=85);raw=f.getvalue()
def original(raw):return Image.open(io.BytesIO(raw)).convert('RGB')
def exact_proposal(raw):
 image=Image.open(io.BytesIO(raw))
 if image.mode=='RGB':
  image.load()
  return image
 return image.convert('RGB')
assert np.array_equal(np.asarray(original(raw)),np.asarray(exact_proposal(raw)))
out={'scope':'20 local decode calls per implementation, cProfile costs not gate statistics','raw_sha256':hashlib.sha256(raw).hexdigest(),'profiles':{}}
for name,fn in (('original',original),('exact_proposal',exact_proposal)):
 for _ in range(3):fn(raw).close()
 p=cProfile.Profile();p.enable()
 for _ in range(20):fn(raw).close()
 p.disable();st=pstats.Stats(p)
 rows=[{'function':k[2],'calls':v[1],'self_ms':v[2]*1000,'cumulative_ms':v[3]*1000} for k,v in st.stats.items()]
 rows.sort(key=lambda x:-x['cumulative_ms']);out['profiles'][name]={'total_ms':st.total_tt*1000,'functions':rows}
 print(name,json.dumps(rows[:10]))
(R/'inspection/g1g4/local-decode-profile.json').write_text(json.dumps(out,indent=2)+'\n')
