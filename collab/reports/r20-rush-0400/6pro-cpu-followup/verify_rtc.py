from pathlib import Path
import ast
import hashlib
import json
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
source=Path('D:/Codex/Artifacts/gga-composer-dispatch/6pro-c45f58f/candidates/final/rtc')
before=(source/'agent.py').read_text(encoding='utf-8')
after=(here/'rtc-hotpath.py').read_text(encoding='utf-8')
notebook=json.loads((source/'agent.ipynb').read_bytes())
cell=lambda i: ''.join(notebook['cells'][i]['source']).replace(chr(13),'')
c10,c13,c19=[cell(i) for i in (10,13,19)]
footer='\n\n'+c19
assert after.endswith(footer) and before.endswith(footer)
boot=before[:before.index(c10)]
assert before==boot+c10+'\n\n'+c13+footer and after.startswith(boot)
anchor=c13[:512]
assert after.count(anchor)==1
split=after.index(anchor)
assert after[split-2:split]=='\n\n'
notebook['cells'][10]['source']=after[len(boot):split-2].splitlines(keepends=True)
notebook['cells'][13]['source']=after[split:-len(footer)].splitlines(keepends=True)
assert after==boot+cell(10)+'\n\n'+cell(13)+footer
proof,tail=cell(20).split('\n',1)
meta=ast.literal_eval(proof.split(' = ',1)[1])
meta['arm']='6pro-rtc-local-hotpath'
meta['retained_code_sha256']=[hashlib.sha256(''.join(c['source']).encode()).hexdigest()
                            for c in notebook['cells'][:20] if c['cell_type']=='code']
notebook['cells'][20]['source']=(f'generic_proof = {meta!r}\n'+tail).splitlines(keepends=True)
(here/'rtc-hotpath.ipynb').write_text(json.dumps(notebook,ensure_ascii=False),encoding='utf-8')

def view(text):
    named=next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name=='ctl_view')
    env=dict(_np=np,CTL_SIDE=256)
    exec(compile(ast.Module([named],[]),'<equivalence>','exec'),env)
    return env['ctl_view']
original,changed=view(before),view(after)
rng=np.random.default_rng(42)
samples=0
for width,height in [(1280,720),(401,377),(256,184),(91,127),(1280,960)]:
    frame=Image.fromarray(rng.integers(0,256,(height,width,3),dtype=np.uint8))
    for crop in (None,(17,8,width-3,height-7)):
        assert np.array_equal(original(frame,crop),changed(frame,crop))
        samples+=1
print(dict(exact_ctl_view_equivalence=samples,notebook_changed_cells=[10,13,20]))


