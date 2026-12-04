"""[提案] Reproducible independent/composed notebook builder, no execution or GPU launch."""
import argparse
import ast
import copy
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FACTORS = {'rtc':('commit1','apply_rtc.py'), 'eyes':('commit2','apply_eyes.py'),
           'modal':('commit3','apply_modal.py')}
FLAGS = ['GGA_RTC_PREFETCH','GGA_BORROWED_EYES_CTL','GGA_DEFEAT_MODAL_HANDOFF']

def digest(b): return hashlib.sha256(b).hexdigest()

def source(nb,i): return ''.join(nb['cells'][i]['source'])

def code(nb): return '\n\n'.join(source(nb,i) for i in (10,13,19))

def build(base, dest, factors):
    before=base.read_bytes(); original=json.loads(before);nb=copy.deepcopy(original)
    # Hooks observe once, then prefetch, then decide. Flags remain independent.
    factors=[k for k in ('eyes','rtc','modal') if k in factors]
    for name in factors:
        directory, filename=FACTORS[name]
        path=HERE/directory/filename
        spec=importlib.util.spec_from_file_location('apply_'+name,path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        nb=module.apply_to_cells(nb)
    proof,tail=source(nb,20).split('\n',1)
    data=ast.literal_eval(proof.split(' = ',1)[1])
    data.update(arm='6pro-independent-'+('-'.join(factors) or 'baseline'),
                source_notebook_sha256=digest(before),factor_flags=FLAGS,
                enabled_by_default=False,
                retained_code_sha256=[digest(''.join(c['source']).encode()) for c in nb['cells'][:20]
                                      if c['cell_type']=='code'])
    nb['cells'][20]['source']=(f'generic_proof = {data!r}\n'+tail).splitlines(keepends=True)
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':
            t=source(nb,i)
            ast.parse(t.split('\n',1)[1] if t.startswith('%%writefile ') else t)
            if 'solvers.dispatch' in t: raise ValueError('Sample routing must be absent')
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'agent.ipynb').write_text(json.dumps(nb,ensure_ascii=False),encoding='utf-8')
    preamble='''from pathlib import Path
import sys, os
sys.path.insert(0, os.environ.get('GGA_O1_DIR', '/content/gga-public-pair/upstream/o1'))
SERVED_MODEL_NAME='flashnext'
FLASH_URL='http://127.0.0.1:8001'
FLASH_PROC=FLASH_ARGS=FLASH_ENV=None
def _flash_healthy(timeout=2):
    import urllib.request
    try:
        with urllib.request.urlopen(FLASH_URL+'/health',timeout=timeout) as r:
            return r.status==200
    except OSError:
        return False
'''
    (dest/'agent.py').write_text(preamble+'\n'+code(nb),encoding='utf-8')
    patch=''.join(difflib.unified_diff(code(original).splitlines(True),code(nb).splitlines(True),
                                     fromfile='a/agent.py',tofile='b/agent.py'))
    (dest/'agent.patch').write_text(patch,encoding='utf-8')
    manifest=dict(evidence_state='提案',source_sha256=digest(before),factors=factors,
                  defaults={k:'0' for k in FLAGS},sample_routing=False,
                  notebook_sha256=digest((dest/'agent.ipynb').read_bytes()),
                  agent_sha256=digest((dest/'agent.py').read_bytes()),
                  tested_source_sha256=digest(code(nb).encode()),
                  changed_cells=[i for i,(a,b) in enumerate(zip(original['cells'],nb['cells'])) if a!=b],
                  score=None,passes_gpu_gate=False)
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--factors',nargs='*',choices=list(FACTORS),default=[])
    a=p.parse_args(); print(json.dumps(build(a.base,a.out,a.factors),indent=2))
