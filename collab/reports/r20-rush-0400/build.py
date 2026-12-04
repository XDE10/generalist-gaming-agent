from pathlib import Path
import ast,hashlib,json,subprocess
root=Path(__file__).resolve().parent
art=root.parent
stage=art/'public-upstream-stage'
original=art/'official-generic-pair/original/entry.ipynb'
before=original.read_bytes()
nb=json.loads(before)
patched=json.loads(subprocess.check_output(['git','-C',str(stage),'show',
 'd7d13a31:references/gga-0388-stateful-coach/agent.ipynb'],timeout=9))
def source(nb,index): return ''.join(nb['cells'][index]['source'])
original_cell=source(nb,19)
left=original_cell.index('class Agent(TwoTierAgent):')
peer=source(patched,20)
outer=peer[peer.index('class Agent(TwoTierAgent):'):]
anchor="        if getattr(self, 'gemma', None) is not None:\n            self.gemma._new_game()"
assert outer.count(anchor)==1
outer=outer.replace(anchor,"""        if getattr(self, 'gemma', None) is not None:
            pending = getattr(self.gemma, 'pending_plan', None)
            if pending is not None:
                pending.cancel()
            self.gemma._new_game()""",1)
outer=outer.replace("for drop in receipt.get('dropped', ()))","for drop in (receipt.get('dropped') or ()))",1)
new=original_cell[:left]+outer
assert new.count('import time\n')>=1
new='from dataclasses import replace\n'+new
ast.parse(new)
assert 'ReceiptAwareQwen' not in new and 'MODEL_AGENT = QwenAgent' in new
nb['cells'][19]['source']=new.splitlines(keepends=True)
sha=lambda x:hashlib.sha256(x).hexdigest()
ending=source(nb,20)
line,tail=ending.split('\n',1)
assert line.startswith('generic_proof = ')
proof=ast.literal_eval(line.split(' = ',1)[1])
proof.update(arm='restart-only',source_sha256=sha(before),source_commit='be7b10e28b7a3ad4dc283537bacaf25913b40908',
    retained_code_sha256=[sha(''.join(c['source']).encode()) for c in nb['cells'][:20] if c['cell_type']=='code'])
nb['cells'][20]['source']=(f'generic_proof = {proof!r}\n'+tail).splitlines(keepends=True)
old=json.loads(before)
assert [i for i,(a,b) in enumerate(zip(old['cells'],nb['cells'])) if a!=b]==[19,20]
for i,c in enumerate(nb['cells']):
 if c['cell_type']=='code':
  text=source(nb,i)
  ast.parse(text.split('\n',1)[1] if text.startswith('%%writefile ') else text)
  assert 'solvers.dispatch' not in text
dest=root/'entry.ipynb'
dest.write_text(json.dumps(nb),encoding='utf-8')
meta=json.loads(original.with_name('kernel-metadata.json').read_bytes())
meta.update(id=meta['id'].split('/')[0]+'/gga-r20-rush-restart-only',title='GGA R20 Rush Restart Only')
(root/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
prov=dict(source_commit=proof['source_commit'],restart_reference='d7d13a31',
          source_generic_notebook_sha256=sha(before),candidate_notebook_sha256=sha(dest.read_bytes()),
          changed_cell_indices=[19,20],sample_dispatch=False,scope='Restart handling, original Flash-Next policy, and gate metadata')
(root/'manifest.json').write_text(json.dumps(prov,indent=2)+'\n',encoding='utf-8')

test=(art/'verify_pr18_restart_menu.py').read_text(encoding='utf-8')
test=test.replace("path = root / 'public-upstream-stage/references/gga-0388-stateful-coach/agent.ipynb'","path = Path(__file__).with_name('entry.ipynb')")
test=test.replace("load(15, 'QwenAgent', 'PROBE_OPEN_S')","load(14, 'QwenAgent', 'PROBE_OPEN_S')")
test=test.replace("load(21, 'ReceiptAwareQwen', '_NoPicker', 'Agent')","load(20, '_NoPicker', 'Agent')")
test=test.replace('ReceiptAwareQwen','QwenAgent')
(root/'verify_restart.py').write_text(test,encoding='utf-8')
print(json.dumps(prov))
