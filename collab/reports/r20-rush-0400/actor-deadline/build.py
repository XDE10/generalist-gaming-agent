import ast
import hashlib
import json
from pathlib import Path
import zipfile

here = Path(__file__).resolve().parent
rush = here.parent
notebook = rush/'entry.ipynb'
original = notebook.read_bytes()
expected = '7e021ad14989fd289f04fe711fe56a7243ed143cdbee74aa9adcf330351fea99'
def sha(data):
    return hashlib.sha256(data).hexdigest()
assert sha(original) == expected
base = json.loads(original)
nb = json.loads(original)

def source(book, i):
    return ''.join(book['cells'][i]['source'])

def swap(text, old, new):
    if text.count(old)!=1:
        raise ValueError(f'Missing unique source anchor: {old}')
    return text.replace(old, new, 1)

code = source(nb, 13)
helper = (here/'actor_deadline.py').read_text(encoding='utf-8')
code = swap(code, 'class QwenAgent:', helper+'\n\nclass QwenAgent:')
code = swap(code, '        self._new_game()\n\n    # -- per-game', '        self.actor = DeadlineActor()\n        self._new_game()\n\n    # -- per-game')
code = swap(code, "        print('coach thinking so far:', COACH_STATS)", "        self.actor.reset()\n        print('coach thinking so far:', COACH_STATS)")
code = swap(code, "        time.sleep(max(0.0, pad - self.thought_s))", "        # Return the current grid reply without the original artificial dwell.")
old = """            img = self._view(frame)
            try:
                text = MANAGER.generate(SYSTEM_ACT, [img], self._act_prompt(info, el, refused, skey), '',
                                        T('ACT_MAX_TOKENS'), 'line')
            except Exception as e:
                print('actor error:', repr(e)[:160])
                text = ''"""
new = """            def request():
                return (SYSTEM_ACT, [self._view(frame)], self._act_prompt(info, el, refused, skey),
                        '', T('ACT_MAX_TOKENS'), 'line')
            text = self.actor.decide(request, small, self.box, deadline)
            if text is None:
                self.mode = 'actor-deadline'
                self.last_action = '[actor-deadline] keep current program'
                return Action('skip'), 0.0"""
code = swap(code,old,new)
code = swap(code, "            action, pad = self._step(obs, tools)", """            deadline = getattr(self, '_reply_deadline', None)
            action, pad = self._step(obs, tools, time.monotonic() + ACTOR_WAIT_BUDGET_S if deadline is None else deadline)""")
code = swap(code,"    def _step(self, obs, tools):","    def _step(self, obs, tools, deadline):")
code = swap(code,"        if self.ctl is not None and self.ctl.on:\n            res = self._ctl_step","        if self.ctl is not None and self.ctl.on:\n            if self.actor.pending is not None:\n                self.actor.reset()\n            res = self._ctl_step")
ast.parse(code)
nb['cells'][13]['source'] = code.splitlines(keepends=True)
outer = source(nb,19)
outer = swap(outer,"        began = time.time()","        began = time.time()\n        self.gemma._reply_deadline = time.monotonic() + ACTOR_WAIT_BUDGET_S")
ast.parse(outer)
nb['cells'][19]['source'] = outer.splitlines(keepends=True)

ending = source(nb,20)
line,tail=ending.split('\n',1)
proof=ast.literal_eval(line.split(' = ',1)[1])
proof.update(arm='actor-deadline',source_sha256=sha(original),source_commit='5a0fb534f4d7d7c7d46d731f76f70fccaa7a332d',
    retained_code_sha256=[sha(''.join(c['source']).encode()) for c in nb['cells'][:20] if c['cell_type']=='code'])
nb['cells'][20]['source']=(f'generic_proof = {proof!r}\n'+tail).splitlines(keepends=True)
dest=here/'entry.ipynb'
dest.write_text(json.dumps(nb),encoding='utf-8')

archive=here/'g4-actor-deadline.zip'
payload=here.parents[1]/'full-pool-ab/cpu/payload-with-replicated-raw.zip'
with zipfile.ZipFile(payload) as z:
    runner=z.read('upstream/agent.py').decode()
    prefix=runner.split('# From GGA: QwenFN agent by',1)[0]
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for label,focus in [('baseline',base),('candidate',nb)]:
        # Both arms use identical upstream plugin code and the same model-serving URL.
        combined=prefix+'\n\n'+'\n\n'.join(source(focus,i) for i in [10,13,19])
        ast.parse(combined)
        z.writestr(f'{label}/agent.py',combined)
manifest=dict(base_commit='5a0fb534f4d7d7c7d46d731f76f70fccaa7a332d',base_notebook_sha256=sha(original),
            candidate_sha256=sha(dest.read_bytes()),g4_overlay_sha256=sha(archive.read_bytes()),sample_dispatch=False,
            knobs=dict(local_inference_wait_ms=130,max_reply_age_ms=1200,max_screen_delta=0.045))
(here/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
print(json.dumps(manifest),flush=True)
