"""Five snapshot-only warm Coach requests under a bounded coordinator subprocess."""
from concurrent.futures import Future, ThreadPoolExecutor
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from threading import local

REQUIRED = {
    's22_sigil_deck': 'Sigil Deck',
    's23_crate_vault': 'Crate Vault',
    's24_gem_cascade': 'Gem Cascade',
    'gameworld_01_2048': '2048',
    'synthetic_batch2_S39_relic_draft': 'Relic Draft',
}
APIS = {'ui_buttons','unblocked_dirs','step_macro'}
MAX_CONCURRENT=2
REQUEST_TIMEOUT_S=12.0
request_budget=local()

def install_probe_timeout(client):
    original=client._post_full
    def bounded(body, timeout):
        remaining=request_budget.deadline-time.monotonic()
        if remaining<=0:
            raise TimeoutError('Coach request exhausted its 12s budget')
        return original(body,min(timeout,remaining))
    client._post_full=bounded

FLAGS = {'GGA_RTC_PREFETCH':'1','GGA_BORROWED_EYES_CTL':'1','GGA_CONTROLLER_AUDIT':'1',
         'GGA_DIR_COOLDOWN':'1','GGA_SAFE_CONTROLLER':'0','GGA_UI_BUTTON_FALLBACK':'1'}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def write(path, row):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(row, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    tmp.replace(path)

def references(src):
    tree=ast.parse(src)
    controller=next((node for node in tree.body if isinstance(node,ast.FunctionDef)
                     and node.name=='control' and node.args.args),None)
    if controller is None:
        return []
    walk=list(ast.walk(controller))
    name=controller.args.args[0].arg
    return sorted({node.attr for node in walk if isinstance(node,ast.Attribute)
                   and isinstance(node.value,ast.Name) and node.value.id==name
                   and node.attr in APIS and (node.attr!='step_macro' or any(
                       isinstance(expr,ast.Call) and expr.func is node for expr in walk))})

def probe(module, key, pair, output):
    frame, details = pair
    start=time.monotonic()
    jpeg=frame.read_bytes()
    row={'game':key,'frame_sha256':sha(jpeg),'provenance':details,'coach_think':module.COACH_THINK}
    try:
        agent=module.QwenAgent()
        if not agent.controller_audit or not agent.borrowed:
            raise RuntimeError('Borrowed Eyes / ControllerAudit disabled')
        with module.Image.open(module.io.BytesIO(jpeg)) as source:
            image=source.convert('RGB')
        agent._update_crop(image,*image.size)
        agent.prev_small = module._small(image)
        elapsed=float(details.get('time_s',0))
        agent.frames.append((elapsed,jpeg))
        agent.last_elapsed=elapsed
        request=agent._plan_request({
            'title':REQUIRED[key],
            'description':'Play from the current game screenshot.',
            'controls':details.get('controls','Controls not supplied. Use only visually supported interactions.'),
        },elapsed,None)
        # A fresh conversation with no retained thinking cannot hit the retry branch in _converse.
        request_budget.deadline=time.monotonic()+REQUEST_TIMEOUT_S
        raw=module.BACKGROUND_COACH.client.generate(*request)
        if time.monotonic()>request_budget.deadline:
            raise TimeoutError('Coach reply exceeded its 12s budget')
        if not isinstance(raw,str):
            raise TypeError('Coach response is not text')
        result=Future()
        result.set_result(raw)
        agent.controller_audit.coach_completed(result)
        agent._read_advice(raw,elapsed)
        audit, events=agent.controller_audit.finish()
        src=agent.ctl.src if agent.ctl is not None else ''
        refs=references(src) if src else []
        compiled=bool(audit['coach_code_status_counts'].get('MOUNTED_OK'))
        row.update(raw_reply=raw,audit=audit,audit_events=events,compile_ok=compiled,
                   controller_api_references=refs,
                   passed=compiled and bool(refs) and not bool(audit['coach_code_status_counts'].get('CODE_NONE')))
    except Exception as exc:
        row.update(passed=False,error=f'{type(exc).__name__}: {exc}')
    row['seconds']=round(time.monotonic()-start,3)
    write(output/f'{key}.json',row)

def main(root, output):
    frames=root/'coach-quick-frames'
    source_manifest=json.loads((frames/'manifest.json').read_bytes())
    os.environ.update(FLAGS, GGA_ROOT=str(root/'official'), GGA_GAMES_JSON=str(root/'official/games.json'))
    sys.path[:0]=[str(root/p) for p in ('harness','official','upstream/o1')]
    spec=importlib.util.spec_from_file_location('coach_probe_agent',root/'borrowed_eyes/agent.py')
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    module.NOTEBOOK_START_TIME=time.time()
    spec.loader.exec_module(module)
    if (module.COACH_THINK!=2000 or module.FLASH_URL!='http://127.0.0.1:8001'
            or module.SERVED_MODEL_NAME!='flashnext'):
        raise RuntimeError('Invalid prepared Coach configuration')
    pairs={}
    for key in REQUIRED:
        frame=frames/f'{key}.jpg'
        details=source_manifest[key]
        if details['sha256']!=sha(frame.read_bytes()):
            raise RuntimeError(f'Invalid frame digest: {key}')
        pairs[key]=(frame,details)
    install_probe_timeout(module.BACKGROUND_COACH.client)
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as pool:
        jobs=[pool.submit(probe,module,key,pair,output) for key,pair in pairs.items()]
        for job in jobs:
            job.result()

if __name__=='__main__':
    main(*(Path(x) for x in sys.argv[1:]))
