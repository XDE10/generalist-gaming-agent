"""Test request path using the actual sandbox/telemetry and fake transport."""
import concurrent.futures
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
RUSH=HERE.parent
worker=runpy.run_path(str(HERE/'coach-probe.py'))
builder=runpy.run_path(str(HERE/'build.py'))
sys.path[:0]=[str(RUSH/'deadline/cpu-shape-130'/p) for p in ('official','upstream/o1')]
os.environ.update(worker['FLAGS'])
spec=importlib.util.spec_from_file_location('test_probe_agent',RUSH/'argon-g4-v2/agent.py')
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
assert module.COACH_THINK==2000
positive="""SCREEN: play
PLAN: Try a controller.
NEXT: Use a safe move.
CODE:
def control(s):
    if s.ui_buttons:
        return s.step_macro(['left'])
    return 'skip'
"""
negative="SCREEN: menu\nPLAN: Wait\nNEXT: Start\nCODE: none"
sent=[]
def transport(system,images,text,prefill,max_new,mode,budget,convo):
    assert mode=='plan' and 's.ui_buttons' in system and not convo.turns and len(images)==1
    sent.append((system,images,text,prefill,max_new,mode,budget,convo))
    return positive if len(sent)==1 else negative
with tempfile.TemporaryDirectory(dir=HERE) as folder:
    folder=Path(folder)
    jpg=Path.cwd()/'local_game_pool/dev_snapshots/gameworld_01_2048/t15/F_curr.jpg'
    with patch.object(module.BACKGROUND_COACH.client,'generate',side_effect=transport):
        worker['probe'](module,'gameworld_01_2048',(jpg,{'time_s':15}),folder)
        worker['probe'](module,'synthetic_batch2_S39_relic_draft',(jpg,{'time_s':15}),folder)
    first=json.loads((folder/'gameworld_01_2048.json').read_bytes())
    second=json.loads((folder/'synthetic_batch2_S39_relic_draft.json').read_bytes())
    assert first['passed'], first
    assert first['controller_api_references']==['step_macro','ui_buttons']
    assert first['audit']['coach_code_status_counts']['MOUNTED_OK']==1
    assert first['audit']['coach_last_plan_and_code'][-1]['NEXT'].strip()=='Use a safe move.'
    assert not second['passed'] and second['audit']['coach_code_status_counts']['CODE_NONE']==1
    assert sent[0][-1] is not sent[1][-1]
    coord={'__name__':'test_coord'}
    code=builder['patched_text']((RUSH/'argon-g4-v2/coordinate.py').read_text())
    assert code.index("step = 'coach_probe'") < code.index('for game, order in LANES[lane]')
    exec(compile(code,'<coord>','exec'),coord)
    coord['ROOT']=folder
    source=folder/'coach-quick-frames'
    source.mkdir()
    output=folder/'out'
    output.mkdir()
    (folder/'prep.json').write_text('{}')
    (folder/'borrowed_eyes').mkdir()
    (folder/'borrowed_eyes/agent.py').write_text('')
    manifest={}
    for key in worker['REQUIRED']:
        path=source/f'{key}.jpg'
        path.write_bytes(jpg.read_bytes())
        manifest[key]={'sha256':coord['digest'](path)}
    (source/'manifest.json').write_text(json.dumps(manifest))
    def timed_out(*a,**kw):
        assert kw['timeout']==29.0
        raise subprocess.TimeoutExpired(a[0],kw['timeout'])
    with patch.object(subprocess,'run',side_effect=timed_out):
        _, fail=coord['coach_preflight'](output,coord['digest'](folder/'borrowed_eyes/agent.py'))
    assert not fail['passed'] and len(fail['cases'])==5 and fail['worker_error']
    def all_pass(*a,**kw):
        rows=output/'coach-probe-cases'
        for key,d in manifest.items():
            (rows/f'{key}.json').write_text(json.dumps(dict(passed=True,frame_sha256=d['sha256'])))
    with patch.object(subprocess,'run',side_effect=all_pass) as run:
        _, passed=coord['coach_preflight'](output,coord['digest'](folder/'borrowed_eyes/agent.py'))
        assert passed['passed']
        _, cached=coord['coach_preflight'](output,coord['digest'](folder/'borrowed_eyes/agent.py'))
        assert cached==passed and run.call_count==1
print('PASS request formatting, actual audit + compilation, CODE none denial, two independent conversations, watchdog and resume, placement before arm')
