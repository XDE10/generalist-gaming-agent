from pathlib import Path
import json
import runpy
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory

here=Path(__file__).resolve().parent
worker=runpy.run_path(str(here/'coach-probe.py'))
builder=runpy.run_path(str(here/'build.py'))
assert worker['MAX_CONCURRENT']==2 and worker['REQUEST_TIMEOUT_S']==12
seen=[]
client=SimpleNamespace(_post_full=lambda body, timeout: seen.append(timeout))
worker['install_probe_timeout'](client)
worker['request_budget'].deadline=time.monotonic()+12
client._post_full({},150)
client._post_full({},60)
assert len(seen)==2 and all(0<t<=12 for t in seen)
worker['request_budget'].deadline=time.monotonic()-1
try:
    client._post_full({},150)
except TimeoutError:
    pass
else:
    raise AssertionError('expired fallback was dispatched')
assert len(seen)==2
source=builder['patched_text']((here.parent/'argon-g4-v2/coordinate.py').read_text())
assert "run_advisory(folder,lane" in source and "Warmed Coach snapshot gate not confirmed" not in source
m={'__name__':'test_coord'}
exec(compile(source,'<coord>','exec'),m)
with TemporaryDirectory(dir=here) as temp:
    output=Path(temp)
    diag=output/'coach-preflight.json'
    report={'passed':False,'cases':{'s22_sigil_deck':{'error':'CODE_NONE'}}}
    diag.write_text(json.dumps(report))
    m['coach_preflight']=lambda *args:(diag,report)
    health=[]
    m['require_live_sglang']=lambda : health.append(True)
    with patch.object(subprocess,'run',side_effect=subprocess.TimeoutExpired('rclone',8)):
        receipt, got=m['run_advisory'](output,'e','sha')
    assert got==report and receipt['local_path']==str(diag) and health==[True]
    def unhealthy():
        raise ConnectionError('unhealthy')
    m['require_live_sglang']=unhealthy
    with patch.object(subprocess,'run',side_effect=subprocess.TimeoutExpired('rclone',8)):
        try:
            m['run_advisory'](output,'e','sha')
        except ConnectionError:
            pass
        else:
            raise AssertionError('unhealthy server considered ready')
print('PASS 2-worker policy, 12s shared request/fallback budget, failed probe+Drive timeout with healthy SGLang, unhealthy SGLang rejection')
