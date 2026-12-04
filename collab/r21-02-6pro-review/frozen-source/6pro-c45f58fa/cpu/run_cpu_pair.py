"""[CPU 功能验证] One 59-grid pair, fixed 350ms Actor, no inference-server calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
OUT=HERE.parent

def run(a):
    a.trial.mkdir(parents=True,exist_ok=False)
    candidate=a.trial/'rtc-candidate'
    command=[sys.executable,str(OUT/'build_candidate.py'),'--base',str(a.base),
             '--out',str(candidate),'--factors','rtc']
    built=subprocess.run(command,capture_output=True,text=True,timeout=30)
    (a.trial/'build.log').write_text(built.stdout+built.stderr,encoding='utf-8')
    if built.returncode: raise RuntimeError(built.stderr)
    records=[]
    for label,path,flag in [('control130',a.fixture/'candidate/agent.py','0'),
                            ('rtc',candidate/'agent.py','1')]:
        env=dict(os.environ,RUSH_GAME_ROOT=str(a.fixture),GGA_O1_DIR=str(a.fixture/'upstream/o1'),
                 RUSH_BASELINE_FIXTURE='1',RUSH_AGENT_PATH=str(path),GGA_RTC_PREFETCH=flag,
                 GGA_BORROWED_EYES_CTL='0',GGA_DEFEAT_MODAL_HANDOFF='0')
        started=time.time()
        proc=subprocess.run([str(a.python),str(HERE/'run_fixture59.py'),label,'cavebots',
                             '240',str(a.trial/(label+'.json'))],capture_output=True,text=True,
                            env=env,timeout=120)
        (a.trial/(label+'.log')).write_text(proc.stdout+proc.stderr,encoding='utf-8')
        item=dict(label=label,exit_code=proc.returncode,wall_seconds=time.time()-started,
                  agent_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        records.append(item)
        print(json.dumps(item),flush=True)
        if proc.returncode: raise RuntimeError(proc.stderr[-3000:])
    (a.trial/'execution.json').write_text(json.dumps(dict(evidence_state='CPU 功能验证',
        actor_mock_latency_ms=350,coach_enabled=False,records=records),indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--python',type=Path,required=True)
    p.add_argument('--trial',type=Path,required=True)
    run(p.parse_args())
