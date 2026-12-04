import concurrent.futures
import json
from pathlib import Path
import subprocess
import time
from threading import Lock

base=Path(__file__).resolve().parent
wbase='/mnt/d/Codex/Artifacts/gga-r19-gates/full-pool-ab'
root='/content/gga-public-pair'
cases=json.loads((base/'fast-cases.json').read_bytes())
slots={'e3':'colab-e','b3':'colab-b'}
lock=Lock()
claimed=set()
tries={}
done={}
errors={}
followup_claimed=False
by_game={c['game']:i for i,c in enumerate(cases)}

def log(*args):
    print(time.strftime('%H:%M:%S'),*args,flush=True)

def cmd(args,timeout=60,data=None):
    p=subprocess.run(args,input=data,capture_output=True,encoding='utf-8',errors='replace',timeout=timeout)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout)[-1000:])
    return p.stdout

def wsl(*args,timeout=50):
    return cmd(['wsl.exe','-e','bash','-lc','source ~/.proxy_env.sh; exec "$@"','colab',*args],timeout)

def remote(account,session,action,*args,timeout=65):
    return wsl(account,action,'-s',session,*args,timeout=timeout)

def script(account,session,name,source=None):
    if source:
        (base/name).write_text(source,encoding='utf-8')
    return remote(account,session,'exec','-f',f'{wbase}/{name}','--timeout','30')

def save(path,value):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    t.replace(path)

def probe(label,account,session):
    source=f"""
import json, os, pathlib, subprocess, time
root=pathlib.Path({root!r})
def read(p):
    return json.loads(p.read_bytes()) if p.exists() else {{}}
def tail(p):
    if not p.exists(): return ''
    with p.open('rb') as h:
        h.seek(max(0,p.stat().st_size-600))
        return h.read().decode(errors='replace')
def gpu():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True,timeout=6).strip()
jobs={{p.parent.name:dict(read(p),tail=tail(p.parent/'job.log')) for p in (root/'fast-jobs').glob('*/state.json')}}
beat=root/'kernel-heartbeat'
print('GGA='+json.dumps(dict(prep=read(root/'prep.json'),jobs=jobs,gpu=gpu(),cpu=len(os.sched_getaffinity(0)),ram=os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE'),
    heartbeat_age=round(time.time()-float(beat.read_text())) if beat.exists() else None, prep_log=tail(root/'prepare.log'))))
"""
    raw=script(account,session,f'probe-{label}.py',source)
    status=json.loads(next(x.split('GGA=',1)[1] for x in raw.splitlines() if 'GGA=' in x))
    save(base/f'{label}-live.json',status)
    return status

def kick(label,account,session,idx):
    case=cases[idx]
    key=case['game']
    job=dict(index=idx,case=case,session=session)
    source=f"""
import json, pathlib, subprocess, sys
root=pathlib.Path({root!r})
work=root/'fast-jobs'/{key!r}
work.mkdir(parents=True,exist_ok=True)
pid=work/'pid'
if not pid.exists() or not (pathlib.Path('/proc')/pid.read_text().strip()).exists():
    (work/'state.json').unlink(missing_ok=True)
    path=work/'job.json'
    path.write_text(json.dumps({job!r}))
    with (work/'job.log').open('ab') as out:
        proc=subprocess.Popen([sys.executable,'-B','-u',str(root/'evaluate-fast.py'),str(path)],stdout=out,stderr=out,cwd=work,start_new_session=True)
    pid.write_text(str(proc.pid))
print('RUNNER_STARTED',pid.read_text(),{key!r})
"""
    log(label,script(account,session,f'kick-{label}-{key}.py',source).strip())

def claim():
    with lock:
        for idx, case in enumerate(cases):
            key=case['game']
            if key not in claimed and key not in done and tries.get(key,0)<2:
                tries[key]=tries.get(key,0)+1
                claimed.add(key)
                return idx
    return None

def collect(status):
    key=status['case']['game']
    raw=wsl('rclone','cat',status['drive'],'--contimeout','10s','--timeout','25s',timeout=45)
    row=json.loads(raw)
    if row['case']!=status['case']:
        raise RuntimeError('Archived case identity changed')
    save(base/'fast-results'/f'{key}.json',row)
    with lock:
        done[key]=row
        claimed.discard(key)
        errors.pop(key,None)
        log('ARCHIVED',key,len(done),row.get('normalized_delta',row.get('raw_delta')))

def release(account,session):
    remote(account,session,'stop')
    for _ in range(5):
        if f'[{session}]' not in wsl(account,'sessions',timeout=25):
            log('RELEASED',session)
            return
        time.sleep(5)
    raise RuntimeError('Session still present after stop: '+session)

def worker(label,account):
    session=f'gga-fullpool-{label}-1204'
    receipt=base/f'{session}.allocated'
    while not receipt.exists():
        if (base/'no-more-gpu').exists():
            log(label,'no allocation')
            return
        time.sleep(4)
    log(label,'ALLOCATED',session)
    for attempt in range(3):
        try:
            existing=probe(label,account,session)
            if existing['prep'].get('phase'):
                log(label,'ATTACHED',existing['prep'].get('phase'))
                break
            remote(account,session,'upload',f'{wbase}/cpu/payload-with-replicated-raw.zip','/content/gga-public-pair-payload.zip',timeout=110)
            remote(account,session,'upload','/home/xde10/.config/rclone/rclone.conf','/content/gga-public-pair.drive.conf')
            log(label,'BOOT',script(account,session,'bootstrap.py').strip())
            break
        except Exception as exc:
            log(label,'bootstrap retry',attempt,exc)
    running={}
    with lock:
        for key,row in existing.get('jobs',{}).items():
            if key not in by_game or row['case']!=cases[by_game[key]]:
                raise RuntimeError(f'Unexpected remote case: {key}')
            if key not in done:
                if key in reserved and reserved[key]!=label:
                    raise RuntimeError(f'Conflicting remote owners for {key}')
                claimed.add(key)
                running[key]=by_game[key]
                tries[key]=1
        for key in list(reserved):
            if reserved[key]==label and key not in running and key not in done:
                claimed.discard(key)
    log(label,'RESUMED',sorted(running))
    ready_by=time.monotonic()+4300
    while True:
        try:
            status=probe(label,account,session)
            phase=status['prep'].get('phase')
            if phase=='failed' or (phase!='ready' and time.monotonic()>ready_by):
                log(label,'retained for repair',status['prep'],status['prep_log'])
                time.sleep(30)
                continue
            if phase!='ready':
                log(label,'STAGING',phase,status['gpu'],status['prep_log'][-170:].strip())
                time.sleep(24)
                continue
            for key,idx in list(running.items()):
                row=status['jobs'].get(key,{})
                if row.get('phase')=='archived':
                    collect(row)
                    del running[key]
                elif row.get('phase')=='failed':
                    with lock:
                        errors[key]=row.get('error')
                        claimed.discard(key)
                    log(label,'CASE FAILED',key,row.get('error'))
                    del running[key]
                elif not row:
                    kick(label,account,session,idx)
            while len(running)<2:
                idx=claim()
                if idx is None: break
                key=cases[idx]['game']
                running[key]=idx
                kick(label,account,session,idx)
            if not running:
                try:
                    followup(label,account,session)
                except Exception as exc:
                    log(label,'FOLLOWUP_FAILED',exc)
                    notify(f'[GGA Crate 消融需诊断] {label}: {str(exc)[-300:]}')
                    return
                release(account,session)
                return
            log(label,'WORK',status['gpu'],status['cpu'],status['heartbeat_age'],
                [(k,status['jobs'].get(k,{}).get('tail','').splitlines()[-2:]) for k in running])
        except Exception as exc:
            log(label,'retry',exc)
        time.sleep(22)

def notify(message):
    try:
        cmd([r'D:\DevTools\CodexCLI\bin\codex.exe','queue','--thread',
             '01a23f2a-62b1-7093-9145-7c8d6b8570ed','--message',message,'--resume'],35)
    except Exception as exc:
        log('notification',exc)

def publish(rows,failed):
    repo='repos/XDE10/generalist-gaming-agent'
    branch='codex/r20-full-pool-ab'
    folder='collab/reports/r20-full-pool-ab/rapid-sprint'
    def api(path,method='GET',obj=None):
        args=['gh','api',f'{repo}/{path}','--method',method]
        if obj is not None:
            args+=['--input','-']
        return json.loads(cmd(args,45,json.dumps(obj) if obj is not None else None))
    try:
        parent=api(f'git/ref/heads/{branch}')['object']['sha']
        existing=True
    except RuntimeError as exc:
        if '404' not in str(exc): raise
        parent='c047ac77e3fef1bdc18361ec2d66d89a895db724'
        existing=False
    base_tree=api(f'git/commits/{parent}')['tree']['sha']
    splits={}
    for split in ('main','blindspot'):
        group=[r for r in rows.values() if r['case']['split']==split]
        splits[split]=dict(expected=sum(r['split']==split for r in cases),complete=len(group),
                          mean_delta=sum(r['normalized_delta'] for r in group)/len(group) if group else None)
    raw=[r['raw_delta'] for r in rows.values() if r['case']['split']=='replicated_raw']
    splits['replicated_raw']=dict(expected=sum(r['split']=='replicated_raw' for r in cases),complete=len(raw),
                                 wins=sum(x>0 for x in raw),ties=sum(x==0 for x in raw),losses=sum(x<0 for x in raw))
    summary=dict(scope='180-second Forge screening, seed 42, both arms no public routes. Confirm at 600 seconds.',
                 completed=len(rows),expected=len(cases),split=splits,pairs=sorted(rows),errors=failed)
    files={**rows,'cases':cases,'summary':summary,'selection':json.loads((base/'fast-selection.json').read_bytes())}
    entries=[dict(path=f'{folder}/{name}.json',mode='100644',type='blob',
                  content=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
             for name,value in sorted(files.items())]
    for name in ('build-fast-sprint.py','evaluate-fast.py','coordinate-fast.py'):
        entries.append(dict(path=f'{folder}/reproduce/{name}',mode='100644',type='blob',
                            content=(base/name).read_text(encoding='utf-8')))
    tree=api('git/trees','POST',dict(base_tree=base_tree,tree=entries))['sha']
    sha=api('git/commits','POST',dict(message=f'Archive rapid paired Forge screen ({len(rows)}/{len(cases)})',tree=tree,parents=[parent]))['sha']
    if existing:
        api(f'git/refs/heads/{branch}','PATCH',dict(sha=sha,force=False))
    else:
        api('git/refs','POST',dict(ref=f'refs/heads/{branch}',sha=sha))
    if api(f'git/ref/heads/{branch}')['object']['sha']!=sha:
        raise RuntimeError('Remote commit readback failed')
    save(base/'fast-summary.json',dict(summary,github_sha=sha))
    log('PUBLISHED',len(rows),sha)

exec(compile((base/'coordinate-followup-hook.py').read_bytes(),'coordinate-followup-hook.py','exec'))

if __name__=='__main__':
    (base/'fast-results').mkdir(exist_ok=True)
    done.update({p.stem:json.loads(p.read_bytes()) for p in (base/'fast-results').glob('*.json')})
    last=-1
    global_reserved={}
    for label in slots:
        path=base/f'{label}-live.json'
        if path.is_file():
            for key in json.loads(path.read_bytes()).get('jobs',{}):
                if key in by_game and key not in done:
                    assert key not in global_reserved
                    global_reserved[key]=label
    reserved=global_reserved
    claimed.update(reserved)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
        tasks=[pool.submit(worker,label,account) for label,account in slots.items()]
        while not all(task.done() for task in tasks):
            with lock:
                rows,failed=dict(done),dict(errors)
            if len(rows)==len(cases):
                (base/'no-more-gpu').touch()
            if last<0 or len(rows)-last>=1 or (len(rows)==len(cases) and last!=len(rows)):
                try:
                    publish(rows,failed)
                    last=len(rows)
                except Exception as exc:
                    log('publish retry',exc)
            time.sleep(8)
        for task in tasks: task.result()
    if len(done)!=last:
        publish(dict(done),dict(errors))
    if len(done)==len(cases):
        notify('[GGA 全池对照] 六款 Forge 的 180 秒配对已核验并归档。https://github.com/XDE10/generalist-gaming-agent/blob/codex/r20-full-pool-ab/collab/reports/r20-full-pool-ab/rapid-sprint/summary.json')
    else:
        log('INCOMPLETE',len(done),len(cases))

