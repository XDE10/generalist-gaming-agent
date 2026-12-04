def followup(label,account,session):
    global followup_claimed
    with lock:
        if followup_claimed:
            return
        followup_claimed=True
    remote(account,session,'upload',f'{wbase}/trace-runner.zip','/content/gga-traced-runner.zip')
    script(account,session,'install-trace-runner.py')
    remote(account,session,'upload',f'{wbase}/crate-followup-remote.py',f'{root}/crate-followup-remote.py')
    code=f"""
from pathlib import Path
import subprocess,sys
r=Path({root!r})
w=r/'crate-ablation'
w.mkdir(exist_ok=True)
with (w/'job.log').open('ab') as f:
    p=subprocess.Popen([sys.executable,'-B','-u',str(r/'crate-followup-remote.py')],
          cwd=w,stdout=f,stderr=f,start_new_session=True)
(w/'pid').write_text(str(p.pid))
print('ABLATION_STARTED',p.pid,flush=True)
"""
    log(label,script(account,session,f'followup-start-{label}.py',code).strip())
    probe_code=f"""
from pathlib import Path
r=Path({root!r})/'crate-ablation'
p=r/'job.log'
if p.exists():
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-1600))
        print(f.read().decode(errors='replace'))
"""
    until=time.monotonic()+1100
    while time.monotonic()<until:
        try:
            status=script(account,session,f'followup-probe-{label}.py',probe_code)
            for line in status.splitlines():
                if line.startswith('ABLATION_ARCHIVED '):
                    dest=line.split(' ',1)[1]
                    data=json.loads(wsl('rclone','cat',dest,'--contimeout','10s','--timeout','25s',timeout=45))
                    save(base/'crate-ablation-summary.json',data)
                    log(label,'ABLATION_ARCHIVED',data['delta'])
                    notify(f'[GGA Crate 单变量对照] 两臂已核验，原始分差 {data["delta"]:+}，结果在 full-pool-ab/crate-ablation-summary.json。')
                    return
            if 'Traceback (most recent call last)' in status:
                raise ValueError(status[-800:])
            log(label,'ABLATION_WORK',status.splitlines()[-2:])
        except (RuntimeError,subprocess.SubprocessError) as exc:
            log(label,'followup probe retry',exc)
        time.sleep(24)
    raise TimeoutError('Crate ablation did not archive')
