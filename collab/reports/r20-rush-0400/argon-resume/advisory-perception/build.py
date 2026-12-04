"""Package the audited E overlay with a five-shot advisory Coach diagnostic."""
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

HERE=Path(__file__).resolve().parent
RUSH=HERE.parent
BASE=RUSH/'argon-g4-v2'
DEV=Path.cwd()/'local_game_pool/dev_snapshots'
NAMES=('s22_sigil_deck','s23_crate_vault','s24_gem_cascade','gameworld_01_2048','synthetic_batch2_S39_relic_draft')
FRAMES=RUSH/'argon-resume/coach-quick-frames'

PREFLIGHT='''
def coach_preflight(output, agent_sha):
    prefix = ROOT/'coach-quick-frames'
    expected = json.loads((prefix/'manifest.json').read_bytes())
    required = tuple(expected)
    valid_keys = ('s22_sigil_deck','s23_crate_vault','s24_gem_cascade','gameworld_01_2048','synthetic_batch2_S39_relic_draft')
    if set(required)!=set(valid_keys):
        raise ValueError('Wrong Coach probe frame selectors')
    for key in required:
        if digest(prefix/f'{key}.jpg')!=expected[key]['sha256']:
            raise ValueError(f'Wrong Coach probe frame digest: {key}')
    if digest(ROOT/'borrowed_eyes/agent.py')!=agent_sha:
        raise ValueError('Coach probe uses different agent bytes')
    identity = {'frame_manifest_sha256':digest(prefix/'manifest.json'),
                'agent_sha256':agent_sha,'prep_sha256':digest(ROOT/'prep.json')}
    receipt = output/'coach-preflight.json'
    if receipt.is_file():
        old = json.loads(receipt.read_bytes())
        if old.get('diagnostic_complete') is True and old.get('identity')==identity:
            return receipt, old
    rows = output/'coach-probe-cases'
    rows.mkdir(exist_ok=True)
    for key in required:
        (rows/f'{key}.json').unlink(missing_ok=True)
    start=time.monotonic()
    failure=None
    try:
        with (output/'coach-preflight.log').open('wb') as log:
            subprocess.run([sys.executable,'-B','-u',str(ROOT/'coach-probe.py'),str(ROOT),str(rows)],
                           cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=48.0,check=True)
    except subprocess.TimeoutExpired:
        failure='48 second probe worker watchdog expired'
    except subprocess.CalledProcessError as exc:
        failure=f'Probe worker failed: {exc.returncode}'
    elapsed=time.monotonic()-start
    cases={}
    for key in required:
        path=rows/f'{key}.json'
        if not path.is_file():
            cases[key]={'passed':False,'error':'No Coach reply audited in the probe window'}
            continue
        row=json.loads(path.read_bytes())
        if row.get('frame_sha256')!=expected[key]['sha256']:
            raise ValueError(f'Mismatched case receipt for {key}')
        cases[key]=row
    result={'identity':identity,'coach_think':2000,'seconds':round(elapsed,3),
            'request_timeout_s':12,'worker_watchdog_s':48,'max_concurrency':2,
            'worker_error':failure,'cases':cases,'diagnostic_complete':True,'advisory':True,
            'passed':failure is None and all(row.get('passed') is True for row in cases.values())}
    atomic_json(receipt,result)
    return receipt,result

def require_live_sglang():
    from urllib.request import urlopen
    for attempt in range(2):
        try:
            with urlopen('http://127.0.0.1:8001/health',timeout=4) as response:
                if response.status!=200:
                    raise OSError(f'SGLang health returned HTTP {response.status}')
            return
        except OSError:
            if attempt==1:
                raise
            time.sleep(2)

def run_advisory(output, lane, agent_sha):
    path=output/'coach-preflight.json'
    try:
        path, report=coach_preflight(output,agent_sha)
    except Exception as error:
        report=dict(advisory=True, diagnostic_complete=True, passed=False,
                    worker_error=f'{type(error).__name__}: {error}')
        atomic_json(path,report)
    extra = {}
    try:
        # A transient Drive failure must not become a model-readiness gate.
        target=f'{REMOTE}/{lane}/metadata/{path.name}'
        subprocess.run([*RCLONE,'copyto',str(path),target],timeout=8,check=True)
        remote=subprocess.check_output([*RCLONE,'cat',target],timeout=6)
        if hashlib.sha256(remote).hexdigest()!=digest(path):
            raise ValueError('Coach diagnostics Drive readback mismatch')
        extra=dict(uri=target,sha256=digest(path))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        extra=dict(local_path=str(path),sha256=digest(path),
                   drive_error=f'{type(error).__name__}: {error}', inline_diagnostic=report)
    require_live_sglang()
    return extra,report
'''

def patched_text(text):
    text=text.replace("\ndef check_result(",PREFLIGHT+"\ndef check_result(",1)
    needle="        for game, order in LANES[lane]:"
    assert text.count(needle)==1
    text=text.replace(needle,"""        step = 'coach_probe'
        state()
        preflight_receipt, preflight = run_advisory(folder,lane,manifest['agents']['borrowed_eyes'][1])
        state(coach_preflight=preflight_receipt,passed=preflight['passed'],advisory=True)
"""+needle)
    old="cpu_override=archive(waiver_path,lane,'metadata')))"
    assert text.count(old)==1
    text=text.replace(old, "cpu_override=archive(waiver_path,lane,'metadata'), coach_preflight=preflight_receipt))")
    ast.parse(text)
    return text

def main():
    frames={}
    provenance={}
    raw_meta=json.loads((FRAMES/'manifest.json').read_bytes())
    origin={item['name']:item for item in raw_meta}
    if len(raw_meta)!=len(NAMES) or set(origin)!=set(NAMES):
        raise ValueError('Expected exactly five named frame sources')
    for i,key in enumerate(NAMES):
        path=FRAMES/f'{key}.jpg'
        data=path.read_bytes()
        fingerprint=hashlib.sha256(data).hexdigest()
        if not data.startswith(b'\xff\xd8') or fingerprint!=origin[key]['sha256']:
            raise ValueError(f'Wrong frame bytes: {path}')
        details=dict(origin[key])
        captured_at=details.get('virtual_elapsed_s', details.get('metadata',{}).get('time_s'))
        if not isinstance(captured_at,(int,float)):
            raise ValueError(f'Missing elapsed time for {key}')
        details['time_s']=captured_at
        controls=DEV/key/'t15/controls.txt'
        if i>=3 and controls.is_file():
            details['controls']=controls.read_text(encoding='utf-8').strip()
        frames[key]=data
        provenance[key]=details
    with zipfile.ZipFile(BASE/'argon-overlay.zip') as archive:
        content={name:archive.read(name) for name in archive.namelist()}
    coordinator=patched_text(content['argon-coordinate.py'].decode())
    runner=content['g4-game.py'].decode()
    if os.environ.get('GGA_PACK_PERCEPTION_FALLBACK')=='1':
        perception=RUSH/'argon-resume/perception-fallback'
        agent=(perception/'agent.py').read_bytes()
        old_agent=content['borrowed_eyes/agent.py']
        if hashlib.sha256(old_agent).hexdigest()!=hashlib.sha256((perception/'base-agent.py').read_bytes()).hexdigest():
            raise ValueError('Perception base is not the configured E agent')
        ast.parse(agent.decode())
        manifest=json.loads(content['argon-overlay-manifest.json'])
        all_arms=('control_eyes_off','borrowed_eyes')
        for arm in all_arms:
            content[f'{arm}/agent.py']=agent
            manifest['agents'][arm]=[manifest['agents'][arm][0]+'+two-tier-perception',hashlib.sha256(agent).hexdigest()]
            manifest['feature_flags'][arm]['GGA_UI_BUTTON_FALLBACK']='1'
        manifest.update(overlay_version='argon-e-v3-advisory',
                        perception_audit_sha256=hashlib.sha256((perception/'audit.json').read_bytes()).hexdigest())
        content['argon-overlay-manifest.json']=json.dumps(manifest,indent=2).encode()
        coordinator=coordinator.replace("FLAGS = ('GGA_RTC_PREFETCH', 'GGA_BORROWED_EYES_CTL', 'GGA_CONTROLLER_AUDIT', 'GGA_DIR_COOLDOWN', 'GGA_SAFE_CONTROLLER')",
                                        "FLAGS = ('GGA_RTC_PREFETCH', 'GGA_BORROWED_EYES_CTL', 'GGA_CONTROLLER_AUDIT', 'GGA_DIR_COOLDOWN', 'GGA_SAFE_CONTROLLER', 'GGA_UI_BUTTON_FALLBACK')",1)
        coordinator=coordinator.replace("BITMAP = {'control_eyes_off': ('1', '0', '1', '1', '0'), 'borrowed_eyes': ('1', '1', '1', '1', '0')}",
                                        "BITMAP = {'control_eyes_off': ('1', '0', '1', '1', '0', '1'), 'borrowed_eyes': ('1', '1', '1', '1', '0', '1')}",1)
        coordinator=coordinator.replace("'argon-e-v2'","'argon-e-v3-advisory'").replace("'argon-g4-v2-results'","'argon-g4-v3-results'")
        assert "'GGA_UI_BUTTON_FALLBACK'" in coordinator and "('1', '0', '1', '1', '0', '1')" in coordinator
        runner=runner.replace("('GGA_RTC_PREFETCH', 'GGA_BORROWED_EYES_CTL', 'GGA_CONTROLLER_AUDIT', 'GGA_DIR_COOLDOWN', 'GGA_SAFE_CONTROLLER')",
                              "('GGA_RTC_PREFETCH', 'GGA_BORROWED_EYES_CTL', 'GGA_CONTROLLER_AUDIT', 'GGA_DIR_COOLDOWN', 'GGA_SAFE_CONTROLLER', 'GGA_UI_BUTTON_FALLBACK')",1)
        runner=runner.replace("'GGA_DIR_COOLDOWN':'1','GGA_SAFE_CONTROLLER':'0'}","'GGA_DIR_COOLDOWN':'1','GGA_SAFE_CONTROLLER':'0','GGA_UI_BUTTON_FALLBACK':'1'}",1)
        runner=runner.replace("GGA_DIR_COOLDOWN=m.GGA_DIR_COOLDOWN,GGA_SAFE_CONTROLLER=m.GGA_SAFE_CONTROLLER)",
                              "GGA_DIR_COOLDOWN=m.GGA_DIR_COOLDOWN,GGA_SAFE_CONTROLLER=m.GGA_SAFE_CONTROLLER,\n                    GGA_UI_BUTTON_FALLBACK=m.GGA_UI_BUTTON_FALLBACK)",1)
        assert "GGA_UI_BUTTON_FALLBACK=m.GGA_UI_BUTTON_FALLBACK" in runner and "'GGA_UI_BUTTON_FALLBACK':'1'" in runner
    ast.parse(coordinator)
    content['argon-coordinate.py']=coordinator.encode()
    old='        active+=int(ctl is not None and ctl.on)'
    new='        controller_active=bool(ctl is not None and ctl.on)\n        active+=int(controller_active)'
    assert runner.count(old)==1
    runner=runner.replace(old,new)
    old="            tool=action.tool,ok=receipt['ok'],"
    new="            controller_active=controller_active,tool=action.tool,ok=receipt['ok'],"
    assert runner.count(old)==1
    runner=runner.replace(old,new)
    ast.parse(runner)
    content['g4-game.py']=runner.encode()
    content['coach-probe.py']=(HERE/'coach-probe.py').read_bytes()
    content['coach-quick-frames/manifest.json']=json.dumps(provenance,indent=2,ensure_ascii=False).encode()
    content.update({f'coach-quick-frames/{key}.jpg':data for key,data in frames.items()})
    out=HERE/'argon-overlay.zip'
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,data in content.items():
            archive.writestr(name,data)
    with zipfile.ZipFile(buf) as archive:
        assert archive.testzip() is None
        assert archive.read('control_eyes_off/agent.py')==archive.read('borrowed_eyes/agent.py')
    tmp=out.with_suffix('.tmp')
    tmp.write_bytes(buf.getvalue())
    tmp.replace(out)
    for n in ('start-e.py','status.py'):
        (HERE/n).write_bytes((BASE/n).read_bytes())
    print(out,hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    main()
