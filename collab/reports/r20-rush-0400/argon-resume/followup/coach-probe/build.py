"""Package the audited E overlay and require a five-response positive Coach check."""
import ast
import hashlib
import io
import json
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
        if old.get('passed') is True and old.get('identity')==identity:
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
                           cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=29.0,check=True)
    except subprocess.TimeoutExpired:
        failure='30 second watchdog expired'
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
            'deadline_s':30,'worker_error':failure,'cases':cases,
            'passed':failure is None and elapsed<=30 and all(row.get('passed') is True for row in cases.values())}
    atomic_json(receipt,result)
    return receipt,result
'''

def patched_text(text):
    text=text.replace("\ndef check_result(",PREFLIGHT+"\ndef check_result(",1)
    needle="        for game, order in LANES[lane]:"
    assert text.count(needle)==1
    text=text.replace(needle,"""        step = 'coach_probe'
        state()
        path, preflight = coach_preflight(folder,manifest['agents']['borrowed_eyes'][1])
        preflight_receipt = archive(path,lane,'metadata')
        state(coach_preflight=preflight_receipt,passed=preflight['passed'])
        if preflight['passed'] is not True:
            raise RuntimeError('Warmed Coach snapshot gate not confirmed; see archived coach-preflight.json')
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
    content['argon-coordinate.py']=patched_text(content['argon-coordinate.py'].decode()).encode()
    runner=content['g4-game.py'].decode()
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
