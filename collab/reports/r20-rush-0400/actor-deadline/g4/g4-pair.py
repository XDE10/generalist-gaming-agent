from pathlib import Path
import hashlib,json,subprocess,sys,time
root=Path('/content/gga-public-pair')
game=sys.argv[1]
work=root/'rush-results'/game
work.mkdir(parents=True,exist_ok=True)

def archive(path):
    remote=f'mydrive:gga_game_pool/g4_stage2/rush_actor_deadline_20261204/{game}/{path.name}'
    cmd=['rclone','--config',str(root/'drive.conf'),'--contimeout','12s','--timeout','45s']
    subprocess.run([*cmd,'copyto',str(path),remote],check=True,timeout=120)
    result=subprocess.check_output([*cmd,'cat',remote],timeout=75)
    assert hashlib.sha256(result).digest()==hashlib.sha256(path.read_bytes()).digest()
    return remote

try:
    start=time.monotonic()
    while True:
        prep_path=root/'prep.json'
        phase=json.loads(prep_path.read_bytes()).get('phase') if prep_path.exists() else None
        if phase=='ready': break
        if phase=='failed' or time.monotonic()-start>5300:
            raise RuntimeError(f'Preparation {phase}')
        time.sleep(12)
    run={}
    order=('baseline','candidate') if game=='cavebots' else ('candidate','baseline')
    for arm in order:
        path=work/f'{arm}.json'
        if not path.exists():
            subprocess.run([sys.executable,'-u',str(root/'g4-game.py'),arm,game,'12000',str(path)],
                cwd=root,timeout=900,check=True)
        run[arm]=json.loads(path.read_bytes())
        run[arm]['trace_drive']=archive(path.with_suffix('.trace.json'))
        run[arm]['summary_drive']=archive(path)
    if game=='cavebots':
        for jpg in work.glob('*-hud-*.jpg'):
            archive(jpg)
    final=work/'summary.json'
    final.write_text(json.dumps(dict(game=game,arms=run,missed_delta=run['candidate']['missed_grids']-run['baseline']['missed_grids']),indent=2))
    print('RUSH_ARCHIVED',archive(final),flush=True)
except Exception:
    print('RUSH_FAILED',game,flush=True)
    raise
