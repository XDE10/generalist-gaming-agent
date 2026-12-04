import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import traceback

root = pathlib.Path('/content/gga-public-pair')
job_path = pathlib.Path(sys.argv[1])
job = json.loads(job_path.read_bytes())
work = job_path.parent
case = job['case']
key = case['game']
order = ('upstream', 'pr18') if job['index'] % 2 == 0 else ('pr18', 'upstream')
remote = 'mydrive:gga_game_pool/g4_stage2/full_pool_fast180_20261204'
rclone = ['rclone', '--config', str(root/'drive.conf'), '--contimeout','12s','--timeout','40s','--retries','2']

def state(phase, **details):
    temp = work/'state.tmp'
    temp.write_text(json.dumps(dict(phase=phase, case=case, **details)))
    temp.replace(work/'state.json')

def archive(path, dest):
    subprocess.run([*rclone,'copyto',str(path),dest], timeout=80, check=True)
    stored = subprocess.check_output([*rclone,'cat',dest], timeout=50)
    if hashlib.sha256(stored).digest() != hashlib.sha256(path.read_bytes()).digest():
        raise RuntimeError(f'Drive readback mismatch: {dest}')

try:
    server = json.loads((root/'prep.json').read_bytes())
    if server['phase'] != 'ready':
        raise RuntimeError('Server preparation is not complete')
    scored = {}
    for arm in order:
        target = work/f'{arm}.json'
        state('running', arm=arm)
        if not target.is_file():
            subprocess.run([sys.executable,'-B','-u',str(root/'run_pair.py'),arm,case['split'], key,
                            str(case['seed']),str(case['frames']),str(target)], cwd=work,
                           env={**os.environ,'GGA_PAIR_ROOT':str(root),'PYTHONHASHSEED':'0'},
                           timeout=case['frames']/20+180,check=True)
        result = json.loads(target.read_bytes())
        if not result.get('ok'):
            raise RuntimeError(f'Invalid result: {target}')
        archive(target,f'{remote}/{key}/{arm}.json')
        scored[arm] = result
    original, updated = (scored[name] for name in ('upstream','pr18'))
    for field in ('seed','game_id','episode_frames','viewport','scoring','source_sha256'):
        if original[field] != updated[field]:
            raise RuntimeError(f'Pair identity differs in {field}')
    if (original['game_id'], original['seed'], original['episode_frames']) != (key,case['seed'],case['frames']):
        raise RuntimeError('Case manifest differs from actual runtime')
    if case['split'] == 'replicated_raw':
        if original['original_source_sha256'] != updated['original_source_sha256']:
            raise RuntimeError('Unmodified source identity differs')
        raw_scores = [row['raw_score'] for row in (original, updated)]
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in raw_scores):
            raise RuntimeError('Replicated raw score is unavailable or invalid')
        if any(row['normalized_score'] is not None or row.get('score_scope') != 'replicated_raw'
               for row in (original, updated)):
            raise RuntimeError('Replicated raw score scope is invalid')
        metric = {'score_scope': 'replicated_raw', 'raw_delta': raw_scores[1] - raw_scores[0]}
    else:
        metric = {'normalized_delta': updated['normalized_score'] - original['normalized_score']}
    result = work/'result.json'
    result.write_text(json.dumps(dict(case=case, order=order, arms=scored,
           session=job['session'], server=server, manifest=json.loads((root/'manifest.json').read_bytes()),
           **metric), indent=2, allow_nan=False))
    dest = f'{remote}/{key}/result.json'
    archive(result,dest)
    state('archived',drive=dest)
except Exception:
    state('failed', error=traceback.format_exc())
    raise
