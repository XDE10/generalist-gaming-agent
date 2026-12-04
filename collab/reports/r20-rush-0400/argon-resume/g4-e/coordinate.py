"""Run the authorized, frozen G4 comparisons and verify Drive readback."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path('/content/gga-public-pair')
REMOTE = 'mydrive:gga_game_pool/g4_stage2/rush_argon_20261204'
FRAMES = 12000
SEED = 42
FLAGS = ('GGA_RTC_PREFETCH', 'GGA_BORROWED_EYES_CTL', 'GGA_CONTROLLER_AUDIT', 'GGA_DIR_COOLDOWN', 'GGA_SAFE_CONTROLLER')
LANES = {'e': (('s23_crate_vault', ('control_eyes_off', 'borrowed_eyes')),
                ('s22_sigil_deck', ('borrowed_eyes', 'control_eyes_off')),
                ('s24_gem_cascade', ('control_eyes_off', 'borrowed_eyes')))}
BITMAP = {'control_eyes_off': ('1', '0', '1', '1', '0'), 'borrowed_eyes': ('1', '1', '1', '1', '0')}
RCLONE = ['rclone', '--config', str(ROOT / 'drive.conf'),
          '--contimeout', '12s', '--timeout', '40s', '--retries', '2']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)

def archive(path, lane, subpath):
    target = f'{REMOTE}/{lane}/{subpath}/{path.name}'
    path_hash = digest(path)
    subprocess.run([*RCLONE, 'copyto', str(path), target], timeout=100, check=True)
    data = subprocess.check_output([*RCLONE, 'cat', target], timeout=70)
    if hashlib.sha256(data).hexdigest() != path_hash:
        raise RuntimeError(f'Drive readback differs for {target}')
    return {'uri': target, 'sha256': path_hash}

def wait_ready():
    end = time.monotonic() + 5400
    while time.monotonic() <= end:
        path = ROOT / 'prep.json'
        if path.exists():
            prep = json.loads(path.read_bytes())
            if prep.get('phase') == 'failed':
                raise RuntimeError('Runtime preparation failed; check prep.json and prepare.log')
            if prep.get('phase') == 'ready':
                server = prep['server']
                if (server.get('quantization') != 'auto-round' or
                        server.get('model', {}).get('model_type') != 'qwen4_exp' or
                        server.get('speculative_algorithm') not in ('NEXTN', 'EAGLE')):
                    raise RuntimeError('Flash-Next runtime receipt does not match')
                gpu = prep.get('gpu', '')
                if 'RTX PRO 6000' not in gpu and 'G4' not in gpu:
                    raise RuntimeError(f'Unexpected GPU: {gpu}')
                return prep
        time.sleep(8)
    raise TimeoutError('Elapsed waiting for prepared Flash-Next runtime')

def check_result(value, game, arm, agent_sha):
    required = {'game':game,'arm':arm,'seed':SEED,'frames':FRAMES,
                'coach_think':2000, 'agent_sha256':agent_sha,
                'feature_flags':dict(zip(FLAGS, BITMAP[arm])),
                'eligible_grids':FRAMES//4-1, 'controller_audit_enabled':True,
                'direction_cooldown_effective':arm=='borrowed_eyes'}
    if any(value.get(field) != expected for field, expected in required.items()):
        raise RuntimeError(f'Unexpected result identity for {game}/{arm}')
    if not (isinstance(value.get('coach_code_status_counts'),dict)
            and isinstance(value.get('controller_exceptions_top3'),list)
            and isinstance(value.get('coach_last_plan_and_code'),list)):
        raise RuntimeError(f'Missing controller audit summary for {game}/{arm}')
    score = value.get('raw_score')
    if score is None and game != 'cavebots':
        raise RuntimeError(f'Missing raw score for {game}/{arm}')
    if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
        raise RuntimeError(f'Invalid raw score for {game}/{arm}')

def main(lane):
    root_status = ROOT / 'argon-status.json'
    step = 'preparing'
    folder = ROOT / 'argon-g4-v2-results'
    folder.mkdir(exist_ok=True)
    archived_games = {}
    def state(**params):
        atomic_json(root_status, dict(lane=lane, phase=step, complete=list(archived_games), **params))
    try:
        state()
        manifest = json.loads((ROOT / 'argon-overlay-manifest.json').read_bytes())
        if lane not in LANES or manifest.get('overlay_version')!='argon-e-v2':
            raise RuntimeError('Wrong lane or overlay manifest version')
        for arm, (_, expected) in manifest['agents'].items():
            if digest(ROOT / arm / 'agent.py') != expected:
                raise RuntimeError(f'Agent package hash mismatch: {arm}')
        if manifest['agents']['control_eyes_off'][1] != manifest['agents']['borrowed_eyes'][1]:
            raise RuntimeError('E arms differ in source bytes')
        prep = wait_ready()
        waiver_path = ROOT / 'cpu-waiver.json'
        waiver = json.loads(waiver_path.read_bytes())
        if waiver.get('user_authorized_g4_override') is not True or waiver.get('passes_cpu_gate') is not False:
            raise RuntimeError('CPU gate override receipt missing')
        for game, order in LANES[lane]:
            work = folder / game
            work.mkdir(exist_ok=True)
            run = {}
            for arm in order:
                step = 'running'
                state(game=game, arm=arm)
                result = work / f'{arm}.json'
                trace = result.with_suffix('.trace.json')
                if not result.exists() or not trace.exists():
                    env = {**os.environ, **dict(zip(FLAGS, BITMAP[arm])),
                           'RUSH_GAME_ROOT':str(ROOT), 'PYTHONHASHSEED':'0'}
                    env.pop('RUSH_BASELINE_FIXTURE', None)
                    print('ARGON_ARM_START', lane, game, arm, flush=True)
                    subprocess.run([sys.executable, '-B', '-u', str(ROOT/'g4-game.py'), arm, game,
                                    str(FRAMES), str(result)], env=env, cwd=ROOT,
                                   timeout=1800, check=True)
                value = json.loads(result.read_bytes())
                check_result(value, game, arm, manifest['agents'][arm][1])
                step = 'archiving'
                state(game=game, arm=arm)
                objects = [archive(path,lane,game) for path in (result, trace)]
                for hud in value['hud']:
                    if Path(hud).name != hud:
                        raise RuntimeError('Malformed HUD filename')
                    objects.append(archive(work/hud,lane,game))
                run[arm] = dict(value, drive=objects)
            control, candidate = 'control_eyes_off','borrowed_eyes'
            c, t = run[control], run[candidate]
            raw_delta = t['raw_score']-c['raw_score'] if c['raw_score'] is not None and t['raw_score'] is not None else None
            report = dict(game=game, seed=SEED, episode_frames=FRAMES, order=order, arms=run,
                          raw_delta=raw_delta, rtc_cpu_gate_override=digest(waiver_path),
                          missed_grid_delta=t['missed_grids']-c['missed_grids'],
                          active_grid_delta=t['controller_active_grids']-c['controller_active_grids'],
                          survivor_raw_floor_passed=t['raw_score']>=2050 if game=='s21_survivor_draft' else None)
            final = work/'pair.json'
            atomic_json(final,report)
            archived_games[game] = archive(final,lane,game)
            print('ARGON_PAIR_ARCHIVED', lane, game, archived_games[game]['uri'], flush=True)
        step = 'archiving'
        state()
        summary = folder / f'lane-{lane}.json'
        atomic_json(summary, dict(lane=lane,games=archived_games, server=prep['server'],
                                  gpu=prep['gpu'], manifest=manifest,
                                  cpu_override=archive(waiver_path,lane,'metadata')))
        receipt = archive(summary,lane,'metadata')
        step = 'archived'
        state(receipt=receipt)
        print('ARGON_LANE_ARCHIVED', lane, receipt['uri'], flush=True)
    except BaseException:
        step = 'failed'
        state(error=traceback.format_exc()[-3500:])
        print('ARGON_LANE_FAILED', lane, flush=True)
        raise

if __name__ == '__main__':
    main(sys.argv[1])
