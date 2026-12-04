"""Run two G4 arms on one card using the same source, model, seed, and time."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

FRAMES = 12000
SEED = 42
SURVIVOR_FLOOR = 2050
GAMES = ('cavebots', 's21_survivor_draft', 's23_crate_vault', 's22_sigil_deck')
ARMS = {
    'rtc': {'GGA_RTC_PREFETCH':'1', 'GGA_BORROWED_EYES_CTL':'0'},
    'rtc_borrowed_eyes': {'GGA_RTC_PREFETCH':'1', 'GGA_BORROWED_EYES_CTL':'1'},
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_cpu_gate(receipt):
    expected = dict(game='cavebots', eligible_grids=59, actor_mock_latency_ms=350)
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError('RTC gate is for a different CPU fixture')
    for key in ('missed_grids','accepted_non_skip'):
        if type(receipt.get(key)) is not int or not 0 <= receipt[key] <= 59:
            raise ValueError(f'Invalid count: {key}')
    if (receipt['missed_grids'] > 12 or receipt['accepted_non_skip'] < 28 or
            receipt['missed_grids']+receipt['accepted_non_skip'] > 59):
        raise ValueError('RTC CPU gate failed')

def summary_ok(value, game, arm, agent_sha):
    identity = dict(game=game, arm=arm, seed=SEED, frames=FRAMES, agent_sha256=agent_sha,
                    feature_flags=ARMS[arm])
    if any(value.get(key) != data for key,data in identity.items()):
        raise RuntimeError(f'G4 result identity mismatch for {game}/{arm}')
    if value.get('eligible_grids') != FRAMES//4 - 1:
        raise RuntimeError(f'Incomplete G4 episode for {game}/{arm}')
    score = value.get('raw_score')
    if score is not None and (type(score) not in (int,float) or not math.isfinite(score)):
        raise RuntimeError(f'Invalid score for {game}/{arm}')
    if score is None and game != 'cavebots':
        raise RuntimeError(f'Missing Forge score for {game}/{arm}')

def run(root, workspace, evidence, game):
    verify_cpu_gate(json.loads(evidence.read_bytes()))
    prep = json.loads((root/'prep.json').read_bytes())
    if prep.get('phase') != 'ready':
        raise RuntimeError('Flash-Next runtime not ready')
    command = root/'g4-game.py'
    directory = workspace/game
    directory.mkdir(parents=True,exist_ok=True)
    agent = root/'rtc/agent.py'
    if (root/'rtc_borrowed_eyes/agent.py').read_bytes() != agent.read_bytes():
        raise RuntimeError('The pair must use identical source with feature flags')
    source_hash = sha(agent)
    order = tuple(ARMS)
    if GAMES.index(game) % 2:
        order = order[::-1]
    scores = {}
    for arm in order:
        out = directory/f'{arm}.json'
        if not out.is_file():
            env = {**os.environ, **ARMS[arm], 'RUSH_GAME_ROOT':str(root), 'PYTHONHASHSEED':'0'}
            env.pop('RUSH_BASELINE_FIXTURE', None)
            subprocess.run([sys.executable,'-B','-u',str(command),arm,game,str(FRAMES),str(out)],
                           cwd=root,env=env,timeout=900,check=True)
        value = json.loads(out.read_bytes())
        summary_ok(value,game,arm,source_hash)
        scores[arm] = value
    rtc, combined = (scores[name] for name in ARMS)
    baseline, candidate = rtc['raw_score'], combined['raw_score']
    survivor_guardrail = None
    if game == 's21_survivor_draft':
        survivor_guardrail = min(baseline, candidate) >= SURVIVOR_FLOOR
    report = {
        'game':game,'seed':SEED,'episode_frames':FRAMES,'order':order,'arms':scores,
        'raw_delta':None if baseline is None or candidate is None else candidate-baseline,
        'missed_grid_delta':combined['missed_grids']-rtc['missed_grids'],
        'survivor_raw_floor_passed':survivor_guardrail,
        'cpu_receipt_sha256':sha(evidence),
    }
    final = directory/'pair.json'
    final.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(final,flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('workspace',type=Path)
    parser.add_argument('evidence',type=Path)
    parser.add_argument('game',choices=GAMES)
    args = parser.parse_args()
    run(args.root,args.workspace,args.evidence,args.game)
