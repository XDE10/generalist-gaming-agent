"""Unit-check one complete G4 pair without a browser, GPU or game assets."""
import json
import os
from pathlib import Path
import runpy
from subprocess import CompletedProcess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

here = Path(__file__).resolve().parent
runner = runpy.run_path(str(here/'g4_factor_pair.py'))
seen = []
seed = runner['SEED']

def fake(argv, cwd, env, **kwargs):
    _, arm, game, frames, target = argv[-5:]
    assert 'RUSH_BASELINE_FIXTURE' not in env
    args = runner['ARMS'][arm]
    assert all(env[name] == value for name,value in args.items())
    seen.append(arm)
    Path(target).write_text(json.dumps(dict(
        arm=arm, game=game, seed=seed, frames=int(frames), eligible_grids=2999,
        agent_sha256=runner['sha'](cwd/'rtc/agent.py'), feature_flags=args,
        raw_score=2060 if arm=='rtc' else 2050, missed_grids=35,
    )),encoding='utf-8')
    return CompletedProcess(argv,0)

with TemporaryDirectory(dir=here) as temp:
    d = Path(temp)
    path = d/'fixture.json'
    path.write_text(json.dumps(dict(game='cavebots',eligible_grids=59,
                                    actor_mock_latency_ms=350,missed_grids=12,accepted_non_skip=28)))
    (d/'prep.json').write_text('{"phase":"ready"}')
    for arm in runner['ARMS']:
        (d/arm).mkdir()
        (d/arm/'agent.py').write_text('pass\n')
    with patch.object(sys.modules['subprocess'],'run',fake), patch.dict(os.environ,{'RUSH_BASELINE_FIXTURE':'1'}):
        for _ in range(2):
            runner['run'](d,d,path,'s21_survivor_draft')
    result = json.loads((d/'s21_survivor_draft/pair.json').read_bytes())
    assert result['raw_delta']==-10 and result['survivor_raw_floor_passed']
    assert seen==['rtc_borrowed_eyes','rtc']
print('Paired source/flags, Survivor floor, and resume verified with mocked episodes')
