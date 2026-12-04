from difflib import unified_diff
import hashlib
import json
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
prior = here.parent/'cpu-shape-130'
src = prior/'candidate/agent.py'
target = here/'agent.py'
patch = unified_diff(src.read_text(encoding='utf-8').splitlines(keepends=True),
                     target.read_text(encoding='utf-8').splitlines(keepends=True),
                     'a/agent.py','b/agent.py')
(here/'actor-prefetch.patch').write_text(''.join(patch),encoding='utf-8',newline='\n')

def summarize(file):
    run = json.loads(file.read_bytes())
    assert (run['seed'],run['frames'],run['eligible_grids']) == (42,240,59)
    trace = file.with_suffix('.trace.json').read_bytes()
    data = json.loads(trace)
    steps = data['timings']
    actions = [r for r in steps if r['tool']!='skip' and r['ok'] and r['effective'] is not None]
    tail = [r for r in steps if 0 < r.get('program_left_s',0.0) <= .35]
    return dict(missed=run['missed_grids'],non_skip_effective=len(actions),eligible=run['eligible_grids'],
                explicit_skips=sum(r['tool']=='skip' for r in steps),deadline=run['deadline'],
                sampled_tail_grids=[r['frame'] for r in tail] if 'program_left_s' in steps[0] else None,
                tail_grid_program_left_s=[r['program_left_s'] for r in tail] if 'program_left_s' in steps[0] else None,
                score_source=run['score_source'],
                median_component_ms={key: round(1000*median(end-start for start,end,_ in rows),2)
                                     for key,rows in data['events'].items() if rows},
                agent_median_ms=round(1000*median(r['agent'][1]-r['agent'][0] for r in steps),2),
                agent_sha256=run['agent_sha256'],trace_sha256=hashlib.sha256(trace).hexdigest())

base = summarize(prior/'candidate.json')
candidate = summarize(here/'prefetch.json') if (here/'prefetch.json').is_file() else None
out = dict(fixture=dict(game='cavebots',seed=42,frames=240,fps=20,decision_grid_frames=4,
                       actor_mock_latency_ms=350,actor_mock_reply='tap ArrowUp',coach_enabled=False),
           control_130ms_same_session=summarize(here/'candidate.json') if (here/'candidate.json').is_file() else None,
           thresholds=dict(missed_max=12,non_skip_effective_min=28),base_130ms=base,prefetch=candidate,
           gate_passed=bool(candidate and candidate['missed']<=12 and candidate['non_skip_effective']>=28),
           initial_parallel_attempt=dict(wall_cap_130ms_game_s=11.65,wall_cap_prefetch_game_s=11.75,valid=False))
(here/'summary.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out))

