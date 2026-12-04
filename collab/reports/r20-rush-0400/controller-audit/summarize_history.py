from pathlib import Path
import json,re,zipfile,sys
d=Path(__file__).resolve().parent
art=d.parents[1]
rows=[]
for f in sorted((art/'full-pool-ab/fast-results').glob('*.json')):
    x=json.loads(f.read_bytes())
    for arm,v in sorted(x['arms'].items()):
        rows.append(dict(suite='forge_180s',game=x['case']['game'],arm=arm,controller_active_grids=v['controller_active_grids'],
            coach_calls=v['coach_stats']['calls'],code_none=None,compile_rejections=None,runtime_exception_top3=None))
for f in sorted((art/'public-four').glob('results-*/public-case-?.json')):
    v=json.loads(f.read_bytes())
    rows.append(dict(suite='public_600s',game=v['game_id'],arm='pr18',controller_active_grids=v['controller_active_grids'],
         coach_calls=v['coach_stats']['calls'],code_none=None,compile_rejections=None,runtime_exception_top3=None))
pub=[]
for f in sorted((art/'public-four').glob('results-*/gga*.log')):
    text=f.read_text(encoding='utf-8')
    pub.append(dict(file=f.name,controller_detail_candidates={
        k:len(re.findall(v,text,re.I)) for k,v in
        dict(code_none=r'CODE\s*:\s*none',tracker_error=r'ctl tracker error:',
             sandbox_exception=r'controller.*(?:NameError|TypeError|KeyError|SyntaxError)').items()}))
result=dict(rows=rows,no_active_grid_episode_count=sum(r['controller_active_grids']==0 for r in rows),
            episodes=len(rows),raw_public_log_pattern_scan=pub,
            interpretation='No-active-grid episodes do not measure mount failure. Missing historical telemetry is null.')
(d/'historical-controller-coverage.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
assert len(rows)==16
print(json.dumps(result),flush=True)
