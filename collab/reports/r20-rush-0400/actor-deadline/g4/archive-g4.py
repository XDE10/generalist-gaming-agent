from pathlib import Path
import concurrent.futures,hashlib,json,runpy,statistics,subprocess,sys,time
d=Path(__file__).resolve().parent
parent=d.parent/'full-pool-ab'
fn=runpy.run_path(str(parent/'publish-feedback.py'))
base='cavebots'
old=json.loads((d.parent/'public-four/results-a/public-case-2.json').read_bytes())
steps=sum(old['official_action_receipts'][k] for k in ('accepted_skip','accepted_non_skip','refused'))
historic=dict(eligible_grids=2999,skipped_grids=old['skipped_grid_points'],handled=steps,
    agent_step_mean_ms=1000*old['mean_agent_step_s'],agent_step_max_ms=1000*old['max_agent_step_s'],
    total_agent_step_s=steps*old['mean_agent_step_s'],browser_episode_wall_s=old['render_stats']['episode_wall_s'],
    coach_background_sum_s=old['coach_stats']['seconds'],controller_active_grids=old['controller_active_grids'],
    note='Agent stepping includes the sync Actor HTTP path and pacing; old artifact has no aligned request/browser spans. Coach time overlaps other work.')
(d/'historical-cavebots.json').write_text(json.dumps(historic,indent=2),encoding='utf-8')

def pull(remote):
    args=['wsl.exe','-e','bash','-lc','source ~/.proxy_env.sh; exec "$@"','rclone','rclone','cat',remote,'--contimeout','8s','--timeout','24s']
    return subprocess.check_output(args,timeout=45)
def analyze_result(receipt):
    link=receipt.read_text(encoding='utf-8-sig').strip().split()[-1]
    data=json.loads(pull(link))
    for arm,item in data['arms'].items():
        raw=pull(item['trace_drive'])
        log=json.loads(raw)
        timings=log['timings']
        events=log['events']
        item['trace_sha256']=hashlib.sha256(raw).hexdigest()
        item['timing_ms']={}
        for name,pairs in {**events,**{k:[r[k] for r in timings] for k in ('agent','observe','apply')}}.items():
            deltas=sorted((p[1]-p[0])*1000 for p in pairs)
            if deltas:
                item['timing_ms'][name]={'count':len(deltas),'p50':round(statistics.median(deltas),2),
                    'p95':round(deltas[int((len(deltas)-1)*.95)],2),'total':round(sum(deltas),2)}
        actor=events.get('actor_http',[])
        item['actor_http_by_coach_active_at_start']={str(active):{'count':len(rows),'median_ms':round(statistics.median(rows),2) if rows else None}
            for active in (False,True) for rows in [[1000*(p[1]-p[0]) for p in actor if p[2] is active]]}
        item['analysis_notes']='Spans overlap. Concurrent coach timing is observational and does not prove server queue contention.'
    p=d/(data['game']+'-paired-result.json')
    p.write_text(json.dumps(data,indent=2),encoding='utf-8')
    return p
def publish(paths,title):
    f=fn['publish']
    # Reuse the bounded GitHub publish primitive, scoped to the already-created deadline branch.
    import inspect
    src=inspect.getsource(f).replace("folder","folder")
    f.__globals__.update(branch='codex/rush-0400-actor-deadline',folder='collab/reports/r20-rush-0400/actor-deadline/g4')
    return f(paths,title)
if '--watch' in sys.argv:
    published=set()
    while len(published)<2:
        for receipt in d.glob('gga-rush-*.archived'):
            if receipt in published:continue
            try:
                publish([analyze_result(receipt)],'Archive measured Actor deadline G4 comparison')
                published.add(receipt)
            except Exception as exc: print(type(exc).__name__,str(exc)[-400:],flush=True)
        if len(published)<2: time.sleep(25)
else:
    paths=[d/n for n in ('historical-cavebots.json','g4-game.py','g4-pair.py','g4-status.py','build-g4-base.py','run-g4.sh','prepare-timing-test.py')]
    paths.extend(p for p in (d/'cpu-shape').glob('*.json') if not p.name.endswith('.trace.json'))
    publish(paths,'Archive CaveBots timing evidence and isolated evaluation harness')
