"""[CPU 功能验证] Exact observed-grid tables; never interpolate missing actions."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

def stats(values):
    values=sorted(values)
    if not values:return dict(n=0,mean_ms=None,p50_ms=None,p95_ms=None)
    return dict(n=len(values),mean_ms=statistics.mean(values),p50_ms=statistics.median(values),
                p95_ms=values[math.ceil(len(values)*.95)-1])

def convert(root):
    summaries={}; profiles={}
    for arm in ('control130','rtc'):
        path=root/(arm+'.json'); trace_path=root/(arm+'.trace.json')
        summary=json.loads(path.read_bytes());trace=json.loads(trace_path.read_bytes())
        summaries[arm]=summary
        rows=trace['timings']; byframe={r['frame']:r for r in rows}
        assert summary['eligible_grids']==59 and len(byframe)==len(rows)
        axis=[]
        for grid in range(1,60):
            frame=grid*4;r=byframe.get(frame)
            item=dict(evidence_state='[CPU 功能验证]',grid=grid,observation_frame=frame,
                game_time_s=frame/20,decision_recorded=r is not None,tool=None,params=None,
                input_accepted=None,received_frame=None,effective_frame=None,
                program_left_s=None,held_inputs=None,agent_ms=None,mode=None,
                visual_response=None,attributable_action_effect='INSUFFICIENT_EVIDENCE',
                score_or_progress_delta=None)
            if r:
                receipt=r.get('receipt') or {}; obs=r.get('obs') or {}
                item.update(tool=r['tool'],params=r['params'],
                    input_accepted=receipt.get('ok') is True and not receipt.get('dropped',[]),
                    received_frame=r.get('received'),effective_frame=r.get('effective'),
                    program_left_s=obs.get('program_left_s'),held_inputs=obs.get('held'),
                    agent_ms=(r['agent'][1]-r['agent'][0])*1000,mode=r.get('mode'))
            axis.append(item)
        assert sum(not r['decision_recorded'] for r in axis)==summary['missed_grids']
        with (root/(arm+'-59grid.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(axis[0]));w.writeheader()
            for row in axis:
                w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
        (root/(arm+'-59grid.json')).write_text(json.dumps(axis,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        profiles[arm]={k:stats([(v[1]-v[0])*1000 for v in values]) for k,values in trace['events'].items()}
        profiles[arm]['agent_step']=stats([(r['agent'][1]-r['agent'][0])*1000 for r in rows])
        origin=rows[0]['observe'][0]
        requests=[dict(evidence_state='[CPU 功能验证]',request_ordinal=i+1,
                       call_start_wall_s=v[0]-origin,mock_return_wall_s=v[1]-origin,
                       duration_ms=(v[1]-v[0])*1000,coach_overlap=v[2],
                       exact_source_frame=None,server_slot_reclaimed=None)
                  for i,v in enumerate(trace['events'].get('actor_http',[]))]
        (root/(arm+'-actor-events.json')).write_text(json.dumps(requests,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    result=dict(evidence_state='[CPU 功能验证]',fixture=dict(frames=240,fps=20,cadence=4,
                eligible_grids=59,actor_mock_latency_ms=350,coach_enabled=False),
                arms=summaries,components=profiles,
                source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  [root/'control130.json',root/'rtc.json',root/'control130.trace.json',root/'rtc.trace.json']},
                caveats=['Missing decision grids remain null; no synthetic skip or action is inserted.',
                         'One non-skip submission can cover multiple ticks; these are different denominators.',
                         'Raw response bytes are absent in this timing fixture; no causal pixel/score conclusion.',
                         'Component scopes may nest; do not add all component timings.',
                         'Mock Actor completion does not prove SGLang scheduler cancellation.'])
    (root/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({arm:{k:summaries[arm][k] for k in ('missed_grids','accepted_non_skip','nonterminal_non_skip','steps','passes_joint_gate','agent_sha256')} for arm in summaries},indent=2))
    print(json.dumps(profiles,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trial',type=Path)
    convert(p.parse_args().trial)
