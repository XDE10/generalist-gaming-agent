from pathlib import Path
from types import SimpleNamespace
import asyncio,collections,gzip,hashlib,itertools,json,subprocess,zipfile
from replay_window import HERE, PAYLOAD, Inputs, Page

START=301
END=2701
HEAD=START/20
TAIL=END/20
TRACES = {
    'pr18': '00a0d71531d05833d760b217b9a89aa2c58c0a96d2195b2ca7e0ae4ca971dfaf',
    'without_receipt_text': '2b0f0d1c7b64669ac0f96f08291bbb5a94adcf6584edc5455d8a062667c445e3',
}
SOURCE_HASH='54084ca49d8f203043066d61b54f61bf6569451be82eb1ca2c1a56e75385e327'

def hist(values):
    return dict(collections.Counter(values).most_common())

async def replay(trace, finish):
    host=SimpleNamespace(frame=0,episode_frame=0,viewport=(800,800),frame_limit=3600)
    host.elapsed=lambda:host.frame/20
    host.page=Page(host)
    inputs=Inputs(host)
    replies={r['receipt']['frame']:r for r in trace['decisions']}
    assert len(replies)==len(trace['decisions'])
    for frame in range(finish):
        host.frame=host.episode_frame=frame
        row=replies.get(frame)
        if row is not None and row['receipt']['ok']:
            assert not row['receipt'].get('dropped')
            outcome=await inputs.start_at_point(row['tool'],row['params'])
            assert outcome.get('replaced')==row['receipt'].get('replaced'), (frame,outcome,row['receipt'])
        else:
            await inputs._lock_apply_due()
    return host.page.events

def stage(label,trace_hash):
    raw=(HERE/f'{label}.trace.json.gz').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==trace_hash
    trace=json.loads(gzip.decompress(raw))
    checkpoints=[c for c in trace['score_checkpoints'] if c['frame']<=END]
    events=asyncio.run(replay(trace,END))
    completed=subprocess.run(['node',str(HERE/'crate_replay_vm.cjs'),str(HERE/'crate-source-pinned.html')],
            input=json.dumps(dict(events=events,checkpoints=checkpoints)), text=True,
            capture_output=True,check=True,timeout=20)
    output=json.loads(completed.stdout)
    assert not output['checkpoint_mismatches'], output['checkpoint_mismatches']
    applied=[r for r in output['rows'] if START<=r['frame']<END]
    decisions=[r for r in trace['decisions'] if START<=r['receipt']['frame']<END]
    action_notes=hist(r['action_note'] for r in decisions if r['tool']!='skip')
    controls=[]
    for identity, rows in itertools.groupby(applied,key=lambda r:(r.get('code'),r['effect'],str(r['before']['hero']))):
        rows=list(rows)
        if identity[1] in ('wall','blocked_box') and len(rows)>1:
            controls.append(dict(code=identity[0],effect=identity[1],pos=rows[0]['before']['hero'],
                                 count=len(rows),frame_start=rows[0]['frame'],frame_end=rows[-1]['frame']))
    for i,row in enumerate(trace['decisions']):
        if i>0 and START<=row['frame']<END:
            prev=trace['decisions'][i-1]['coach_counters']
            before_after={k:row['coach_counters'][k]-prev[k] for k in ('calls','fallbacks','errors')}
            if any(before_after.values()):
                row['coach_delta']=before_after
    return dict(
      checkpoint_count=output['checkpoint_count'],checkpoint_mismatches=output['checkpoint_mismatches'],
      checkpoints=[c for c in checkpoints if c['frame']>=START],
      decisions=len(decisions),accepted=sum(r['receipt']['ok'] for r in decisions),
      tool_counts=hist(r['tool'] for r in decisions),route_counts=hist(r['policy_route'] or 'unset' for r in decisions),
      action_notes=action_notes,events=len(applied),effect_counts=hist(e['effect'] for e in applied),
      key_effect_counts=hist(f"{e.get('code','pointer')}:{e['effect']}" for e in applied),
      repeated_same_position_blocks=sorted(controls,key=lambda x:x['count'],reverse=True),
      coach_changes=[dict(frame=r['frame'],**r['coach_delta']) for r in trace['decisions'] if 'coach_delta' in r],
      events_timeline=applied,decision_timeline=decisions)

def main():
    with zipfile.ZipFile(PAYLOAD) as archive:
        source = archive.read('harness/games/S23_crate_vault/index.html')
    assert hashlib.sha256(source).hexdigest() == SOURCE_HASH
    (HERE/'crate-source-pinned.html').write_bytes(source)
    out = {arm: stage(arm, trace_hash) for arm, trace_hash in TRACES.items()}
    (HERE/'crate-stall-15-135.json').write_text(json.dumps({
      'frames':[START,END], 'seconds':[HEAD,TAIL], 'trace_limits':'No Coach PLAN/NEXT/CODE response bodies in either trace.',
      'arms':out},indent=2)+'\n',encoding='utf-8')
    for arm, data in out.items():
        print(arm, json.dumps({k:v for k,v in data.items() if k not in ('events_timeline','decision_timeline','checkpoints','key_effect_counts','action_notes','repeated_same_position_blocks','coach_changes')}))
        print('top action notes',list(data['action_notes'].items())[:12])
        print('repeat walls',data['repeated_same_position_blocks'][:8])
        print('coach transitions',data['coach_changes'])
        print('terminal samples',[(s['frame'],s['score'],s['phase']) for s in data['checkpoints'] if s['phase']!='playing'])

if __name__=='__main__': main()
