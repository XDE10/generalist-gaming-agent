import collections
import concurrent.futures
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
ART=HERE.parent.parent
OLD=ART/'colab-public-pair'
NEW=ART/'full-pool-ab'
CASE='s23_crate_vault'
PIN='c047ac77e3fef1bdc18361ec2d66d89a895db724'


def wsl_rclone(*args):
    return subprocess.check_output(['wsl.exe','-e','bash','-lc','source ~/.proxy_env.sh; exec "$@"',
        'rclone','rclone',*args,'--contimeout','8s','--timeout','20s'],timeout=36)


def download(item):
    label,row=item
    data=wsl_rclone('cat',row['trace_drive'])
    digest=hashlib.sha256(data).hexdigest()
    assert digest==row['decision_trace']['sha256']
    (HERE/f'{label}.trace.json.gz').write_bytes(data)
    trace=json.loads(gzip.decompress(data))
    assert trace['frames']==3600 and trace['seed']==42 and trace['game']==CASE
    return label,trace


def view(row):
    keys=('seed','episode_frames','source_sha256','viewport','raw_score','controller_active_grids',
          'official_action_receipts','coach_stats','wall_seconds')
    return {k:row[k] for k in keys}


def summarize(trace):
    prev=0
    previous=None
    score_changes=[]
    raw_score_drops=[]
    fallbacks=[]
    for x in trace['score_checkpoints']:
        best=x['best_score']
        assert best>=prev
        if best>prev:
            score_changes.append([x['frame'],best])
        prev=best
        if previous is not None and x['score']<previous:
            raw_score_drops.append([x['frame'],previous,x['score'],best,x['phase']])
        previous=x['score']
    decisions=trace['decisions']
    for i,r in enumerate(decisions):
        if r['coach_counters']['fallbacks']>(decisions[i-1]['coach_counters']['fallbacks'] if i else 0):
            fallbacks.append(r['frame'])
    counts=dict(collections.Counter(
        (r['policy_route'] or 'none')+':'+r['tool']
        for r in decisions
        if 301<=r['frame']<score_changes[-1][0]
    ))
    return dict(score_changes=score_changes,sampled_current_score_drops=raw_score_drops,
                fallback_frames=fallbacks,between_gain_action_counts=counts,
                n_checkpoints=len(trace['score_checkpoints']),score_read_errors=trace['read_errors'])


def canonical(row):
    return row['tool'],row['params']


def main():
    old=json.loads(subprocess.check_output(['git','-C',str(OLD/'evidence'),'show',
        f'{PIN}:collab/reports/r19-colab-public-pair/pair-2.json'],timeout=10))
    short=json.loads((NEW/'fast-results'/f'{CASE}.json').read_bytes())
    ablation=json.loads((NEW/'crate-ablation-summary.json').read_bytes())
    game_hash=short['arms']['pr18']['source_sha256']
    assert game_hash==old['arms']['pr18']['source_sha256']
    assert short['manifest']==old['manifest']|{'frames':3600} or (
        short['manifest']['arms']==old['manifest']['arms'] and short['manifest']['harness_revision']==old['manifest']['harness_revision'])
    assert all(data['arms']['pr18']['seed']==42 and data['arms']['pr18']['viewport']==[800,800] for data in (old,short,ablation))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        trace_future=pool.submit(lambda: dict(pool.map(download,ablation['arms'].items())))
        cloud_future=pool.submit(wsl_rclone,'lsf','mydrive:gga_game_pool/g4_stage2/r19_public_pair_20261204','--recursive')
        inventory=cloud_future.result().decode().splitlines()
        traces=trace_future.result()
    assert sorted(inventory)==sorted(['b/']+[f'b/{n}' for i in range(3)
        for n in (f'pair-{i}-pr18.json',f'pair-{i}-upstream.json',f'summary-{i}.json')])
    got={name:{r['frame']:r for r in t['decisions']} for name,t in traces.items()}
    first_difference=None
    comparison={}
    for left,right in [tuple(got)]:
        frames=sorted(got[left].keys() & got[right].keys())
        for frame in frames:
            a,b=got[left][frame],got[right][frame]
            if canonical(a)!=canonical(b):
                first_difference={'frame':frame,left:canonical(a),right:canonical(b)}
                break
        comparison=dict(first_differing_action_on_common_frame=first_difference,
                        common_decision_frames=len(frames), first_exclusive_frame=min(got[left].keys() ^ got[right].keys()))
    result={'long':{arm:view(row) for arm,row in old['arms'].items()},
            'short':{arm:view(row) for arm,row in short['arms'].items()},
            'long_drive_listing':inventory,
            'traced_short_ablation':{label:summarize(t) for label,t in traces.items()},
            'traced_short_ablation_alignment':comparison,
            'pinned_inputs':{'harness':old['manifest']['harness_revision'],'game_source_sha256':game_hash,
                'pr18':old['manifest']['arms']['pr18']['commit'],
                'short_server_max_running_requests':short['server']['server']['max_running_requests']}}
    out=HERE/'evidence.json'
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('traced_short_ablation','traced_short_ablation_alignment')},indent=2))


if __name__=='__main__':
    main()
