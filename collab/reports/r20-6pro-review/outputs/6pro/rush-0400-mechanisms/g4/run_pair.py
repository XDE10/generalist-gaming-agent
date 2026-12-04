"""[提案] Sequential, counterbalanced six-game x two-seed evaluation preparation.

--dry-run never queries a GPU/server and never starts a browser or inference.
A real run requires every enabled factor's CPU evidence gate before any episode.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path
from common import GAMES, SEEDS, canonical_sha, cpu_errors, flags, load_json, write_json
from evaluate_gate import evaluate
from run_episode import gpu_identity, prepare_plan

HERE=Path(__file__).resolve().parent


def jobs(candidate='combined'):
    result=[]
    for game_index,game in enumerate(GAMES):
        for seed_index,seed in enumerate(SEEDS):
            order=['baseline',candidate]
            if (game_index+seed_index)%2: order.reverse()
            pair_id=f'{game}-seed-{seed}'
            for arm in order:
                result.append(dict(pair_id=pair_id,game=game,seed=seed,arm=arm,pair_order=order))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--cpu-gate',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--dry-run',action='store_true')
    p.add_argument('--collect-only',action='store_true',help='collect reviewed results and evaluate; never query GPU/server or launch episodes')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    errors=[];plan=None;cpu=None
    try:
        plan=prepare_plan(a.plan);cpu=load_json(a.cpu_gate)
        candidate=plan.get('candidate_arm','combined')
        errors=cpu_errors(cpu,plan['factors'],plan['agents'][candidate]['notebook_sha256'],plan['_evidence_root'])
        a.out.resolve().relative_to(Path(plan['_evidence_root']).resolve())
    except (ValueError,OSError,TypeError,KeyError) as exc:
        candidate='combined';errors.append('preflight: '+str(exc))
    schedule=jobs(candidate)
    receipt=dict(evidence_state='提案',status='BLOCKED' if errors else 'READY_NOT_STARTED',
                 created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=schedule,
                 episode_count=24,requested_game_seconds=24*600,actual_gpu_seconds=None,errors=errors)
    write_json(a.out/'plan.json',receipt)
    if a.dry_run or errors:
        print(receipt['status']);return 2 if errors else 0
    # Only reached after enabled-factor gates pass. No GPU/server start or restart operation exists here.
    if not a.collect_only:
        identity=gpu_identity(plan['gpu_uuid']);write_json(a.out/'gpu-identity.json',identity)
    lock=a.out/'RUNNING.lock'
    try: lock_fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError: raise RuntimeError('evaluation output is already locked; inspect the existing run')
    os.close(lock_fd);records=[]
    try:
        for job in schedule:
            directory=a.out/job['pair_id']/job['arm']
            result=directory/'result.json'
            if a.collect_only and (directory/'result.reviewed.json').exists(): result=directory/'result.reviewed.json'
            if result.exists():
                # A completed result can be reused only when its entire pinned run identity matches.
                row=load_json(result)
                entry=plan['agents'][job['arm']]
                expected={'run_id':job['pair_id']+'/'+job['arm'],'game':job['game'],'seed':job['seed'],
                          'plan_sha256':plan['_plan_sha256'],
                          'source_sha':entry['source_sha'],'agent_sha256':entry['agent_sha256'],
                          'notebook_sha256':entry['notebook_sha256'],
                          'factor_flags':flags(plan['factors'],job['arm']=='baseline'),
                          'gpu_uuid':plan['gpu_uuid'],'pair_order':job['pair_order']}
                if any(row.get(k)!=v for k,v in expected.items()) or row.get('completed') is not True:
                    raise RuntimeError('existing episode identity/completion mismatch; use a new output directory')
            else:
                if a.collect_only: raise RuntimeError('missing episode in collect-only mode: '+str(result))
                if directory.exists(): raise RuntimeError('partial episode directory exists; retain it and choose a new output')
                env=os.environ.copy();env.update(flags(plan['factors'],job['arm']=='baseline'))
                env['PYTHONHASHSEED']=str(job['seed']);env.pop('RUSH_BASELINE_FIXTURE',None)
                command=[sys.executable,'-B','-u',str(HERE/'run_episode.py'),'--plan',str(a.plan.resolve()),
                         '--arm',job['arm'],'--game',job['game'],'--seed',str(job['seed']),
                         '--out',str(directory.resolve()),'--pair-id',job['pair_id'],'--order',*job['pair_order']]
                directory.parent.mkdir(parents=True,exist_ok=True)
                with (directory.parent/(job['arm']+'.log')).open('w',encoding='utf-8') as log:
                    completed=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=950)
                if completed.returncode or not result.exists():
                    raise RuntimeError('episode failed; later jobs stopped, see '+str(directory.parent/(job['arm']+'.log')))
                row=load_json(result)
            records.append(row);write_json(a.out/('runs-reviewed.json' if a.collect_only else 'runs.json'),records)
            # Stop an unsuccessful implementation immediately, without silently spending all 24 episodes.
            if row['arm'] != 'baseline' and row.get('midprogram_cuts',0):
                raise RuntimeError('candidate interrupted an active program; stopping')
            if row.get('raw_best') is None and row['game'] in plan['normalized_games']:
                raise RuntimeError('score reader unavailable; review saved HUD before spending further GPU')
        result=evaluate(records,cpu,plan['factors'],candidate,plan['_evidence_root'],plan['normalized_games'])
        write_json(a.out/('gate-reviewed.json' if a.collect_only else 'gate.json'),result);print(result['status'])
        return 0 if result['eligible_for_official_packaging'] else 2
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    try: raise SystemExit(main())
    except (RuntimeError,ValueError,OSError,subprocess.SubprocessError) as exc:
        print('BLOCKED:',str(exc));raise SystemExit(2)
