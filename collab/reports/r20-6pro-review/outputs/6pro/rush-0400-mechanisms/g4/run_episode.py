"""[提案] One offline, allowlisted 600s development episode using the staged official SDK.

Preparation only in this delivery: no GPU job has been started. Missing scores or
independent causal/safety annotations remain null and block the promotion gate.
"""
import argparse
import datetime
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlencode, urlparse
from common import (FLAGS, FORGE_IDS, GAMES, SCORE_GAMES, PUBLIC_IDS, SEEDS, canonical_sha, descriptor,
                    finite, flags, load_json, normalized, sha, valid_hash, write_json)

HERE = Path(__file__).resolve().parent


def prepare_plan(path):
    path = Path(path).resolve(); plan = load_json(path)
    if plan.get('schema_version') != 1 or plan.get('offline') is not True:
        raise ValueError('plan must use schema_version=1 and offline=true')
    factors = plan.get('factors')
    if not isinstance(factors, list) or not factors or len(factors) != len(set(factors)) or any(x not in FLAGS for x in factors):
        raise ValueError('invalid candidate factors')
    candidate = plan.get('candidate_arm', 'combined')
    if not isinstance(candidate,str) or not candidate or candidate == 'baseline':
        raise ValueError('invalid candidate arm')
    if set(plan.get('agents', {})) != {'baseline', candidate}:
        raise ValueError('plan needs precisely baseline and candidate agents')
    def resolve(value):
        if not isinstance(value, str) or not value: raise ValueError('missing staged path')
        q = Path(value); return (q if q.is_absolute() else path.parent/q).resolve()
    plan['_root'] = str(resolve(plan['runtime_root']))
    plan['_evidence_root'] = str(resolve(plan['evidence_root']))
    if not valid_hash(plan.get('harness_sha'),40): raise ValueError('exact harness Git SHA missing')
    runtime_files = plan.get('runtime_files', {})
    required_runtime = ('official/gga/game.py', 'official/gga/protocol.py', 'official/gga/inputs.py',
                        'official/gga/lockstep.py', 'harness/src/game_forge/lockstep_adapter.py',
                        'harness/scripts/run_wave16_g4_ab_suite.py')
    if set(runtime_files) != set(required_runtime):
        raise ValueError('pin the exact six SDK/evaluator runtime files')
    for name in required_runtime:
        if not valid_hash(runtime_files[name]) or sha(Path(plan['_root'])/name) != runtime_files[name]:
            raise ValueError('runtime file hash mismatch: '+name)
    if not isinstance(plan.get('gpu_uuid'),str) or not plan['gpu_uuid'].startswith('GPU-'):
        raise ValueError('reserve a particular non-H100 GPU UUID before running')
    if plan.get('max_running_requests') != 2 or plan.get('concurrent_games') != 1:
        raise ValueError('freeze MAXREQ=2 and one sequential game')
    if (plan.get('coach_think'),plan.get('coach_output_tokens'),plan.get('coach_max_tokens')) != (2000,1000,3000):
        raise ValueError('keep 2000 thinking + 1000 output = 3000 max_tokens for Coach')
    if plan.get('model_settings') != {'family':'Qwen3.8-Flash-Next','weights':'W4A16','drafting':'NEXTN'}:
        raise ValueError('model family, precision or drafting changed')
    if plan.get('cache_policy') != 'persistent_server_counterbalanced':
        raise ValueError('runner supports only the declared counterbalanced persistent-server protocol')
    sampling = plan.get('sampling_config')
    if sampling != {'actor_temperature':0.0,'coach_temperature':0.6,'coach_top_p':0.95,
                    'coach_top_k':20,'inference_seed':None,'policy':'pinned_backend_unseeded'}:
        raise ValueError('freeze original sampling; game seed is not an inference seed')
    trace_config = plan.get('trace_config')
    if trace_config != {'coach_capture':True,'save_observed_frames':True,'causal_state_capture':True}:
        raise ValueError('trace settings must be explicit and identical for both arms')
    server = urlparse(plan.get('server_url',''))
    if server.scheme != 'http' or server.hostname not in ('127.0.0.1','localhost') or server.username:
        raise ValueError('only the pre-existing loopback SGLang server is allowed')
    for kind in ('model_manifest','wheel_manifest','trace_extension'):
        entry = plan.get(kind,{})
        location = resolve(entry.get('path'))
        if not valid_hash(entry.get('sha256')) or sha(location) != entry['sha256']:
            raise ValueError(kind+' missing or hash mismatch')
        plan['_'+kind] = str(location)
    for arm, entry in plan['agents'].items():
        directory=resolve(entry.get('directory'))
        if not valid_hash(entry.get('source_sha'),40) or entry.get('source_dirty') is not False:
            raise ValueError('source provenance not frozen for '+arm)
        for filename, hashkey in (('agent.py','agent_sha256'),('agent.ipynb','notebook_sha256')):
            if not valid_hash(entry.get(hashkey)) or sha(directory/filename) != entry[hashkey]:
                raise ValueError('agent artifact mismatch '+arm+'/'+filename)
        source=(directory/'agent.py').read_text(encoding='utf-8')
        if 'solvers.dispatch' in source or 'from solvers ' in source:
            raise ValueError('sample routing must be absent')
        entry['_directory']=str(directory)
    if set(plan.get('games',{})) != set(GAMES): raise ValueError('exact six-game development allowlist required')
    if plan.get('normalized_games') not in (list(SCORE_GAMES),list(GAMES)):
        raise ValueError('predeclare five score-readable games or all six before running')
    for game, entry in plan['games'].items():
        source_id=entry.get('source_id')
        if game in FORGE_IDS and source_id != FORGE_IDS[game]: raise ValueError('Forge allowlist violation')
        if game in PUBLIC_IDS and source_id not in PUBLIC_IDS[game]: raise ValueError('official sample allowlist violation')
        if not valid_hash(entry.get('source_sha256')): raise ValueError('game asset SHA256 missing for '+game)
        asset=resolve(entry.get('asset_path'))
        # These are evaluation inputs only. Never add game identity to the agent.
        low=str(asset).lower()
        if any(x in low for x in ('wild_holdout_primary','replicated_holdout','pulse_fredygames')) or any(
                ('s%d_' % i) in low for i in range(24,31)):
            raise ValueError('sealed or family-conflicted path')
        if sha(asset) != entry['source_sha256']: raise ValueError('game asset mismatch for '+game)
        entry['_asset_path']=str(asset)
        if game in plan['normalized_games'] and (not entry.get('score_metric') or not entry.get('score_unit')):
            raise ValueError('score unit/metric must be fixed before running '+game)
        if game in plan['normalized_games'] and normalized(0.,entry.get('normalization_spec')) is None:
            raise ValueError('audited, preregistered normalization absent for '+game)
    plan['_plan_sha256']=sha(path)
    return plan


def gpu_identity(expected_uuid):
    done=subprocess.run(['nvidia-smi','--query-gpu=uuid,name','--format=csv,noheader,nounits'],
                        capture_output=True,text=True,timeout=10,check=True)
    rows=[line.split(',',1) for line in done.stdout.strip().splitlines()]
    found=next(((u.strip(),n.strip()) for u,n in rows if u.strip()==expected_uuid),None)
    if found is None or 'H100' in found[1].upper(): raise RuntimeError('GPU absent or forbidden H100')
    return {'uuid':found[0],'name':found[1]}


def check_server(plan):
    with urllib.request.urlopen(plan['server_url'].rstrip('/')+'/get_server_info',timeout=5) as response:
        info=json.load(response)
    args=info.get('server_args',info)
    if args.get('max_running_requests') != 2: raise RuntimeError('actual SGLang MAXREQ is not 2')
    # Persist only model/runtime fields, never API keys or SSL credentials.
    selected={k:args.get(k) for k in ('served_model_name','quantization','speculative_algorithm','max_running_requests')}
    selected['version']=info.get('version')
    # Match the pinned baseline service gate; retain the server's exact value in
    # selected/manifest rather than normalizing NEXTN to EAGLE or vice versa.
    if (selected['quantization'] not in ('auto-round','autoround') or
            selected['speculative_algorithm'] not in ('NEXTN','EAGLE')):
        raise RuntimeError('actual model quantization/drafting differs from the pinned runtime')
    return selected


def run(plan_path, arm, game_key, seed, out, pair_id, order):
    plan=prepare_plan(plan_path); candidate=plan.get('candidate_arm','combined')
    if arm not in ('baseline',candidate) or game_key not in GAMES or seed not in SEEDS:
        raise ValueError('unknown experiment identity')
    out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=False)
    evidence_root=Path(plan['_evidence_root']); out.relative_to(evidence_root)
    run_id=pair_id+'/'+arm; config=plan['agents'][arm]; game_config=plan['games'][game_key]
    gpu=gpu_identity(plan['gpu_uuid']); server=check_server(plan)
    root=Path(plan['_root']); official=root/'official'; harness=root/'harness'
    os.environ.update(flags(plan['factors'],baseline=arm=='baseline'))
    os.environ.update(GGA_ROOT=str(official),GGA_GAMES_JSON=str(official/'games.json'),GGA_HEADLESS='1',
                      GGA_SEED=str(seed),PLAYWRIGHT_BROWSERS_PATH=str(root/'browsers'),
                      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false',GGA_O1_DIR=str(root/'upstream/o1'))
    os.environ.pop('RUSH_BASELINE_FIXTURE',None)
    sys.path[:0]=[str(harness),str(official)]
    import numpy as np
    from gga.lockstep import FPS,CADENCE
    from gga.game import Game
    from gga.protocol import Action,validate
    from src.game_forge.lockstep_adapter import (ForgeCase,EpisodeResult,_configure_game,load_forge_catalog,
                                                 _episode_environment,_install_browser_launch)
    from scripts.run_wave16_g4_ab_suite import _terminal_truth
    if (FPS,CADENCE)!=(20,4): raise RuntimeError('SDK lockstep differs from 20FPS / 4 frames')
    random.seed(seed);np.random.seed(seed)
    spec=importlib.util.spec_from_file_location('gga_evaluated_agent',Path(config['_directory'])/'agent.py')
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    module.NOTEBOOK_START_TIME=time.time();spec.loader.exec_module(module)
    if (module.COACH_THINK != plan['coach_think'] or
            module.FlashNextBackend.timing.get('PLAN_MAX_TOKENS') != plan['coach_output_tokens']):
        raise RuntimeError('actual Coach thinking/output budgets changed')
    planned_url, actual_url = urlparse(plan['server_url']), urlparse(module.FLASH_URL)
    if (actual_url.scheme != 'http' or actual_url.hostname not in ('127.0.0.1','localhost') or
            actual_url.port != planned_url.port or actual_url.path.rstrip('/') != planned_url.path.rstrip('/')):
        raise RuntimeError('agent and audited server URLs differ')
    if module.SERVED_MODEL_NAME != server['served_model_name']:
        raise RuntimeError('agent model alias and audited server differ')
    if not module.MANAGER.ready(): raise RuntimeError('model prewarm unavailable; do not start/restart a server here')
    agent=module.Agent()
    capture_spec=importlib.util.spec_from_file_location('gga_audit_capture',plan['_trace_extension'])
    capture_mod=importlib.util.module_from_spec(capture_spec);capture_spec.loader.exec_module(capture_mod)
    images=out/'images'; images.mkdir()
    def sink(key,payload,metadata):
        safe=key.replace(':','_').replace('/','_'); filename=safe+'.bin'
        (images/filename).write_bytes(payload);write_json(images/(safe+'.json'),metadata)
    capture=capture_mod.CoachTraceExtension(agent.gemma,config['source_sha'],snapshot_sink=sink)
    started=time.perf_counter(); started_at=datetime.datetime.now(datetime.timezone.utc).isoformat()
    rows=[]; previous=0; terminal=None; score=None; truth={}; frame_hashes={}; failure=None
    def save_frames(obs):
        items=list(getattr(obs,'history',()) or ())+list(getattr(obs,'frames',()) or ())
        items.append((obs.elapsed_s,obs.image)); refs=[]
        for elapsed,jpeg in items:
            frame=int(round(elapsed*20)); digest=__import__('hashlib').sha256(jpeg).hexdigest()
            if frame_hashes.get(frame)!=digest:
                filename=f'frame-{frame:05d}-{digest[:10]}.jpg';(images/filename).write_bytes(jpeg)
                frame_hashes[frame]=digest
            else: filename=f'frame-{frame:05d}-{digest[:10]}.jpg'
            refs.append({'frame':frame,'sha256':digest,'path':'images/'+filename})
        return refs
    with _episode_environment(seed,urlencode({'seed':seed})),ExitStack() as stack:
        source_id=game_config['source_id']
        if game_key in PUBLIC_IDS:
            _install_browser_launch(stack); game=Game(source_id);viewport=tuple(game.spec.viewport)
        else:
            conf=load_forge_catalog('blindspot')[source_id]  # Select S21/S22/S23 metadata only.
            viewport=tuple(conf['viewport'])
            case=ForgeCase(source_id,seed=seed,episode_frames=12000,mode='compiler',holdout='blindspot')
            episode=EpisodeResult(source_id,False,seed,case.mode,list(viewport),12000,'seed='+str(seed),dict(conf['scoring']))
            game=_configure_game(stack,case,conf,episode);truth=_terminal_truth(stack,game,12000,wild=False)
        stack.callback(game.stop);browser=game._browser
        actual_entry = Path(game.spec.entry_path).resolve()
        if actual_entry != Path(game_config['_asset_path']) or sha(actual_entry) != game_config['source_sha256']:
            raise RuntimeError('configured SDK game asset differs from the pinned allowlist entry')
        scoring = game.spec.scoring
        if isinstance(scoring,dict) and game_key in plan['normalized_games']:
            if scoring.get('metric') != game_config['score_metric']:
                raise RuntimeError('SDK/evaluator score metric differs from the preregistered metric')
            for name in ('floor','reference','direction'):
                if name in scoring and scoring[name] != game_config['normalization_spec'].get(name):
                    raise RuntimeError('normalization differs from actual game scoring: '+name)
        if browser.seed!=seed: raise RuntimeError('browser seed mismatch')
        game.initialize({'minutes':10});tools=game.tools()
        try:
            while True:
                t0=time.perf_counter();obs=game.get_observation();ready=time.perf_counter();frame=obs.frame
                if not (type(frame)is int and previous<frame<=12000 and frame%4==0):
                    raise RuntimeError('invalid SDK observation frame')
                refs=save_frames(obs)
                if frame==12000: terminal=frame;break
                obs=replace(obs,info={k:v for k,v in obs.info.items() if k not in ('game_id','title','genre')})
                capture.begin_observation(obs);enter=time.perf_counter()
                action=agent.step(obs,tools);left=time.perf_counter()
                if not isinstance(action,Action): raise RuntimeError('agent returned a non-SDK Action')
                params=validate(action.tool,action.params,*viewport)
                receipt=game.handle_tool(action.tool,params);done=time.perf_counter()
                row=dict(frame=frame,gap=(frame-previous)//4-1,observation_wall=[t0,ready],
                         before_agent_s=enter-ready,agent_wall=[enter,left],apply_wall=[left,done],
                         tool=action.tool,params=params,receipt=receipt,image_refs=refs,
                         last_action=obs.last_action,held=obs.held,program=obs.program,program_left_s=obs.program_left_s)
                host=getattr(agent.gemma,'_be_host',getattr(agent.gemma,'_modal_evidence',None))
                if host is not None:
                    row['causal_state']={'frame':host.frame,'epoch':host.epoch,'result':host.result,
                                         'bad':dict(host.bad),'cooling':{str(k):v for k,v in host.cooling.items()}}
                row['controller_events_tail'] = list(getattr(agent.gemma,'ctl_events',()))[-16:]
                row['rtc_counters'] = dict(getattr(module,'ACTOR_DEADLINE_STATS',{}))
                modal = getattr(agent.gemma,'_modal_gate',None)
                if modal is not None:
                    row['modal_state'] = {k:getattr(modal,k,None) for k in
                                          ('count','armed_epoch','armed_frame','release_sent','open_until','probes','reason')}
                capture.extend_row(row);rows.append(row);previous=frame
                if frame//400 != (frame-4)//400: print('G4_FRAME',game_key,arm,seed,frame,flush=True)
            game._driver.result(timeout=20)
            if game.driver_error or browser.episode_frame!=12000: raise RuntimeError('browser did not complete 12000 frames')
            score=game.best_value if game_key in PUBLIC_IDS else truth.get('best_score')
        except Exception as exc:
            failure={'type':type(exc).__name__,'message':str(exc)[:300]}
        actual_frames=browser.episode_frame
    capture.close()
    if sha(Path(config['_directory'])/'agent.py')!=config['agent_sha256']:
        failure={'type':'SourceChanged','message':'Agent bytes changed during episode'}
    scored=game_key in plan['normalized_games']
    raw=float(score) if finite(score) else None; norm=normalized(raw,game_config.get('normalization_spec')) if scored else None
    missed=2999-len(rows) if terminal==12000 else None
    source='official_sdk' if game_key in PUBLIC_IDS else 'audited_evaluator'
    missing=[]
    if raw is None and scored: missing.append('raw score unavailable; independent HUD review required')
    if any(not isinstance(r.get('audit_extension'),dict) or r['audit_extension'].get('lost_events') or
           r['audit_extension'].get('audit_errors') for r in rows):
        missing.append('Coach/controller capture incomplete; retain missing evidence and rerun after capture repair')
    # No detector currently independently verifies these full-episode counters.
    # They deliberately remain null until a reviewer binds a safety audit to this run.
    safety={k:None for k in ('unknown_penalties','stale_reply_attaches','modal_false_positives',
                            'confirmed_defeat_opportunities','recovered_confirmed_defeats')}
    cuts=sum(bool(r['receipt'].get('replaced')) and r['program_left_s']>0 for r in rows)
    safety['midprogram_cuts']=cuts
    if arm != 'baseline': missing.append('independent full-episode safety/modal audit unavailable')
    manifest=dict(evidence_state='开发对照',run_id=run_id,pair_id=pair_id,plan_sha256=plan['_plan_sha256'],
                  started_at_utc=started_at,source=config,server=server,gpu=gpu,
                  game=game_key,seed=seed,requested_frames=12000,actual_frames=actual_frames,
                  source_dirty=False,offline=True,score_access='evaluator only; no score hook sent to agent')
    write_json(out/'manifest.json',manifest)
    write_json(out/'trace.json',{'evidence_state':'开发对照','run_id':run_id,'decisions':rows,
                               'capture_note':'Only observed SDK frames are stored; history gaps are not fabricated.'})
    score_audit=dict(evidence_state='开发对照',run_id=run_id,
                     status=('VERIFIED' if raw is not None else 'MISSING') if scored else 'EXCLUDED_BY_PREREGISTERED_CONTRACT',
                     raw_best=raw,score_source=source,score_metric=game_config['score_metric'],
                     score_unit=game_config['score_unit'],actual_frames=actual_frames,
                     exclusion_reason=None if scored else 'CaveBots SDK reader unavailable; guarded by missed-grid and verified-recovery metrics')
    write_json(out/'score-audit.json',score_audit)
    write_json(out/'safety-audit.json',dict(evidence_state='开发对照',run_id=run_id,
               status='REFERENCE_BASELINE_UNASSESSED' if arm=='baseline' else 'MISSING',**safety))
    record=dict(evidence_state='开发对照',arm=arm,game=game_key,seed=seed,run_id=run_id,pair_id=pair_id,pair_order=order,
                plan_sha256=plan['_plan_sha256'],
                source_sha=config['source_sha'],source_dirty=False,notebook_sha256=config['notebook_sha256'],
                agent_sha256=config['agent_sha256'],factor_flags=flags(plan['factors'],arm=='baseline'),
                model_manifest_sha256=plan['model_manifest']['sha256'],wheel_manifest_sha256=plan['wheel_manifest']['sha256'],
                harness_sha=plan['harness_sha'],gpu_uuid=gpu['uuid'],gpu_name=gpu['name'],coach_think=module.COACH_THINK,
                coach_output_tokens=module.FlashNextBackend.timing['PLAN_MAX_TOKENS'],
                coach_max_tokens=module.COACH_THINK+module.FlashNextBackend.timing['PLAN_MAX_TOKENS'],
                sampling_config_sha256=canonical_sha(plan['sampling_config']),model_settings=plan['model_settings'],
                trace_config_sha256=canonical_sha(plan['trace_config']),sample_routing=False,frames=12000,actual_frames=actual_frames,
                fps=20,cadence=4,eligible_grids=2999,missed_grids=missed,steps=len(rows),completed=terminal==12000 and failure is None,
                errors=int(failure is not None),failure=failure,wall_seconds=time.perf_counter()-started,
                raw_best=raw,normalized=norm,score_source=source,score_metric=game_config['score_metric'],score_unit=game_config['score_unit'],
                normalization_spec=game_config.get('normalization_spec'),normalization_spec_sha256=canonical_sha(game_config.get('normalization_spec')),
                normalized_games=plan['normalized_games'],
                game_source_sha256=game_config['source_sha256'],max_running_requests=2,concurrent_games=1,cache_policy=plan['cache_policy'],
                missing_evidence=missing,**safety)
    record['artifacts']={name:descriptor(out/filename,evidence_root) for name,filename in
                         (('manifest','manifest.json'),('timing_trace','trace.json'),('causal_trace','trace.json'),
                          ('score_audit','score-audit.json'),('safety_audit','safety-audit.json'))}
    write_json(out/'result.json',record)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--arm',required=True)
    p.add_argument('--game',choices=GAMES,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--pair-id',required=True)
    p.add_argument('--order',nargs=2,required=True)
    a=p.parse_args()
    try:
        r=run(a.plan,a.arm,a.game,a.seed,a.out,a.pair_id,a.order)
        print('COMPLETE_WITH_MISSING_EVIDENCE' if r['completed'] else 'RUN_FAILED')
        raise SystemExit(0 if r['completed'] else 2)
    except Exception as exc:
        # Preserve a concrete preflight failure without inventing scores or counters.
        target=a.out.parent/(a.out.name+'-blocked.json')
        write_json(target,{'evidence_state':'提案','status':'BLOCKED_PREFLIGHT','error_type':type(exc).__name__,
                           'reason':str(exc)[:500],'official_score':None})
        print('BLOCKED_PREFLIGHT');raise SystemExit(2)
