"""[提案] Approved CPU-only StartStep collection with the official 20 FPS SDK.

Input is a READY_FOR_CPU_CAPTURE plan from select_snapshot50.py. No game source
is parsed, no scoring reader/DOM is used, and no model server is started.
"""
from __future__ import annotations
import argparse
import dataclasses
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
import types
import urllib.parse
from collections import deque
from pathlib import Path
from snapshot_common import digest, insufficient, load_agent


def capture(config):
    from PIL import Image
    import numpy as np
    started = time.monotonic()
    root, target = Path(config['pool']).resolve(), Path(config['target']).resolve()
    row = config['row']
    if (not row.get('runnable') or not row.get('family_verified') or not row.get('family_evidence')
        or row.get('blocked_reasons') or row.get('split') in {'wild_holdout_primary','replicated_holdout','forge_holdout_blindspot'}
        or row.get('family_cluster_id') in {None,'','pulse-shared-source'}):
        raise ValueError('worker admission/family gate failed')
    plan_path=Path(config['plan_file'])
    if digest(plan_path)!=config['plan_sha256']:
        raise ValueError('plan changed after scheduling')
    source_plan=json.loads(plan_path.read_text(encoding='utf-8'))
    if source_plan['status']!='READY_FOR_CPU_CAPTURE' or row not in source_plan['selected']:
        raise ValueError('worker row absent from admitted plan')
    target.mkdir(parents=True, exist_ok=False)
    entry = (root/row['entry']).resolve()
    if not entry.is_relative_to(root) or not entry.is_file(): raise ValueError('entry path outside approved pool')
    if digest(entry).lower() != row['recorded_sha256'].lower(): raise ValueError('source hash changed')
    os.environ.update(GGA_HEADLESS='1', GGA_SEED=str(config['seed']), GGA_PAGE_QUERY='seed='+str(config['seed']))
    if config.get('browsers_path'): os.environ['PLAYWRIGHT_BROWSERS_PATH'] = config['browsers_path']
    chromium=config.get('chromium')
    if not chromium and os.name=='nt':
        chromium=next((str(p) for p in [Path('C:/Program Files/Google/Chrome/Application/chrome.exe'),
            Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')] if p.is_file()),None)
    if chromium:
        from playwright.async_api import BrowserType
        old_launch=BrowserType.launch
        async def launch_system(self,*args,**kwargs):
            if self.name=='chromium':kwargs['executable_path']=chromium
            return await old_launch(self,*args,**kwargs)
        BrowserType.launch=launch_system
    _, ns = load_agent(config['baseline'], config['sdk'], config['starter'], config['impl'], False, True)
    if ns['COACH_THINK'] != config['model']['coach_think']:
        raise ValueError('CPU snapshot model config differs from baseline Coach budget')
    if not hasattr(os,'getloadavg'):
        def unavailable_loadavg():raise OSError('load average unavailable')
        os.getloadavg=unavailable_loadavg
    # Game's registry import cannot load a per-game score reader.
    empty_readers = types.ModuleType('gga.readers'); empty_readers.READERS = {}
    sys.modules['gga.readers'] = empty_readers
    from gga import game as game_mod, browser as browser_mod
    from gga.protocol import Action, validate
    from gga.spec import GameSpec, DEFAULT_CONTROLS
    from gga.lockstep import FPS, CADENCE
    if (FPS, CADENCE) != (20, 4): raise RuntimeError('official cadence differs')
    class ApprovedSpec(GameSpec):
        @property
        def entry_path(self): return entry
    # A single neutral key; no identity or game-specific description reaches Agent.
    spec = ApprovedSpec(id='snapshot', title='', genre='', description='An unseen browser game.',
        entry=entry.name, viewport=(960,540), controls=DEFAULT_CONTROLS, minutes=25/60,
        start_policy=[], scoring=None, split='unassigned', published=False)
    game_mod.load_games = lambda: {'snapshot':spec}
    game_mod.READERS = {}
    browser_mod.ASSETS = entry.parent
    original_args=browser_mod.chromium_args
    browser_mod.chromium_args=lambda headless: [a for a in original_args(headless)
        if not a.startswith(('--use-angle=','--use-gl='))] + ['--use-gl=angle','--use-angle=swiftshader']
    blocked = []
    original_load = browser_mod.GameBrowser._load
    async def local_load(browser):
        allowed = urllib.parse.urlsplit(browser._url).netloc
        async def route(request_route):
            url = urllib.parse.urlsplit(request_route.request.url)
            if url.scheme=='http' and url.netloc==allowed:
                await request_route.continue_()
            else:
                blocked.append((url.scheme+'://'+url.netloc)[:160])
                await request_route.abort()
        await browser._ctx.route('**/*', route)
        if hasattr(browser._ctx, 'route_web_socket'):
            await browser._ctx.route_web_socket('**/*', lambda ws:ws.close())
        return await original_load(browser)
    browser_mod.GameBrowser._load = local_load
    agent = ns['Agent']()
    agent.gemma.step = lambda obs, tools:Action('skip')
    game = game_mod.Game('snapshot')
    observations, raw, actions = [], {}, []
    terminal, error, wall_capped = None, None, False
    try:
        game.initialize({'minutes':25/60, 'wall_s':config['case_wall_s']})
        tools = game.tools()
        while True:
            obs = game.get_observation()
            info = {k:v for k,v in obs.info.items() if k not in {'game_id','title','genre','url'}}
            obs = dataclasses.replace(obs, info=info)
            for t, picture in list(obs.history or []) + list(obs.frames or []): raw[round(t*20)] = picture
            raw[int(obs.frame)] = obs.image
            record = dict(frame=int(obs.frame), elapsed_s=obs.elapsed_s, info=info,
                last_action=obs.last_action, held=obs.held, program_left_s=obs.program_left_s,
                committed_program=obs.program, raw_history_frames=[round(t*20) for t,_ in obs.history],
                raw_window_frames=[round(t*20) for t,_ in obs.frames],
                startstep_on_menu=bool(getattr(agent,'on_menu',True)))
            observations.append(record)
            if int(obs.frame)>=500 or info.get('remaining_s')==0:
                terminal=int(obs.frame); break
            t0=time.monotonic()
            # The actual StartStep logic runs only at a free program boundary.
            action=Action('skip') if obs.program_left_s>0 else agent.step(obs,tools)
            params=validate(action.tool,action.params,*spec.viewport)
            receipt=game.handle_tool(action.tool,params)
            actions.append(dict(seq=len(actions)+1, observation_frame=obs.frame, tool=action.tool,
                                params=params, receipt=receipt, agent_seconds=time.monotonic()-t0))
        error=game.driver_error
        wall_capped=game.wall_capped is not None
    finally:
        game.stop()
    # Files and CPU colour state are generated after gameplay to avoid I/O-induced gaps.
    images=target/'frames'; images.mkdir()
    for f,picture in raw.items(): (images/f'{f:05d}.jpg').write_bytes(picture)
    q=ns['QwenAgent']()
    epoch=0; previous=None; previous_crop=None; seq_rows=[]
    for index, obs in enumerate(observations):
        image=Image.open(io.BytesIO(raw[obs['frame']])).convert('RGB')
        small=ns['_small'](image)
        delta=float(np.abs(small-previous).mean()) if previous is not None else None
        before=time.perf_counter_ns();q._update_crop(image,*spec.viewport)
        crop=list(q.fbox) if q.fbox else None
        drops=(obs['last_action'] or {}).get('dropped') or []
        if index and (crop!=previous_crop or (delta is not None and delta>.45) or
                      any(d.get('code') in {'reload','relaunch'} for d in drops)): epoch+=1
        receipt=obs['last_action'] or {}
        accepted=receipt.get('ok') is True and receipt.get('dropped',[])==[] if receipt else None
        frame_info=dict(path=f'frames/{obs["frame"]:05d}.jpg',sha256=hashlib.sha256(raw[obs['frame']]).hexdigest(),
                        frame=obs['frame'],scene_epoch=epoch,crop_box=crop)
        prior=next((a for a in reversed(actions[:index]) if a['receipt'].get('frame')==receipt.get('frame')
                    and a['tool']==receipt.get('tool')),None)
        causal=insufficient(accepted, delta is not None and delta>0,
                            obs['program_left_s']<=0)
        row_state=dict(image=frame_info,frame=obs['frame'],elapsed_s=obs['elapsed_s'],scene_epoch=epoch,
            crop_box=crop,last_action=receipt,last_action_seq=prior['seq'] if prior else None,
            source_action=prior,program_left_s=obs['program_left_s'],committed_program=obs['committed_program'],
            background_calibration=dict(calibrated=False,scene_epoch=epoch,crop_box=crop),
            causal_verdict=causal,host_visual_ms=(time.perf_counter_ns()-before)/1e6)
        seq_rows.append(row_state);previous=small;previous_crop=crop
    last20=seq_rows[-20:]
    contiguous=len(last20)==20 and all(b['frame']-a['frame']==4 for a,b in zip(last20,last20[1:]))
    status=('CENSORED_DEADLINE' if wall_capped else
            'COMPLETE' if terminal==500 and not error and contiguous else 'INSUFFICIENT_EVIDENCE')
    selected=[]
    for age in (8.,3.):
        older=[r for r in seq_rows[:-1] if r['elapsed_s']<=seq_rows[-1]['elapsed_s']-age+.6]
        if older and older[-1] not in selected:selected.append(older[-1])
    accepted_actions=[a for a in actions if a['tool']!='skip' and a['receipt'].get('ok') is True
                      and a['receipt'].get('dropped',[])==[]]
    # Menu state is explicitly a heuristic proxy, not a game-progress success label.
    package=dict(schema_version=1,evidence_state='[CPU 功能验证]',case_id=config['case_id'],
      family_cluster_id=row['family_cluster_id'],family_verified=True,sealed_family=False,mechanism=row['mechanism'],
      provenance=dict(inventory_sha256=config['inventory_sha256'],source_sha256=row['recorded_sha256'],
        agent_sha256=digest(config['baseline']),family_evidence=row['family_evidence'],
        runtime_admission_sha256=row['runtime_admission_sha256'],source_dirty=False,plan_sha256=config['plan_sha256'],
        collector_sha256=digest(__file__),helper_sha256=digest(Path(__file__).with_name('snapshot_common.py')),
        sdk_files={name:digest(Path(config['sdk'])/'gga'/name) for name in
                   ['game.py','browser.py','protocol.py','inputs.py','lockstep.py','spec.py']},
        controller_impl_files={name:digest(Path(config['impl'])/name) for name in
                   ['test_notebook.py','build.py','evidence.py','integration.py']}),
      capture=dict(status=status,seed=config['seed'],fps=20,cadence=4,game_seconds=(terminal or 0)/20,
        wall_seconds=time.monotonic()-started,gpu_used=False,routes_enabled=False,cpu_model=platform.processor() or platform.machine(),
        process_isolated=True,network_requests_blocked=True,blocked_origins=sorted(set(blocked)),
        browser_reused=False,startstep=insufficient(bool(accepted_actions),any(r['causal_verdict']['visual_response'] for r in seq_rows)),
        startstep_menu_proxy_left=any(not r['startstep_on_menu'] for r in observations),
        score_or_progress_delta=None,missed_grids=sum(max(0,(b['frame']-a['frame'])//4-1) for a,b in zip(observations,observations[1:])),
        driver_error=error,raw_20fps_frames=len(raw)),
      coach_inputs=dict(F_hist=[r['image'] for r in selected],F_curr=seq_rows[-1]['image'],
        CHANGES='Exact _plan_request CHANGES image is constructed by pack_requests.py from these RGB frames.',
        controls_brief=DEFAULT_CONTROLS,model_sha256=config['model']['model_sha256'],coach_think=ns['COACH_THINK'],
        contains_game_identity=False,contains_engine_state=False),s_seq=last20,
      observations=observations,actions=actions,raw_frame_index=sorted(raw),
      startstep_scope='Exact outer Agent with model step disabled; active programs finish before another probe.')
    (target/'package.json').write_text(json.dumps(package,ensure_ascii=False,indent=2),encoding='utf-8')
    return dict(case_id=config['case_id'],status=status,package_file=str(target/'package.json'),
                package_sha256=digest(target/'package.json'),wall_seconds=time.monotonic()-started,
                evidence_state='[CPU 功能验证]')


def kill_owned(process):
    if os.name=='nt':
        subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    else:
        import signal
        os.killpg(process.pid,signal.SIGTERM)
    try:process.wait(timeout=2)
    except subprocess.TimeoutExpired:process.kill()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--worker-config',type=Path)
    for key in ('plan','pool','baseline','sdk','starter','impl','model-config','out'):
        ap.add_argument('--'+key,type=Path)
    ap.add_argument('--browsers-path')
    ap.add_argument('--chromium')
    ap.add_argument('--max-cases',type=int)
    ap.add_argument('--seed',type=int,default=42)
    a=ap.parse_args()
    if a.worker_config:
        c=json.loads(a.worker_config.read_text(encoding='utf-8'))
        try:result=capture(c)
        except Exception as exc:result=dict(evidence_state='[CPU 功能验证]',case_id=c['case_id'],status='CAPTURE_ERROR',error=f'{type(exc).__name__}: {exc}')
        Path(c['result_file']).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(result,ensure_ascii=False),flush=True);return
    if any(getattr(a,k) is None for k in ('plan','pool','baseline','sdk','starter','impl','model_config','out')):
        ap.error('plan/pool/baseline/sdk/starter/impl/model-config/out are required')
    plan=json.loads(a.plan.read_text(encoding='utf-8'))
    if plan['status']!='READY_FOR_CPU_CAPTURE':raise ValueError('family/runtime gates remain open')
    rows=plan['selected']
    if a.max_cases is not None:
        if a.max_cases<1:raise ValueError('positive predeclared max-cases required')
        rows=rows[:a.max_cases]
    for row in rows:
        if not row.get('runnable') or not row.get('family_verified') or not row.get('family_evidence') or row.get('blocked_reasons'):
            raise ValueError('case not admitted')
        if row.get('split') in {'wild_holdout_primary','replicated_holdout','forge_holdout_blindspot'}:
            raise ValueError('sealed/special split excluded from capture')
        if row['family_cluster_id']=='pulse-shared-source':raise ValueError('pulse family excluded')
    model=json.loads(a.model_config.read_text(encoding='utf-8'))
    if model['model_sha256']!=model['baseline_model_sha256'] or model['coach_think']!=model['baseline_coach_think']:
        raise ValueError('model/think config changed')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'jobs').mkdir();(out/'cases').mkdir()
    started=time.monotonic();deadline=started+900;pending=deque(enumerate(rows,1));active=[];results=[]
    while pending or active:
        while pending and len(active)<4 and time.monotonic()<deadline:
            index,row=pending.popleft();case=f'case-{index:03d}'
            config={k:str(getattr(a,k).resolve()) for k in ('pool','baseline','sdk','starter','impl')}
            config.update(row=row,case_id=case,target=str(out/'cases'/case),seed=a.seed,
              result_file=str(out/'jobs'/(case+'-result.json')),case_wall_s=min(96,max(8,deadline-time.monotonic())),
              inventory_sha256=plan['inventory_sha256'],plan_sha256=digest(a.plan),plan_file=str(a.plan.resolve()),
              model=model,browsers_path=a.browsers_path,
              chromium=a.chromium)
            path=out/'jobs'/(case+'-config.json');path.write_text(json.dumps(config,ensure_ascii=False),encoding='utf-8')
            log=(out/'jobs'/(case+'.log')).open('w',encoding='utf-8')
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker-config',str(path)],
                stdout=log,stderr=subprocess.STDOUT,start_new_session=os.name!='nt')
            active.append((proc,config,log,time.monotonic()))
        for item in list(active):
            proc,c,log,began=item
            capped=time.monotonic()>=deadline or time.monotonic()-began>120
            if proc.poll() is None and not capped:continue
            if capped and proc.poll() is None:kill_owned(proc)
            log.close();active.remove(item)
            result=Path(c['result_file'])
            results.append(json.loads(result.read_text(encoding='utf-8')) if result.exists() else
                           dict(evidence_state='[CPU 功能验证]',case_id=c['case_id'],status='CENSORED_DEADLINE' if capped else 'WORKER_ERROR'))
        if time.monotonic()>=deadline:
            for index,row in pending:results.append(dict(evidence_state='[提案]',case_id=f'case-{index:03d}',status='NOT_STARTED_BUDGET'))
            pending.clear()
        if pending or active:time.sleep(.05)
    summary=dict(evidence_state='[CPU 功能验证]',wall_seconds=time.monotonic()-started,deadline_seconds=900,
        workers=4,gpu_used=False,score_or_progress_delta=None,plan_sha256=digest(a.plan),results=results,
        model_config=model,baseline=str(a.baseline.resolve()),sdk=str(a.sdk.resolve()),starter=str(a.starter.resolve()),impl=str(a.impl.resolve()))
    (out/'capture-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in {'results','model_config'}},ensure_ascii=False))


if __name__=='__main__':main()
