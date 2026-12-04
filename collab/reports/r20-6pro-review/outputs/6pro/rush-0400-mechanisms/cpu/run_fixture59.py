import hashlib,importlib.util,json,os,random,sys,time
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from threading import Lock
from urllib.parse import urlencode

root=Path(os.environ.get('RUSH_GAME_ROOT','/content/gga-public-pair'))
arm,key,frames,out=sys.argv[1:]
frames=int(frames); target=Path(out); is_cave=key=='cavebots'
assert key=='cavebots' and frames==240
assert os.environ.get('RUSH_BASELINE_FIXTURE')=='1', 'CPU injection only'
target.parent.mkdir(parents=True,exist_ok=True)
os.environ.update(GGA_ROOT=str(root/'official'),GGA_GAMES_JSON=str(root/'official/games.json'),
    GGA_HEADLESS='1',GGA_SEED='42',PLAYWRIGHT_BROWSERS_PATH=str(root/'browsers'),
    HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
sys.path[:0]=[str(root/'harness'),str(root/'official')]
import numpy as np
from gga.lockstep import FPS,CADENCE
from gga.game import Game
from gga.protocol import validate,Action
from src.game_forge.lockstep_adapter import ForgeCase,EpisodeResult,_configure_game,load_forge_catalog,_episode_environment,_install_browser_launch
from scripts.run_wave16_g4_ab_suite import _terminal_truth
assert (FPS,CADENCE)==(20,4)
random.seed(0);np.random.seed(0)
spec=importlib.util.spec_from_file_location('rush_agent',Path(os.environ['RUSH_AGENT_PATH']))
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;m.NOTEBOOK_START_TIME=time.time();spec.loader.exec_module(m)
fixture=os.environ.get('RUSH_BASELINE_FIXTURE')=='1'
if fixture:
    if not hasattr(os,'getloadavg'):
        def getloadavg():
            raise OSError('load average unavailable')
        os.getloadavg=getloadavg
    m.MANAGER.ready=lambda: True
    def delayed_actor(*args,**kwargs):
        if (args[5] if len(args)>5 else kwargs.get('mode'))=='line':
            time.sleep(.35)
            return 'tap ArrowUp'
        return ''
    m.MANAGER.flash.generate=delayed_actor
elif not m.MANAGER.ready():
    raise RuntimeError('Inference model failed prewarm before game')
agent=m.Agent()
clock=time.perf_counter
events=defaultdict(list); timings=[]; hud=[]
lock=Lock(); is_coach=0
def timed(name,original):
    def call(*args,**kwargs):
        global is_coach
        fmt=kwargs.get('mode',args[5] if len(args)>5 else None)
        label=('actor_http' if fmt=='line' else 'other_generate') if name=='generate' else name
        began=clock()
        with lock:
            if label=='coach': is_coach+=1
            overlap=bool(is_coach) if label=='actor_http' else None
        try: return original(*args,**kwargs)
        finally:
            with lock:
                if label=='coach': is_coach-=1
                events[label].append([began,clock(),overlap])
    return call
m.MANAGER.flash.generate=timed('generate',m.MANAGER.flash.generate)
m.MANAGER.flash._converse=timed('coach',m.MANAGER.flash._converse)
def async_timed(name,original):
    async def call(*args,**kwargs):
        began=clock()
        try:return await original(*args,**kwargs)
        finally:events[name].append([began,clock(),None])
    return call

if fixture:
    for name in ('Scene','_small','ctl_view'):
        setattr(m,name,timed(name,getattr(m,name)))
    for name in ('_update_crop','_plan_request','_view'):
        setattr(m.QwenAgent,name,timed(name,getattr(m.QwenAgent,name)))
    m.CtlTracker.update=timed('ctl_track',m.CtlTracker.update)
    m.BACKGROUND_COACH.available=lambda:False
print('RUSH_START',key,arm,frames,flush=True)
with _episode_environment(42,urlencode({'seed':42})),ExitStack() as stack:
    if is_cave:
        _install_browser_launch(stack)
        game=Game(key); viewport=tuple(game.spec.viewport); truth={}
    else:
        conf=load_forge_catalog('blindspot')[key]
        viewport=tuple(conf['viewport'])
        case=ForgeCase(key,seed=42,episode_frames=frames,mode='compiler',holdout='blindspot')
        episode=EpisodeResult(key,False,42,case.mode,list(viewport),frames,'seed=42',dict(conf['scoring']))
        game=_configure_game(stack,case,conf,episode)
        truth=_terminal_truth(stack,game,frames,wild=False)
    stack.callback(game.stop)
    browser=game._browser
    assert browser.seed==42
    for name in ('_frame_eval','_shots_after'):
        setattr(browser,name,async_timed(name,getattr(browser,name)))
    game.initialize({'minutes':frames/(FPS*60)})
    previous=0; reports=0; tools=game.tools()
    while True:
        start=clock(); obs=game.get_observation(); ready=clock()
        frame=obs.frame
        assert previous<frame<=frames and not frame%CADENCE
        if is_cave and frame>=reports:
            path=target.parent/f'{arm}-hud-{frame:05d}.jpg'
            path.write_bytes(obs.image)
            hud.append(path.name); reports=frame+400
        if frame==frames:
            terminal=frame
            break
        obs=replace(obs,info={k:v for k,v in obs.info.items() if k not in ('game_id','title','genre')})
        captured = dict(last_action=obs.last_action, program_left_s=obs.program_left_s, program=obs.program, held=obs.held)
        enter=clock()
        action=agent.step(obs,tools)
        left=clock()
        assert isinstance(action,Action)
        params=validate(action.tool,action.params,*viewport)
        receipt=game.handle_tool(action.tool,params)
        done=clock()
        timings.append(dict(frame=frame,gap=(frame-previous)//CADENCE-1,observe=[start,ready],
            non_agent_s=enter-ready,agent=[enter,left],apply=[left,done],
            tool=action.tool,params=params,mode=getattr(agent.gemma,'mode',None),ok=receipt['ok'],receipt=receipt,obs=captured,received=receipt.get('received_frame'),effective=receipt.get('frame')))
        if frame//400 != previous//400: print('RUSH_FRAME',key,arm,frame,flush=True)
        previous=frame
    game._driver.result(timeout=20)
    assert not game.driver_error and browser.episode_frame==frames
    score=game.best_value if is_cave else truth['best_score']
missing=(terminal//CADENCE)-1-len(timings)
assert missing==sum(row['gap'] for row in timings)+(terminal-previous)//CADENCE-1
accepted_non_skip=sum(t['tool']!='skip' and t['ok'] and t['effective'] is not None for t in timings)
nonterminal_non_skip=sum(t['tool']!='skip' and t['ok'] and t['effective'] is not None and t['effective']<frames for t in timings)
summary=dict(evidence_state='CPU functional validation',actor_mock_latency_ms=350,coach_enabled=False,
  accepted_non_skip=accepted_non_skip,nonterminal_non_skip=nonterminal_non_skip,
  passes_joint_gate=missing<=12 and accepted_non_skip>=28,arm=arm,game=key,seed=42,frames=frames,raw_score=score,
  score_source=('sdk' if score is not None else 'missing_sdk_reader') if is_cave else 'forge_best_score',
  missed_grids=missing,eligible_grids=terminal//CADENCE-1,steps=len(timings),
  hud=hud,deadline=getattr(m,'ACTOR_DEADLINE_STATS',{}),coach=getattr(m,'COACH_STATS',{}),
  agent_sha256=hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest())
target.write_text(json.dumps(summary,indent=2),encoding='utf-8')
target.with_suffix('.trace.json').write_text(json.dumps(dict(timings=timings,events=events),separators=(',',':')),encoding='utf-8')
print('RUSH_RESULT',json.dumps(summary),flush=True)
