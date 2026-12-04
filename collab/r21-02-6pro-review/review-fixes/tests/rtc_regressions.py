"""Independent before/after CPU regressions on notebook entry source.

All images and observations are synthetic. The external SDK is a declared stub;
this suite does not replace the fixed 350 ms / 59-grid SDK fixture or GPU gates.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import traceback
import types
import platform
from datetime import datetime, timezone
from concurrent.futures import Future
import numpy as np
from runtime_loader import load_notebook, new_agent, observation, cleanup, TOOLS, Action


def demand(ok, message):
    if not ok:
        raise AssertionError(message)


class Token:
    def __init__(self): self.cancelled = False
    def cancel(self): self.cancelled = True


def busy_program(first, start, end):
    steps = first.arguments.get('steps', ())
    s = next((s for s in steps if s.get('duration_ms', 0)), None)
    if s is None:
        s = dict(keys=['ArrowUp'], buttons=[], x=56, y=40)
    return [dict(start_frame=start, end_frame=end,
                 keys=s.get('keys', []), buttons=s.get('buttons', []),
                 x=s.get('x'), y=s.get('y'))]


def compiler_reset(ns):
    c = ns['Compiler'](112,80,ns['ToolTable'](TOOLS),None)
    c.compile(ns['parse_program']('hold ArrowRight 400'),True)
    prior = c.committed_ms
    c.compile(ns['parse_program']('tap ArrowLeft'),True)
    demand(c.committed_ms == 0, f'finite -> native tap leaked committed_ms={c.committed_ms}')
    c.compile(ns['parse_program']('hold ArrowRight'),True)
    c.compile([],True)
    demand(getattr(c,'open_tail_ms',0) == c.committed_ms == 0, 'empty compile retained timing')
    return dict(prior_timed_ms=prior, after_tap_ms=c.committed_ms)


def compiler_actual_open_tail(ns):
    table = ns['ToolTable'](TOOLS)
    table.max_dur = 100
    c = ns['Compiler'](112,80,table,None)
    action = c.compile(ns['parse_program']('hold ArrowRight 400; hold ArrowLeft'),True)
    demand(c.committed_ms == 100, f'clamped actual finite prefix expected 100, got {c.committed_ms}')
    demand(getattr(c,'open_tail_ms',None) == 100, 'open tail must record emitted 100 ms, not requested 1600')
    return dict(committed_ms=c.committed_ms, open_tail_ms=c.open_tail_ms, action=action.arguments)


def open_tail_update(ns):
    a,info = new_agent(ns, command='hold ArrowRight')
    first=a.step(observation(400,info),TOOLS)
    a.gemma.ctl.fn=lambda s:'hold ArrowLeft'
    o=observation(404,info,left=1.6,receipt=dict(tool='sequence',ok=True,received_frame=401,frame=404),
        program=busy_program(first,404,436),held={'keys':['ArrowRight'],'buttons':[]})
    second=a.step(o,TOOLS)
    demand(second.tool=='sequence' and second.arguments['steps'][0]['keys']==['ArrowLeft'],
        f'next grid did not replace open tail: {second.tool}, mode={a.gemma.mode}')
    a.gemma.ctl.fn=lambda s:'hold ArrowUp'
    third=a.step(observation(408,info,left=1.6,
        receipt=dict(tool='sequence',ok=True,received_frame=405,frame=408),
        program=busy_program(second,408,440),held={'keys':['ArrowLeft'],'buttons':[]}),TOOLS)
    demand(third.tool=='sequence' and third.arguments['steps'][0]['keys']==['ArrowUp'],
           'second consecutive change of direction was not delivered')
    return {'actions':[first.arguments,second.arguments,third.arguments]}


def unknown_owner_protected(ns):
    for variant in ('missing','refused','stale','other_state'):
        a,info=new_agent(ns,command='hold ArrowRight')
        first=a.step(observation(400,info),TOOLS)
        a.gemma.ctl.fn=lambda s:'hold ArrowLeft'
        receipt=dict(tool='sequence',ok=True,received_frame=401,frame=404)
        p=busy_program(first,404,436)
        if variant=='missing': receipt.pop('received_frame')
        if variant=='refused': receipt['ok']=False
        if variant=='stale': receipt.update(received_frame=397,frame=400)
        if variant=='other_state': p[0]['keys']=['ArrowDown']
        got=a.step(observation(404,info,left=1.6,receipt=receipt,program=p),TOOLS)
        demand(got.tool=='skip', f'{variant} owner allowed replacement: {got.tool}')
    return {'variants':['missing','refused','stale','other_state'],'all_preserved':True}


def finite_protected(ns):
    outputs=[]
    for command in ('tap ArrowUp 3','hold ArrowRight 500','drag 100 100 500 500',
                    'tap ArrowUp; hold ArrowLeft 400; click 200 200'):
        a,info=new_agent(ns,command=command)
        first=a.step(observation(400,info),TOOLS)
        a.gemma.ctl.fn=lambda s:'hold ArrowDown'
        second=a.step(observation(404,info,left=.2,
            receipt=dict(tool=first.tool,ok=True,received_frame=401,frame=404),
            program=busy_program(first,404,408)),TOOLS)
        demand(second.tool=='skip',f'timed program interrupted: {command}')
        if hasattr(a.gemma,'_be_host'):
            a.gemma._be_host.handoff='test timed protection'
            release,_=a.gemma._be_release(112,80,20.2,'synthetic')
            demand(release.tool=='skip', f'handoff interrupted timed program: {command}')
        outputs.append({'command':command,'first':first.tool,'during_commit':second.tool})
    return outputs


def shortened_or_merged_tail(ns):
    remaining_fn=ns.get('committed_left_s',lambda agent,obs:obs.program_left_s)
    observed=[]
    for merged in (False, True):
        command='hold ArrowRight 400; hold ' + ('ArrowRight' if merged else 'ArrowLeft')
        a,info=new_agent(ns,command=command)
        a.step(observation(400,info),TOOLS)
        p=[dict(start_frame=404,end_frame=412,keys=['ArrowRight'],buttons=[],x=56,y=40),
           dict(start_frame=412,end_frame=416,keys=['ArrowRight' if merged else 'ArrowLeft'],buttons=[],x=56,y=40)]
        if merged:
            p=[dict(start_frame=404,end_frame=416,keys=['ArrowRight'],buttons=[],x=56,y=40)]
        o=observation(404,info,left=.6,receipt=dict(tool='sequence',ok=True,received_frame=401,frame=404),program=p)
        remaining=remaining_fn(a.gemma,o)
        demand(remaining >= (.6 if merged else .4)-1e-9,
            f'tail clipping/merging erased finite prefix: merged={merged}, got={remaining}')
        a.gemma.ctl.fn=lambda s:'hold ArrowDown'
        got=a.step(o,TOOLS)
        demand(got.tool=='skip','shortened/merged tail interrupted finite prefix')
        observed.append({'merged':merged,'raw_left_s':.6,'committed_left_s':remaining,'action':got.tool})
    # A changed frame boundary must invalidate an earlier ownership binding.
    a,info=new_agent(ns,command='hold ArrowRight 400; hold ArrowLeft')
    a.step(observation(400,info),TOOLS)
    p=[dict(start_frame=404,end_frame=412,keys=['ArrowRight'],buttons=[],x=56,y=40),
       dict(start_frame=412,end_frame=444,keys=['ArrowLeft'],buttons=[],x=56,y=40)]
    o=observation(404,info,left=2.0,receipt=dict(tool='sequence',ok=True,received_frame=401,frame=404),program=p)
    demand(remaining_fn(a.gemma,o)>=.4-1e-9,'valid timed/open boundary erased finite prefix')
    shifted=[dict(p[0],end_frame=416),dict(p[1],start_frame=416,end_frame=448)]
    o2=observation(408,info,left=2.0,program=shifted)
    demand(remaining_fn(a.gemma,o2)==2.0,'changed program boundary trusted stale anchor')
    return {'shortened_or_merged':observed,'conflicting_boundary_preserved':True}


def repeat_discrete(ns):
    """Assert every grid, including the formerly ignored effective-start grid.

    Replies sent at 400 begin at 404, not at 400. The frozen historical trace
    has press_key starting at 52 with 0.1 s left, ending at 54 and first seen
    complete at 56. Thus 404 must protect an active tap, not falsely declare
    it completed. Sequence durations below are explicit synthetic SDK inputs:
    positive sub-frame steps round up to one 50 ms frame. Native click/drag
    durations are declared stub schedules, not independently verified SDK facts.
    """
    from PIL import Image

    def raw_frame(frame):
        im=Image.new('RGB',(112,80),(25,25,25))
        # A small changing patch gives a complete, non-static frame stream.
        # It prevents the separate two-flat-trial calibration policy from
        # substituting a wait while this test isolates repeated delivery.
        im.paste((150 if (frame//4)%2 else 25,25,25),(0,0,25,25))
        out=io.BytesIO();im.save(out,format='PNG')
        return out.getvalue()

    def scheduled(action, start):
        segments=[];at=start
        if action.tool=='sequence':
            for step in action.arguments['steps']:
                duration=step.get('duration_ms',0)
                if duration <= 0: continue
                frames=(duration+49)//50
                segments.append(dict(start_frame=at,end_frame=at+frames,
                    keys=step.get('keys',[]),buttons=step.get('buttons',[]),
                    x=step.get('x'),y=step.get('y')))
                at += frames
        else:
            args=action.arguments
            frames=8 if action.tool=='drag' else 2
            segments.append(dict(start_frame=at,end_frame=at+frames,
                keys=[args['key']] if action.tool=='press_key' else [],
                buttons=['left'] if action.tool in ('click','drag') else [],
                x=args.get('x',args.get('x2')),y=args.get('y',args.get('y2'))))
            at += frames
        # The real historical trace retains a neutral watchdog segment after
        # actionable steps have finished; it must not count as commitment.
        segments.append(dict(start_frame=at,end_frame=at+200,keys=[],buttons=[],
                             x=segments[-1]['x'],y=segments[-1]['y']))
        return segments,at

    def observed(frame,info,*,program=(),end=0,receipt=None):
        active=next((p for p in program if p['start_frame']<=frame<p['end_frame']),{})
        o=observation(frame,info,left=max(0,end-frame)/20,receipt=receipt,
            program=[p for p in program if p['end_frame']>frame],
            held={'keys':active.get('keys',[]),'buttons':active.get('buttons',[])})
        o.image=raw_frame(frame)
        o.frames=tuple((f/20,raw_frame(f)) for f in range(frame-3,frame+1))
        return o

    outputs=[]
    for command in ('tap ArrowUp','click 500 500','clicks 500 500 2',
                    'hold ArrowRight 100','drag 100 100 500 500'):
        a,info=new_agent(ns,command=command)
        first=a.step(observed(400,info),TOOLS)
        expected_tool={'tap':'press_key','click':'click','clicks':'sequence',
                       'hold':'sequence','drag':'drag'}[command.split()[0]]
        demand(first.tool==expected_tool,f'initial {command!r} compiled to {first.tool}')
        emitted=first;sent=400;events=[];repeat_frames=[]
        for cycle in range(2):
            start=sent+4
            program,end=scheduled(emitted,start)
            finish_grid=((end+3)//4)*4
            for frame in range(start,finish_grid+1,4):
                receipt=(dict(tool=emitted.tool,ok=True,received_frame=sent+1,frame=start)
                         if frame==start else None)
                got=a.step(observed(frame,info,program=program,end=end,receipt=receipt),TOOLS)
                finished=frame>=end
                events.append(dict(frame=frame,cycle=cycle+1,effective_frame=start,
                    action_end_frame=end,program_left_s=max(0,end-frame)/20,
                    expected='same_action' if finished else 'skip',
                    actual_tool=got.tool,actual_arguments=got.arguments))
                if not finished:
                    demand(got.tool=='skip',f'{command!r} interrupted at {frame} before {end}')
                else:
                    demand(got.tool==first.tool and got.arguments==first.arguments,
                        f'completed repeated {command!r} changed/swallowed at frame {frame}: '
                        f'{got.tool} {got.arguments}; expected {first.tool} {first.arguments}')
                    repeat_frames.append(frame);emitted=got;sent=frame
        demand(len(repeat_frames)==2,'both successive completed-action repetitions must be checked')
        outputs.append(dict(command=command,first={'tool':first.tool,'arguments':first.arguments},
            two_repetition_frames=repeat_frames,every_grid_asserted=events,
            native_duration_basis=('historical press_key 2 frames' if first.tool=='press_key'
                else 'declared synthetic SDK schedule; no official duration claim')))
    return outputs


def open_repeat_throttled(ns):
    a,info=new_agent(ns,command='hold ArrowRight')
    first=a.step(observation(400,info),TOOLS)
    got=a.step(observation(404,info,left=1.6,
        receipt=dict(tool='sequence',ok=True,received_frame=401,frame=404),
        program=busy_program(first,404,436)),TOOLS)
    demand(got.tool=='skip', 'unchanged open hold must remain throttled')
    return {'second_tool':got.tool}


def handoff_owned_token(ns):
    a,info=new_agent(ns)
    a.step(observation(400,info),TOOLS)
    a.gemma._be_obs=observation(408,info)
    a.gemma._rtc_obs=a.gemma._be_obs
    if a.gemma._be_host.pending:
        a.gemma._be_host.finish('INSUFFICIENT_EVIDENCE','fixture completed ownership',False)
    old=Future();old.set_running_or_notify_cancel()
    old_token,new_token,actor_token=Token(),Token(),Token()
    old._gga_rtc_token=old_token
    old._gga_issued_frame=396
    old._gga_issued_elapsed=19.8
    old._gga_ctl_generation=getattr(a.gemma,'_ctl_generation',0)
    old._gga_scene_epoch=a.gemma._be_host.epoch
    a.gemma.pending_plan=old
    newer=Future();newer.set_running_or_notify_cancel()
    ns['BACKGROUND_COACH'].current=newer
    ns['BACKGROUND_COACH'].rtc_token=new_token
    a.gemma.rtc_actor.pending={'token':actor_token,'future':Future()}
    a.gemma._be_host.handoff='synthetic handoff'
    release,_=a.gemma._be_release(112,80,20.4,'synthetic')
    demand(old_token.cancelled, 'running old Coach transport was not cancelled')
    demand(not new_token.cancelled, 'new Coach token was incorrectly cancelled')
    demand(not actor_token.cancelled, 'Actor single-flight was incorrectly cancelled')
    demand(release.tool=='wait' and release.arguments=={'duration_ms':0,'release_inputs':True},
           f'expected zero-duration full release; got {release}')
    return {'old_cancelled':True,'new_cancelled':False,'actor_cancelled':False,'release':release.arguments}


def handoff_does_not_schedule_cancel_new(ns):
    a,info=new_agent(ns,command='tap ArrowUp')
    a.step(observation(400,info),TOOLS)
    q=a.gemma
    if q._be_host.pending:
        q._be_host.finish('INSUFFICIENT_EVIDENCE','synthetic prior action unknown',False)
    q._be_host.handoff='synthetic already requested handoff'
    q.plan_t=None
    requests=[]
    def start(request):
        f=Future();f.set_running_or_notify_cancel()
        token=Token();f._gga_rtc_token=token
        requests.append((f,token))
        ns['BACKGROUND_COACH'].current=f
        ns['BACKGROUND_COACH'].rtc_token=token
        return f
    ns['BACKGROUND_COACH'].available=lambda:True
    ns['BACKGROUND_COACH'].start=start
    got=a.step(observation(404,info),TOOLS)
    demand(not requests, f'handoff started {len(requests)} new Coach request(s) before releasing')
    demand(got.tool in ('wait','sequence'),f'handoff did not release: {got.tool}')
    return {'new_coach_requests_in_handoff_grid':0,'release_tool':got.tool}


def handoff_keeps_same_grid_coach(ns):
    a,info=new_agent(ns,command='tap ArrowUp')
    a.step(observation(400,info),TOOLS)
    q=a.gemma
    if q._be_host.pending:
        q._be_host.finish('INSUFFICIENT_EVIDENCE','synthetic prior action unknown',False)
    current=observation(404,info)
    q._be_obs=q._rtc_obs=current
    future=Future();future.set_running_or_notify_cancel();token=Token()
    future._gga_rtc_token=token
    future._gga_issued_frame=404
    future._gga_issued_elapsed=q.plan_t=20.2
    future._gga_ctl_generation=getattr(q,'_ctl_generation',0)
    future._gga_scene_epoch=q._be_host.epoch
    q.pending_plan=future
    ns['BACKGROUND_COACH'].current=future
    ns['BACKGROUND_COACH'].rtc_token=token
    q._be_host.handoff='same-grid controller callback handoff'
    q._be_release(112,80,20.2,'synthetic')
    demand(not token.cancelled and q.pending_plan is future, 'same-grid new Coach transport/slot cancelled')
    demand(getattr(future,'_gga_discard_after_handoff',False),'old controller context reply was not marked for discard')
    future.set_result("SCREEN: playing\nCODE:\ndef control(s):\n    return 'tap ArrowDown'")
    # Occupy the independent Actor slot to avoid invoking any model mock.
    q.rtc_actor.pending=dict(future=Future(),token=ns['RTCTransport'](),epoch=q.rtc_actor.epoch,
        sequence=1,issued=q.rtc_actor.clock(),crop=None,frame=404,prefix=None)
    a.step(observation(408,info),TOOLS)
    demand(q.pending_plan is None and q.ctl is None, 'drained stale advice remounted the old controller')
    return {'new_transport_cancelled':False,'single_flight_retained':True,'old_context_reply_discarded':True}


def actor_reply_protects_timed_then_applies(ns):
    a,info=new_agent(ns,command='hold ArrowRight 400; hold ArrowLeft')
    a.step(observation(400,info),TOOLS)
    q=a.gemma
    q.ctl=None
    p=[dict(start_frame=404,end_frame=412,keys=['ArrowRight'],buttons=[],x=56,y=40),
       dict(start_frame=412,end_frame=444,keys=['ArrowLeft'],buttons=[],x=56,y=40)]
    o=observation(404,info,left=2.0,receipt=dict(tool='sequence',ok=True,received_frame=401,frame=404),program=p)
    view_fn=ns.get('_rtc_committed_obs',lambda agent,obs:obs)
    prefix=ns['rtc_program'](view_fn(q,o))
    future=Future();future.set_result('click 200 200')
    q.rtc_actor.pending=dict(future=future,token=ns['RTCTransport'](),epoch=q.rtc_actor.epoch,
        sequence=1,issued=q.rtc_actor.clock(),crop=None,frame=404,prefix=prefix)
    first=a.step(o,TOOLS)
    second=a.step(observation(408,info,left=1.8,program=p),TOOLS)
    demand(first.tool==second.tool=='skip' and q.rtc_actor.pending is not None,
           'ready Actor reply consumed before finite prefix ended')
    third=a.step(observation(412,info,left=1.6,program=p),TOOLS)
    demand(third.tool=='click','ready Actor suffix failed at verified open-tail boundary')
    return {'timed_actions':[first.tool,second.tool],'open_tail_action':third.tool,'prefix':prefix}


def episode_reset(ns):
    a,info=new_agent(ns)
    a.step(observation(400,info),TOOLS)
    h=a.gemma._be_host
    h.bad['tap ArrowRight']=2
    h.cooling[(3,3)]=999
    h._r4={'pair':{'phase':'target'}}
    a.gemma.ctl.mem['old']=1
    a._new_game(info)
    fresh=a.gemma._be_host
    demand(fresh is not h and fresh.epoch>h.epoch, 'ledger epoch not renewed')
    demand(not fresh.bad and not fresh.cooling and not fresh.pending and not fresh.result,
           'new game retained evidence')
    demand(a.gemma.ctl is None and getattr(fresh,'_r4',None) is None, 'controller/r4 retained')
    demand(ns.get('_be_ui_cache') is None,'new game retained UI cache')
    return {'old_epoch':h.epoch,'new_epoch':fresh.epoch,'controller':None}


def clicks_bounds(ns):
    parse=ns['parse_program']
    demand(parse('clicks 500 500 20')[0]['n']==20,'20 legal clicks rejected')
    for invalid in ('clicks 500 500 21','clicks 500 500 0','clicks 500 500 -1',
                    'clicks 500 500 1.5','clicks 500 500 nonsense','click -1 500',
                    'click 500 1000','click 500 500 trailing'):
        demand(parse(invalid)==[],f'invalid action accepted: {invalid}: {parse(invalid)}')
    return {'accepted':20,'rejected':[21,0,-1,1.5,'nonsense','out_of_bounds','trailing']}


def sandbox_private_format(ns):
    # The read-only sentinel is the public numeric constant, not credentials.
    src="def control(s):\n    return '{0.pixel.__globals__[CTL_SRC_MAX]}'.format(s)"
    fn,err=ns['ctl_compile'](src)
    if fn:
        state=ns['CtlState'](np.zeros((80,112,3),dtype=np.int16),None,{},0,0,'')
        leaked=fn(state)
        raise AssertionError(f'str.format bypass reached function globals sentinel={leaked}')
    return {'rejected':True,'reason':err}


def sandbox_controlled_positive(ns):
    controllers=[
        "def control(s):\n    s.mem['n'] = s.mem.get('n', 0) + 1\n    return 'tap ArrowUp'",
        "def control(s):\n    xs = [3, 2, 1]\n    xs.sort()\n    d = math.hypot(3, 4)\n    return 'wait 0' if d == 5 else ''",
        "def control(s):\n    return s.grid_explore_step()",
        "def control(s):\n    return s.pair_interact_cycle() if s.ui_buttons else ''",
        "def control(s):\n    return s.work_and_shop_cycle('click 500 500', work_burst=2)",
    ]
    for src in controllers:
        fn,err=ns['ctl_compile'](src)
        demand(fn is not None,f'ordinary controller rejected: {err}')
        a,info=new_agent(ns)
        a.gemma._ctl_advice('CODE:\n'+src)
        demand(a.gemma.ctl is not None and a.gemma.ctl.on,'ordinary controller did not mount')
        a.step(observation(400,info),TOOLS)
        demand(a.gemma.ctl is None or a.gemma.ctl.errors==0, 'ordinary controller runtime failed')
    return {'controllers_compiled_mounted_and_called':len(controllers)}


def code_none_request(ns):
    a,info=new_agent(ns,command='tap ArrowUp')
    a.step(observation(400,info),TOOLS)
    q=a.gemma
    q._read_advice('SCREEN: active play\nSCORE: ?\nCODE: none',20.1)
    first=q._plan_request(info,20.1,'')[2]
    demand('STALL ESCALATION' not in first,'one none escalated')
    q._read_advice('SCREEN: active play\nSCORE: ?\nCODE: none',20.2)
    second=q._plan_request(info,20.2,'')[2]
    demand('STALL ESCALATION' in second,'two qualified none did not reach actual Coach request')
    demand(getattr(q,'_ctl_trusted_score','absent') is None,'unknown score fabricated or unavailable mechanism')
    q._read_advice('SCREEN: main menu\nCODE: none',20.3)
    demand('STALL ESCALATION' not in q._plan_request(info,20.3,'')[2], 'menu false escalation')
    q._ctl_advice("CODE:\ndef control(s):\n    return 'tap ArrowUp'")
    demand(getattr(q,'_ctl_none_count',None)==0,'mount did not clear none count')
    return {'first_escalation':False,'second_escalation':True,'score':None,'menu_clears':True,'mount_clears':True}


def trusted_progress_reset(ns):
    a,info=new_agent(ns,command='tap ArrowUp')
    a.step(observation(400,info),TOOLS)
    q=a.gemma
    demand('_ctl_observe_progress' in ns,'trusted progress mechanism absent')
    q.trusted_score_reader=lambda obs: obs.info.get('fixture_score')
    ns['_ctl_observe_progress'](q,observation(400,{**info,'fixture_score':4}))
    q._read_advice('SCREEN: active play\nCODE: none',20.1)
    ns['_ctl_observe_progress'](q,observation(404,{**info,'fixture_score':5}))
    q._read_advice('SCREEN: active play\nCODE: none',20.2)
    demand(q._ctl_none_count==0,'trusted increase did not reset qualified none')
    ns['_ctl_observe_progress'](q,observation(408,{**info,'fixture_score':None}))
    demand(q._ctl_trusted_score==5,'missing reading fabricated zero')
    q._new_game()
    demand(q._ctl_none_count==0 and q._ctl_trusted_score is None,'new game retained none/score')
    return {'score_increase_resets':True,'missing_is_unknown':True,'new_game_resets':True}


def audit_distinguishes(ns):
    a,info=new_agent(ns,command='tap ArrowUp')
    a.step(observation(400,info),TOOLS)
    q=a.gemma
    q._ctl_advice('SCREEN: playing without a CODE field')
    q._read_advice('SCREEN: playing\nCODE: none',20.1)
    q._ctl_advice('CODE:\ndef control(s):\n    open("audit_sentinel")')
    q._ctl_advice("CODE:\ndef control(s):\n    return 'tap ArrowUp'")
    q._ctl_advice("CODE:\ndef control(s):\n    return int('R21_SYNTHETIC_EXCEPTION_SENTINEL')")
    # Direct live controller entry; no action delivery is needed to cause a call error.
    q.ctl_vnow=np.zeros((80,112,3),dtype=np.int16)
    q._ctl_step(None,20.2,0,'',112,80,'synthetic')
    audit=getattr(q,'controller_audit',None)
    demand(audit is not None,'ControllerAudit absent')
    records=list(audit.events)
    events={r['event'] for r in records}
    required={'none','not_generated','compile_failed','mounted','runtime_failed'}
    demand(required<=events,f'missing audit state: {events}')
    encoded=json.dumps(records)
    demand('audit_sentinel' not in encoded and 'def control' not in encoded
           and 'R21_SYNTHETIC_EXCEPTION_SENTINEL' not in encoded, 'audit leaked raw source/value')
    demand(audit.write_errors==0,'ControllerAudit JSONL write failed')
    path=Path(ns['_fixture_audit_path'])
    saved=[json.loads(line) for line in path.read_text().splitlines()]
    demand(saved==records,'persisted JSONL does not equal actual emitted event records')
    demand(required<={row['event'] for row in saved},'persisted JSONL misses audit categories')
    demand('R21_SYNTHETIC_EXCEPTION_SENTINEL' not in path.read_text(),'persisted exception leaked sentinel')
    return {'events':records,'jsonl_write_errors':audit.write_errors,
            'jsonl_path':str(path),'jsonl_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'jsonl_readback_exact':True}


CASES=[
 ('compiler_state_reset',2,compiler_reset), ('compiler_actual_emitted_tail',2,compiler_actual_open_tail),
 ('open_hold_next_200ms_and_two_turns',1,open_tail_update), ('unknown_owner_keeps_commit',2,unknown_owner_protected),
 ('finite_program_and_handoff_protected',2,finite_protected), ('repeat_discrete_delivered',3,repeat_discrete),
 ('shortened_merged_conflicting_open_tail',2,shortened_or_merged_tail),
 ('same_open_hold_throttled',3,open_repeat_throttled), ('handoff_cancels_owned_coach_only',13,handoff_owned_token),
 ('handoff_does_not_schedule_new_coach',13,handoff_does_not_schedule_cancel_new),
 ('handoff_keeps_same_grid_coach',13,handoff_keeps_same_grid_coach),
 ('actor_ready_reply_waits_for_timed_prefix',2,actor_reply_protects_timed_then_applies),
 ('new_game_clears_state',13,episode_reset), ('clicks_20_21_and_invalid',10,clicks_bounds),
 ('ast_format_private_read_rejected',None,sandbox_private_format), ('ast_normal_controller_mounts',None,sandbox_controlled_positive),
 ('two_code_none_actual_coach_request',14,code_none_request), ('trusted_progress_and_new_game_clear',14,trusted_progress_reset),
 ('audit_four_states_no_sensitive_values',14,audit_distinguishes),
]


def run(candidate, output):
    path=Path(candidate).resolve()
    rows=[]
    for name,gate,fn in CASES:
        ns=None
        try:
            audit_path=None
            if fn is audit_distinguishes:
                audit_path=Path(output).with_name(Path(output).stem+'-controller-audit.jsonl')
                audit_path.parent.mkdir(parents=True,exist_ok=True)
                audit_path.write_text('')
            ns=load_notebook(path,audit_path=audit_path)
            if audit_path:
                ns['_fixture_audit_path']=str(audit_path.resolve())
            evidence=fn(ns)
            row=dict(name=name,mandatory_item=gate,status='PASS',observed=evidence)
        except Exception as exc:
            row=dict(name=name,mandatory_item=gate,status='FAIL',error=f'{type(exc).__name__}: {exc}',
                     traceback=traceback.format_exc())
        finally:
            if ns is not None: cleanup(ns)
        rows.append(row)
        print(name,row['status'],row.get('error',''),flush=True)
    report=dict(candidate=str(path),candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        runtime_loader_sha256=hashlib.sha256(Path(__file__).with_name('runtime_loader.py').read_bytes()).hexdigest(),
        executed_at_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
        platform=platform.platform(), numpy=np.__version__,
        scope='Real notebook Agent/QwenAgent entry source with synthetic observations; external SDK Action/key-schema stub; CPU only.',
        cells_executed=[10,13,15,16,18,19], cells_not_executed=[6,8,20],
        flags={'GGA_RTC_PREFETCH':'1','GGA_RTC_OPEN_HOLD_FIX':'1','GGA_BORROWED_EYES_CTL':'1',
               'GGA_EYES_R4':'1','GGA_DEFEAT_MODAL_HANDOFF':'0','GGA_CONTROLLER_AUDIT':'1'},
        external_sdk_verified=False, official_59_grid_gate=False,
        passed=sum(r['status']=='PASS' for r in rows), failed=sum(r['status']=='FAIL' for r in rows),tests=rows)
    Path(output).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();r=run(a.candidate,a.out);raise SystemExit(bool(r['failed']))
