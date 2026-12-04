#!/usr/bin/env python3
"""Independent R21 causal regression, exact source and synthetic SDK boundary.

The source-entry cases run Agent.step/Controller/_send/EvidenceLedger. Explicit
cycle-result tests inject *labelled* synthetic settlement records to test state
machine consumption; they are not claims of real click/drag causal attribution.
"""
from __future__ import annotations
import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
import traceback
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
from PIL import Image
from runtime_loader import load_notebook, new_agent, observation, cleanup, TOOLS

PIX=np.zeros((80,112,3),dtype=np.int16)
CROP=(0,0,112,80)


def ledger_observe(h, frame, pixels=PIX, *, tool='skip', receipt=None, missing=(), player=None, buttons=()):
    raw=hashlib.sha256(pixels.tobytes()).hexdigest()
    r=dict(frame=frame,received_frame=frame-1,tool=tool,ok=True,dropped=[])
    if receipt:r.update(receipt)
    o=S(frame=frame,info={'fps':20,'grid_frames':4,'scene_epoch':0,'reset_epoch':0},
        last_action=r,program_left_s=0.,held={'keys':[],'buttons':[]})
    hashes={f:raw for f in range(max(0,frame-3),frame+1) if f not in missing}
    return h.observe(o,pixels,CROP,player=player,frame_hashes=hashes,buttons=buttons)


def ready(ns, *, last_frame=28):
    a,info=new_agent(ns,command='tap ArrowRight',start=0.)
    h=a.gemma._be_host
    for f in range(0,last_frame+1,4):ledger_observe(h,f)
    a.gemma._be_obs=observation(last_frame,info)
    st=ns['CtlState'](PIX,None,{},0,0,'')
    st._be_host=h
    st.ui_buttons=((100,100),(500,500),(600,600),(800,100),(900,100))
    return a,h,st,info


def send(ns,a,h,info,cmd):
    a.gemma._be_obs=observation(h.frame,info)
    a.gemma.mode='ctl'
    return a.gemma._send(ns['parse_program'](cmd),112,80,h.frame/20,None)


def synthetic_settlement(h, *, effect='INSUFFICIENT_EVIDENCE', accepted=True, completed=True):
    p=h.pending
    assert p is not None,'test requires real _send/ledger.begin before settlement'
    h.pending=None
    h.frame+=4
    h.result=dict(seq=p['seq'],command=p['command'],scene_epoch=p['epoch'],crop_box=p['crop'],
                  completed=completed,input_accepted=accepted,
                  attributable_action_effect=effect,end_frame=h.frame,
                  reason='explicit synthetic settlement for state-machine consumption only')
    return h.result


def full_trial(ns,a,h,info,cmd='click 500 500',*,after=PIX,missing=(),receipt=None,players=(None,None)):
    start=h.frame
    action=send(ns,a,h,info,cmd)
    assert action.tool!='skip'
    ledger_observe(h,start+4,tool=action.tool,receipt=receipt,player=players[0])
    result=ledger_observe(h,start+8,after,missing=missing,player=players[1])
    return result


def _png(pixels):
    out=io.BytesIO()
    Image.fromarray(np.asarray(pixels,dtype=np.uint8)).save(out,format='PNG')
    return out.getvalue()


def producer_observe(ns,a,h,info,frame,pixels=PIX,*,left=0.,receipt=None,missing=(),clock=False,crop=CROP):
    """Real frame hashing and Ledger.observe, with a documented synthetic SDK observation."""
    def raw_at(f):
        image=np.asarray(pixels,dtype=np.uint8).copy()
        if clock:image[0,0]=255 if f%2 else 40
        return _png(image)
    o=observation(frame,info,left=left,receipt=receipt)
    o.image=raw_at(frame)
    o.frames=tuple((f/20,raw_at(f)) for f in range(max(0,frame-3),frame+1) if f not in missing)
    actual=np.asarray(Image.open(io.BytesIO(o.image)).convert('RGB'),dtype=np.int16)
    result=h.observe(o,actual,crop,frame_hashes=ns['be_frame_hashes'](o))
    a.gemma._be_obs=o
    return result


def producer_ready(ns,*,last_frame=28,clock=False):
    a,info=new_agent(ns,command='click 500 500',start=0.)
    h=a.gemma._be_host
    for f in range(0,last_frame+1,4):producer_observe(ns,a,h,info,f,clock=clock)
    st=ns['CtlState'](PIX,None,{},0,0,'')
    st._be_host=h
    st.ui_buttons=((100,100),(500,500),(600,600),(800,100),(900,100))
    return a,h,st,info


def producer_send(ns,a,h,cmd):
    """Use the actual _send -> Compiler -> Ledger.begin; never inject a settlement."""
    a.gemma.mode='ctl'
    action=a.gemma._send(ns['parse_program'](cmd),112,80,h.frame/20,None)
    assert action.tool!='skip' and h.pending is not None,(cmd,action,h.result)
    return action


def producer_complete(ns,a,h,info,action,*,after=PIX,receipt_updates=None,missing=(),clock=False,crop=CROP):
    """Complete the emitted finite action using an explicit synthetic 20FPS SDK schedule.

    Each positive-duration sequence state occupies ceil(ms*20/1000) frames;
    zero-duration release occupies none. Native actions occupy one 4-frame
    decision interval. The official SDK is not supplied, so this timing is a
    contract fixture, not measured SDK or game behavior.
    """
    sent=h.frame
    before=np.asarray(Image.open(io.BytesIO(a.gemma._be_obs.image)).convert('RGB'),dtype=np.int16)
    steps=action.arguments.get('steps',())
    finite_frames=sum(max(0,math.ceil(s.get('duration_ms',s.get('duration_frames',0)*50)/50)) for s in steps)
    duration=max(4,4*math.ceil(finite_frames/4))
    first=sent+4
    receipt=dict(tool=action.tool,ok=True,dropped=[],received_frame=sent+1,frame=first)
    receipt.update(receipt_updates or {})
    producer_observe(ns,a,h,info,first,before,left=duration/20,receipt=receipt,clock=clock,crop=crop)
    for offset in range(4,duration+1,4):
        producer_observe(ns,a,h,info,first+offset,after if offset==duration else before,
                         left=max(0,(duration-offset)/20),missing=missing,clock=clock,crop=crop)
    assert h.pending is None,h.pending
    return h.result


def producer_trial(ns,cmd,after=PIX,*,sequence_only=False,clock=False,receipt_updates=None,missing=(),prepare=None):
    a,h,st,info=producer_ready(ns,clock=clock)
    if sequence_only:
        a.gemma.table=ns['ToolTable']([copy.deepcopy(TOOLS[0])])
    if prepare:prepare(a,h,st,info)
    action=producer_send(ns,a,h,cmd)
    pending=copy.deepcopy(h.pending)
    result=producer_complete(ns,a,h,info,action,after=after,receipt_updates=receipt_updates,missing=missing,clock=clock)
    return a,h,st,info,dict(action=dict(tool=action.tool,arguments=action.arguments),
                           representation_complete=pending['representation_complete'],result=result)


def changed_pixels(count,*,region='center'):
    """Independent fixed ROI fixture; no production local-mask helper is used."""
    image=PIX.copy()
    if region=='center':coords=[(y,x) for y in range(28,53) for x in range(40,73)]
    elif region=='edge':coords=[(y,x) for y in range(13) for x in range(17)]
    elif region=='drag':coords=[(y,x) for y in range(4,29) for x in range(6,39)]
    elif region=='overlap':coords=[(y,x) for y in range(28,53) for x in range(28,84)]
    elif region=='global':coords=[(y,x) for y in range(2) for x in range(112)]
    else:raise AssertionError(region)
    assert count<=len(coords)
    for y,x in coords[:count]:image[y,x]=255
    return image


def run_tests(ns):
    checks=[]
    def case(identifier,matrix,fn):
        try:
            details=fn()
            checks.append(dict(id=identifier,matrix=matrix,status='PASS',details=details))
        except Exception as exc:
            checks.append(dict(id=identifier,matrix=matrix,status='FAIL',error=str(exc),traceback=traceback.format_exc()))
    def ledger_trichotomy():
        a,h,st,info=ready(ns)
        r=full_trial(ns,a,h,info)
        assert r['attributable_action_effect']=='NO_EFFECT',r
        a,h,st,info=ready(ns)
        moved=PIX.copy();moved[20:23,20:23]=255
        r2=full_trial(ns,a,h,info,'tap ArrowRight',after=moved,players=((180,250,7),(260,250,7)))
        assert r2['attributable_action_effect']=='EFFECT',r2
        a,h,st,info=ready(ns)
        r3=full_trial(ns,a,h,info,after=moved)
        assert r3['attributable_action_effect']=='INSUFFICIENT_EVIDENCE' and not h.bad,r3
        # A known direction cannot promote an unrelated click.
        a,h,st,info=ready(ns);h.dirs=('ArrowRight',)
        r4=full_trial(ns,a,h,info,after=moved,players=((10,10,7),(20,10,7)))
        assert r4['attributable_action_effect']=='INSUFFICIENT_EVIDENCE',r4
        a,h,st,info=ready(ns)
        unrelated=full_trial(ns,a,h,info,'tap ArrowRight',after=moved,players=((800,800,7),(820,800,7)))
        assert unrelated['attributable_action_effect']=='INSUFFICIENT_EVIDENCE',unrelated
        delta16=PIX.copy();delta16[1,1]=16
        delta17=PIX.copy();delta17[1,1]=17
        assert int(h.mask(PIX,delta16).sum())==0 and int(h.mask(PIX,delta17).sum())==1
        return dict(static=r,directional=r2,unattributable=r3,wrong_action_witness=r4,
                    unrelated_direction_change=unrelated,exact_mask_threshold={'16':0,'17':1},
                    limitation='Subthreshold click/drag visual jitter remains UNKNOWN; calibrated visual transitions never claim score or progress.')
    case('05_trichotomy_and_action_specific_witness',[5],ledger_trichotomy)

    def gaps():
        a,h,st,info=ready(ns);h.cooling[(1,1)]=100
        send(ns,a,h,info,'click 500 500');ledger_observe(h,32,tool='click')
        epoch=h.epoch;n=len(h.baselines)
        r=ledger_observe(h,40)
        assert r['attributable_action_effect']=='INSUFFICIENT_EVIDENCE' and h.pending is None
        assert h.epoch==epoch and h.cooling and len(h.baselines)==n,(h.epoch,epoch,h.cooling,len(h.baselines),n)
        a,h,st,info=ready(ns)
        r2=full_trial(ns,a,h,info,missing=(34,))
        assert r2['attributable_action_effect']=='INSUFFICIENT_EVIDENCE' and not h.bad
        return dict(gap_unknown=r,missing_raw_frame=r2,retained_baselines=n,
                    historical_142_to_0='No matching raw original trace supplied; not numerically certified')
    case('06_gap_drops_pending_preserves_scene',[6],gaps)

    def broken_receipts():
        a,h,st,info=ready(ns)
        r=full_trial(ns,a,h,info,receipt={'command':'click 100 100'})
        assert r['attributable_action_effect']=='INSUFFICIENT_EVIDENCE' and not h.bad,r
        kw=dict(sources=((100,100),),targets=((500,500),(600,600)),end_btn=(900,50))
        a,h,st,info=ready(ns)
        cmd=st.pair_interact_cycle(**kw)
        follow=st.pair_interact_cycle(**kw)
        assert follow==cmd and not h.handoff,'unsent proposal must remain retryable'
        action=send(ns,a,h,info,follow)
        syn=synthetic_settlement(h,accepted=False,completed=False)
        next_cmd=st.pair_interact_cycle(**kw)
        assert next_cmd or h.handoff,'rejected action must not wait forever'
        # Another submitted command must never supply this proposal's result.
        a,h,st,info=ready(ns);cmd=st.pair_interact_cycle(**kw)
        send(ns,a,h,info,'tap ArrowLeft');synthetic_settlement(h,effect='EFFECT')
        after=st.pair_interact_cycle(**kw)
        assert after==cmd,'unrelated command must neither advance to target nor freeze'
        # Exact command/host seq pairing remains mandatory on settlement.
        a,h,st,info=ready(ns);cmd=st.pair_interact_cycle(**kw);send(ns,a,h,info,cmd)
        synthetic_settlement(h,effect='EFFECT');h.result['command']='click 50 50'
        after2=st.pair_interact_cycle(**kw)
        assert after2!='click 500 500','same seq wrong command borrowed'
        return dict(explicit_mismatch=r,unsent_retry=follow,rejected_next=next_cmd,
                    unrelated_next=after,same_seq_wrong_command_next=after2,
                    protocol_note='SDK receipts need no seq: local host seq binds only after actual non-skip _send.')
    case('07_broken_receipts_reconcile',[7],broken_receipts)

    def pair_unknown():
        kw=dict(sources=((100,100),),targets=((500,500),(600,600)),end_btn=(900,50))
        a,h,st,info=ready(ns)
        src=st.pair_interact_cycle(**kw);send(ns,a,h,info,src);synthetic_settlement(h)
        target=st.pair_interact_cycle(**kw)
        assert target=='click 500 500',target
        send(ns,a,h,info,target);synthetic_settlement(h)
        nxt=st.pair_interact_cycle(**kw)
        assert nxt=='click 100 100' and not h.cooling,(nxt,h.cooling)
        send(ns,a,h,info,nxt);synthetic_settlement(h)
        target2=st.pair_interact_cycle(sources=((100,100),),targets=((600,600),),end_btn=(900,50))
        assert target2=='click 600 600',target2
        # UI/spec drift after a source is sent must retain its frozen target.
        a,h,st,info=ready(ns)
        src=st.pair_interact_cycle(**kw);send(ns,a,h,info,src);synthetic_settlement(h)
        frozen=st.pair_interact_cycle(sources=((200,200),),targets=((700,700),),end_btn=(900,50))
        assert frozen=='click 500 500',frozen
        return dict(source=src,unknown_next=target,next_source=nxt,next_target=target2,frozen_target=frozen)
    case('08_pair_unknown_and_frozen_binding',[8],pair_unknown)

    def pair_end():
        kw=dict(sources=((100,100),),targets=((500,500),(600,600)),end_btn=(900,50))
        a,h,st,info=ready(ns)
        src=st.pair_interact_cycle(**kw);send(ns,a,h,info,src);synthetic_settlement(h,effect='EFFECT')
        tgt=st.pair_interact_cycle(**kw);send(ns,a,h,info,tgt);synthetic_settlement(h,effect='NO_EFFECT')
        fail_next=st.pair_interact_cycle(**kw)
        assert fail_next!='click 900 50',fail_next
        a,h,st,info=ready(ns)
        src=st.pair_interact_cycle(**kw);send(ns,a,h,info,src);synthetic_settlement(h,effect='EFFECT')
        tgt=st.pair_interact_cycle(**kw);send(ns,a,h,info,tgt);synthetic_settlement(h,effect='EFFECT')
        end=st.pair_interact_cycle(**kw);assert end=='click 900 50',end
        send(ns,a,h,info,end);synthetic_settlement(h)
        after=st.pair_interact_cycle(**kw);assert after!='click 900 50',after
        a,h,st,info=ready(ns)
        drag_kw=dict(kw,use_drag=True)
        drag=st.pair_interact_cycle(**drag_kw)
        assert drag.startswith('drag '),drag
        send(ns,a,h,info,drag);synthetic_settlement(h,effect='NO_EFFECT')
        after_drag_failure=st.pair_interact_cycle(**drag_kw)
        assert after_drag_failure.startswith('drag ') and after_drag_failure!=drag,after_drag_failure
        assert after_drag_failure!='click 900 50'
        a,h,st,info=ready(ns)
        drag=st.pair_interact_cycle(**drag_kw);send(ns,a,h,info,drag);synthetic_settlement(h,effect='EFFECT')
        drag_end=st.pair_interact_cycle(**drag_kw)
        assert drag_end=='click 900 50',drag_end
        send(ns,a,h,info,drag_end)
        assert st.pair_interact_cycle(**drag_kw)=='','pending end must not be repeated'
        synthetic_settlement(h,effect='EFFECT')
        after_drag_end=st.pair_interact_cycle(**drag_kw)
        assert after_drag_end!='click 900 50',after_drag_end
        return dict(failed_target_next=fail_next,successful_target_end=end,after_end=after,
                    drag=drag,failed_drag_next=after_drag_failure,successful_drag_end=drag_end,after_drag_end=after_drag_end,
                    scope='Synthetic settlement test of real cycle consumer; not real-game click EFFECT proof.')
    case('09_end_only_after_target_effect_once',[9],pair_end)

    def work_counts():
        a,h,st,info=ready(ns);kw=dict(primary_cmd='clicks 500 500 20',shop_buttons=((800,100),),work_burst=2)
        cmds=[st.work_and_shop_cycle(**kw) for _ in range(3)]
        assert all(c=='clicks 500 500 20' for c in cmds),cmds
        state=h._r4['shop'];assert state['work_left']==2,state
        send(ns,a,h,info,cmds[-1]);assert state['work_left']==1,state
        synthetic_settlement(h);work2=st.work_and_shop_cycle(**kw)
        send(ns,a,h,info,work2);assert state['work_left']==0,state
        synthetic_settlement(h);shop=st.work_and_shop_cycle(**kw)
        assert shop=='click 800 100',shop
        assert not ns['parse_program']('clicks 500 500 21')
        assert not st.work_and_shop_cycle('clicks 500 500 21',shop_buttons=((800,100),))
        assert not st.work_and_shop_cycle('invalid',work_burst='bad')
        return dict(proposals_without_send=cmds,work_left_after_two_sends=state['work_left'],next_shop=shop)
    case('10_work_counts_actual_sends_clicks_bound',[10],work_counts)

    def shops():
        a,h,st,info=ready(ns);kw=dict(primary_cmd='tap ArrowRight',shop_buttons=((800,100),(900,100)),work_burst=1)
        work=st.work_and_shop_cycle(**kw);send(ns,a,h,info,work);synthetic_settlement(h)
        shop=st.work_and_shop_cycle(**kw);send(ns,a,h,info,shop);synthetic_settlement(h)
        resumed=st.work_and_shop_cycle(**kw)
        assert resumed=='tap ArrowRight' and not h._r4_shop_cd,(resumed,h._r4_shop_cd)
        assert h._r4['shop']['shop_i']==1 and h._r4['shop']['work_left']==1
        send(ns,a,h,info,resumed);synthetic_settlement(h)
        nxt=st.work_and_shop_cycle(**kw)
        assert nxt=='click 900 100' and not h._r4_shop_cd,(nxt,h._r4_shop_cd)
        send(ns,a,h,info,nxt);synthetic_settlement(h,effect='NO_EFFECT');at=h.frame
        after=st.work_and_shop_cycle(**kw)
        assert h._r4_shop_cd=={'click 900 100':at+15*h.grid},h._r4_shop_cd
        expires=at+15*h.grid
        h.frame=expires
        h._r4=None;h._r4_proposal=None
        w=st.work_and_shop_cycle(**kw);send(ns,a,h,info,w);synthetic_settlement(h)
        fresh=st.work_and_shop_cycle(**kw)
        assert 'click 900 100' not in h._r4_shop_cd,h._r4_shop_cd
        return dict(unknown_next=resumed,next_shop_after_work=nxt,cooldown_point='click 900 100',cooldown_until=expires,
                    after_confirmed_no_effect=after,expiry_next=fresh)
    case('11_shop_unknown_and_exact_cooldown',[11],shops)

    def six():
        a,h,st,info=ready(ns);seq=[]
        for i in range(3):
            r=full_trial(ns,a,h,info,f'click {400+i*10} 500');seq.append(r['attributable_action_effect'])
        count=h.no_effect_streak
        assert count==3,count
        r=full_trial(ns,a,h,info,'click 600 500',missing=(h.frame+6,));seq.append(r['attributable_action_effect'])
        assert h.no_effect_streak==0 and not h.handoff
        for i in range(6):
            r=full_trial(ns,a,h,info,f'click {700+i*10} 500');seq.append(r['attributable_action_effect'])
            if i<5:assert not h.handoff,h.handoff
        assert h.no_effect_streak==6 and h.handoff.startswith('six'),(h.no_effect_streak,h.handoff)
        # Both UNKNOWN and EFFECT break strict consecutive-NO_EFFECT runs.
        a,h,st,info=ready(ns);full_trial(ns,a,h,info)
        moved=PIX.copy();moved[20:23,20:23]=255
        r=full_trial(ns,a,h,info,'tap ArrowRight',after=moved,players=((180,250,9),(260,250,9)))
        assert r['attributable_action_effect']=='EFFECT' and h.no_effect_streak==0
        return dict(sequence=seq,threshold=6,effect_reset=0,unknown_reset=0,
                    contract='UNKNOWN breaks consecutive NO_EFFECT; previously verified bad counts are retained.')
    case('12_six_negative_only_unknown_neutral_effect_reset',[12],six)

    def calibration():
        outcomes=[]
        for coordinate,isolated in (((0,0),True),((56,40),False)):
            a,info=new_agent(ns,command='click 500 500',start=20.)
            trace=[];receipt=None
            def clock_obs(f):
                o=observation(f,info,receipt=receipt)
                def raw_at(k):
                    image=np.zeros((80,112,3),dtype=np.uint8)
                    image[coordinate[1],coordinate[0]]=(255 if k%2 else 40)
                    b=io.BytesIO();Image.fromarray(image).save(b,format='PNG');return b.getvalue()
                o.image=raw_at(f)
                o.frames=tuple((k/20,raw_at(k)) for k in range(f-3,f+1))
                return o
            for f in range(400,449,4):
                o=clock_obs(f)
                act=a.step(o,TOOLS)
                h=a.gemma._be_host
                trace.append(dict(frame=f,tool=act.tool,command=a.gemma.last_action,
                                  result=copy.deepcopy(h.result),calibration=copy.deepcopy(getattr(h,'_calibration',None))))
                receipt=dict(tool=act.tool,ok=True,dropped=[],received_frame=f+1,frame=f+4)
            log=h.calibration_log
            assert len(log)==2 and all(x['valid'] for x in log),log
            assert log[0]['end']<log[1]['start'],log
            starts=[r for r in trace if r['calibration']]
            assert starts and starts[0]['frame']>=416,starts
            settled={r['result']['seq']:r['result'] for r in trace if r['result']}
            assert all(r['attributable_action_effect']!='EFFECT' for r in settled.values()),settled
            negatives=[r for r in settled.values() if r['attributable_action_effect']=='NO_EFFECT']
            if isolated:
                assert negatives,'Complete, independent, isolated clock windows must restore liveness.'
                assert h.bad=={'click 500 500':len(negatives)} and h.no_effect_streak==len(negatives),(h.bad,h.no_effect_streak)
                for result in negatives:
                    cert=result['spatial_certificate']
                    assert cert and cert['mask_pixels']==1 and cert['dense_action_frames']
                    assert cert['neutral_windows'][0][1]<cert['neutral_windows'][1][0]
                    assert cert['roi_disjoint'] and result['frame_coverage']['full']
            else:
                assert not negatives and not h.bad and h.no_effect_streak==0,(negatives,h.bad,h.no_effect_streak)
            outcomes.append(dict(coordinate=coordinate,spatially_isolated=isolated,trace=trace,neutral_windows=log,
                                 confirmed_no_effect=len(negatives)))
        return dict(outcomes=outcomes,
                    contract='A complete two-window isolated clock certificate restores NO_EFFECT only; an overlapping clock stays UNKNOWN, and clock pixels never fabricate EFFECT.')
    case('04_one_pixel_clock_two_independent_calibration_windows',[4],calibration)

    def receipt_conflicts():
        a,h,st,info=ready(ns)
        r=full_trial(ns,a,h,info,receipt={'error':'synthetic conflict despite ok=True'})
        assert r['attributable_action_effect']=='INSUFFICIENT_EVIDENCE' and not h.bad,r
        a,h,st,info=ready(ns)
        h=ns['EvidenceLedger']();ledger_observe(h,0)
        o=S(frame=0,info=info)
        h.begin(o,ns['Action']('click',{'x':56,'y':40}),ns['parse_program']('click 500 500'),'click 500 500')
        ledger_observe(h,4,tool='click',receipt={'received_frame':True})
        assert h.pending is None and h.result['input_accepted'] is False,h.result
        return dict(conflicting_error=r,bool_received_frame=h.result)
    case('07_receipt_conflict_and_boolean_frame',[7],receipt_conflicts)

    def cropped_timed_program():
        a,h,st,info=ready(ns)
        tools=copy.deepcopy(TOOLS)
        tools[0]['parameters']['properties']['steps']['items']['properties']['duration_ms']['maximum']=100
        a.gemma.table=ns['ToolTable'](tools)
        r=full_trial(ns,a,h,info,'hold ArrowRight 1000')
        assert r['attributable_action_effect']=='INSUFFICIENT_EVIDENCE' and not h.bad,r
        assert 'partially' in r['reason'],r
        return dict(clamped_ms=100,requested_ms=1000,result=r)
    case('05_partial_timed_program_cannot_be_negative',[5,7],cropped_timed_program)

    def shop_neighbours():
        a,h,st,info=ready(ns,last_frame=20)
        near=((500,500,480,480,520,520),(520,500,500,480,540,520))
        st.ui_buttons=tuple(b[:2] for b in near)
        kw=dict(primary_cmd='wait 200',shop_buttons=((500,500),),work_burst=1)
        completed_shop=0;trace=[]
        for _ in range(14):
            cmd=st.work_and_shop_cycle(**kw)
            if not cmd:break
            f=h.frame;action=send(ns,a,h,info,cmd)
            ledger_observe(h,f+4,tool=action.tool,buttons=near)
            r=ledger_observe(h,f+8,buttons=near)
            trace.append(dict(frame=h.frame,command=cmd,effect=r['attributable_action_effect'],
                              cooling=list(h.cooling.items()),buttons=h.buttons,
                              shop_cooldown=copy.deepcopy(getattr(h,'_r4_shop_cd',{}))))
            if cmd=='click 500 500' and r['attributable_action_effect']=='NO_EFFECT':
                completed_shop+=1
                if completed_shop==2:break
        assert completed_shop==2,trace
        assert not h.cooling and (520,500) in tuple(b[:2] for b in h.buttons),trace[-1]
        return dict(two_confirmed_failures=completed_shop,trace=trace,
                    requirement='Shop cycle controls only its exact command point; no generic neighbour-bin penalty.')
    case('11_second_shop_failure_preserves_neighbour_button',[11],shop_neighbours)

    def calibration_failure_and_rate():
        a,h,st,info=ready(ns);h.baselines.clear()
        for _ in range(2):full_trial(ns,a,h,info)
        assert h._calibration and h._calibration['remaining']==2,h._calibration
        f=h.frame;act=send(ns,a,h,info,'click 500 500')
        assert h.pending['calibration']
        ledger_observe(h,f+4,tool=act.tool)
        r=ledger_observe(h,f+8,missing=(f+6,))
        assert h._calibration is None and h.calibration_log[-1]['valid'] is False
        assert not h.baselines and not h.bad
        for _ in range(2):full_trial(ns,a,h,info)
        assert h._calibration is None,'failed calibration must remain rate limited'
        a2,h2,st2,info2=ready(ns);h2.baselines.clear()
        for _ in range(2):full_trial(ns,a2,h2,info2)
        assert h2._calibration
        deadline=h2._calibration['until'];h2.frame=deadline-1
        assert h2.calibration_command() is None and h2._calibration is None
        return dict(failed_window=r,calibration_log=h.calibration_log,rate_limit_grids=30,
                    expired_plan_refused=True,deadline_frame=deadline)
    case('04_incomplete_calibration_does_not_reuse_or_penalize',[4],calibration_failure_and_rate)

    def background_threshold():
        outcomes=[]
        for count in (1,4032,4033):
            a,h,st,info=ready(ns)
            image=PIX.copy();image.reshape(-1,3)[:count]=255
            r=full_trial(ns,a,h,info,after=image)
            expected='EFFECT' if count==4032 else 'INSUFFICIENT_EVIDENCE'
            assert r['attributable_action_effect']==expected and not h.bad,r
            outcomes.append(dict(changed_pixels=count,share=count/(80*112),result=r))
        # Old/future/overlapping neutral windows are not independent controls.
        for windows in (((-200,-196),(-192,-188)),((32,36),(40,44)),((12,16),(16,20))):
            a,h,st,info=ready(ns)
            h.baselines.clear()
            h.baselines.extend((lo,hi,PIX,PIX,h.epoch,CROP,True) for lo,hi in windows)
            r=full_trial(ns,a,h,info)
            assert r['attributable_action_effect']=='INSUFFICIENT_EVIDENCE' and not h.bad,(windows,r)
            outcomes.append(dict(rejected_neutral_windows=windows,result=r))
        return dict(outcomes=outcomes)
    case('05_threshold_edges_and_neutral_window_independence',[4,5],background_threshold)

    def empty_candidates_recovery():
        a,h,st,info=ready(ns);st.ui_buttons=()
        empty=[st.pair_interact_cycle() for _ in range(12)]
        assert empty==['']*12 and h.seq==0 and not h.bad and not h.cooling and not h.handoff
        st.ui_buttons=((100,100),(500,500))
        source=st.pair_interact_cycle();assert source=='click 100 100',source
        assert h.seq==0,'proposal cannot consume a sequence'
        send(ns,a,h,info,source);assert h.seq==1
        st.ui_buttons=()
        assert st.pair_interact_cycle()=='','must wait for actual submitted source'
        synthetic_settlement(h)
        target=st.pair_interact_cycle()
        assert target=='click 500 500',target
        assert not h.bad and not h.cooling and getattr(h,'no_effect_streak',0)==0
        return dict(empty_proposals=empty,restored_source=source,frozen_target_after_empty=target,
                    actual_sequence_count=h.seq)
    case('08_empty_candidates_recover_without_penalty',[7,8],empty_candidates_recovery)

    def tagged_selectors():
        buttons=((100,100),(150,250),(200,450),(250,650),(300,700))
        expand=ns['_r4_expand_spec']
        ordinary=expand(((250,650),),buttons)
        assert ordinary==[(250,650)],ordinary
        expected=[(150,250),(200,450),(250,650)]
        tagged=expand({'yband':[250,650]},buttons)
        tagged_tuple=expand(('yband',250,650),buttons)
        assert tagged==tagged_tuple==expected,(tagged,tagged_tuple)
        for malformed in ({'yband':[650,250]},{'yband':[True,650]}, {'yband':[-1,650]},
                          {'yband':[0,1000]},{'yband':[float('inf'),650]},
                          {'yband':[250]},('yband',250),'bad',4,{'band':[250,650]}):
            assert expand(malformed,buttons)==[],repr(malformed)
        assert ns['_r4_shop_points']({'yband':[250,650]},buttons)==expected
        assert ns['_r4_resolve_role']([],buttons,'source')==[]
        assert ns['_r4_shop_points']([],buttons)==[]
        assert 'yband' in ns['_R4_BE_HELP'] and 'screen height never implies' in ns['_R4_BE_HELP']
        return dict(ordinary_point=ordinary,explicit_band=tagged,explicit_tagged_tuple=tagged_tuple,
                    invalid_selectors_rejected=10,empty_explicit_selector_means_empty=True)
    case('08_tagged_band_selector_unambiguous_and_bounded',[8,11],tagged_selectors)

    def translated_geometry():
        points=((100,100),(135,100),(170,100))
        def walk(offset):
            a,h,st,info=ready(ns)
            st.ui_buttons=tuple((x+offset[0],y+offset[1]) for x,y in points)
            pairs=[]
            for _ in range(2):
                source=st.pair_interact_cycle();assert source.startswith('click '),source
                send(ns,a,h,info,source);synthetic_settlement(h,effect='EFFECT')
                target=st.pair_interact_cycle();assert target.startswith('click '),target
                send(ns,a,h,info,target);synthetic_settlement(h,effect='NO_EFFECT')
                axy=tuple(int(v) for v in source.split()[1:])
                bxy=tuple(int(v) for v in target.split()[1:])
                pairs.append(((axy[0]-offset[0],axy[1]-offset[1]),(bxy[0]-offset[0],bxy[1]-offset[1])))
            return pairs
        top=walk((0,0));middle=walk((17,300));bottom=walk((42,600))
        assert top==middle==bottom,[top,middle,bottom]
        assert top==[((100,100),(135,100)),((135,100),(170,100))],top
        return dict(top=top,middle_shift=[17,300],middle_relative=middle,
                    bottom_shift=[42,600],bottom_relative=bottom,
                    interpretation='Generic geometry only; no game identity or performance claim.')
    case('08_default_pair_geometry_translation_invariant',[8],translated_geometry)

    def explicit_pair_sweep_handoff():
        a,h,st,info=ready(ns)
        kw=dict(sources=((100,100),),targets=((500,500),(600,600)),end_btn=(900,50))
        commands=[]
        for expected_target in ('click 500 500','click 600 600'):
            source=st.pair_interact_cycle(**kw)
            assert source=='click 100 100',source
            action=send(ns,a,h,info,source)
            assert action.tool!='skip'
            synthetic_settlement(h,effect='INSUFFICIENT_EVIDENCE')
            target=st.pair_interact_cycle(**kw)
            assert target==expected_target,target
            action=send(ns,a,h,info,target)
            assert action.tool!='skip'
            synthetic_settlement(h,effect='INSUFFICIENT_EVIDENCE')
            commands.extend((source,target))
            assert not h.handoff and not h.bad and not h.cooling
            assert getattr(h,'no_effect_streak',0)==0
        finished=st.pair_interact_cycle(**kw)
        assert finished=='' and h.handoff=='r4 pair completed one candidate sweep',h.handoff
        assert h.no_effect_streak==0 and h.no_effect_streak!=6
        assert h.seq==4 and h.pending is None and not h.bad and not h.cooling
        state=h._r4['pair']
        assert state['phase']=='source' and state.get('last_cmd') is None and state.get('last_seq') is None,state
        reason=h.handoff;old_epoch=h.epoch
        repeated=st.pair_interact_cycle(**kw)
        assert repeated=='' and h.seq==4 and h.handoff==reason
        with contextlib.redirect_stdout(io.StringIO()):
            a._new_game(info)
        fresh=a.gemma._be_host
        assert fresh is not h and fresh.epoch>old_epoch and not fresh.handoff
        assert fresh.seq==0 and fresh.pending is None and not fresh.bad and not fresh.cooling
        assert fresh.no_effect_streak==0 and getattr(fresh,'_r4',None) is None
        fresh_state=ns['CtlState'](PIX,None,{},0,0,'')
        fresh_state._be_host=fresh
        fresh_state.ui_buttons=st.ui_buttons
        first=fresh_state.pair_interact_cycle(**kw)
        assert first=='click 100 100' and fresh.seq==0
        return dict(commands_actually_sent=commands,final_sequence=4,handoff_reason=reason,
                    no_effect_streak_at_handoff=0,unknown_penalties={},
                    blocked_repeat=repr(repeated),new_epoch=fresh.epoch,new_game_first_proposal=first,
                    scope='Real helper/_send/Compiler/begin; each accepted complete UNKNOWN settlement is explicitly synthetic. Sweep is distinct from the separately tested six real NO_EFFECT path.')
    case('12_explicit_pair_sweep_separate_from_six_and_reset',[12,13],explicit_pair_sweep_handoff)

    def pointer_roi_geometry():
        mask=ns['_be_pointer_local_mask']
        # These expected rectangles/areas are fixed independently of the helper.
        fixtures=[('center',[(500,500)],825,(28,53,40,73)),
                  ('top_left',[(0,0)],221,(0,13,0,17)),
                  ('bottom_right',[(999,999)],221,(67,80,95,112)),
                  ('drag_disjoint',[(200,200),(800,800)],1650,None),
                  ('drag_overlap',[(400,500),(600,500)],1400,(28,53,28,84))]
        results=[]
        for label,points,area,rect in fixtures:
            actual=mask((80,112),points)
            assert actual.dtype==bool and actual.shape==(80,112)
            assert int(actual.sum())==area,(label,int(actual.sum()),area)
            if rect:
                expected=np.zeros((80,112),bool);y0,y1,x0,x1=rect;expected[y0:y1,x0:x1]=True
                assert np.array_equal(actual,expected),label
            if label=='drag_disjoint':
                expected=np.zeros((80,112),bool);expected[4:29,6:39]=True;expected[51:76,73:106]=True
                assert np.array_equal(actual,expected)
            results.append(dict(region=label,area=area,local_threshold=max(8,int(.03*area))))
        assert np.array_equal(mask((80,112),[(500,500)]*2),mask((80,112),[(500,500)]))
        assert int(mask((80,112),[]).sum())==0
        return dict(convention='round(v*(side-1)/999), ceil(.14*side) half-span, closed clipped rectangle union',
                    fixtures=results,global_threshold=134,total_area=8960)
    case('G1_pointer_roi_geometry_union_and_clipping',[5],pointer_roi_geometry)

    def real_pointer_transitions():
        fixtures=[('click 500 500','center',24,False),
                  ('clicks 500 500 2','center',24,False),
                  ('drag 200 200 800 800','drag',49,True),
                  ('drag 200 200 800 800','drag',49,False),
                  ('click 0 0','edge',8,False),
                  ('drag 400 500 600 500','overlap',42,True)]
        observations=[]
        for cmd,region,threshold,sequence_only in fixtures:
            for count in (threshold-1,threshold):
                a,h,st,info,detail=producer_trial(ns,cmd,changed_pixels(count,region=region),sequence_only=sequence_only)
                r=detail['result'];expected='EFFECT' if count==threshold else 'INSUFFICIENT_EVIDENCE'
                assert r['attributable_action_effect']==expected,(cmd,count,r)
                assert detail['representation_complete'] and r['completed'] and r['input_accepted']
                assert r['frame_coverage']['full'] and r['score_or_progress_delta'] is None
                assert r['net_pixels']==count and not h.bad and not h.cooling and h.no_effect_streak==0
                if expected=='EFFECT':
                    assert r['reason']=='calibrated click/drag visual transition above two static neutral windows'
                observations.append(dict(command=cmd,region=region,changed=count,local_threshold=threshold,**detail))
        # Both sides of the global threshold, wholly outside all target ROIs.
        for cmd,sequence_only in (('click 500 500',False),('clicks 500 500 2',False),('drag 200 200 800 800',True)):
            for count in (133,134):
                a,h,st,info,detail=producer_trial(ns,cmd,changed_pixels(count,region='global'),sequence_only=sequence_only)
                r=detail['result'];expected='EFFECT' if count==134 else 'INSUFFICIENT_EVIDENCE'
                assert r['attributable_action_effect']==expected,(cmd,count,r)
                assert r['score_or_progress_delta'] is None and r['net_pixels']==count
                assert r['frame_coverage']['full'] and detail['representation_complete']
                assert not h.bad and not h.cooling and h.no_effect_streak==0
                observations.append(dict(command=cmd,region='global_outside_ROIs',changed=count,global_threshold=134,**detail))
        return dict(producer_path='_send -> Compiler -> Ledger.begin -> real be_frame_hashes -> Ledger.observe/_classify',
                    trials=observations,
                    limitation='Synthetic 112x80 PNG/SDK observations; no _be_observe crop/resample, real game, score or causal intervention proof.')
    case('G1_real_pointer_producers_local_global_thresholds',[5,9],real_pointer_transitions)

    def pointer_preconditions():
        def seed(a,h,st,info):
            h.bad={'prior_verified_action':2};h.cooling={(25,25):h.frame+100};h.no_effect_streak=3
        def missing_baselines(a,h,st,info):seed(a,h,st,info);h.baselines.clear()
        def contradictory_baseline(a,h,st,info):
            seed(a,h,st,info)
            # A deliberately corrupt metadata negative, never a producer positive.
            records=list(h.baselines);h.baselines.clear()
            for b in records:
                end=b[3].copy();end[0,0]=255
                h.baselines.append((*b[:3],end,*b[4:]))
        def clamped(a,h,st,info):
            seed(a,h,st,info)
            tools=[copy.deepcopy(TOOLS[0])]
            tools[0]['parameters']['properties']['steps']['maxItems']=4
            a.gemma.table=ns['ToolTable'](tools)
        configurations=[('missing_two_baselines','click 500 500',dict(prepare=missing_baselines)),
                        ('dynamic_raw_clock_missing_dense_frame','click 500 500',dict(prepare=seed,clock=True,missing=(34,))),
                        ('dynamic_raw_clock_overlapping_roi','click 0 0',dict(prepare=seed,clock=True)),
                        ('contradictory_background_mask','click 500 500',dict(prepare=contradictory_baseline)),
                        ('missing_raw_frame','click 500 500',dict(prepare=seed,missing=(34,))),
                        ('refused_input','click 500 500',dict(prepare=seed,receipt_updates={'ok':False,'error':'fixture rejection'})),
                        ('clamped_clicks_representation','clicks 500 500 2',dict(prepare=clamped)),
                        ('mixed_operations','click 500 500; tap ArrowRight',dict(prepare=seed))]
        outcomes=[]
        for label,cmd,kwargs in configurations:
            a,h,st,info,detail=producer_trial(ns,cmd,changed_pixels(134,region='global'),**kwargs)
            r=detail['result']
            assert r['attributable_action_effect']=='INSUFFICIENT_EVIDENCE',(label,r)
            assert r['score_or_progress_delta'] is None
            assert h.bad=={'prior_verified_action':2} and h.cooling=={(25,25):128}
            assert h.no_effect_streak==0 and not h.handoff,(label,h.no_effect_streak,h.handoff)
            if label=='refused_input':assert not r['input_accepted'] and not r['completed']
            if label in ('missing_raw_frame','dynamic_raw_clock_missing_dense_frame'):assert not r['frame_coverage']['full']
            if label=='clamped_clicks_representation':assert not detail['representation_complete']
            if label=='contradictory_background_mask':assert r['reason']=='dynamic baseline cannot mask an action'
            outcomes.append(dict(condition=label,negative_counts_retained=True,**detail))
        a,h,st,info=producer_ready(ns)
        action=producer_send(ns,a,h,'click 500 500')
        r=producer_complete(ns,a,h,info,action,after=changed_pixels(134,region='global'),crop=(0,0,111,80))
        assert r['attributable_action_effect']=='INSUFFICIENT_EVIDENCE' and not r['completed'],r
        outcomes.append(dict(condition='crop_boundary',result=r))
        return dict(outcomes=outcomes,unknown_invariant='Verified bad/cooling counts remain unchanged; UNKNOWN resets only the strictly consecutive NO_EFFECT streak.')
    case('G1_pointer_effect_requires_all_existing_gates',[4,5,6,7],pointer_preconditions)

    def real_pair_success():
        outcomes=[]
        for use_drag in (False,True):
            a,h,st,info=producer_ready(ns)
            kw=dict(sources=((200,200),),targets=((800,800),(600,600)),end_btn=(900,50),use_drag=use_drag)
            actual_commands=[]
            first=st.pair_interact_cycle(**kw)
            action=producer_send(ns,a,h,first);actual_commands.append(first)
            if use_drag:
                changed=changed_pixels(49,region='drag')
                effect=producer_complete(ns,a,h,info,action,after=changed)
            else:
                source=producer_complete(ns,a,h,info,action)
                assert source['attributable_action_effect']=='NO_EFFECT',source
                target=st.pair_interact_cycle(**kw)
                assert target=='click 800 800',target
                # Target at (800,800) maps to center (89,63), area 825, threshold 24.
                changed=PIX.copy();changed[51,73:97]=255
                action=producer_send(ns,a,h,target);actual_commands.append(target)
                effect=producer_complete(ns,a,h,info,action,after=changed)
            assert effect['attributable_action_effect']=='EFFECT',effect
            assert effect['reason'].startswith('calibrated click/drag') and effect['score_or_progress_delta'] is None
            successful_seq=effect['seq']
            end=st.pair_interact_cycle(**kw)
            assert end=='click 900 50',end
            assert h._r4['pair']['target_success_seq']==successful_seq
            action=producer_send(ns,a,h,end);actual_commands.append(end)
            assert h._r4['pair']['end_sent_for']==successful_seq
            assert st.pair_interact_cycle(**kw)==''
            end_result=producer_complete(ns,a,h,info,action,after=changed)
            next_cmd=st.pair_interact_cycle(**kw)
            assert next_cmd!='click 900 50' and actual_commands.count('click 900 50')==1
            outcomes.append(dict(use_drag=use_drag,actual_commands=actual_commands,success=effect,
                                 successful_seq=successful_seq,end_result=end_result,next_proposal=next_cmd))
        return dict(outcomes=outcomes,synthetic_settlement_used=False)
    case('G1_real_pair_target_drag_effect_end_once',[8,9],real_pair_success)

    def real_pair_clock_unknown():
        a,h,st,info=producer_ready(ns)
        kw=dict(sources=((100,100),),targets=((500,500),(600,600)),end_btn=(900,50))
        source=st.pair_interact_cycle(**kw)
        action=producer_send(ns,a,h,source);producer_complete(ns,a,h,info,action)
        before_bad=copy.deepcopy(h.bad);before_streak=h.no_effect_streak
        target=st.pair_interact_cycle(**kw)
        assert target=='click 500 500'
        action=producer_send(ns,a,h,target)
        result=producer_complete(ns,a,h,info,action,clock=True)
        assert result['attributable_action_effect']=='INSUFFICIENT_EVIDENCE',result
        assert result['net_pixels']==0 and h.bad==before_bad and h.no_effect_streak==0
        assert not h.cooling and result['score_or_progress_delta'] is None
        next_cmd=st.pair_interact_cycle(**kw)
        assert next_cmd!='click 900 50' and not h._r4['pair'].get('target_success_seq'),(next_cmd,h._r4)
        return dict(target=target,result=result,next_proposal=next_cmd,unchanged_prior_negatives=before_bad,
                    clock='A newly appearing one-pixel clock has no two independent dynamic neutral windows; its coincident endpoints remain UNKNOWN and cannot authorize end.',
                    previous_streak=before_streak,unknown_resets_streak=0,
                    synthetic_settlement_used=False)
    case('G1_real_one_pixel_clock_never_enables_pair_end',[4,5,9],real_pair_clock_unknown)

    def real_shop_recovery():
        outcomes=[]
        for gate in ('unknown','rejected','unresolved'):
            a,h,st,info=producer_ready(ns)
            kw=dict(primary_cmd='wait 200',shop_buttons=((800,100),(900,100)),work_burst=1)
            work=st.work_and_shop_cycle(**kw)
            action=producer_send(ns,a,h,work);producer_complete(ns,a,h,info,action)
            shop=st.work_and_shop_cycle(**kw)
            assert shop=='click 800 100',shop
            action=producer_send(ns,a,h,shop)
            r=producer_complete(ns,a,h,info,action,after=changed_pixels(1,region='global'),
                                receipt_updates={'ok':False} if gate=='rejected' else None)
            assert r['attributable_action_effect']=='INSUFFICIENT_EVIDENCE',r
            if gate=='unresolved':
                # Consumer integrity negative: corrupt this real settled result's command.
                h.result['command']='click 42 42'
            resumed=st.work_and_shop_cycle(**kw)
            assert resumed=='wait 200' and h._r4['shop']['shop_i']==1,(resumed,h._r4)
            assert h._r4['shop']['work_left']==1 and h._r4['shop']['phase']=='work'
            assert not h._r4_shop_cd and not h.cooling and not h.bad and h.no_effect_streak==0
            action=producer_send(ns,a,h,resumed)
            assert h._r4['shop']['work_left']==0
            producer_complete(ns,a,h,info,action,after=changed_pixels(1,region='global'))
            next_shop=st.work_and_shop_cycle(**kw)
            assert next_shop=='click 900 100',next_shop
            outcomes.append(dict(gate=gate,shop=shop,settlement=copy.deepcopy(r),resumed=resumed,next_shop=next_shop,
                                 consumer_result_tampered_only=(gate=='unresolved')))
        return dict(outcomes=outcomes,synthetic_settlement_used=False)
    case('G1_real_shop_unknown_rejected_unresolved_resume_work',[7,10,11],real_shop_recovery)

    def shop_calibration_unsent():
        outcomes=[]
        for burst in (2,3):
            a,h,st,info=producer_ready(ns)
            h.baselines.clear()
            kw=dict(primary_cmd='click 500 500',shop_buttons=((800,100),(900,100)),work_burst=burst)
            trace=[]
            # Two real work emissions with unavailable controls trigger the real
            # neutral calibration producer, with no state or result injection.
            for i in range(2):
                work=st.work_and_shop_cycle(**kw)
                assert work=='click 500 500'
                action=producer_send(ns,a,h,work)
                assert h._r4['shop']['work_left']==burst-i-1
                r=producer_complete(ns,a,h,info,action)
                assert r['attributable_action_effect']=='INSUFFICIENT_EVIDENCE'
            assert h._calibration and h._calibration['remaining']==2,h._calibration
            expected='click 800 100' if burst==2 else 'click 500 500'
            for window in range(2):
                proposal=st.work_and_shop_cycle(**kw)
                assert proposal==expected,(burst,window,proposal,h._r4)
                state=h._r4['shop'];before=(state.get('shop_i',0),state['work_left'])
                action=producer_send(ns,a,h,proposal)
                assert h.pending['calibration'] and h.pending['command']=='wait 200'
                assert state['last_seq'] is None and (state.get('shop_i',0),state['work_left'])==before
                trace.append(dict(intercepted_proposal=proposal,actual_command=h.pending['command'],
                                  seq=h.pending['seq'],cursor_work=before))
                producer_complete(ns,a,h,info,action)
            assert h._calibration is None and len(h.calibration_log)==2
            retry=st.work_and_shop_cycle(**kw)
            assert retry==expected and h._r4['shop'].get('shop_i',0)==0
            assert h._r4['shop']['work_left']==burst-2
            assert not h._r4_shop_cd and not h.bad and not h.cooling and h.no_effect_streak==0
            action=producer_send(ns,a,h,retry)
            assert not h.pending['calibration'] and state['last_seq']==h.pending['seq']
            assert state['work_left']==0
            outcomes.append(dict(burst=burst,intercepted_proposal=expected,retry=retry,trace=trace,
                                 calibration_log=h.calibration_log,actual_resumed_seq=h.pending['seq']))
        return dict(outcomes=outcomes,synthetic_settlement_used=False,
                    scope='Real missing-baseline work trials -> automatic two-window calibration -> real same shop/work retry; no cycle-state positioning.')
    case('G1_real_calibration_intercepted_shop_stays_unsent',[4,7,10,11],shop_calibration_unsent)
    return checks


def main():
    p=argparse.ArgumentParser();p.add_argument('notebook',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();ns=load_notebook(args.notebook)
    try:
        checks=run_tests(ns)
        out=dict(candidate_sha256=hashlib.sha256(args.notebook.read_bytes()).hexdigest(),
                 scope='CPU source-entry tests with synthetic SDK surface; component and Agent.step scopes identified per check',
                 cases=checks,passes=sum(x['status']=='PASS' for x in checks),failures=sum(x['status']=='FAIL' for x in checks))
        args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(dict(candidate_sha256=out['candidate_sha256'],passes=out['passes'],failures=out['failures'],
                              failed=[x['id'] for x in checks if x['status']=='FAIL']),indent=2))
        return int(out['failures']>0)
    finally:cleanup(ns)


if __name__=='__main__':raise SystemExit(main())
