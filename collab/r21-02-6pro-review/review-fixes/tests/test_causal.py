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
                    limitation='Local click/drag motion is conservatively UNKNOWN; no progress claim.')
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
        return dict(unknown_next=nxt,cooldown_point='click 900 100',cooldown_until=expires,
                    after_confirmed_no_effect=after,expiry_next=fresh)
    case('11_shop_unknown_and_exact_cooldown',[11],shops)

    def six():
        a,h,st,info=ready(ns);seq=[]
        for i in range(3):
            r=full_trial(ns,a,h,info,f'click {400+i*10} 500');seq.append(r['attributable_action_effect'])
        count=h.no_effect_streak
        assert count==3,count
        r=full_trial(ns,a,h,info,'click 600 500',missing=(h.frame+6,));seq.append(r['attributable_action_effect'])
        assert h.no_effect_streak==3 and not h.handoff
        for i in range(3):
            r=full_trial(ns,a,h,info,f'click {700+i*10} 500');seq.append(r['attributable_action_effect'])
            if i<2:assert not h.handoff,h.handoff
        assert h.no_effect_streak==6 and h.handoff.startswith('six'),(h.no_effect_streak,h.handoff)
        # A calibrated effect clears the streak, not an unknown.
        a,h,st,info=ready(ns);full_trial(ns,a,h,info)
        moved=PIX.copy();moved[20:23,20:23]=255
        r=full_trial(ns,a,h,info,'tap ArrowRight',after=moved,players=((180,250,9),(260,250,9)))
        assert r['attributable_action_effect']=='EFFECT' and h.no_effect_streak==0
        return dict(sequence=seq,threshold=6,effect_reset=0)
    case('12_six_negative_only_unknown_neutral_effect_reset',[12],six)

    def calibration():
        a,info=new_agent(ns,command='click 500 500',start=20.)
        trace=[];receipt=None
        def clock_obs(f):
            o=observation(f,info,receipt=receipt)
            def raw_at(k):
                image=np.zeros((80,112,3),dtype=np.uint8)
                image[0,0]=(255 if k%2 else 40)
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
        assert not h.bad and h.no_effect_streak==0,(h.bad,h.no_effect_streak)
        starts=[r for r in trace if r['calibration']]
        assert starts and starts[0]['frame']>=416,starts
        assert all(r['result'] is None or r['result']['attributable_action_effect']!='NO_EFFECT' for r in trace)
        return dict(trace=trace,neutral_windows=log,
                    limitation='Complete raw one-pixel clock windows remain dynamic and UNKNOWN; calibration never fabricates EFFECT.')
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
            assert r['attributable_action_effect']=='INSUFFICIENT_EVIDENCE' and not h.bad,r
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
