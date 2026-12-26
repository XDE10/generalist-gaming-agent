import json
import time
import unittest
from collections import deque
from concurrent.futures import Future
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import agent


def snapshot():
    jpeg = BytesIO()
    Image.new("RGB", (128, 80)).save(jpeg, "JPEG")
    return jpeg.getvalue()


class RecorderTests(unittest.TestCase):
    def test_visual_points_and_blob_memory(self):
        c = agent.CoachConvo()
        c.guide,c.repeat_allowed = 'board',True
        c.snapshot = snapshot(),None,None,((0.,.5,1.),)*2
        out = agent._compute(c,"""TOOL: python
p=s.rc_to_xy(0,0)
q=s.rc_to_xy(*s.xy_to_rc(999,999))
b=s.find((0,0,0))[0]
mem['items']=[p,q,b,np.int64(7)]
def stored(): return p,q,b
play([p,q,b,("drag",p,q),(0,0)])""")
        self.assertIsInstance(out,agent._GridPlan,out)
        ops = [op for op,_ in out.steps]
        self.assertEqual([op['xy'] for op in ops[:2]],[(0,0),(999,999)])
        self.assertEqual(ops[3]['xy2'],(999,999))
        self.assertEqual(ops[-1]['xy'],(250,250))
        out = agent._compute(c,"""TOOL: python
p,q,b,n=mem['items']
assert n==7 and b.n>0
play([p,q,b,("drag",p,q),*stored()])""")
        self.assertIsInstance(out,agent._GridPlan,out)
        self.assertEqual([op for op,_ in out.steps],ops[:4]+ops[:3])
        out = agent._compute(c,"""TOOL: python
def choose(s):
    if 'last' in s.mem: return ('drag',*s.mem['last'])
    s.mem['last'] = (s.rc_to_xy(0,0), s.find((0,0,0))[0])
    return s.mem['last'][0]
repeat(choose)""")
        self.assertIsInstance(out,agent._GridPlan,out)
        self.assertEqual(out.steps[0][0]['xy'],(0,0))
        out = agent._compute(c,'TOOL: python\nrepeat(choose)',[],out.memory)
        self.assertIsInstance(out,agent._GridPlan,out)
        self.assertEqual(out.steps[0][0]['xy2'],ops[2]['xy'])
        out = agent._compute(c,"TOOL: python\ndef control(s): return stored()[1]\ninstall(control)")
        self.assertIsInstance(out,agent._Install,out)
        g = agent.QwenAgent()
        g._install_controller(out)
        self.assertEqual(g.ctl.call(agent.ctl_view(Image.new('RGB',(128,80))),None,.2)[0],'click 999 999')

    def test_accumulation_and_complete_screen_paths(self):
        c = agent.CoachConvo()
        c.snapshot = snapshot(),None,None,None
        code = """a=np.zeros((2,2),dtype=np.int32)
np.add.at(a,([0,0,1],[0,0,1]),1)
assert a.tolist()==[[2,0],[0,1]]"""
        self.assertIn('verified',agent._compute(c,'TOOL: python\n'+code+"\nprint('verified')"))
        ctl = "def control(s):\n    "+code.replace('\n','\n    ')+"\n    return 'tap a'\ninstall(control)"
        self.assertIsInstance(agent._compute(c,'TOOL: python\n'+ctl),agent._Install)
        path = [('click',i,200) for i in range(12)]
        command = f'play({path!r})'
        for plan in (agent._compute(c,'TOOL: python\n'+command),
                     agent.FlashNextBackend._text_action(c,'ACT: '+command)):
            self.assertEqual([op['xy'] for op,_ in plan.steps],[(i,200) for i in range(12)])

    def test_repeat_reassignment_and_board_copy(self):
        for grid in (None, ((0.,.5,1.),)*2):
            c = agent.CoachConvo()
            c.snapshot = snapshot(),None,None,grid
            c.guide,c.repeat_allowed = ('board',True) if grid else ('live',False)
            out = agent._compute(c,"""TOOL: python
def choose(s):
    s.mem = {'visit': 1}
    if board:
        s[0][0] = -12
        assert board[0][0] != -12
    return 'tap a'
repeat(choose)""")
            self.assertIsInstance(out,agent._GridPlan,out)
            if grid is None:
                out = agent._compute(c,'TOOL: python\nrepeat(choose)',[],out.memory)
            self.assertIsInstance(out,agent._GridPlan,out)
            self.assertIn("'visit': 1",out.memory[0])

    def test_grid_repeat_keeps_screen_observations(self):
        c = agent.CoachConvo()
        c.snapshot = snapshot(),None,None,((0.,.5,1.),)*2
        c.guide,c.repeat_allowed = 'board',True
        out = agent._compute(c,"TOOL: python\ndef choose(s): return ('click',s.img.shape[1],len(s[0]))\nrepeat(choose)")
        self.assertIsInstance(out,agent._GridPlan,out)
        self.assertEqual(out.steps[0][0]['xy'][1],2)

    def test_controller_log_keeps_fields_precision_and_latest_sample(self):
        import numpy as np
        c = agent.Controller(lambda s:'', '', 0)
        for value in (['go',500,881,500,900,833,833], (38.6,711,146,531,1,-3.,0.),
                      [['obs',[[332,107,[221,4,0]]]]], {'a':.001392,'b':'None','c':None}):
            c.mem['log'] = value
            self.assertEqual(c._signal(),repr(value))
        c.mem['log'] = [np.float32(.003),np.int64(7)]
        self.assertEqual(c._signal(),'[0.003, 7]')
        c.mem['log'] = {'history':[0]*1000+[9],'now':1}
        note = c._signal()
        self.assertLessEqual(len(note),320)
        self.assertIn('…',note)
        self.assertTrue(note.endswith("9], 'now': 1}"),note)

    def test_controller_log_snapshot_is_separate_from_probe_and_repeat_memory(self):
        import numpy as np
        game = agent.QwenAgent()
        game.table = agent.ToolTable([])
        c = game.convo
        c.guide = 'live'
        c.scratch = "{'log': ['analysis']}"
        game.frames.append((2.,snapshot()))
        frame = Image.new('RGB',(128,80))
        game.prev_small = agent._small(frame)
        game.ctl = agent.Controller(lambda s:'','',0.)
        game.ctl.version = 1
        game.ctl.mem = {'log': [(1.2,np.int64(17))]*50, 'mask': np.zeros(3), 'hp': .3, 'q': list(range(5))}
        game._plan_request({},2.,'',frame)
        game.ctl.mem['log'].clear()
        probe = "TOOL: python\nprint(len(s.mem['log']),s.mem['log'][-1],mem['log'])\ns.mem['log'].append(2)\nmem['seen']=1"
        for _ in range(2):
            self.assertIn("50 (1.2, 17) ['analysis']",agent._compute(c,probe))
        self.assertIn('0.3 5',agent._compute(c,"TOOL: python\nprint(s.mem['hp'],len(s.mem['q']))"))
        self.assertEqual(game.ctl.mem['log'],[])
        self.assertEqual(c.scratch,"{'log': ['analysis'], 'seen': 1}")
        plan = agent._compute(c,"TOOL: python\ndef choose(s):\n    return 'tap x' if s.mem['log']==['analysis'] else 'tap y'\nrepeat(choose)")
        step = agent._compute(c,"TOOL: python\nrepeat(choose)",[],plan.memory)
        self.assertEqual(agent.fmt_program([step.steps[0][0]]),'tap x')
        game.ctl.mem = {}
        game._plan_request({},2.,'',frame)
        self.assertIn("{} ['analysis']",agent._compute(c,"TOOL: python\nprint(s.mem,mem['log'])"))
        game.ctl.mem['log'] = np.zeros(2)
        game._plan_request({},2.,'',frame)
        result = agent._compute(c,"TOOL: python\nprint(s.mem,mem['log'])")
        self.assertIn('Partial controller snapshot',result)
        self.assertIn("{} ['analysis']",result)
        game.ctl = None
        game._plan_request({},2.,'',frame)
        self.assertIn("['analysis']",agent._compute(c,"TOOL: python\nprint(s.mem['log'])"))

    def test_large_controller_memory_keeps_whole_recent_records(self):
        import ast
        ctl = agent.Controller(lambda s:'','',0.)
        ctl.mem = {'hp':float('nan'),'log':[(i,"x'"*20) for i in range(900)]}
        text, partial = ctl.probe_memory()
        self.assertTrue(partial)
        self.assertLessEqual(len(text),32768)
        data = ast.literal_eval(text)
        self.assertIsNone(data['hp'])
        self.assertTrue(data['log'])
        self.assertEqual(data['log'],ctl.mem['log'][-len(data['log']):])

    def test_actor_respects_future_inputs_but_can_redirect_a_single_hold(self):
        game = agent.QwenAgent()
        game.plan_t = 88.4
        game.run_entry = dict(source='Actor',ack='accepted')
        game.lat_est, game.commit_until = .8, 90.
        frame = Image.new('RGB',(128,80))
        game.prev_small = agent._small(frame)
        obs = SimpleNamespace(frame=1784,elapsed_s=89.2,info={'grid_frames':4},last_action={},program_left_s=1.05)
        release = dict(keys=[],buttons=[],start_frame=1804)
        with (patch.object(game,'_observe_frame',return_value=(frame,0.,0.,False,game.run_entry,None)),
              patch.object(game,'_actor_step',return_value=(agent.Action('click'),.25)) as actor):
            for keys, buttons in (([],['left']),(['a'],[])):
                obs.program = [dict(keys=keys,buttons=buttons,start_frame=1803), release]
                self.assertEqual(game._step(obs,[])[0].tool,'skip')
                actor.assert_not_called()
                for offset, delay in ((0,.25),(4,.25),(7,.25),(8,.45),(11,.45),(12,.65)):
                    obs.program[0]['start_frame'] = obs.frame + offset
                    action, pad = game._step(obs,[])
                    self.assertEqual((action.tool,pad),('click',delay))
                actor.reset_mock()
            obs.program = [release]
            self.assertEqual(game._step(obs,[])[0].tool,'click')
            obs.program = [dict(keys=[],buttons=['left'],start_frame=1803),release]
            obs.last_action = dict(dropped=[dict(code='lost')])
            self.assertEqual(game._step(obs,[])[0].tool,'click')

    def test_controller_macro_respects_the_last_scheduled_press(self):
        game = agent.QwenAgent()
        game.ctl = SimpleNamespace(on=True,owner=1)
        game.run_entry = dict(owner=1,ack='accepted',start=0,starts=[0,32,94],commit=1.5)
        for tick in (32, 64, 94, 96):
            game._timeline(None,None,SimpleNamespace(frame=tick,image=True),{},[])
            self.assertEqual(game.macro_wait, tick <= 94)

    def test_repeated_inputs_use_sdk_capacity_and_never_collapse_to_one(self):
        table = agent.ToolTable([])
        compiler = agent.Compiler(1600, 1000, table, None)
        for cmd, field in [('tap ArrowRight', 'keys'), ('clicks 300 400', 'buttons')]:
            for n in (14, 25, 40, 65, 99):
                ops = agent.parse_program(f'{cmd} {n}')
                action = compiler.compile(ops, True)
                self.assertEqual(sum(bool(p[field]) for p in action.params['steps']), n)
                self.assertEqual(compiler.compile(ops, False).tool, 'skip')
                self.assertEqual(compiler.sent, 0)
            self.assertNotEqual(compiler.compile(agent.parse_program(cmd+' 1'), False).tool, 'skip')
            ops = agent.parse_program(cmd+' 100')
            self.assertEqual(agent._turn_batch(ops, table, True), ([], ops))
            self.assertEqual(compiler.compile(ops, True).tool, 'skip')
            self.assertEqual(compiler.sent, 0)

    def test_long_wait_keeps_following_clicks_at_requested_time(self):
        table = agent.ToolTable([])
        ops = agent.parse_program('wait 28000; click 466 199; wait 500; click 497 761; wait 1000')
        co = agent.Compiler(1600,1000,table,None)
        steps = co.compile(ops,True).params['steps']
        self.assertEqual([s['duration_ms'] for s in steps[:3]], [10000,10000,8000])
        self.assertEqual(sum(bool(s['buttons']) for s in steps), 2)
        self.assertEqual(co.sent,5)
        self.assertEqual(agent._turn_batch(ops, table, True),(ops,None))

    def test_same_numpy_grid_and_segments_in_probe_and_control(self):
        c = agent.CoachConvo()
        c.guide = 'live'
        c.snapshot = (snapshot(),None,None,None)
        code = """def control(s):
    y,x = np.mgrid[:2,:4]
    a,b = np.split(x[1],[2])
    return 'tap a' if (a+b).tolist()==[2,4] and y[1,0]==1 else 'tap b'
"""
        self.assertIn('tap a', agent._compute(c,'TOOL: python\n'+code+'print(control(s))'))
        fn, err = agent.ctl_compile(code)
        self.assertFalse(err)
        self.assertEqual(fn(None),'tap a')

    def test_frame_translation_uses_the_same_opencv_in_probe_and_controller(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'live',(snapshot(),None,None,None)
        for method in ('phaseCorrelate','phaseCorrelation'):
            code = f"""def control(s):
    win=cv2.createHanningWindow((72,64),cv2.CV_32F)
    a=np.zeros((64,72),dtype=np.float32)
    b=a.copy()
    a[18:34,22:36]=1
    b[21:37,27:41]=1
    (x,y),_=cv2.{method}(a,b,win)
    return 'click %d %d'%(round(x),round(y))"""
            result = agent._compute(c,'TOOL: python\n'+code+'\nprint(control(s))')
            self.assertIn('click 5 3',result)
            fn,err = agent.ctl_compile(code)
            self.assertFalse(err)
            self.assertEqual(fn(None),'click 5 3')

    def test_live_receipt_reports_execution_frame(self):
        g = agent.QwenAgent()
        e = dict(tool='click', t=9.8, source='Actor', cmd='click 567 68', change=None)
        g.log.append(e)
        for frame in (202, None):
            agent.apply_receipt(None, e, dict(tool='click', ok=True, frame=204, run_frame=frame))
            self.assertIn('effect_frame=204 ',g._log_text(1))
            self.assertEqual(e['start'],204)
        agent.apply_receipt(e,dict(tool='click'),dict(tool='click',ok=True,frame=208,replaced={'tool':'click'}))
        e['unsent'] = 'tap w'
        prompt = g._act_prompt({},10.4,'',None)
        self.assertIn('accepted then replaced effect_frame=204',prompt)
        self.assertIn('not sent: tap w',prompt)

    def test_live_sequence_runs_once_between_inputs(self):
        for accepted in (False, True):
            game = agent.QwenAgent()
            game.convo.guide = 'live'
            game.plan_t = game.last_elapsed = 1.
            game.convo.lifetime = 90
            game.convo.deadline = None
            obs = SimpleNamespace(info={}, image=snapshot(), frame=20, elapsed_s=1., last_action={})
            game._observe_frame(obs,{},1.,{},False)
            result = Future()
            result.set_result('PLAN: click exactly once\nACT: click 123 345; wait 200; click 456 789\nCODE: none')
            game.pending_plan = result,game.game_epoch, None, False
            game.coach_reply_can_act = True
            with patch.object(agent.MANAGER,'ready',return_value=True), patch.object(agent.MANAGER,'generate',return_value='tap a') as actor, patch.object(agent.BACKGROUND_COACH,'available',return_value=True), patch.object(agent.BACKGROUND_COACH,'start',return_value=Future()) as coach:
                for frame,remaining,expected in [(24,.1,'skip'),(28,0,'sequence'),(32,.2 if accepted else 0,'skip'),(36,0,'skip')]:
                    obs.frame,obs.elapsed_s,obs.program_left_s = frame,frame/20,remaining
                    obs.last_action = dict(ok=accepted if frame==32 else True,frame=frame,run_frame=frame,tool='sequence' if frame==32 else 'skip')
                    self.assertEqual(game._step(obs,[])[0].tool, expected)
                    if frame == 32 and accepted:
                        coach.assert_not_called()
                for tick in range(40,121,4):
                    if coach.called:
                        break
                    obs.frame,obs.elapsed_s = tick,tick/20
                    obs.last_action = dict(ok=True,frame=tick,run_frame=tick,tool='skip')
                    self.assertEqual(game._step(obs,[])[0].tool,'skip')
                actor.assert_not_called()
                self.assertNotIn('click exactly once',game.notes)
                self.assertFalse(game.play.plan)
                self.assertIn('click exactly once',game.journal[-1][1]['PLAN'])
                coach.assert_called_once()
                self.assertIn('Coach click 123 345',game._log_text(4))
                self.assertIn('Coach click 123 345',coach.call_args.args[0][2])
                if accepted:
                    self.assertAlmostEqual(game.convo.snapshot_dt,obs.elapsed_s-1.4)

    def test_legacy_labels_cannot_choose_the_executor(self):
        for guide in ('live','manual','board'):
            for mode in ('','live','turns'):
                game = agent.QwenAgent()
                game.convo.guide = guide
                game.turn_hold = guide != 'live'
                label = 'MODE: '+mode+'\n' if mode else ''
                game._read_advice(label+'PLAN: check for motion\nACT: tap w',1.)
                self.assertTrue(game.turn_hold)
                self.assertEqual(game.turn_ops[0]['op'],'tap')
                self.assertFalse(game.play.plan)
                game._read_advice('PLAN: follow the moving dot\n'+label,2.)
                self.assertFalse(game.turn_hold or game.turn_ops)
                self.assertEqual(game.play.plan, 'follow the moving dot')
                self.assertNotIn('MODE',game._journal_text(3.))
                self.assertNotIn('MODE',game._act_prompt({},3.,'',None))
                for action in ('ACT: tap w','PLAN: follow the moving dot'):
                    game._install_controller("def control(s): return 'tap a'")
                    game._read_advice(label+action,3.)
                    self.assertFalse(game.ctl.on)
                    self.assertEqual(bool(game.turn_ops),action.startswith('ACT:'))

    def test_unrelated_headers_do_not_consume_an_action_after_code(self):
        self.assertEqual(agent.advice_fields('PLAN: none\nI will inspect first.')['PLAN'],'none')
        self.assertEqual(agent.advice_fields('CODE: none\nStopping now.\nACT: tap d')['ACT'],'tap d')
        self.assertEqual(agent.advice_fields('CODE: keep.')['CODE'],'keep')
        self.assertEqual(agent.advice_fields('PLAN: steer\nEXTRA: unknown\nACT: tap w')['PLAN'],'steer')
        for label in ('', 'MODE: live', 'mode: turns', '**MODE:** live', 'EXTRA: unknown', 'MODE: live (fast)'):
            for action in ('ACT: tap w', 'PLAN: steer'):
                reply = f'CODE: none\n{label}\n{action}'
                self.assertEqual(agent.advice_fields(reply), agent.advice_fields('CODE: none\n'+action))
                g = agent.QwenAgent()
                g._install_controller("def control(s): return 'tap a'")
                g._read_advice(reply, 2.)
                self.assertFalse(g.ctl and g.ctl.on)
                self.assertEqual(bool(g.turn_ops), action.startswith('ACT'))
                self.assertEqual(g.play.plan, 'steer' if action.startswith('PLAN') else '')

    def test_feedback_alone_does_not_resume_an_old_delegation(self):
        for reply in ('SCREEN: ready', 'CODE: none', 'ACT: not_an_action'):
            g = agent.QwenAgent()
            g.play.publish('steer left', 1.)
            g._finish_program(2.)
            g._read_advice(reply, 3.)
            self.assertTrue(g.program_wait, reply)
            g._read_advice('PLAN: steer right', 4.)
            self.assertFalse(g.program_wait)
            self.assertEqual(g.play.plan, 'steer right')

    def test_cancel_delegation_waits_for_a_new_decision(self):
        g = agent.QwenAgent()
        g._read_advice('PLAN: steer left', 1.)
        g._read_advice('PLAN: none\nCODE: none', 2.)
        self.assertFalse(g.play.plan)
        self.assertNotIn('steer left',g.notes)
        self.assertTrue(g.program_wait)

    def test_stop_does_not_restore_delegation_or_stall_keep(self):
        g = agent.QwenAgent()
        g._read_advice('PLAN: steer left', 1.)
        g._install_controller("def control(s): return 'tap a'")
        f = Future()
        f.set_result('CODE: keep')
        g.pending_plan = f,g.game_epoch,None,False
        g.plan_t, g.coach_reply_can_act = 2., True
        g._consume_plan(3.,True)
        self.assertIsNone(g.pending_plan)
        g._read_advice('CODE: none',4.)
        self.assertFalse(g.play.plan)
        self.assertNotIn('steer left',g.notes)
        self.assertTrue(g.program_wait)

    def test_single_inputs_get_the_same_settled_feedback(self):
        for action in ('tap w','click 200 200','click 200 200; wait 100','rclick 200 200'):
            g = agent.QwenAgent()
            g._read_advice('ACT: '+action, 1.)
            self.assertTrue(g.turn_ops and g.turn_hold, action)

    def test_completed_program_and_stationary_input_never_choose_the_next_executor(self):
        for grid in (None, ((0.,.5,1.),)*2):
            g = agent.QwenAgent()
            g.plan_grid = grid
            g.turn_hold = True
            g.convo.guide = 'board'
            g._finish_program(5.)
            self.assertTrue(g.program_wait)
            self.assertFalse(g.turn_hold)
            for still in (3,0):
                g.turn_still = still
                g._read_advice('ACT: tap w',6.)
                self.assertTrue(g.turn_hold)
                self.assertEqual(g.turn_ops[0]['key'],'w')
            g._read_advice('PLAN: steer',7.)
            self.assertFalse(g.turn_ops or g.turn_hold or g.program_wait)
            self.assertEqual(g.play.plan,'steer')

    def test_review_after_action_has_controller_tools_and_memory(self):
        g = agent.QwenAgent()
        g.last_elapsed = 1.
        g._install_controller("def control(s): return 'tap a'")
        g.ctl.mem['log'] = 'observation'
        g._ctl_stop('done',2.)
        g.turn_hold = True
        img = snapshot()
        g._observe_frame(SimpleNamespace(image=img,frame=44),{},2.2,{},False)
        with patch.object(agent,'_board',return_value=(None,None)):
            req = g._plan_request({},2.2,'',Image.open(BytesIO(img)))
        self.assertIn('CONTROLLER: v1',req[2])
        self.assertIn('observation',str(g.convo.program_memory))
        self.assertIn('CODE: rollback',req[2])
        self.assertNotRegex(req[0]+req[2],r'\bMODE\b')

    def test_macro_visual_comparison_does_not_replace_motion_frames(self):
        game = agent.QwenAgent()
        game.table = agent.ToolTable([])
        game.convo.guide = 'live'
        game.plan_t = 2.4
        game.full = True
        for t,red in [(18.2,0),(22.2,20),(22.4,22)]:
            buf = BytesIO()
            frame = Image.new('RGB',(128,80),(red,0,0))
            frame.save(buf,'PNG')
            game.frames.append((t,buf.getvalue()))
            game._observe_controller(frame,t,None,False)
        game.turn_before = game.frames[0]
        game.prev_small = agent._small(frame)
        game.run_entry = dict(source='Coach',t=18.2,cmd='tap w',ack='accepted',start=368)
        request = game._plan_request({},22.4,'',frame)
        self.assertIn('effect_frame=368',request[2])
        self.assertEqual(request[1][0].getpixel((0,0)),(0,0,0))
        result = agent._compute(game.convo,"TOOL: python\nprint(int(s.prev[0,0,0]),int(s.prev_raw[0,0,0]),round(s.dt,2),int(s.img[0,0,0]))")
        self.assertIn('20 20 0.2 22',result)
        self.assertIsNone(game.turn_before)

    def test_play_shows_the_frame_between_inputs_without_changing_motion(self):
        game = agent.QwenAgent()
        game.table = agent.ToolTable([])
        game.convo.guide = 'live'
        game.plan_t = 135.4
        game.program_wait = game.full = True
        for t,red,cmd in [(139.6,0,'click 367 737'),(140.8,15,'wait 1000'),(143.,18,'click 497 736'),
                          (144.,0,''),(144.2,0,'wait 1000'),(146.2,1,''),(146.4,2,'')]:
            buf = BytesIO()
            frame = Image.new('RGB',(128,80),(red,0,0))
            frame.save(buf,'PNG')
            game.frames.append((t,buf.getvalue()))
            game._observe_controller(frame,t,None,False)
            if cmd:
                entry = dict(source='Python',t=t,cmd=cmd,ack='accepted',start=round(t*20)+4)
                game.turn_experience.sent(entry,buf.getvalue(),None,None)
        game.prev_small = agent._small(frame)
        request = game._plan_request({},146.4,'',frame)
        self.assertIn('3.4 s ago',request[2])
        self.assertEqual(request[1][0].getpixel((0,0)),(18,0,0))
        self.assertEqual(game.convo.snapshot[1],game.frames[2][1])
        self.assertAlmostEqual(game.convo.snapshot_dt,3.4)
        self.assertAlmostEqual(game.convo.sense.dt,.2)
        self.assertFalse(game.turn_experience.probes)

    def test_between_needs_separate_confirmed_inputs_in_the_same_view(self):
        xp = agent.TurnExperience()
        entry = dict(source='Python',t=2.,cmd='click 1 2; click 3 4',ack='accepted')
        xp.sent(entry,b'a',None,None)
        self.assertIsNone(xp.between(1.,None))
        for change in [dict(ack='refused'),dict(replaced=True),dict(accepted=False),dict(t=0.),
                       dict(cmd='wait 500'),dict(source='Actor')]:
            xp.sent(entry | change,b'b',None,None)
            self.assertIsNone(xp.between(1.,None))
            xp.probes.pop()
        xp.sent(entry,b'c',None,(0,0,128,80))
        xp.sent(entry,b'd',True,None)
        self.assertIsNone(xp.between(1.,None))
        xp.sent(entry | dict(t=3.,cmd='wait 500; click 1 2'),b'e',None,None)
        self.assertEqual(xp.between(1.,None),(3.,b'e'))

    def test_menu_frame_never_becomes_motion_input(self):
        game = agent.QwenAgent()
        game.turn_hold = True
        game.plan_t = .2
        for i,color in enumerate(('black','white','white'),1):
            frame = Image.new('RGB',(128,80),color)
            buf = BytesIO()
            frame.save(buf,'PNG')
            obs = SimpleNamespace(image=buf.getvalue(),frame=4*i)
            game._observe_frame(obs,{},i*.2,{},False)
            if i==1:
                game.turn_before = game.frames[-1]
                continue
            game._plan_request({},i*.2,'',frame)
            self.assertIsNone(game.turn_before)
            self.assertEqual(len(game.convo.sense.samples),i-1)
            probe = agent._compute(game.convo,'TOOL: python\nprint(s.prev is None, round(s.dt,1))')
            self.assertIn('True 0.0' if i==2 else 'False 0.2',probe)

    def test_live_macro_respects_scene_and_controller(self):
        game = agent.QwenAgent()
        game.convo.guide = 'live'
        game.last_elapsed = 1.
        game._install_controller("def control(s): return 'tap a'")
        game._read_advice('ACT: tap x\nCODE: keep',1.)
        self.assertTrue(game.ctl.on)
        self.assertFalse(game.turn_ops)
        result = Future()
        result.set_result('ACT: tap x\nCODE: none')
        game.pending_plan = result,game.game_epoch, None, False
        game.plan_t = 1.
        game.coach_reply_can_act = False
        game._consume_plan(2.,True)
        self.assertIsNone(game.pending_plan)
        self.assertTrue(game.ctl.on)
        self.assertFalse(game.turn_ops)

    def test_live_program_handoff(self):
        g = agent.QwenAgent()
        c = g.convo
        c.guide = 'live'
        c.snapshot = (snapshot(), None, None, None)
        g.turn_reference = snapshot(), None
        g.last_elapsed = g.plan_t = 2.4
        g._install_controller("def control(s): return 'tap a'")
        out = agent._compute(c, """TOOL: python
mem['n'] = 0
def choose(s):
    s.mem['n'] += 1
    if s.mem['n'] > 1: return 'DONE tested'
    return 'tap b' if s.pixel(0,0)[0] > 200 else 'tap a'
repeat(choose)""")
        self.assertIsInstance(out, agent._GridPlan)
        self.assertFalse(out.steps)
        f = Future()
        f.set_result(out)
        g.pending_plan = f, g.game_epoch, None, False
        g.coach_reply_can_act = True
        self.assertIs(g._consume_plan(21., True), False)
        self.assertTrue(g.ctl.on)
        g.last_elapsed = 22.
        g._consume_plan(22.)
        self.assertFalse(g.ctl.on)
        im = Image.new('RGB', (128,80), 'white')
        b = BytesIO()
        im.save(b,'JPEG')
        obs = SimpleNamespace(image=b.getvalue())
        self.assertEqual(g.turn_t, 22.)
        self.assertTrue(g._check_search(im,22.,SimpleNamespace(held={'buttons':['left']}),{}))
        self.assertIs(g.search_plan, out)
        self.assertIsNone(out.pending)
        for t in (22.,23.):
            self.assertTrue(g._check_search(im,t,obs,{}))
            out.pending.result(10)
            g._check_search(im,t+.2,obs,{})
            if t == 22.:
                self.assertEqual(agent.fmt_program(g.turn_ops),'tap b')
                g.turn_ops = None
                out.entry = dict(ack='accepted',change=.01,cmd='tap b')
        self.assertFalse(g.turn_hold)
        self.assertIsNone(g.search_plan)
        self.assertIn('DONE tested',str(g.search_report))
        self.assertIn('2',c.scratch)
        play = agent._compute(c,"TOOL: python\nplay(['click 20 30'])")
        g._read_advice(play,24.)
        g._check_search(im,24.,obs,{'dropped':[{}]})
        self.assertFalse(g.turn_hold)
        self.assertIsNone(g.turn_ops)

    def test_coach_observation_owns_input_until_reply(self):
        g = agent.QwenAgent()
        with patch.object(g, '_actor_step',return_value=(agent.Action('skip'),0.)) as actor, patch.object(agent,'_board',return_value=(None,None)), \
             patch.object(agent.BACKGROUND_COACH,'available',return_value=True), \
             patch.object(agent.BACKGROUND_COACH,'start',return_value=Future()) as start:
            for t in (.2, .4, .6, .8, 2.4, 10., 22.):
                obs = SimpleNamespace(image=snapshot(),frame=int(t*20),elapsed_s=t,info={},last_action={})
                self.assertEqual(g._step(obs,[])[0].tool,'skip')
            actor.assert_not_called()
            start.assert_called_once()
            g.pending_plan[0].set_result('CODE: none\nPLAN: move left')
            obs.frame,obs.elapsed_s = 444,22.2
            g._step(obs,[])
            actor.assert_called_once()

    def test_retained_solver_can_run_from_a_final_call(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'live',(snapshot(),None,None,None)
        agent._compute(c,"""TOOL: python
H,W=s.img.shape[:2]
def size(): return W,H
def choose(s): return ('click',*size())""")
        self.assertIn('choose',c.helpers)
        submit = agent.FlashNextBackend._text_action
        for out in ('ACT: repeat(choose)','SCREEN: ready\nCODE: none\nrepeat(choose)'):
            plan = submit(c,out)
            self.assertIsInstance(plan,agent._GridPlan,plan)
            self.assertEqual(plan.policy,'choose')
            self.assertFalse(plan.steps)
        for out in ('PLAN: use the next frame\nrepeat(choose)','CODE: keep\nrepeat(choose)',
                    'ACT: click 50 70\nrepeat(choose)','LEARNED: try repeat(choose) later'):
            self.assertEqual(submit(c,out),out)
        self.assertEqual(submit(c,'ACT: repeat(missing)'),agent._NO_PLAN)
        self.assertIn('retained function',c.tool_error)

    def test_repeat_waits_for_accepted_drag_before_sampling(self):
        g = agent.QwenAgent()
        image = snapshot()
        g.convo.guide,g.last_elapsed,g.plan_t = 'live',126.,91.
        g._observe_frame(SimpleNamespace(image=image,frame=2520),{},126.,{},False)
        g.turn_reference = image,g.fbox
        cmd = 'drag 255 155 626 155'
        plan = agent._GridPlan([(cmd,None)],None,None,'')
        plan.policy = 'choose'
        g._read_advice(plan,91.)
        g.turn_ops,g.turn_until,g.turn_still = None,126.,0
        plan.entry = dict(cmd=cmd,ack='accepted',change=.01)
        with patch.object(agent.BACKGROUND_COACH.pool,'submit',return_value=Future()) as submit, patch.object(
                g,'_actor_step') as actor,patch.object(g,'_request_coach') as review:
            for i,left in enumerate((.45,.25,.05,0.,0.,0.),1):
                obs = SimpleNamespace(image=image,frame=2520+4*i,elapsed_s=126.+.2*i,info={},
                    last_action={'ok':True},held={'buttons':['left'] if i in (2,3) else []},program_left_s=left)
                self.assertEqual(g._step(obs,[])[0].tool,'skip')
                self.assertIs(g.search_plan,plan)
                self.assertEqual(submit.call_count,int(i==6))
            actor.assert_not_called()
            review.assert_not_called()

    def test_screen_plan_without_board(self):
        game = agent.QwenAgent()
        c = game.convo
        c.guide = 'manual'
        c.snapshot = (snapshot(),None,None,None)
        game.turn_reference = snapshot(), None
        for ok in (True,False):
            plan = agent._compute(c, "TOOL: python\nplay(['click 122 311', 'click 703 428'])")
            self.assertIsInstance(plan, agent._GridPlan)
            game._read_advice(plan, 1.)
            game.turn_ops = game.turn_ops[1:]
            game.turn_still = 3
            plan.entry = dict(ack='accepted',change=.001)
            game._check_search(Image.new('RGB',(128,80)), 2., SimpleNamespace(), {'ok':ok})
            if ok:
                self.assertEqual(agent.fmt_program(game.turn_ops),'click 703 428')
            else:
                self.assertIsNone(game.turn_ops)

    def test_screen_repeat_uses_new_observation(self):
        c = agent.CoachConvo()
        c.guide = 'manual'
        c.snapshot = (snapshot(),None,None,None)
        out = agent._compute(c, '''TOOL: python
def choose(s):
    s.mem['n'] = s.mem.get('n', 0) + 1
    if s.mem['n'] == 1: return 'tap a'
    if s.pixel(0,0)[0] > 200: return 'tap b'
repeat(choose)''')
        self.assertFalse(out.steps)
        out = agent._compute(c,'TOOL: python\nrepeat(choose)',[],out.memory)
        self.assertEqual(agent.fmt_program([out.steps[0][0]]),'tap a')
        buf = BytesIO()
        Image.new('RGB',(128,80),'white').save(buf,'JPEG')
        c.snapshot = (buf.getvalue(),snapshot(),None,None)
        second = agent._compute(c,'TOOL: python\nrepeat(choose)',[],out.memory)
        self.assertEqual(agent.fmt_program([second.steps[0][0]]),'tap b')
        c.snapshot = (snapshot(),buf.getvalue(),None,None)
        stop = agent._compute(c,'TOOL: python\nrepeat(choose)',[],second.memory)
        self.assertIn('Policy stopped',stop)

    def test_screen_repeat_can_observe_then_return_a_timed_macro(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'manual',(snapshot(),None,None,None)
        out = agent._compute(c, """TOOL: python
def choose(s):
    s.mem['n'] = s.mem.get('n',0)+1
    if s.mem['n']==1: return ''
    if s.mem['n']==2: return 'drag 180 300 400 500; wait 350'
repeat(choose)""")
        out = agent._compute(c,'TOOL: python\nrepeat(choose)',[],out.memory)
        self.assertEqual(out.steps,[])
        out = agent._compute(c,'TOOL: python\nrepeat(choose)',[],out.memory)
        self.assertEqual(agent.fmt_program([op for op,_ in out.steps]),'drag 180 300 400 500; wait 350')
        end = agent._compute(c,'TOOL: python\nrepeat(choose)',[],out.memory)
        self.assertIsInstance(end,agent._PolicyEnd)

    def test_screen_repeat_finishes_split_commands_before_next_observation(self):
        g = agent.QwenAgent()
        g.table,g.use_sequence = agent.ToolTable([]),False
        img = snapshot()
        frame = Image.open(BytesIO(img))
        g.turn_reference = (img,None)
        g.frames.append((1.,img))
        g.convo.guide,g.convo.snapshot = 'manual',(img,None,None,None)
        g.plan_t = g.last_elapsed = 1.
        g._read_advice(agent._compute(g.convo,"""TOOL: python
def choose(s):
    mem['n']=mem.get('n',0)+1
    return 'click 133 157; click 333 430'
repeat(choose)"""),1.)
        commands = []
        for k in range(8):
            obs = SimpleNamespace(image=img,info={},frame=200+20*k,last_action={},held={},program_left_s=0)
            t = g.last_elapsed = 10.+k
            plan = g.search_plan
            if plan.pending:
                plan.pending.result(8)
            if plan.entry:
                plan.entry.update(ack='accepted',change=.2,start=obs.frame-3)
            if not g._check_search(frame,t,obs,{}) and g.turn_ops:
                g._turn_step(obs,frame,t,{},.2,False,*frame.size,0)
                commands.append(g.last_action)
        self.assertEqual(commands, ['[turn] click 133 157','[turn] click 333 430']*2)
        self.assertIsNone(g.search_plan)
        self.assertEqual(g.convo.scratch,"{'n': 2}")

    def test_repeat_returns_last_observation_only_when_consumed(self):
        game = agent.QwenAgent()
        c = game.convo
        c.guide, c.snapshot = 'manual', (snapshot(),None,None,None)
        first = agent._compute(c,"""TOOL: python
def choose(s):
    mem['count'] = mem.get('count',0)+1
    if mem['count']==1: return 'tap a'
    return 'DONE inspected'
repeat(choose)""")
        self.assertFalse(first.steps)
        first = agent._compute(c,'TOOL: python\nrepeat(choose)',[],first.memory)
        final = agent._compute(c,'TOOL: python\nrepeat(choose)',[],first.memory)
        self.assertEqual(c.scratch,'{}')
        first.pending = Future()
        first.pending.set_result(final)
        self.assertIn('DONE inspected',game._policy_result(first))
        self.assertIn('count',c.scratch)
        self.assertIn('2',agent._compute(c,"TOOL: python\nprint(mem['count'])"))
        game.reset_game()
        self.assertEqual(game.convo.scratch,'{}')

    def test_repeat_interruption_keeps_only_consumed_memory(self):
        g = agent.QwenAgent()
        c = g.convo
        c.guide,c.snapshot = 'manual',(snapshot(),None,None,None)
        first = agent._compute(c,"""TOOL: python
def choose(s, cache=[]):
    cache.append(1)
    s.mem['count'] = len(cache)
    return 'tap a'
repeat(choose)""")
        plan = agent._compute(c,'TOOL: python\nrepeat(choose)',[],first.memory)
        g.search_plan = plan
        plan.pending = Future()
        plan.pending.set_result(agent._compute(c,'TOOL: python\nrepeat(choose)',[],plan.memory))
        g._finish_program(3.)
        self.assertEqual(c.scratch,"{'count': 1}")
        self.assertTrue(agent._compute(c,'TOOL: python\nprint(mem["count"])').startswith('1'))
        g.search_plan = plan
        done = agent._PolicyEnd('DONE')
        done.scratch = "{'count': 3}"
        g._read_advice(done,4.)
        self.assertEqual(c.scratch,done.scratch)
        g._new_game()
        self.assertEqual(g.convo.scratch,'{}')

    def test_repeat_restores_callable_defaults_and_mutable_state(self):
        c = agent.CoachConvo()
        c.guide, c.snapshot = 'manual', (snapshot(),None,None,None)
        first = agent._compute(c, """TOOL: python
import random
def move(i): return 'tap a' if i == 1 else 'tap b'
def choose(s, cache=[], fn=move, *, pick=random.sample):
    cache.append(1)
    return pick([fn(len(cache))],1)[0]
repeat(choose)""")
        self.assertFalse(first.steps)
        first = agent._compute(c,'TOOL: python\nrepeat(choose)',[],first.memory)
        self.assertEqual(agent.fmt_program([first.steps[0][0]]),'tap a')
        second = agent._compute(c,'TOOL: python\nrepeat(choose)',[],first.memory)
        self.assertEqual(agent.fmt_program([second.steps[0][0]]),'tap b')
        result = agent._compute(c,"TOOL: python\ndef transient(s, x=s.img): return x")
        self.assertIn('Ran this turn only',result)
        self.assertNotIn('transient',c.helpers)

    def test_repeat_cache_does_not_consume_the_analysis_memory(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'manual',(snapshot(),None,None,None)
        p = agent._compute(c,"""TOOL: python
def choose(s,cache={}):
    if cache:
        return 'tap a' if cache[1499]==1499**4 else 'tap c'
    cache.update({i:i**4 for i in range(3000)})
    return 'tap b'
repeat(choose)""")
        p = agent._compute(c,'TOOL: python\nrepeat(choose)',[],p.memory)
        self.assertEqual(p.memory[0],'{}')
        self.assertGreater(len(p.memory[1]),32768)
        q = agent._compute(c,'TOOL: python\nrepeat(choose)',[],p.memory)
        self.assertIn('tap a',q)

    def test_numpy_measurements_survive_next_call(self):
        c = agent.CoachConvo()
        c.guide, c.repeat_allowed = 'manual', True
        c.snapshot = snapshot(), None, None, None
        agent._compute(c, "TOOL: python\nmem['xy'] = (np.mean([2,3]),np.sum([4,5]))")
        self.assertEqual(agent._compute(c, "TOOL: python\nprint(mem['xy'])").splitlines()[0], '(2.5, 9)')

    def test_retained_function_tracks_executed_definition(self):
        c = agent.CoachConvo()
        c.guide = 'manual'
        c.snapshot = snapshot(), None, None, None
        def run(code):
            return agent._compute(c, 'TOOL: python\n' + code)
        run('def f(): return 1')
        self.assertIn('ZeroDivisionError', run('def f(): return 2\nprint(1/0)'))
        self.assertEqual(run('print(f())').splitlines()[0], '2')
        run('print(1/0)\ndef f(): return 3')
        self.assertEqual(run('print(f())').splitlines()[0], '2')

    def test_new_program_can_reuse_captured_names_and_imports(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'manual',(snapshot(),None,None,None)
        agent._compute(c,"""TOOL: python
from time import perf_counter as clock
W=(2,3)
KEYS=['a','b']
def old(depth=4):
    return W[0],KEYS[0],clock()>0
""")
        p = agent._compute(c,"""TOOL: python
def other(s):
    return 'tap '+KEYS[W[1]-2] if clock()>0 else ''
repeat(other)""")
        self.assertIsInstance(p,agent._GridPlan,p)
        q = agent._compute(c,'TOOL: python\nrepeat(other)',[],p.memory)
        self.assertIn('tap b',q)
        self.assertIn('NameError',agent._compute(c,'TOOL: python\nprint(depth)'))
        out = agent._compute(c,"TOOL: python\ndef control(s): return other(s)\ninstall(control)")
        self.assertIsInstance(out,agent._Install,out)
        self.assertEqual(agent.ctl_compile(out)[0](None),'tap b')
        reply = agent._compute(c,'TOOL: python\nW=(7,8)\ndef now(): return W[0]\nprint(old(), now())')
        self.assertTrue(reply.startswith("(2, 'a', True) 7"),reply)
        self.assertTrue(agent._compute(c,'TOOL: python\nprint(W)').startswith('(7, 8)'))
        agent._compute(c,'TOOL: python\nW=12')
        self.assertTrue(agent._compute(c,'TOOL: python\nprint(W, now())').startswith('12 7'))
        agent._compute(c,'TOOL: python\ndel W')
        self.assertIn('NameError',agent._compute(c,'TOOL: python\nprint(W)'))

    def test_helpers_share_the_same_counter_in_analysis_repeat_and_control(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'manual',(snapshot(),None,None,None)
        def run(code, memory=None):
            return agent._compute(c,'TOOL: python\n'+code,None if memory is None else [],memory)
        run("counts = {'n':[0]}\ndef visit(): counts['n'][0] += 1")
        self.assertTrue(run("visit()\nprint(counts['n'][0])").startswith('1'))
        p = run("""counts['n'][0] = 0
def choose(s):
    visit()
    return 'tap a' if counts['n'][0] == 1 else 'tap b'
repeat(choose)""")
        for cmd in ('tap a', 'tap b'):
            p = run('repeat(choose)',p.memory)
            self.assertIn(cmd,p)
        out = run("def control(s): return choose(s)\ninstall(control)")
        self.assertIsInstance(out,agent._Install,out)
        fn,err = agent.ctl_compile(out)
        self.assertFalse(err)
        self.assertEqual((fn(None),fn(None)),('tap a','tap b'))
        run('choose = 5')
        self.assertTrue(run('print(choose)').startswith('5'))
        run("cache={}\ndef store(i): cache[i] = i; return len(cache)")
        self.assertIn('Keeping prior value of cache',run("cache.update({i:i for i in range(500)})"))
        self.assertTrue(run("print(store(1))").startswith('1'))
        run("N=[0]\ndef inc(): N[0]+=1\ndef get(): return N[0]\n1/0")
        self.assertTrue(run("inc(); print(get())").startswith('1'))

    def test_failed_install_does_not_publish_probe_changes(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'live',(snapshot(),None,None,None)
        def run(code):
            return agent._compute(c,'TOOL: python\n'+code)
        run('def aim(x): return x+1')
        self.assertIn('Ran this turn only',run('def aim(x=s.img): return x'))
        self.assertTrue(run('print(aim(1))').startswith('2'))
        result = run("""def aim(x): return x+9
mem['draft'] = True
set_score_box(1,2,30,40)
def control(s): return missing(aim(1))
install(control)""")
        self.assertIn('missing live binding',result)
        self.assertIsNone(c.score_box)
        self.assertTrue(run("print(aim(1), mem.get('draft'))").startswith('2 None'))

    def test_unexecuted_import_does_not_replace_working_helper(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'live',(snapshot(),None,None,None)
        agent._compute(c,'TOOL: python\nfrom math import floor as op\ndef f(fn=op): return fn(1.9)')
        agent._compute(c,'TOOL: python\n1/0\nfrom time import perf_counter as f')
        source = "from math import ceil as op\ndef control(s): return 'tap a' if f()==1 and op(1.9)==2 else 'tap b'"
        out = agent._compute(c,'TOOL: python\n'+source+'\ninstall(control)')
        self.assertIsInstance(out,agent._Install,out)
        self.assertEqual(agent.ctl_compile(out)[0](None),'tap a')

    def test_retained_defaults_keep_binding_time_and_function_scope(self):
        c = agent.CoachConvo()
        c.guide, c.snapshot = 'manual', (snapshot(),None,None,None)
        def run(code):
            return agent._compute(c, 'TOOL: python\n'+code).splitlines()[0]
        self.assertEqual(run("""X=10
def f(X=X, /, *, y=X+1): return X,y
X=99
def other(X=X): return X
print(f(),other())"""), '(10, 11) 99')
        self.assertEqual(run('print(f(),other())'), '(10, 11) 99')
        self.assertEqual(run('def f(): return X\nprint(other())'), '99')
        self.assertEqual(run('print(f())'), '10')
        run('def unrelated(): return X')
        self.assertNotIn('unrelated',c.helpers)

    def test_restart_is_not_an_opening_instruction(self):
        opening = agent.Opening()
        for text, expected in [('Press any key to begin. R to play again.', ['Space']),
                               ('Press Enter in the menu. R restarts.', ['Enter']),
                               ('Drag left to start. Tap R to reset.', []),
                               ('Moves begin immediately. R to retry.', [])]:
            opening._new_game(dict(controls=text))
            self.assertEqual([option.key for option in opening.candidates], expected)

    def test_static_frames_do_not_override_actor(self):
        game = agent.QwenAgent()
        game.notes = 'SCREEN: Title/Galactic Empire/System Cronza panels visible.'
        game.table = agent.ToolTable([])
        frame = Image.open(BytesIO(snapshot()))
        with patch.object(agent.MANAGER,'ready',return_value=True), patch.object(agent.MANAGER,'generate',return_value='tap a') as actor:
            for frozen in (5,63):
                game.frozen = frozen
                cmd,_ = game._actor_step(SimpleNamespace(frame=20),{},frame,1.,'',128,80,None)
                self.assertEqual((game.mode,cmd.tool),('act','press_key'))
            self.assertEqual(actor.call_count,2)
        with patch.object(agent.MANAGER,'ready',return_value=False):
            for t, plan in ((4., None), (1., 0.5)):
                game.plan_t = plan
                cmd,_ = game._actor_step(SimpleNamespace(frame=20),{},frame,t,'',128,80,None)
                self.assertEqual(cmd.tool,'skip')
            self.assertEqual(game.unstick_i,0)

    def test_actor_parse_failure_does_not_overwrite_coach_feedback(self):
        g = agent.QwenAgent()
        g.unsent = 'Unsent ACT: earlier command'
        image = Image.open(BytesIO(snapshot()))
        with patch.object(agent.MANAGER,'ready',return_value=True), patch.object(
                agent.MANAGER,'generate',return_value='The player is at the top of the screen.'):
            action,_ = g._actor_step(SimpleNamespace(frame=8),{},image,.4,'',128,80,None)
        self.assertEqual(action.tool,'skip')
        self.assertEqual(g.actor_misses,1)
        self.assertEqual(g.unsent,'Unsent ACT: earlier command')
        self.assertIn('Return commands only',g._act_prompt({},.6,'',None))

    def test_blob_list_preserves_detections(self):
        im = Image.new('RGB', (160, 100))
        im.paste((220, 40, 40), (40, 20, 60, 40))
        s = agent.CtlState(agent.ctl_view(im), None, {}, 0., 1, None)
        found = s.find((220,40,40))
        self.assertIs(s.blobs(found, box=(500,500,0,0))[0], found[0])
        self.assertEqual(s.blobs(found, min_n=found[0].n+1), [])
        self.assertEqual(s.blobs([], box=(0,0,999,999)), [])

    def test_blob_area_uses_the_full_plane(self):
        import numpy as np
        mask = np.zeros((158,232),bool)
        mask[80:85,30:34] = True
        mask[80,30] = False
        for k in (1,4):
            pixels = mask.repeat(k,0).repeat(k,1)
            s = agent.CtlState(np.zeros((*pixels.shape,3),np.int16),None,{},0,0,'')
            b, = s.blobs(pixels)
            self.assertEqual((b.w,b.h,b.n),(17,31,19*k*k))
            self.assertEqual(b.fill,19/20)
            self.assertEqual(b.area,19/mask.size)
            self.assertIn(f'n={b.n}px',repr(b))
            self.assertEqual(s.blobs(pixels,box=(0,0,999,999))[0].area,b.area)

    def test_blob_center_sample_and_click_agree_with_viewport(self):
        import numpy as np
        for w,h in ((232,158),(928,632),(1280,720)):
            comp = agent.Compiler(w+94,h+36,agent.ToolTable([]),None,(47,18,w+47,h+18))
            plane = np.zeros((h,w,3),np.int16)
            for x,y in ((0,0),(w-1,h-1),(w//3,h//4)):
                plane[y,x] = (255,0,0)
                s = agent.CtlState(plane,None,{},0,0,'')
                b, = s.blobs(s.img[:,:,0]>0)
                self.assertEqual(tuple(b),s.rc_to_xy(y,x))
                self.assertEqual(comp.pix(tuple(b)),(47+s.xy_to_rc(*b)[1],18+s.xy_to_rc(*b)[0]))
                if max(w,h)<=1000:
                    self.assertEqual(s.rgb(*b),(255,0,0))
                    self.assertEqual(comp.pix(tuple(b)),(47+x,18+y))
                plane[y,x] = 0

    def test_region_target_goes_directly_to_live_and_turns(self):
        frame = Image.new('RGB',(1600,1000))
        frame.putpixel((1234,809),(255,0,0))
        box = (336,190,1264,822)
        buf = BytesIO()
        frame.save(buf,'PNG')
        probe = """roi=s.region((750,720,999,999),image=s.raw)
b,=s.blobs(roi[:,:,0]>0,image=roi)
assert s.rgb(*b)==(255,0,0)
"""
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'manual',(buf.getvalue(),None,box,None)
        path = agent._compute(c,'TOOL: python\n'+probe+"play([('click',*b)])")
        game = agent.QwenAgent()
        game.fbox = game.box = box
        game._observe_controller(frame,1.,None,True)
        src = "def control(s):\n    "+probe.replace('\n','\n    ')+"return ('click',*b)"
        fn,err = agent.ctl_compile(src)
        self.assertFalse(err)
        ctl = agent.Controller(fn,src,0.)
        _,err = ctl.call(game.ctl_track.view,None,1.,game.ctl_track)
        self.assertFalse(err)
        self.assertEqual(ctl.ops[0]['xy'],path.steps[0][0]['xy'])
        comp = agent.Compiler(*frame.size,agent.ToolTable([]),None,box)
        self.assertEqual(comp.pix(ctl.ops[0]['xy']),(1234,809))

    def test_box_queries_share_screen_coordinates(self):
        import numpy as np
        im = Image.new('RGB',(1280,720))
        im.putpixel((0,0),(255,0,0))
        im.paste((255,0,0),(780,400,813,424))
        g = agent.QwenAgent()
        g._observe_controller(im,1.,None,True)
        cur = g.ctl_track.view
        s = agent.CtlState(cur,np.zeros_like(cur),{},1,0,'',g.ctl_track)
        box = (540,510,850,710)
        edge = s.blobs(s.raw[:,:,0]>0)[-1]
        self.assertEqual((edge.x0,edge.x1),(0,0))
        for image in (s.img,s.raw):
            start = s.rc_to_xy(0,0,image=image,box=box)
            self.assertLessEqual(max(abs(a-b) for a,b in zip(start,box)),4)
            self.assertEqual(s.xy_to_rc(*start,image=image,box=box),(0,0))
            mask = s.region(*box,image=image)[:,:,0]>100
            selected = s.box_mask(box,image=image)
            self.assertEqual(int(selected.sum()),mask.size)
            self.assertEqual(int((selected & (image[:,:,0]>100)).sum()),int(mask.sum()))
            item, = s.blobs(mask,box=box)
            whole, = s.blobs(image[:,:,0]>100,box=box)
            self.assertEqual(item.area,whole.area)
            self.assertEqual(item.area,item.n/(image.shape[0]*image.shape[1]))
            self.assertEqual((item.x,item.y),(whole.x,whole.y))
            self.assertEqual(s.rgb(item.x,item.y),(255,0,0))
        self.assertEqual(len(s.find((255,0,0),box=box)),1)
        self.assertEqual(len(s.moving(box=box)),1)
        buf = BytesIO()
        im.save(buf,'PNG')
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'manual',(buf.getvalue(),None,None,None)
        out = agent._compute(c,"""TOOL: python
box=(540,510,850,710)
mask=s.region(*box,image=s.raw)[:,:,0]>100
show(mask,box=box)
show(mask)
assert s.box_mask(box,image=s.raw).sum()==mask.size
b,=s.blobs(mask,box=box)
assert b.area == b.n / (s.raw.shape[0]*s.raw.shape[1])
print(s.rgb(b.x,b.y),len(s.find((255,0,0),box=box)))""")
        self.assertIn('(255, 0, 0) 1',out)
        self.assertEqual(len(c.crops),2)

    def test_static_and_previous_rgb_follow_the_same_frame_in_worker_and_control(self):
        game = agent.QwenAgent()
        game.fbox = (40,30,440,330)
        old = Image.new('RGB',(480,360),(20,0,0))
        now = old.copy()
        now.paste((190,0,0),(40,30,120,90))
        for t,im in ((1.,old),(7.,now),(8.,now)):
            game._observe_controller(im,t,None,t!=7)
            tr = game.ctl_track
            s = agent.CtlState(tr.view,tr.prev,{},t,1,'',tr)
            buf = BytesIO()
            im.save(buf,'PNG')
            c = game.convo
            c.snapshot = buf.getvalue(),None,game.fbox,None
            c.sense = agent._TrialView(tr,t,game.ctl_samples)
            self.assertEqual(s.static.shape,s.img.shape[:2])
            self.assertFalse(s.static.flags.writeable)
            self.assertFalse(s.static[0,0])
            if t==7:
                self.assertTrue(s.static[-1,-1])
                self.assertEqual(s.prev_raw.shape,(300,400,3))
                self.assertFalse(s.prev_raw.flags.writeable)
                self.assertEqual(int(s.prev_raw[0,0,0]),20)
                code = 'assert s.static[-1,-1] and not s.static[0,0] and s.prev_raw.shape==(300,400,3) and int(s.prev_raw[0,0,0])==20 and int(s.raw[0,0,0])==190'
            else:
                self.assertIsNone(s.prev_raw)
                self.assertFalse(s.static.any())
                code = 'assert s.prev_raw is None and not s.static.any()'
            out = agent._compute(c,'TOOL: python\n'+code+'\nprint("passed")')
            self.assertTrue(out.startswith('passed'),out)

    def test_mask_preview_uses_selected_frame(self):
        buf = BytesIO()
        Image.new('RGB',(128,80),'red').save(buf,'PNG')
        c = agent.CoachConvo()
        c.guide,c.snapshot,c.snapshot_dt = 'manual',(buf.getvalue(),snapshot(),None,None),.2
        out = agent._compute(c,"""TOOL: python
box=(0,0,360,360)
mask=s.region(*box,image=s.prev)[:,:,0]==0
show(mask,'before',box=box,image=s.prev)
show(mask,'after',box=box,image=s.img)
show(image=s.img)""")
        self.assertEqual(len(c.crops),3,out)
        a,b,d = [im for _,im in c.crops]
        self.assertEqual(a.getpixel((0,0)),(255,0,255))
        self.assertEqual(a.getpixel((a.width-1,0)),(0,0,0))
        self.assertEqual(b.getpixel((b.width-1,0)),d.getpixel((0,0)))
        self.assertEqual(d.getpixel((0,0)),(255,0,0))

    def test_screen_strip_samples_share_the_action_projection(self):
        c=agent.CoachConvo()
        c.snapshot=snapshot(),None,(9,6,106,70),None
        out=agent._compute(c,"""TOOL: python
for im in (s.img,s.raw):
    strip=s.region(840,200,860,680,image=im)
    p=s.rc_to_xy(0,0,image=strip)
    assert s.rc_to_xy(-10,-10,image=strip)==p
    assert s.rc_to_xy(999,999,image=strip)==s.rc_to_xy(*[k-1 for k in strip.shape[:2]],image=strip)
    parts=s.blobs(strip[:,:,0]==0,image=strip)
    assert abs(parts[0].x-850)<12 and abs(parts[0].y-440)<12
    assert s.xy_to_rc(np.int16(999),np.int16(999),im)==tuple(i-1 for i in im.shape[:2])
play([parts[0]])""")
        self.assertIsInstance(out,agent._GridPlan,out)

    def test_live_observation_reports_actual_array_shape(self):
        game = agent.QwenAgent()
        im = Image.open(BytesIO(snapshot()))
        for box in (None, (7, 11, 51, 76)):
            game.fbox = box
            game._observe_controller(im, 1., None, True)
            brief = game._ctl_brief(1.)
            self.assertIn('s.img.shape=' + str(game.ctl_track.view.shape), brief)
            self.assertIn('s.blobs(mask)', brief)
            self.assertIn('s.region(x0,y0,x1,y1)', brief)
            self.assertIn('center x,y', brief)
            state = agent.CtlState(game.ctl_track.view, None, {}, 0, 0, '', game.ctl_track)
            self.assertEqual(state.region(999, 999, 0, 0).shape, state.img.shape)
            self.assertEqual(state.region(999, 999, 999, 999).shape, (1, 1, 3))
            self.assertFalse(state.region(330, 380, 420, 520).flags.writeable)
            for x,y in ((1,2),(138,384),(833,977)):
                r,c = state.xy_to_rc(x,y)
                self.assertTrue((state.region(x,y,x,y)[0,0] == state.img[r,c]).all())

    def test_description_does_not_disable_actions(self):
        game = agent.QwenAgent()
        obs = SimpleNamespace(info=dict(description='Build towers to repel waves of enemies.'), image=snapshot(), elapsed_s=.2, frame=4, last_action={})
        with patch.object(agent.MANAGER,'ready',return_value=True), patch.object(agent.MANAGER,'generate',return_value='click 400 500'), patch.object(agent.BACKGROUND_COACH,'available',return_value=False):
            game._step(obs, [])
        game.convo.guide = 'live'
        game._read_advice('ACT: click 1 2', 1.)
        self.assertEqual(game.turn_ops[0]['xy'], (1,2))

    def test_opening_navigation_settles_before_planning(self):
        game = agent.QwenAgent()
        info = dict(controls='Swipe left to start. Swipe left to skip (no credit).')
        obs = SimpleNamespace(info=info, image=snapshot(), elapsed_s=.2, frame=4, last_action={})
        grid = ((0., .5, 1.),) * 2
        reply = Future()
        with patch.object(agent.MANAGER, 'ready', return_value=True), \
             patch.object(agent.MANAGER, 'generate') as actor, \
             patch.object(agent.BACKGROUND_COACH, 'available', return_value=True), \
             patch.object(agent.BACKGROUND_COACH, 'start', side_effect=[reply,Future()]) as coach, \
             patch.object(agent, '_board', side_effect=[(None,None),(None,None),(grid,None)]):
            for f in (4,8,12,16):
                obs.frame,obs.elapsed_s = f,f/20
                self.assertEqual(game._step(obs,[])[0].tool,'skip')
            coach.assert_called_once()
            reply.set_result('ACT: drag 700 500 200 500')
            obs.frame,obs.elapsed_s = 20,1.
            action, _ = game._step(obs, [])
            self.assertEqual(action.tool, 'sequence')
            self.assertTrue(game.turn_hold)
            for f in range(24,53,4):
                obs.frame, obs.elapsed_s = f, f / 20
                obs.last_action = dict(tool='sequence' if f == 24 else 'skip', frame=f, ok=True)
                obs.program_left_s = max(0, (36-f)/20)
                self.assertEqual(game._step(obs, [])[0].tool, 'skip')
                if f<52:
                    coach.assert_called_once()
            self.assertEqual(coach.call_count,2)
            self.assertTrue(game.convo.board_actions)
            im = BytesIO()
            Image.new("RGB", (128, 80), (16, 16, 16)).save(im, "JPEG")
            obs.image = im.getvalue()
            obs.frame, obs.elapsed_s = 56, 2.8
            self.assertEqual(game._step(obs, [])[0].tool, 'skip')
            self.assertEqual(game.turn_still, 0)
            actor.assert_not_called()

    def test_opening_animation_does_not_delegate_while_coach_is_answering(self):
        game = agent.QwenAgent()
        first = snapshot()
        changed = BytesIO()
        Image.new('RGB',(128,80),(16,16,16)).save(changed,'JPEG')
        obs = SimpleNamespace(info={},image=first,frame=4,elapsed_s=.2,last_action={})
        with patch.object(agent.BACKGROUND_COACH,'available',return_value=True), \
             patch.object(agent.BACKGROUND_COACH,'start',return_value=Future()) as coach, \
             patch.object(game,'_actor_step',return_value=(agent.Action('skip'),0.)) as actor:
            for f in (4,8,12,16,20):
                obs.frame, obs.elapsed_s = f, f/20
                if f==20:
                    obs.image = changed.getvalue()
                game._step(obs,[])
            coach.assert_called_once()
            self.assertEqual(game.turn_still,0)
            actor.assert_not_called()
            game.pending_plan[0].set_result('PLAN: try the next input')
            obs.frame,obs.elapsed_s = 24,1.2
            game._step(obs,[])
            actor.assert_called_once()
            self.assertEqual(game.play.plan,'try the next input')

    def test_idle_turns_do_not_delegate_to_actor(self):
        game = agent.QwenAgent()
        game.turn_hold, game.turn_t, game.turn_until = True, 1., 2.
        for t in (3., 92., 550.):
            action,_ = game._turn_step(SimpleNamespace(), None, t, {}, 0., False, 100, 100, None)
            self.assertEqual(action.tool, 'skip')
            self.assertTrue(game.turn_hold)
        game._turn_advice({'PLAN':'try an input'})
        self.assertFalse(game.turn_hold)

    def test_manual_budget_skips_only_empty_futures(self):
        game = agent.QwenAgent()
        game.turn_hold = True
        game.convo.guide = 'manual'
        with patch.object(agent.BACKGROUND_COACH, 'available', return_value=True), \
             patch.object(agent.BACKGROUND_COACH, 'start') as start, patch.object(game, '_plan_request') as request:
            game._request_coach({'remaining_s': 7.0}, 173., False)
            request.assert_not_called()
            game._request_coach({'remaining_s': 12.2}, 167.8, False)
            start.assert_called_once()

    def test_live_plan_without_screen_needs_no_rewrite(self):
        game = agent.QwenAgent()
        game.convo.guide = 'live'
        game.last_elapsed = 12.
        game._install_controller("def control(s): return 'tap a'")
        backend = agent.FlashNextBackend('', 'test')
        plan = 'Compare the effect of each key'
        text = 'CODE: none\nPLAN: ' + plan
        reply = dict(message=dict(content=text), finish_reason='stop')
        with patch.object(backend, '_post_full', return_value=(reply, {})) as post:
            out = backend._converse(game.convo, 'test', [], 'probe', 'SCREEN:', 1000)
            post.assert_called_once()
        self.assertEqual(out, text)
        game._read_advice(out, 12.)
        self.assertIsNone(game.ctl)
        self.assertEqual(game.play.plan, plan)
        game._read_advice("CODE: keep\n```python\ndef control(s): return 'tap b'\n```", 13.)
        self.assertIn('tap b', game.ctl.src)

    def test_actor_receives_plan_steps_and_their_expected_outcome(self):
        game = agent.QwenAgent()
        game.convo.guide = 'live'
        game.last_elapsed = 21.
        header = 'Waiting for input. ' * 8
        steps = ['1. Tap a once.', '2. Compare the new position.' + ' Look for motion.' * 20,
                 '3. Stop if the object stays still.']
        plan = ' '.join([header.strip(), *steps])
        body = 'PLAN: ' + header + '\n\n' + '\n'.join(steps)
        for text in [body, 'CODE: none\n' + body, 'PLAN: ' + plan]:
            game._read_advice('' + text + '\nACT: none', 21.)
            self.assertEqual(game.play.plan, plan)
            self.assertEqual(game.notes, 'PLAN: ' + plan)
            self.assertIn(game.notes, game._act_prompt({}, 21., None, None))
        learned = 'b' * 450 + ' observed effect'
        game._read_advice('SCREEN: Now\nLEARNED: ' + learned + '\n' + body, 22.)
        self.assertEqual(game.play.plan, plan)
        self.assertIn('LEARNED: ' + learned + '\nPLAN: ' + plan, game._act_prompt({},22.,None,None))
        self.assertEqual(agent.advice_fields("PLAN: steer\n```python\ndef control(s): pass\n```")['PLAN'], 'steer')
        self.assertEqual(agent.advice_fields("PLAN: steer\nKEY: Space\nCareful: check motion")['PLAN'],
                         'steer KEY: Space Careful: check motion')

    def test_replacement_waits_for_committed_inputs_only(self):
        for cmd, wait in [('clicks 300 400 5', True), ('tap a; tap b', True),
                          ('drag 100 100 700 700', True), ('hold a 820', False),
                          ('hold w+Mouse 300 100', False)]:
            with self.subTest(cmd=cmd):
                game = agent.QwenAgent()
                game.table = agent.ToolTable([])
                game.convo.guide = 'live'
                game.mode = 'ctl'
                game.last_elapsed = game.plan_t = 1.
                game._install_controller("def control(s): return 'tap a'")
                action = game._send(agent.parse_program(cmd), 1000, 1000, 1., None)
                program = [dict(step, start_frame=24+i, end_frame=25+i)
                           for i, step in enumerate(action.params['steps'])]
                obs = SimpleNamespace(frame=24, image=b'frame', program=program)
                game._receive_input(obs, dict(ok=True, tool='sequence', frame=24), 1.2, 0, 0)
                game.coach_reply_can_act = True
                game.pending_plan = Future(), game.game_epoch, None, False
                game.pending_plan[0].set_result(agent._Install("def control(s): return 'tap b'"))
                game._consume_plan(1.2)
                self.assertEqual(game.pending_plan is not None, wait)
                obs.frame, obs.program = 44, []
                game.last_elapsed = 2.2
                game._receive_input(obs, dict(ok=True, tool='skip', frame=44), 2.2, 0, 0)
                game._consume_plan(2.2)
                self.assertIn('tap b', game.ctl.src)
                self.assertIsNone(game.pending_plan)

    def receipt(self, game, ok=True, **extra):
        game.next_entry = dict(owner=game.ctl.owner, tool='click', t=1., commit=0.)
        game.log.append(game.next_entry)
        game._receive_input(SimpleNamespace(frame=24), dict(tool='click', frame=24, ok=ok, **extra), 1.2, 0, 0)

    def test_program_budget_is_independent_of_guide(self):
        game = agent.QwenAgent()
        backend = agent.FlashNextBackend('', 'test')
        sent = []

        def call(guide, limit):
            c = game.convo
            c.guide = guide
            c.snapshot = (snapshot(), None, None, None)
            c.deadline = time.monotonic() + 165
            replies = iter([
                dict(content='', tool_calls=[dict(type='function', function=dict(
                    name='python', arguments='{"code":"print(s.img.shape)"}'))]),
                dict(content='SCREEN: ok\nCODE: none')])

            def post(request, timeout):
                sent.append(request['max_tokens'])
                if guide == 'live':
                    self.assertGreater(timeout, 150)
                return dict(message=next(replies), finish_reason='stop'), dict(prompt_tokens=500, completion_tokens=80)

            backend._post_full = post
            backend._converse(c, 'test', [], 'probe', 'SCREEN:', 1000)
            self.assertEqual(sent[-2:], limit)

        game.convo.trial = True
        call('live', [12288, 12208])
        game.convo.trial = False
        game.last_elapsed = 1.
        game._install_controller('invalid syntax')
        call('live', [12288, 12208])
        game._install_controller("def control(s): return 'tap a'")
        call('live', [6144, 6064])
        game._ctl_advice('CODE: none')
        call('live', [6144, 6064])
        call('manual', [6144, 6064])
        call('board', [6144, 6064])
        game.reset_game()
        for guide in ('manual','board','live'):
            call(guide, [12288, 12208])

    def test_complete_decisions_without_screen_do_not_force_a_rewrite(self):
        for guide, reply in [('live','CODE: rollback v1'),('live','CODE: keep'),
                             ('live','PLAN: Check the timer'),('manual','ACT: tap a'),
                             ('board','ACT: click 10 20')]:
            backend = agent.FlashNextBackend('', 'test')
            c = agent.QwenAgent().convo
            c.guide = guide
            with patch.object(backend, '_post_full', return_value=(
                    dict(message=dict(content=reply), finish_reason='stop'),{})) as post:
                actual = backend._converse(c, 'test', [], 'probe', 'SCREEN:', 1000)
            self.assertEqual(actual,reply)
            self.assertEqual(post.call_count,1)
            if guide in ('manual','board'):
                g = agent.QwenAgent()
                g.convo.guide = guide
                g.turn_hold = True
                g._read_advice(actual,1.)
                self.assertTrue(g.turn_ops)
                self.assertFalse(g.convo.tool_error)

    def test_controller_ledger_tracks_activity_and_backoff(self):
        game = agent.QwenAgent()
        game.last_elapsed = 10.0
        done_src = "def control(s):\n    s.find((255,0,0))\n    if s.t > 20: return 'DONE ok'\n    return 'tap a'"
        self.assertTrue(game._install_controller(done_src))
        self.assertEqual(game.ctl.review_gap(), 16.0)
        import numpy as np
        img = np.zeros((40, 40, 3), np.int16)
        img[10:15, 10:15] = (255, 0, 0)
        game.ctl.call(img, None, 12.0)
        game.ctl.call(np.zeros((40, 40, 3), np.int16), None, 22.0)
        game.ctl.first_input = dict(ack='accepted', cmd='tap a', tool='press_key', change=0.05)
        game._ctl_stop('frozen screen',22.)
        game.last_elapsed = 24.
        game._ctl_advice('CODE: keep')
        self.assertEqual(game.ctl.keeps, 1)
        self.assertEqual(game.ctl.review_gap(), 28.0)
        game._ctl_advice('CODE: keep')
        self.assertEqual(game.ctl.review_gap(), 28.0)
        game._ctl_advice('CODE: keep')
        self.assertEqual(game.ctl.review_gap(), 28.0)
        game.last_elapsed = 40.0
        status = game.ctl.status(40.0)
        self.assertIn('ran 28s', status)
        self.assertIn('longest uninterrupted run 16s', status)
        self.assertNotIn('resets', status)
        self.assertIn('raw candidates before filtering on 1/2 queried frames', status)
        game._install_controller("def control(s): return 'tap b'")
        self.assertEqual(game.ctl.review_gap(), agent.CTL_PLAN_EVERY_S)
        game._ctl_advice('CODE: keep')
        self.assertAlmostEqual(game.ctl.review_gap(), 10.8, places=2)
        game._ctl_advice('CODE: keep')
        self.assertAlmostEqual(game.ctl.review_gap(), 19.44, places=2)
        game._ctl_advice('CODE: keep')
        self.assertEqual(game.ctl.review_gap(), 28.0)
        brief = game._ctl_brief(41.0)
        self.assertIn('Saved runs', brief)
        self.assertIn('ran 28s, longest uninterrupted run 16s, raw candidates before filtering on 1/2 queried frames', brief)

    def test_delayed_score_belongs_to_stopped_run(self):
        from threading import Event
        g = agent.QwenAgent()
        g.frames.append((1.,snapshot()))
        g.last_elapsed = 1.
        g._install_controller("def control(s): return 'tap a'")
        old = g.ctl
        old.first_input = dict(ack='accepted',cmd='tap a')
        g.score_box = (0,0,999,999)
        release = Event()
        answers = iter(['?', '10', '20', '3'])
        def read(*args, **kw):
            answer = next(answers)
            if answer=='10':
                release.wait(5)
            return answer
        with patch.object(agent.MANAGER,'ready',return_value=True), patch.object(agent.MANAGER,'look',side_effect=read):
            g._sample_score()
            g._score_future.result(5)
            g._sample_score()
            try:
                g._ctl_stop('scene change',2.)
                g._remember_controller()
                g.last_elapsed = 3.
                g._install_controller("def control(s): return 'tap b'")
            finally:
                release.set()
            g._score_future.result(5)
        self.assertEqual(old.scores,[10.,20.])
        self.assertEqual(g.ctl.scores,[3.])
        self.assertIn('OCR score 10->20 (peak 20)',g._ctl_brief(4.))

    def test_explicit_rollback_only_recovers_accepted_code(self):
        game = agent.QwenAgent()
        old = "def control(s): return 'tap a'"
        new = "def control(s): return 'tap b'"
        game.last_elapsed = 1.
        game._install_controller(old)
        self.receipt(game, False)
        game._install_controller(new)
        self.assertIsNone(game.previous_controller)
        self.receipt(game)
        game.ctl.mem['last_position'] = 30
        game._install_controller(old)
        game._install_controller("invalid syntax")
        game.last_elapsed = 5.
        game._ctl_advice('CODE: rollback')
        self.assertEqual((game.ctl.src, game.ctl.t0, game.ctl.mem), (new, 5., {}))
        game.reset_game()
        self.assertIsNone(game.previous_controller)

    def test_rollback_after_actor_handoff_and_log_eviction(self):
        game = agent.QwenAgent()
        game.last_elapsed = 1.
        for key in 'ab':
            game._install_controller(f"def control(s): return 'tap {key}'")
            self.receipt(game)
        latest = game.ctl.src
        game._ctl_stop('scene change', 2.)
        game._ctl_stop('the coach said none', 8.)
        self.assertEqual(game.ctl.stop_t, 2.)
        game.log.extend([dict(source='Actor')] * game.log.maxlen)
        game._ctl_advice('CODE: none')
        game._ctl_advice('CODE: rollback')
        self.assertEqual(game.ctl.src, latest)
        self.receipt(game)
        self.receipt(game, False, dropped=[1])
        game._ctl_advice('CODE: none')
        self.assertIsNone(game.previous_controller)

    def test_review_on_the_stopping_tick_sees_the_stop(self):
        for command,still,expected in [('tap a',29,'paused (frozen screen)'),
                                       ('DONE tested',0,'paused (it returned DONE tested)'),
                                       ('tap a',0,'running for')]:
            game = agent.QwenAgent()
            game.full = True
            game.convo.guide = 'live'
            game.plan_t = game.last_elapsed = 1.
            image = snapshot()
            game._observe_frame(SimpleNamespace(image=image,frame=156),{},7.8,{},False)
            game._install_controller(f"def control(s): return {command!r}")
            game.ctl.n,game.ctl.still = 30,still
            game.ctl_cur = agent.ctl_view(Image.open(BytesIO(image)),game.fbox)
            obs = SimpleNamespace(frame=160,elapsed_s=8.,image=image,info={},held={},last_action={})
            with patch.object(agent.BACKGROUND_COACH,'available',return_value=True), patch.object(
                    agent.BACKGROUND_COACH,'start',return_value=Future()) as start:
                game._step(obs,[])
                start.assert_called_once()
                self.assertIn(expected,start.call_args.args[0][2])
                self.assertIsNone(game.ctl_handoff)

    def test_controller_result_precedes_inflight_review(self):
        for reply in (agent._Install("def control(s): return 'tap b'"),
                      'PLAN: stale\nACT: tap w\nCODE: none'):
            game = agent.QwenAgent()
            game.last_elapsed = 43.6
            game._install_controller("def control(s): return 'DONE measured'")
            original = game.ctl
            frame = Image.new('RGB',(128,80))
            game.prev_small = agent._small(frame)
            game.frames.append((49.6,snapshot()))
            pending, followup = Future(), Future()
            with patch.object(agent.BACKGROUND_COACH,'available',return_value=True), patch.object(
                    agent.BACKGROUND_COACH,'start',side_effect=[pending,followup]) as start:
                game._request_coach({},49.6,'',frame)
                game.convo.scratch, game.convo.helpers = '{"old":1}', {'old':'def old(): pass'}
                self.assertIsNone(game._ctl_step(frame,67.8,0.,'',128,80,None))
                game._request_coach({},67.8,'',frame)
                start.assert_called_once()
                pending.set_result(reply)
                game._consume_plan(85.2,running=True)
                self.assertIsNone(game.pending_plan)
                self.assertIs(game.ctl,original)
                self.assertFalse(original.on)
                self.assertFalse(game.turn_ops or game.play.plan or game.convo.helpers)
                self.assertEqual(game.convo.scratch,'{}')
                game.frames.append((85.2,snapshot()))
                game._request_coach({},85.2,'',frame)
                _, images, prompt, *_ = start.call_args.args[0]
                self.assertIn('DONE measured',prompt)
                self.assertIn('67.8',prompt)
                self.assertEqual(len(images),2)
                self.assertIsNone(game.ctl_handoff)
                followup.set_result(agent._Install("def control(s): return 'tap c'"))
                game._consume_plan(86.)
                self.assertIn('tap c',game.ctl.src)

    def test_requested_review_supersedes_timer_without_starving_replies(self):
        game = agent.QwenAgent()
        game.last_elapsed = 1.
        game._install_controller("def control(s): return 'tap a'")
        image = snapshot()
        frame = Image.open(BytesIO(image))
        game._observe_frame(SimpleNamespace(image=image,frame=20),{},1.,{},False)
        first, second = Future(), Future()
        with patch.object(agent.BACKGROUND_COACH,'available',return_value=True), patch.object(
                agent.BACKGROUND_COACH,'start',side_effect=[first,second]) as start:
            game._request_coach({},1.,'',frame)
            game.ctl.report = 'first finding'
            first.set_result(agent._Install("def control(s): return 'tap b'"))
            game._consume_plan(2.)
            self.assertIn('tap a',game.ctl.src)
            game._request_coach({},2.,'',frame)
            self.assertIn('first finding',start.call_args.args[0][2])
            game.ctl.report = 'second finding'
            second.set_result(agent._Install("def control(s): return 'tap c'"))
            game._consume_plan(3.)
            self.assertIn('tap c',game.ctl.src)
            self.assertIn('second finding',game._ctl_brief(3.))

    def test_review_in_flight_does_not_expire_active_controller(self):
        game = agent.QwenAgent()
        game.last_elapsed = 1.
        game._install_controller("def control(s): return 'tap a'")
        game.pending_plan = Future(), game.game_epoch, None, False
        frame = Image.new('RGB', (128,80))
        with patch.object(game, '_send', return_value='sent') as send:
            self.assertEqual(game._ctl_step(frame,76.2,0.,'',128,80,None), ('sent',0.))
            send.assert_called_once()
        self.assertTrue(game.ctl.on)
        self.assertIsNone(game._ctl_step(frame,76.4,1.,'',128,80,None))
        self.assertEqual(game.ctl.stopped,'scene change')

    def test_controller_can_wait_between_inputs_without_losing_state(self):
        game = agent.QwenAgent()
        game.last_elapsed = 0.
        game._install_controller("def control(s): return 'tap a' if s.t >= 6 else ''")
        frame = Image.new('RGB',(128,80))
        with patch.object(game, '_send',return_value='sent') as send:
            game._ctl_step(frame,5.2,0.,'',128,80,None)
            send.assert_not_called()
            self.assertTrue(game.ctl.on)
            self.assertEqual(game._ctl_step(frame,6.2,0.,'',128,80,None),('sent',0.))
            send.assert_called_once()
        for i in range(agent.CTL_STILL + 2):
            if not game.ctl.on: break
            game._ctl_step(frame,6.4+i*.2,0.,'',128,80,None)
        self.assertEqual(game.ctl.stopped,'frozen screen')
        c = game.ctl
        c.mem['trial'] = 7
        game._read_advice('CODE: keep',9.)
        self.assertIs(c,game.ctl)
        self.assertTrue(c.on)
        self.assertEqual((c.still,c.stopped,c.mem['trial']),(0,'',7))
        self.assertIn('CODE: keep continues',c.status(9.))
        game._read_advice('CODE: none',10.)
        self.assertIsNone(game.ctl)

    def test_probe_report_returns_to_current_coach(self):
        c = agent.CoachConvo()
        c.guide, c.snapshot = 'live', (snapshot(),None,None,None)
        reply = agent._compute(c, "TOOL: python\ns.request_handoff('compare again')")
        self.assertIn('Probe report',reply)
        self.assertIn('compare again',reply)
        self.assertNotIn('compare again',agent._compute(c,'TOOL: python\nprint(s.dt)'))

    def test_expired_advice_never_blocks_active_input_or_loses_a_report(self):
        for reply in ('ACT: click 132 155',agent._Install("def control(s): return 'tap z'"),agent._INCOMPLETE,''):
            g = agent.QwenAgent()
            g.last_elapsed = 1.
            g._install_controller("def control(s): return 'tap a'")
            g.plan_t = 20.
            g.coach_reply_can_act = True
            g.convo.lifetime = 10.
            f = Future()
            f.set_result(reply)
            g.pending_plan = f,g.game_epoch,('{}',{}),'measured'
            self.assertIsNone(g._consume_plan(22. if reply==agent._INCOMPLETE else 32.,True))
            self.assertIsNone(g.pending_plan)
            self.assertEqual(g.ctl.report,'measured')
            self.assertIn('tap a',g.ctl.src)
            self.assertIsNone(g.turn_ops)

    def test_requested_review_keeps_acting_and_rearms(self):
        game = agent.QwenAgent()
        game.last_elapsed = 1.
        game._install_controller("def control(s):\n    if s.n != 2: s.request_handoff('check')\n    return 'tap a'")
        c = game.ctl
        for i in range(4):
            self.assertEqual(c.call(None, None, i+1.), ('tap a',''))
            self.assertEqual(bool(c.report), i in (0,3))
            if c.report:
                self.assertIn('check',c.status(i+1.))
            c.report = ''
        self.assertTrue(c.on)

    def test_reports_waiting_on_one_review_are_delivered_together(self):
        game = agent.QwenAgent()
        game.last_elapsed = 1.
        game._install_controller("def control(s):\n    s.request_handoff('first' if s.n<2 else 'second')\n    return 'tap a'")
        c = game.ctl
        for i in range(3):
            self.assertEqual(c.call(None,None,i+1.), ('tap a',''))
        self.assertEqual(c.report.splitlines(),['1.0s: first','3.0s: second'])

    def test_named_rollback_reuses_source_not_old_state(self):
        game = agent.QwenAgent()
        self.assertFalse(game.programs)
        for i,k in enumerate('abc',1):
            game.last_elapsed = float(i)
            game._install_controller(f"def control(s): return 'tap {k}'")
            game.ctl.mem['old'] = True
            self.receipt(game)
        self.assertEqual(list(game.programs.values())[0][:3], (1,1.,2.))
        self.assertIn("Program memory (self-reported): {'old': True}",game.ctl.status(3.))
        game.ctl.mem['log'] = 'test observation'
        self.assertEqual(game.ctl._signal(),'test observation')
        game.frames.append((3.,snapshot()))
        guide = agent._tool_guide('live')
        for hint in ('request_handoff','DONE reason','rollback vN'):
            self.assertIn(hint,guide)
        brief = game._ctl_brief(3.)
        for hint in ('CONTROLLER: v3','rollback vN','v1 1.0-2.0s','first accepted: click'):
            self.assertIn(hint,brief)
        game.ctl.report = 'test not finished'
        game._read_advice('CODE: rollback v1',3.)
        self.assertIn('test not finished',game._ctl_brief(3.))
        self.assertEqual((game.ctl.version,game.ctl.mem,game.ctl.t0),(1,{},3.))
        self.assertIn('tap a',game.ctl.src)
        self.receipt(game)
        game._ctl_advice('CODE: rollback v77')
        self.assertIn('Unavailable',game.unsent)
        current = game.ctl
        game._read_advice('CODE: rollback vN',4.)
        self.assertIs(game.ctl,current)
        self.assertIn('Unparsed CODE',game.unsent)
        game._ctl_advice('CODE: rollback')
        self.assertIn('tap c',game.ctl.src)
        game._ctl_advice('CODE: none')
        game._ctl_advice('CODE: rollback v3')
        self.assertEqual(game.ctl.version, 3)
        game._read_advice('CODE: rollback to v2',5.)
        self.assertEqual(game.ctl.version,2)
        game.reset_game()
        self.assertFalse(game.programs)

    def test_controller_carries_reassigned_memory_between_ticks(self):
        source = "def control(s):\n    s.mem = {'i': s.mem.get('i', 0) + 1}\n    return 'tap a' if s.mem['i'] == 1 else 'tap b'"
        fn, error = agent.ctl_compile(source)
        self.assertFalse(error)
        view = agent.ctl_view(Image.new('RGB', (128, 80)))
        controller = agent.Controller(fn, source, 0)
        self.assertEqual(controller.call(view, None, 0), ('tap a', ''))
        self.assertEqual(controller.call(view, view, .2), ('tap b', ''))
        self.assertEqual(agent.Controller(fn, source, 0).call(view, None, 0), ('tap a', ''))

    def test_native_trial_uses_the_instrumented_entry(self):
        trace = deque(maxlen=agent.CTL_TRACE)
        original = agent.ctl_trial

        def record(fn, source, frames, tracker):
            trace.append(source)
            return original(fn, source, frames, tracker)

        with patch.object(agent, 'ctl_trial', record):
            c = agent.QwenAgent().convo
            c.guide = 'live'
            c.snapshot = (snapshot(), None, None, None)
            result = agent._compute(c, "TOOL: python\ndef control(s):\n    return 'tap a'\ninstall(control)")
        self.assertIsInstance(result, agent._Install)
        self.assertEqual(list(trace), [str(result)])

    def test_native_trial_keeps_evidence_across_samples(self):
        game = agent.QwenAgent()
        im = Image.open(BytesIO(snapshot())).convert('RGB')
        for i in range(3):
            game._observe_controller(im,i*.2,None,i==0)
        game._flush_controller()
        c = game.convo
        c.guide,c.snapshot = 'live',(snapshot(),None,None,None)
        tr = game.ctl_track
        c.sense = agent._TrialView(tr,tr.t,game.ctl_samples)
        self.assertEqual(len(c.sense.samples),3)
        proposal = agent._compute(c,"""TOOL: python
def control(s):
    s.mem['n'] = s.mem.get('n',0)+1
    if s.mem['n']==2: return s.mem['seq']
    return 'tap a'
install(control)""")
        self.assertIsInstance(proposal,agent._Install)
        with patch.object(agent,'ctl_trial',side_effect=AssertionError('duplicate trial')):
            game._read_advice(proposal,1.)
        self.assertIn('KeyError',game.ctl_note)
        self.assertEqual(game.ctl.mem,{})
        game._observe_controller(im,1.,None,True)
        game._flush_controller()
        self.assertEqual(len(game.ctl_samples),1)

    def test_shared_image_observation(self):
        for mode in ('manual', 'board', 'live'):
            if mode != 'live':
                self.assertIn('s.raw', agent._tool_guide(mode))
            self.assertNotIn('no s)', agent._tool_guide(mode))
            c = agent.CoachConvo()
            c.guide, c.repeat_allowed = mode, mode != 'live'
            c.snapshot = (snapshot(), snapshot(), (8, 6, 108, 56), None)
            c.snapshot_dt = .4
            result = agent._compute(c, '''TOOL: python
from collections import namedtuple
from PIL import Image
import random
random.seed(1)
assert not s.raw.flags.writeable and s.raw.shape == (50, 100, 3)
assert s.dt == .4 and np.array_equal(s.prev, s.img)
assert s.xy_to_rc(999,999) == (49,99)
assert s.rc_to_xy(49,99) == (999,999)
assert Image.fromarray(s.raw).size == (100,50)
assert cv2.cvtColor(s.raw,cv2.COLOR_RGB2GRAY).shape == (50,100)
assert np.array_equal(cv2.cvtColor(s.img,cv2.COLOR_RGB2GRAY),cv2.cvtColor(s.img.astype(np.uint8),cv2.COLOR_RGB2GRAY))
assert Image.fromarray(s.prev).mode=='RGB' and (s.img-1).min()==-1
print('verified')''')
            self.assertTrue(result.startswith('verified'), result)

    def test_program_observation_clock(self):
        game = agent.QwenAgent()
        old = snapshot()
        buf = BytesIO()
        Image.new('RGB',(128,80),'red').save(buf,'PNG')
        now = buf.getvalue()
        game.turn_reference = (old,None)
        game.plan_grid = ([0,.5,1],[0,.5,1])
        grid_board = game.convo.reader.read(Image.open(BytesIO(now)),game.plan_grid)
        self.assertTrue(grid_board)
        for board in (None,grid_board):
            plan = SimpleNamespace(previous=old,sample_time=81.,start=board,started=80.,sent=2,entry={'cmd':'tap w'})
            game.convo.guide = 'board' if board else 'manual'
            game.convo.repeat_allowed = True
            c = game._repeat_observation(plan,now,81.5)
            out = agent._compute(c, """TOOL: python
assert s.elapsed==81.5 and s.dt==.5
assert s.t==1.5 and s.n==2 and s.last=='tap w'
assert 0<=s.budget()<=1
assert s.prev[0,0,0]==0 and s.img[0,0,0]==255
print('verified')""", board or [])
            self.assertIn('verified',out)
            follow = game._repeat_observation(plan,old,82.25)
            self.assertEqual((follow.snapshot[1],follow.snapshot_dt),(now,.75))
        v = agent.ctl_view(Image.open(BytesIO(old)))
        ctl = agent.Controller(lambda s: s.mem.update(clock=(s.elapsed,s.t,s.dt)) or 'tap w','',80.)
        ctl.call(v,None,81.)
        ctl.call(v,v,81.5)
        self.assertEqual(ctl.mem['clock'],(81.5,1.5,.5))

    def test_search_can_return_before_compute_limit(self):
        src = """def control(s):
    t = s.elapsed
    while s.budget() > .9:
        pass
    return 'tap w' if t == s.elapsed else ''"""
        fn,err = agent.ctl_compile(src)
        self.assertFalse(err)
        v = agent.ctl_view(Image.open(BytesIO(snapshot())))
        self.assertEqual(agent.Controller(fn,src,10.).call(v,None,12.),('tap w',''))

    def test_install_reuses_only_referenced_probe_helpers(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'live',(snapshot(),None,None,None)
        agent._compute(c,"""TOOL: python
import math
LIMIT=5
def distance(x): return math.sqrt(x) + LIMIT
def choose(s): return 'tap a' if distance(s.n)==5 else 'tap b'
def other(): return 42""")
        for prefix,expected in [('', 'tap a'),('def distance(x): return 0\n','tap b')]:
            out = agent._compute(c,'TOOL: python\n'+prefix+'def control(s): return choose(s)\ninstall(control)')
            self.assertIsInstance(out,agent._Install,out)
            self.assertNotIn('def other',out)
            fn,err = agent.ctl_compile(str(out))
            self.assertFalse(err)
            self.assertEqual(fn(SimpleNamespace(n=0)),expected)

    def test_install_uses_the_passed_function(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'live',(snapshot(),None,None,None)
        c.controller = "def control(s): return 'tap b'"
        result = agent._compute(c,"""TOOL: python
X = 200 + 80
def ctrl(s,depth=1):
    if depth: return ctrl(s,depth-1)
    return f'click {X} 50'
install(ctrl)
print('ctrl')""")
        self.assertIsInstance(result,agent._Install,result)
        self.assertIn('ctrl',result.probe)
        self.assertEqual(agent.ctl_compile(result)[0](SimpleNamespace(n=0)),'click 280 50')
        for call in ('install(missing)', 'install(ctrl)\ninstall(control)'):
            self.assertIn('Install rejected',agent._compute(c,'TOOL: python\n'+call))

    def test_install_captures_probe_values_and_score_box_in_order(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'live',(snapshot(),None,None,None)
        result = agent._compute(c,"""TOOL: python
SX, SY = 856/999., 4
SY += 1
def control(s):
    return 'tap a' if SX == 856/999. and SY == 5 else 'tap b'
set_score_box(85,150,340,185)
install(control)""")
        self.assertIsInstance(result,agent._Install,result)
        self.assertEqual(c.score_box,(85,150,340,185))
        self.assertNotIn('set_score_box',result)
        self.assertEqual(agent.ctl_compile(str(result))[0](None),'tap a')
        out = agent._compute(c,"TOOL: python\nprint(3)\ndef control(s): return board\ninstall(control)")
        self.assertIn('missing live binding: board',out)

    def test_controller_score_box_is_committed_with_its_result(self):
        g = agent.QwenAgent()
        g.convo.guide,g.convo.snapshot = 'live',(snapshot(),None,None,None)
        box = (80,15,120,999)
        for name in ('set_score_box','s.set_score_box'):
            source = f"""TOOL: python
def control(s):
    if s.n==0:
        {name}((120,1001,80,15))
        return 'click 510 490'
    return ''
install(control)"""
            out = agent._compute(g.convo,source)
            self.assertIsInstance(out,agent._Install,out)
            self.assertIsNone(g.convo.score_box)
            ctrl = agent.Controller(agent.ctl_compile(out)[0],out,0.)
            view,observed = agent.ctl_view(Image.open(BytesIO(snapshot()))),[]
            self.assertEqual(ctrl.call(view,None,0.,score=observed.append),('click 510 490',''))
            ctrl.call(view,view,.2,score=observed.append)
            self.assertEqual(observed,[box])
        agent._compute(g.convo,'TOOL: python\ns.set_score_box(120,1001,80,15)')
        self.assertEqual(g.convo.score_box,box)

    def test_program_capabilities_follow_the_function_not_the_guide(self):
        for guide in ('manual','live','board'):
            g = agent.QwenAgent()
            g.convo.guide,g.convo.repeat_allowed = guide,guide=='board'
            g.turn_hold = guide!='live'
            g.turn_reference = snapshot(),None
            g.convo.snapshot = (*g.turn_reference,None,None)
            result = agent._compute(g.convo,"TOOL: python\ndef control(s): return 'tap x'\ninstall(control)")
            self.assertIsInstance(result,agent._Install,result)
            g.last_elapsed = 20.
            g._read_advice(result,2.)
            self.assertTrue(g.ctl.on)
            self.assertFalse(g.turn_hold)
            src = "def read(s): return look((0,0,999,999),'label')\ndef control(s): return 'tap a' if read(s) else 'tap b'"
            for p in (agent._compute(g.convo,'TOOL: python\n'+src+'\ninstall(control)'),
                      agent.FlashNextBackend._text_action(g.convo,'SCREEN: now\nCODE:\n```python\n'+src+'\n```')):
                self.assertIsInstance(p,agent._Install,p)
                g._read_advice(p,2.)
                self.assertTrue(g.ctl.on)
                self.assertFalse(g.turn_hold)
                self.assertTrue(g.ctl.fn.reads)

    def test_controller_read_preserves_timing_state_and_single_execution(self):
        from threading import Event
        g = agent.QwenAgent()
        g.table = agent.ToolTable([])
        g.convo.guide = 'live'
        g.turn_reference = snapshot(),None
        g.convo.snapshot = (*g.turn_reference,None,None)
        g.last_elapsed = 22.
        p = agent._compute(g.convo,"""TOOL: python
count = 0
def control(s):
    global count
    count += 1
    s.mem['tick'] = (count, s.t, s.busy, s.held)
    if s.busy: return ''
    if s.look((0,0,999,999),'label') == 'ready':
        s.request_handoff('read label')
        return 'tap a; wait 100; tap b'
install(control)""")
        self.assertIsInstance(p,agent._Install,p)
        g._read_advice(p,2.4)
        frame = Image.new('RGB',(128,80),'white')
        def tick(t, busy=False, delta=0):
            g._observe_controller(frame,t,None,False)
            return g._ctl_step(frame,t,delta,'',128,80,None,{'keys':['a']},busy)
        entered,release = Event(),Event()
        def read(im,*args):
            entered.set()
            release.wait(3)
            return 'ready'
        with patch.object(agent.MANAGER,'look',side_effect=read) as look:
            self.assertEqual(tick(22.,True)[0].tool,'skip')
            g.ctl.pending[1].result(3)
            self.assertEqual(tick(22.2)[0].tool,'skip')
            self.assertEqual(g.ctl.mem['tick'],(1,0.,True,('a',)))
            self.assertEqual(tick(22.4)[0].tool,'skip')
            self.assertTrue(entered.wait(1))
            self.assertEqual(tick(22.6)[0].tool,'skip')
            release.set()
            g.ctl.pending[1].result(3)
            self.assertEqual(tick(22.8,True)[0].tool,'skip')
            self.assertEqual(tick(23.)[0].tool,'sequence')
            self.assertIn('read label',g.ctl.report)
            self.assertEqual(g.ctl.mem['tick'][0],2)
            self.assertAlmostEqual(g.ctl.mem['tick'][1],.4)
            look.assert_called_once()
            entered.clear()
            release.clear()
            self.assertEqual(tick(23.2)[0].tool,'skip')
            pending = g.ctl.pending[1]
            self.assertTrue(entered.wait(1))
            g.fbox = (0,0,100,70)
            self.assertIsNone(tick(23.4))
            self.assertEqual(g.ctl.stopped,'viewport changed')
            self.assertIsNone(g.ctl.pending)
            g._ctl_advice('CODE: keep')
            release.set()
            pending.result(3)
            self.assertEqual(g.ctl.mem['tick'][0],2)
            self.assertEqual(len(g.log),1)

    def test_resume_failed_rebind_keeps_input_with_current_owner(self):
        g = agent.QwenAgent()
        g.last_elapsed = 1.
        g._install_controller("def control(s): return 'tap a'")
        c = g.ctl
        old = c.fn
        pending = Future()
        pending.set_running_or_notify_cancel()
        c.pending = None, pending
        c.mem['count'] = 3
        with patch.object(agent,'ctl_compile',return_value=(None,'budget')):
            g._ctl_stop('scene change',2.)
            g.play.publish('watch',2.)
            g.last_elapsed = 3.
            g._ctl_advice('CODE: keep')
        self.assertFalse(c.on)
        self.assertIn('budget',g.unsent)
        self.assertEqual(g.play.plan,'watch')
        g._ctl_advice('CODE: keep')
        self.assertTrue(c.on)
        self.assertIsNot(c.fn,old)
        self.assertEqual(c.mem,{'count':3})
        self.assertEqual(c.call(None,None,3.2),('tap a',''))

    def test_rollback_restores_version_bindings_without_erasing_unrelated_helpers(self):
        g = agent.QwenAgent()
        g.last_elapsed = 1.
        g._observe_frame(SimpleNamespace(image=snapshot(),frame=20),{},1.,{},False)
        g._install_controller("X=20\ndef aim(x): return x\ndef control(s): return f'click {aim(X)} 300'")
        g.ctl.first_input = dict(ack='accepted',tool='click',cmd='click 20 300')
        g._plan_request({},1.,'')
        update = agent._compute(g.convo,"TOOL: python\ndef aim(x): return x+2\ndef spare(): return aim(5)\ninstall(control)")
        g._read_advice(update,1.)
        self.assertEqual(g.ctl.fn(None),'click 22 300')
        g._read_advice("CODE: rollback v99",2.)
        self.assertIn('aim',g.convo.helpers)
        g._read_advice("CODE: rollback v1",3.)
        self.assertEqual(g.ctl.fn(None),'click 20 300')
        g._plan_request({},3.,'')
        self.assertTrue(agent._compute(g.convo,'TOOL: python\nprint(spare())').startswith('7'))
        revised = agent._compute(g.convo,"TOOL: python\ndef control(s): return f'click {aim(X)} 240'\ninstall(control)")
        self.assertEqual(agent.ctl_compile(revised)[0](None),'click 20 240')
        agent._compute(g.convo,'TOOL: python\ndef aim(x): return x+5')
        rebuilt = agent._compute(g.convo,"TOOL: python\ninstall(control)")
        self.assertEqual(agent.ctl_compile(rebuilt)[0](None),'click 25 300')
        edited = agent._compute(g.convo,"TOOL: python\ndef control(s): return f'click {aim(X)} 240'\ninstall(control)")
        self.assertEqual(agent.ctl_compile(edited)[0](None),'click 25 240')

    def test_reinstall_changes_only_the_named_helper_of_the_observed_version(self):
        g = agent.QwenAgent()
        g.last_elapsed = 1.
        image = snapshot()
        g._observe_frame(SimpleNamespace(image=image,frame=20),{},1.,{},False)
        g._plan_request({},1.,'')
        update = "TOOL: python\ndef aim(x): return x+2\ninstall(control)"
        self.assertIn('Install rejected',agent._compute(g.convo,update))
        src = "X=20\ndef aim(x): return x\ndef target(): return aim(X)\ndef control(s): return f'click {target()} 300'"
        g._install_controller(src)
        g._plan_request({},1.,'')
        result = agent._compute(g.convo,update)
        self.assertIsInstance(result,agent._Install,result)
        self.assertEqual(result.count('def aim('),1)
        self.assertEqual(g.ctl.fn(None),'click 20 300')
        self.assertEqual(agent.ctl_compile(result)[0](None),'click 22 300')
        cached = update.replace('def aim','from functools import lru_cache\n@lru_cache(None)\ndef aim')
        result = agent._compute(g.convo,cached)
        self.assertIn('@lru_cache',result)
        self.assertEqual(agent.ctl_compile(result)[0](None),'click 22 300')
        bad = agent._compute(g.convo,'TOOL: python\naim=2\ninstall(control)')
        self.assertIn('not callable',bad)
        self.assertEqual(g.ctl.fn(None),'click 20 300')
        before = g.convo.helpers.copy()
        failed = agent._compute(g.convo,update.replace('install(control)',"assert aim(2) == 3, 'check aim'\ninstall(control)"))
        self.assertIn('AssertionError',failed)
        self.assertEqual(g.convo.helpers,before)
        latest = agent._compute(g.convo,"TOOL: python\ndef control(s): return f'click {aim(X)} 240'\ninstall(control)")
        self.assertEqual(agent.ctl_compile(latest)[0](None),'click 22 240')
        edited = agent._compute(g.convo,"TOOL: python\ndef control(s): return f'click {X} 240'\ninstall(control)")
        self.assertEqual(agent.ctl_compile(edited)[0](None),'click 20 240')
        replacement = agent._compute(g.convo,"TOOL: python\ndef control(s): return 'tap w'\ninstall(control)")
        self.assertNotIn('def aim',replacement)
        g._ctl_advice('CODE: none')
        g._plan_request({},1.,'')
        self.assertIn('Install rejected',agent._compute(g.convo,update))

    def test_revision_uses_prior_constants_and_rebinds_only_changed_values(self):
        c = agent.CoachConvo()
        c.snapshot = snapshot(),None,None,None
        c.controller = "X,Y=20,30\ndef aim(): return X\ndef control(s): return f'click {aim()} {Y}'"
        out = agent._compute(c,"TOOL: python\nX=40\ndef aim(): return X+2\nassert aim()==42 and Y==30\ninstall(control)")
        self.assertIsInstance(out,agent._Install,out)
        self.assertEqual(agent.ctl_compile(out)[0](None),'click 42 30')
        c.controller = out
        out = agent._compute(c,"TOOL: python\ndef control(s): return f'move {aim()} {Y}'\ninstall(control)")
        self.assertEqual(agent.ctl_compile(out)[0](None),'move 42 30')
        bad = agent._compute(c,"TOOL: python\ndef aim():\n print(x)\n global x\ninstall(control)")
        self.assertIn('Install rejected',bad)

    def test_install_with_visual_probe_and_self_test(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'live',(snapshot(),None,None,((0.,.5,1.),)*2)
        out = agent._compute(c,"""TOOL: python
BG = tuple(s.img[0,0])
M = s.img.mean()
P = cell(1,1)
def control(s): return 'tap a' if BG==(0,0,0) and M==0 and P==(749,749) else ''
print(control(s))
install(control)""")
        self.assertIsInstance(out,agent._Install,out)
        self.assertIn('tap a',out.probe)
        post = agent._compute(c,"TOOL: python\ndef control(s): return 'tap b'\ninstall(control)\nprint(control(s))")
        self.assertIsInstance(post,agent._Install,post)
        self.assertIn('tap b',post.probe)
        duplicate = agent._compute(c,'TOOL: python\ndef control(s): return 1\ninstall(control)\ninstall(control)')
        self.assertIn('Install rejected',duplicate)
        self.assertNotIn('control',c.helpers)
        self.assertEqual(agent.ctl_compile(str(out))[0](None),'tap a')
        err = agent._compute(c,"TOOL: python\nK=1/0\ndef control(s): return K\ninstall(control)")
        self.assertIn('ZeroDivisionError',err)

    def test_explicit_install_does_not_require_mode_or_extra_fields(self):
        for block in ('{}','```python\n{}\n```'):
            game = agent.QwenAgent()
            game._read_advice("SCREEN: test\n"+block.format("def control(s): return 'tap a'\ninstall(control)"),1.)
            self.assertTrue(game.ctl.on)
        self.assertIsNone(agent.ctl_unlabelled_block("SCREEN: maybe later\ndef control(s): return 'tap a'"))

    def test_retained_helper_sees_current_controller_frame(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'live',(snapshot(),None,None,None)
        agent._compute(c,"TOOL: python\ndef sample(): return s.rgb(500,500)[0]")
        p = agent._compute(c,"TOOL: python\ndef control(s): return 'tap a' if sample()>100 else 'tap b'\ninstall(control)")
        self.assertIsInstance(p,agent._Install,p)
        fn,err = agent.ctl_compile(p)
        self.assertFalse(err)
        ctl = agent.Controller(fn,p,0.)
        for color,key in [('white','a'),('black','b')]:
            view = agent.ctl_view(Image.new('RGB',(128,80),color))
            self.assertEqual(ctl.call(view,None,1.),('tap '+key,''))
            self.assertNotIn('s',fn.__globals__)

    def test_shared_controller_bindings_after_probe(self):
        c = agent.CoachConvo(agent.ctl_trial)
        c.guide = 'live'
        c.snapshot = (snapshot(), None, None, None)
        for probe in ('', 'print(s.img.shape)\n'):
            result = agent._compute(c, "TOOL: python\n" + probe + """def control(s):
    gray = cv2.cvtColor(s.img, cv2.COLOR_RGB2GRAY)
    assert Image.fromarray(s.img).mode=='RGB'
    return 'tap s' if Image.fromarray(gray).size else ''
install(control)""")
            self.assertIsInstance(result, agent._Install, result)

    def test_image_file_and_gui_access_stays_isolated(self):
        for expr in ('Image.open', 'Image.new("RGB",(2,2)).save', 'Image.new("RGB",(2,2)).show', 'cv2.imread', 'np.load'):
            c = agent.CoachConvo()
            c.guide, c.snapshot = 'manual', (snapshot(),None,None,None)
            self.assertRegex(agent._compute(c, 'TOOL: python\n'+expr), 'AttributeError|ValueError')

    def test_visual_probe_uses_the_selected_plane(self):
        c = agent.CoachConvo()
        buf = BytesIO()
        Image.new("RGB",(960,540)).save(buf,"PNG")
        c.snapshot = buf.getvalue(),buf.getvalue(),(24,32,936,508),None
        c.snapshot_dt = 0.4
        out = agent._compute(c, """TOOL: python
assert s.dt == 0.4 and s.prev.shape == s.img.shape
assert s.xy_to_rc(999,999,s.raw) == (475,911)
assert s.rc_to_xy(475,911,s.raw) == (999,999)
mask = s.img[:,:,0] > 0
mask[s.xy_to_rc(999,999)] = True
box = (999,999,610,415)
part = s.region(*box)[:,:,0] > 0
part[-1,-1] = True
target = s.blobs(mask)[0]
for b in (s.blobs(part,box=box)[0],s.blobs(mask,box=box)[0]):
    assert (b.x,b.y,b.n) == (target.x,target.y,1)
assert not s.blobs(mask,box=(0,0,400,400))
raw = s.raw[:,:,0] > 0
raw[-1,-1] = True
b = s.blobs(raw)[0]
assert b.x>=998 and b.y>=998
show(mask,'selection')
show(s.prev,'before')
assert not s.img.any()
print('verified')""")
        self.assertIn('verified',out)
        self.assertEqual(c.crops[0][1].getpixel((-1,-1)),(255,0,255))
        self.assertEqual(c.crops[1][1].getpixel((-1,-1)),(0,0,0))

    def test_inspect_image_is_transient(self):
        c = agent.CoachConvo()
        c.guide, c.remaining, c.snapshot = 'manual', 80, (snapshot(),None,None,None)
        backend = agent.FlashNextBackend('', 'test')
        requests = []
        def post(request, timeout):
            requests.append(request)
            if len(requests) == 1:
                tool = dict(name='python', arguments=json.dumps(dict(code='inspect(-10,1,1,1200); show(s.img)')))
                return dict(message=dict(content='', tool_calls=[dict(type='function',function=tool)]), finish_reason='tool_calls'), {}
            return dict(message=dict(content='SCREEN: seen\nACT: tap a'), finish_reason='stop'), {}
        backend._post_full = post
        backend._converse(c,'test',[],'probe','SCREEN:',1000)
        msgs = requests[-1]['messages']
        self.assertEqual([x['role'] for x in msgs[-3:]], ['assistant','tool','user'])
        self.assertEqual(msgs[-3]['tool_calls'][0]['id'], msgs[-2]['tool_call_id'])
        self.assertEqual(msgs[-1]['content'][-1]['type'], 'image_url')
        self.assertEqual(len(msgs[-1]['content']),4)
        # Step H0: _crops are preserved in convo.messages to maintain byte-for-byte SGLang RadixAttention KV prefix caching
        self.assertIn('image_url', str(agent._tool_messages(c.messages)))

    def test_final_tool_result_prefills_only_the_wire(self):
        backend = agent.FlashNextBackend('http://test', 'test')
        msgs = [dict(role='tool',content='observed')]
        body = dict(tool_choice='none',tools=[{}],messages=msgs,chat_template_kwargs=dict(enable_thinking=False))
        with patch('urllib.request.urlopen') as post:
            post.return_value.__enter__.return_value.read.return_value = json.dumps(
                dict(choices=[dict(message=dict(content=' ready\nACT: tap a'))]))
            reply,_ = backend._post_full(body,10)
            wire = json.loads(post.call_args.args[0].data)
        self.assertTrue(wire['continue_final_message'])
        self.assertNotIn('tool_choice', wire)
        self.assertEqual(wire['messages'][:-1],msgs)
        self.assertEqual(wire['messages'][-1]['content'],'<think>\n</think>\n\nSCREEN:')
        self.assertEqual(reply['message']['content'],'SCREEN: ready\nACT: tap a')
        self.assertFalse(body['chat_template_kwargs']['enable_thinking'])

    def test_probe_repair_is_not_discarded(self):
        backend = agent.FlashNextBackend('', 'test')
        c = agent.CoachConvo()
        c.guide, c.trial, c.remaining, c.lifetime = 'live', True, 120, 75
        c.snapshot = (snapshot(), None, None, None)
        scripts = iter(['import socket', 'print(s.img.shape)'])

        requests = []

        def post(request, timeout):
            requests.append(request)
            if request.get('tool_choice') == 'none':
                return dict(message=dict(content='SCREEN: ready\nPLAN: watch\nCODE: none'), finish_reason='stop'), {}
            tool = dict(name='python', arguments=json.dumps(dict(code=next(scripts))))
            msg = dict(content='', tool_calls=[dict(type='function', function=tool)])
            return dict(message=msg, finish_reason='tool_calls'), dict(prompt_tokens=500, completion_tokens=40)

        backend._post_full = post
        result = backend._converse(c, 'test', [], 'probe', 'SCREEN:', 1000)
        self.assertIn('PLAN: watch', result)
        self.assertEqual(len(requests), 3)
        wire = requests[-1]['messages']
        self.assertEqual(wire[:-2], requests[1]['messages'])
        self.assertIn('ImportError', wire[-3]['content'])
        self.assertIn(', 3)', wire[-1]['content'])
        for i in (-1, -3):
            self.assertEqual(wire[i]['role'], 'tool')
            self.assertEqual(wire[i-1]['tool_calls'][0]['id'], wire[i]['tool_call_id'])
        self.assertEqual(agent._tool_messages(c.messages)[:-1], wire[1:])

    def test_final_tool_call_submits_once_or_retains_its_observation(self):
        for code in ('play(["drag 154 533 54 533"])','print(12345)'):
            c = agent.CoachConvo()
            c.guide,c.snapshot = 'live',(snapshot(),None,None,None)
            backend = agent.FlashNextBackend('','test')
            scripts = iter(['print(1)','print(2)',code])
            def post(request, timeout):
                fn = dict(name='python',arguments=json.dumps(dict(code=next(scripts))))
                text = 'SCREEN: ready\nACT: drag 154 533 54 533' if request.get('tool_choice')=='none' and code.startswith('play') else ''
                return dict(message=dict(content=text,tool_calls=[dict(type='function',function=fn)]),finish_reason='tool_calls'),{}
            backend._post_full = post
            r = backend._converse(c,'sys',[],'test','SCREEN:',12288)
            if code.startswith('play'):
                self.assertIsInstance(r,agent._GridPlan)
                self.assertEqual(agent.fmt_program([op for op,_ in r.steps]),'drag 154 533 54 533')
            else:
                self.assertEqual(r,agent._NO_PLAN)
                wire = agent._tool_messages(c.messages+[dict(role='user',content='next')])
                self.assertEqual(wire[-2]['role'],'tool')
                self.assertIn('12345',wire[-2]['content'])

    def test_truncation_reuses_remaining_budget_and_dispatches_fallback_once(self):
        for cap in (12288,6144):
            c = agent.CoachConvo()
            c.guide,c.snapshot,c.program_tokens = 'live',(snapshot(),None,None,None),cap
            c.deadline = time.monotonic()+220.
            backend = agent.FlashNextBackend('','test')
            limits = []
            def post(req,timeout):
                limits.append(req['max_tokens'])
                if len(limits)==1:
                    return dict(message=dict(content='<think>draft'),finish_reason='length'),dict(completion_tokens=cap)
                if len(limits)==2:
                    raise TimeoutError('response lost')
                fn = dict(name='python',arguments=json.dumps(dict(code='play(["tap a"])')))
                return dict(message=dict(tool_calls=[dict(function=fn)]),finish_reason='tool_calls'),{}
            backend._post_full = post
            reply = backend._converse(c,'system',[],'test','SCREEN:',512)
            self.assertEqual(limits,[cap,2048,2048])
            self.assertIsInstance(reply,agent._GridPlan)
            self.assertEqual(len(reply.steps),1)

    def test_empty_first_policy_returns_its_own_result(self):
        game = agent.QwenAgent()
        c = game.convo
        c.guide,c.repeat_allowed,c.snapshot = 'board',True,(snapshot(),None,None,((0,.5,1),)*2)
        backend = agent.FlashNextBackend('','test')
        code = "def choose(b):\n    mem['observed']=42\n    return 'DONE measured'\nrepeat(choose)"
        fn = dict(name='python',arguments=json.dumps(dict(code=code)))
        backend._post_full = lambda *a: (dict(message=dict(tool_calls=[dict(function=fn)]),finish_reason='tool_calls'),{})
        reply = backend._converse(c,'system',[],'test','SCREEN:',512)
        self.assertIsInstance(reply,agent._PolicyEnd)
        game._read_advice(reply,2.)
        self.assertIn('DONE measured',str(game.search_report))
        self.assertIn('42',c.scratch)
        self.assertFalse(game.turn_ops)

    def test_last_measurement_keeps_the_tail_and_original_call(self):
        convo = agent.CoachConvo()
        result = 'begin' + 'x' * 4200 + 'end'
        convo.add(dict(role='user', content='look'), 'TOOL: python\nprint(a)', '', 100, result)
        wire = agent._tool_messages(convo.messages + [dict(role='user', content='next')])
        self.assertEqual(wire[2]['content'], result)
        self.assertEqual(json.loads(wire[1]['tool_calls'][0]['function']['arguments'])['code'], 'print(a)')


class HistoryTests(unittest.TestCase):
    def test_event_followup_uses_its_own_frame_time(self):
        import numpy as np
        history = agent.PlayHistory()
        panel = np.zeros((54, 96, 3), np.uint8)
        history.last_event = (5.4, panel)
        history.reported = 8.4
        history.recent.append((14.8, panel + 80))
        note = history.followup()
        self.assertIn('frame at 5.4s', note)
        self.assertNotIn('previous NOW', note)
        self.assertFalse(history.followup())

    def test_event_reports_observations_without_declaring_failure(self):
        rows = [(i,None,None,(['a'],'accepted'),None) for i in range(3)]
        text = agent.PlayHistory().describe((*rows,'layout changed'),3)
        self.assertIn('layout changed',text)
        self.assertIn('1.00s accepted held=a',text)
        self.assertNotIn('failure',text)

    def test_plan_pair_survives_competing_actions_and_missing_frames(self):
        history = agent.PlayHistory()
        history.publish("Hold Mouse at (487,440) and check the effect", 2.0)
        commands = ["click 10 30", "tap d", "tap d", "move 50 40",
                    "move 487 440; hold Mouse 487 440 1200; tap s 2"]
        log = [dict(t=i+2, cmd=cmd, plan_id=1, ack='accepted', crop=None,
                    before=(i+3,None), after=(i+4,None)) for i,cmd in enumerate(commands)]
        last = log[-1]
        self.assertIn(last, history.trials(log, range(9), 2, None))
        self.assertNotIn(last, history.trials(log, range(8), 2, None))
        self.assertFalse(history.trials(log, range(9), 2, (0, 0, 40, 40)))
        history.publish(history.plan, 10)
        self.assertFalse(history.trials(log, range(9), 2, None))

    def test_new_receipt_does_not_confirm_an_earlier_click(self):
        old = dict(board=True, accepted=True)
        current = dict(tool='sequence', board=True)
        agent.apply_receipt(old, current, dict(tool='sequence', ok=True, dropped=[1], frame=16))
        self.assertEqual(old['ack'], 'dropped')
        self.assertFalse(old['accepted'])
        self.assertFalse(current['accepted'])
        self.assertEqual(current['start'], 16)

    def test_trial_before_is_earlier_than_sdk_execution(self):
        game = agent.QwenAgent()
        entry = dict(source='Actor', tool='sequence', ack='accepted', t=.8, actor_frame=16,
                     run_frame=24, start=28, commit=.2, cmd='drag 153 531 100 531', plan_id=0)
        obs = SimpleNamespace(frame=28, elapsed_s=1.4, image=snapshot(), last_action={})
        game.play.actor_window(None,entry,obs,False,None)
        self.assertEqual(entry['before'],(.8,None))
        obs.frame,obs.elapsed_s = 32,1.6
        game.play.actor_window(entry,None,obs,False,None)
        frames = {.8:snapshot(),1.6:snapshot()}
        text = []
        images = game._trial_images([entry],frames,1.6,Image.open(BytesIO(snapshot())),text)
        self.assertEqual([t for t,_ in images],[.8,1.6])
        self.assertIn('SDK applied f28',str(text))
        self.assertIn('0.20s after start',str(text))
        for overrides in (dict(start=None),dict(start=15),dict(actor_crop=(0,0,10,10))):
            fresh = dict(entry,**overrides)
            fresh.pop('before')
            game.play.actor_window(None,fresh,SimpleNamespace(frame=28,image=snapshot()),False,None)
            self.assertNotIn('before',fresh)

    def test_trial_uses_last_sdk_picture_before_effect_even_after_a_missed_tick(self):
        for tick in (16,20,24):
            game = agent.QwenAgent()
            entry = dict(source='Actor',tool='sequence',t=.2,actor_frame=4,commit=.4,cmd='drag 700 500 200 500',plan_id=0)
            receipt = dict(ok=True,tool='sequence',run_frame=12,received_frame=12,frame=16)
            agent.apply_receipt(None,entry,receipt)
            buf = BytesIO()
            Image.new('RGB',(128,80),'green').save(buf,'PNG')
            pre = buf.getvalue()
            def picture(n):
                return (n/20,pre if n==15 else snapshot())
            obs = SimpleNamespace(frame=tick,elapsed_s=tick/20,program_left_s=(24-tick)/20,
                                  image=snapshot(),last_action=receipt,info={'fps':20},
                                  frames=[picture(n) for n in range(tick-3,tick+1)],
                                  history=[picture(n) for n in range(tick-11,tick-3)])
            game.play.actor_window(None,entry,obs,False,None)
            self.assertEqual(entry['before'],(.75,pre))
            if tick<24:
                self.assertNotIn('after',entry)
                obs.frame,obs.elapsed_s,obs.program_left_s = 24,1.2,0
                game.play.actor_window(entry,None,obs,False,None)
            text = []
            frames = {1.2:snapshot()}
            trials = game.play.trials([entry],frames,0,None)
            self.assertEqual(trials,[entry])
            images = game._trial_images(trials,frames,1.2,Image.open(BytesIO(snapshot())),text)
            self.assertEqual(images[0][0],.75)
            self.assertEqual(images[0][1].getpixel((0,0)),(0,128,0))
            self.assertIn('SDK applied f16',str(text))
            self.assertIn('0.40s after start',str(text))

    def test_consecutive_inputs_share_the_picture_before_the_second_input(self):
        g = agent.QwenAgent()
        h = g.play
        buf = BytesIO()
        Image.new('RGB',(128,80),'green').save(buf,'PNG')
        mid, now = buf.getvalue(),snapshot()
        for tick in (24,28,32):
            first = dict(t=.2,source='Actor',tool='sequence',ack='accepted',actor_frame=4,
                         start=16,commit=.8,before=(.75,now),crop=None,plan_id=0,cmd='tap a')
            second = dict(t=.8,source='Actor',tool='sequence',actor_frame=16,
                          commit=.8,plan_id=0,cmd='tap b')
            receipt = dict(tool='sequence',ok=True,frame=24,replaced={'tool':'sequence'})
            agent.apply_receipt(first,second,receipt)
            obs = SimpleNamespace(frame=tick,elapsed_s=tick/20,image=now,
                                  program_left_s=.8,last_action=receipt,
                                  frames=[(f/20,mid if f==23 else now) for f in range(tick-3,tick+1)],
                                  history=[(1.15,mid)] if tick==28 else [])
            h.actor_window(first,second,obs,False,None)
            if tick==32:
                self.assertNotIn('after',first)
                continue
            self.assertEqual(first['after'],(1.15,mid))
            self.assertEqual(first['after'],second['before'])
            self.assertEqual((first['observed_frame'],first['observed_dt']),(23,.35))
            self.assertNotIn('after',second)
            obs.frame,obs.elapsed_s,obs.program_left_s = 36,1.8,0
            obs.last_action = {}
            h.actor_window(second,None,obs,False,None)
            frames,text = {1.8:now},[]
            pair = h.trials([first,second],frames,0,None)
            images = g._trial_images(pair,frames,1.8,Image.open(BytesIO(now)),text)
            self.assertEqual([t for t,_ in images],[.75,1.15,1.8])
            self.assertEqual(images[1][1].getpixel((0,0)),(0,128,0))
            self.assertIn('After input f16, Before input f24',images[1][1].info['event_label'])
            self.assertIn('f16 replaced',str(text))

    def test_wait_for_effect_or_replacement(self):
        history = agent.PlayHistory()
        def tick(frame, **receipt):
            return SimpleNamespace(frame=frame, elapsed_s=frame/20, image=b'jpeg',
                                   last_action=receipt, program_left_s=.8)

        for loss in ('notice', 'dropped', 'replaced', 'complete'):
            action = dict(source='Actor', tool='sequence', ack='accepted', t=.4, actor_frame=8, run_frame=11, start=12, commit=.8)
            history.actor_window(None, action, tick(12), False, None)
            history.actor_window(action, None, tick(16), False, None)
            self.assertNotIn('after', action)
            frame = 28 if loss == 'complete' else 20
            receipt = {loss:True}
            next_input = {'tool':'wait'}
            agent.apply_receipt(action,next_input,receipt)
            history.actor_window(action,next_input,tick(frame,**receipt),False,None)
            if loss in ('notice', 'dropped'):
                self.assertNotIn('after', action)
            else:
                self.assertEqual(action['observed_frame'], frame)
                self.assertEqual(bool(action.get('replaced')), loss == 'replaced')

    def test_trim_keeps_tool_exchange_together(self):
        convo = agent.CoachConvo()
        for text in ['board', 'Python observation: one', 'Python observation: two', 'next']:
            convo.add(dict(role='user', content=text), 'answer', '', 32)
        self.assertEqual(convo.history_cut(0), 0)
        self.assertEqual(convo.history_cut(2), 6)
        self.assertEqual(convo.history_cut(4), 6)


class BoardTests(unittest.TestCase):
    grid = ((0., .5, 1.), (0., .5, 1.))

    def test_lead_is_already_a_screen_point(self):
        c = agent.CoachConvo()
        c.guide,c.snapshot = 'board',(snapshot(),None,None,self.grid)
        c.repeat_allowed = True
        out = agent._compute(c,'TOOL: python\nplay([s.lead((1,1)),s.lead((622,155)),cell(1,1)])')
        self.assertIsInstance(out,agent._GridPlan,out)
        self.assertEqual([op['xy'] for op,_ in out.steps],[(1,1),(622,155),(749,749)])

    def test_play_uses_the_observation_for_both_reply_paths(self):
        backend = agent.FlashNextBackend('', 'test')
        for grid in (self.grid, None):
            c = agent.CoachConvo()
            c.guide, c.repeat_allowed = ('board', True) if grid else ('live', False)
            c.snapshot = snapshot(), None, None, grid
            code = "play([(1,1), ('click',1,1), ('drag',8,9,50,70)])"
            tool = agent._compute(c, 'TOOL: python\n' + code)
            self.assertEqual(tool.steps[0][0]['xy'], (749,749) if grid else (1,1))
            self.assertEqual(tool.steps[1][0]['xy'], (1,1))
            for mode in ('MODE: live', 'MODE: turns', ''):
                answer = 'SCREEN: ready\n'+mode+'\nACT: '+code
                backend._post_full = lambda *args: (dict(message=dict(content=answer), finish_reason='stop'), {})
                reply = backend._converse(c, 'sys', [], 'obs', 'SCREEN:', 512)
                self.assertEqual(reply.steps, tool.steps)
            chain = iter([dict(content='', tool_calls=[dict(type='function',function=dict(
                name='python', arguments='{"code":"print(42)"}'))]),dict(content=answer)])
            backend._post_full = lambda *args: (dict(message=next(chain), finish_reason='stop'), {})
            self.assertEqual(backend._converse(c, 'sys', [], 'obs', 'SCREEN:', 512).steps, tool.steps)

    def test_recompute_uses_the_memory_before_the_unsubmitted_move(self):
        g = agent.QwenAgent()
        img = snapshot()
        frame = Image.open(BytesIO(img))
        g.convo.guide,g.convo.repeat_allowed,g.convo.snapshot = 'board',True,(img,None,None,self.grid)
        g.plan_grid,g.turn_reference = self.grid,(img,None)
        plan = agent._compute(g.convo,"""TOOL: python
mem['init']=1
def choose(b,seen=[]):
    seen.append(b[0][0])
    mem['n']=mem.get('n',0)+len(seen)
    return 'left'
repeat(choose)""")
        g._read_advice(plan,1.)
        obs = SimpleNamespace(image=img,info={},held={})
        with patch.object(g.convo.reader,'read',return_value=[[1,0],[0,0]]), \
             patch.object(g.convo.reader,'describe',return_value={}):
            g._check_search(frame,2,obs,{},early_grid=self.grid)
            plan.pending.result(8)
            g._check_search(frame,2.2,obs,{},early_grid=self.grid)
        self.assertEqual(plan.memory[0],"{'init': 1, 'n': 1}")
        g._finish_program(3.)
        self.assertEqual(g.convo.scratch,"{'init': 1}")

    def test_first_recalculation_only_finishes_on_the_board_it_observed(self):
        img = snapshot()
        frame = Image.open(BytesIO(img))
        obs = SimpleNamespace(image=img,info={},held={})
        for tile in (2,3):
            g = agent.QwenAgent()
            g.plan_grid,g.turn_reference,g.convo.guide = self.grid,(img,None),'board'
            plan = agent._GridPlan([('a',None)],self.grid,[[1,0],[0,0]],'')
            g.convo.scratch = "{'x': 1}"
            plan.policy,plan.memory = 'choose',("{'x': 2}",'{}')
            g._read_advice(plan,1.)
            future = Future()
            done = agent._PolicyEnd('DONE')
            done.scratch = "{'x': 9}"
            with patch.object(g.convo.reader,'read',side_effect=[[[2,0],[0,0]],[[tile,0],[0,0]]]), \
                 patch.object(agent.BACKGROUND_COACH.pool,'submit',return_value=future):
                g._check_search(frame,2,obs,{},early_grid=self.grid)
                future.set_result(done)
                g._check_search(frame,3,obs,{},early_grid=self.grid)
            self.assertEqual(g.convo.scratch,done.scratch if tile==2 else "{'x': 1}")

    def test_screen_plan_keeps_projection_when_content_expands(self):
        for rest in ([],['wait 600'],['wait 500'],['wait 400','scroll 620 600 300']):
            for size in ((128,80),(256,160)):
                with self.subTest(rest=rest,size=size):
                    g = agent.QwenAgent()
                    plan = agent._GridPlan([(cmd,None) for cmd in ['click 384 256']+rest],None,None,'',sequence=True)
                    plan.entry = dict(cmd='click 384 256',ack='accepted',change=1,start=1)
                    plan.size,plan.index,plan.sent = (128,80),0,1
                    g.search_plan,g.turn_reference = plan,(None,(10,10,118,70))
                    g.turn_ops = [op for op,_ in plan.steps[1:]] or None
                    g._check_search(Image.new('RGB',size),5,None,{})
                    self.assertEqual(bool(g.turn_ops),bool(rest and size==plan.size))
                    self.assertEqual('viewport changed' in str(g.search_report),size!=plan.size and bool(rest))
                    if g.turn_ops:
                        self.assertEqual(agent.fmt_program(g.turn_ops),'; '.join(rest))

    def test_unpredicted_sequence_checks_new_board_before_next_input(self):
        frame = Image.new("RGB",(128,80))
        for after,stop in [([[0,1],[0,0]],False),([[0,1],[1,0]],True)]:
            reader = agent.BoardReader()
            plan = agent._GridPlan([("w",None),("d",None)],self.grid,[[1,0],[0,0]],"")
            plan.entry = dict(cmd="tap w",ack="accepted",change=1)
            plan.size,plan.index,plan.sent = frame.size,0,1
            state = agent.QwenAgent()
            state.search_plan,state.turn_reference = plan,(None,None)
            state.plan_grid,state.turn_still,state.turn_ops = self.grid,3,[plan.steps[1][0]]
            state.convo.reader,state.convo.guide = reader,'board'
            with patch.object(reader,"read",return_value=after):
                agent.QwenAgent._check_search(state,frame,5,None,{},early_grid=self.grid)
            self.assertEqual(state.turn_ops is None,stop)
            self.assertEqual(plan.index,int(not stop))

    def test_screen_play_does_not_predict_an_incidental_board(self):
        c = agent.CoachConvo()
        c.guide,c.repeat_allowed = 'board',True
        c.snapshot = snapshot(),None,None,self.grid
        c.probe_board = [[0,0],[0,0]]
        for submit in (lambda t: agent._compute(c,'TOOL: python\n'+t),
                       lambda t: agent.FlashNextBackend._text_action(c,'ACT: '+t)):
            p = submit("play([('click',295,443)])")
            self.assertEqual(p.steps[0][0]['xy'],(295,443))
            self.assertIsNone(p.start)
            self.assertIsNotNone(submit("play([(1,1)])").start)

    def test_offset_grid_and_no_board(self):
        frame = Image.new('RGB', (600, 600), '#292936')
        self.assertIsNone(agent._board(frame, None, None)[0])
        for i in range(40, 361, 40):
            frame.paste('white', (i, 40, i+2, 241))
        for j in range(40, 241, 40):
            frame.paste('white', (40, j, 361, j+2))
        grid, cache = agent._board(frame, None, None)
        self.assertEqual(tuple(len(axis)-1 for axis in grid), (8, 5))
        self.assertIs(agent._board(frame, None, cache)[0], grid)
        self.assertIn(round(grid[0][0]*600), range(40, 43))
        agent._board_overlay(frame, *grid)

    def test_cell_actions_and_long_plan(self):
        line = agent._map_cells('cell 0 1; cell 1 0', self.grid)
        self.assertEqual(line, 'click 250 749;click 749 250')
        with self.assertRaises(ValueError):
            agent._map_cells('cell 2 0', self.grid)
        plan = agent._GridPlan([([0, 0, 1, 1], None)] * 86, self.grid, [[1, 2], [3, 4]], '')
        plan.index = 0
        self.assertEqual(len(plan.batch()), 64)
        plan.index = 64
        self.assertEqual(len(plan.batch()), 22)
        self.assertEqual(plan.batch()[0]['xy2'], (749, 749))

    def test_act_and_play_share_cells_and_screen_actions(self):
        game = agent.QwenAgent()
        game.convo.guide = 'manual'
        game.plan_grid = self.grid
        for cmd in ('drag cell 0 1 1 0','tap a 3','tap a; tap b','move 50 70','hold a 400','type abc','clear','scroll 50 70 1'):
            game._turn_advice(dict(ACT=cmd))
            plan = agent._GridPlan([(cmd,None)], self.grid, [[1,2],[3,4]], '',sequence=True)
            self.assertTrue(game.turn_ops,cmd)
            self.assertEqual(game.turn_ops,[op for op,pred in plan.steps])
        with self.assertRaises(ValueError):
            agent._GridPlan([('drag cell 1 1 2 2',None)],None,None,'')

    def test_play_keeps_screen_and_cell_units_distinct(self):
        for grid in (None,self.grid):
            for xy in ([1,1],[561,74],[608,328,608,218],[300,400,800,400],[749,749]):
                move = ['click' if len(xy)==2 else 'drag',*xy] if grid else xy
                plan = agent._GridPlan([(move,None)],grid,None,'')
                op = plan.steps[0][0]
                self.assertEqual(op['xy']+op.get('xy2',()),tuple(xy))
        plan = agent._GridPlan([([1,1],None)],self.grid,None,'')
        self.assertEqual(plan.steps[0][0]['xy'],(749,749))
        with self.assertRaises(ValueError):
            agent._GridPlan([('cell 561 74',None)],self.grid,None,'')

    def test_late_grid_offers_the_same_observation_without_taking_input(self):
        g = agent.QwenAgent()
        g.table = agent.ToolTable([])
        g.convo.guide, g.plan_t, g.last_elapsed = 'live', .2, 5.
        image = snapshot()
        g._observe_frame(SimpleNamespace(image=image,frame=100),{},5.,{},False)
        with patch.object(agent,'_board',return_value=(self.grid,None)):
            req = g._plan_request({},5.,'',Image.open(BytesIO(image)))
        c = g.convo
        self.assertFalse(g.turn_hold)
        self.assertTrue(c.board_actions)
        self.assertIn('GRID 2x2',req[2])
        self.assertIn('NOW visual IDs',req[2])
        g._read_advice('ACT: cell 1 1',.2)
        for submit in (lambda code: agent._compute(c,'TOOL: python\n'+code),
                       lambda code: agent.FlashNextBackend._text_action(c,'ACT: '+code)):
            result = submit("play(['cell 1 1',('click',1,1),(1,1)])")
            self.assertIsInstance(result,agent._GridPlan,result)
            self.assertEqual(result.steps[0][0],g.turn_ops[0])
            self.assertEqual(result.steps[1][0]['xy'],(1,1))
            self.assertEqual(result.steps[2][0]['xy'],(749,749))
        result = agent._compute(c,'TOOL: python\nplay([cell(1,1), (1,1)])')
        self.assertIsInstance(result,agent._GridPlan,result)
        self.assertEqual([op['xy'] for op,_ in result.steps],[(749,749)]*2)

    def test_board_identity_and_resize(self):
        reader = agent.BoardReader()
        frame = Image.new('RGB', (120, 120), 'white')
        frame.paste('red', (0, 0, 60, 60))
        frame.paste('blue', (60, 0, 120, 60))
        board = reader.read(frame, self.grid)
        self.assertEqual(board, [[0, 1], [2, 2]])
        self.assertEqual(reader.describe(board)[2]['cells'], [(0, 1), (1, 1)])
        reader.record('click 250 250', board, board, self.grid)
        self.assertEqual(reader.moves[0], (0, 0))
        reader.read(frame, ((0., 1.), (0., 1.)))
        self.assertFalse(reader.history)

    def test_replaced_input_cannot_generate_feedback(self):
        history = agent.TurnExperience()
        entry = dict(ack='accepted', replaced=True, change=.2, cmd='tap a', t=1.)
        history.sent(entry, snapshot(), self.grid, None)
        self.assertEqual(history.feedback(Image.new('RGB', (128, 80)), self.grid, None), '')
        self.assertFalse(history.pending)
        self.assertIsNone(history.panel)


class Unify4PillarsTests(unittest.TestCase):
    def test_trial_frames_use_identical_box_downsampling_and_reject_now_crash(self):
        g = agent.QwenAgent()
        for i in range(3):
            im = Image.new('RGB', (960, 600))
            im.putpixel((6, 6), (255, 255, 255))
            g._observe_controller(im, 1. + .2 * i, None, False)
            g._flush_controller()
        seen = []
        def probe(s):
            seen.append((s.n, int(s.img.max()), int(s.raw.max())))
            return 'tap a'
        err, note = agent.ctl_trial(probe, '', list(g.ctl_samples), g.ctl_track)
        self.assertEqual(err, '')
        self.assertEqual([x[1] for x in seen], [seen[-1][1]] * 3)
        self.assertTrue(all(x[2] == 255 for x in seen))
        # Crash on frames 1 & 2 (including NOW) must be rejected, not installed
        ok = g._install_controller("def control(s):\n    return 'tap a' if not s.n else 1/0")
        self.assertFalse(ok)
        self.assertIsNone(g.ctl)
        self.assertIn('never installed', (g.unsent or '').lower())

    def test_vision_opencv_region_mask_and_blob_velocity(self):
        import numpy as np
        im = Image.new('RGB', (640, 400), (10, 20, 30))
        im.paste((220, 40, 40), (200, 120, 280, 200))
        g = agent.QwenAgent()
        g._observe_controller(im, 1.0, None, False)
        g._flush_controller()
        tr = g.ctl_track
        v = tr.view
        s = agent.CtlState(v, v, {}, 1.0, 0, '', tr, held={'keys': ['w']}, busy=True)
        self.assertEqual(s.held, ('w',))
        self.assertTrue(s.busy)
        self.assertEqual(s.pixel(360, 400), s.rgb(360, 400))
        self.assertIs(s.prev_img, s.prev)
        box = (250, 250, 500, 600)
        crop1 = s.region(box)
        crop2 = s.region(*box)
        self.assertEqual(crop1.shape, crop2.shape)
        mask = np.ones(crop1.shape[:2], bool)
        b_full = s.blobs(mask, box=box)
        b_crop = s.blobs(mask, box=box, image=crop1)
        self.assertEqual(len(b_full), 1)
        self.assertEqual((b_full[0].x, b_full[0].y), (b_crop[0].x, b_crop[0].y))
        self.assertEqual(len(b_full[0]), 2)
        self.assertEqual(b_full[0][-1], b_full[0].y)
        self.assertIn(('blobs', box), s.seen)
        for _ in range(40):
            crop = s.region(box)
        self.assertTrue(np.array_equal(s.box_mask(box,image=crop),mask))
        self.assertEqual(s.blobs(mask,image=crop)[0][:4],b_full[0][:4])
        for sub in ((600,100,850,450),(710,500,390,290),(999,999,0,0)):
            part = s._mask(mask,sub,crop)[1]
            self.assertTrue(np.array_equal(part,s.box_mask(box)&s.box_mask(sub)))
        tiny = agent.CtlState(np.zeros((1,3,3),np.int16),None,{},0.,0,'')
        left = tiny.region(0,0,0,0)
        self.assertEqual(tiny.blobs([[1]],box=(999,0,999,0),image=left),[])
        self.assertEqual(tiny.blobs([[0,1]],box=(500,0,999,0),image=left)[0].x,999)
        s.blobs(np.zeros_like(mask),box=box)
        self.assertTrue(s.seen['blobs',box])
        r, c = s.xy_to_rc(0, 0, box=box)
        self.assertEqual((r, c), (0, 0))
        convo = agent.CoachConvo()
        buf = BytesIO()
        im.save(buf, 'PNG')
        convo.guide = 'manual'
        convo.snapshot = (buf.getvalue(), None, None, None)
        out = agent._compute(convo, """TOOL: python
from functools import lru_cache
@lru_cache(maxsize=16)
def score_xy(x, y):
    return x + y
mask = cv2.inRange(s.img, (180, 0, 0), (255, 80, 80))
edges = cv2.Canny(s.img, 50, 150)
assert cv2.matchTemplate(image=edges,templ=edges,method=cv2.TM_SQDIFF).shape==(1,1)
print(mask.dtype, edges.dtype, len(s.blobs(mask)), score_xy(3, 4), math.hypot(3, 4))
show(mask, 'red')
show((200, 200, 500, 500), 'zoom')
""")
        self.assertNotIn('Error', out)
        self.assertIn('uint8 uint8 1 7 5.0', out)
        self.assertEqual(len(convo.crops), 2)
        self.assertIn('score_xy', convo.helpers)

    def test_cell_and_grid_ambiguity_rejected(self):
        grid = ((0., .2, .4, .6, .8, 1.), (0., .2, .4, .6, .8, 1.))
        for verb in ('rclick','move'):
            self.assertEqual(agent._map_cells(verb+' cell 3 4',grid),verb+' 699 899')
        with self.assertRaises(ValueError):
            agent._GridPlan([('drag 1 2 to cell 3 4',None)],grid,None,'')
        for point in ([5,2],[8,2],[561,74],[1,1,5,2]):
            with self.assertRaisesRegex(ValueError,'cell outside grid'):
                agent._GridPlan([(point,None)],grid,None,'')
        with self.assertRaises(ValueError):
            agent._GridPlan([([100, 100, 100, 100], None)], grid, None, '')
        c = agent.CoachConvo()
        c.guide,c.repeat_allowed,c.snapshot = 'board',True,(snapshot(),None,None,grid)
        for code in ("play([('click',1,2)])","def choose(b): return ('click',1,2)\nrepeat(choose)"):
            plan = agent._compute(c,'TOOL: python\n'+code)
            self.assertIsInstance(plan,agent._GridPlan,plan)
            self.assertEqual(plan.steps[0][0]['xy'],(1,2))

    def test_live_mode_punctuation_bare_keys_numpy_mem_and_rollback_fresh(self):
        self.assertEqual(agent.advice_fields('ACT: tap *')['ACT'],'tap *')
        self.assertEqual(agent.parse_program('w; Space',tap_keys=True),agent.parse_program('tap w; tap Space'))
        self.assertFalse(agent.parse_program('move cell 2 3'))
        waiting = agent.QwenAgent()
        waiting.plan_t = .8
        result = Future()
        result.set_result('ACT: w')
        waiting.pending_plan = result,waiting.game_epoch, None, False
        waiting.coach_reply_can_act = True
        self.assertIs(waiting._consume_plan(1.,True),False)
        import numpy as np
        g = agent.QwenAgent()
        g.convo.guide = 'live'
        g.play.plan = 'dodge enemies'
        g.play.issued = 1.0
        g._read_advice('ACT: Space\nCODE: none', 2.0)
        self.assertTrue(g.turn_hold)
        self.assertEqual(g.turn_ops[0]['op'], 'tap')
        self.assertEqual(g.turn_ops[0]['key'], 'Space')
        # LIVE one-shot ACT preserves existing Actor PLAN
        self.assertEqual(g.play.plan, 'dodge enemies')
        # NumPy scalars format cleanly in s.mem
        g.last_elapsed = 3.0
        self.assertTrue(g._install_controller("def control(s): return 'tap a'"))
        g.ctl.first_input = {'ack': 'accepted', 'tool': 'press_key', 'cmd': 'tap a'}
        g.ctl.mem['log'] = [np.int64(4), np.float32(1.25), np.bool_(True)]
        sig = g.ctl._signal()
        self.assertIn('4', sig)
        self.assertIn('1.25', sig)
        self.assertIn('True', sig)
        self.assertNotIn('…', sig)
        # Rollback paused version resets state and t0
        g.ctl.mem['k'] = 99
        g._ctl_stop('frozen screen', 4.0)
        g.last_elapsed = 5.0
        g._ctl_advice('CODE: `rollback 1`')
        self.assertTrue(g.ctl.on)
        self.assertEqual(g.ctl.mem, {})
        self.assertEqual(g.ctl.t0, 5.0)
        self.assertEqual(g.ctl.version, 1)

    def test_rationalized_prompts_no_duplication_and_full_commands(self):
        self.assertIn('rclick X Y', agent.SYSTEM_PLAN)
        self.assertIn('scroll X Y DY', agent.SYSTEM_PLAN)
        self.assertIn('tap w', agent.SYSTEM_PLAN)
        live_g = agent._tool_guide('live')
        self.assertEqual(live_g.count('Example probe:'),1)
        self.assertIn('Example finite controller:',live_g)
        example = live_g.split('Example finite controller:\n')[1].split('\ninstall(control)')[0]
        fn,err = agent.ctl_compile(example)
        self.assertFalse(err)
        ctl = agent.Controller(fn,example,0.)
        for i,color in enumerate(((0,200,220),(0,0,0))):
            v = agent.ctl_view(Image.new('RGB',(160,100),color))
            _,err = ctl.call(v,None,i*.2)
            self.assertFalse(err)
            self.assertEqual(ctl.mem['log'],(i*.2,1-i))
        self.assertIn('nonempty before your filters in 1/2',ctl.status(.2))
        for track in ('live','manual','board'):
            full = agent._tool_guide(track,trial=True)
            delta = agent._tool_guide(track,include_analysis=False,trial=True)
            self.assertIn('before/after pairs',full)
            self.assertNotRegex(agent.SYSTEM_PLAN + full, r'(?i)\bmode\b')
            self.assertNotIn('Example probe:',delta)
            self.assertTrue(full.endswith(delta))
            self.assertEqual(full.count('Example probe:'),1)
        self.assertNotIn('s.pixel(', live_g)
        self.assertNotIn('s.prev_img', live_g)
        self.assertIn('s.rgb(x,y)', live_g)
        self.assertIn('s.held', live_g)
        self.assertIn('DONE reason', live_g)

    def test_inc5_look_blank_cache_score_box_and_targeted_wait(self):
        # 1. Blank/flat crop returns 'blank' immediately without calling endpoint
        blank_im = Image.new('RGB', (160, 100), (5, 5, 5))
        buf = BytesIO()
        blank_im.save(buf, format='JPEG')
        jpg = buf.getvalue()
        convo = agent.CoachConvo()
        convo.guide = 'live'
        convo.snapshot = (jpg, None, None, None)
        out = agent._compute(convo, 'TOOL: python\nprint("RES:", look((10,10,200,200), "read"))')
        self.assertIn('RES: blank', out)
        # 2. Cache hit returns cached value cleanly and set_score_box persists to convo
        im = Image.new('RGB', (160, 100), (10, 10, 10))
        im.paste((240, 240, 240), (20, 20, 60, 60))
        buf2 = BytesIO()
        im.save(buf2, format='JPEG')
        jpg2 = buf2.getvalue()
        convo2 = agent.CoachConvo()
        convo2.guide = 'live'
        convo2.snapshot = (jpg2, None, None, None)
        out2 = agent._compute(convo2, 'TOOL: python\nset_score_box(0, 0, 300, 150)\nprint("MISS:", look((0,0,500,500), "score"))')
        self.assertEqual(convo2.score_box, (0, 0, 300, 150))
        self.assertIn('MISS: ?', out2)
        # 3. Controller score ledger records start -> last (peak)
        fn, err = agent.ctl_compile("def control(s): return ''")
        self.assertFalse(err)
        ctl = agent.Controller(fn, "def control(s): return ''", 10.0)
        ctl.record_score('Score: 120')
        ctl.record_score('Score: 450')
        ctl.record_score('Score: 80')
        summary = ctl.summary_metrics(20.0)
        self.assertIn('score 120->80 (peak 450)', summary)
    def test_static_frame_respects_delegation_and_program_handoff(self):
        g = agent.QwenAgent()
        image = snapshot()
        g._observe_frame(SimpleNamespace(image=image, frame=196),{},9.8,{},False)
        g.convo.guide = 'live'
        g.pending_plan = Future(), g.game_epoch, None, False
        g.coach_reply_can_act = True
        g.last_elapsed = g.plan_t = 10.
        g.turn_still = 3
        obs = SimpleNamespace(image=image,frame=220,elapsed_s=11.,info={},last_action={})
        with patch.object(g,'_actor_step',return_value=(agent.Action('skip'),0.)) as actor:
            self.assertEqual(g._step(obs,[])[0].tool,'skip')
            actor.assert_not_called()
            g.play.publish('try the next input', 11.)
            obs.frame,obs.elapsed_s = 224,11.2
            g._step(obs,[])
            actor.assert_called_once()
            g._finish_program(11.3)
            obs.frame,obs.elapsed_s = 228,11.4
            self.assertEqual(g._step(obs,[])[0].tool,'skip')
            actor.assert_called_once()

    def test_transition_neither_replaces_drag_nor_delegates_after_program(self):
        g = agent.QwenAgent()
        image = snapshot()
        g._observe_frame(SimpleNamespace(image=image,frame=20),{},1.,{},False)
        g.convo.guide,g.plan_t,g.last_elapsed = 'live',.8,1.
        g.convo.snapshot,g.turn_reference = (image,None,None,None),(image,None)
        obs = SimpleNamespace(image=image,frame=24,elapsed_s=1.2,info={},last_action={},held={'buttons':['left']},program_left_s=.6)
        with patch.object(g,'_live_change',return_value=None):
            self.assertEqual(g._step(obs,[])[0].tool,'skip')
        g._read_advice(agent._compute(g.convo,"TOOL: python\nplay(['click 30 50'])"),.8)
        obs.program_left_s,obs.held = 0,{}
        with patch.object(g,'_live_change',return_value=True),patch.object(g,'_actor_step') as actor, patch.object(
                agent.BACKGROUND_COACH,'available',return_value=True), patch.object(
                agent.BACKGROUND_COACH,'start',return_value=Future()) as start:
            for obs.frame in (28,32):
                obs.elapsed_s = obs.frame/20
                self.assertEqual(g._step(obs,[])[0].tool,'skip')
            start.assert_called_once()
            actor.assert_not_called()

    def test_live_review_uses_its_own_lifetime_for_input_and_reply(self):
        g = agent.QwenAgent()
        image = snapshot()
        g._observe_frame(SimpleNamespace(image=image,frame=488),{},24.4,{},False)
        g.convo.guide,g.convo.lifetime = 'live',153.6
        g.pending_plan = Future(),g.game_epoch,('{}',{}), False
        g.coach_reply_can_act = True
        g.last_elapsed = g.plan_t = 24.4
        g.turn_still = 491
        with patch.object(g,'_actor_step',return_value=(agent.Action('skip'),0.)) as actor:
            for t in (99.2,99.4,109.6):
                obs = SimpleNamespace(image=image,frame=round(t*20),elapsed_s=t,info={},last_action={})
                self.assertEqual(g._step(obs,[])[0].tool,'skip')
            actor.assert_not_called()
            g.play.publish('keep moving',109.6)
            obs.frame,obs.elapsed_s = 2196,109.8
            g._step(obs,[])
            actor.assert_called_once()

    def test_inc5_worker_const_retention_cross_turn_and_score_box_field(self):
        # 1. Exact V5CA06 Klondike pattern: computed float constants (856/999.0) + default-arg COLX=COLX + cross-turn update
        im = Image.new('RGB', (160, 100), (20, 80, 20))
        buf = BytesIO()
        im.save(buf, format='JPEG')
        jpg = buf.getvalue()
        convo = agent.CoachConvo()
        convo.guide = 'live'
        convo.snapshot = (jpg, None, None, None)
        code1 = """TOOL: python
COLX = [134, 256, 378]
SX = 856 / 999.0
Q = "Read card"
def choose(s, COLX=COLX, SX=SX, Q=Q):
    return f"click {COLX[0]} {int(100*SX)}"
repeat(choose)
"""
        res1 = agent._compute(convo, code1)
        self.assertIsInstance(res1, agent._GridPlan)
        self.assertEqual(res1.policy, 'choose')
        self.assertIn('choose', convo.helpers)
        # 2. Subsequent turn updates choose() referencing COLX, SX, Q without redefining them
        code2 = """TOOL: python
def choose(s):
    return f"click {COLX[1]} {int(200*SX)}"
repeat(choose)
"""
        res2 = agent._compute(convo, code2)
        self.assertIsInstance(res2, agent._GridPlan)
        self.assertEqual(res2.policy, 'choose')
        # 3. SCORE_BOX text field sets score_box cleanly & program_wait holds Actor after _finish_program
        g = agent.QwenAgent()
        g.convo.guide = 'live'
        g.turn_reference = (jpg, None)
        g._read_advice("SCREEN: playing\nSCORE_BOX: 650 10 960 95\nPLAN: keep shooting", 10.0)
        self.assertEqual(g.score_box, (650, 10, 960, 95))
        self.assertEqual(g.convo.score_box, (650, 10, 960, 95))
        g._finish_program(12.0)
        self.assertTrue(g.program_wait)

    def test_p0_audit_fixes_blank_guard_kv_score_async_and_live_play_fallback(self):
        # 1. Per-channel blank guard catches solid colored felt (15, 110, 45) in BOTH worker.py and FlashNextBackend.look
        green_im = Image.new('RGB', (640, 640), (15, 110, 45))
        buf = BytesIO()
        green_im.save(buf, format='JPEG')
        green_jpg = buf.getvalue()
        convo = agent.CoachConvo()
        convo.guide = 'live'
        convo.snapshot = (green_jpg, None, None, None)
        out = agent._compute(convo, 'TOOL: python\nprint("FELT:", look((0,0,999,999), "card"))')
        self.assertIn('FELT: blank', out)
        backend = agent.FlashNextBackend('http://test', 'test')
        self.assertEqual(backend.look(green_im, (0, 0, 999, 999), 'card'), 'blank')
        # 2. '?' responses are NOT cached; oversized crops (>512px) are downsampled cleanly
        big = Image.new('RGB', (800, 600), (10, 10, 10))
        big.paste((240, 240, 240), (50, 50, 200, 200))
        cache = {}
        with patch('urllib.request.build_opener') as mk:
            mk.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(
                dict(choices=[dict(message=dict(content='?'))])).encode()
            ans = backend.look(big, (0, 0, 999, 999), 'score', cache=cache, lock=convo.look_lock)
        self.assertEqual(ans, '?')
        self.assertEqual(cache, {})
        # 3. _post_full strips tool_choice='none' even when continue_final_message is already True
        body_resume = dict(tool_choice='none', tools=[{}], continue_final_message=True,
                           messages=[dict(role='user', content='hi')],
                           chat_template_kwargs=dict(enable_thinking=True))
        with patch('urllib.request.urlopen') as post:
            post.return_value.__enter__.return_value.read.return_value = json.dumps(
                dict(choices=[dict(message=dict(content='ok'))]))
            backend._post_full(body_resume, 10)
            wire = json.loads(post.call_args.args[0].data)
        self.assertNotIn('tool_choice', wire)
        self.assertIn('tools', wire)
        # 4. record_score ignores clock timestamps (01:45) and formats 1234.5 without scientific notation
        fn, err = agent.ctl_compile("def control(s): return ''")
        self.assertFalse(err)
        ctl = agent.Controller(fn, "def control(s): return ''", 0.0)
        ctl.record_score('01:45')
        self.assertEqual(ctl.scores, [])
        ctl.record_score('Time 01:45 Score: 1234.5')
        self.assertEqual(ctl.scores[0], 1234.5)
        self.assertIn('score 1234.5->1234.5 (peak 1234.5)', ctl.summary_metrics(10.0))
        # 5. _ctl_stop('scene change') samples pre-cut frame frames[-2] asynchronously
        g = agent.QwenAgent()
        g.score_box = (0, 0, 500, 500)
        pre_im = Image.new('RGB', (160, 100), (10, 10, 10))
        pre_im.paste((250, 250, 250), (10, 10, 60, 60))
        post_im = Image.new('RGB', (160, 100), (200, 10, 10))
        b_pre, b_post = BytesIO(), BytesIO()
        pre_im.save(b_pre, format='JPEG')
        post_im.save(b_post, format='JPEG')
        g.frames.append((10.0, b_pre.getvalue()))
        g.frames.append((10.2, b_post.getvalue()))
        g.ctl = ctl
        seen_pixels = []
        def fake_look(frame, box, q, cache=None, lock=None):
            seen_pixels.append(frame.getpixel((0, 0)))
            return '420'
        with patch.object(agent.MANAGER, 'ready', return_value=True), \
             patch.object(agent.MANAGER, 'look', side_effect=fake_look):
            g._ctl_stop('scene change', 10.2)
            self.assertIsNotNone(g._score_future)
            g._score_future.result(timeout=5)
        self.assertTrue(seen_pixels and seen_pixels[0][0] < 50)
        self.assertEqual(ctl.scores[-1], 420.0)
        # 6. Text fallback ACT: play([...]) parses into _GridPlan instead of silent drop
        c_live = agent.CoachConvo()
        c_live.guide = 'live'
        c_live.snapshot = (green_jpg, None, None, None)
        backend2 = agent.FlashNextBackend('http://test', 'test')
        backend2._post_full = lambda req, lim: (
            dict(message=dict(content='SCREEN: golf\nACT: play([("drag", 500, 600, 300, 400)])'), finish_reason='stop'),
            dict(prompt_tokens=100, completion_tokens=30),
        )
        plan = backend2._converse(c_live, 'sys', [], 'obs', 'SCREEN:', 512)
        self.assertIsInstance(plan, agent._GridPlan)
        self.assertEqual(plan.steps[0][0], {'op': 'drag', 'xy': (500, 600), 'xy2': (300, 400)})

    def test_stepH0_crops_kv_prefix_record_score_and_score_box_anchor(self):
        # 1. _crops preserved in convo.messages so SGLang KV prefix is byte-for-byte identical on Turn N+1!
        im = Image.new('RGB', (160, 100), (20, 120, 220))
        buf = BytesIO()
        im.save(buf, format='JPEG')
        jpg = buf.getvalue()
        c = agent.CoachConvo()
        c.guide = 'live'
        c.snapshot = (jpg, None, None, None)
        sent_prefixes = []
        backend = agent.FlashNextBackend('http://test', 'test')
        calls = [0]
        def fake_post(req, lim):
            calls[0] += 1
            sent_prefixes.append(json.dumps(agent._tool_messages(req['messages']), sort_keys=True))
            if calls[0] == 1:
                return dict(message=dict(content='', tool_calls=[dict(id='c1', type='function',
                    function=dict(name='python', arguments=json.dumps(dict(code="show((0,0,500,500), 'hud')"))))]),
                    finish_reason='tool_calls'), dict(prompt_tokens=200, completion_tokens=30)
            return dict(message=dict(content='SCREEN: ok\nPLAN: dodge\nCODE: none'),
                        finish_reason='stop'), dict(prompt_tokens=450, completion_tokens=25)
        backend._post_full = fake_post
        backend._converse(c, 'sys', [], 'obs1', 'SCREEN:', 512)
        self.assertEqual(calls[0], 2)
        # Re-serialize full saved history + new Turn 2 user message: prefix MUST equal Turn 1's follow request prefix!
        turn1_follow_msgs = agent._tool_messages(json.loads(sent_prefixes[1]))
        turn2_msgs = agent._tool_messages([{'role': 'system', 'content': 'sys'}] + c.messages + [{'role': 'user', 'content': 'obs2'}])
        self.assertEqual(json.dumps(turn2_msgs[:len(turn1_follow_msgs)], sort_keys=True),
                         json.dumps(turn1_follow_msgs, sort_keys=True))

        # 2. Controller.record_score does not parse label hyphens as negative signs, preserves true negatives
        for raw, expected in [('Wave-3', 3.0), ('Lv-2', 2.0), ('Score-150', 150.0), ('--500', 500.0),
                              ('Lv.-3', 3.0), ('wave_-3', 3.0), ('Score: -15', -15.0), ('-5', -5.0),
                              ('Score150', 150.0), ('01:23 450', 450.0)]:
            ctl = agent.Controller(lambda s: '', 'def control(s): return ""', 0.0)
            ctl.record_score(raw)
            self.assertEqual(ctl.scores[-1], expected, f'failed for {raw!r}')

        # 3. score_box anchored to full frame survives fbox expansion / full=True reset without drifting
        full_im = Image.new('RGB', (1000, 1000), (0, 0, 0))
        # Paint distinct bright HUD inside letterbox (100,100,900,900) at local (0..200, 0..100) => full (100..260, 100..180)
        for y in range(100, 181):
            for x in range(100, 261):
                full_im.putpixel((x, y), (250, 200, 50))
        fbuf = BytesIO()
        full_im.save(fbuf, format='PNG')
        fbytes = fbuf.getvalue()
        g = agent.QwenAgent()
        g.fbox = (100, 100, 900, 900)
        g.turn_reference = (fbytes, g.fbox)
        g.frames.append((1.0, fbytes))
        g._read_advice("SCREEN: game\nSCORE_BOX: 0 0 200 100\nPLAN: play", 1.0)
        self.assertEqual(g.score_box_full, (100, 100, 260, 180))
        # Now fbox resets to None (full=True); _sample_score MUST still pass full-frame box (100,100,260,180) on full image!
        g.full, g.fbox = True, None
        seen = {}
        ctl = agent.Controller(lambda s: '', 'def control(s): return ""', 0.0)
        g.ctl = ctl
        def fake_look(im_arg, box_arg, q, **kw):
            seen['size'] = im_arg.size
            seen['box'] = box_arg
            return 'Wave-42'
        with patch.object(agent.MANAGER, 'ready', return_value=True), patch.object(agent.MANAGER, 'look', side_effect=fake_look):
            g._sample_score(frame=full_im, ctl=ctl, force=True)
            g._score_future.result(timeout=5)
        self.assertEqual(seen['size'], (1000, 1000))
        self.assertEqual(seen['box'], (100, 100, 260, 180))
        self.assertEqual(ctl.scores[-1], 42.0)

    def test_late_first_controller_and_short_deadline(self):
        c = agent.CoachConvo()
        caps = []
        backend = agent.FlashNextBackend('http://test', 'test')
        def fake_post(req, lim):
            caps.append(req['max_tokens'])
            return dict(message=dict(content='SCREEN: ok\nPLAN: dodge\nCODE: none'), finish_reason='stop'), dict(prompt_tokens=100, completion_tokens=20)
        backend._post_full = fake_post
        c.guide = 'live'
        c.deadline = time.monotonic() + 200
        backend._converse(c, 'sys', [], 'obs', 'SCREEN:', 512)
        c.turns = 2
        backend._converse(c, 'sys', [], 'obs', 'SCREEN:', 512)
        self.assertEqual(caps, [12288, 12288])
        c.deadline = time.monotonic() + 20
        backend._converse(c, 'sys', [], 'obs', 'SCREEN:', 512)
        self.assertLessEqual(caps[-1], 1920)
        for guide in ('manual','board','live'):
            c.guide = guide
            c.deadline = time.monotonic() + 60
            backend._converse(c, 'sys', [], 'obs', 'SCREEN:', 512)
            self.assertTrue(5600 <= caps[-1] <= 5760)


if __name__ == '__main__':
    unittest.main()
