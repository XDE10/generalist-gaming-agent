"""Exercise the actual SDK input timeline with a simulated page and deterministic model replies."""
import io
import sys
from pathlib import Path
import unittest
from concurrent.futures import Future
from unittest.mock import AsyncMock, patch

from PIL import Image

root = Path(__file__).resolve().parents[1]
if (root / 'data' / 'gga').is_dir():
    sys.path[:0] = [str(root), str(root / 'data')]
from gga import lockstep, protocol
from gga.inputs import Inputs
import agent


def image(colour, mark=None):
    data = io.BytesIO()
    frame = Image.new('RGB', (480, 240), colour)
    if mark:
        frame.paste('white', mark)
    frame.save(data, 'JPEG')
    return data.getvalue()


class InputTests(unittest.IsolatedAsyncioTestCase):
    viewport = (480, 240)
    frame_limit = None
    frame = 0

    def setUp(self):
        self.page = AsyncMock()
        self.inputs = Inputs(self)
        self.tools = protocol.tools(*self.viewport)
        self.info = dict(width=480, height=240, fps=lockstep.FPS, grid_frames=lockstep.CADENCE,
                         controls='Keyboard and mouse', description='Local test', remaining_s=180)
        self.last = {}
        self.screen = image('navy')
        self.ready = self.enterContext(patch.object(agent.MANAGER, 'ready', return_value=True))
        self.generate = self.enterContext(patch.object(agent.MANAGER, 'generate', return_value='tap e'))
        self.available = self.enterContext(patch.object(agent.BACKGROUND_COACH, 'available', return_value=False))
        self.enterContext(patch.dict(agent.MANAGER.timing, ACT_SECONDS=0.0))
        self.outer = agent.Agent()
        self.q = self.outer.gemma

    @property
    def episode_frame(self):
        return self.frame

    def elapsed(self):
        return self.frame / lockstep.FPS

    async def run_frames(self, count):
        self.frame += count

    def obs(self):
        return protocol.Observation(self.screen, self.elapsed(), self.info, frame=self.frame,
                                    program=self.inputs.program(), program_left_s=round(self.inputs.program_left(), 2),
                                    held=self.inputs.held(), last_action=self.last)

    async def step(self, text='tap e', delay=lockstep.CADENCE):
        self.generate.return_value = text
        a, _ = self.q._step(self.obs(), self.tools)
        p = protocol.validate(a.tool, a.params, *self.viewport)
        await self.inputs.advance(delay, hold_last=True)
        receipt = await self.inputs.start_at_point(a.tool, p)
        self.assertFalse(receipt.get('error') or self.inputs.drops)
        self.last = dict(tool=a.tool, ok=True, frame=self.frame, **receipt)
        return a

    async def turn(self, text):
        self.available.return_value = True
        reply = Future()
        plan = self.enterContext(patch.object(agent.BACKGROUND_COACH, 'start', return_value=reply))
        await self.step()
        plan.assert_called_once()
        reply.set_result(f'MODE: turns\nACT: {text}')
        plan.reset_mock()
        plan.return_value = Future()
        return plan


    async def test_end_of_drag_before_settle(self):
        plan = await self.turn('drag 0 0 999 999')
        self.assertEqual((await self.step(delay=12)).tool, 'drag')
        last = self.elapsed() + self.obs().program_left_s
        for _ in range(20):
            if self.elapsed() < last + agent.TURN_SETTLE_S - 1e-5:
                plan.assert_not_called()
            a = await self.step()
            self.assertNotIn('replaced', self.last)
            if plan.called:
                break
            self.assertEqual(a.tool, 'skip')
        self.assertGreaterEqual(self.q.turn_until, last + agent.TURN_SETTLE_S - 1e-5)
        self.page.mouse.up.assert_awaited_once_with(button='left')
        plan.assert_called_once()

    async def test_drag_cannot_be_replaced_by_controller(self):
        a = await self.step('drag 0 0 999 999')
        self.assertEqual(a.params,dict(x=0,y=0,x2=479,y2=239))
        self.q._ctl_advice("CODE:\ndef control(s):\n    return 'tap e'")
        for _ in range(16):
            a = await self.step()
            self.assertNotIn('replaced', self.last)
            if a.tool != 'skip':
                break
        self.assertEqual(a.tool,'press_key')
        self.assertEqual(self.q.mode,'ctl')
        self.assertEqual(self.inputs.held()['pointer'],[479,239])
        self.assertFalse(self.inputs.held()['buttons'])

    async def test_empty_cold_is_not_a_lease(self):
        await self.turn('click 500 500; tap Space')
        self.screen=image('navy',(220,100,260,140))
        self.assertEqual((await self.step()).tool,'skip')
        self.assertEqual(self.q.mode,'turn-blocked')
        self.assertFalse(self.q.turn_hold)
        self.assertIsNone(self.q.turn_ops)
        self.assertIsNone(self.q.turn_until)
        self.assertIsNone(self.q._last_good())
        self.assertEqual((await self.step()).tool,'press_key')
        self.assertEqual(self.q.mode,'act')

    async def test_empty_already_in_turns(self):
        await self.turn('drag 500 500 900 900; click 500 800')
        self.q.turn_hold=True
        self.screen=image('navy',(220,100,260,140))
        self.assertEqual((await self.step()).tool,'skip')
        self.assertEqual(self.q.mode,'turn-blocked')
        self.assertTrue(self.q.turn_hold)
        self.assertEqual((await self.step()).tool,'skip')
        self.assertTrue(self.q.turn_hold)

    async def test_endpoints_and_independent_drag(self):
        await self.turn('drag 180 200 500 500; tap d; drag 100 100 250 250')
        self.screen=image('navy',(220,100,260,140))
        a=await self.step()
        if getattr(self,'use_native',True):
            self.assertEqual(a.tool,'drag')
            self.assertEqual(a.params['x'],48)
        else:
            self.assertEqual(a.tool,'sequence')
            self.assertEqual(a.params['steps'][0]['x'],48)
            self.assertFalse(any(x['keys'] for x in a.params['steps']))
        self.assertTrue(self.q.turn_hold)

    async def test_no_change_and_2048_guard(self):
        q=self.q
        q._turn_advice({'MODE':'turns','ACT':'tap ArrowLeft'})
        self.assertFalse(q.turn_hold)
        await self.turn('click 500 500')
        self.assertEqual((await self.step()).tool,'click')
        q._turn_advice({'MODE':'turns','ACT':'tap d'})
        self.assertTrue(q.turn_hold)
        self.assertEqual((await self.step()).params['key'],'d')

    async def test_illegal_interleaved_handoff(self):
        await self.step()
        q=self.q
        q.ctl=c=agent.Controller(lambda s: 'hold d', 'test', self.elapsed())
        # Use the controller's own call counter and include keep renewals.
        c.fn=lambda s: 'd hold w' if c.n % 8 == 1 else 'hold d'
        for i in range(18):
            self.screen=image('navy',(i*17,0,i*17+60,190))
            if i in (7,15):
                q._ctl_resume()
            a=await self.step()
            self.assertEqual(c.errors, (i+7)//8)
            if i<17:
                self.assertTrue(c.on, c.stopped)
        self.assertEqual(a.tool,'wait')
        self.assertTrue(a.params['release_inputs'])
        self.assertIsNone(q.ctl)
        self.assertFalse(self.inputs.held()['keys'] or self.inputs.held()['buttons'])
        self.assertEqual(q.mode,'ctl-release')
        self.assertEqual((await self.step()).tool,'press_key')
        self.assertNotIn('d hold w x',c.status(self.elapsed()))

    async def test_only_turns_uses_local_signal(self):
        await self.step()
        self.q.turn_hold=True
        self.q.turn_t=0
        self.q.turn_still=2
        self.screen=image('navy',(100,100,107,107))
        a=await self.step()
        self.assertEqual(a.tool,'skip')
        self.assertEqual(self.q.turn_still,0)
        self.assertLess(self.q.win_active,agent.FROZEN_EPS)

    def test_calls_expire_and_done_is_valid(self):
        c=agent.Controller(lambda s: 'd hold w','test',0.)
        view=agent.np.zeros((12,20,3),dtype='int16')
        c.call(view,None,0)
        self.assertEqual(c.errors,1)
        c.fn=lambda s: ''
        for i in range(49):
            c.call(view,None,1)
        self.assertEqual(c.errors,1)
        c.fn=lambda s:'DONE'
        c.call(view,None,2)
        self.assertEqual(c.errors,0)
        c.fn=lambda s:1/0
        c.call(view,None,3)
        self.assertEqual(c.errors,1)

    async def test_release_on_code_none(self):
        await self.step()
        self.q.ctl=agent.Controller(lambda s:'hold d+lmb 500 500','test',self.elapsed())
        await self.step()
        self.assertTrue(self.inputs.held()['keys'])
        self.q._ctl_advice('CODE: none')
        self.assertEqual((await self.step()).tool,'wait')
        self.assertFalse(self.inputs.held()['keys'] or self.inputs.held()['buttons'])

    async def test_still_positive_mouse_without_input(self):
        await self.turn('click 500 500')
        self.screen=image('navy',(220,100,260,140))
        self.last={'tool':'skip','ok':True,'frame':self.frame}
        self.q.input_end=-1.0
        self.assertEqual((await self.step()).tool,'click')

    async def test_refused_drag_unlocks(self):
        await self.step('drag 0 0 999 999')
        self.last={'tool':'drag','ok':False,'error':'rejected','frame':self.frame}
        self.assertEqual((await self.step()).tool,'press_key')
        self.assertIsNone(self.q.drag_owner)

if __name__=='__main__':
    unittest.main()

