"""Exercise the actual SDK input timeline with a simulated page and deterministic model replies."""
import io
import unittest
from concurrent.futures import Future
from unittest.mock import AsyncMock, patch

from PIL import Image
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

    async def test_turn_rechecks_click_after_scroll_before_requesting_another_plan(self):
        plan = await self.turn('scroll 0 0 100; click 500 500')
        # A slow first reply must not start a new plan before the tail is resolved.
        self.assertEqual((await self.step(delay=5 * lockstep.FPS)).tool, 'scroll')
        self.screen = image('navy', (222, 102, 258, 138))
        self.assertEqual((await self.step()).tool, 'skip')
        plan.assert_not_called()
        self.page.mouse.down.assert_not_awaited()
        self.assertIn('Withheld', self.q.plan_feedback)

    async def test_expired_controller_cannot_dispatch_a_queued_click(self):
        await self.step()
        self.q._ctl_advice("CODE:\ndef control(s):\n    return 'scroll 0 0 100; click 500 500'")
        self.q.ctl.renewed = self.elapsed() - agent.CTL_MAX_S
        self.assertEqual((await self.step()).tool, 'scroll')
        self.assertEqual((await self.step()).tool, 'press_key')
        self.assertFalse(self.q.ctl.on)
        self.page.mouse.down.assert_not_awaited()

    async def test_new_turn_replaces_the_unsent_actor_tail(self):
        await self.step('scroll 0 0 100; click 500 500')
        self.q._turn_advice({'MODE': 'turns', 'ACT': 'drag 0 0 300 300'})
        self.assertEqual((await self.step()).tool, 'drag')
        self.assertEqual(self.q.mode, 'turn')

    async def test_crop_change_rejects_pending_controller(self):
        self.available.return_value = True
        reply = Future()
        self.enterContext(patch.object(agent.BACKGROUND_COACH, 'start', return_value=reply))
        await self.step()
        reply.set_result("MODE: live\nCODE:\ndef control(s):\n    return 'click 500 500'")
        self.q._update_crop = lambda *_: None
        self.q.box = self.q.fbox = (100, 50, 300, 150)
        self.assertEqual((await self.step()).tool, 'press_key')
        self.assertIsNone(self.q.ctl)
        self.assertIn('not executed', self.q.plan_feedback)

    async def test_other_program_dropped_does_not_cancel_accepted_scroll(self):
        await self.step('hold ArrowLeft')
        await self.inputs.drop('input_failed', RuntimeError('sequence failed'))
        drops, self.inputs.drops = self.inputs.drops, []
        self.assertEqual(drops[0]['tool'], 'sequence')
        self.assertEqual((await self.step('scroll 0 0 100; click 500 500')).tool, 'scroll')
        self.last['dropped'] = drops
        self.assertEqual((await self.step()).tool, 'click')
        self.page.mouse.wheel.assert_awaited_once_with(0, 100)
        self.page.mouse.down.assert_awaited_once_with(button='left')

    async def test_turn_waits_for_actual_drag_end_and_settle_before_replanning(self):
        plan = await self.turn('drag 0 0 999 999')
        self.assertEqual((await self.step()).tool, 'drag')
        settled = self.elapsed() + self.obs().program_left_s + agent.TURN_SETTLE_S
        while self.elapsed() < settled - 1e-6:
            self.assertEqual((await self.step()).tool, 'skip')
            self.assertNotIn('replaced', self.last)
            plan.assert_not_called()
        self.page.mouse.up.assert_awaited_once_with(button='left')
        await self.step()
        plan.assert_called_once()

    async def test_native_drag_finishes_before_controller(self):
        drag = await self.step('drag 0 0 999 999')
        self.assertEqual(drag.tool, 'drag')
        self.assertEqual(drag.params, dict(x=0, y=0, x2=479, y2=239))
        self.q._ctl_advice("CODE:\ndef control(s):\n    return 'tap e'")
        for _ in range(12):
            action = await self.step()
            self.assertNotIn('replaced', self.last)
            if action.tool != 'skip':
                break
        self.assertEqual(self.q.mode, 'ctl')
        self.assertEqual(self.inputs.held()['pointer'], [479, 239])
        self.page.mouse.up.assert_awaited_once_with(button='left')
        self.assertGreater(self.obs().program[-1]['end_frame'], self.frame + lockstep.CADENCE)

    async def test_timed_prefix_then_immediate_reversal(self):
        await self.step('hold ArrowLeft 600; hold ArrowRight')
        for _ in range(3):
            self.assertEqual((await self.step()).tool, 'skip')
        self.assertEqual(self.inputs.held()['keys'], ['ArrowRight'])
        self.assertEqual((await self.step('hold ArrowLeft')).tool, 'sequence')
        self.assertEqual(self.inputs.held()['keys'], ['ArrowLeft'])

    async def test_wheels_run_in_order_and_log_only_the_sent_fragment(self):
        await self.step('tap a; scroll 999 0 200; scroll 0 999 -100; click 500 500')
        self.assertEqual(self.q.log[-1]['cmd'], 'tap a')
        self.q.box = (100, 100, 200, 200)
        self.q._update_crop = lambda *_: None
        self.assertEqual((await self.step()).params, dict(x=479, y=0, dy=200))
        self.assertEqual((await self.step()).params, dict(x=0, y=239, dy=-100))
        self.assertEqual((await self.step()).params, dict(x=240, y=120))
        self.assertEqual(self.page.mouse.wheel.await_count, 2)
        self.assertEqual(self.generate.call_count, 1)
        self.assertEqual([e['cmd'] for e in self.q.log], ['tap a', 'scroll 999 0 200',
                                                         'scroll 0 999 -100', 'click 500 500'])

    async def test_scene_change_invalidates_tail(self):
        await self.step('tap a; scroll 999 0 200')
        self.screen = image('white')
        self.assertEqual((await self.step()).tool, 'press_key')
        self.page.mouse.wheel.assert_not_awaited()

    async def test_refused_prefix_invalidates_tail(self):
        await self.step('tap a; scroll 999 0 200')
        self.last.update(ok=False, error='refused')
        self.assertEqual((await self.step()).tool, 'press_key')
        self.page.mouse.wheel.assert_not_awaited()

    def test_ready_model_owns_the_first_frame(self):
        self.info['controls'] = 'Press Enter to start'
        self.assertEqual(self.outer.step(self.obs(), self.tools).params, {'key': 'e'})
        self.generate.assert_called_once()

    def test_new_game_after_one_observation_starts_cleanly(self):
        self.outer.step(self.obs(), self.tools)
        self.outer.gemma.notes = 'old game'
        # The SDK reuses the agent. Same elapsed time and an empty receipt means a new game.
        self.outer.step(self.obs(), self.tools)
        self.assertEqual(self.outer.steps, 1)
        self.assertEqual(self.outer.gemma.notes, '')
        self.assertEqual(self.generate.call_count, 2)

    def test_warmup_without_documented_key_sends_no_probe(self):
        self.ready.return_value = False
        self.assertEqual(self.outer.step(self.obs(), self.tools).tool, 'skip')
        self.generate.assert_not_called()

    def test_warmup_probe_only_once_and_only_if_documented(self):
        self.ready.return_value = False
        self.info['controls'] = 'Press Enter to start'
        self.assertEqual(self.outer.step(self.obs(), self.tools).params, {'key': 'Enter'})
        self.frame += lockstep.CADENCE
        self.assertEqual(self.outer.step(self.obs(), self.tools).tool, 'skip')
        self.generate.assert_not_called()

    def test_step_limit_preserves_whole_actions_and_the_release(self):
        self.q.table = agent.ToolTable(self.tools)
        self.q.table.max_steps = 5
        act = self.q._send(agent.parse_program('tap a; drag 0 0 500 500'), 480, 240, 0, None)
        self.assertEqual(len(act.params['steps']), 3)
        self.assertFalse(act.params['steps'][-1]['keys'])
        self.assertEqual(self.q.log[-1]['cmd'], 'tap a (1 omitted)')
