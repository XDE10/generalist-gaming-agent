"""Run after tests/test_pipeline.py using the same local SDK and mocked browser."""
import io
from types import SimpleNamespace
import unittest
import test_pipeline as old
import agent
from PIL import Image, ImageDraw


class TestWindow(unittest.IsolatedAsyncioTestCase):
    setUp = old.InputTests.setUp
    frame = 0
    frame_limit = None
    viewport = old.InputTests.viewport
    episode_frame = old.InputTests.episode_frame
    elapsed = old.InputTests.elapsed
    run_frames = old.InputTests.run_frames
    obs = old.InputTests.obs
    step = old.InputTests.step
    turn = old.InputTests.turn

    async def program(self, text, delay=4):
        # Use a fixed viewport in the timing fixtures. Crop invalidation is tested separately.
        self.enterContext(old.patch.object(agent, 'CROP', False))
        self.plan = await self.turn(text)
        self.a = await self.step(delay=delay)
        self.apply = self.last['frame']
        self.last['run_frame'] = self.apply - 2
        self.ends = [k['end_frame'] for k in self.inputs.program() if k['keys'] or k['buttons']]
        await self.step()
        return self.a

    async def settled(self):
        for _ in range(32):
            if self.plan.called:
                break
            self.assertEqual((await self.step()).tool, 'skip')
        self.plan.assert_called_once()
        self.assertIsNone(self.q.turn_window)
        self.result = self.q.effect_receipt
        self.assertEqual(self.result['outcome'], 'UNKNOWN')
        return self.plan.call_args.args[0]

    async def test_apply_release_order_and_one_shot(self):
        a = await self.program('drag 200 500 810 500', 12)
        self.assertEqual(a.tool, 'drag')
        self.screen = old.image('navy', (80, 104, 114, 136))
        req = await self.settled()
        r = self.result
        self.assertEqual(r['apply'], self.apply)
        self.assertEqual(r['release'], max(self.ends))
        self.assertLess(r['release'], r['near'])
        self.assertLess(r['near'], r['observed'])
        self.assertEqual(r['reason'], 'window')
        self.assertIn('outcome UNKNOWN', req[2])
        self.page.mouse.up.assert_awaited_once_with(button='left')
        self.assertIn('effect UNKNOWN', self.q._plan_request(self.info, self.elapsed(), '')[2])

    async def test_click_never_infers_displacement(self):
        await self.program('click 220 370')
        self.screen = old.image('navy', (86, 70, 122, 109))
        await self.settled()
        self.assertEqual(self.result['release'], max(self.ends))
        self.assertGreater(self.result['src'], 0)
        self.assertEqual(self.result['delta'], 'UNKNOWN')

    async def test_multiaction_only_bundle(self):
        a = await self.program('drag 200 500 800 500; click 500 500')
        self.assertEqual(a.tool, 'sequence')
        await self.settled()
        self.assertEqual(self.result['reason'], 'window')
        self.assertEqual(self.result['release'], max(self.ends))
        self.assertEqual(self.result['src'], 'UNKNOWN')
        self.assertEqual(self.result['delta'], 'UNKNOWN')

    async def test_intervening_order(self):
        await self.program('click 220 370')
        self.last['tool'] = 'click'
        req = await self.settled()
        self.assertEqual(self.result['reason'], 'intervened')
        self.assertNotIn('CHANGES image', req[2])
        self.assertNotIn('Nothing changed', req[2])

    async def test_consumed_seq(self):
        await self.program('click 220 370')
        self.q.turn_moves += 1
        await self.settled()
        self.assertEqual(self.result['reason'], 'unverified')

    async def test_bad_receipts(self):
        q = self.q
        for error in (dict(dropped=[{'code':'input_failed'}]), dict(replaced={'tool':'hold'}),
                      dict(notice='transport'), dict(ok=False), dict(frame=12), dict(tool='wait')):
            q.turn_window = dict(seq=q.turn_moves, tool='click', box=(q.box,q.fbox,480,240))
            rec = dict(tool='click', ok=True, frame=self.frame)
            rec.update(error)
            q._observe_turn(self.obs(), rec, 480,240)
            self.assertIn('reason', q.turn_window)
            self.assertNotIn('before', q.turn_window)

    async def test_moving_deadline(self):
        await self.program('click 220 370')
        for i in range(30):
            self.screen = old.image('navy', (50+8*i, 80, 96+8*i, 114))
            await self.step()
            if self.plan.called:
                break
        self.plan.assert_called_once()
        self.assertEqual(self.q.effect_receipt['reason'], 'still-moving')
        self.assertEqual(self.q.effect_receipt['delta'], 'UNKNOWN')

    async def test_no_old_slot(self):
        await self.program('click 220 370')
        self.screen = old.image('navy', (90, 72, 121, 107))
        self.q.frames.clear()
        req = await self.settled()
        self.assertEqual(len(req[1]), 1)
        self.assertNotIn('CHANGES image', req[2])

    async def test_restart_forgets(self):
        await self.program('click 220 370')
        self.q.reset_game()
        self.assertIsNone(self.q.turn_window)
        self.assertIsNone(self.q.effect_receipt)

    async def test_wrong_crop(self):
        await self.program('click 220 370')
        self.q.turn_window['box'] = (None,None,324,543)
        await self.settled()
        self.assertEqual(self.result['reason'], 'unverified')

    async def test_skip_only_cannot_be_success(self):
        await self.program('click 220 370')
        await self.settled()
        self.assertEqual(self.result['src'], 0)
        self.assertEqual(self.result['delta'], 'UNKNOWN')

    async def test_drag_apparent_vector(self):
        def scene(x):
            data = io.BytesIO()
            im = Image.new('RGB', self.viewport, 'navy')
            ImageDraw.Draw(im).ellipse((x-4,116,x+4,124), fill='white')
            im.save(data,'JPEG', quality=90)
            return data.getvalue()
        self.screen = scene(96)
        await self.program('drag 200 500 810 500')
        self.screen = scene(200)
        req = await self.settled()
        self.assertEqual(self.result['delta'], [104,0])
        self.assertNotEqual(self.result['grid_delta'], self.result['delta'])
        self.assertIn('grid displacement', req[2])
