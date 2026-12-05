"""Hermetic regressions for real Coach admission and crop release paths.

Only synthetic images, SDK-shaped observations and mocked backend responses.
No game asset, browser, model request or GPU is used.
"""
from __future__ import annotations

import copy
from concurrent.futures import Future
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest

from runtime_loader import TOOLS, cleanup, load_notebook, new_agent, observation


HERE = Path(__file__).resolve().parents[1]


class FreshnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(os.environ.get('GGA_TEST_CANDIDATE', HERE / 'eyes-r4-fix/entry.ipynb'))
        notebook = json.loads(source.read_bytes())
        if 'class CoachTurn:' not in ''.join(notebook['cells'][10]['source']):
            spec = importlib.util.spec_from_file_location('freshness_transform', HERE / 'patches/r21_g4_freshness.py')
            patch = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(patch)
            notebook = patch.apply(copy.deepcopy(notebook))
        cls.temp = tempfile.TemporaryDirectory(prefix='gga-freshness-cpu-')
        cls.candidate = Path(cls.temp.name) / 'entry.ipynb'
        cls.candidate.write_text(json.dumps(notebook), encoding='utf-8')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.ns = load_notebook(self.candidate)
        outer, self.info = new_agent(self.ns)
        self.agent = outer.gemma
        self.obs = observation(400, self.info)
        self.agent._rtc_obs = self.obs
        self.ack = []
        self.agent._coach_evidence_ticket = lambda: ('observed-evidence-1',)
        self.agent._coach_evidence_accepted = self.ack.append
        self.requests = []

        def start(request):
            future = Future()
            self.requests.append((tuple(request), future))
            return future
        self.ns['BACKGROUND_COACH'].start = start
        self.ns['_coach_clock'] = lambda: 100.0

    def tearDown(self):
        cleanup(self.ns)

    def pending(self, *, running=False):
        request = ('system', [], 'synthetic observation', 'SCREEN:', 100, 'plan', None, self.agent.convo)
        f = self.ns['_ctl_start_coach'](self.agent, request, self.obs, self.obs.elapsed_s)
        if running:
            f.set_running_or_notify_cancel()
        self.agent.pending_plan, self.agent.plan_t = f, self.obs.elapsed_s
        return f

    def complete(self, f, text='SCREEN: play\nLEARNED: synthetic rule\nCODE: none'):
        turn = f._gga_coach_turn
        turn.add({'role': 'user', 'content': 'synthetic observation'}, text, 'reasoning', 42)
        f.set_result(text)
        return text

    def adopt(self, f, frame=404, elapsed=None):
        obs = observation(frame, self.info)
        return self.ns['_ctl_adopt_coach'](self.agent, f, obs, obs.elapsed_s if elapsed is None else elapsed)

    def test_network_worker_cannot_commit_before_admission(self):
        f = self.pending(running=True)
        request = self.requests[-1][0]
        backend = self.ns['FlashNextBackend']('http://must-not-be-used.invalid', 'synthetic')
        entered, release = threading.Event(), threading.Event()

        def post(body, timeout):
            entered.set()
            if not release.wait(2):
                raise RuntimeError('test barrier timed out')
            return ({'message': {'content': 'SCREEN: play\nCODE: none'}, 'finish_reason': 'stop'},
                    {'prompt_tokens': 7, 'completion_tokens': 2})
        backend._post_full = post

        def worker():
            try:
                f.set_result(backend.generate(*request))
            except BaseException as error:
                f.set_exception(error)
        thread = threading.Thread(target=worker)
        thread.start()
        self.assertTrue(entered.wait(2))
        self.assertEqual(self.agent.convo.turns, 0)
        release.set()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertTrue(f.done())
        self.assertEqual(self.agent.convo.messages, [])
        self.assertEqual(self.agent.journal, [])
        self.assertTrue(self.adopt(f))
        self.assertEqual(self.agent.convo.turns, 1)
        self.assertEqual(len(self.agent.convo.messages), 2)
        self.assertEqual(self.ack, [('observed-evidence-1',)])
        self.assertFalse(self.adopt(f))
        self.assertEqual(self.agent.convo.turns, 1)

    def test_each_identity_mismatch_rejects_without_history_or_ack(self):
        mutations = {
            'episode': lambda g: setattr(g, '_coach_episode', g._coach_episode + 1),
            'scene': lambda g: setattr(g._be_host, 'epoch', g._be_host.epoch + 1),
            'crop': lambda g: setattr(g, 'box', (1, 2, 100, 70)),
            'controller_generation': lambda g: setattr(g, '_ctl_generation', g._ctl_generation + 1),
            'conversation': lambda g: g.convo.close(),
            'handoff_pending': lambda g: setattr(g._be_host, 'handoff', 'synthetic handoff'),
        }
        for reason, mutate in mutations.items():
            with self.subTest(reason=reason):
                self.agent._new_game()
                self.agent._rtc_obs = self.obs
                f = self.pending()
                c = self.agent.convo
                self.complete(f)
                mutate(self.agent)
                self.assertFalse(self.adopt(f))
                self.assertEqual(self.agent._coach_last_decision['reason'], reason)
                self.assertEqual(c.messages, [])
                self.assertEqual(self.agent.journal, [])
                self.assertEqual(self.ack, [])

    def test_age_checks_use_existing_75_seconds_and_monotone_source_frame(self):
        f = self.pending()
        self.complete(f)
        self.assertEqual(self.ns['COACH_STALE_S'], 75.0)
        ok, why = self.ns['_coach_admit'](self.agent, f, observation(1900, self.info), 95.0)
        self.assertTrue(ok, why)
        ok, why = self.ns['_coach_admit'](self.agent, f, observation(1904, self.info), 95.2)
        self.assertEqual((ok, why), (False, 'age'))
        ok, why = self.ns['_coach_admit'](self.agent, f, observation(396, self.info), 20.2)
        self.assertEqual((ok, why), (False, 'source_frame_reversed'))
        self.ns['_coach_clock'] = lambda: 176.0
        self.assertFalse(self.adopt(f))
        self.assertEqual(self.agent.convo.turns, 0)

    def test_new_source_frame_with_identical_pixels_is_accepted_by_real_step(self):
        # The source frame really passes through the production observation
        # path before dispatch; the next frame has the same bytes, not no frame.
        self.agent._step(self.obs, TOOLS)
        f = self.pending()
        self.complete(f, 'SCREEN: playing\nCODE:\ndef control(s):\n    return "hold ArrowRight"')
        newer = observation(404, self.info)
        self.assertEqual(self.obs.image, newer.image)
        self.agent._step(newer, TOOLS)
        self.assertTrue(self.agent._coach_last_decision['accepted'], self.agent._coach_last_decision)
        self.assertEqual(self.agent._coach_last_decision['source_frame'], 400)
        self.assertEqual(self.agent._coach_last_decision['frame'], 404)
        self.assertEqual(self.agent.convo.turns, 1)
        self.assertEqual(len(self.ack), 1)

    def test_trim_invalidates_inflight_turn_without_overwriting_trimmed_history(self):
        c = self.agent.convo
        for i in range(5):
            c.add({'role': 'user', 'content': str(i)}, 'SCREEN: old', '', 45000)
        f = self.pending()
        self.agent._convo_trim(self.info, 20.0)
        trimmed = c.snapshot()
        self.complete(f)
        self.assertFalse(self.adopt(f))
        self.assertEqual(self.agent._coach_last_decision['reason'], 'conversation')
        self.assertEqual(c.snapshot(), trimmed)
        self.assertEqual(c.trims, 1)
        self.assertEqual(len(c.messages), 6)
        fresh = self.pending()
        self.complete(fresh, 'SCREEN: current revision\nCODE: none')
        self.assertTrue(self.adopt(fresh))
        self.assertEqual(len(c.messages), 8)
        self.assertEqual(c.messages[-1]['content'], 'SCREEN: current revision\nCODE: none')
        self.assertEqual(self.ack, [('observed-evidence-1',)])

    def test_late_error_cannot_mark_a_new_context_for_trim(self):
        f = self.pending()
        c = self.agent.convo
        c.tokens = 13
        f._gga_coach_turn.mark_error()
        f.set_exception(RuntimeError('synthetic error'))
        self.assertEqual(c.tokens, 13)
        self.agent._be_host.epoch += 1
        self.assertFalse(self.adopt(f))
        self.assertEqual(c.tokens, 13)
        self.assertEqual(self.ack, [])

    def test_current_error_retains_context_length_recovery(self):
        f = self.pending()
        f._gga_coach_turn.mark_error()
        f.set_exception(RuntimeError('synthetic error'))
        self.assertFalse(self.adopt(f))
        self.assertEqual(self.agent.convo.tokens, 10 ** 9)
        self.assertEqual(self.agent.convo.messages, [])
        self.assertEqual(self.ack, [])

    def test_same_grid_handoff_drains_without_releasing_singleflight_slot(self):
        f = self.pending(running=True)
        old = self.agent.convo
        self.ns['_ctl_handoff_coach'](self.agent, 20.0)
        self.assertIs(self.agent.pending_plan, f)
        self.assertFalse(f.cancelled())
        self.assertTrue(f._gga_discard_after_handoff)
        self.complete(f)
        self.assertFalse(self.adopt(f))
        self.assertEqual(old.messages, [])
        self.assertEqual(self.agent.convo.messages, [])
        self.assertEqual(len(self.requests), 1)

    def test_prior_grid_handoff_retires_pending_advice(self):
        f = self.pending(running=True)
        self.agent._rtc_obs = observation(404, self.info)
        self.ns['_ctl_handoff_coach'](self.agent, 20.2)
        self.assertIsNone(self.agent.pending_plan)
        self.complete(f)
        self.assertFalse(self.adopt(f))
        self.assertEqual(self.agent.convo.messages, [])
        self.assertEqual(len(self.requests), 1)

    def test_missing_ticket_same_grid_retains_transport_without_commit_or_ack(self):
        class Token:
            cancelled = False

            def cancel(self):
                self.cancelled = True

        g = self.agent
        f, token = Future(), Token()
        f.set_running_or_notify_cancel()
        f._gga_issued_frame = self.obs.frame
        f._gga_rtc_token = token
        g.pending_plan, g.plan_t = f, self.obs.elapsed_s
        self.ns['BACKGROUND_COACH'].current = f
        self.ns['BACKGROUND_COACH'].rtc_token = token
        old = g.convo
        g._be_host.handoff = 'synthetic same-grid handoff'
        release, _ = g._be_release(112, 80, self.obs.elapsed_s, 'synthetic')
        self.assertEqual(release.tool, 'wait')
        self.assertFalse(token.cancelled)
        self.assertIs(g.pending_plan, f)
        self.assertTrue(f._gga_discard_after_handoff)
        self.assertEqual(f._gga_handoff_admission, (False, 'missing_ticket'))
        self.assertEqual(self.requests, [])
        f.set_result('SCREEN: old unowned reply\nCODE:\ndef control(s):\n    return "tap ArrowDown"')
        self.assertFalse(self.adopt(f))
        self.assertEqual(old.messages, [])
        self.assertEqual(g.convo.messages, [])
        self.assertIsNone(g.ctl)
        self.assertEqual(self.ack, [])
        self.assertEqual(self.requests, [])

    def test_same_frame_old_episode_collision_drains_but_never_adopts(self):
        f = self.pending(running=True)
        old = self.agent.convo
        self.agent._coach_episode += 1
        self.ns['_ctl_handoff_coach'](self.agent, 20.0)
        self.assertIs(self.agent.pending_plan, f)
        self.assertFalse(f.cancelled())
        self.assertTrue(f._gga_discard_after_handoff)
        self.assertEqual(f._gga_handoff_admission, (False, 'episode'))
        self.complete(f)
        self.assertFalse(self.adopt(f))
        self.assertEqual(old.messages, [])
        self.assertEqual(self.agent.convo.messages, [])
        self.assertEqual(self.ack, [])
        self.assertEqual(len(self.requests), 1)

    def test_crop_change_protects_finite_program_then_releases_before_control(self):
        g = self.agent
        g.box = g.fbox = (0, 0, 112, 80)
        g._ctl_advice('CODE:\ndef control(s):\n    return "hold ArrowRight"')
        calls = []
        g.ctl.fn = lambda state: calls.append(state) or 'hold ArrowRight'

        def recrop(frame, width, height):
            g.box = g.fbox = (8, 4, 104, 76)
        g._update_crop = recrop
        finite = observation(404, self.info, left=.2,
            program=({'start_frame': 400, 'end_frame': 408, 'keys': ['ArrowRight'],
                      'buttons': [], 'x': 56, 'y': 40},))
        first, _ = g._step(finite, TOOLS)
        self.assertEqual(first.tool, 'skip')
        self.assertTrue(g._be_host.handoff)
        self.assertEqual(calls, [])
        second, _ = g._step(observation(408, self.info), TOOLS)
        self.assertEqual(second.tool, 'wait')
        self.assertTrue(second.arguments['release_inputs'])
        self.assertIsNone(g.ctl)
        self.assertEqual(calls, [])

    def test_coach_keep_cannot_rebind_old_fixed_coordinates(self):
        g = self.agent
        g.box = g.fbox = (0, 0, 112, 80)
        g._ctl_advice('CODE:\ndef control(s):\n    return "click 500 500"')
        g.box = g.fbox = (10, 5, 102, 75)
        g._ctl_advice('CODE: keep')
        self.assertIsNone(g.ctl)

    def test_controller_explicit_epoch_expires_but_pixel_scene_serial_does_not(self):
        g = self.agent
        g._ctl_advice('CODE:\ndef control(s):\n    return "hold ArrowRight"')
        g._be_host.epoch += 1
        g._coach_scene_serial += 1
        self.assertFalse(self.ns['_ctl_context_guard'](g, self.obs, 20.0))
        newer = observation(404, dict(self.info, reset_epoch=1))
        g._rtc_obs = newer
        self.assertTrue(self.ns['_ctl_context_guard'](g, newer, newer.elapsed_s))
        self.assertTrue(g._be_host.handoff)

    def test_advice_application_failure_is_recorded_and_never_reapplied_or_acked(self):
        f = self.pending()
        self.complete(f)
        calls = []

        def fail_after_entry(text, elapsed):
            calls.append(text)
            raise ValueError('synthetic consumer failure')
        self.agent._read_advice = fail_after_entry
        self.assertFalse(self.adopt(f))
        decision = self.agent._coach_last_decision
        self.assertEqual(decision['reason'], 'advice_error')
        self.assertTrue(decision['history_committed'])
        self.assertEqual(self.agent.convo.turns, 1)
        self.assertEqual(self.ack, [])
        self.assertFalse(self.adopt(f))
        self.assertEqual(self.agent._coach_last_decision['reason'], 'already_adopted')
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.agent.convo.turns, 1)

    def test_transform_changes_only_owned_cells_and_rejects_double_application(self):
        spec = importlib.util.spec_from_file_location('freshness_transform_again', HERE / 'patches/r21_g4_freshness.py')
        patch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(patch)
        original = json.loads((HERE / 'eyes-r4-fix/entry.ipynb').read_bytes())
        changed = patch.apply(copy.deepcopy(original))
        self.assertEqual([i for i, (a, b) in enumerate(zip(original['cells'], changed['cells'])) if a != b], [10, 13])
        with self.assertRaises(ValueError):
            patch.apply(changed)


if __name__ == '__main__':
    unittest.main(verbosity=2)
