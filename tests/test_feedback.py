"""Regression tests with synthetic screens. No server or game assets required."""
import unittest

import numpy as np

import agent


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.q = q = agent.QwenAgent()
        q.plan_t = 1.0
        q.last_elapsed = 5.0
        q.coach_reply_can_act = True
        q.ctl_vnow = np.zeros((100, 200, 3), dtype=np.int16)
        q.plan_view = (q.box, q.ctl_vnow.copy())

    def test_old_crop_or_delayed_turn_cannot_replay_on_new_scene(self):
        q = self.q
        ops = agent.parse_program('drag 800 500 150 500')
        q.box = (10, 0, 210, 100)
        self.assertEqual(q._check_turn(ops), [])
        q.box = None
        q.last_elapsed += agent.COACH_STALE_S
        self.assertEqual(q._check_turn(ops), [])
        q.last_elapsed = 6.0
        q.coach_reply_can_act = False
        self.assertEqual(q._check_turn(ops), [])

    def test_stale_target_does_not_cancel_a_separate_drag(self):
        q = self.q
        ops = agent.parse_program('drag 0 0 500 155; drag 495 445 850 530; click 135 155')
        q.ctl_vnow[-10:] = 200  # movement elsewhere
        q.input_end = 2.0
        self.assertEqual(q._check_turn(ops), ops)
        q.ctl_vnow[10:20, 95:105] = 200
        self.assertEqual(q._check_turn(ops), ops[1:])
        self.assertIn('Withheld 1 of 3', q.plan_feedback)
        q.ctl_vnow[:6, :6] = 200
        self.assertEqual(q._check_turn(agent.parse_program('click 0 0; tap Enter')), [])

    def test_animation_without_an_intervening_program_does_not_cancel_a_turn(self):
        q = self.q
        ops = agent.parse_program('click 0 0')
        q.ctl_vnow[:6, :6] = 200
        self.assertEqual(q._check_turn(ops), ops)
        q.input_end = q.plan_t
        self.assertEqual(q._check_turn(ops), [])

    def test_discarded_reply_does_not_install_code_or_advice(self):
        q = self.q
        q._read_advice("PLAN: old\nMODE: turns\nACT: click 0 0\nCODE:\ndef control(s): return 'tap a'",
                       1.0, allow_actions=False)
        self.assertIsNone(q.ctl)
        self.assertIsNone(q.turn_ops)
        self.assertFalse(q.notes or q.journal)
        self.assertIn('not executed', q.plan_feedback)

    def test_receipts_keep_the_previous_program_and_prevent_false_repeats(self):
        q = self.q
        q.mode = 'act'
        ops = agent.parse_program('tap a')
        q._send(ops, 200, 100, 0, 'board')
        q._settle_input({'ok': True}, 0.2)
        old = q.run_entry
        old.update(change=0.5, active=0.5)
        for receipt in ({'ok': False}, {'notice': 'invalid'}, {'ok': True, 'tool': 'skip'}):
            q._send(ops, 200, 100, 1, 'board')
            q._settle_input(receipt, 1.2)
            self.assertIs(q.run_entry, old)
            self.assertIsNone(q.log[-1]['ops'])
        self.assertEqual(q._last_good(), ops)
        q._send(ops, 200, 100, 2, 'board')
        q._settle_input({'ok': True, 'replaced': {'tool': 'sequence'}}, 2.2)
        self.assertIsNot(q.run_entry, old)
        self.assertIn('interrupted', q._log_text(8))
        self.assertIsNone(q._last_good())
        q._settle_input({'dropped': [{'code': 'input'}]}, 2.4)
        self.assertIsNone(q.run_entry)
        self.assertIn('dropped', q._log_text(8))

    def test_controller_trial_remembers_an_early_failure(self):
        samples = [(t, self.q.ctl_vnow) for t in range(3)]
        self.assertIn('unreadable', agent.ctl_trial(lambda s: 'd hold w' if not s.n else 'tap a',
                                                    '', samples, None))
        self.assertEqual(agent.ctl_trial(lambda s: '', '', samples, None), '')

    def test_repeated_cycle_requests_progress_check_without_stopping_play(self):
        c = agent.Controller(lambda s: 'tap a' if s.n % 2 else 'tap b', '', 0)
        for t in range(6):
            c.call(self.q.ctl_vnow, None, t)
        self.assertIn('Last 2 command(s) repeated', c.status(6))
        self.assertTrue(c.on)

    def test_stale_pointer_move_is_never_an_actor_fallback(self):
        q = self.q
        q.mode = 'act'
        q._send(agent.parse_program('click 100 100'), 200, 100, 0, 'board')
        q._settle_input({'ok': True}, 0.2)
        q.run_entry.update(change=0.5, active=0.5)
        self.assertIsNone(q._last_good())

    def test_intermittent_bad_commands_cannot_reset_the_error_limit(self):
        q = self.q
        q.ctl = agent.Controller(lambda s: 'd hold w' if s.n % 8 == 7 else 'hold w', '', 0.0)
        for i in range(8 * agent.CTL_MAX_ERR):
            self.assertIsNotNone(q.ctl)
            q.ctl_vnow = np.full_like(q.ctl_vnow, 80 * (i % 2))
            q._ctl_step(None, i / 5, 0.01, '', 200, 100, 'board')
        self.assertIsNone(q.ctl)
        self.assertIn('unreadable command', q.ctl_note)
