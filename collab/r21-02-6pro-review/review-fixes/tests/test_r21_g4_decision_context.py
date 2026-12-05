#!/usr/bin/env python3
"""Hermetic delivery tests for the actual transformed R21 notebook classes.

Only the existing CPU source loader runs.  The fixtures fabricate ledger
settlements to test delivery, not visual causality or game performance.  No SDK
game, browser, model request, external asset, or GPU is used.
"""
from __future__ import annotations

import copy
from concurrent.futures import Future
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REVIEW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REVIEW / 'patches'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r21_g4_decision_context as decision
import r21_g4_freshness as freshness
from runtime_loader import cleanup, load_notebook, new_agent, observation


ACTOR_MEASUREMENTS = {}


def packet(prompt, label):
    rows = [line[len(label) + 1:] for line in prompt.splitlines() if line.startswith(label + ' ')]
    if len(rows) != 1:
        raise AssertionError((label, len(rows)))
    return json.loads(rows[0])


def record_actor_measurement(fixture, context):
    actual = packet(context, 'ACTOR_CONTEXT')
    row = dict(fixture=fixture, characters=len(context), utf8_bytes=len(context.encode()),
               isascii=context.isascii(), ui_count=len(actual['ui']),
               ui_ids=[r[0] for r in actual['ui']], event_count=len(actual['ev']),
               hard_ascii_limit=800,
               measurement_scope='executed candidate added Actor context; no tokenizer/TTFT claim')
    ACTOR_MEASUREMENTS[fixture] = row
    print('DECISION_CONTEXT_SIZE ' + json.dumps(row))


def finish_fixture(host, state='EFFECT', *, completed=True, accepted=True, command='tap Space', reason=None):
    """Use real finish(), with an explicitly synthetic input/effect settlement."""
    host.seq += 1
    host.frame += 8
    start = host.frame - 4 if accepted else None
    host.pending = dict(seq=host.seq, epoch=host.epoch, crop=host.crop,
        sent=host.frame - 8, start=start, command=command,
        ops=[dict(op='tap', key='Space', n=1)], neutral=False,
        calibration=False, representation_complete=True, action_identity=None)
    host._hashes = ({f: 'synthetic-complete-frame' for f in range(start, host.frame + 1)}
                    if start is not None else {})
    return host.finish(state, reason or 'synthetic delivery fixture only', completed, visual=9, net=3)


class DecisionContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original_root = Path(os.environ.get('GGA_TEST_SOURCE_BUNDLE', REVIEW / 'eyes-r4-fix'))
        cls.original = json.loads((original_root / 'entry.ipynb').read_bytes())
        candidate = os.environ.get('GGA_TEST_CANDIDATE')
        cls.notebook = (json.loads(Path(candidate).read_bytes()) if candidate else
                        decision.apply(freshness.apply(copy.deepcopy(cls.original))))
        cls.tmp = tempfile.TemporaryDirectory(prefix='r21-g4-decision-')
        cls.path = Path(cls.tmp.name) / 'entry.ipynb'
        cls.path.write_text(json.dumps(cls.notebook), encoding='utf-8')
        cls.ns = load_notebook(cls.path)

    @classmethod
    def tearDownClass(cls):
        cleanup(cls.ns)
        cls.tmp.cleanup()

    def setUp(self):
        self.agent, self.info = new_agent(self.ns)
        self.g = self.agent.gemma
        self.h = self.g._be_host
        self.h.crop, self.h.frame = (24, 40, 344, 280), 100
        self.h.buttons = tuple((35 + i * 65, 210 + i * 30,
                               25 + i * 65, 200 + i * 30,
                               45 + i * 65, 220 + i * 30) for i in range(14))
        self.g.prev_small = np.zeros((24, 32), np.uint8)
        self.g._plan_images = lambda el: [(el, Image.new('RGB', (320, 240)))]
        self.g._ctl_brief = lambda el: 'synthetic controller diagnostic'

    def actor_prompt(self):
        return self.g._act_prompt(self.info, 20., '', 'synthetic')

    def coach_prompt(self):
        return self.g._plan_request(self.info, 20., '')[2]

    def test_all_fourteen_candidates_keep_order_geometry_and_coordinate_contract(self):
        actor = packet(self.actor_prompt(), 'ACTOR_CONTEXT')
        coach = packet(self.coach_prompt(), 'UI_CANDIDATES')
        self.assertEqual(coach['rows'], [[i, *b] for i, b in enumerate(self.h.buttons)])
        self.assertEqual(actor['ui'], [[i, *b[:2]] for i, b in enumerate(self.h.buttons)])
        self.assertEqual(actor['ui'], [row[:3] for row in coach['rows']])
        self.assertEqual(len(actor['ui']), 14)
        self.assertEqual([row[0] for row in actor['ui']], list(range(14)))
        self.assertEqual(coach['id_base'], 0)
        self.assertEqual(coach['order'], 'CtlState.ui_buttons')
        self.assertEqual(actor['space'], 'CURRENT_CROP_0_999')
        self.assertEqual(coach['coordinate_space'], actor['space'])
        self.assertEqual(coach['crop_box_frame_px'], list(self.h.crop))
        self.assertEqual(coach['scene_epoch'], self.h.epoch)
        self.assertEqual(coach['observation_frame'], self.h.frame)
        self.assertEqual(coach['overflow'], 0)
        self.assertNotIn('UI_CANDIDATES ', self.actor_prompt())
        self.assertNotIn('FINALIZED_ACTION_EVIDENCE ', self.actor_prompt())
        self.h.buttons = self.h.buttons[:10]
        self.assertEqual(len(packet(self.actor_prompt(), 'ACTOR_CONTEXT')['ui']), 10)

    def test_recent_actor_evidence_is_repeatable_and_does_not_consume_coach(self):
        for seq in range(1, 7):
            finish_fixture(self.h, command='tap K' + str(seq))
        first = packet(self.actor_prompt(), 'ACTOR_CONTEXT')
        second = packet(self.actor_prompt(), 'ACTOR_CONTEXT')
        self.assertEqual(first, second)
        self.assertEqual([row[6] for row in first['ev']], ['tap K3', 'tap K4', 'tap K5', 'tap K6'])
        self.assertFalse(self.h._r21_coach_acked)
        coach = packet(self.coach_prompt(), 'FINALIZED_ACTION_EVIDENCE')
        self.assertEqual([row['event_id'][1] for row in coach['events']], [1, 2, 3, 4])
        self.assertEqual(coach['pending_not_shown'], 2)
        context = self.ns['_r21_actor_context'](self.g)
        self.assertEqual(self.actor_prompt().count(context), 1)
        self.assertTrue(context.isascii())
        self.assertLessEqual(len(context), 800)
        record_actor_measurement('normal_four_events_fourteen_candidates', context)

    def test_unknown_and_four_layers_survive_without_manufacturing_score(self):
        finish_fixture(self.h, 'EFFECT')
        finish_fixture(self.h, 'NO_EFFECT')
        finish_fixture(self.h, 'INSUFFICIENT_EVIDENCE')
        finish_fixture(self.h, 'NO_EFFECT', completed=False, accepted=False)
        events = packet(self.actor_prompt(), 'ACTOR_CONTEXT')['ev']
        self.assertEqual([r[0] for r in events],
                         ['EFFECT', 'NO_EFFECT', 'INSUFFICIENT_EVIDENCE', 'INSUFFICIENT_EVIDENCE'])
        self.assertFalse(events[-1][4])
        self.assertFalse(events[-1][1])
        self.assertTrue(all(r[2] == 9 for r in events))
        self.assertTrue(all(r[3] is None for r in events))
        self.assertIn('UNKNOWN/INSUFFICIENT_EVIDENCE!=NO_EFFECT', self.actor_prompt())
        self.assertIn('visual!=score;null=unknown/unshown', self.actor_prompt())
        coach = packet(self.coach_prompt(), 'FINALIZED_ACTION_EVIDENCE')['events']
        self.assertEqual([r['effect_state'] for r in coach], ['EFFECT', 'NO_EFFECT', 'UNKNOWN', 'UNKNOWN'])
        self.assertEqual([r['attributable_action_effect'] for r in coach], [r[0] for r in events])
        self.assertEqual(self.h._r21_evidence_history[-1]['attributable_action_effect'],
                         self.h.result['attributable_action_effect'])

    def test_only_exact_request_ids_ack_and_later_events_remain_pending(self):
        for _ in range(2):
            finish_fixture(self.h)
        first = self.coach_prompt()
        ticket = self.g._coach_evidence_ticket()
        self.assertEqual(packet(first, 'FINALIZED_ACTION_EVIDENCE')['events'][0]['event_id'][1], 1)
        self.assertFalse(self.h._r21_coach_acked)  # Rendering is not acceptance.
        finish_fixture(self.h)
        self.coach_prompt()  # A newer snapshot must not change the old request ticket.
        self.g._coach_evidence_accepted(ticket)
        self.g._coach_evidence_accepted(ticket)  # Idempotent acknowledgement.
        remaining = packet(self.coach_prompt(), 'FINALIZED_ACTION_EVIDENCE')['events']
        self.assertEqual([row['event_id'][1] for row in remaining], [3])
        self.assertEqual(self.h._r21_coach_acked, {(self.h.epoch, 1), (self.h.epoch, 2)})
        self.assertEqual(len(packet(self.actor_prompt(), 'ACTOR_CONTEXT')['ev']), 3)

    def test_rejected_or_unused_request_can_be_retried(self):
        finish_fixture(self.h)
        prompt = self.coach_prompt()
        ticket = self.g._coach_evidence_ticket()
        # A failed/expired request never calls the accepted hook.
        retry = self.coach_prompt()
        self.assertEqual(packet(prompt, 'FINALIZED_ACTION_EVIDENCE'),
                         packet(retry, 'FINALIZED_ACTION_EVIDENCE'))
        self.g._coach_evidence_accepted(ticket)
        self.assertEqual(packet(self.coach_prompt(), 'FINALIZED_ACTION_EVIDENCE')['events'], [])

    def prepared_future(self):
        original_start = self.ns['BACKGROUND_COACH'].start
        original_clock = self.ns['_coach_clock']
        future = Future()
        self.ns['BACKGROUND_COACH'].start = lambda request: future
        self.ns['_coach_clock'] = lambda: 100.
        self.addCleanup(setattr, self.ns['BACKGROUND_COACH'], 'start', original_start)
        self.addCleanup(self.ns.__setitem__, '_coach_clock', original_clock)
        obs = observation(400, self.info)
        request = self.g._plan_request(self.info, obs.elapsed_s, '')
        self.ns['_ctl_start_coach'](self.g, request, obs, obs.elapsed_s)
        advice = 'SCREEN: play\nLEARNED: keep separate evidence layers\nCODE: none'
        future._gga_coach_turn.add({'role': 'user', 'content': request[2]}, advice, '', 42)
        future.set_result(advice)
        return future

    def test_real_freshness_adoption_acks_only_the_rendered_events(self):
        finish_fixture(self.h)
        finish_fixture(self.h)
        future = self.prepared_future()
        finish_fixture(self.h)
        self.assertEqual(self.g.convo.messages, [])
        self.assertFalse(self.h._r21_coach_acked)
        obs = observation(404, self.info)
        self.assertTrue(self.ns['_ctl_adopt_coach'](self.g, future, obs, obs.elapsed_s))
        self.assertEqual(self.g.convo.turns, 1)
        self.assertEqual(self.h._r21_coach_acked, {(self.h.epoch, 1), (self.h.epoch, 2)})
        self.assertEqual([r['event_id'][1] for r in packet(self.coach_prompt(), 'FINALIZED_ACTION_EVIDENCE')['events']], [3])
        self.assertFalse(self.ns['_ctl_adopt_coach'](self.g, future, obs, obs.elapsed_s))

    def test_real_freshness_rejection_never_acks_or_commits(self):
        finish_fixture(self.h)
        future = self.prepared_future()
        self.h.epoch += 1
        obs = observation(404, self.info)
        self.assertFalse(self.ns['_ctl_adopt_coach'](self.g, future, obs, obs.elapsed_s))
        self.assertEqual(self.g._coach_last_decision['reason'], 'scene')
        self.assertFalse(self.h._r21_coach_acked)
        self.assertEqual(self.g.convo.messages, [])
        replay = packet(self.coach_prompt(), 'FINALIZED_ACTION_EVIDENCE')['events']
        self.assertEqual(len(replay), 1)
        self.assertFalse(replay[0]['current_scene'])

    def test_conversation_reset_replays_history_but_rejects_old_ack(self):
        finish_fixture(self.h)
        self.coach_prompt()
        old = self.g._coach_evidence_ticket()
        self.g._coach_evidence_accepted(old)
        self.assertEqual(len(self.h._r21_coach_acked), 1)
        self.ns['_ctl_reset_convo'](self.g)
        self.assertIsNone(self.g._coach_evidence_ticket())
        replay = packet(self.coach_prompt(), 'FINALIZED_ACTION_EVIDENCE')['events']
        self.assertEqual(len(replay), 1)
        self.assertFalse(self.ns['_r21_ack_coach_evidence'](self.g, old))
        self.assertFalse(self.h._r21_coach_acked)

    def test_new_ledger_rejects_old_request_even_with_reused_sequence(self):
        finish_fixture(self.h)
        self.coach_prompt()
        old = self.g._coach_evidence_ticket()
        replacement = self.ns['EvidenceLedger'](self.h.epoch)
        replacement.crop, replacement.frame = self.h.crop, self.h.frame
        self.g._be_host = replacement
        finish_fixture(replacement)
        self.assertFalse(self.ns['_r21_ack_coach_evidence'](self.g, old))
        self.assertFalse(replacement._r21_coach_acked)

    def test_history_is_detached_deduplicated_and_overflow_is_visible(self):
        result = finish_fixture(self.h)
        original_command = result['command']
        result['command'] = 'mutated caller-owned result'
        result['frame_coverage']['full'] = False
        self.assertEqual(self.h._r21_evidence_history[0]['command'], original_command)
        self.assertTrue(self.h._r21_evidence_history[0]['frame_coverage']['full'])
        self.ns['_r21_remember_evidence'](self.h)
        self.assertEqual(len(self.h._r21_evidence_history), 1)
        for _ in range(19):
            finish_fixture(self.h)
        self.assertEqual(len(self.h._r21_evidence_history), 12)
        data = packet(self.coach_prompt(), 'FINALIZED_ACTION_EVIDENCE')
        self.assertEqual(data['history_evicted_total'], 8)
        self.assertEqual(data['evicted_before_coach_ack_total'], 8)
        self.assertEqual([r['event_id'][1] for r in data['events']], [9, 10, 11, 12])
        self.assertLessEqual(len(self.h._r21_coach_acked), 12)

    def test_actor_ascii_cap_keeps_all_rows_with_long_unicode_and_diagnostics(self):
        for _ in range(4):
            finish_fixture(self.h, command='键' * 10000, reason='证' * 10000)
        # Large diagnostic extensions are deliberately not interpolated.
        self.h._r21_evidence_history[-1]['frame_coverage']['diagnostic'] = 'x' * 100000
        self.h._r21_evidence_history[-1]['score_or_progress_delta'] = {'unsupported': 'x' * 100000}
        prompt = self.actor_prompt()
        data = packet(prompt, 'ACTOR_CONTEXT')
        self.assertEqual(len(data['ev']), 4)
        self.assertEqual(len(data['ui']), 14)
        self.assertTrue(all(row[0] == 'EFFECT' for row in data['ev']))
        self.assertTrue(all(('键' * 10000).startswith(row[6]) for row in data['ev']))
        self.assertIsNone(data['ev'][-1][3])
        context = self.ns['_r21_actor_context'](self.g)
        self.assertEqual(prompt.count(context), 1)
        self.assertTrue(context.isascii())
        self.assertLessEqual(len(context), 800)
        self.assertEqual(len(context), len(context.encode('ascii')))
        # The compact Actor projection cannot shorten the Coach's complete
        # four-layer packet, field names, geometry or oldest-unacknowledged set.
        coach = packet(self.coach_prompt(), 'FINALIZED_ACTION_EVIDENCE')
        self.assertEqual(len(coach['events']), 4)
        for row in coach['events']:
            self.assertIn('frame_coverage', row)
            self.assertIn('calibration', row)
            self.assertIn('crop_box', row)
            self.assertEqual(len(row['command']), 160)
            self.assertEqual(len(row['reason']), 180)
        self.assertTrue(coach['events'][-1]['score_or_progress_not_rendered'])
        record_actor_measurement('long_unicode_four_events_fourteen_candidates', context)

    def test_actor_budget_boundary_preserves_raw_states_centers_and_exact_scalars(self):
        self.h.buttons = tuple((999, 999, 990, 990, 999, 999) for _ in range(14))
        for _ in range(4):
            finish_fixture(self.h, 'INSUFFICIENT_EVIDENCE', completed=False, accepted=False)
        maximum, maximum_context = 0, ''
        for command in ('x' * 10000, '\\' * 10000, '"' * 10000, '\x00' * 10000,
                        '\U0001f642' * 10000, '键' * 10000):
            for row in self.h._r21_evidence_history:
                row['command'] = command
                row['visual_response'] = -99999.99999
                row['score_or_progress_delta'] = -99999.99999
                row['crop_box'] = [0, 0, 1, 1]
            context = self.ns['_r21_actor_context'](self.g)
            actual = packet(self.actor_prompt(), 'ACTOR_CONTEXT')
            self.assertEqual(actual, packet(context, 'ACTOR_CONTEXT'))
            self.assertEqual(actual['ui'], [[i, 999, 999] for i in range(14)])
            self.assertEqual(len(actual['ev']), 4)
            self.assertEqual([row[0] for row in actual['ev']], ['INSUFFICIENT_EVIDENCE'] * 4)
            for row in actual['ev']:
                self.assertEqual(row[1:6], [False, -99999.99999, -99999.99999, False, False])
                self.assertTrue(command.startswith(row[6]))
            self.assertTrue(context.isascii())
            self.assertLessEqual(len(context), 800)
            if len(context) > maximum:
                maximum, maximum_context = len(context), context
        self.assertEqual(maximum, 800)  # Exercise the exact boundary, not only small examples.
        record_actor_measurement('boundary_raw_unknown_four_events_fourteen_candidates', maximum_context)

    def test_actor_unknown_or_unrenderable_fields_are_not_fabricated(self):
        finish_fixture(self.h, 'INSUFFICIENT_EVIDENCE', completed=False, accepted=False)
        stored = self.h._r21_evidence_history[-1]
        stored['attributable_action_effect'] = 'UNKNOWN'
        stored['visual_response'] = 10 ** 10000
        stored['score_or_progress_delta'] = float('inf')
        stored['input_accepted'] = None
        self.h.buttons = ((np.int64(0), np.int64(999), 0, 0, 999, 999),
                          (1000, -1, 0, 0, 999, 999))
        data = packet(self.actor_prompt(), 'ACTOR_CONTEXT')
        self.assertEqual(data['ui'], [[0, 0, 999], [1, None, None]])
        self.assertEqual(data['ev'][0][:5], ['UNKNOWN', None, None, None, False])
        self.assertEqual(stored['visual_response'], 10 ** 10000)
        self.assertEqual(stored['score_or_progress_delta'], float('inf'))

    def test_patch_requires_freshness_contract_and_preserves_other_cells(self):
        with self.assertRaisesRegex(ValueError, '_coach_evidence_ticket'):
            decision.apply(copy.deepcopy(self.original))
        stage = freshness.apply(copy.deepcopy(self.original))
        before = copy.deepcopy(stage)
        decision.apply(stage)
        for index, (a, b) in enumerate(zip(before['cells'], stage['cells'])):
            if index != 13:
                self.assertEqual(a, b, index)
        with self.assertRaisesRegex(ValueError, 'already applied'):
            decision.apply(stage)


if __name__ == '__main__':
    unittest.main(verbosity=2)
