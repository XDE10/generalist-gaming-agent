import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import agent


def reply(text, prompt, cached, completion, finish='stop'):
    return (dict(message={'content': text}, finish_reason=finish),
            dict(prompt_tokens=prompt, prompt_tokens_details={'cached_tokens': cached},
                 completion_tokens=completion))


class CoachTests(unittest.TestCase):
    def setUp(self):
        self.stats = {k: 0 for k in agent.COACH_STATS}
        self.enterContext(patch.object(agent, 'COACH_STATS', self.stats))
        self.backend = agent.FlashNextBackend('http://unused', 'test')
        self.post = self.enterContext(patch.object(self.backend, '_post_full'))
        self.convo = agent.CoachConvo()

    def plan(self):
        return self.backend.generate('', [], 'now', 'SCREEN:', 1000, 'plan', convo=self.convo)

    def test_resume_then_fallback_charges_each_request_once(self):
        self.post.side_effect = [reply('analysis', 1100, 1000, 10, 'length'),
                                 reply('partial', 1500, 1100, 20, 'length'),
                                 reply('SCREEN: ready', 1300, 1000, 30)]
        self.assertEqual(self.plan(), 'SCREEN: ready')
        self.assertEqual((self.stats['calls'], self.stats['http_requests']), (1, 3))
        self.assertEqual((self.stats['prompt_tokens'], self.stats['cached_tokens'],
                          self.stats['completion_tokens']), (3900, 3100, 60))
        self.assertEqual((self.convo.turns, self.convo.tokens), (1, 1330))

    def test_failed_resume_counts_attempt_but_no_invented_usage(self):
        self.post.side_effect = [reply('analysis', 100, 0, 8, 'length'), TimeoutError(),
                                 reply('SCREEN: ready', 120, 80, 4)]
        self.plan()
        self.assertEqual((self.stats['http_requests'], self.stats['errors']), (3, 1))
        self.assertEqual((self.stats['prompt_tokens'], self.stats['completion_tokens']), (220, 12))

    def test_reset_during_request_charges_reply_but_skips_resume(self):
        q = agent.QwenAgent()
        self.convo = q.convo

        def finish(*args):
            q.reset_game()
            return reply('analysis', 100, 80, 8, 'length')

        self.post.side_effect = finish
        self.assertEqual(self.plan(), '')
        self.assertEqual(self.plan(), '')  # a queued call on the old conversation
        self.assertEqual((self.stats['calls'], self.stats['http_requests']), (1, 1))
        self.assertEqual((self.stats['prompt_tokens'], self.stats['completion_tokens']), (100, 8))
        self.assertEqual((self.convo.turns, q.convo.turns), (0, 0))
        self.assertFalse(q.convo.abandoned)

    def test_abandoned_resume_skips_fallback(self):
        def finish(*args):
            self.convo.abandoned = self.post.call_count == 2
            return reply('unfinished', 20, 10, 5, 'length')

        self.post.side_effect = finish
        self.assertEqual(self.plan(), '')
        self.assertEqual((self.stats['http_requests'], self.stats['fallbacks']), (2, 0))

    @patch.object(agent, 'CONVO_THINK_IN_CONTENT', False)
    def test_abandoned_format_error_does_not_retry_or_change_next_game(self):
        self.convo.add({'role': 'user', 'content': 'before'}, 'SCREEN: start', 'think', 60)

        def reject(*args):
            self.convo.abandoned = True
            raise HTTPError('', 422, 'unsupported', {}, None)

        self.post.side_effect = reject
        self.assertEqual(self.plan(), '')
        self.assertFalse(agent.CONVO_THINK_IN_CONTENT)
        self.assertEqual((self.stats['http_requests'], self.stats['errors']), (1, 1))

    def test_stateless_fallback_excludes_actor(self):
        self.post.side_effect = [reply('', 10, 2, 4), reply('SCREEN: ready', 12, 5, 6),
                                 reply('tap a', 30, 20, 3)]
        for mode in ('plan', 'line'):
            self.backend.generate('', [], 'now', '', 1000, mode)
        self.assertEqual((self.stats['calls'], self.stats['http_requests']), (1, 2))
        self.assertEqual((self.stats['prompt_tokens'], self.stats['cached_tokens'],
                          self.stats['completion_tokens']), (22, 7, 10))

    @patch.object(agent, 'CONVO_THINK_IN_CONTENT', False)
    def test_retry_changes_reasoning_format_without_adding_a_turn(self):
        self.convo.add({'role': 'user', 'content': 'before'}, 'SCREEN: start', 'think', 60)
        self.post.side_effect = [HTTPError('', 422, 'unsupported', {}, None),
                                 reply('SCREEN: ready', 120, 80, 4)]
        self.plan()
        self.assertEqual((self.stats['calls'], self.stats['http_requests'], self.stats['errors']), (1, 2, 1))
        self.assertEqual((self.convo.turns, self.convo.tokens), (2, 124))

    def test_trim_keeps_only_dropped_replies_in_summary_and_matching_captions(self):
        q = agent.QwenAgent()
        for t in range(1, 6):
            text = (f'Game time: {t}\nThe screen changed completely at t={t}s. The FIRST image ...'
                    '\nScreenshots: NOW, then a CHANGES image.')
            user = {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': str(t)}},
                                                {'type': 'text', 'text': text}]}
            out = f'SCREEN: turn {t}\nSCORE: 999'
            q.convo.add(user, out, '', agent.CONVO_TRIM_AT)
            if t != 4:  # no journal entry for this turn
                q._read_advice(out, t)
        q.prev_small = agent.np.zeros((6, 6))
        q._plan_images = lambda el: [(el, None)]
        q._ctl_brief = lambda el: ''
        system, _, prompt, *_ = q._plan_request({}, 6, '')
        self.assertIn('unverified model estimates', system)
        self.assertNotIn('999', prompt)
        first, second, last = [m['content'] for m in q.convo.messages[::2]]
        head = first[-1]['text']
        self.assertIn('SCREEN: turn 2', head)
        self.assertNotIn('SCREEN: turn 3', head)
        self.assertNotIn('999', head)
        for content in (first, second):
            self.assertEqual([p['type'] for p in content], ['text'])
            self.assertNotRegex(content[0]['text'], 'Screenshots:|FIRST image')
        self.assertEqual(last, user['content'])
