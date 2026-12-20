import unittest
from types import SimpleNamespace

import agent


class HistoryTests(unittest.TestCase):
    def test_wait_for_effect_or_replacement(self):
        history = agent.PlayHistory()
        def tick(frame, **receipt):
            return SimpleNamespace(frame=frame, elapsed_s=frame/20, image=b'jpeg',
                                   last_action=receipt, program_left_s=.8)

        for loss in ('notice', 'dropped', 'replaced', 'complete'):
            action = dict(source='Actor', tool='sequence', ack='accepted', start=12, commit=.8)
            history.actor_window(None, action, tick(12), False, None)
            history.actor_window(action, None, tick(16), False, None)
            self.assertNotIn('after', action)
            frame = 28 if loss == 'complete' else 20
            history.actor_window(action, {'tool': 'wait'}, tick(frame, **{loss: True}), False, None)
            if loss in ('notice', 'dropped'):
                self.assertNotIn('after', action)
            else:
                self.assertEqual(action['observed_frame'], frame)
                self.assertEqual(action['interrupted'], loss == 'replaced')

    def test_trim_keeps_tool_exchange_together(self):
        convo = agent.CoachConvo()
        for text in ['board', 'Python observation: one', 'Python observation: two', 'next']:
            convo.add(dict(role='user', content=text), 'answer', '', 32)
        self.assertEqual(convo.history_cut(0), 0)
        self.assertEqual(convo.history_cut(2), 6)
        self.assertEqual(convo.history_cut(4), 6)


if __name__ == '__main__':
    unittest.main()
