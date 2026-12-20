import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import agent


class RecorderTests(unittest.TestCase):
    def test_native_trial_uses_the_instrumented_entry(self):
        from io import BytesIO
        from PIL import Image

        jpeg = BytesIO()
        Image.new("RGB", (128, 80)).save(jpeg, "JPEG")
        trace = deque(maxlen=agent.CTL_TRACE)
        original = agent.ctl_trial

        def record(fn, source, frames, tracker):
            trace.append(source)
            return original(fn, source, frames, tracker)

        with patch.object(agent, 'ctl_trial', record):
            c = agent.QwenAgent().convo
            c.guide = 'live'
            c.snapshot = (jpeg.getvalue(), None, None, None)
            result = agent._compute(c, "TOOL: python\ndef control(s):\n    return 'tap a'\ninstall(control)")
        self.assertIsInstance(result, agent._Install)
        self.assertEqual(list(trace), [str(result)])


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
