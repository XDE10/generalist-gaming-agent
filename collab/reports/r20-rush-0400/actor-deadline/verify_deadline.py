from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
import zipfile

import numpy as np
from gga.protocol import Action, validate

HERE = Path(__file__).resolve().parent

class ActorTests(unittest.TestCase):
    def setUp(self):
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls = []
        self.small = np.zeros((20, 20, 3), dtype=np.float32)
        self.scope = dict(np=np, time=time, ThreadPoolExecutor=ThreadPoolExecutor,
                          MANAGER=SimpleNamespace(generate=self.generate))
        exec(compile((HERE/'actor_deadline.py').read_bytes(),'actor_deadline.py','exec'),self.scope)
        self.actor = self.scope['DeadlineActor']()
        self.stats = self.scope['ACTOR_DEADLINE_STATS']
        self.request_calls = 0

    def generate(self, *args):
        self.calls.append(args)
        self.started.set()
        if not self.release.wait(3):
            raise RuntimeError('mock did not release')
        return 'tap Space'

    def request(self):
        self.request_calls += 1
        return ('prompt',)

    def decide(self, screen=None, crop=None, seconds=.025):
        return self.actor.decide(self.request,self.small if screen is None else screen,crop,time.monotonic()+seconds)

    def tearDown(self):
        self.release.set()
        self.actor.pool.shutdown()

    def test_one_request_and_bounded_wait_on_slow_actor(self):
        start=time.monotonic()
        self.assertIsNone(self.decide())
        self.assertLess(time.monotonic()-start,.18)
        self.assertTrue(self.started.wait(1))
        for _ in range(8):
            self.assertIsNone(self.decide())
        self.assertEqual(self.request_calls,1)
        self.assertEqual(self.stats['timed_out'],1)
        self.assertEqual(self.stats['busy'],8)
        self.release.set()
        self.actor.pending[0].result(timeout=1)
        self.assertEqual(self.decide(),'tap Space')
        self.assertEqual(self.stats['applied'],1)

    def test_reset_invalidates_result_but_does_not_open_new_slot(self):
        self.assertIsNone(self.decide())
        self.assertTrue(self.started.wait(1))
        self.actor.reset()
        self.assertIsNone(self.decide())
        self.assertEqual(self.request_calls,1)
        self.release.set()
        self.actor.pending[0].result(timeout=1)
        self.assertIsNone(self.actor.poll(self.small,None))
        self.assertEqual(self.stats['stale'],1)

    def test_motion_crop_and_age_are_checked(self):
        for case in ('motion','crop','age'):
            req=Future()
            req.set_result('tap Space')
            issued = time.monotonic() - (3 if case == 'age' else 0)
            self.actor.pending=(req,self.actor.epoch,issued,self.small,None)
            screen=self.small+1 if case=='motion' else self.small
            crop=(0,0,12,12) if case=='crop' else None
            self.assertIsNone(self.actor.poll(screen,crop))
        self.assertEqual(self.stats['stale'],3)

    def test_expired_budget_admits_without_waiting(self):
        start=time.monotonic()
        self.assertIsNone(self.decide(seconds=-1))
        self.assertLess(time.monotonic()-start,.10)
        self.assertTrue(self.started.wait(1))
        self.assertEqual(self.request_calls,1)
        self.assertEqual(validate('skip',{},800,800),{})
        self.assertEqual(Action('skip').tool,'skip')
        self.release.set()
        self.actor.pending[0].result(timeout=1)
        self.assertEqual(self.decide(),'tap Space')
        self.assertEqual(self.stats['applied'],1)

    def test_build_identity(self):
        m=json.loads((HERE/'manifest.json').read_bytes())
        path=HERE/'g4-actor-deadline.zip'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),m['g4_overlay_sha256'])
        with zipfile.ZipFile(path) as z:
            self.assertEqual(z.namelist(),['baseline/agent.py','candidate/agent.py'])
            for label in ('baseline','candidate'):
                content=z.read(f'{label}/agent.py')
                compile(content,f'{label}/agent.py','exec')
                self.assertNotIn(b'solvers.dispatch',content)
                self.assertIn(b'class Agent(TwoTierAgent)',content)
                self.assertIn(b"{'reload', 'relaunch'}",content)
            self.assertNotIn(b'ACTOR_DEADLINE_STATS',z.read('baseline/agent.py'))
            self.assertIn(b'ACTOR_DEADLINE_STATS',z.read('candidate/agent.py'))

if __name__=='__main__':
    unittest.main(verbosity=2)
