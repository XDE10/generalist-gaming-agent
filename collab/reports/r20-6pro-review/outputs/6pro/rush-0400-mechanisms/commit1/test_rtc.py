"""[CPU 功能验证] Queue ownership and real TCP cancellation, no GPU/model."""
import copy
import http.server
import importlib.util
import json
import os
from pathlib import Path
import threading
import time
import types
import unittest
import urllib.request

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('rtc_test_module', HERE/'rtc_runtime.py')
m = importlib.util.module_from_spec(spec)
m.os, m.urllib = os, __import__('urllib.request', fromlist=['request'])
m.urllib = __import__('urllib')
spec.loader.exec_module(m)
m.RTC_PREFETCH = True

def obs(frame=4, left=0, program=(), receipt=None):
    return types.SimpleNamespace(frame=frame, program_left_s=left, program=program,
                                 info={'fps':20}, last_action=receipt or {'tool':'skip','ok':True,'dropped':[]})

class QueueTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.release = threading.Event()
        def run(*a):
            self.release.wait(2)
            return 'tap ArrowUp'
        m.MANAGER = types.SimpleNamespace(generate=run)
        self.a = m.RTCActor(clock=lambda:self.now)

    def tearDown(self):
        self.release.set()
        self.a.pool.shutdown(wait=True, cancel_futures=True)

    def done(self):
        self.release.set()
        self.a.pending['future'].result(timeout=1)

    def test_one_slot_and_running_cancel(self):
        self.a.submit(lambda:(), None, 4)
        token = self.a.pending['token']
        self.a.invalidate()
        self.assertTrue(token.cancelled.is_set())
        self.assertFalse(self.a.submit(lambda:(), None, 8))
        self.done()
        self.assertIsNone(self.a.poll(obs(8), None))
        self.assertIsNone(self.a.pending)

    def test_completed_reply_not_removed_before_prefix_end(self):
        prefix=(10, ((4,10,('ArrowUp',),(),None,None),))
        self.a.submit(lambda:(), None, 4, prefix)
        self.done()
        self.assertIsNone(self.a.poll(obs(8,.1),None))
        self.assertIsNotNone(self.a.pending)
        self.assertEqual(self.a.poll(obs(12),None),'tap ArrowUp')
        self.assertIsNone(self.a.poll(obs(16),None))

    def test_crop_scene_age_drop_all_reject(self):
        for case in ('crop','scene','age','drop','replacement'):
            with self.subTest(case=case):
                self.a.submit(lambda:(), None, 4)
                self.done()
                o=obs(8)
                if case=='age': self.now += 2
                if case=='drop': o.last_action['dropped']=[{'code':'reload'}]
                if case=='replacement': o.last_action['replaced']={'tool':'sequence'}
                crop=(1,2,3,4) if case=='crop' else None
                self.a.observe(o,crop,changed=case=='scene')
                self.assertIsNone(self.a.poll(o,crop))

    def test_actual_prefix_and_watchdog(self):
        p=[dict(start_frame=4,end_frame=100,keys=['ArrowUp'],buttons=[],x=0,y=0)]
        self.assertEqual(m.rtc_program(obs(4,.3,p)),(10,((4,10,('ArrowUp',),(),0,0),)))
        self.a.submit(lambda:(),None,4,m.rtc_program(obs(4,.3,p)))
        self.a.observe(obs(8,.1,p),None)
        self.assertFalse(self.a.pending['token'].cancelled.is_set())
        bad=copy.deepcopy(p); bad[0]['keys']=['ArrowLeft']
        self.a.observe(obs(8,.1,bad),None)
        self.assertTrue(self.a.pending['token'].cancelled.is_set())

    def test_completed_prefix_external_owner_discards_ready_suffix(self):
        prefix=(10, ((4,10,('ArrowUp',),(),None,None),))
        self.a.submit(lambda:(),None,4,prefix)
        self.done()
        self.a.invalidate()  # unstick/no-model/StartStep sends a different action
        self.assertIsNone(self.a.poll(obs(16),None))

class TransportTests(unittest.TestCase):
    def test_cancel_closes_live_tcp_before_delayed_response(self):
        arrived=threading.Event(); release=threading.Event()
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self,*a): pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                arrived.set(); release.wait(2)
                try:
                    self.send_response(200); self.end_headers(); self.wfile.write(b'{}')
                except OSError: pass
        srv=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
        t=threading.Thread(target=srv.serve_forever,daemon=True);t.start()
        token=m.RTCTransport(2)
        done=threading.Event()
        def request():
            try:
                req=urllib.request.Request(f'http://127.0.0.1:{srv.server_port}/v1/chat/completions',data=b'{}')
                with token.open(req,2) as r: r.read()
            except (OSError,RuntimeError,http.client.HTTPException): pass
            finally: done.set()
        worker=threading.Thread(target=request);worker.start()
        try:
            self.assertTrue(arrived.wait(1))
            start=time.monotonic();token.cancel()
            self.assertTrue(done.wait(.5))
            self.assertLess(time.monotonic()-start,.5)
            self.assertFalse(token.server_abort_confirmed)
        finally:
            release.set();worker.join(2);srv.shutdown();srv.server_close()

if __name__=='__main__': unittest.main(verbosity=2)
