from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import threading
import time
import numpy as np

here = Path(__file__).resolve().parent
started = threading.Event()
finished = threading.Event()
calls = []

def generate(payload):
    calls.append(payload)
    started.set()
    assert finished.wait(timeout=10)
    return 'tap ArrowUp'

scope = dict(ThreadPoolExecutor=ThreadPoolExecutor, MANAGER=SimpleNamespace(generate=generate), time=time, np=np)
exec(compile((here/'actor_deadline.py').read_text(encoding='utf-8'), 'actor_deadline.py', 'exec'), scope)
actor = scope['DeadlineActor']()
stats = scope['ACTOR_DEADLINE_STATS']
screen = np.zeros((4, 4), dtype=np.float64)
try:
    actor.prefetch(lambda: ('tail frame',), screen, None)
    assert started.wait(timeout=5)
    actor.prefetch(lambda: ('must not enqueue duplicate',), screen, None)
    assert stats['prefetched'] == 1 and stats['applied'] == 0 and calls == ['tail frame']
    assert not actor.pending[0].cancelled()
    finished.set()
    actor.pending[0].result(timeout=5)
    actor.prefetch(lambda: ('must not displace completed tail reply',), screen, None)
    assert stats['prefetched'] == 1 and stats['applied'] == 0 and calls == ['tail frame']
    def incorrect_request():
        raise AssertionError('cached reply must be read without issuing a fresh request')
    assert actor.decide(incorrect_request, screen, None, time.monotonic() - 1) == 'tap ArrowUp'
    assert stats['applied'] == 1 and actor.pending is None
    actor.prefetch(lambda: ('stale tail',), screen, None)
    actor.pending[0].result(timeout=5)
    assert actor.poll(screen + .1, None) is None and stats['stale'] == 1
    actor.prefetch(lambda: ('reset tail',), screen, None)
    actor.pending[0].result(timeout=5)
    actor.reset()
    assert actor.poll(screen, None) is None and stats['stale'] == 2
    print('PASS single flight, prefetch deferral, buffered 0ms Actor wait, freshness, reset', stats)
finally:
    finished.set()
    actor.pool.shutdown(wait=True)

