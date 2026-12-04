from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from types import SimpleNamespace
from threading import Event
import io, os, sys, time

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
fixture = here.parent/'cpu-shape-130'
sys.path[:0] = [str(fixture/'harness'), str(fixture/'official')]
os.environ.update(GGA_RTC_PREFETCH='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
spec = spec_from_file_location('rtc_verify', here/'agent.py')
m = module_from_spec(spec)
sys.modules[spec.name] = m
m.NOTEBOOK_START_TIME = time.time()
spec.loader.exec_module(m)

def rgb(n):
    return Image.fromarray(np.random.default_rng(n).integers(0,256,(213,427,3),dtype=np.uint8))

for i in range(8):
    im = rgb(i)
    rng = np.random.default_rng(i)
    mask = rng.random((33,67)) < [0,.02,.08,.2,.9,1,.4,.6][i]
    shape = np.asarray(rgb(i))[0:33,0:67].astype(np.int16)
    static = rng.random(mask.shape) < .8
    def vision(enabled):
        m.RTC_PREFETCH = enabled
        blobs = [tuple(getattr(x,k) for k in x.__slots__) for x in m.ctl_blobs(mask, img=shape, static=static)]
        return m.ctl_view(im), blobs, m.grid_overlay(im).tobytes()
    slow, old_blobs, old_grid = vision(False)
    fast, new_blobs, new_grid = vision(True)
    assert np.array_equal(slow,fast) and old_blobs == new_blobs and old_grid == new_grid
    assert m.grid_overlay(im).tobytes() == old_grid
print('PASS exact view, component and cached-overlay equivalence',flush=True)

submitted, release = Event(), Event()
received = []
def generate(payload):
    received.append(payload)
    submitted.set()
    assert release.wait(5)
    return 'tap ArrowUp'
m.MANAGER.generate = generate

def state(start,end,key):
    return dict(start_frame=start,end_frame=end,keys=[key],buttons=[],x=None,y=None)

a=m.DeadlineActor()
screen=np.zeros((2,2))
try:
    sdk=SimpleNamespace(frame=100,program=[state(100,102,'ArrowLeft'),state(102,184,'ArrowUp')])
    prefix=m.remaining_rtc_program(sdk,.2,20)
    assert prefix[0] == 104
    suffix=m.rtc_prompt_prefix(prefix,100)
    assert [q['end_frame'] for q in suffix] == [2,4]
    assert [q['keys'] for q in suffix] == [('ArrowLeft',),('ArrowUp',)]
    a.prefetch(lambda: ('suffix',),screen,None,prefix)
    assert submitted.wait(5)
    a.prefetch(lambda: ('duplicate',),screen,None,prefix)
    assert received == ['suffix']
    sdk.frame=103
    sdk.program=sdk.program[1:]
    a.observe_prefix(m.remaining_rtc_program(sdk,.05,20),103,False)
    assert a.epoch==0 and a.pending is not None
    release.set()
    a.pending[0].result(timeout=3)
    a.prefetch(lambda: ('displace',),screen,None,prefix)
    assert received == ['suffix'] and a.pending is not None
    a.observe_prefix(None,104,False)
    assert a.decide(lambda: (_ for _ in ()).throw(RuntimeError('unexpected dispatch')),screen+.10,None,time.monotonic()-1,104)=='tap ArrowUp'
    assert m.ACTOR_DEADLINE_STATS['prefetch_applied']==1

    a.prefetch(lambda: ('replaced',),screen,None,prefix)
    a.pending[0].result(timeout=3)
    sdk.program=[state(103,184,'ArrowLeft')]
    a.observe_prefix(m.remaining_rtc_program(sdk,.05,20),103,False)
    assert a.poll(screen,None,104) is None and m.ACTOR_DEADLINE_STATS['stale_epoch']==1

    a.prefetch(lambda: ('reset',),screen,None,prefix)
    a.pending[0].result(timeout=3)
    a.reset()
    assert a.poll(screen,None,104) is None and m.ACTOR_DEADLINE_STATS['stale_epoch']==2
finally:
    release.set()
    a.pool.shutdown(wait=True)
print('PASS timed prefix vs watchdog, single-flight, same-program suffix continuation, no replay, and replacement/reset rejection',flush=True)

mem = io.BytesIO()
Image.new('RGB',(256,144),(10,20,30)).save(mem,format='JPEG')
fake=SimpleNamespace(frame=12,elapsed_s=0.6,info={'width':256,'height':144,'fps':20},
                     image=mem.getvalue(),program_left_s=.15,program=[state(12,72,'ArrowLeft')],
                     frames=[],last_action={})
q=m.QwenAgent()
q.actor.prefetch=lambda *args: (_ for _ in ()).throw(AssertionError('healthy fallback issued redundant Actor'))
q.ctl=SimpleNamespace(on=True,errors=0,still=0,renewed=0.0)
q.last_elapsed=0.0
q.desc=''
q.prev_small = m._small(Image.open(io.BytesIO(fake.image)))
m.BACKGROUND_COACH.available=lambda:False
m.MANAGER.ready=lambda:True
assert q.step(fake,[]).tool == 'skip'
assert q.mode=='commit'
q.actor.pool.shutdown(wait=True)
print('PASS healthy controller suppresses redundant Actor and the in-progress SDK macro is preserved',flush=True)
