from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import zipfile

from PIL import Image, ImageDraw
from gga.protocol import Observation, validate

d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parents[1]/'public-output/o1'))
picture=Image.new('RGB',(640,480),'#07070f')
draw=ImageDraw.Draw(picture)
draw.rectangle((50,45,460,330),outline='#FFFFFF')
raw=io.BytesIO()
picture.save(raw,format='JPEG')

def obs(t, dropped=()):
    return Observation(image=raw.getvalue(),elapsed_s=t,info={
        'description':'A replay fixture with no menu for input timing.',
        'controls':'Space triggers an action.', 'width':640,'height':480,
        'fps':20,'grid_frames':4,'remaining_s':180,
    },last_action={'dropped':list(dropped)})

def exercise(arm):
    began=threading.Event()
    finish=threading.Event()
    def generate(*args):
        began.set()
        if not finish.wait(2): raise RuntimeError('fixture wait timed out')
        return 'tap Space'
    scope={'MANAGER':SimpleNamespace(ready=lambda:True,generate=generate,backend=None)}
    with zipfile.ZipFile(d/'g4-actor-deadline.zip') as bundle:
        path=f'{arm}/agent.py'
        exec(compile(bundle.read(path),path,'exec'),scope)
    scope['MANAGER'].timing = scope['FlashNextBackend'].timing
    scope['BACKGROUND_COACH']=SimpleNamespace(available=lambda:False)
    agent=scope['Agent']()
    tools=[]
    def play(t,dropped=()):
        t0=time.monotonic()
        action=agent.step(obs(t,dropped),tools)
        validate(action.tool,action.params,640,480)
        return action,round((time.monotonic()-t0)*1000,2)
    if arm=='baseline':
        def unblock():
            assert began.wait(1)
            time.sleep(.4)
            finish.set()
        threading.Thread(target=unblock).start()
        action,ms=play(80)
        assert action.tool!='skip' and ms>=390, (action,ms)
        print(f'baseline {action.tool} {ms} ms')
        return
    first,ms=play(80)
    assert first.tool=='skip' and ms<200 and began.wait(1), (first,ms)
    second,ms2=play(80.2)
    assert second.tool=='skip' and ms2<100, (second,ms2)
    finish.set()
    agent.gemma.actor.pending[0].result(timeout=1)
    third,ms3=play(80.4)
    assert third.tool!='skip',third
    assert scope['ACTOR_DEADLINE_STATS']['applied']==1
    agent.gemma.actor.pool.shutdown()
    print(f'candidate {first.tool} {ms} ms; in-flight {second.tool} {ms2} ms; next legal {third.tool} {ms3} ms')
    print(scope['ACTOR_DEADLINE_STATS'])

for arm in ['baseline','candidate']:
    exercise(arm)
