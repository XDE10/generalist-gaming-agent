import os
import ast
from collections import deque
from concurrent.futures import Future
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from PIL import Image, ImageDraw
from gga.protocol import Action, Observation, validate

root = Path(r"D:\Codex\Artifacts\gga-r19-gates")
sys.path.insert(0, str(root / 'public-output/o1'))
from o1_actions import starter_options
from o1_agent import START_PATIENCE_S, STATIC_DISTANCE, TwoTierAgent
from o1_perception import Scene

path = Path(__file__).with_name('entry.ipynb')
nb = json.loads(path.read_bytes())
COACH_STATS = {}
CoachConvo = CtlTracker = SimpleNamespace
def ToolTable(tools):
    return tools

def load(cell, *names):
    nodes = ast.parse(''.join(nb['cells'][cell-1]['source'])).body
    selected = [node for node in nodes if getattr(node, 'name', None) in names or
                (isinstance(node, ast.Assign) and any(getattr(t, 'id', None) in names for t in node.targets))]
    assert len(selected) == len(names), (cell, names)
    exec(compile(ast.Module(selected, type_ignores=[]), str(path), 'exec'), globals())

load(14, 'QwenAgent', 'PROBE_OPEN_S')
load(20, '_NoPicker', 'Agent')
def model_stub(self, obs, tools):
    self.model_elapsed = obs.elapsed_s
    return Action('skip')
QwenAgent.step = model_stub
MODEL_AGENT = QwenAgent

picture = Image.new('RGB',(640,480),'#07070f')
draw = ImageDraw.Draw(picture)
for y in range(100,380,35):
    for x in range(160,480,40):
        if (x + y) % 3:
            draw.rectangle((x,y,x+20,y+12), fill='white')
out=io.BytesIO()
picture.save(out, format='JPEG')

def obs(t, drops=None):
    return Observation(image=out.getvalue(), elapsed_s=t, held={}, program_left_s=0,
                       info={'description':'Integration title', 'controls':'Move with arrow keys. Press Enter to start.',
                             'width':640, 'height':480},
                       last_action={'dropped':drops} if drops else {})

a=Agent()
a.step(obs(200),[])
assert not a.on_menu and a.gemma.model_elapsed==200
old=a.gemma.convo
a.gemma.ctl=SimpleNamespace(on=True)
pending=Future()
pending.set_running_or_notify_cancel()
a.gemma.pending_plan=pending
a.step(obs(205,[{'code':'relaunch'}]),[])
assert a.on_menu and a.menu_since==0
assert a.gemma.ctl is None and a.gemma.pending_plan is None and a.gemma.convo is not old
pending.set_result('Stale plan')
action=a.step(obs(205.2),[])
assert action.tool!='skip', (action,a.last_action)
validate(action.tool, action.params, 640, 480)
print('Real opener and official Observation reopened the menu after expiry and issued', action.tool)