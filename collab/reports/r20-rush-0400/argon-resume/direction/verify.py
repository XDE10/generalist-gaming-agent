import importlib.util
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
rush = here.parents[1]
sys.path[:0] = [str(rush/"deadline/cpu-shape-130"/part) for part in ("official","upstream/o1")]
os.environ.update(GGA_BORROWED_EYES_CTL="1", GGA_DIR_COOLDOWN="1", GGA_SAFE_CONTROLLER="1")
spec = importlib.util.spec_from_file_location("direction_controller_agent", here/"agent.py")
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
from gga.protocol import Action, Observation, tools, validate

image = Image.new("RGB",(640,480),(80,80,80))
raw = io.BytesIO()
image.save(raw,"JPEG")

def obs(frame, tool="skip", left=0.0, **receipt):
    return Observation(raw.getvalue(), frame / 20,
                       dict(width=640,height=480,fps=20,grid_frames=4),
                       frame=frame,last_action=dict(tool=tool,frame=frame,ok=True,**receipt),
                       program_left_s=left,held={},history=[],frames=[])

eyes = m.BorrowedEyes()
for frame in (28,32,36,40):
    eyes.observe(obs(frame),image,None,None)
down = m.parse_program("tap ArrowDown")
eyes.start(obs(40), Action("press_key"), down, "tap ArrowDown")
assert eyes.observe(obs(44,"press_key",left=.1),image,None,None) is None
assert eyes.observe(obs(48,left=.02),image,None,None) is None
assert eyes.observe(obs(52),image,None,None)[0] == "NO_EFFECT"
assert not eyes.direction_cooldown.blocked
eyes.start(obs(52), Action("press_key"), down, "tap ArrowDown")
assert eyes.observe(obs(56,"press_key",left=.1),image,None,None) is None
assert eyes.observe(obs(60,left=.02),image,None,None) is None
assert eyes.observe(obs(64),image,None,None)[0] == "NO_EFFECT"
assert eyes.direction_cooldown.blocked["ArrowDown"][0] == 104
_, pixels, crop = eyes.previous
scene = pixels,crop
cooling = eyes.direction_cooldown
assert cooling.filter_program(down,64,scene,eyes.similar) == []
assert cooling.filter_program(down,103,scene,eyes.similar) == []
assert cooling.filter_program(down,104,scene,eyes.similar) == down
assert cooling.filter_program(down,64,(np.zeros_like(pixels),crop),eyes.similar) == down
evidence = dict(direction="ArrowRight",before=pixels,crop=crop)
cooling.observe_outcome(evidence,64,4,"EFFECT",("ArrowRight",),eyes.similar)
assert m.fmt_program(cooling.filter_program(down,68,scene,eyes.similar)) == "tap ArrowRight"
visible = m.CtlState(m.ctl_view(image),None,{},0,0,"",borrowed=(eyes,68))
assert visible.unblocked_dirs == ("ArrowRight",)
uncertain = m.DirectionCooldown()
for frame in (60,64):
    uncertain.observe_outcome(dict(direction="ArrowDown",before=pixels,crop=crop),frame,4,
                              "INSUFFICIENT_EVIDENCE",(),eyes.similar)
assert not uncertain.blocked and uncertain.filter_program(down,64,scene,eyes.similar) == down
assert cooling.filter_program(m.parse_program("hold ArrowDown+Shift 100"),68,scene,eyes.similar) == []
assert cooling.filter_program(m.parse_program("tap ArrowDown; wait 200"),68,scene,eyes.similar) == []

bot = m.QwenAgent()
bot.borrowed = eyes
bot.table = m.ToolTable(tools(image.width,image.height))
bot._ctl_advice('CODE: \ndef control(s):\n    return "tap ArrowDown"')
assert bot._ctl_step(image,3.4,0,"",image.width,image.height,None,obs(68,left=.1))[0].tool=="skip"
action = bot._ctl_step(image,3.4,0,"",image.width,image.height,None,obs(68))[0]
assert "ArrowRight" in repr(action)
validate(action.tool,action.params,image.width,image.height)
bot.actor.pool.shutdown(wait=True)

scene_sample = m.ctl_view(image)
fn, err = m.ctl_compile('def control(s):\n    return ["Right", "Space"]')
assert fn and not err
control=m.Controller(fn,"",0)
assert control.call(scene_sample,None,0)[0]=="tap ArrowRight; tap Space"
for case in (["ArrowLeft","bad key"], ["hold ArrowRight"], [1], ["Left"]*5):
    assert m.SafeControllerWrapper.normalize(case)[1]
m.GGA_SAFE_CONTROLLER = False
assert control.call(scene_sample,None,0)[0] is None
m.GGA_SAFE_CONTROLLER = True

for controller in ('def control(s):\n    return [][0]',
                   'def control(s):\n    return s.mem["missing"]',
                   'def control(s):\n    return s.missing_field'):
    bot = m.QwenAgent()
    bot.table = m.ToolTable(tools(image.width,image.height))
    bot._ctl_advice("CODE: \n"+controller)
    assert bot.ctl is not None
    for frame in (4,8):
        action=bot._ctl_step(image,frame/20,0,"",image.width,image.height,None,obs(frame))[0]
        assert action.tool=="skip" and bot.ctl is not None
    assert bot._ctl_step(image,.6,0,"",image.width,image.height,None,obs(12)) is None
    assert bot.ctl is None
    bot.actor.pool.shutdown(wait=True)

def flaky(s):
    if s.n in (0,2):
        raise IndexError("stale")
    return "tap ArrowLeft"

controller=m.Controller(flaky,"",0)
assert controller.call(scene_sample,None,0)[0] is None and controller.errors==1
assert controller.call(scene_sample,None,.2)[0]=="tap ArrowLeft" and controller.errors==0
assert controller.call(scene_sample,None,.4)[0] is None and controller.errors==1

replay=json.loads((rush/"crate-diagnosis/crate-stall-15-135.json").read_bytes())
wall_counts = {
    name: sum(entry.get("effect")=="wall" for entry in arm["events_timeline"])
    for name, arm in replay["arms"].items()
}
assert wall_counts == {"pr18":92,"without_receipt_text":288},wall_counts
result=dict(visibility="CPU synthetic SDK receipts and archived Crate event JSON only",
    completed_two_aligned_failures=2,cooldown_grids=10,scene_change_expires=True,
    verified_alternate="ArrowRight",unknown_alternate="skip",active_program="skip",
    compressed_type_adapter=True,guard_failure_threshold=3,success_resets_threshold=True,
    historical_wall_counts=wall_counts,actual_crate_paired_scores=None)
(here/"verify-results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result,indent=2))


