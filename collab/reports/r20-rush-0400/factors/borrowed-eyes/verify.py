from pathlib import Path
import importlib.util
import io
import json
import os
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

here = Path(__file__).resolve().parent
sdk = here.parent/'deadline/cpu-shape-130/official'
sys.path.insert(0, str(sdk))
os.environ['GGA_BORROWED_EYES_CTL'] = '1'
spec = importlib.util.spec_from_file_location('borrowed_agent', here/'agent.py')
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
from gga.protocol import Action, Observation, tools, validate

def observation(frame, image, receipt=None, left=0.0, held=None):
    buf = io.BytesIO()
    image.save(buf,'JPEG',quality=92)
    return Observation(buf.getvalue(), frame/20, {'width':image.width,'height':image.height,'fps':20,
                       'grid_frames':4,'description':'cpu test','remaining_s':600},
                       frame=frame,last_action=receipt or {},program_left_s=left,
                       held=held or {},history=[],frames=[])

def receipt(frame, tool='skip', **fields):
    return {'tool':tool,'frame':frame,'ok':True,**fields}

def box_image():
    image=Image.new('RGB',(640,480),(35,35,35))
    d=ImageDraw.Draw(image)
    d.rectangle((220,185,420,295),fill=(200,205,220),outline=(250,250,250),width=4)
    return image

def seed(eyes, before, frame=40):
    for f in range(frame-12,frame+1,4):
        eyes.observe(observation(f,before,receipt(f)),before,None,None)

def trial(eyes, before, after, frame, text, tool, *, drop=False, left=0):
    obs=observation(frame,before)
    eyes.start(obs,Action(tool),m.parse_program(text),text)
    start=observation(frame+4,before,receipt(frame+4,tool),left=left)
    assert eyes.observe(start,before,None,None) is None
    f=frame+8
    if left:
        mid=observation(frame+8,before,receipt(frame+8),left=left/2)
        assert eyes.observe(mid,before,None,None) is None
        f=frame+12
    fields = {'dropped':[{'code':'input_failed'}]} if drop else {}
    return eyes.observe(observation(f,after,receipt(f,**fields)),after,None,None), f

def test_visual_logic():
    eyes = m.BorrowedEyes()
    img = box_image()
    cur=m.ctl_view(img)
    targets=eyes.button_candidates(cur,40)
    assert targets, targets
    x,y,*_=targets[0]
    text=f'click {x} {y}'
    eyes.observe(observation(40,img),img,None,None)
    v, f=trial(eyes,img,img,40,text,'click')
    assert v[0]=='INSUFFICIENT_EVIDENCE' and not eyes.cooling
    seed(eyes,img,64)
    v,f=trial(eyes,img,img,64,text,'click',left=.1)
    assert v[0]=='NO_EFFECT' and not eyes.cooling
    v,f=trial(eyes,img,img,f,text,'click')
    assert v[0]=='NO_EFFECT' and list(eyes.cooling.values())==[f+40]
    assert targets[0] not in eyes.button_candidates(cur,f+36)
    assert targets[0] in eyes.button_candidates(cur,f+40)
    v,f=trial(eyes,img,img,f,text,'click',drop=True)
    assert v[0]=='INSUFFICIENT_EVIDENCE' and not eyes.cooling and not eyes.last_bad
    # A near-match action image with matched neutral samples and a real change.
    target=img.copy()
    ImageDraw.Draw(target).rectangle((220,185,420,295),fill=(255,30,0))
    seed(eyes,img,f+20)
    v,f=trial(eyes,img,target,f+20,text,'click')
    assert v[0]=='EFFECT'
    return {'button_count':len(targets),'verified_trials':4,'cooldown_grids':10}

def test_neutral_calibration():
    eyes=m.BorrowedEyes()
    image=box_image()
    f=40
    eyes.observe(observation(f,image),image,None,None)
    statuses=[]
    for _ in range(2):
        out,f=trial(eyes,image,image,f,'tap ArrowDown','press_key')
        statuses.append(out[0])
    assert statuses==['INSUFFICIENT_EVIDENCE']*2 and eyes.calibrating(f)
    assert not eyes.last_bad
    neutral_f=f
    bot=m.QwenAgent()
    bot.borrowed=eyes
    bot._ctl_advice('CODE: \ndef control(s):\n    return "tap ArrowDown"')
    decisions=[]
    for i in range(3):
        f=neutral_f+4*i
        obs=observation(f,image,receipt(f))
        if i:
            eyes.observe(obs,image,None,None)
        action,_=bot._ctl_step(image,f/20,0,'',image.width,image.height,None,obs)
        assert action.tool=='skip'
        decisions.append(action.tool)
    f=neutral_f+12
    eyes.observe(observation(f,image,receipt(f)),image,None,None)
    assert not eyes.calibrating(f)
    out,f=trial(eyes,image,image,f,'tap ArrowDown','press_key')
    assert out[0]=='NO_EFFECT' and len(eyes.last_bad)==1
    bot.actor.pool.shutdown(wait=True)

    eyes=m.BorrowedEyes()
    eyes.observe(observation(40,image),image,None,None)
    other=Image.new('RGB',image.size,(235,120,30))
    out,f=trial(eyes,image,other,40,'tap ArrowDown','press_key')
    assert out[0]=='INSUFFICIENT_EVIDENCE' and not eyes.calibrating(f)
    return {'first_repeats':statuses,'neutral_controller_replies':decisions,
            'after_matched_neutral':'NO_EFFECT',
            'moving_screen_skips_calibration':True}


def handoff_on_exact_crate_receipts():
    replay=json.loads((here.parent/'crate-diagnosis/crate-stall-15-135.json').read_bytes())
    arm=replay['arms']['pr18']
    point=arm['checkpoints'][0]
    assert point['frame']==301 and point['score']==319
    recorded=arm['repeated_same_position_blocks'][0]
    assert recorded['count']==8 and recorded['code']=='ArrowDown'
    events=[e for e in arm['events_timeline'] if recorded['frame_start'] <= e['frame'] <= recorded['frame_end']
            and e.get('code')=='ArrowDown' and e['effect']=='wall']
    assert len(events)==8 and all(e['before']['hero']==e['after']['hero'] for e in events)
    # Deterministic transaction fixture uses the exported stationary wall observations only.
    # Images are synthetic byte fixtures, never photographs/rendering of the hidden game.
    eyes=m.BorrowedEyes()
    image=box_image()
    seed(eyes,image,40)
    f=40; sample=[]
    for _ in events[:6]:
        outcome,f=trial(eyes,image,image,f,'tap ArrowDown','press_key',left=.1)
        sample.append(outcome[0])
    assert sample==['NO_EFFECT']*6
    bot=m.QwenAgent()
    bot.borrowed=eyes
    bot.last_elapsed=0.0
    bot._update_crop = lambda *_: None
    bot.table=m.ToolTable(tools(image.width,image.height))
    out='CODE: \ndef control(s):\n    return "tap ArrowDown"'
    bot._ctl_advice(out)
    for _ in range(6):
        outcome,f=trial(eyes,image,image,f,'tap ArrowDown','press_key')
    assert outcome[0]=='NO_EFFECT' and bot.ctl is not None
    m.MANAGER.ready=lambda: True
    m.MANAGER.generate=lambda *_a,**_kw: ""
    m.BACKGROUND_COACH.available=lambda: False
    ack=bot._step(observation(f+4,image,receipt(f+4)),tools(image.width,image.height),0)[0]
    assert bot.ctl is None and ack.tool=='wait' and ack.params.get('release_inputs') is True, (bot.ctl_note, bot.mode, bot.ctl_events, ack, bot.fbox, bot.borrowed.last_bad)
    validate(ack.tool,ack.params,image.width,image.height)
    assert 'six completed NO_EFFECT' in bot.ctl_note
    _,_,note=bot._plan_request({'description':'cpu test'},f/20,'')[:3]
    assert 'six completed NO_EFFECT' in note
    bot.actor.pool.shutdown(wait=True)
    return {'checkpoint':point,'historical_wall_samples':len(events),'fixture_statuses':sample,
            'release_tool':ack.tool,'handoff_reason_propagated':True,
            'scope':'Exported checkpoint and event JSON only; stationary images and SDK receipt alignment are a transaction fixture.'}

def test_gameover():
    image=box_image()
    ctx=observation(2660,image)
    bot=m.QwenAgent()
    bot._ctl_advice('CODE: \ndef control(s):\n    return "tap ArrowDown"')
    bot.borrowed.observe(ctx,image,None,None)
    bot.borrowed_plan_view=bot.borrowed.previous
    bot._read_advice('SCREEN: GAME_OVER results panel visible\nCODE: keep',133)
    assert bot.borrowed.end_confirmed and 'GAME_OVER' in bot.borrowed.consume_handoff()
    altered=Image.new('RGB',image.size,(15,100,180))
    bot.borrowed.observe(observation(2664,altered),altered,None,None)
    bot._read_advice('SCREEN: GAME_OVER results panel visible\nCODE: keep',133)
    assert not bot.borrowed.end_confirmed
    bot.actor.pool.shutdown(wait=True)
    return {'same_view_marker':True,'stale_view_rejected':True,'scope':'Coach-string fixture at 133s, no live visual model'}

def game_assets():
    root=Path.cwd()/'local_game_pool'
    games={
        '01_2048':(root/'open_gameworld/open_gameworld/benchmark/01_2048/index.html',
                    "def control(s):\n    return s.step_macro(['tap ArrowLeft','tap ArrowDown'])"),
        '19_minesweeper':(root/'open_gameworld/open_gameworld/benchmark/19_minesweeper/index.html',
                    "def control(s):\n    points = s.ui_buttons\n    if not points:\n        return s.request_handoff('no verified visual targets')\n    x,y = min(points,key=lambda b: (b[0]-500)**2+(b[1]-500)**2)[:2]\n    return f'click {x} {y}'"),
        'S39_relic_draft':(root/'synthetic_batch2/S39_relic_draft/index.html',
                    "def control(s):\n    if not s.ui_buttons:\n        return s.request_handoff('show opening choices')\n    x,y = min(s.ui_buttons,key=lambda b: (b[0]-500)**2+(b[1]-560)**2)[:2]\n    return f'click {x} {y}'"),
    }
    out={}
    with sync_playwright() as pw:
        try:
            browser=pw.chromium.launch(channel='chrome',headless=True,args=['--allow-file-access-from-files'])
        except Exception:
            browser=pw.chromium.launch(headless=True,args=['--allow-file-access-from-files'])
        for key,(path,source) in games.items():
            errors=[]
            page=browser.new_page(viewport={'width':1000,'height':800})
            page.set_default_timeout(3500)
            page.on('pageerror',lambda error: errors.append(str(error)))
            page.route('http://**/*',lambda route: route.abort())
            page.route('https://**/*',lambda route: route.abort())
            page.goto(path.resolve().as_uri(),wait_until='domcontentloaded')
            page.wait_for_timeout(350)
            before=Image.open(io.BytesIO(page.screenshot(type='jpeg'))).convert('RGB')
            eyes=m.BorrowedEyes()
            cur=m.ctl_view(before)
            fn,err=m.ctl_compile(source)
            assert fn is not None and not err,err
            controller=m.Controller(fn,source,0)
            text,fail=controller.call(cur,None,.2,borrowed=(eyes,4))
            assert not fail,fail
            browser_input=[]
            for op in m.parse_program(text):
                if op['op']=='tap':
                    page.keyboard.press(op['key']); browser_input.append(op['key'])
                elif op['op']=='click':
                    x,y=op['xy']
                    page.mouse.click(x*(before.width-1)/999,y*(before.height-1)/999)
                    browser_input.append(op['xy'])
                page.wait_for_timeout(180)
            after=Image.open(io.BytesIO(page.screenshot(type='jpeg'))).convert('RGB')
            state_delta=eyes.delta(eyes.pixels(before,(0,0,*before.size)),eyes.pixels(after,(0,0,*after.size)))
            out[key]=dict(compiled=True,runtime_ok=True,buttons=len(eyes.button_candidates(cur,4)),
                          action=text,input=browser_input,handoff=controller.handoff,
                          visual_delta_fraction=round(state_delta,6),page_errors=errors)
            page.close()
        browser.close()
    return out

if __name__=='__main__':
    checks={'visual_logic':test_visual_logic(),'calibration':test_neutral_calibration(),'crate':handoff_on_exact_crate_receipts(),'game_over':test_gameover()}
    print(json.dumps(checks,ensure_ascii=False),flush=True)
    if '--browser' in sys.argv:
        checks['browser_dev']=game_assets()
    result=here/('cpu-results.json' if '--browser' in sys.argv else 'cpu-transaction-results.json')
    result.write_text(json.dumps(checks,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(checks,indent=2,ensure_ascii=False),flush=True)
