"""Actual notebook AST/classes with network backend construction excluded."""
import argparse
import ast
import json
import hashlib
import io
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
from PIL import Image, ImageDraw
from build import apply_to_cells


def load(baseline, enabled):
    os.environ['GGA_BORROWED_EYES_CTL'] = str(int(enabled))
    nb = apply_to_cells(json.loads(baseline.read_text(encoding='utf-8')))
    tree = ast.parse(''.join(nb['cells'][13]['source']))
    # Only the network-backend construction is removed. All controller compiler,
    # runtime, parser, host and Qwen method bodies are the exact built functions.
    tree.body = [n for n in tree.body if not (isinstance(n, ast.Assign) and
                 any(isinstance(t,ast.Name) and t.id=='BACKGROUND_COACH' for t in n.targets))]
    ns = dict(os=os,json=json,COACH_STATS={})
    exec(compile(tree,'<exact-notebook-cell13>','exec'),ns)
    return nb,ns


def run(baseline, sdk, benchmark=True):
    sys.path.insert(0,str(sdk))
    nb, n = load(baseline,True)
    from gga.protocol import validate, tools
    checks = []
    image = Image.new('RGB',(640,480),(35,35,35))
    ImageDraw.Draw(image).rectangle((220,185,420,295),fill=(200,205,220),outline=(250,250,250),width=4)
    cur = n['ctl_view'](image)
    h = n['EvidenceLedger']()
    h.frame = 28; h.buttons = n['be_ui_candidates'](cur)
    tracker = S(view=cur,shift=(0.,0.,0.),static_mask=lambda:None,_be_host=h)
    assert h.buttons and all(len(b)==6 for b in h.buttons)
    state = n['CtlState'](cur,None,{},.2,0,'',tracker)
    assert state.ui_buttons == tuple(b[:2] for b in h.buttons)
    assert all(0 <= x <= 999 and 0 <= y <= 999 for x,y in state.ui_buttons)
    source = "def control(s):\n    x,y = s.ui_buttons[0]\n    return 'click %d %d' % (x,y)"
    fn,err = n['ctl_compile'](source); assert fn and not err,err
    text,err = n['Controller'](fn,source,0).call(cur,None,.2,tracker)
    assert not err and text == 'click %d %d' % state.ui_buttons[0],(text,err)
    checks.append('real_ast_ui_button_center_pair_unpack_and_bounds')
    source = "def control(s):\n    return s.step_macro(['tap ArrowLeft','tap ArrowDown','tap ArrowUp'])"
    fn,err = n['ctl_compile'](source)
    assert fn and not err,err
    c = n['Controller'](fn,source,0)
    text,err = c.call(cur,None,.2,tracker)
    assert text == 'tap ArrowLeft' and not err,(text,err)
    assert h.macro['index']==0
    checks.append('real_ast_macro_compile_and_runtime')
    for source in ["def control(s):\n    return s.grid_explore_step()",
                   "def control(s):\n    return s.request_handoff('bounded trial complete')"]:
        fn,err=n['ctl_compile'](source); assert fn and not err,err
        text,err=n['Controller'](fn,source,0).call(cur,None,.2,tracker)
        assert not err,err
    checks.append('real_ast_explore_and_handoff')
    assert h.handoff=='bounded trial complete'
    q = n['QwenAgent'].__new__(n['QwenAgent'])
    q._be_host=h; q._be_obs=S(program_left_s=.2); q.ctl=None
    result=q._be_release(640,480,1,None)
    assert result[0].tool=='skip'
    assert q._send([{'op':'tap','key':'ArrowRight','n':1}],640,480,1,None).tool=='skip'
    checks.append('active_program_cannot_be_released_or_replaced')
    q._be_obs.program_left_s=0; q.pending_plan=None; q.table=n['ToolTable'](tools(640,480))
    result=q._be_release(640,480,1,None)[0]
    validate(result.tool,result.params,640,480)
    assert result.tool=='wait' and result.params['release_inputs'] is True
    checks.append('official_schema_release_validated')
    class SequenceOnly:
        def has(self,k):return k=='sequence'
    q.table=SequenceOnly(); h.handoff='fallback release'
    result=q._be_release(640,480,1,None)[0]
    validate(result.tool,result.params,640,480)
    assert result.tool=='sequence' and result.params['steps'][0]['keys']==[]
    checks.append('official_schema_sequence_release_fallback')
    n['_be_old_plan'] = lambda *args:(n['SYSTEM_PLAN'],[], 'test','SCREEN:',1,'plan',None,None)
    q._plan_request({},1,'')
    prompt=q._plan_request({},1,'')[0]
    assert '(fast real-time games only)' not in prompt
    assert 'management games: CODE: none' not in prompt
    assert 'short state machine' in prompt
    checks.append('removed_contradictory_fast_only_and_none_instructions')
    _, off = load(baseline,False)
    assert not hasattr(off['CtlState'],'step_macro')
    assert not hasattr(off['QwenAgent'],'_be_release')
    checks.append('switch_off_preserves_controller_api')
    if not benchmark:
        return dict(evidence_state='CPU 功能验证',checks=checks,checks_passed=len(checks),model_calls=0,
                    source='exact built Cell13 AST, excludes backend construction only',
                    performance_gate='BLOCKED; see preserved cpu-profile.json and cpu-profile-v3.json',
                    baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
                    built_cell13_sha256=hashlib.sha256(''.join(nb['cells'][13]['source']).encode()).hexdigest(),
                    files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    calls=[]; per_fixture={}
    grid=image.copy(); draw=ImageDraw.Draw(grid)
    for y in (30,150,330):
        for x in (30,230,430):
            draw.rectangle((x,y,x+130,y+70),fill=(140,180,220),outline=(250,250,250),width=4)
    random_image=Image.fromarray(np.random.default_rng(42).integers(0,256,(480,640,3),dtype=np.uint8))
    for name,fixture in [('one_button',image),('nine_buttons',grid),('dense_pixels',random_image)]:
        view=n['ctl_view'](fixture); timings=[]
        buffer=io.BytesIO();fixture.save(buffer,'JPEG',quality=85);raw=buffer.getvalue()
        receipt_obs=S(info={'fps':20},frame=8,image=raw,history=[],
                      frames=[(.25,raw),(.30,raw),(.35,raw),(.40,raw)])
        for i in range(110):
            start=time.perf_counter_ns()
            reduced=fixture.reduce(max(1,min(fixture.size)//80))
            pixels=np.asarray(reduced.resize((112,80),Image.Resampling.BILINEAR),dtype=np.int16)
            candidates=n['be_ui_candidates'](view)
            n['be_frame_hashes'](receipt_obs)
            duration=(time.perf_counter_ns()-start)/1e6
            if i>=10:timings.append(duration)
        calls.extend(timings)
        per_fixture[name]={'p50':statistics.median(timings),'p95':sorted(timings)[94],
                           'maximum':max(timings),'samples':100,'candidates':len(candidates)}
    checks.append('bounded_host_extract_ui_benchmark')
    return dict(evidence_state='CPU 功能验证',checks=checks,checks_passed=len(checks),
                model_calls=0,source='exact built Cell13 AST, excludes backend construction only',
                performance_scope='PIL frame reduce/resize + RGB extraction + UI candidates + four SDK JPEG hashes; existing tracker excluded',
                latency_ms=dict(p50=statistics.median(calls),p95=sorted(calls)[int(.95*len(calls))-1],
                                maximum=max(calls),samples=len(calls)),
                fixtures=per_fixture,p95_under_2ms=all(v['p95']<2 for v in per_fixture.values()),
                baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
                built_cell13_sha256=hashlib.sha256(''.join(nb['cells'][13]['source']).encode()).hexdigest(),
                files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
                score_or_progress_delta=None)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('sdk',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--skip-benchmark',action='store_true')
    a=p.parse_args(); result=run(a.baseline,a.sdk,not a.skip_benchmark)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
