"""G2/G3 CPU source-entry regressions with explicit synthetic SDK observations.

Coach transport is captured without calling a model. UI images are generated
here; these cases do not establish a real CODE_NONE or controller-mount rate.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import Future
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import traceback

import numpy as np
from PIL import Image

from runtime_loader import TOOLS, cleanup, load_notebook, new_agent, observation


ADDED_METHODS = {'join', 'startswith', 'endswith', 'strip', 'split', 'lower', 'upper', 'add', 'discard'}
OLD_METHODS = {'get', 'setdefault', 'update', 'pop', 'append', 'extend', 'clear',
               'count', 'index', 'keys', 'values', 'items', 'copy', 'sort', 'reverse'}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def panel(boxes=()):
    a = np.full((40, 56, 3), 20, dtype=np.int16)
    for x0, y0, x1, y1, value in boxes:
        a[y0:y1, x0:x1] = value
    return a


def fixture_observation(frame, info, pixels):
    im = Image.fromarray(pixels.astype(np.uint8)).resize((info['width'], info['height']), Image.Resampling.NEAREST)
    data = io.BytesIO(); im.save(data, format='PNG'); raw = data.getvalue()
    obs = observation(frame, info)
    obs.image = raw
    obs.frames = tuple((f/20, raw) for f in range(frame-3, frame+1))
    return obs


def request_field(request, name):
    prefix = name + ': '
    rows = [line[len(prefix):] for line in request[2].splitlines() if line.startswith(prefix)]
    require(len(rows) == 1, f'actual Coach request must have exactly one {name}, found {len(rows)}')
    return ast.literal_eval(rows[0])


def current_coach_request(ns):
    agent, info = new_agent(ns, command='')
    pixels = panel([(5,10,17,16,80), (28,22,42,29,80)])
    agent.step(fixture_observation(400, info, pixels), TOOLS)
    q = agent.gemma
    # Directions are explicit host evidence inputs; this tests their transport,
    # not the separate displacement-effect producer.
    q._be_host.dirs = ('ArrowLeft', 'ArrowUp')
    q.plan_t = None
    captured = []
    def start(request):
        captured.append(request)
        return Future()
    ns['BACKGROUND_COACH'].available = lambda: True
    ns['BACKGROUND_COACH'].start = start
    agent.step(fixture_observation(404, info, pixels), TOOLS)
    require(len(captured) == 1, 'real Agent.step did not deliver one request to Coach start')
    host = q._be_host
    expected = [(cx,cy,x1-x0,y1-y0) for cx,cy,x0,y0,x1,y1 in host.buttons[:10]]
    require(request_field(captured[0], 'UI_BUTTONS(0..999)') == expected, 'Coach UI differs from current host boxes')
    require(request_field(captured[0], 'UNBLOCKED_DIRS') == list(host.dirs), 'Coach directions differ from current host evidence')
    require(bool(expected), 'synthetic current frame must provide at least one UI proposal')
    # Exercise the same mounted _plan_request wrapper with more than ten current
    # boxes, then empty evidence. No stale cached prompt values may survive.
    host.buttons = tuple((50+60*i,300,40+60*i,280,60+60*i,320) for i in range(12))
    host.dirs = ('ArrowDown',)
    refreshed = q._plan_request(info,20.2,'')
    ten = request_field(refreshed, 'UI_BUTTONS(0..999)')
    require(ten == [(50+60*i,300,20,40) for i in range(10)], 'current first-ten bound or width/height formatting failed')
    require(request_field(refreshed, 'UNBLOCKED_DIRS') == ['ArrowDown'], 'old directions leaked into refreshed request')
    host.buttons = (); host.dirs = ()
    empty = q._plan_request(info,20.2,'')
    require(request_field(empty, 'UI_BUTTONS(0..999)') == [] and request_field(empty, 'UNBLOCKED_DIRS') == [],
            'empty host evidence must remain explicitly empty')
    return {'entry_path':'Agent.step -> mounted _plan_request -> captured BackgroundCoach.start',
            'current_frame_boxes':expected, 'current_frame_directions':list(('ArrowLeft','ArrowUp')),
            'first_ten_refreshed':ten, 'empty_fields_explicit':True,
            'request_text':captured[0][2], 'real_model_called':False}


def generic_examples(ns):
    text = ns['_CTL_GENERIC_EXAMPLES']
    require(all(word in text for word in ('Reset','Credits','Quit','screenshot text')),
            'examples lack current-screen navigation safety guidance')
    lines = [line for line in text.splitlines() if line.startswith('def control(s):')]
    pair = [line for line in lines if 'sources=[' in line and 'targets=[' in line and 'end_btn=' in line]
    shop = [line for line in lines if "'clicks " in line and ' 12\'' in line and 'work_burst=4' in line]
    require(len(pair)==len(shop)==1, 'both additional explicit-coordinate generic examples are required')
    for line in pair+shop:
        fn, reason = ns['ctl_compile'](line)
        require(fn is not None, 'prompt example does not compile: '+reason)
        tree = ast.parse(line)
        numeric = [n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and type(n.value) is int]
        require(numeric and all(0 <= n <= 999 for n in numeric), 'example coordinates outside declared grid')
    require('up to 10 candidate center pairs' in ns['BE_HELP'], 'host help has stale candidate bound')
    return {'additional_examples':pair+shop,'guidance':text,'real_mount_rate_claimed':False}


def checked_scan(ns, pixels):
    """Observe actual directional work, independent of allocation strategy."""
    original = ns['_rgb_abs_max']; calls = []
    def counted(a, b):
        value = original(a, b)
        calls.append(value)
        return value
    ns['_rgb_abs_max'] = counted
    try:
        boxes = ns['be_ui_candidates'](pixels)
    finally:
        ns['_rgb_abs_max'] = original
    h, w = pixels.shape[:2]
    sy, sx = (h + 63)//64, (w + 95)//96
    sh, sw = (h + sy - 1)//sy, (w + sx - 1)//sx
    require(len(calls) == 2, 'each invocation must compute exactly one vertical/horizontal magnitude pair')
    require([v.shape for v in calls] == [(sh-1, sw), (sh, sw-1)], 'bounded work geometry or directional order differs')
    require(not np.shares_memory(*calls), 'directional magnitudes must remain independent')
    return boxes,len(calls)


def low_contrast(ns):
    results=[]
    shapes=[(5,12,18,19,50),(30,25,44,32,50)]
    for count in (1,2):
        boxes,passes=checked_scan(ns,panel(shapes[:count]))
        require(len(boxes)>=count,f'{count} low-contrast button(s) not recovered: {boxes}')
        require(passes==2,'low-contrast deficit must share exactly one directional gradient pair')
        results.append({'buttons':count,'boxes':boxes,'passes':passes})
    # One/two strict proposals must still permit relaxed additions.
    three=[(4,8,16,14,80),(28,19,41,25,80),(7,30,20,36,50)]
    for strict_count in (1,2):
        fixture=[tuple(list(s[:4])+[80 if i<strict_count else 50]) for i,s in enumerate(three)]
        boxes,passes=checked_scan(ns,panel(fixture))
        require(len(boxes)>=3 and passes==2,f'{strict_count} strict proposals wrongly suppressed fallback or recomputed gradients')
        results.append({'strict_boxes_before_fallback':strict_count,'boxes':boxes,'passes':passes})
    return results


def relaxed_hud_threshold(ns):
    hud=(5,1,18,4,50); body=(5,14,18,21,50)
    boxes,passes=checked_scan(ns,panel([hud,body]))
    require(passes==2 and boxes,'relaxed scene did not recover body proposal')
    require(all(b[3] >= int(.12*40)*999//40 for b in boxes),'relaxed pass retained top-HUD box')
    edges=[]
    for delta in (22,23):
        found,_=checked_scan(ns,panel([(5,14,18,21,20+delta)]))
        require(bool(found)==(delta>22),f'relaxed contrast boundary wrong at delta {delta}')
        edges.append({'delta':delta,'boxes':found})
    return {'boxes':boxes,'passes':passes,'top_cutoff_sampled_y':int(.12*40),'contrast_boundary':edges}


def strict_fastpath_and_cache(ns):
    pixels=panel([(4,8,16,14,80),(28,19,41,25,80),(7,30,20,36,80)])
    original_foreground = {name: ns[name] for name in ('ctl_blobs', '_be_foreground_components') if name in ns}
    original_magnitude = ns['_rgb_abs_max']; thresholds = []
    class CheckedMagnitude(np.ndarray):
        def __gt__(self, threshold):
            thresholds.append(float(threshold))
            return np.asarray(self) > threshold
    def checked_magnitude(a, b):
        return original_magnitude(a, b).view(CheckedMagnitude)
    def forbidden_blobs(*args, **kwargs):
        raise AssertionError('strict >=3 path unnecessarily entered foreground component recovery')
    ns['_rgb_abs_max'] = checked_magnitude
    for name in original_foreground:
        ns[name] = forbidden_blobs
    try:
        boxes,passes=checked_scan(ns,pixels)
    finally:
        ns['_rgb_abs_max'] = original_magnitude
        ns.update(original_foreground)
    require(thresholds == [34, 34], 'strict >=3 path must evaluate only its two >34 masks and skip >22 masks')
    require(len(boxes)>=3 and passes==2,'strict >=3 path lost proposals or recomputed directional magnitudes')
    for x0,y0,x1,y1,_ in [(4,8,16,14,80),(28,19,41,25,80),(7,30,20,36,80)]:
        require(any(x0*999//56 <= b[0] <= x1*999//56 and y0*999//40 <= b[1] <= y1*999//40 for b in boxes),
                'strict early return lost a true button center')
    original=ns['_rgb_abs_max']; calls=[]
    def counted(a,b):
        value=original(a,b);calls.append(value);return value
    ns['_rgb_abs_max']=counted
    ns['be_production_ui_cache_clear']()
    try:
        fn=ns['be_production_ui_candidates'];kwargs=dict(episode=(1,1,1),crop=(0,0,112,80),visual_id=('jpeg','synthetic-A'))
        first=fn(pixels,**kwargs);after_miss=len(calls)
        require(not ns['_be_ui_cache_last_hit'],'cold production cache unexpectedly hit')
        second=fn(pixels.copy(),**kwargs)
        require(first is second and ns['_be_ui_cache_last_hit'] and len(calls)==after_miss,
                'identical visual/episode/crop did not reuse production cached boxes')
        require(first == boxes and after_miss == 2, 'production miss differs from uncached source or reused stale work')
        for change in ({'visual_id':('jpeg','synthetic-B')},{'crop':(1,0,112,80)},{'episode':(2,1,2)}):
            before=len(calls)
            refreshed=fn(pixels,**{**kwargs,**change})
            require(not ns['_be_ui_cache_last_hit'] and len(calls)==before+2,'cache drift did not recompute one gradient pair')
            require(refreshed == boxes, 'cache invalidation changed candidate bytes')
    finally:
        ns['_rgb_abs_max']=original;ns['be_production_ui_cache_clear']()
    return {'strict_boxes':boxes,'strict_directional_operations':passes,'strict_comparison_thresholds':thresholds,
            'foreground_recovery_sentinels':list(original_foreground),
            'cache_hit_extra_gradient_operations':0,
            'cache_invalidation_inputs':['visual_id','crop','episode'],
            'measurement_kind':'directional work and foreground fallback sentinel; no allocation-count assumption or latency claim'}


def internal_lines_and_bounds(ns):
    one=panel([(10,12,34,26,50)]);one[18,10:34]=20
    boxes,passes=checked_scan(ns,one)
    expected=(10*999//56,12*999//40,34*999//56,26*999//40)
    require(any(tuple(b[2:])==expected for b in boxes),'relaxed scan did not cross one internal row line')
    # A wider sampled canvas keeps the four vertical edge pixels below the
    # original row-line threshold; a narrow 56-pixel canvas would merge them
    # into one broad row group before line-pair selection is even reached.
    vertical=np.full((40,84,3),20,dtype=np.int16)
    vertical[12:26,10:46]=50;vertical[12:26,28]=20
    vertical_boxes,_=checked_scan(ns,vertical)
    expected_vertical=(10*999//84,12*999//40,46*999//84,26*999//40)
    require(any(tuple(b[2:])==expected_vertical for b in vertical_boxes),'relaxed scan did not cross one internal column line')
    two=panel([(10,12,34,28,50)]);two[16,10:34]=20;two[22,10:34]=20
    two_boxes,_=checked_scan(ns,two)
    forbidden=(10*999//56,12*999//40,34*999//56,28*999//40)
    require(not any(tuple(b[2:])==forbidden for b in two_boxes),'scan crossed more than one internal row line')
    crowded=panel([(x,y,x+7,y+4,90) for y in (6,13,20,27) for x in (4,16,28,40)])
    capped,_=checked_scan(ns,crowded)
    require(len(capped)==10,f'expected ten-box cap on crowded fixture, got {len(capped)}')
    for found in (boxes,vertical_boxes,two_boxes,capped):
        cells=[(b[0]//35,b[1]//35) for b in found]
        require(len(cells)==len(set(cells)),'duplicate normalized 35x35 center cell')
        require(all(len(b)==6 and all(0<=v<=999 for v in b) for b in found),'UI proposal contract changed')
    return {'one_internal_row_boxes':boxes,'one_internal_column_boxes':vertical_boxes,
            'passes':passes,'two_internal_line_boxes':two_boxes,
            'crowded_capped_boxes':capped,'dedup_grid':35,'max_boxes':10}


JOIN_CONTROLLER = '''def control(s):
    keys = set()
    keys.add('ArrowRight')
    keys.add('ArrowUp')
    keys.add('ArrowDown')
    keys.discard('ArrowDown')
    words = '  ARROWRIGHT  '.strip().lower().upper().lower().split()
    if words[0].startswith('arrow') and words[0].endswith('right'):
        return 'hold ' + '+'.join(sorted(keys))
    return ''
'''


def safe_methods_real_agent(ns):
    require(ns['_CTL_CONTAINER_CALLS']==OLD_METHODS|ADDED_METHODS,'method allowlist did not add exactly the nine requested methods')
    agent,info=new_agent(ns,command='')
    agent.gemma._ctl_advice('CODE:\n'+JOIN_CONTROLLER)
    require(agent.gemma.ctl is not None and agent.gemma.ctl.src==JOIN_CONTROLLER.strip(),'join controller did not mount through real advice parser')
    action=agent.step(observation(400,info),TOOLS)
    require(action.tool=='sequence','join-generated hold did not reach real Compiler/send')
    first=action.arguments['steps'][0]
    require(first['keys']==['ArrowRight','ArrowUp'] and first['duration_ms']>0,'join output action semantics wrong')
    return {'nine_methods':sorted(ADDED_METHODS),'controller_source':JOIN_CONTROLLER,
            'tool':action.tool,'arguments':action.arguments,
            'entry_path':'_ctl_advice -> Controller.call -> Agent.step -> Compiler/_send',
            'real_model_called':False}


def prohibited_forms(ns):
    cases={
        'format_private_class':"def control(s):\n    return '{0.__class__}'.format(s)",
        'format_globals':"def control(s):\n    return '{0.pixel.__globals__[CTL_SRC_MAX]}'.format(s)",
        'format_map':"def control(s):\n    return '{x}'.format_map({'x':1})",
        'format_builtin':"def control(s):\n    return format(1)",
        'pow_builtin':"def control(s):\n    return str(pow(2,100))",
        'pow_math':"def control(s):\n    return str(math.pow(2,100))",
        'pow_operator':"def control(s):\n    return str(2**100)",
        'private_single':"def control(s):\n    return str(s._cur)",
        'private_dunder':"def control(s):\n    return str(s.__class__)",
        'try_except':"def control(s):\n    try:\n        return ''\n    except Exception:\n        return ''",
        'try_finally':"def control(s):\n    try:\n        return ''\n    finally:\n        s.mem.clear()",
        'try_star':"def control(s):\n    try:\n        int('bad')\n    except* Exception:\n        s.mem.clear()\n    return ''",
        'raise':"def control(s):\n    raise ValueError('synthetic')",
        'decorator':"@str\ndef control(s):\n    return ''",
        'attribute_store':"def control(s):\n    s.t=1\n    return ''",
        'attribute_delete':"def control(s):\n    del s.mem\n    return ''",
        'indirect_subscript':"def control(s):\n    return s.mem['callable']()",
        'indirect_lambda':"def control(s):\n    return (lambda: '')()",
        'indirect_alias':"def control(s):\n    f=s.pixel\n    return str(f(0,0))",
    }
    rows=[];accepted=[]
    for name,source in cases.items():
        fn,reason=ns['ctl_compile'](source)
        rows.append({'name':name,'rejected':fn is None,'reason':reason})
        if fn is not None: accepted.append(name)
    require(not accepted,'prohibited forms accepted: '+repr(accepted))
    return {'cases':rows,'TryStar_note':'same exception-handler boundary as Try; newly closed Python 3.12 except* gap',
            'resource_isolation_claimed':False}


CASES=[
    ('G2_current_UI_and_dirs_in_actual_Coach_request',current_coach_request),
    ('G2_explicit_generic_examples_and_navigation_guidance',generic_examples),
    ('G2_low_contrast_single_double_and_strict_deficit',low_contrast),
    ('G2_relaxed_top_HUD_and_contrast_boundary',relaxed_hud_threshold),
    ('G2_strict_early_return_and_production_cache',strict_fastpath_and_cache),
    ('G2_one_internal_line_dedup_and_ten_cap',internal_lines_and_bounds),
    ('G3_nine_safe_methods_join_real_Agent_delivery',safe_methods_real_agent),
    ('G3_old_rejections_and_TryStar',prohibited_forms),
]


def run(candidate, output):
    candidate=Path(candidate).resolve();output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,fn in CASES:
        ns=None
        try:
            ns=load_notebook(candidate)
            details=fn(ns)
            row={'name':name,'status':'PASS','details':details}
        except Exception as exc:
            row={'name':name,'status':'FAIL','error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc()}
        finally:
            if ns is not None: cleanup(ns)
        rows.append(row);print(name,row['status'],row.get('error',''),flush=True)
    report={'candidate':str(candidate),'candidate_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest(),
        'test_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'runtime_loader_sha256':hashlib.sha256(Path(__file__).with_name('runtime_loader.py').read_bytes()).hexdigest(),
        'executed_at_utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,'platform':platform.platform(),
        'scope':'G2/G3 actual notebook source with synthetic UI and SDK surface; captured Coach request, no model or GPU.',
        'real_model_executed':False,'historical_42_CODE_NONE_resolved':None,'official_SDK_verified':False,
        'passed':sum(r['status']=='PASS' for r in rows),'failed':sum(r['status']=='FAIL' for r in rows),'tests':rows}
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('candidate',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();r=run(a.candidate,a.output);raise SystemExit(bool(r['failed']))
