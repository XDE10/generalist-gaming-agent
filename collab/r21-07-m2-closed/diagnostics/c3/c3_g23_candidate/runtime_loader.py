"""Hermetic CPU loader of the actual notebook entry classes.

Runs cells 10, 13, 15, 16, 18 and 19, preserving their source. The unavailable
external SDK is represented only by Action/key-schema stubs. No cell 6/8/20,
model request, health probe, browser, GPU, competition asset or network runs.
This is a source-entry behavioral fixture, not the official 59-grid SDK runner.
"""
from __future__ import annotations
import contextlib
import dataclasses
import io
import json
import os
from pathlib import Path
import sys
import types
from concurrent.futures import Future


@dataclasses.dataclass
class Action:
    tool: str
    arguments: dict = dataclasses.field(default_factory=dict)

    @property
    def payload(self):
        return self.arguments


@dataclasses.dataclass
class Observation:
    frame: int
    image: bytes
    info: dict
    elapsed_s: float
    last_action: dict = dataclasses.field(default_factory=dict)
    program_left_s: float = 0.0
    program: tuple = ()
    held: dict = dataclasses.field(default_factory=lambda: {'keys': [], 'buttons': []})
    frames: tuple = ()
    history: tuple = ()


TOOLS = [
    {'name': 'sequence', 'parameters': {'properties': {'steps': {'maxItems': 200,
      'items': {'properties': {k: ({'maximum': 10000} if k == 'duration_ms' else {})
                              for k in ('keys', 'buttons', 'x', 'y', 'duration_ms')}}}}}},
    *[{'name': name, 'parameters': {'properties': {k: {} for k in keys}}}
      for name, keys in [('click', ('x', 'y', 'button')), ('press_key', ('key',)),
                         ('move', ('x', 'y')), ('drag', ('x1', 'y1', 'x2', 'y2')),
                         ('wait', ('duration_ms', 'release_inputs'))]],
]


def load_notebook(path, *, eyes=True, audit_path=None, flags=None):
    nb = json.loads(Path(path).read_bytes())
    def src(i): return ''.join(nb['cells'][i]['source'])
    prior_env = {k: os.environ.get(k) for k in ('GGA_RTC_PREFETCH', 'GGA_RTC_OPEN_HOLD_FIX',
        'GGA_BORROWED_EYES_CTL', 'GGA_EYES_R4', 'GGA_DEFEAT_MODAL_HANDOFF',
        'GGA_CONTROLLER_AUDIT', 'GGA_CONTROLLER_AUDIT_PATH')}
    os.environ.update(GGA_RTC_PREFETCH='1', GGA_RTC_OPEN_HOLD_FIX='1',
        GGA_BORROWED_EYES_CTL='1' if eyes else '0', GGA_EYES_R4='1',
        GGA_DEFEAT_MODAL_HANDOFF='0', GGA_CONTROLLER_AUDIT='1')
    if flags:
        if set(flags) - set(prior_env):
            raise ValueError('unsupported fixture environment override')
        os.environ.update(flags)
    if audit_path:
        os.environ['GGA_CONTROLLER_AUDIT_PATH'] = str(audit_path)
    else:
        os.environ['GGA_CONTROLLER_AUDIT_PATH'] = os.devnull
    protocol = types.ModuleType('gga.protocol')
    protocol.Action = Action
    protocol.NAMED_KEYS = {'ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Space','Enter','Escape',
                           'Tab','Shift','Control','Backspace','Alt','Home','End','Delete','Insert',
                           'PageUp','PageDown', *['F'+str(i) for i in range(1,13)]}
    protocol.normalize_key = lambda x: x.strip() if len(x.strip()) > 1 else x.strip().lower()
    protocol.valid_key = lambda x: isinstance(x, str) and (len(x) == 1 or x in protocol.NAMED_KEYS)
    package = types.ModuleType('gga')
    package.protocol = protocol
    sys.modules['gga'] = package
    sys.modules['gga.protocol'] = protocol
    ns = {'__name__': 'hermetic_candidate', '__file__': str(path), 'Path': Path,
          'FLASH_URL': 'http://127.0.0.1:1', 'SERVED_MODEL_NAME': 'cpu-fixture-only',
          'FLASH_PROC': None, 'FLASH_ARGS': None, 'NOTEBOOK_START_TIME': 0,
          '_flash_healthy': lambda *a, **k: False}
    try:
        exec(compile(src(10), str(path) + ':cell10', 'exec'), ns)
        def no_network(*args, **kwargs):
            raise AssertionError('The CPU fixture must never call model inference')
        ns['MANAGER'] = types.SimpleNamespace(ready=lambda: True, generate=no_network,
            timing=dict(ACT_SECONDS=.25, PLAN_EVERY_S=15., PLAN_MIN_GAP_S=6.,
                        ACT_MAX_TOKENS=56, PLAN_MAX_TOKENS=1000, PLAN_SECONDS=2.5))
        exec(compile(src(13), str(path) + ':cell13', 'exec'), ns)
        ns['BACKGROUND_COACH'].available = lambda: False
        for i in (15, 16, 18):
            header, body = src(i).split('\n', 1)
            assert header.startswith('%%writefile ')
            name = Path(header.split(None, 1)[1]).stem
            module = types.ModuleType(name)
            module.__file__ = str(path) + f':cell{i}'
            sys.modules[name] = module
            exec(compile(body, module.__file__, 'exec'), module.__dict__)
        exec(compile(src(19), str(path) + ':cell19', 'exec'), ns)
        ns['CROP'] = False
        ns['_fixture_agents'] = []
        ns['_fixture_source'] = str(path)
        return ns
    finally:
        for key, value in prior_env.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value


def new_agent(ns, *, command='hold ArrowRight', start=20.0):
    info = {'width':112, 'height':80, 'fps':20, 'grid_frames':4,
            'description':'CPU synthetic interaction', 'controls':'Arrow keys and mouse',
            'scene_epoch':0, 'reset_epoch':0}
    with contextlib.redirect_stdout(io.StringIO()):
        a = ns['Agent']()
        a._new_game(info)
    a.last_elapsed = a.gemma.last_elapsed = start
    a.gemma.desc = info['description']
    a.gemma.table = ns['ToolTable'](TOOLS)
    a.gemma._tools_id = id(TOOLS)
    fn, why = ns['ctl_compile']('def control(s):\n    return ' + repr(command))
    assert fn is not None, why
    a.gemma.ctl = ns['Controller'](fn, command, start)
    ns['_fixture_agents'].append(a)
    return a, info


def observation(frame, info, *, left=0.0, receipt=None, program=(), color=(25,25,25), held=None):
    from PIL import Image
    b = io.BytesIO()
    Image.new('RGB', (info['width'],info['height']), color).save(b, format='PNG')
    raw = b.getvalue()
    return Observation(frame, raw, info, frame/20,
       receipt or dict(tool='skip', ok=True, received_frame=frame-1, frame=frame),
       left, tuple(program), held or {'keys': [], 'buttons': []},
       tuple((f/20,raw) for f in range(max(0,frame-3),frame+1)))


def cleanup(ns):
    for a in ns.get('_fixture_agents', []):
        if hasattr(a.gemma, 'rtc_actor'):
            a.gemma.rtc_actor.invalidate()
            a.gemma.rtc_actor.pool.shutdown(wait=True, cancel_futures=True)
    ns['BACKGROUND_COACH'].pool.shutdown(wait=True, cancel_futures=True)


def ready_future(value=None, *, running=False):
    f = Future()
    if running: f.set_running_or_notify_cancel()
    else: f.set_result(value)
    return f
