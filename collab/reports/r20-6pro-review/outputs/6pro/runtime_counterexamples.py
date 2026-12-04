"""Read-only CPU counterexamples against exact snapshot modules; no model/game execution.

Run under: unshare -Urn python3 -B runtime_counterexamples.py
AST extraction below executes the real availability method and dataclass only,
to avoid importing optional GPU/game dependencies. This is unit-level evidence.
"""
import ast
from collections import Counter
from dataclasses import dataclass, asdict
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'runtime_snapshot/src/game_compiler'
pkg = ModuleType('auditpkg')
pkg.__path__ = [str(SOURCE)]
sys.modules['auditpkg'] = pkg
from auditpkg.contracts import FrameStamp, FrameView, TargetHandle, TriState
from auditpkg.router import UUBRRouter
from auditpkg.router_tested import UUBRRouter as TestedRouter

namespace = dict(dataclass=dataclass, FrameStamp=FrameStamp, os=os)
tree = ast.parse((SOURCE / 'competition_orchestrator.py').read_text())
node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PolicyAvailability')
exec(compile(ast.Module(body=[node], type_ignores=[]), 'exact_PolicyAvailability', 'exec'), namespace)
tree = ast.parse((SOURCE / 'controller.py').read_text())
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CompilerController')
method = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == 'active_vlm_policy_mount')
node = ast.ClassDef(name='AvailabilityProbe', bases=[], keywords=[], body=[method], decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), 'exact_availability_method', 'exec'), namespace)
Probe = namespace['AvailabilityProbe']

def view(*, hazard=TriState.FALSE, mouse=True, keys=()):
    return FrameView(FrameStamp(1, 2, 100), (160, 120), {'mouse'} if mouse else {'keyboard'}, (),
        {'gameplay_confirmed': TriState.TRUE, 'scene_changed': TriState.FALSE, 'hazard_imminent': hazard},
        {}, {'allowed_move_keys': keys})

rows = []
v = view()
probe = Probe()
probe._last_stamp = v.stamp
probe._policy_availability_view = v
probe._policy_executable_stamp = None
probe._turn_counts = Counter(vlm_policy_v2_mounted=1)
binding = SimpleNamespace(mark_id='m1', handle_id='missing_target', is_active=lambda _: True)
probe._vlm_policy = SimpleNamespace(stamp=FrameStamp(1,2,80), expires_at_frame=160,
    role_bindings={'target': binding}, is_current=lambda stamp: stamp.same_generation(FrameStamp(1,2,80)) and stamp.frame < 160)
available = probe.active_vlm_policy_mount(20)
actual = UUBRRouter().route(v, (), has_valid_macro=True)
single_variable = UUBRRouter().route(v, (), has_valid_macro=available.roles_resolved)
assert not available.roles_resolved and not available.executable and not available.available
assert actual.mode == 'REUSE' and single_variable.mode == 'REQUEST_COMPILE'
rows.append({'case': 'installed_unresolved', 'policy_present': True,
    'availability': asdict(available), 'actual_route': asdict(actual), 'single_boolean_change_route': asdict(single_variable)})

target = TargetHandle('missing_target','ocr_button','m1',.5,.5,.1,.1,.9,160,2,1,source_frame=100)
probe._policy_availability_view = FrameView(v.stamp,v.viewport,v.capabilities,(target,),v.facts,v.metrics,v.input_state)
available = probe.active_vlm_policy_mount(20)
assert available.roles_resolved and not available.executable
rows.append({'case':'resolved_but_before_record_action', 'roles_resolved':available.roles_resolved,
    'executable':available.executable, 'warning':'Current tick resets executable stamp before routing; do not use this retrospective field as a prospective gate.'})

for label, vv in [('pointer_unknown',view(hazard=TriState.UNKNOWN)),
                  ('keyboard_unknown',view(hazard=TriState.UNKNOWN,mouse=False,keys=('ArrowRight',))),
                  ('high_hazard',view(hazard=TriState.TRUE))]:
    old = TestedRouter().route(vv,(),has_valid_macro=False)
    new = UUBRRouter().route(vv,(),has_valid_macro=False)
    rows.append({'case':label,'tested_845956':asdict(old),'current_9aa2cec':asdict(new)})
    if label=='pointer_unknown':
        assert old.mode=='REACTIVE' and new.mode=='REQUEST_COMPILE'
    else:
        assert old.mode==new.mode=='REACTIVE'

r=UUBRRouter()
budgeted=r.route(view(),(),has_valid_macro=False,measured_cost_by_kind={'request_wall':3.15},
    cost_kind='request_wall',estimated_next_gpu_s=1.58)
assert budgeted.rejection_reason=='budget_exhausted'
rows.append({'case':'default_budget_after_two_1_57s_calls','normal_gpu_limit':r.normal_gpu_limit,
    'spent':3.15,'estimate':1.58,'route':asdict(budgeted)})

output={'kind':'synthetic_cpu_unit_counterexamples','model_executed':False,'game_executed':False,
    'source_commit':'9aa2cec8223265dbbeef71525d671dacdad777c4',
    'comparison_commit':'845956420da1daba38cf5f73277488cd89536fa2',
    'network_devices':Path('/proc/net/dev').read_text(), 'network_routes':Path('/proc/net/route').read_text(),
    'passed_assertions':True,'cases':rows}
out=ROOT/'runtime_counterexamples.json'
out.write_text(json.dumps(output,ensure_ascii=False,indent=2))
print(json.dumps({'cases':len(rows),'passed':True,'output':str(out)},ensure_ascii=False))
