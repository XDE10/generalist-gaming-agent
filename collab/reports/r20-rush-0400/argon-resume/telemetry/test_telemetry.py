from concurrent.futures import Future
from pathlib import Path
import json
import os
import sys
import types

HERE=Path(__file__).resolve().parent
RUSH=HERE.parents[1]
sys.path[:0]=[
    str(RUSH/'deadline/cpu-shape-130/upstream/o1'),
    str(RUSH/'deadline/cpu-shape-130/official'),
]
old=RUSH/'single-variable/release-artifacts/borrowed/agent.py'

def load(path, name):
    module=types.ModuleType(name)
    module.__file__=str(path)
    sys.modules[name]=module
    exec(compile(path.read_text(encoding='utf-8'),str(path),'exec'),module.__dict__)
    return module

baseline=load(old,'telemetry_original')
patched=load(HERE/'agent.py','telemetry_instrumented')
if 'GGA_CONTROLLER_AUDIT' in os.environ:
    del os.environ['GGA_CONTROLLER_AUDIT']
assert patched.QwenAgent().controller_audit is None
os.environ['GGA_CONTROLLER_AUDIT']='1'
game=patched.QwenAgent()
audit=game.controller_audit
assert audit is not None
plan="PLAN: preserve \n continuation\nNEXT: sequence\nCODE:\n"+chr(96)*3+"python\ndef control(s):\n    return 'PLAN: part of code'\n"+chr(96)*3+"\nACT: later\n"
def completed(text):
    future=Future()
    future.set_result(text)
    audit.coach_completed(future)
assert patched.ControllerAudit.reply_fields(plan)=={
    'PLAN':' preserve \n continuation\n','NEXT':' sequence\n',
    'CODE':'\n'+chr(96)*3+"python\ndef control(s):\n    return 'PLAN: part of code'\n"+chr(96)*3+'\n',
}
completed('CODE: none\n')
completed('CODE: keep\n')
completed(plan)
completed('PLAN: no source\n')
completed('CODE: malformed\n')
cancelled=Future()
cancelled.cancel()
audit.coach_completed(cancelled)
failed=Future()
failed.set_exception(RuntimeError('backend delivery failed'))
audit.coach_completed(failed)

valid="def control(s):\n    return 'tap ArrowUp'\n"
invalid_syntax="def control(s):\n    return (\n"
compile_exception="x = 1 / 0\ndef control(s):\n    return ''\n"
runtime_exception="def control(s):\n    return [][0]\n"
runtime_rejected="def control(s):\n    return [1]\n"
static_rejected="def control(s):\n    while True: pass\n"
inputs=patched.np.zeros((2,2,3),dtype=patched.np.int16)
for src in (valid, invalid_syntax, compile_exception, runtime_exception, runtime_rejected, static_rejected):
    of,oe=baseline.ctl_compile(src)
    nf,ne=patched.ctl_compile(src)
    assert (of is None,oe)==(nf is None,ne), src
    if of:
        old_result=baseline.Controller(of,src,0).call(inputs,None,0)
        new_result=patched.Controller(nf,src,0).call(inputs,None,0)
        assert old_result==new_result, src

for src in (invalid_syntax,compile_exception,static_rejected):
    patched.ctl_compile(src,audit)
for src in (valid,runtime_exception,runtime_rejected):
    fn,_=patched.ctl_compile(src,audit)
    patched.Controller(fn,src,0).call(inputs,None,0,audit=audit)
game._ctl_advice('CODE:\n'+valid)
game._ctl_advice('CODE:\n'+valid)
events=audit.drain()
result,end=audit.finish()
assert not end
completed('CODE: ignore after finalization\n')
assert not audit.drain()
expected=dict(CODE_NONE=1,CODE_KEEP=1,CODE_NEW=1,CODE_MISSING=1,CODE_OTHER=1,
              COMPILE_ERROR=2,COMPILE_REJECTED=1,RUNTIME_ERROR=1,RUNTIME_REJECTED=1,
              MOUNTED_OK=1,COMPILED_SAME_SOURCE=1)
assert result['coach_code_status_counts']==expected, result
assert {row['type'] for row in result['controller_exceptions_top3']}=={'SyntaxError','ZeroDivisionError','IndexError'}
assert result['coach_last_plan_and_code'][0]['NEXT']==' sequence\n'
assert len(events)==sum(expected.values())
(HERE/'verification.json').write_text(json.dumps(dict(summary=result,event_count=len(events)),indent=2)+'\n',encoding='utf-8')
print('PASS raw fields, delivery/cancel cutoff, compile/exec/runtime separation, default-off parity, and mount/renew counts')
