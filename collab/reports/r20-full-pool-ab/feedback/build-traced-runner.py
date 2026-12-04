from pathlib import Path
import ast,zipfile
base=Path(__file__).resolve().parent
def patch(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b,1)
with zipfile.ZipFile(base/'cpu/payload-with-replicated-raw.zip') as z:
    runner=z.read('run_pair.py').decode()
    pr18=z.read('pr18/agent.py').decode()
runner=patch(runner,'import numpy as np','from trace_hooks import TimingTrace\nimport numpy as np')
runner=patch(runner,"if cpu_smoke and not raw_only:\n    raise ValueError('CPU smoke is limited to staged raw fixtures')\n",'')
runner=patch(runner,'next_report=240','next_report=240\ntrace=TimingTrace(frames)')
runner=patch(runner,'    truth=_terminal_truth(stack,game,frames,wild=False)',
             '    truth=_terminal_truth(stack,game,frames,wild=False)\n    trace.install(stack,game)')
runner=patch(runner,"        action=Action('skip') if cpu_smoke else agent.step(obs,tools)",
             "        began=time.perf_counter()\n        action=Action('skip') if cpu_smoke else agent.step(obs,tools)\n        actor_ms=(time.perf_counter()-began)*1000")
runner=patch(runner,'        receipt=game.handle_tool(action.tool,params)',
             "        receipt=game.handle_tool(action.tool,params)\n        trace.decision(obs,action,params,receipt,agent,{} if cpu_smoke else module.COACH_STATS,actor_ms)")
runner=patch(runner,'dst=Path(output)','dst=Path(output)\nresult["decision_trace"]=trace.save(dst.with_suffix(".trace.json.gz"),arm,key,seed)')
runner=patch(runner,"    agent=module.Agent()","    if arm=='pr18' and os.environ.get('GGA_RECEIPT_TEXT_ABLATION')=='1':\n        module.ReceiptAwareQwen._plan_request=module.QwenAgent._plan_request\n    agent=module.Agent()")
stage=base/'evaluate-fast.py'
ev=patch(stage.read_text(encoding='utf-8'),"str(root/'run_pair.py')","str(root/'run_pair_trace.py')")
ev=patch(ev,"        archive(target,f'{remote}/{key}/{arm}.json')",
    """        trace_path=target.with_suffix('.trace.json.gz')
        if trace_path.is_file():
            trace_dest=f'{remote}/{key}/{arm}.trace.json.gz'
            archive(trace_path,trace_dest)
            result['decision_trace']['drive']=trace_dest
        archive(target,f'{remote}/{key}/{arm}.json')""")
for name,code in [('run_pair_trace.py',runner),('evaluate-fast-traced.py',ev)]:
    ast.parse(code)
    (base/name).write_text(code,encoding='utf-8')
tree=ast.parse(pr18)
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ReceiptAwareQwen')
method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_plan_request')
snippet=ast.Module(body=[ast.ClassDef(name=cls.name,bases=[ast.Name('QwenAgent',ast.Load())],
    keywords=[],body=[method],decorator_list=[])],type_ignores=[])
class QwenAgent:
    def _plan_request(self,info,el,refused):
        return ('system',[], 'original coach prompt', 'prefill', 900)
ns={'QwenAgent':QwenAgent}
exec(compile(ast.fix_missing_locations(snippet),'pinned pr18 notebook','exec'),ns)
candidate=ns['ReceiptAwareQwen']()
candidate.input_receipts=[(12,'click','accepted','click 0.4 0.5')]
normal=candidate._plan_request({},1,False)
ablated=QwenAgent._plan_request(candidate,{},1,False)
assert normal[:2]+normal[3:]==ablated[:2]+ablated[3:]
assert normal[2].startswith(ablated[2]) and 'Official input receipts' not in ablated[2]
print('PR18 prompt-only toggle preserves four fields and removes only receipt text')
print('Trace runner and evaluator parse successfully')
