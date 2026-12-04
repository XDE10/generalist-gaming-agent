import ast
from collections import deque
import difflib
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

base=Path(__file__).resolve().parent
with zipfile.ZipFile(base/"payload-with-replicated-raw.zip") as archive:
    baseline=archive.read("pr18/agent.py").decode()
    upstream=archive.read("upstream/agent.py").decode()
old="        if not self.input_receipts:\n            return request"
new="        if os.environ.get('GGA_COACH_RECEIPT_PROMPT', '1') == '0' or not self.input_receipts:\n            return request"
assert baseline.count(old)==1
candidate=baseline.replace(old,new,1)
compile(candidate,"pr18-no-receipt-prompt.py","exec")

def receipt_class(src):
    return next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=="ReceiptAwareQwen")

class QwenAgent:
    def _plan_request(self,info,el,refused):
        return ("system",["synthetic-image"],"Recent inputs:\nArrowUp","SCREEN:",100,"plan",None,object())
    def _finish(self,entry):
        self.finished.append(entry["cmd"])
def load(src):
    ns={"QwenAgent":QwenAgent,"os":os,"deque":deque,"FROZEN_EPS":0.004}
    exec(compile(ast.Module(body=[receipt_class(src)],type_ignores=[]),"receipt-agent-fixture","exec"),ns)
    return ns["ReceiptAwareQwen"]()
def record(agent):
    agent.input_receipts=deque(maxlen=8)
    agent.finished=[]
    agent.log=[]
    for issued,frame,ok,tool in [(12,16,True,"press_key"),(16,20,False,"press_key"),(20,24,True,"skip")]:
        entry=dict(source_frame=issued,tool="press_key",receipt="unknown",cmd="ArrowUp",ops=[1],change=.2,active=.2)
        agent.next_entry=entry
        agent._record_receipt(SimpleNamespace(frame=frame,last_action=dict(frame=frame,received_frame=issued,ok=ok,tool=tool)))
        agent._finish(entry)
        agent.log.append(entry)
    return tuple(r["receipt"] for r in agent.log),tuple(agent.finished),agent._last_good()

if __name__=="__main__":
    original,updated=load(baseline),load(candidate)
    original_state=record(original)
    updated_state=record(updated)
    assert original_state==updated_state==(('accepted','refused','unknown'),('ArrowUp',),[1])
    def prompt(agent):
        return agent._plan_request({},2,False)[:-1]
    initial=prompt(original)
    prior=os.environ.pop("GGA_COACH_RECEIPT_PROMPT",None)
    try:
        with_text=prompt(updated)
        os.environ["GGA_COACH_RECEIPT_PROMPT"]="0"
        without_text=prompt(updated)
    finally:
        os.environ.pop("GGA_COACH_RECEIPT_PROMPT",None)
        if prior is not None: os.environ["GGA_COACH_RECEIPT_PROMPT"]=prior
    assert initial==with_text
    assert without_text[:2]==with_text[:2] and without_text[3:]==with_text[3:]
    assert with_text[2].startswith(without_text[2]) and "Official input receipts" not in without_text[2]
    assert "Recent inputs:" in without_text[2]
    assert [line for line in difflib.ndiff(baseline.splitlines(),candidate.splitlines()) if line.startswith(("- ","+ "))]==["- "+old.splitlines()[0],"+ "+new.splitlines()[0]]
    config=[next(line for line in src.splitlines() if line.startswith("COACH_THINK =")) for src in (upstream,baseline,candidate)]
    assert all(line.startswith("COACH_THINK = 2000") for line in config)
    out=base/"pr18-no-receipt-prompt.py"
    out.write_bytes(candidate.encode())
    artifact=dict(test="offline source-derived transcript fixture",ablation_environment={"GGA_COACH_RECEIPT_PROMPT":"0"},
        checks=["default PR18 transcript identical","only the appended Coach text removed","accepted/refused/unknown receipt semantics unchanged",
                "noop/repeat acceptance gating preserved","regular recent input history remains","all Coach budgets 2000","one source line changed"],
        default_coach_text=with_text[2],ablation_coach_text=without_text[2],receipt_states=updated_state,
        baseline_sha256=hashlib.sha256(baseline.encode()).hexdigest(),candidate_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    (base/"pr18-no-receipt-prompt-cpu.json").write_text(json.dumps(artifact,indent=2),encoding="utf-8")
    print("verified",len(artifact["checks"]),"CPU invariants",out.name,flush=True)
