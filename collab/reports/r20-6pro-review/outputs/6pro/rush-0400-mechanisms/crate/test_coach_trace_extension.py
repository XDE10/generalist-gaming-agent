"""CPU-only behavior and identity tests for the read-only trace extension."""
import json
import unittest
from types import SimpleNamespace as NS
from coach_trace_extension import CoachTraceExtension

SHA="bd64619a0206bff35b330f47077058982ddb73c1"

class FakeImage:
    size=(2,2)
    mode="RGB"
    def tobytes(self):return bytes(range(12))

class Qwen:
    def __init__(self):self.fbox=(0,0,80,80);self._new_game()
    def _new_game(self):self.ctl=None;self.ctl_note="";self.ctl_events=[];self.last_elapsed=0
    def _plan_request(self,info,el,refused):return ("system",[FakeImage()],"prompt","SCREEN:",10,"plan")
    def _read_advice(self,out,el):
        self._ctl_advice(out)
        return ("applied",el)
    def _ctl_advice(self,out):
        if "bad code" in out:
            self.ctl_note="syntax error"
            self.ctl_events.append("reject")
        elif "CODE: none" in out:
            self.ctl=None;self.ctl_events.append("none")
        else:
            self.ctl=NS(src="def control(s): return 'hold ArrowLeft'",on=True,n=0,errors=0,err="",stopped="",last="",renewed=0)
            self.ctl_events.append("start")
    def _ctl_step(self,fail=False):
        if fail:raise RuntimeError("policy failure")
        if self.ctl:
            self.ctl.n+=1
            self.ctl.last="hold ArrowLeft"
        return ("action",0)

def obs(frame=4):
    return NS(frame=frame,elapsed_s=frame/20,image=b"fixture-image",
              last_action={"tool":"skip","ok":True,"dropped":[],"frame":frame},
              held={"keys":[],"buttons":[]},program=[],program_left_s=0)

class Tests(unittest.TestCase):
    def test_preserves_policy_results_and_raw_response(self):
        plain,instrumented=Qwen(),Qwen()
        cap=CoachTraceExtension(instrumented,SHA,evidence_state="CPU 功能验证")
        cap.begin_observation(obs())
        a=plain._plan_request({},1.2,""); b=instrumented._plan_request({},1.2,"")
        self.assertEqual(a[:1]+a[2:],b[:1]+b[2:])
        raw="PLAN: explore\nACT: tap ArrowLeft 1\nCODE: def control(s): return 'hold ArrowLeft'"
        self.assertEqual(plain._read_advice(raw,1.2),instrumented._read_advice(raw,1.2))
        self.assertEqual(plain._ctl_step(),instrumented._ctl_step())
        row={"frame":4,"tool":"skip"}
        self.assertIs(cap.extend_row(row),row)
        ext=row["audit_extension"]
        reply=next(x for x in ext["events"] if x["kind"]=="coach_reply_applied")
        self.assertEqual(reply["raw_response"],raw)
        self.assertEqual(reply["request"]["request_id"],"0:1")
        self.assertEqual(reply["request"]["crop_box"],[0,0,80,80])
        self.assertIsNone(reply["request"]["scene_epoch"])
        self.assertEqual(reply["fields"]["ACT"],"tap ArrowLeft 1")
        self.assertNotIn("NEXT",reply["fields"])
        self.assertTrue(ext["controller"]["on"])
        self.assertEqual(ext["attributable_action_effect"],"INSUFFICIENT_EVIDENCE")
        json.dumps(row,ensure_ascii=False)

    def test_compile_failure_none_and_lifecycle(self):
        q=Qwen();cap=CoachTraceExtension(q,SHA)
        cap.begin_observation(obs())
        q._plan_request({},0.2,"")
        q._read_advice("PLAN: x\nCODE: bad code",0.2)
        row=cap.extend_row({})
        lifecycle=[e for e in row["audit_extension"]["events"] if e["kind"]=="controller_lifecycle"]
        self.assertEqual(lifecycle[-1]["after"]["note"],"syntax error")
        self.assertEqual(lifecycle[-1]["events"],["reject"])
        q._read_advice("CODE: none",0.2)
        row=cap.extend_row({})
        self.assertEqual(row["audit_extension"]["controller"]["present"],False)

    def test_reset_invalidates_request_identity(self):
        q=Qwen();cap=CoachTraceExtension(q,SHA)
        cap.begin_observation(obs());q._plan_request({},1.2,"")
        q._new_game()
        q._read_advice("CODE: none",1.2)
        row=cap.extend_row({})
        reply=[e for e in row["audit_extension"]["events"] if e["kind"]=="coach_reply_applied"][-1]
        self.assertIsNone(reply["request"])
        self.assertEqual(reply["audit_episode"],1)

    def test_original_exception_preserved(self):
        q=Qwen();cap=CoachTraceExtension(q,SHA)
        with self.assertRaisesRegex(RuntimeError,"policy failure"):
            q._ctl_step(fail=True)
        row=cap.extend_row({})
        self.assertEqual(row["audit_extension"]["events"][-1]["uncaught_exception"],"RuntimeError")

    def test_sink_failure_does_not_change_request_or_action(self):
        def broken(*args):raise OSError("disk full")
        q=Qwen();cap=CoachTraceExtension(q,SHA,snapshot_sink=broken)
        cap.begin_observation(obs());request=q._plan_request({},0.2,"")
        self.assertEqual(request[2],"prompt")
        self.assertEqual(q._ctl_step(),("action",0))
        row=cap.extend_row({})
        self.assertIn("OSError",row["audit_extension"]["audit_errors"])

    def test_events_bounded_and_overflow_visible(self):
        q=Qwen();cap=CoachTraceExtension(q,SHA,max_events=2)
        for _ in range(4):q._ctl_step()
        row=cap.extend_row({})
        self.assertEqual(row["audit_extension"]["lost_events"],2)
        self.assertEqual(len(row["audit_extension"]["events"]),2)

    def test_close_restores_original_methods(self):
        q=Qwen();original=q._ctl_step
        cap=CoachTraceExtension(q,SHA);cap.close()
        self.assertEqual(q._ctl_step,original)

if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report={"evidence_state":"CPU 功能验证","tests_run":result.testsRun,
            "failures":len(result.failures),"errors":len(result.errors),"passed":result.wasSuccessful(),
            "scope":"Read-only capture semantics against bounded fake agent; no GPU score or real browser coverage."}
    from pathlib import Path
    Path(__file__).with_name("audit-capture-cpu-results.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    raise SystemExit(0 if result.wasSuccessful() else 1)
