"""Synthetic schema/arithmetic unit tests, never real release evidence.

No passing release packet is written. Even the valid parser fixture has
purpose=synthetic_schema_test and must return release decision BLOCK.
"""
import copy
import json
from pathlib import Path
import tempfile

from preflight import COMPONENTS, REQUIRED_ENV, GRID_FRAMES, paired_p95, percentile, read_json, validate
from source_audit import audit, check_identity

SHA = "a" * 64


def fixture():
    assets = [dict(asset_id=f"synthetic-{i:03}", source="synthetic_batch2:S37_prism_match3",
                   resolved_path=f"/fictional-fixture/frame-{i:03}.png", sha256="b"*64,
                   approval_ref="synthetic-approval-only", mechanism="match3") for i in range(68)]
    registration = dict(purpose="synthetic_schema_test", registrar="synthetic test, no independent review claimed",
                        candidate_sha256=SHA, commit="b"*40, runner_sha256="c"*64,
                        behavior_test_sha256="d"*64, paired_fixture_sha256="e"*64,
                        rtc_fixture_sha256="f"*64, development_manifest_sha256="1"*64,
                        paired_workload_sha256={"small":"2"*64,"worst":"3"*64},
                        approved_assets=assets, review_evidence_sha256={k:"4"*64 for k in COMPONENTS})
    profiles = {}
    for name in ("small", "worst"):
        workload = registration["paired_workload_sha256"][name]
        profiles[name] = dict(registered_sample_count=270, registered_warm_count=260,
            registered_workload_sha256=workload,
            raw_samples=[dict(sample_id=i, temperature="cold" if i<10 else "warm", total_ms=1.0,
                              baseline_ms=.9, workload_sha256=workload, baseline_workload_sha256=workload,
                              both_branches_executed=True) for i in range(270)])
    packet = dict(candidate_sha256=SHA, candidate_origin="independent_R21_review_build", commit="b"*40,
                  environment=REQUIRED_ENV.copy(), coach_think=2000, c3=0, runner_sha256="c"*64,
                  behavior_test_sha256="d"*64,
                  behavior14=[dict(id=i,candidate_sha256=SHA,passed=True,real_entry=True,assertion_count=1)
                              for i in range(1,15)],
                  paired_path=dict(candidate_sha256=SHA,fixture_sha256="e"*64,seed=7,
                                   p95_method="verify_r4_order_statistic",measurement_scope="complete_perception_paired_path",profiles=profiles),
                  rtc59=dict(candidate_sha256=SHA,fixture_sha256="f"*64,seed=42,coach_enabled=False,
                             injected_actor_latency_ms=350,measurement_scope="Agent.step",
                             registered_nonterminal_grid_frames=GRID_FRAMES.copy(),
                             rows=[dict(frame=f,state="called",agent_step_ms=5,action_tool="skip",active_program_coverage=False)
                                   for f in GRID_FRAMES]),
                  snapshots68=dict(candidate_sha256=SHA,manifest_sha256="1"*64,
                                   approved_asset_ids=[x["asset_id"] for x in assets],
                                   rows=[dict(x,admission_verified=True,candidate_count=1) for x in assets]),
                  no_route_and_admission={k:dict(independently_reviewed=True,passed=True,evidence_sha256="4"*64)
                                          for k in COMPONENTS})
    return packet, registration


def main():
    checks = []
    def case(name, change, expected="BLOCK"):
        packet, registration = fixture()
        change(packet, registration)
        result = validate(packet, SHA, registration)
        checks.append(dict(name=name, passed=result["schema_validation"] == expected and result["decision"] == "BLOCK",
                           expected_schema=expected, observed_schema=result["schema_validation"], release_decision=result["decision"]))
    def sample_edit(packet, fn):
        for profile in packet["paired_path"]["profiles"].values():
            fn(profile)
    case("synthetic_positive_cannot_release", lambda p,r: None, "PASS")
    case("candidate_identity_mismatch", lambda p,r:p.update(candidate_sha256="b"*64))
    case("registration_candidate_mismatch", lambda p,r:r.update(candidate_sha256="b"*64))
    case("nonhex_commit", lambda p,r:p.update(commit="z"*40))
    case("runner_self_consistency_does_not_replace_registration", lambda p,r:p.update(runner_sha256="5"*64,registered_runner_sha256="5"*64))
    case("missing_behavior_id", lambda p,r:p["behavior14"].pop())
    case("false_real_entry", lambda p,r:p["behavior14"][0].update(real_entry=False))
    case("unknown_behavior_outcome", lambda p,r:p["behavior14"][0].update(passed=None))
    case("behavior_boolean_assertion_count", lambda p,r:p["behavior14"][0].update(assertion_count=True))
    case("paired_one_sample_self_registration", lambda p,r:sample_edit(p,lambda v:v.update(registered_sample_count=1,registered_warm_count=1,raw_samples=[v["raw_samples"][10]])))
    case("paired_deleted_sample", lambda p,r:p["paired_path"]["profiles"]["small"]["raw_samples"].pop())
    def swap(p,r):
        x=p["paired_path"]["profiles"]["worst"]["raw_samples"]
        x[0]["temperature"],x[10]["temperature"]="warm","cold"
        x[10]["total_ms"]=999
    case("slow_sample_cannot_be_reclassified_cold",swap)
    case("paired_duplicate_sample",lambda p,r:p["paired_path"]["profiles"]["small"]["raw_samples"][11].update(sample_id=10))
    for value,label in ((float("nan"),"nan"),(float("inf"),"infinity"),(-1,"negative"),(True,"boolean")):
        case("paired_"+label,lambda p,r,value=value:p["paired_path"]["profiles"]["small"]["raw_samples"][10].update(total_ms=value))
    case("paired_exact_2ms_rejected",lambda p,r:sample_edit(p,lambda v:[x.update(total_ms=2) for x in v["raw_samples"]]))
    case("paired_just_below_2ms",lambda p,r:sample_edit(p,lambda v:[x.update(total_ms=1.999) for x in v["raw_samples"]]),"PASS")
    def quantile_boundary(p,r):
        for v in p["paired_path"]["profiles"].values():
            for i,x in enumerate(v["raw_samples"][10:]):x["total_ms"]=1.999 if i<247 else 100
    case("paired_original_order_statistic_preserved",quantile_boundary,"PASS")
    case("paired_partial_scope_rejected",lambda p,r:p["paired_path"].update(measurement_scope="helper_only"))
    case("paired_unequal_workload",lambda p,r:p["paired_path"]["profiles"]["small"]["raw_samples"][0].update(baseline_workload_sha256="9"*64))
    case("rtc_missing_grid",lambda p,r:p["rtc59"]["rows"].pop())
    def offset(p,r):
        p["rtc59"]["registered_nonterminal_grid_frames"]=[f+1 for f in GRID_FRAMES]
        for x in p["rtc59"]["rows"]:x["frame"]+=1
    case("rtc_arbitrary_59_frames_rejected",offset)
    case("rtc_injection_changed",lambda p,r:p["rtc59"].update(injected_actor_latency_ms=349))
    case("rtc_unknown_state",lambda p,r:p["rtc59"]["rows"][0].update(state="unknown"))
    case("rtc_nan",lambda p,r:p["rtc59"]["rows"][0].update(agent_step_ms=float("nan")))
    case("rtc_p50_exact45",lambda p,r:[x.update(agent_step_ms=45) for x in p["rtc59"]["rows"]])
    case("rtc_p95_exact85",lambda p,r:[x.update(agent_step_ms=85) for x in p["rtc59"]["rows"][-4:]])
    case("rtc_p95_just_below85",lambda p,r:[x.update(agent_step_ms=84.999) for x in p["rtc59"]["rows"][-4:]],"PASS")
    def missed(p,n):
        for x in p["rtc59"]["rows"][:n]:x.update(state="missed",agent_step_ms=None,action_tool=None,active_program_coverage=True)
    case("rtc_three_missed_separate_from_coverage",lambda p,r:missed(p,3),"PASS")
    case("rtc_four_missed_still_fail_when_covered",lambda p,r:missed(p,4))
    case("rtc_missed_zero_time_forbidden",lambda p,r:p["rtc59"]["rows"][0].update(state="missed",agent_step_ms=0,action_tool=None))
    case("snapshots67_rejected",lambda p,r:p["snapshots68"]["rows"].pop())
    case("snapshots_duplicate_rejected",lambda p,r:p["snapshots68"]["rows"].__setitem__(1,copy.deepcopy(p["snapshots68"]["rows"][0])))
    case("snapshots_five_zero",lambda p,r:[x.update(candidate_count=0) for x in p["snapshots68"]["rows"][:5]],"PASS")
    case("snapshots_six_zero",lambda p,r:[x.update(candidate_count=0) for x in p["snapshots68"]["rows"][:6]])
    case("snapshot_source_binding",lambda p,r:p["snapshots68"]["rows"][0].update(source="another_source"))
    def disguised_match3(p,r):
        for row in (p["snapshots68"]["rows"][0],r["approved_assets"][0]):
            row.update(source="synthetic_other",mechanism="ＭＡＴＣＨ-３")
    case("snapshot_match3_unicode_source_constraint",disguised_match3)
    case("snapshot_nested_sealed_origin",lambda p,r:p["snapshots68"]["rows"][0].update(provenance={"origin":"S24_gem_cascade"}))
    case("closure_review_digest_binding",lambda p,r:p["no_route_and_admission"]["runner"].update(evidence_sha256="9"*64))
    p,r=fixture()
    no_reg=validate(p,SHA)
    checks.append(dict(name="missing_independent_registration",passed=no_reg["decision"]=="BLOCK" and all(x["status"]=="BLOCK" for x in no_reg["gate_results"])))
    with tempfile.TemporaryDirectory(prefix="r21-schema-only-") as tmp:
        for body,name in (('{"x":1,"x":2}',"duplicate_json_key"),('{"x":NaN}',"json_nan")):
            f=Path(tmp)/"synthetic.json";f.write_text(body)
            try:read_json(f)
            except ValueError:ok=True
            else:ok=False
            checks.append(dict(name=name,passed=ok))
        nb=Path(tmp)/"synthetic.ipynb"
        nb.write_text(json.dumps({"cells":[{"cell_type":"code","source":["value=1\n"]}]}))
        proof=audit(nb);manifest=dict(candidate_sha256=proof["sha256"],code_cells=proof["code_cells"])
        check_identity(nb,manifest)
        nb.write_text(nb.read_text().replace("value=1","value=2"))
        try:check_identity(nb,manifest)
        except ValueError:ok=True
        else:ok=False
        checks.append(dict(name="actual_candidate_bytes_changed",passed=ok))
    return dict(scope="synthetic parser/schema unit tests only; zero real release evidence",checks=checks,
                passed=sum(x["passed"] for x in checks),total=len(checks))


if __name__=="__main__":
    result=main()
    print(json.dumps(result,indent=2))
    raise SystemExit(result["passed"]!=result["total"])
