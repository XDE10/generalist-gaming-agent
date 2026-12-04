"""Deterministic CPU controller reproduction. Run with the repository root as cwd."""
import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tests")]
from test_wave16_pr3_refresh_transaction_and_coverage import (
    ActionLedger, CompiledPolicyArtifact, CompilerController, LiveControllerAndCoverageTests,
    SemanticRoleBinding, TargetHandle, TriState, _Backend, _spec,
)

FLAG = "GGC_BINDING_REQUERY"

def run(kind, enabled, *, eligible=True):
    tuning = {FLAG: "1" if enabled else "0", "GGC_DISABLE_CPG": "0",
              "GGC_OPTION_EXECUTOR": "0", "GGC_CONTROL_RECOVERY": "0", "GGC_QUEUE_CONTEXT": "0"}
    with patch.dict(os.environ, tuning):
        backend = _Backend()
        ctrl = CompilerController(backend, v11_perception=False, compile_cooldown_frames=0)
        try:
            ledger = ActionLedger()
            inputs, _ = LiveControllerAndCoverageTests._tick(ctrl, ledger, 100)
            build = ctrl.builder.build
            bound_target = "track_1" if kind == "live_track" else "bound-ui"
            def build_view(*args, **kwargs):
                view = build(*args, **kwargs)
                stamp = view.stamp
                target = TargetHandle(bound_target, "ocr_button", bound_target, .5, .5, .1, .1,
                                      .9, 108 if kind == "resolved" else 99, stamp.scene_epoch,
                                      stamp.episode_epoch, source_frame=96)
                if kind in {"resolved", "live_track"}:
                    targets = (target,) if kind == "resolved" else ()
                elif kind == "expired_target":
                    targets = (target,)
                else:
                    targets = ()
                source = {"source_advanced": eligible, "picture_source_frame": stamp.frame,
                          "observed_frame": stamp.frame}
                return replace(view, capabilities=frozenset({"mouse"}), targets=targets,
                               facts={**view.facts, "hazard_imminent": TriState.FALSE,
                                      "gameplay_confirmed": TriState.TRUE, "scene_changed": TriState.FALSE},
                               input_state={**view.input_state, "allowed_move_keys": (),
                                            "observation_freshness": source})
            view = build_view(*inputs, plan_failed=False)
            stamp = view.stamp
            binding = SemanticRoleBinding(bound_target, "reward", stamp.episode_epoch, stamp.scene_epoch,
                                          96, 128, .9, bound_target)
            artifact = CompiledPolicyArtifact(_spec(), replace(stamp, frame=96),
                                              {} if kind == "no_bindings" else {bound_target: binding})
            ctrl._mount_vlm_policy(artifact)
            routing = []
            route_impl = ctrl.router.route
            def capture(*args, **kwargs):
                decision = route_impl(*args, **kwargs)
                routing.append((kwargs["has_valid_macro"], decision))
                return decision
            with patch.object(ctrl.builder, "build", side_effect=build_view),                     patch.object(ctrl.router, "route", side_effect=capture):
                ctrl.tick(*inputs, can_control=True, allow_recovery=False)
            assert ctrl.worker.drain(2)
            reuse_input, decision = routing[-1]
            availability = ctrl.active_vlm_policy_mount(20)
            return dict(case=kind, flag_enabled=enabled, fresh=eligible,
                        router_has_valid_macro=reuse_input, route=decision.mode, reason=decision.reason,
                        offers=ctrl.worker.stats()["accepted"], cpu_backend_calls=len(backend.requests),
                        policy_retained=ctrl._vlm_policy is artifact, policy_mounted=availability is not None,
                        reported_roles_resolved=availability.roles_resolved, executable_stamp_recorded=ctrl._policy_executable_stamp == stamp)
        finally:
            ctrl.close()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--expect", choices=("before", "after"), required=True)
    args=parser.parse_args()
    cases=(run("missing", False), run("missing", True), run("resolved", True),
           run("no_bindings", True), run("expired_target", True), run("live_track", True),
           run("missing", True, eligible=False))
    print(json.dumps({"revision":subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, env={k: v for k, v in os.environ.items() if k != "GIT_CONFIG_COUNT"}).strip(),
                      "expect":args.expect,"evidence":"real CPU controller/router/worker with synthetic frame and backend",
                      "cases":cases}, indent=2))
    assert all(case["policy_retained"] for case in cases)
    for index, case in enumerate(cases):
        changed = args.expect == "after" and index in (1, 4, 6)
        assert case["router_has_valid_macro"] is (not changed), case
        assert case["route"] == ("REQUEST_COMPILE" if changed else "REUSE"), case
        expected_offer = int(changed and case["fresh"])
        assert case["offers"] == case["cpu_backend_calls"] == expected_offer, case

if __name__=="__main__":
    main()
