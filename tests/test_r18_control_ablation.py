"""CPU audit-schema fixtures, never synthetic official gameplay scores."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run_r16_c0_paired as c0
from scripts import run_r18_control_ablation as r18
from tests.test_r16_c0_paired import fixture_plan as c0_fixture_plan, fixture_artifacts as c0_fixture_artifacts, digest


def fixture_plan():
    baseline = c0_fixture_plan()
    normalization = {"path": "/neutral/calibration.json", "sha256": digest("neutral-600-calibration"),
                     "entries": {row["entry_id"]: {"reference": 1.} for row in baseline["selected"]}}
    return r18.build_plan(r18.default_config(), sources={"sources_sha256": baseline["sources_sha256"], "selected": baseline["selected"]},
                          bundle=baseline["bundle"], model_arms=baseline["arms"], warmup=baseline["warmup"], normalization=normalization)


def fixture_artifacts(plan):
    old = c0_fixture_artifacts(c0_fixture_plan())
    output = []
    for task in plan["tasks"]:
        name = task["arm"]
        variant, arm = plan["config"]["variants"][name], plan["arms"][name]
        template = next(x for x in old if x["task"]["seed"] == task["seed"] and x["task"]["arm"] == arm["arm"])
        artifact = copy.deepcopy(template)
        artifact.update(schema="r18_control_task_v1", task=task, plan_sha256=plan["plan_sha256"],
                        config_sha256=plan["config_sha256"], normalization_sha256=plan["normalization"]["sha256"],
                        preflight={"passed": True, "checks": [{"name": name, "passed": True, "issues": []} for name in sorted(r18.PREFLIGHT_GATES)]})
        artifact["run_identity"]["flags"] = r18.variant_environment(variant, arm)
        artifact["warmup_output"]["telemetry"]["accounting_mode"] = variant["budget"]["accounting_mode"]
        for row in artifact["rows"]:
            row["effective_budget"] = {**variant["budget"], "normal_consult_limit": 12 if name in {"Q0", "QH"} else 24}
            metrics = {key: 0 for key in r18.CONTROL_COUNTS}
            metrics.update(observed_episode_frames=12000, receipt_confirmed_input_coverage=0.,
                           coverage_definition="known_model_input_frames/observed_episode_frames",
                           completion_status_counts={"ready": 1}, reply_age_frame_bins={"4": 1})
            diagnostics = {key: 0 for key in r18.PROGRAM_COUNTS}
            diagnostics.update(control_metrics=metrics, r18_features=variant["features"], router_rejections={})
            delta = dict.fromkeys(c0.WORKER_COUNTERS, 0)
            delta.update(accepted=1, started=1, finished=1, schema_valid=1, gpu_seconds=1., latency_ms_total=1000.)
            row.update(first_verified_control_frame=None, effective_policy_coverage=0., game_wall_s=1.,
                       compiler_diagnostics=diagnostics, worker_episode_delta=delta)
            telemetry = row["recent_completions"][0]["telemetry"]
            telemetry.update(accounting_mode=variant["budget"]["accounting_mode"], request_features=variant["features"], coach_context_bytes=0,
                             program_output=False,
                             request_kind="coach" if variant["features"]["episode_memory"] or variant["features"]["program_runtime"] else "compile")
            if variant["features"]["temporal_evidence"]:
                telemetry["input_contract"]["image_count"] = 1
                telemetry.update(event_image_count=1, event_frame_roles=["current"], document_epoch=0)
        output.append(artifact)
    return output


class R18AblationTests(unittest.TestCase):
    def test_plan_executes_without_models_or_official_package(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            run = subprocess.run([sys.executable, str(r18.ROOT / "scripts/run_r18_control_ablation.py"),
                                  "--plan", "--output", str(path)], capture_output=True, text=True, timeout=10)
            self.assertEqual(run.returncode, 0, run.stderr)
            plan = json.loads(path.read_text())
        self.assertEqual(plan["status"], "PLAN_ONLY_INPUTS_UNBOUND")
        self.assertFalse(plan["live_executed"])
        self.assertIsNone(plan["selected"])
        self.assertNotIn("rows", plan)
        self.assertEqual(len(plan["tasks"]), 27)
        r18.verify_plan(plan)

    def test_independent_hero_budget_and_cumulative_mechanism_contracts(self):
        variants = r18.VARIANTS
        q0, qh, qb = (copy.deepcopy(variants[x]) for x in ("Q0", "QH", "QB"))
        qh["hero_fine_grid"] = False
        qb["budget"] = q0["budget"]
        self.assertEqual(qh, q0)
        self.assertEqual(qb, q0)
        for before, after, changed in (("QHB", "QC", "control_recovery"), ("QC", "QT", "temporal_evidence"),
                                       ("QT", "QM", "episode_memory"), ("QM", "QP", "program_runtime")):
            left, right = copy.deepcopy(variants[before]), copy.deepcopy(variants[after])
            right["features"][changed] = False
            self.assertEqual(left, right)
        gemma = copy.deepcopy(variants["GEMMA_C0"])
        gemma["model_arm"] = "qwen"
        self.assertEqual(gemma, variants["QB"])
        self.assertEqual(c0.load_config(r18.ROOT / "configs/r16_c0.json")["budget"], c0.BUDGET)

    def test_config_and_plan_reject_short_horizon_or_hidden_switch(self):
        for change in (lambda c: c.update(episode_seconds=120), lambda c: c["variants"]["Q0"]["features"].update(program_runtime=True),
                       lambda c: c.update(seeds=[0]), lambda c: c["variants"]["Q0"]["budget"].update(max_consults=99)):
            config = r18.default_config()
            change(config)
            with self.subTest(change=change), self.assertRaises(c0.C0Error):
                r18.validate_config(config)
        plan = fixture_plan()
        plan["config"]["episode_seconds"] = 120
        plan["config_sha256"] = c0._sha(c0._canonical(plan["config"]))
        plan["plan_sha256"] = c0._sha(c0._canonical({k:v for k,v in plan.items() if k != "plan_sha256"}))
        with self.assertRaises(c0.C0Error):
            r18.verify_plan(plan)

    def test_missing_inputs_never_form_a_bound_plan(self):
        with self.assertRaises(c0.C0Error):
            r18.build_plan(r18.default_config(), bundle={})

    def test_old_calibration_cannot_be_relabeled_as_600_seconds(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            artifact = root / "evidence.json"
            artifact.write_text('{"actual_horizon":120}')
            source = {"entry_id": "neutral", "normalization_sha256": digest("normalizer")}
            sources = {"sources_sha256": digest("sources"), "selected": [source]}
            doc = {"schema": "r18_normalization_v1", "sources_sha256": sources["sources_sha256"], "episode_seconds": 600, "fps": 20,
                   "entries": {"neutral": {"reference": 1., "calibration_seconds": 120,
                                            "normalization_sha256": source["normalization_sha256"],
                                            "calibration_artifact": str(artifact), "calibration_sha256": c0._sha(artifact.read_bytes())}}}
            path = root / "normalization.json"
            path.write_text(json.dumps(doc))
            with self.assertRaises(c0.C0Error):
                r18.load_normalization(path, sources)
            # Altering the wrapper does not change the old evidence's horizon.
            doc["entries"]["neutral"]["calibration_seconds"] = 600
            path.write_text(json.dumps(doc))
            with self.assertRaises(c0.C0Error):
                r18.load_normalization(path, sources)
            artifact.write_text(json.dumps({"schema": "r18_reference_calibration_v1", "source_entry_id": "neutral",
                                           "sources_sha256": sources["sources_sha256"], "normalization_sha256": source["normalization_sha256"],
                                           "reference": 1., "episode_seconds": 600, "fps": 20, "actual_terminal_frame": 12000}))
            doc["entries"]["neutral"]["calibration_sha256"] = c0._sha(artifact.read_bytes())
            path.write_text(json.dumps(doc))
            self.assertEqual(r18.load_normalization(path, sources)["episode_seconds"], 600)

    def test_audit_fixtures_cover_all_contrasts_without_official_claim(self):
        plan = fixture_plan()
        result = r18.compare_artifacts(plan, fixture_artifacts(plan))
        self.assertEqual(result["status"], "AUDITED_COMPLETE")
        self.assertEqual(len(result["contrasts"]), 9)
        self.assertIsNone(result["kaggle_public_score"])
        self.assertIsNone(result["official_target_met"])
        self.assertEqual(result["diagnostics"]["Q0"]["accepted_consults"], 6)

    def test_zero_consult_game_is_retained_with_its_observed_result(self):
        plan = fixture_plan()
        artifacts = fixture_artifacts(plan)
        row = artifacts[0]["rows"][0]
        row["actual_budget"].update(accepted_consults=0, charged_inference_s=0.)
        row.update(generation_attempts=0, generation_errors=0, recent_completions=[])
        row["worker_episode_delta"] = dict.fromkeys(c0.WORKER_COUNTERS, 0)
        row["compiler_diagnostics"]["control_metrics"].update(completion_status_counts={}, reply_age_frame_bins={})
        result = r18.compare_artifacts(plan, artifacts)
        self.assertEqual(result["diagnostics"]["Q0"]["game_seeds"], 6)
        self.assertEqual(result["diagnostics"]["Q0"]["accepted_consults"], 5)
        row["actual_budget"]["charged_inference_s"] = .1
        with self.assertRaises(c0.C0Error):
            r18.audit_task(artifacts[0], plan)

    def test_missing_or_mismatched_evidence_blocks_comparison(self):
        changes = [lambda a: a["rows"][0].update(normalized_score=None),
                   lambda a: a["rows"][0].update(actual_terminal_frame=2400),
                   lambda a: a["rows"][0].update(score_reference=2.),
                   lambda a: a["rows"][0].pop("effective_policy_coverage"),
                   lambda a: a["preflight"].update(passed=False),
                   lambda a: a["preflight"]["checks"][0].update(name="unrelated"),
                   lambda a: a["run_identity"]["flags"].update(GGC_HERO_FINE_GRID="1"),
                   lambda a: a["rows"][0]["worker_episode_delta"].update(started=2),
                   lambda a: a["rows"][0]["compiler_diagnostics"]["control_metrics"].update(receipt_confirmed_input_coverage=.5),
                   lambda a: a["rows"][0]["compiler_diagnostics"]["control_metrics"].update(observed_episode_frames=0),
                   lambda a: a["rows"][0]["compiler_diagnostics"].update(program_mounted=1),
                   lambda a: a["rows"][0]["recent_completions"][0]["telemetry"]["request_features"].update(temporal_evidence=True)]
        for change in changes:
            plan = fixture_plan()
            artifact = fixture_artifacts(plan)[0]
            change(artifact)
            with self.subTest(change=change), self.assertRaises(c0.C0Error):
                r18.audit_task(artifact, plan)

    def test_runtime_without_readonly_snapshot_blocks_before_asset_verification(self):
        with self.assertRaises(c0.C0Error):
            r18.require_readonly_qwen_snapshot(fixture_plan()["arms"]["Q0"])
        # Gemma remains the frozen BF16 native arm; the Qwen rule is not applied.
        r18.require_readonly_qwen_snapshot(fixture_plan()["arms"]["GEMMA_C0"])

    def test_cpu_arm_binding_and_live_guard_both_forward_readonly_verification(self):
        from src.game_compiler.vllm_backend import BackendRouteSpec

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, proof, snapshot = (root / name for name in ("manifest.json", "proof.json", "snapshot.json"))
            for path in (manifest, proof, snapshot):
                path.write_text("{}")
            route = BackendRouteSpec(endpoint="http://127.0.0.1:8123", model="neutral-alias", profile_id=c0.QWEN_PROFILE,
                                     asset_manifest=str(manifest), asset_manifest_sha256=c0._sha(manifest.read_bytes()),
                                     runtime_proof=str(proof), strict_model_identity=True,
                                     chat_template_kwargs={"enable_thinking": False},
                                     readonly_snapshot=str(snapshot), readonly_snapshot_sha256=c0._sha(snapshot.read_bytes()))
            document = {"schema": "r16_c0_arm_v1", "arm": "qwen", "backend_route_spec": route.to_dict(),
                        "provenance": {"model_revision": "ab" * 20, **{key: digest(key) for key in c0.PROVENANCE[1:]}}}
            path = root / "arm.json"
            path.write_text(json.dumps(document))
            assets = SimpleNamespace(verified_metadata={"served_model": "neutral-alias", "model_revision": "ab" * 20})
            # This verifies argument plumbing. The actual immutable filesystem
            # and profile checks have separate tiny-file negative regressions.
            with patch("src.game_compiler.qwen_profile.verify_qwen_manifest", return_value=assets) as verify:
                arm = c0.load_arm(path, "qwen")
                r18.require_readonly_qwen_snapshot(arm)
                self.assertEqual(verify.call_count, 2)
                for call in verify.call_args_list:
                    self.assertEqual(call.kwargs, {"readonly_snapshot_path": str(snapshot),
                                                   "readonly_snapshot_sha256": route.readonly_snapshot_sha256})
                snapshot.write_text('{"changed":true}')
                with self.assertRaises(c0.C0Error):
                    r18.require_readonly_qwen_snapshot(arm)
                self.assertEqual(verify.call_count, 2)

    def test_generated_programs_and_receipt_exposure_are_distinct_from_availability(self):
        plan = fixture_plan()
        artifacts = fixture_artifacts(plan)
        artifact = next(a for a in artifacts if a["task"]["arm"] == "QP")
        row = artifact["rows"][0]
        row["effective_policy_coverage"] = .75
        row["recent_completions"][0]["telemetry"]["program_output"] = True
        row["worker_episode_delta"]["program_outputs"] = 1
        row["compiler_diagnostics"].update(program_mounted=1, program_proposed=3, program_dispatched=2)
        row["compiler_diagnostics"]["control_metrics"].update(receipt_confirmed_model_frames=1200,
                                                             receipt_confirmed_input_coverage=.1,
                                                             model_dispatched=2, model_receipts_accepted=1,
                                                             model_receipts_unconfirmed=1)
        result = r18.compare_artifacts(plan, artifacts)["diagnostics"]["QP"]
        self.assertEqual(result["program_totals"]["program_outputs"], 1)
        self.assertEqual(result["program_totals"]["program_dispatched"], 2)
        self.assertEqual(result["mean_effective_policy_coverage"], .75 / 6)
        self.assertAlmostEqual(result["mean_receipt_confirmed_input_coverage"], .1 / 6)

    def test_temporal_audit_checks_current_first_and_real_image_count(self):
        for change in (lambda t: t.update(event_frame_roles=["before"]), lambda t: t.update(event_image_count=3),
                       lambda t: t.update(document_epoch=None), lambda t: t["input_contract"].update(image_count=4)):
            plan = fixture_plan()
            artifact = next(a for a in fixture_artifacts(plan) if a["task"]["arm"] == "QT")
            change(artifact["rows"][0]["recent_completions"][0]["telemetry"])
            with self.subTest(change=change), self.assertRaises(c0.C0Error):
                r18.audit_task(artifact, plan)


if __name__ == "__main__":
    unittest.main()
