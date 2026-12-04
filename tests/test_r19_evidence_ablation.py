"""CPU contract fixtures only: these are never official games or measured scores."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_r16_c0_paired as c0
from scripts import run_r18_control_ablation as r18
from scripts import run_r19_evidence_ablation as r19
from scripts.verify_blackwell_preflight import Gate
from tests.test_r16_c0_paired import fixture_plan as c0_plan, fixture_artifacts as c0_artifacts, digest


def bindings(config=None):
    config = r19.default_config() if config is None else config
    old = c0_plan()
    selected = {stage: [{"entry_id": f"neutral-{stage}-{index}", "family_component_id": digest(f"family-{stage}-{index}"),
                          "runtime_tree_sha256": digest(f"runtime-{stage}-{index}"),
                          "split": "val_unseen_family" if stage == "screen" else "wild_holdout"}
                         for index in range(config[stage]["games"])] for stage in r19.STAGES}
    arm = copy.deepcopy(old["arms"]["qwen"])
    arm["route"].update(readonly_snapshot="/neutral/readonly.json", readonly_snapshot_sha256=digest("readonly"))
    document = {"schema": "r19_bound_inputs_v1", "path": "/neutral/inputs.json",
                "sources_path": "/neutral/sources.json", "sources_sha256": old["sources_sha256"],
                "source_manifest_sha256": digest("source-manifest"), "selected": selected,
                "bundle": old["bundle"], "model_arm": arm, "warmup": old["warmup"],
                "normalization": {"path": "/neutral/normalization.json", "sha256": digest("calibration"),
                                  "entries": {row["entry_id"]: {"reference": 1.} for stage in ("confirm", "budget") for row in selected[stage]}},
                "gemma_c0_anchor": {"protocol": "configs/r16_c0.json", "sha256": c0._sha((c0.ROOT / "configs/r16_c0.json").read_bytes()),
                                    "r18_variant": copy.deepcopy(r18.VARIANTS["GEMMA_C0"]),
                                    "status": "SEPARATE_FROZEN_C0_VALIDATION_REQUIRED"}}
    return r19._seal(document, "bindings_sha256")


def fault_report(config=None):
    config = r19.default_config() if config is None else config
    return {"schema": "r19_cpu_fault_report_v1", "scope": "cpu_fault_injection", "gpu_used": False,
            "passed": True, "offline_network_verified": True, "code_commit": "ab" * 20,
            "source_dirty": False, "source_unchanged_during_run": True, "unit_regressions_passed": True,
            "source_files_sha256": digest("test-source"), "test_log_sha256": digest("test-output"),
            "cases": [{"delay_s": delay, "scenario": scenario, "passed": True}
                      for delay in config["fault_delays_s"] for scenario in config["fault_scenarios"]]}


def artifacts(plan, *, measured_tails=True):
    old = next(row for row in c0_artifacts(c0_plan()) if row["task"]["arm"] == "qwen")
    output = []
    for task in plan["tasks"]:
        variant, arm = plan["variants"][task["arm"]], plan["arms"][task["arm"]]
        artifact = copy.deepcopy(old)
        artifact.update(schema="r19_task_v1", task=task, plan_sha256=plan["plan_sha256"],
                        config_sha256=plan["config_sha256"], bindings_sha256=plan["bindings_sha256"],
                        normalization_sha256=plan["bindings"]["normalization"]["sha256"],
                        preflight={"passed": True, "checks": [{"name": name, "passed": True, "issues": []} for name in sorted(r18.PREFLIGHT_GATES)]},
                        fault_report=fault_report(plan["config"]))
        artifact["run_identity"].update(seed=task["seed"], flags=r19.environment(variant, arm))
        artifact["warmup_output"]["telemetry"]["accounting_mode"] = variant["budget"]["accounting_mode"]
        artifact["rows"] = []
        for source in plan["selected"]:
            row = copy.deepcopy(old["rows"][0])
            frames = plan["episode_frames"]
            effects = 5 if not variant["factors"] else 6
            metrics = {"audit_enabled": True, "effect_unit": "decision_id", "accepted_non_skip_count": 12,
                       "effect_eligible_accepted_count": 10, "verified_effect_count": effects, "accepted_no_effect_count": 4,
                       "first_accepted_non_skip_frame": 4, "first_verified_effect_frame": 8,
                       "consultation_effect_trace": [], "effect_status_counts": {}, "latency_chain_ms": [],
                       "idle_observed_frames": 40, "idle_eligible_frames": 100, "eligible_observed_frames": 100,
                       "idle_known_frames": 100, "idle_unknown_frames": 0, "idle_fraction": .4,
                       "observed_death_count": 0 if measured_tails else None, "death_observed_frames": frames if measured_tails else None,
                       "stuck_observed_frames": 0 if measured_tails else None, "stuck_eligible_frames": frames if measured_tails else None,
                       "observed_episode_frames": frames, "receipt_confirmed_model_frames": 0, "model_exposure_unknown_frames": 0,
                       "receipt_confirmed_input_coverage": 0., "coverage_definition": "known_model_input_frames/observed_episode_frames"}
            row.update(game_id=source["entry_id"], seed=task["seed"], source_provenance=source,
                       episode_frames=frames, actual_terminal_frame=frames, raw_score=.2, normalized_score=.2,
                       first_verified_control_frame=4, effective_policy_coverage=.5, game_wall_s=1.,
                       effective_budget={**variant["budget"], "normal_consult_limit": int(variant["budget"]["max_consults"] * .75)},
                       compiler_diagnostics={"control_metrics": metrics, "router_rejections": {},
                                             "r18_features": r19._features(variant, r18.FEATURE_ENV),
                                             "r19_features": r19._features(variant, r19.NEW_FLAGS)},
                       audit_envelope={"source": "controller.control_metrics", "game_id": source["entry_id"],
                                       "seed": task["seed"], "metrics": copy.deepcopy(metrics)})
            delta = dict.fromkeys(c0.WORKER_COUNTERS, 0)
            delta.update(accepted=1, started=1, finished=1, schema_valid=1, gpu_seconds=1., latency_ms_total=1000.)
            row["worker_episode_delta"] = delta
            telemetry = row["recent_completions"][0]["telemetry"]
            telemetry.update(accounting_mode=variant["budget"]["accounting_mode"], coach_context_bytes=0,
                             request_kind=r19._contract(plan, task["arm"])["completion"]["request_kind"],
                             request_features=r19._features(variant, r18.FEATURE_ENV), r19_features=r19._features(variant, r19.NEW_FLAGS))
            if variant["flags"]["GGC_TEMPORAL_EVIDENCE"] == "1":
                telemetry.update(event_image_count=1, event_frame_roles=["current"], document_epoch=0)
                telemetry["input_contract"]["image_count"] = 1
            artifact["rows"].append(row)
        output.append(artifact)
    return output


def screen_plan():
    return r19.build_plan(r19.default_config(), bindings=bindings())


class R19ExperimentTests(unittest.TestCase):
    def test_plan_only_requires_no_model_or_official_package_and_publishes_no_score(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "plan.json"
            result = subprocess.run([sys.executable, str(r19.ROOT / "scripts/run_r19_evidence_ablation.py"),
                                     "--plan", "--output", str(output)], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(output.read_text())
        self.assertEqual(plan["status"], "PLAN_ONLY_INPUTS_UNBOUND")
        self.assertEqual(plan["episode_frames"], 2400)
        self.assertFalse(plan["live_executed"])
        self.assertIsNone(plan["kaggle_public_score"])
        self.assertNotIn("rows", plan)
        r19.verify_plan(plan)

    def test_baseline_is_q0_and_single_factors_keep_production_budget(self):
        plan = screen_plan()
        baseline = plan["variants"]["baseline"]
        self.assertEqual(baseline["flags"], r19.BASE_FLAGS)
        self.assertEqual(baseline["flags"]["GGC_HERO_FINE_GRID"], "0")
        self.assertTrue(all(baseline["flags"][name] == "0" for name in r18.FEATURE_ENV.values()))
        for name, variant in plan["variants"].items():
            changed = {flag for flag in variant["flags"] if variant["flags"][flag] != baseline["flags"][flag]}
            self.assertEqual(changed, set(r19.FACTORS.get(name, {})))
            self.assertEqual(variant["budget"], r18.PRODUCTION_BUDGET)
            self.assertEqual(variant["flags"]["GGC_CONSULT_EFFECT_AUDIT"], "1")
        self.assertEqual(c0.BUDGET["accounting_mode"], "request_wall")
        self.assertEqual(r18.VARIANTS["QB"]["budget"], c0.BUDGET)

    def test_hidden_factors_short_confirmation_and_excess_arms_fail(self):
        mutations = [lambda x: x["base_flags"].update(GGC_PROGRAM_RUNTIME="1"),
                     lambda x: x["confirm"].update(seconds=120), lambda x: x["screen"].update(games=5),
                     lambda x: x["screen"].update(factors=["hero_only", "temporal_only", "queue_only", "memory"]),
                     lambda x: x["expanded_budget"].update(accounting_mode="request_wall"), lambda x: x.update(seeds=[0])]
        for mutate in mutations:
            config = r19.default_config()
            mutate(config)
            with self.subTest(mutate=mutate), self.assertRaises(c0.C0Error):
                r19.validate_config(config)

    def test_fault_gate_requires_all_sixteen_actual_offline_cases(self):
        config = r19.default_config()
        r19.audit_fault_report(fault_report(), config)
        for mutate in (lambda x: x["cases"].pop(), lambda x: x["cases"][0].update(passed=False),
                       lambda x: x.update(gpu_used=True), lambda x: x.update(offline_network_verified=False),
                       lambda x: x.update(source_dirty=True), lambda x: x.update(source_unchanged_during_run=False),
                       lambda x: x.update(unit_regressions_passed=False)):
            report = fault_report()
            mutate(report)
            with self.subTest(mutate=mutate), self.assertRaises(c0.C0Error):
                r19.audit_fault_report(report, config)

    def test_all_implemented_factors_can_be_predeclared_without_hidden_treatments(self):
        for factor, flags in r19.FACTORS.items():
            with self.subTest(factor=factor):
                config = r19.default_config()
                config["screen"]["factors"] = [factor]
                plan = r19.build_plan(config, bindings=bindings(config))
                variant = plan["variants"][factor]
                self.assertEqual(variant["flags"], {**r19.BASE_FLAGS, **flags})
                self.assertEqual(variant["budget"], r18.PRODUCTION_BUDGET)
                result = r19.compare_artifacts(plan, artifacts(plan))
                self.assertEqual(result["screen_eligible_factors"], [factor])

    def test_nested_confirmation_reports_conditional_increments_and_exact_budget_architecture(self):
        config = r19.default_config()
        factors = ["temporal_only", "program_only", "typed_memory_only"]
        config["screen"]["factors"] = factors
        config["confirm"]["design"] = "nested"
        screen = r19.build_plan(config, bindings=bindings(config))
        report = r19.compare_artifacts(screen, artifacts(screen))
        confirm = r19.build_plan(config, stage="confirm", bindings=screen["bindings"], prior=report,
                                 selected_factors=factors)
        self.assertEqual(list(confirm["variants"]), ["baseline", "nested_1", "nested_2", "nested_3"])
        for index in range(1, 4):
            self.assertEqual(confirm["variants"][f"nested_{index}"]["factors"], factors[:index])
        rows = artifacts(confirm)
        for artifact in rows:
            increment = len(confirm["variants"][artifact["task"]["arm"]]["factors"]) / 10
            for row in artifact["rows"]:
                row.update(raw_score=.2 + increment, normalized_score=round(.2 + increment, 6))
        result = r19.compare_artifacts(confirm, rows)
        self.assertEqual(list(result["incremental_comparisons"]),
                         ["baseline_to_nested_1", "nested_1_to_nested_2", "nested_2_to_nested_3"])
        self.assertEqual(result["incremental_attribution"],
                         "conditional_on_preceding_architecture_not_marginal_independent_effect")
        self.assertEqual(result["best_architecture"]["factors"], factors)
        budget = r19.build_plan(config, stage="budget", bindings=screen["bindings"], prior=result)
        self.assertEqual(budget["variants"]["budget_expanded"]["factors"], factors)
        self.assertEqual(r19.compare_artifacts(budget, artifacts(budget))["status"], "BUDGET_COMPARISON_COMPLETE")

    def test_duplicate_effective_architectures_cannot_inflate_confirmation(self):
        config = r19.default_config()
        factors = ["memory_only", "typed_memory_only"]
        config["screen"]["factors"] = factors
        screen = r19.build_plan(config, bindings=bindings(config))
        report = r19.compare_artifacts(screen, artifacts(screen))
        with self.assertRaisesRegex(c0.C0Error, "identical architectures"):
            r19.build_plan(config, stage="confirm", bindings=screen["bindings"], prior=report,
                           selected_factors=factors)

    def test_real_during_action_role_requires_the_causal_temporal_contract(self):
        plan = screen_plan()
        rows = artifacts(plan)
        temporal = next(item for item in rows if item["task"]["arm"] == "temporal_only")
        event = temporal["rows"][0]["recent_completions"][0]
        event["telemetry"].update(event_image_count=3, event_frame_roles=["current", "before_action", "during_action"])
        event["telemetry"]["input_contract"]["image_count"] = 3
        r19.audit_task(temporal, plan)
        legacy = dict(r19._contract(plan, "temporal_only")["completion"])
        legacy.pop("causal_temporal_images")
        with self.assertRaisesRegex(c0.C0Error, "distinct evidence roles"):
            c0._audit_completion(event, plan["arms"]["temporal_only"], contract=legacy)

    def test_audit_consumes_production_buffer_roles_without_renaming_them(self):
        from test_r19_temporal_timing import Timeline, step
        timeline = Timeline()
        timeline.start()
        timeline.observe(8, .488, steps=(step(8, 208),))
        timeline.observe(12, .913, steps=(step(8, 208),))
        bundle = timeline.observe(16, 1.117, steps=(step(8, 208),))
        actual = bundle.request_frames()
        self.assertEqual([frame["role"] for frame in actual], ["current", "before_action", "after_action"])
        plan = screen_plan()
        artifact = next(item for item in artifacts(plan) if item["task"]["arm"] == "temporal_only")
        event = artifact["rows"][0]["recent_completions"][0]
        event["telemetry"].update(event_image_count=len(actual), event_frame_roles=[frame["role"] for frame in actual])
        event["telemetry"]["input_contract"]["image_count"] = len(actual)
        r19.audit_task(artifact, plan)
        # The R18 temporal audit consumes the same canonical production roles.
        legacy = dict(r19._contract(plan, "temporal_only")["completion"])
        legacy.pop("causal_temporal_images")
        self.assertTrue(c0._audit_completion(event, plan["arms"]["temporal_only"], contract=legacy))

    def test_typed_fact_context_limit_is_16_kib_and_legacy_remains_8_kib(self):
        for factor, limit in (("typed_memory_only", 16384), ("memory_only", 8192)):
            config = r19.default_config()
            config["screen"]["factors"] = [factor]
            plan = r19.build_plan(config, bindings=bindings(config))
            artifact = next(item for item in artifacts(plan) if item["task"]["arm"] == factor)
            event = artifact["rows"][0]["recent_completions"][0]
            event["telemetry"]["coach_context_bytes"] = limit
            r19.audit_task(artifact, plan)
            event["telemetry"]["coach_context_bytes"] = limit + 1
            with self.assertRaisesRegex(c0.C0Error, "serialized bound"):
                r19.audit_task(artifact, plan)

    def test_stages_require_observed_screen_and_max_four_confirmed_arms(self):
        plan = screen_plan()
        result = r19.compare_artifacts(plan, artifacts(plan))
        self.assertIsNone(result["score_comparison"])
        self.assertEqual(result["status"], "DIAGNOSTIC_COMPLETE")
        self.assertEqual(result["screen_eligible_factors"], ["hero_only", "temporal_only"])
        confirm = r19.build_plan(plan["config"], stage="confirm", bindings=plan["bindings"], prior=result,
                                 selected_factors=["hero_only", "temporal_only"])
        self.assertEqual(confirm["episode_frames"], 12000)
        self.assertEqual(len(confirm["variants"]), 4)
        measured = r19.compare_artifacts(confirm, artifacts(confirm))
        self.assertEqual(measured["comparisons"]["hero_only"]["n_games"], 8)
        budget = r19.build_plan(plan["config"], stage="budget", bindings=plan["bindings"], prior=measured)
        low, high = (copy.deepcopy(budget["variants"][name]) for name in ("budget_original", "budget_expanded"))
        high["name"], high["budget"] = low["name"], low["budget"]
        self.assertEqual(low, high)
        self.assertEqual(budget["variants"]["budget_expanded"]["budget"], r19.EXPANDED_BUDGET)
        self.assertEqual(r19.compare_artifacts(budget, artifacts(budget))["status"], "BUDGET_COMPARISON_COMPLETE")
        with self.assertRaises(c0.C0Error):
            r19.build_plan(plan["config"], stage="budget", bindings=plan["bindings"], prior=result)
        with self.assertRaises(c0.C0Error):
            r19.build_plan(plan["config"], stage="confirm", bindings=plan["bindings"], prior=result,
                           selected_factors=["hero_only", "temporal_only", "queue_only"])

    def test_missing_tail_stays_null_and_cannot_promote(self):
        plan = screen_plan()
        result = r19.compare_artifacts(plan, artifacts(plan, measured_tails=False))
        self.assertEqual(result["status"], "DIAGNOSTIC_BLOCKED")
        self.assertEqual(result["screen_eligible_factors"], [])
        self.assertIsNone(result["diagnostics"]["baseline"]["per_game_diagnostics"]["neutral-screen-0"]["death_rate_per_frame"])
        with self.assertRaises(c0.C0Error):
            r19.build_plan(plan["config"], stage="confirm", bindings=plan["bindings"], prior=result, selected_factors=["hero_only"])

    def test_screen_or_threshold_and_tail_worsening(self):
        base = {"neutral": {"effective_action_rate": .5, "idle_fraction": .5, "death_rate_per_frame": 0., "stuck_fraction": .1}}
        candidate = copy.deepcopy(base)
        candidate["neutral"]["idle_fraction"] = .4
        self.assertTrue(r19.screen_gate(base, candidate, r19.default_config())["eligible_for_confirmation"])
        candidate["neutral"]["stuck_fraction"] = .11
        self.assertFalse(r19.screen_gate(base, candidate, r19.default_config())["eligible_for_confirmation"])
        for row in (base["neutral"], candidate["neutral"]):
            row.update(effective_action_rate=None, idle_fraction=None)
        self.assertEqual(r19.screen_gate(base, candidate, r19.default_config())["status"], "BLOCKED_MISSING_CONTROL_MEASUREMENTS")

    def test_seed_duplication_does_not_increase_independent_sample_count_or_narrow_intervals(self):
        base = {(f"neutral-{game}", 0): {"normalized_score": .3} for game in range(8)}
        candidate = {(game, seed): {"normalized_score": .3 + index / 10.} for index, (game, seed) in enumerate(base)}
        one = r19.paired_game_statistics(base, candidate, seeds=[0], draws=2000, bootstrap_seed=19)
        for mapping in (base, candidate):
            mapping.update({(game, 1): copy.deepcopy(row) for (game, _), row in list(mapping.items())})
        two = r19.paired_game_statistics(base, candidate, seeds=[0, 1], draws=2000, bootstrap_seed=19)
        self.assertEqual(one["n_games"], two["n_games"])
        self.assertEqual(one["mean_delta_95pct"], two["mean_delta_95pct"])
        self.assertEqual(one["median_delta_95pct"], two["median_delta_95pct"])
        self.assertEqual(two["wins"] + two["losses"] + two["ties"], 8)
        del candidate[("neutral-0", 1)]
        with self.assertRaises(c0.C0Error):
            r19.paired_game_statistics(base, candidate, seeds=[0, 1], draws=2000, bootstrap_seed=19)

    def test_actual_horizon_missing_effects_unknown_idle_and_false_server_admit_are_rejected(self):
        plan = screen_plan()
        changes = [lambda a: a["rows"][0].update(actual_terminal_frame=12000),
                   lambda a: a["rows"][0]["compiler_diagnostics"]["control_metrics"].pop("verified_effect_count"),
                   lambda a: a["rows"][0]["compiler_diagnostics"]["control_metrics"].update(idle_unknown_frames=1),
                   lambda a: a["run_identity"]["flags"].update(GGC_HERO_FINE_GRID="1"),
                   lambda a: a["fault_report"].update(code_commit="cd" * 20)]
        for mutate in changes:
            artifact = artifacts(plan)[0]
            mutate(artifact)
            with self.subTest(mutate=mutate), self.assertRaises(c0.C0Error):
                r19.audit_task(artifact, plan)
        artifact = artifacts(plan)[0]
        row = artifact["rows"][0]
        metrics = row["compiler_diagnostics"]["control_metrics"]
        metrics["consultation_effect_trace"] = [{"request_id": "neutral", "server_admit_mono_s": 1.}]
        metrics["latency_chain_ms"] = [{"request_id": "neutral", "request_to_backend": None}]
        row["audit_envelope"]["metrics"] = copy.deepcopy(metrics)
        with self.assertRaisesRegex(c0.C0Error, "server-admission"):
            r19.audit_task(artifact, plan)

    def test_preflight_failure_precedes_model_asset_verification_or_live_import(self):
        plan = screen_plan()
        for gates in ((Gate("Submission runtime", "missing", ("missing official kit",)),), (Gate("Submission runtime", "only one check"),)):
            with self.subTest(gates=gates), patch("scripts.verify_blackwell_preflight.run_preflight", return_value=gates), \
                    patch.object(r18, "require_readonly_qwen_snapshot") as verify_assets:
                with self.assertRaisesRegex(c0.C0Error, "Preflight blocked"):
                    r19.run_task(plan, plan["tasks"][0]["task_id"], fault_report())
                verify_assets.assert_not_called()

    def test_tail_labels_bind_original_observations_and_partial_labels_never_fill_unknown(self):
        plan = screen_plan()
        task_artifacts = artifacts(plan, measured_tails=False)
        task = task_artifacts[0]
        row = task["rows"][0]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            observations = root / "neutral-fixture-observations.json"
            observations.write_text('{"fixture_only":true}')
            labels = {"schema": "r19_tail_labels_v1", "task_id": task["task"]["task_id"], "game_id": row["game_id"],
                      "seed": row["seed"], "episode_frames": 2400, "task_artifact_sha256": c0._sha(c0._canonical(task)),
                      "source": "manual_frame_review", "reviewer": "unit-test schema fixture", "death_definition": "distinct annotated death event",
                      "stuck_definition": "explicit per-frame annotation", "frame_labels": [{"frame": 0, "death_event": False, "stuck": None}]}
            label_path, manifest_path = root / "labels.json", root / "manifest.json"
            label_path.write_text(json.dumps(labels))
            entry = {"task_id": task["task"]["task_id"], "game_id": row["game_id"], "seed": row["seed"],
                     "task_artifact_sha256": labels["task_artifact_sha256"], "labels_path": str(label_path),
                     "labels_sha256": c0._sha(label_path.read_bytes()),
                     "evidence": [{"kind": "official_event_trace", "path": str(observations),
                                   "sha256": c0._sha(observations.read_bytes()), "frame_mapping": "schema fixture, not gameplay"}]}
            manifest = {"schema": "r19_tail_audits_v1", "plan_sha256": plan["plan_sha256"], "entries": [entry]}
            manifest_path.write_text(json.dumps(manifest))
            audit = r19.load_tail_audits(manifest_path, plan, task_artifacts)
            self.assertEqual(audit["entries"][0]["status"], "PARTIAL_UNKNOWN_TAIL")
            result = r19.compare_artifacts(plan, task_artifacts, tail_audits=audit)
            self.assertEqual(result["status"], "DIAGNOSTIC_BLOCKED")
            self.assertIsNone(row["audit_envelope"]["metrics"]["observed_death_count"])
            observations.write_text("changed")
            with self.assertRaisesRegex(c0.C0Error, "original observations"):
                r19.load_tail_audits(manifest_path, plan, task_artifacts)

    def test_zero_consults_are_retained_and_missing_normalized_score_is_not_zero(self):
        plan = screen_plan()
        task_artifacts = artifacts(plan)
        row = task_artifacts[0]["rows"][0]
        row["actual_budget"].update(accepted_consults=0, charged_inference_s=0.)
        row.update(generation_attempts=0, generation_errors=0, recent_completions=[],
                   worker_episode_delta=dict.fromkeys(c0.WORKER_COUNTERS, 0))
        report = r19.compare_artifacts(plan, task_artifacts)
        confirm = r19.build_plan(plan["config"], stage="confirm", bindings=plan["bindings"], prior=report,
                                 selected_factors=["hero_only"])
        task = artifacts(confirm)[0]
        task["rows"][0]["normalized_score"] = None
        with self.assertRaisesRegex(c0.C0Error, "actual score"):
            r19.audit_task(task, confirm)

    def test_complete_original_frame_labels_can_fill_null_tail_without_mutating_controller(self):
        plan = screen_plan()
        task_artifacts = artifacts(plan)
        task, row = task_artifacts[0], task_artifacts[0]["rows"][0]
        for metrics in (row["compiler_diagnostics"]["control_metrics"], row["audit_envelope"]["metrics"]):
            metrics.update(observed_death_count=None, death_observed_frames=None, stuck_observed_frames=None, stuck_eligible_frames=None)
        self.assertEqual(r19.compare_artifacts(plan, task_artifacts)["status"], "DIAGNOSTIC_BLOCKED")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            observations, label_path, manifest_path = (root / name for name in ("observations.json", "labels.json", "manifest.json"))
            observations.write_text('{"fixture_only":true,"not_gameplay":true}')
            identity = {"task_id": task["task"]["task_id"], "game_id": row["game_id"], "seed": row["seed"],
                        "task_artifact_sha256": c0._sha(c0._canonical(task))}
            label_path.write_text(json.dumps({"schema": "r19_tail_labels_v1", **identity, "episode_frames": 2400,
                                               "source": "manual_frame_review", "reviewer": "schema unit fixture",
                                               "death_definition": "distinct annotated event", "stuck_definition": "explicit per-frame label",
                                               "frame_labels": [{"frame": index, "death_event": False, "stuck": False} for index in range(2400)]}))
            manifest_path.write_text(json.dumps({"schema": "r19_tail_audits_v1", "plan_sha256": plan["plan_sha256"],
                                                 "entries": [{**identity, "labels_path": str(label_path),
                                                              "labels_sha256": c0._sha(label_path.read_bytes()),
                                                              "evidence": [{"path": str(observations), "kind": "official_event_trace",
                                                                            "sha256": c0._sha(observations.read_bytes()),
                                                                            "frame_mapping": "schema fixture, not an official episode"}]}]}))
            tails = r19.load_tail_audits(manifest_path, plan, task_artifacts)
            result = r19.compare_artifacts(plan, task_artifacts, tail_audits=tails)
        self.assertEqual(result["status"], "DIAGNOSTIC_COMPLETE")
        self.assertEqual(tails["entries"][0]["coverage"], {"death_event": 1., "stuck": 1.})
        self.assertIsNone(row["audit_envelope"]["metrics"]["observed_death_count"])

    def test_pilot_rejects_empty_or_holdout_learning_examples(self):
        plan = screen_plan()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pilot.json"
            document = {"schema": "r19_pilot_dataset_v1", "sources_sha256": plan["sources_sha256"], "records": []}
            sources = {"sources_sha256": plan["sources_sha256"], "selected": [], "resolved": {}}
            with patch.object(c0, "load_sources", return_value=sources):
                path.write_text(json.dumps(document))
                with self.assertRaisesRegex(c0.C0Error, "No collected pilot"):
                    r19.audit_pilot_data(path, plan)
                document["records"] = [{"record_id": "neutral", "source_entry_id": plan["bindings"]["selected"]["confirm"][0]["entry_id"]}]
                path.write_text(json.dumps(document))
                with self.assertRaisesRegex(c0.C0Error, "source-grouped train"):
                    r19.audit_pilot_data(path, plan)


if __name__ == "__main__":
    unittest.main()
