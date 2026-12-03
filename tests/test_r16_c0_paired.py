"""CPU evidence-gate tests. Neutral artifact fixtures are not gameplay results."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from scripts import run_r16_c0_paired as c0


def digest(label):
    return hashlib.sha256(label.encode()).hexdigest()


def fixture_plan():
    config = c0.load_config(c0.ROOT / "configs/r16_c0.json")
    sources = {"sources_sha256": digest("neutral-source-catalog"), "selected": [
        {"entry_id": f"neutral-{index}", "family_component_id": digest(f"family-{index}"),
         "runtime_tree_sha256": digest(f"tree-{index}"), "split": "val_unseen_family"}
        for index in range(2)
    ]}
    bundle = {"path": "/neutral/submission.zip", "sha256": digest("neutral-zip"),
              "source_commit": "ab" * 20, "runtime_files_sha256": digest("neutral-runtime")}
    arms = {}
    for arm, profile, model in (("gemma", c0.GEMMA_PROFILE, c0.GEMMA_MODEL),
                                 ("qwen", c0.QWEN_PROFILE, "neutral-served-qwen")):
        arms[arm] = {"arm": arm, "profile_id": profile, "model": model,
                     "route": {"asset_manifest_sha256": digest("neutral-assets"), "model_revision": "cd" * 20,
                               "config_sha256": digest("neutral-config"), "canonical_config_sha256": digest("neutral-canonical")},
                     "route_config_sha": digest("neutral-route") if arm == "qwen" else None,
                     "provenance": {"model_revision": "cd" * 20,
                                    **{key: digest(arm + key) for key in c0.PROVENANCE[1:]}},
                     "env": {"GGC_VLM_PROFILE": profile}, "arm_contract_sha256": digest(arm)}
    return c0.build_plan(config, sources=sources, bundle=bundle, arms=arms,
                         warmup={"warmup_sha256": digest("neutral-warmup")})


def fixture_artifacts(plan):
    """Construct only audit-schema fixtures; never invoke a simulated game engine."""
    artifacts = []
    for task in plan["tasks"]:
        arm = plan["arms"][task["arm"]]
        status = {"requested_mode": "compiler", "effective_mode": "compiler", "compiler_backend": "vlm",
                  "fallback_reason": None, "step_faults": 0}
        identity = {**status, "flags": c0.arm_environment(arm), "seed": task["seed"], "cadence": 4,
                    "cadence_evidence": "official_lockstep_checked",
                    "seed_evidence": "agent_rng_seeded; official_browser_seed_checked",
                    "harness_commit": "ef" * 20, "bundle_source_commit": plan["bundle"]["source_commit"],
                    "bundle_sha256": plan["bundle"]["sha256"], "zip_sha256": plan["bundle"]["sha256"],
                    "runtime_files_sha256": plan["bundle"]["runtime_files_sha256"], **arm["provenance"],
                    "route_config_sha": arm["route_config_sha"]}
        rows = []
        for source in plan["selected"]:
            rows.append({"game_id": source["entry_id"], "seed": task["seed"], "source_provenance": source,
                         "episode_frames": 12000, "actual_terminal_frame": 12000,
                         "ok": True, "agent_errors": 0, "binding_errors": 0,
                         "generation_attempts": 1, "generation_errors": 0,
                         "fatal_contract_errors": 0,
                         "raw_score": 0, "normalized_score": .2 if task["arm"] == "qwen" else 0.,
                         "score_reference": 1., "viewport": [640, 480],
                         "submission_status": dict(status),
                         "effective_budget": {**c0.BUDGET, "normal_consult_limit": 24},
                         "actual_budget": {"accepted_consults": 1, "charged_inference_s": 1., "overshoot_s": 0.},
                         "recent_completions": [{"status": "ready", "schema_valid": True, "output_tokens": 10,
                                                  "telemetry": {
                                                      "request_kind": "compile", "accounting_mode": "request_wall",
                                                      "raw_output_chars": 20, "input_contract": dict(c0.INPUT_CONTRACT),
                                                      "runtime_profile": {
                                                          "profile_id": arm["profile_id"], "served_model": arm["model"],
                                                          "asset_manifest_sha256": arm["route"]["asset_manifest_sha256"],
                                                          "route_config_sha": arm["route_config_sha"],
                                                          **{key: arm["route"][key] for key in
                                                             ("config_sha256", "canonical_config_sha256", "model_revision")},
                                                      },
                                                  }}]})
        artifacts.append({"schema": "r16_c0_task_v1", "task": task, "live_executed": True,
                          "plan_sha256": plan["plan_sha256"], "config_sha256": plan["config_sha256"],
                          "sources_sha256": plan["sources_sha256"], "arm_contract_sha256": arm["arm_contract_sha256"],
                          "run_identity": identity, "rows": rows, "evaluation_wall_s": 1.,
                          "resources": {"peak_vram_gib": 1., "host_ram_peak_gib": 1.},
                          "warmup_sha256": plan["warmup"]["warmup_sha256"],
                          "warmup_output": copy.deepcopy(rows[0]["recent_completions"][0])})
    return artifacts


class C0PlanTests(unittest.TestCase):
    def test_plan_only_is_executable_without_models_or_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"
            result = subprocess.run([sys.executable, str(c0.ROOT / "scripts/run_r16_c0_paired.py"),
                                     "--plan", "--output", str(output)], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(output.read_text())
            self.assertEqual(plan["status"], "PLAN_ONLY_INPUTS_UNBOUND")
            self.assertFalse(plan["live_executed"])
            self.assertIsNone(plan["selected"])
            self.assertNotIn("score", output.read_text())
            self.assertEqual([task["arm"] for task in plan["tasks"]], ["gemma", "qwen", "qwen", "gemma", "gemma", "qwen"])

    def test_config_blocks_other_treatments_or_short_episodes(self):
        mutations = [lambda c: c.update(episode_seconds=120), lambda c: c.update(seeds=[0, 1]),
                     lambda c: c["feature_flags"].update(GGC_OPTION_EXECUTOR="1"),
                     lambda c: c["budget"].update(max_consults=100),
                     lambda c: c["input_contract"].update(enable_thinking=True)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for mutation in mutations:
                config = c0.load_config(c0.ROOT / "configs/r16_c0.json")
                mutation(config)
                path.write_text(json.dumps(config))
                with self.subTest(mutation=mutation), self.assertRaises(c0.C0Error):
                    c0.load_config(path)

    def test_ambient_feature_flags_are_removed_and_restored(self):
        name = "GGC_UNRELATED_TEMPORAL_TREATMENT"
        previous = os.environ.get(name)
        os.environ[name] = "1"
        try:
            with c0.clean_runtime_environment() as removed:
                self.assertIn(name, removed)
                self.assertNotIn(name, os.environ)
            self.assertEqual(os.environ[name], "1")
        finally:
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous


class C0SourceTests(unittest.TestCase):
    def make_sources(self, directory):
        root = Path(directory)
        audit = root / "evaluator.txt"
        audit.write_text("neutral evaluator artifact; no gameplay output")
        scripts = ["let a = [1,2,3]; document.body.onclick=()=>{a.push(a.length);};",
                   "function draw(){switch(performance.now()%2){case 0: requestAnimationFrame(draw);break;default:return null;}} draw();"]
        entries = []
        for index, script in enumerate(scripts):
            assets = root / f"source-{index}"
            assets.mkdir()
            html = f"<html><body><script>{script}</script></body></html>"
            (assets / "index.html").write_text(html)
            entries.append({"entry_id": f"neutral-{index}", "asset_root": str(assets), "entry_path": "index.html",
                            "files": {"index.html": digest(html)}, "upstream_url": f"https://example.org/neutral-{index}",
                            "revision": f"pinned-neutral-revision-{index}", "identity_cluster": f"identity-{index}",
                            "engine_lineage": f"engine-{index}", "template_lineage": f"template-{index}",
                            "mechanics": ["neutral"], "license_id": "MIT", "viewport": [640, 480],
                            "split": "val_unseen_family", "description": "Neutral fixture", "controls": "",
                            **{field: digest(audit.read_text()) for field in c0.SOURCE_ARTIFACTS},
                            "audit_artifacts": {field: str(audit) for field in c0.SOURCE_ARTIFACTS}})
        path = root / "sources.json"
        path.write_text(json.dumps({"schema": "r16_c0_sources_v1", "entries": entries}))
        return path, entries

    def test_full_source_snapshot_and_public_text_are_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            path, entries = self.make_sources(directory)
            first = c0.load_sources(path, "val_unseen_family")
            self.assertEqual(len(first["selected"]), 2)
            entries[0]["description"] = "Different public input"
            path.write_text(json.dumps({"schema": "r16_c0_sources_v1", "entries": entries}))
            second = c0.load_sources(path, "val_unseen_family")
            self.assertNotEqual(first["sources_sha256"], second["sources_sha256"])
            (Path(entries[0]["asset_root"]) / "unlisted.js").write_text("throw Error('unlisted')")
            with self.assertRaisesRegex(c0.C0Error, "incomplete"):
                c0.load_sources(path, "val_unseen_family")

    def test_same_source_family_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            path, entries = self.make_sources(directory)
            entries[1]["upstream_url"] = entries[0]["upstream_url"]
            entries[1]["split"] = "train"
            path.write_text(json.dumps({"schema": "r16_c0_sources_v1", "entries": entries}))
            with self.assertRaisesRegex(c0.C0Error, "across splits|spans multiple splits"):
                c0.load_sources(path, "val_unseen_family")

    def test_changed_adapter_or_runtime_bytes_fail(self):
        for changed in ("runtime", "adapter"):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                path, entries = self.make_sources(directory)
                file = (Path(entries[0]["asset_root"]) / "index.html" if changed == "runtime"
                        else Path(directory) / "evaluator.txt")
                file.write_text("changed bytes")
                with self.assertRaisesRegex(c0.C0Error, "changed"):
                    c0.load_sources(path, "val_unseen_family")

    def test_common_warmup_uses_train_source_full_viewport_and_frozen_pixels(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            path, entries = self.make_sources(directory)
            entries[0]["split"] = "train"
            path.write_text(json.dumps({"schema": "r16_c0_sources_v1", "entries": entries}))
            sources = c0.load_sources(path, "val_unseen_family")
            picture = Path(directory) / "neutral-warmup.png"
            Image.new("RGB", (640, 480), "gray").save(picture)
            request = {"request_id": "neutral-warmup", "stamp": {"episode_epoch": 0, "scene_epoch": 0, "frame": 4},
                       "brief_description": "Neutral schema fixture", "brief_controls": "", "viewport": [640, 480],
                       "facts": {}, "targets": [], "recent_progress": [], "allowed_skills": [], "category": "neutral",
                       "crop_boxes": [[0., 0., .5, .5], [.5, .5, 1., 1.]]}
            warmup = {"schema": "r16_c0_warmup_v1", "source_entry_id": "neutral-0", "image_path": str(picture),
                      "image_sha256": hashlib.sha256(picture.read_bytes()).hexdigest(), "request": request}
            warmup_path = Path(directory) / "warmup.json"
            warmup_path.write_text(json.dumps(warmup))
            bound = c0.load_warmup(warmup_path, sources)
            self.assertEqual(bound["source_provenance"]["split"], "train")
            warmup["source_entry_id"] = "neutral-1"
            warmup_path.write_text(json.dumps(warmup))
            with self.assertRaisesRegex(c0.C0Error, "train entry"):
                c0.load_warmup(warmup_path, sources)
            warmup["source_entry_id"] = "neutral-0"
            warmup_path.write_text(json.dumps(warmup))
            Image.new("RGB", (48, 48), "gray").save(picture)
            with self.assertRaisesRegex(c0.C0Error, "image changed"):
                c0.load_warmup(warmup_path, sources)


class C0ArmTests(unittest.TestCase):
    def test_native_inventory_and_actual_pinned_config_are_bound(self):
        from src.game_compiler.gemma_profile import MODEL_REVISION

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_bytes((c0.ROOT / "tests/fixtures/gemma4_26b_config.json").read_bytes())
            # This is a file-integrity fixture, not loadable weights or a live model.
            (model / "model.safetensors").write_bytes(b"neutral inventory test only")
            document = {"schema": "r16_c0_arm_v1", "arm": "gemma", "profile_id": c0.GEMMA_PROFILE,
                        "model": c0.GEMMA_MODEL, "model_dir": str(model),
                        "native_files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in model.iterdir()},
                        "provenance": {"model_revision": MODEL_REVISION,
                                       **{key: digest(key) for key in c0.PROVENANCE[1:]}}}
            path = root / "arm.json"
            path.write_text(json.dumps(document))
            arm = c0.load_arm(path, "gemma")
            self.assertEqual(arm["route"]["model_revision"], MODEL_REVISION)
            self.assertIsNone(arm["route_config_sha"])
            self.assertEqual(arm["route"]["config_sha256"], document["native_files"]["config.json"])
            (model / "model.safetensors").write_bytes(b"different inventory fixture")
            with self.assertRaisesRegex(c0.C0Error, "inventory changed"):
                c0.load_arm(path, "gemma")

    def test_qwen_reuses_frozen_route_and_verified_alias(self):
        from src.game_compiler.vllm_backend import BackendRouteSpec

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, proof = root / "assets.json", root / "proof.json"
            manifest.write_text("{}")
            proof.write_text("{}")
            route = BackendRouteSpec(endpoint="http://127.0.0.1:8123", model="neutral-alias",
                                     profile_id=c0.QWEN_PROFILE, asset_manifest=str(manifest),
                                     asset_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                                     runtime_proof=str(proof), strict_model_identity=True,
                                     chat_template_kwargs={"enable_thinking": False})
            document = {"schema": "r16_c0_arm_v1", "arm": "qwen", "backend_route_spec": route.to_dict(),
                        "provenance": {"model_revision": "ab" * 20,
                                       **{key: digest(key) for key in c0.PROVENANCE[1:]}}}
            path = root / "arm.json"
            path.write_text(json.dumps(document))
            assets = SimpleNamespace(verified_metadata={"served_model": "neutral-alias", "model_revision": "ab" * 20})
            # Real profile verification has its own negative tests; this checks
            # that the paired harness consumes its result and the real RouteSpec.
            with patch("src.game_compiler.qwen_profile.verify_qwen_manifest", return_value=assets) as verify:
                arm = c0.load_arm(path, "qwen")
                verify.assert_called_once_with(str(manifest), document["backend_route_spec"]["asset_manifest_sha256"])
                self.assertEqual(arm["route_config_sha"], route.sha256)
                self.assertEqual(json.loads(arm["env"]["GGC_BACKEND_ROUTE_SPEC"]), route.to_dict())
                assets.verified_metadata["served_model"] = "different-alias"
                with self.assertRaisesRegex(c0.C0Error, "alias/model revision"):
                    c0.load_arm(path, "qwen")


class C0ArtifactTests(unittest.TestCase):
    def test_zero_is_observed_data_and_source_bootstrap_is_grouped(self):
        plan = fixture_plan()
        report = c0.compare_artifacts(plan, fixture_artifacts(plan))
        self.assertEqual(report["status"], "AUDITED_COMPLETE")
        self.assertEqual(report["paired_game_seeds"], 6)
        self.assertEqual(report["source_components"], 2)
        self.assertEqual(report["source_balanced"]["gemma_mean"], 0.)
        self.assertAlmostEqual(report["source_balanced"]["paired_delta"], .2)
        self.assertEqual(report["promotion"], "NOT_EVALUATED_G4_REQUIRED")

    def test_missing_outputs_modes_models_contracts_scores_and_clocks_fail(self):
        mutations = {
            "rule fallback": lambda a: a["run_identity"].update(effective_mode="rule"),
            "profile": lambda a: a["rows"][0]["recent_completions"][0]["telemetry"]["runtime_profile"].update(profile_id="wrong"),
            "model": lambda a: a["rows"][0]["recent_completions"][0]["telemetry"]["runtime_profile"].update(served_model="wrong"),
            "sampling": lambda a: a["rows"][0]["recent_completions"][0]["telemetry"]["input_contract"].update(temperature=.7),
            "missing output": lambda a: a["rows"][0]["recent_completions"][0]["telemetry"].update(raw_output_chars=0),
            "missing tokens": lambda a: a["rows"][0]["recent_completions"][0].update(output_tokens=None),
            "no completions": lambda a: a["rows"][0].update(recent_completions=[]),
            "no valid completions": lambda a: a["rows"][0]["recent_completions"][0].update(schema_valid=False),
            "missing score": lambda a: a["rows"][0].update(normalized_score=None),
            "short episode": lambda a: a["rows"][0].update(episode_frames=2400),
            "actual short episode": lambda a: a["rows"][0].update(actual_terminal_frame=2400),
            "wrong actual budget": lambda a: a["rows"][0]["effective_budget"].update(max_inference_s=6),
            "missing usage": lambda a: a["rows"][0].update(actual_budget={}),
            "actual time overshoot": lambda a: a["rows"][0]["actual_budget"].update(charged_inference_s=181., overshoot_s=1.),
            "actual consult overshoot": lambda a: a["rows"][0]["actual_budget"].update(accepted_consults=33),
            "coach request": lambda a: a["rows"][0]["recent_completions"][0]["telemetry"].update(request_kind="coach"),
            "flag drift": lambda a: a["run_identity"]["flags"].update(GGC_OPTION_EXECUTOR="1"),
            "source mismatch": lambda a: a["rows"][0].update(source_provenance={}),
            "row mode": lambda a: a["rows"][0]["submission_status"].update(effective_mode="shadow"),
            "no warmup": lambda a: a.update(warmup_output={}),
            "different warmup": lambda a: a.update(warmup_sha256=digest("different")),
            "no GPU measurement": lambda a: a["resources"].update(peak_vram_gib=None),
        }
        for label, mutation in mutations.items():
            with self.subTest(label=label):
                plan = fixture_plan()
                artifacts = fixture_artifacts(plan)
                mutation(artifacts[0])
                with self.assertRaises(c0.C0Error):
                    c0.compare_artifacts(plan, artifacts)

    def test_missing_or_duplicate_tasks_do_not_create_partial_means(self):
        plan = fixture_plan()
        artifacts = fixture_artifacts(plan)
        for items in (artifacts[:-1], artifacts[:-1] + [artifacts[0]]):
            with self.assertRaises(c0.C0Error):
                c0.compare_artifacts(plan, items)

    def test_one_ready_output_cannot_hide_a_later_contract_fault(self):
        for evidence in ("event", "unconsumed_counter", "missing_counter"):
            with self.subTest(evidence=evidence):
                plan = fixture_plan()
                artifacts = fixture_artifacts(plan)
                row = artifacts[0]["rows"][0]
                if evidence == "event":
                    row["recent_completions"].append({"status": "error", "schema_valid": False,
                                                       "error_code": "completion_model_mismatch", "telemetry": {}})
                else:
                    row["fatal_contract_errors"] = 1 if evidence == "unconsumed_counter" else None
                with self.assertRaisesRegex(c0.C0Error, "Fatal"):
                    c0.compare_artifacts(plan, artifacts)

    def test_qwen_served_manifest_and_route_are_measured(self):
        for field in ("asset_manifest_sha256", "route_config_sha"):
            with self.subTest(field=field):
                plan = fixture_plan()
                artifacts = fixture_artifacts(plan)
                qwen = next(a for a in artifacts if a["task"]["arm"] == "qwen")
                qwen["rows"][0]["recent_completions"][0]["telemetry"]["runtime_profile"][field] = digest("wrong")
                with self.assertRaisesRegex(c0.C0Error, "manifest/route"):
                    c0.compare_artifacts(plan, artifacts)

    def test_single_component_does_not_claim_between_family_confidence(self):
        plan = fixture_plan()
        plan["selected"][1]["family_component_id"] = plan["selected"][0]["family_component_id"]
        report = c0.compare_artifacts(plan, fixture_artifacts(plan))
        self.assertEqual(report["source_components"], 1)
        self.assertIsNone(report["source_cluster_bootstrap_95pct"])

    def test_frozen_plan_digest_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = fixture_plan()
            plan["selected"][0]["split"] = "train"
            (root / "plan.json").write_text(json.dumps(plan))
            (root / "task.json").write_text("{}")
            code = c0.main(["--compare", str(root / "task.json"), "--frozen-plan", str(root / "plan.json"),
                            "--output", str(root / "report.json")])
            self.assertEqual(code, 2)
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["status"], "BLOCKED_INCOMPLETE_EVIDENCE")
            self.assertNotIn("source_balanced", report)


if __name__ == "__main__":
    unittest.main()
