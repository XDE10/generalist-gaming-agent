"""Offline CPU coverage for Wave 18's paired Gemma and narrow-LoRA gates."""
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

import yaml

from scripts import eval_gemma_mtp_paired as paired
from scripts import train_gemma_narrow_lora_pilot as lora
from src.game_compiler.compiler import POLICY_V2_THREE_SHOT_EXAMPLES


ROOT = Path(__file__).resolve().parents[1]


class GemmaMtpPairedTests(unittest.TestCase):
    def test_cpu_cli_reports_paired_async_and_budget_projection(self):
        process = subprocess.run(
            [sys.executable, str(ROOT / "scripts/eval_gemma_mtp_paired.py"), "--dry-run-synthetic"],
            cwd=ROOT,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(process.stdout)
        benefit = report["async_benefit"]
        self.assertEqual(benefit["off"]["state_age_frames"]["p50"], 124)
        self.assertEqual(benefit["on"]["state_age_frames"]["p50"], 52)
        self.assertAlmostEqual(benefit["delta"]["effective_policy_coverage_pp"], 12.0)
        self.assertEqual(benefit["delta"]["scene_shift_recovery_frames_saved"], 72)
        budget = report["wall_budget"]
        self.assertEqual(budget["game_clock_s"], 32 * 10 * 60)
        self.assertEqual(budget["decision_opportunities"], 96_000)
        self.assertEqual(budget["hard_limit_s"], 9 * 60 * 60)
        self.assertEqual(budget["planning_limit_s"], int(8.5 * 60 * 60))
        self.assertEqual(budget["serial_headroom_s"], 13_200)
        for name in ("off", "on"):
            serial_cost = 32 * budget[name]["serial_overhead_s_per_game"] + budget[name]["fixed_overhead_s"]
            cold_start = report["arms"][name]["resources"]["cold_start_s"]
            self.assertAlmostEqual(budget[name]["projected_wall_s"], 19_200 + cold_start + serial_cost)
        self.assertEqual(report["token_clock_self_test"], {"chunks": [3, 1], "output_tokens": 4, "pass": True})
        self.assertFalse(report["promotion"]["promote"])

    def test_missing_resources_fail_closed_even_when_missing_in_both_arms(self):
        clean = paired.synthetic_arms()
        clean_report = paired.build_paired_report(clean, synthetic=True)
        for field in ("cold_start_s", "resident_vram_gib", "peak_vram_gib", "peak_host_ram_gib"):
            for names in (("on",), ("off", "on")):
                with self.subTest(field=field, arms=names):
                    arms = copy.deepcopy(clean)
                    for name in names:
                        del arms[name]["resources"][field]
                    report = paired.build_paired_report(arms, synthetic=True)
                    self.assertFalse(report["promotion"]["promote"])
                    added = set(report["promotion"]["blocked_by"]) - set(clean_report["promotion"]["blocked_by"])
                    for name in names:
                        self.assertIn(f"missing_resource:{name}:{field}", added)

    def test_shared_absent_backbone_identity_fails_closed(self):
        arms = paired.synthetic_arms()
        clean_report = paired.build_paired_report(arms, synthetic=True)
        for arm in arms.values():
            del arm["identity"]["model_id"]
        report = paired.build_paired_report(arms, synthetic=True)
        self.assertFalse(report["promotion"]["promote"])
        added = set(report["promotion"]["blocked_by"]) - set(clean_report["promotion"]["blocked_by"])
        self.assertIn("missing_identity:off:model_id", added)
        self.assertIn("missing_identity:on:model_id", added)

    def test_vram_over_hard_cap_blocks_paired_gate(self):
        arms = paired.synthetic_arms()
        arms["on"]["resources"]["peak_vram_gib"] = 95.01
        report = paired.build_paired_report(arms, synthetic=True)
        self.assertIn("vram_cap:on", report["promotion"]["blocked_by"])

    def test_clean_gameplay_evidence_can_pass_and_missing_receive_metric_blocks(self):
        arms = paired.synthetic_arms()
        evidence = _paired_gameplay_evidence(arms)
        clean = paired.build_paired_report(arms, gameplay_evidence=evidence)
        self.assertTrue(clean["promotion"]["promote"], clean["promotion"])
        self.assertFalse(paired.build_paired_report(arms, synthetic=True, gameplay_evidence=evidence)["promotion"]["promote"])
        for entry in evidence.values():
            del entry["last_action_wall_latency_p99_s"]
        rejected = paired.build_paired_report(arms, gameplay_evidence=evidence)
        self.assertFalse(rejected["promotion"]["promote"])
        for name in arms:
            self.assertIn(f"missing_gameplay_metric:{name}:last_action_wall_latency_p99_s", rejected["promotion"]["blocked_by"])

    def test_raw_json_validation_rejects_repairable_and_duplicate_key_output(self):
        request = paired.synthetic_arms()["on"]["requests"][0]
        raw, truth_roles = request["raw"], request["truth_roles"]
        self.assertTrue(paired.validate_raw_output(raw, truth_roles)["schema_valid"])
        for invalid in (f"```json\n{raw}\n```", '{"roles": {}, "roles": {}}', '{"roles": NaN}'):
            with self.subTest(raw=invalid):
                self.assertFalse(paired.validate_raw_output(invalid, truth_roles)["raw_json_ok"])
        invalid_schema = paired.validate_raw_output("{}", truth_roles)
        self.assertTrue(invalid_schema["raw_json_ok"])
        self.assertFalse(invalid_schema["schema_valid"])

    def test_chunk_cardinality_uses_tokens_instead_of_stream_events(self):
        arms = paired.synthetic_arms()
        request = arms["on"]["requests"][0]
        self.assertEqual(request["chunks"], [3, 1])
        self.assertEqual(request["output_tokens"], 4)
        request["output_tokens"] = len(request["chunks"])
        report = paired.build_paired_report(arms, synthetic=True)
        self.assertIn(f"invalid_token_trace:on:{request['case_id']}", report["promotion"]["blocked_by"])


def _paired_gameplay_evidence(arms):
    return {
        name: {
            "identity": copy.deepcopy(arm["identity"]),
            "runs": [
                {
                    "game_id": f"generated-{family}",
                    "run_id": f"seed-{seed}",
                    "family_component": f"family-{family}",
                    "archetype": "continuous_action",
                    "seed": seed,
                    "normalized_score": 0.4 if name == "off" else 0.45,
                }
                for family in range(8)
                for seed in range(2)
            ],
            "p0_p95_ms": 90,
            "p0_p99_ms": 100,
            "p0_max_ms": 110,
            "p0_over_130ms_count": 0,
            "run_frame_miss_rate": 0,
            "last_action_wall_latency_p99_s": 0.1,
            "effective_policy_coverage": 0.7 if name == "off" else 0.8,
            "state_age_p95_frames": 124 if name == "off" else 52,
            "scene_shift_recovery_p95_frames": 124 if name == "off" else 52,
            "serial_overhead_s_per_game": 10,
            "fixed_overhead_s": 30,
            "peak_vram_gib": 55,
            "peak_host_ram_gib": 9,
            "generation_error_rate": 0,
            "illegal_binding_rate": 0,
            "hazard_miss_rate": 0,
            "fatal_runtime_errors": 0,
        }
        for name, arm in arms.items()
    }


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _frame_bytes(index: int) -> bytes:
    return f"fixture frame {index}".encode()


def _lora_evidence(config):
    sources = [_sha(label) for label in (b"train source", b"validation source", b"test source")]
    source_graph = dict(zip(sources, ("f0", "f1", "f2")))
    split = {"f0": "train", "f1": "validation", "f2": "test"}
    manifest = {
        "source_graph": source_graph,
        "source_graph_sha": lora.canonical_sha256(source_graph),
        "split": split,
        "split_sha": lora.canonical_sha256(split),
        "public_schema": "ggc_policy_v2",
        "samples": [],
    }
    semantic = {
        "model_id": config["model_id"],
        "revision": config["revision"],
        "source_graph_sha": manifest["source_graph_sha"],
        "split_sha": manifest["split_sha"],
        "semantic_errors": 20,
        "evaluated_samples": 100,
    }
    teacher = {"executor_sha": lora.current_executor_sha(), "b": 0.2, "o2": 0.4, "verified_samples": {}}
    for kind in ("failure_recovery", "anti_shortcut"):
        _append_lora_sample(manifest, teacher, sources[0], kind)
    return semantic, teacher, manifest


def _append_lora_sample(manifest, teacher, source, kind):
    index = len(manifest["samples"])
    sample_id = f"sample-{index}"
    offset = 12 * index
    frames = [offset, offset + 4, offset + 8]
    policy = json.loads(POLICY_V2_THREE_SHOT_EXAMPLES[0][1])
    policy["roles"] = {"m1": "hero"}
    sample = {
        "sample_id": sample_id,
        "source_sha": source,
        "kind": kind,
        "frames": [
            {"path": f"frame-{frame}.png", "sha256": _sha(_frame_bytes(frame)), "frame": frame}
            for frame in frames
        ],
        "action_history": [],
        "marks": ["m1"],
        "assistant_json": json.dumps(policy),
    }
    manifest["samples"].append(sample)
    teacher["verified_samples"][sample_id] = {
        "baseline_score": 0.2,
        "teacher_score": 0.4,
        "checkpoint_match": True,
        "receipt": {"ok": True, "tool": "sequence", "received_frame": frames[-1], "frame": offset + 12},
        "action_program": {
            "tool": "sequence",
            "params": {"steps": [{"keys": ["ArrowRight"], "duration_frames": 2}, {"keys": [], "duration_frames": 0}]},
            "viewport": [160, 120],
        },
    }
    teacher["manifest_sha"] = lora.canonical_sha256(manifest)
    return sample


class NarrowLoraPilotTests(unittest.TestCase):
    def setUp(self):
        self.config = lora.load_config()
        self.semantic, self.teacher, self.manifest = _lora_evidence(self.config)

    def _gate(self, **kwargs):
        return lora.check_lora_prerequisites(self.config, self.semantic, self.teacher, self.manifest, **kwargs)

    def _assert_blocked(self, reason, **kwargs):
        report = self._gate(**kwargs)
        self.assertFalse(report["passed"], report)
        self.assertIn(reason, report["failures"], report)
        return report

    def _bind_teacher(self):
        self.teacher["manifest_sha"] = lora.canonical_sha256(self.manifest)

    def test_yaml_parses_with_pinned_narrow_bf16_pilot_defaults(self):
        yaml_path = ROOT / "configs/gemma_narrow_lora_v1.yaml"
        self.assertEqual(yaml.safe_load(yaml_path.read_text(encoding="utf-8")), self.config)
        expected = {
            "model_id": "google/gemma-4-26B-A4B-it",
            "revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
            "precision": "bf16",
            "pilot_max_samples": 2048,
            "max_seq_length": 2048,
            "image_count": 3,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 16,
            "warmup_fraction": 0.03,
            "epochs": 1,
            "learning_rate": 5e-5,
            "optimizer": "adamw",
            "gradient_checkpointing": True,
            "use_cache": False,
            "planning_vram_gib": 85,
            "hard_vram_gib": 95,
        }
        for field, value in expected.items():
            with self.subTest(field=field):
                self.assertEqual(self.config[field], value)
        adapter = self.config["lora"]
        self.assertEqual((adapter["rank"], adapter["alpha"], adapter["dropout"]), (16, 32, 0.05))
        self.assertCountEqual(adapter["target_modules"], ["q_proj", "o_proj"])

    def test_missing_semantic_error_report_blocks_training(self):
        self.semantic = None
        self._assert_blocked("semantic_error_report_missing")

    def test_semantic_error_rate_must_strictly_exceed_threshold(self):
        self.semantic["semantic_errors"] = 1
        self.semantic["evaluated_samples"] = 20
        self.assertEqual(self.config["min_semantic_error_rate"], 0.05)
        self._assert_blocked("semantic_error_rate_below_threshold")

    def test_teacher_o2_must_strictly_exceed_baseline(self):
        self.teacher["o2"] = self.teacher["b"]
        self._assert_blocked("teacher_o2_not_above_baseline")

    def test_positive_teacher_score_cannot_override_illegal_executor_program(self):
        sample = next(iter(self.teacher["verified_samples"].values()))
        sample["action_program"]["params"]["steps"][0]["duration_frames"] = -1
        self._assert_blocked("teacher_sample_not_executable")

    def test_stale_executor_fingerprint_blocks_teacher_evidence(self):
        self.teacher["executor_sha"] = _sha(b"earlier executor")
        self._assert_blocked("teacher_executor_mismatch")

    def test_missing_provenance_and_split_hashes_block_training(self):
        manifest = self.manifest
        for field in ("source_graph_sha", "split_sha"):
            with self.subTest(field=field):
                self.manifest = copy.deepcopy(manifest)
                del self.manifest[field]
                self._bind_teacher()
                self._assert_blocked("family_holdout_provenance_invalid")

    def test_forged_split_hash_and_holdout_sample_block_training(self):
        self.manifest["split_sha"] = _sha(b"forged split hash")
        self.semantic["split_sha"] = self.manifest["split_sha"]
        self._bind_teacher()
        self._assert_blocked("family_holdout_provenance_invalid")

        self.semantic, self.teacher, self.manifest = _lora_evidence(self.config)
        holdout_source = next(source for source, family in self.manifest["source_graph"].items() if family == "f1")
        self.manifest["samples"][0]["source_sha"] = holdout_source
        self._bind_teacher()
        report = self._assert_blocked("sample_manifest_invalid")
        self.assertIn("held-out", report["details"]["samples"])

    def test_over_budget_blocks_even_with_full_scale_flag_alone(self):
        template = self.manifest["samples"][0]
        count_to_add = 2049 - len(self.manifest["samples"])
        self.manifest["samples"].extend({**template, "sample_id": f"extra-{i}"} for i in range(count_to_add))
        self._bind_teacher()
        self._assert_blocked("pilot_sample_cap_exceeded")
        self._assert_blocked("pilot_pass_evidence_required", allow_full_scale=True)

    def test_full_scale_accepts_independent_pass_evidence_with_explicit_flag(self):
        self.config["pilot_max_samples"] = 2
        pilot = self._gate()
        self.assertTrue(pilot["passed"], pilot)
        pilot_report = {
            "pilot_passed": True,
            "model_id": self.config["model_id"],
            "revision": self.config["revision"],
            "executor_sha": pilot["executor_sha"],
            "source_graph_sha": pilot["source_graph_sha"],
            "split_sha": pilot["split_sha"],
            "training_samples": pilot["sample_count"],
            "pilot_manifest_sha": pilot["train_manifest_hash"],
            "adapter_sha256": _sha(b"pilot adapter fixture"),
            "heldout_seed_deltas": {"17": 0.03, "43": 0.04},
        }
        source = self.manifest["samples"][0]["source_sha"]
        _append_lora_sample(self.manifest, self.teacher, source, "failure_recovery")
        self._assert_blocked("pilot_sample_cap_exceeded", pilot_report=pilot_report)
        report = self._gate(allow_full_scale=True, pilot_report=pilot_report)
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["sample_count"], 3)

    def test_relabeling_duplicate_public_observations_blocks_training(self):
        original = self.manifest["samples"][0]
        duplicate = _append_lora_sample(self.manifest, self.teacher, original["source_sha"], "failure_recovery")
        for frame, original_frame in zip(duplicate["frames"], original["frames"]):
            frame["sha256"] = original_frame["sha256"]
        self._bind_teacher()
        report = self._assert_blocked("sample_manifest_invalid")
        self.assertIn("duplicate public training observation", report["details"]["samples"])

    def test_clean_paired_executable_and_disjoint_evidence_passes(self):
        report = self._gate()
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["sample_count"], 2)
        self.assertAlmostEqual(report["semantic_error_rate"], 0.2)

    def test_dry_run_gate_reads_local_manifest_and_refuses_tampered_frame(self):
        scratch = Path("D:/Codex/Artifacts") if os.name == "nt" else None
        with tempfile.TemporaryDirectory(prefix="wave18-lora-gate-test-", dir=scratch) as temporary:
            root = Path(temporary)
            for sample in self.manifest["samples"]:
                for frame in sample["frames"]:
                    (root / frame["path"]).write_bytes(_frame_bytes(frame["frame"]))
            command = [sys.executable, str(ROOT / "scripts/train_gemma_narrow_lora_pilot.py"), "--dry-run-gate"]
            for flag, content in (
                ("--manifest", self.manifest),
                ("--semantic-error-report", self.semantic),
                ("--teacher-report", self.teacher),
            ):
                path = root / f"{flag[2:]}.json"
                path.write_text(json.dumps(content), encoding="utf-8")
                command.extend([flag, str(path)])

            def run_gate():
                return subprocess.run(
                    command,
                    cwd=ROOT,
                    env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

            clean = run_gate()
            self.assertEqual(clean.returncode, 0, clean.stderr or clean.stdout)
            self.assertTrue(json.loads(clean.stdout)["passed"])
            tampered = self.manifest["samples"][0]["frames"][0]["path"]
            (root / tampered).write_bytes(b"changed frame")
            rejected = run_gate()
            self.assertNotEqual(rejected.returncode, 0)
            self.assertFalse(json.loads(rejected.stdout)["passed"])


if __name__ == "__main__":
    unittest.main()
