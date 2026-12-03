from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from scripts.train_role_risk_head import _collate, _index_shards, _loss, _private_labels, _synthetic
from src.game_compiler.contracts import FrameStamp, TriState
from src.game_compiler.learned_evidence import (
    ACTION_DIM, EFFECTS, RISK_EVENTS, ROLES, CandidatePrior, CheckpointManifest, LearnedEvidencePrediction,
    LearnedEvidenceWorker, RoleControllabilityRiskNet, as_unverified_prior, export_verified_checkpoint,
)


ROOT = Path(__file__).resolve().parents[1]
TEST_ARTIFACTS = Path("D:/Codex/Artifacts/wave17-pr5-learned-head/tests") if os.name == "nt" else None
STAMP = FrameStamp(2, 3, 20)
DIGESTS = {"source_graph_sha": "a" * 64, "split_sha": "b" * 64, "config_sha": "c" * 64}


def setUpModule():
    global previous_threads
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    if TEST_ARTIFACTS is not None:
        TEST_ARTIFACTS.mkdir(parents=True, exist_ok=True)


def tearDownModule():
    torch.set_num_threads(previous_threads)


def observations():
    prev = np.zeros((32, 48, 3), dtype=np.uint8)
    curr = prev.copy()
    curr[8:24, 10:30, 0] = 200
    return prev, curr, np.array([[0.2, 0.25, 0.4, 0.5, 0, 0]], dtype=np.float32), np.zeros(ACTION_DIM, np.float32)


class RoleRiskModelTests(unittest.TestCase):
    def test_small_model_and_strict_allocation_cap(self):
        model = RoleControllabilityRiskNet()
        self.assertLess(sum(p.numel() for p in model.parameters()), 10_000_000)
        with self.assertRaisesRegex(ValueError, "parameter count"):
            RoleControllabilityRiskNet(hidden_dim=10_000)

    def test_forward_backward_reduces_synthetic_loss(self):
        torch.manual_seed(17)
        model = RoleControllabilityRiskNet()
        batch, _ = _collate(_synthetic(16, 17, model.risk_horizons))
        prev, curr, boxes, action, mask, *targets = batch
        inputs = prev.float() / 255, curr.float() / 255, boxes, action, mask
        weights = dict(role=1., role_focal_gamma=2., controllability=2., effects=2., risk=1., risk_brier=.1,
                       score_sign=.25)
        opt = torch.optim.AdamW(model.parameters(), lr=0.015)
        initial = _loss(model(*inputs), *targets, weights).item()
        for _ in range(40):
            opt.zero_grad(set_to_none=True)
            loss = _loss(model(*inputs), *targets, weights)
            loss.backward()
            opt.step()
        result = model(*inputs)
        self.assertEqual(result.role_logits.shape, (16, 3, len(ROLES)))
        self.assertEqual(result.controllability_logits.shape, (16, 3, 1 + len(EFFECTS)))
        self.assertEqual(result.risk_logits.shape, (16, len(model.risk_horizons), len(RISK_EVENTS)))
        self.assertEqual(result.score_sign_logits.shape, (16, len(model.risk_horizons), 3))
        self.assertTrue((result.risk_logits.diff(dim=1) >= 0).all())
        self.assertLess(_loss(result, *targets, weights).item(), initial * 0.7)

    @torch.inference_mode()
    def test_empty_and_padded_candidates_share_risk_context(self):
        model = RoleControllabilityRiskNet()
        delta = torch.zeros(1, 3, 32, 48)
        action = torch.zeros(1, ACTION_DIM)
        empty = model(None, delta, torch.empty(1, 0, 6), action)
        padded = model(None, delta, torch.ones(1, 1, 6), action, torch.zeros(1, 1, dtype=torch.bool))
        self.assertEqual(empty.role_logits.shape, (1, 0, len(ROLES)))
        torch.testing.assert_close(empty.risk_logits, padded.risk_logits)

    @torch.inference_mode()
    def test_cpu_forward_fast(self):
        model = RoleControllabilityRiskNet().eval()
        h, w = model.input_hw
        sample = torch.zeros(1, 3, h, w)
        inputs = sample, sample, torch.full((1, 32, 6), 0.15), torch.zeros(1, ACTION_DIM)
        for _ in range(50):
            model(*inputs)
        timings = []
        for _ in range(100):
            start = time.perf_counter_ns()
            model(*inputs)
            timings.append((time.perf_counter_ns() - start) / 1e6)
        p95 = float(np.percentile(timings, 95))
        print(f"Wave 17 CPU model forward p95 {p95:.3f} ms (one thread, 32 candidates)", flush=True)
        # A regression guard with margin for loaded CI. The 3 ms deployment target is end-to-end.
        self.assertLess(p95, 12.0)


class LearnedEvidenceWorkerTests(unittest.TestCase):
    def setUp(self):
        self.worker = LearnedEvidenceWorker(RoleControllabilityRiskNet(), device="cpu", model_manifest_sha="d" * 64)
        self.addCleanup(self.worker.close, 5)

    def offer(self, stamp):
        deadline = time.monotonic() + 5
        obs = observations()
        while not self.worker.offer_observation(stamp, *obs):
            if time.monotonic() >= deadline:
                self.fail("worker never accepted an observation")
            time.sleep(0.001)

    def wait_prediction(self, stamp, *, source=None):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            prediction = self.worker.poll_latest(stamp)
            if prediction is not None and (source is None or prediction.stamp == source):
                return prediction
            time.sleep(0.001)
        self.fail("worker never delivered the expected prediction")

    def test_typed_shadow_prediction(self):
        self.offer(STAMP)
        pred = self.wait_prediction(STAMP)
        self.assertEqual(pred.stamp, STAMP)
        self.assertEqual(pred.model_manifest_sha, "d" * 64)
        self.assertTrue(pred.shadow_only)
        self.assertEqual(len(pred.candidates), 1)
        candidate = pred.candidates[0]
        self.assertEqual(tuple(candidate.role_probs), ROLES)
        self.assertAlmostEqual(sum(candidate.role_probs.values()), 1.0, places=5)
        self.assertTrue(0 <= candidate.controllable_prob <= 1)
        self.assertEqual(tuple(candidate.effect_probs), EFFECTS)
        self.assertEqual([risk.horizon_frames for risk in pred.risk_by_horizon], [4, 12, 40, 80, 160])
        self.assertEqual(tuple(pred.risk_by_horizon[2].event_probs), RISK_EVENTS)
        self.assertAlmostEqual(sum(pred.risk_by_horizon[2].score_sign_probs.values()), 1.0, places=5)
        self.assertEqual(pred.risk_score, max(pred.risk_by_horizon[2].event_probs.values()))
        with self.assertRaises(TypeError):
            candidate.role_probs["hero"] = 0.99

    def test_discards_stale_episode_and_scene(self):
        for current in (FrameStamp(3, 1, 0), FrameStamp(2, 4, 20)):
            with self.subTest(current=current):
                self.worker.reset()
                self.offer(STAMP)
                self.wait_prediction(STAMP)
                self.assertIsNone(self.worker.poll_latest(current))
                self.assertIsNone(self.worker.poll_latest(STAMP))

    def test_discards_aged_and_future_predictions(self):
        self.offer(STAMP)
        self.wait_prediction(STAMP)
        self.assertIsNone(self.worker.poll_latest(replace(STAMP, frame=19)))
        self.assertIsNotNone(self.worker.poll_latest(replace(STAMP, frame=32), max_age_frames=12))
        self.assertIsNone(self.worker.poll_latest(replace(STAMP, frame=33), max_age_frames=12))
        self.assertIsNone(self.worker.poll_latest(STAMP))

    def test_pending_slot_replaces_stale_input_and_never_waits_for_inference(self):
        started, unblock = Event(), Event()
        real_predict = self.worker._predict
        frames = []

        def predict(obs):
            frames.append(obs.stamp.frame)
            if obs.stamp == STAMP:
                started.set()
                self.assertTrue(unblock.wait(5))
            return real_predict(obs)

        with patch.object(self.worker, "_predict", side_effect=predict):
            self.offer(STAMP)
            try:
                self.assertTrue(started.wait(5))
                self.offer(replace(STAMP, frame=21))
                self.offer(replace(STAMP, frame=22))
            finally:
                unblock.set()
            newest = replace(STAMP, frame=22)
            self.wait_prediction(newest, source=newest)
        self.assertEqual(frames, [20, 22])

    def test_reset_invalidates_inflight_result_even_when_stamp_is_reused(self):
        started, unblock, next_started, next_unblock = Event(), Event(), Event(), Event()
        real_predict = self.worker._predict

        def predict(obs):
            if not started.is_set():
                started.set()
                self.assertTrue(unblock.wait(5))
            else:
                next_started.set()
                self.assertTrue(next_unblock.wait(5))
            return real_predict(obs)

        with patch.object(self.worker, "_predict", side_effect=predict):
            try:
                self.offer(STAMP)
                self.assertTrue(started.wait(5))
                self.worker.reset()
                self.offer(STAMP)
                unblock.set()
                self.assertTrue(next_started.wait(5))
                self.assertIsNone(self.worker.poll_latest(STAMP))
            finally:
                unblock.set()
                next_unblock.set()
            self.wait_prediction(STAMP)

    def test_false_hero_with_high_confidence_has_no_control_authority(self):
        candidate = CandidatePrior({"hero": 0.999}, 0.999, {"translation": 0.999})
        prediction = LearnedEvidencePrediction(STAMP, (candidate,), 0.999, "d" * 64)
        prior = as_unverified_prior(prediction)
        self.assertIs(prior.prediction, prediction)
        self.assertTrue(prior.shadow_only)
        self.assertEqual(prior.verified_controls, ())
        self.assertIs(prior.hero_locked, TriState.UNKNOWN)
        self.assertIs(prior.input_effect_seen, TriState.UNKNOWN)
        with self.assertRaises(FrozenInstanceError):
            prior.verified_controls = ("fake",)
        with self.assertRaises(ValueError):
            replace(prediction, shadow_only=False)


class CheckpointAndTrainingTests(unittest.TestCase):
    def test_rejects_private_metadata_and_disallowed_output_files(self):
        model = RoleControllabilityRiskNet()
        with tempfile.TemporaryDirectory(dir=TEST_ARTIFACTS) as tmp:
            out = Path(tmp)
            for key in ("game_id", "title", "source_path"):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "private field"):
                    export_verified_checkpoint(out, model, public_metadata={"nested": [{key: "private"}]}, **DIGESTS)
            self.assertEqual(list(out.iterdir()), [])
            (out / "teacher_truth.jsonl").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disallowed file"):
                export_verified_checkpoint(out, model, **DIGESTS)

    def test_rejects_disallowed_internal_zip_member(self):
        real_save = torch.save

        def contaminate(tensors, payload):
            real_save(tensors, payload)
            with ZipFile(payload, "a") as archive:
                archive.writestr("archive/source_path.txt", "private")

        with tempfile.TemporaryDirectory(dir=TEST_ARTIFACTS) as tmp, patch.object(torch, "save", contaminate):
            with self.assertRaisesRegex(ValueError, "disallowed member"):
                export_verified_checkpoint(tmp, RoleControllabilityRiskNet(), **DIGESTS)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_rejects_hidden_tensor_in_checkpoint(self):
        model = RoleControllabilityRiskNet()
        model.register_buffer("source_path", torch.tensor([1.]))
        with tempfile.TemporaryDirectory(dir=TEST_ARTIFACTS) as tmp:
            with self.assertRaisesRegex(ValueError, "parameter names"):
                export_verified_checkpoint(tmp, model, **DIGESTS)

    def test_shard_join_honors_unseen_family_split_and_rejects_sibling_leakage(self):
        def row(digit, split):
            identity = {"window_id": digit * 32, "sample_id": digit * 32}
            return identity, {**identity, "meta": {
                "schema": "causal_roles_v1", "split": split, "family_component_id": digit,
                "source_tree_sha256": digit * 64, "episode_uuid": digit, "checkpoint_digest": digit,
                "rollout_branch_group": digit, "adapter_sha256": "a" * 64, "normalization_sha256": "b" * 64,
            }}

        def write_rows(path, rows):
            path.write_text("".join(json.dumps(value) + "\n" for value in rows), encoding="utf-8")

        student_one, train = row("1", "train")
        student_two, val = row("2", "val_unseen_family")
        with tempfile.TemporaryDirectory(dir=TEST_ARTIFACTS) as tmp:
            student, truth = Path(tmp) / "student.jsonl", Path(tmp) / "truth.jsonl"
            write_rows(student, (student_two, student_one))
            write_rows(truth, (train, val))
            splits, *_ = _index_shards(student, truth)
            self.assertEqual([window.family for window in splits["train"]], ["1"])
            self.assertEqual([window.family for window in splits["val"]], ["2"])
            val["meta"]["rollout_branch_group"] = train["meta"]["rollout_branch_group"]
            write_rows(truth, (train, val))
            with self.assertRaisesRegex(ValueError, "cross-split"):
                _index_shards(student, truth)

    def test_verified_non_motion_effect_requires_a_public_candidate(self):
        target = {"meta": {}, "private_target": {
            "entities": [{"role": "hero", "bbox_norm": [0.25, 0.25, 0.25, 0.25], "frame_offset": 0,
                          "visible": True, "label_observable": True}],
            "effect": {"eligible": True, "causal_confidence": 1, "kind_multihot": ["charge"],
                       "delta_vs_noop": [0., 0.]},
            "risk_by_horizon": {"4": 1, "12": None},
        }}
        boxes = np.array([[0.25, 0.25, 0.25, 0.25]], dtype=np.float32)
        role, control, risk, _ = _private_labels(target, boxes, (4, 12))
        self.assertEqual(role.tolist(), [0])
        self.assertEqual(control[0, 0], 1)
        self.assertEqual(control[0, 1 + EFFECTS.index("charge")], 1)
        self.assertEqual(control[0, 1 + EFFECTS.index("translation")], 0)
        self.assertEqual(risk.tolist(), [[1, -1, -1], [-1, -1, -1]])
        self.assertEqual(len(_private_labels(target, boxes[:0], (4, 12))[0]), 0)
        target["private_target"]["effect"]["eligible"] = False
        self.assertTrue((_private_labels(target, boxes, (4, 12))[1] == -1).all())

    def test_offline_synthetic_cli_manifest_and_weights(self):
        with tempfile.TemporaryDirectory(dir=TEST_ARTIFACTS) as tmp:
            out = Path(tmp)
            process = subprocess.run(
                [sys.executable, str(ROOT / "scripts/train_role_risk_head.py"), "--smoke-synthetic",
                 "--out-dir", tmp, "--device", "cpu"], cwd=ROOT,
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertEqual({p.name for p in out.iterdir()}, {"checkpoint.pt", "checkpoint_manifest.json", "eval_metrics.json"})
            manifest_bytes = (out / "checkpoint_manifest.json").read_bytes()
            manifest_fields = json.loads(manifest_bytes)
            self.assertTrue(manifest_fields.pop("shadow_only"))
            self.assertEqual(manifest_fields.pop("schema_version"), 1)
            manifest = CheckpointManifest(**manifest_fields)
            model = RoleControllabilityRiskNet(**manifest.architecture)
            weights = out / "checkpoint.pt"
            self.assertEqual(manifest.weights_sha256, hashlib.sha256(weights.read_bytes()).hexdigest())
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            metrics = json.loads((out / "eval_metrics.json").read_bytes())
            self.assertEqual(metrics["model_manifest_sha"], hashlib.sha256(manifest_bytes).hexdigest())
            self.assertEqual(metrics["evaluation_scope"], "synthetic")
            self.assertEqual(metrics["val_windows"], 12)
            self.assertFalse(metrics["deployment_go"])


if __name__ == "__main__":
    unittest.main()
