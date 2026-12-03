from __future__ import annotations

import io
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.game_compiler.compiler import (
    MAX_OUTPUT_TOKENS,
    AsyncCompilerWorker,
    BackendOutput,
    HeuristicCompilerBackend,
    ReplayCompilerBackend,
    VLMCompilerBackend,
)
from src.game_compiler.contracts import CompileRequest, FrameStamp
from src.game_compiler.dsl import SCHEMA_VERSION
from src.game_compiler.skills import SKILL_CATALOG


def _request(frame: int = 4, *, episode: int = 1, scene: int = 1, **extra) -> CompileRequest:
    return CompileRequest(
        f"{episode}:{scene}:{frame}", FrameStamp(episode, scene, frame),
        "Explore an original puzzle", "Arrow keys step", (64, 48), {}, (), (), SKILL_CATALOG,
        category="static_board", scene_hash="board-a", **extra,
    )


def _observe_plan(ttl: int = 24) -> str:
    return json.dumps({
        "schema_version": SCHEMA_VERSION,
        "ttl_frames": ttl,
        "primary": {
            "option_id": "observe", "goal": "Observe current gameplay",
            "steps": [{"op": "call_skill", "skill_id": "observe"}],
            "postconditions": [{"fact": "gameplay_confirmed"}],
        },
    })


def _click_plan() -> str:
    raw = json.loads(_observe_plan())
    raw["primary"]["steps"] = [{"op": "call_skill", "skill_id": "activate_target", "target_handle": "accept"}]
    return json.dumps(raw)


class _Backend:
    def __init__(self, raw: str | None = None, *, block_first: bool = False) -> None:
        self.raw = _observe_plan() if raw is None else raw
        self.requests: list[CompileRequest] = []
        self.entered = threading.Event()
        self.release = threading.Event()
        if not block_first:
            self.release.set()

    def compile(self, request: CompileRequest) -> BackendOutput:
        self.requests.append(request)
        self.entered.set()
        if not self.release.wait(3):
            raise RuntimeError("Test did not release the backend")
        return BackendOutput(self.raw, gpu_seconds=0.25, ttft_ms=1.2, output_tokens=5)


class CompilerWorkerTests(unittest.TestCase):
    def _worker(self, backend) -> AsyncCompilerWorker:
        worker = AsyncCompilerWorker(backend)
        self.addCleanup(worker.close, 3)
        return worker

    def _offer(self, worker, request):
        self.assertTrue(worker.offer(request))

    def test_running_and_latest_waiting_only(self):
        backend = _Backend(block_first=True)
        worker = self._worker(backend)
        self.addCleanup(backend.release.set)
        first, replaced, newest = (_request(frame) for frame in (4, 8, 12))
        self._offer(worker, first)
        self.assertTrue(backend.entered.wait(1))
        self.assertTrue(worker.inflight)
        self._offer(worker, replaced)
        self._offer(worker, newest)
        self.assertFalse(worker.offer(replaced))
        self.assertFalse(worker.drain(0))
        self.assertIsNone(worker.poll(newest.stamp))
        backend.release.set()
        self.assertTrue(worker.drain(2))

        self.assertEqual(backend.requests, [first, newest])
        completion = worker.poll_result(replace(newest.stamp, frame=16))
        self.assertIsNotNone(completion.plan)
        self.assertEqual(completion.plan.issued_stamp, newest.stamp)
        self.assertTrue(completion.schema_valid)
        self.assertEqual(completion.gpu_seconds, 0.25)
        self.assertEqual(completion.ttft_ms, 1.2)
        self.assertGreaterEqual(completion.latency_ms, 0)
        self.assertIsNone(worker.poll(newest.stamp))
        stats = worker.stats()
        self.assertEqual(stats["replaced_pending"], 1)
        self.assertEqual(stats["superseded_results"], 1)
        self.assertEqual(stats["started"], 2)
        self.assertEqual(stats["gpu_seconds"], 0.50)
        self.assertEqual(
            {key: stats[key] for key in ("requested", "accepted", "validated", "rejected", "expired", "consumed", "gpu_s")},
            {"requested": 4, "accepted": 3, "validated": 2, "rejected": 0, "expired": 0, "consumed": 1, "gpu_s": 0.50},
        )
        self.assertEqual(worker.gpu_s, 0.50)
        self.assertFalse(stats["inflight"])

    def test_writing_or_polling_never_waits_on_worker_state(self):
        worker = self._worker(_Backend())
        request = _request()
        with ThreadPoolExecutor(max_workers=1) as caller:
            with worker._lock:
                self.assertFalse(caller.submit(worker.offer, request).result(timeout=1))
                self.assertIsNone(caller.submit(worker.poll, request.stamp).result(timeout=1))
                caller.submit(worker.invalidate_epoch, request.stamp).result(timeout=1)
        self.assertEqual(worker.stats()["lock_contention"], 2)
        self._offer(worker, request)
        self.assertTrue(worker.drain(2))
        self.assertIsNotNone(worker.poll(request.stamp))

    def test_invalidation_discards_running_and_waiting_generations(self):
        backend = _Backend(block_first=True)
        worker = self._worker(backend)
        self.addCleanup(backend.release.set)
        beginning, outdated, current = _request(), _request(8), _request(12, scene=2)
        self._offer(worker, beginning)
        self.assertTrue(backend.entered.wait(1))
        self._offer(worker, outdated)
        worker.invalidate_epoch(current.stamp)
        self.assertFalse(worker.inflight)
        self.assertFalse(worker.offer(outdated))
        self._offer(worker, current)
        backend.release.set()
        self.assertTrue(worker.drain(2))
        self.assertEqual(backend.requests, [beginning, current])
        self.assertEqual(worker.poll(current.stamp).issued_stamp, current.stamp)
        self.assertEqual(worker.stats()["stale_results"], 1)
        self.assertEqual(worker.stats()["discarded_pending"], 1)

    def test_completed_results_reject_expired_future_or_wrong_generation(self):
        for stamp, status in (
            (FrameStamp(1, 1, 8), "expired"),
            (FrameStamp(1, 1, 0), "stale"),
            (FrameStamp(1, 2, 4), "stale"),
            (FrameStamp(2, 1, 4), "stale"),
        ):
            with self.subTest(stamp=stamp):
                worker = self._worker(_Backend(_observe_plan(ttl=4)))
                self._offer(worker, _request())
                self.assertTrue(worker.drain(2))
                result = worker.poll_result(stamp)
                self.assertEqual(result.status, status)
                self.assertTrue(result.schema_valid)
                self.assertIsNone(result.plan)

    def test_target_ids_must_be_visible_current_unambiguous_and_unexpired(self):
        target = {
            "handle_id": "accept", "visible": True,
            "episode_epoch": 1, "scene_epoch": 1, "expires_at_frame": 12,
        }
        cases = (
            ((), "invalid", 8),
            (({**target, "scene_epoch": 0},), "invalid", 8),
            (({**target, "episode_epoch": 0},), "invalid", 8),
            (({**target, "visible": False},), "invalid", 8),
            ((target, target), "invalid", 8),
            (({**target, "expires_at_frame": 2},), "invalid", 8),
            ((target,), "ready", 12),
            ((target,), "expired", 13),
        )
        for targets, status, frame in cases:
            with self.subTest(targets=targets, status=status):
                worker = self._worker(_Backend(_click_plan()))
                request = replace(_request(), targets=targets)
                self._offer(worker, request)
                self.assertTrue(worker.drain(2))
                result = worker.poll_result(replace(request.stamp, frame=frame))
                self.assertEqual(result.status, status)
                self.assertEqual(result.plan is not None, status == "ready")

    def test_invalid_backend_output_cannot_poison_next_request(self):
        duplicate = _observe_plan().replace('"ttl_frames": 24', '"ttl_frames": 24, "ttl_frames": 24')
        backend = _Backend(duplicate)
        worker = self._worker(backend)
        request = _request()
        self._offer(worker, request)
        self.assertTrue(worker.drain(2))
        result = worker.poll_result(request.stamp)
        self.assertEqual(result.status, "invalid")
        self.assertFalse(result.schema_valid)
        self.assertIsNone(result.plan)
        self.assertIn("Duplicate", result.error)
        backend.raw = _observe_plan()
        following = _request(8)
        self._offer(worker, following)
        self.assertTrue(worker.drain(2))
        self.assertIsNotNone(worker.poll(following.stamp))
        self.assertEqual(worker.stats()["schema_invalid"], 1)

    def test_close_discards_pending_but_waits_safely_for_running_backend(self):
        backend = _Backend(block_first=True)
        worker = self._worker(backend)
        self.addCleanup(backend.release.set)
        self._offer(worker, _request())
        self.assertTrue(backend.entered.wait(1))
        self._offer(worker, _request(8))
        self.assertFalse(worker.close(0))
        self.assertFalse(worker.offer(_request(12)))
        backend.release.set()
        self.assertTrue(worker.close(2))
        self.assertTrue(worker.drain(0))
        self.assertIsNone(worker.poll(_request().stamp))
        self.assertEqual(len(backend.requests), 1)
        self.assertEqual(worker.stats()["discarded_pending"], 1)

    def test_heuristic_grid_plan_and_safe_fallback(self):
        worker = self._worker(HeuristicCompilerBackend(grid_direction="left"))
        request = _request()
        grid = replace(
            request, capabilities=frozenset({"keyboard"}),
            facts={"gameplay_confirmed": "TRUE", "hazard_imminent": "FALSE", "animation_active": "FALSE"},
        )
        self._offer(worker, grid)
        self.assertTrue(worker.drain(2))
        step = worker.poll(grid.stamp).primary.steps[0]
        self.assertEqual((step.skill_id, step.max_frames, step.args["direction"]), ("grid_step", 1, "left"))
        next_request = replace(grid, stamp=FrameStamp(1, 1, 8), facts={**grid.facts, "animation_active": "UNKNOWN"})
        self._offer(worker, next_request)
        self.assertTrue(worker.drain(2))
        self.assertEqual(worker.poll(next_request.stamp).primary.steps[0].op, "observe_until")

    def test_replay_exact_identity_and_miss(self):
        raw = _observe_plan()
        row = {"episode_epoch": 1, "scene_hash": "board-a", "category": "static_board", "raw": raw}
        for contents in (json.dumps(row) + "\n", json.dumps([row])):
            with patch.object(Path, "read_text", return_value=contents):
                backend = ReplayCompilerBackend.from_file("recorded.jsonl")
            self.assertEqual(backend.compile(_request()), raw)
        with patch.object(Path, "read_text", return_value=json.dumps([row, row])):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                ReplayCompilerBackend("recorded.json")
        worker = self._worker(ReplayCompilerBackend({(1, "board-a", "static_board"): raw}))
        self._offer(worker, _request())
        self.assertTrue(worker.drain(2))
        self.assertIsNotNone(worker.poll(_request().stamp))
        miss = replace(_request(8), scene_hash="board-b")
        self._offer(worker, miss)
        self.assertTrue(worker.drain(2))
        self.assertEqual(worker.poll_result(miss.stamp).status, "cache_miss")
        self.assertEqual(worker.stats()["cache_hits"], 1)
        self.assertEqual(worker.stats()["cache_misses"], 1)

    def test_vlm_worker_passes_real_images_and_strict_token_cap(self):
        observed = {}
        raw = _observe_plan()

        class Batch(dict):
            def to(self, device):
                observed["device"] = device
                return self

        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                observed["messages"] = messages
                observed["template"] = kwargs
                return "formatted chat"

            def __call__(self, *, text, images, return_tensors):
                observed["thread"] = threading.get_ident()
                observed["images"] = [(isinstance(image, Image.Image), image.mode, image.size) for image in images]
                observed["prompt"] = text
                observed["return_tensors"] = return_tensors
                return Batch(input_ids=np.array([[1, 2]]), pixel_values=np.array([[7]]))

            def batch_decode(self, tokens, skip_special_tokens):
                observed["tokens"] = tokens.tolist()
                return [raw]

        class Model:
            config = SimpleNamespace(image_token_id=2)

            def generate(self, *, input_ids, pixel_values, max_new_tokens, do_sample, streamer):
                observed["max_new_tokens"] = max_new_tokens
                observed["do_sample"] = do_sample
                streamer.put(input_ids)
                streamer.put(np.array([3]))
                streamer.put(np.array([4]))
                streamer.end()
                return np.array([[1, 2, 3, 4]])

        jpeg = io.BytesIO()
        Image.new("RGB", (64, 48), "#335599").save(jpeg, "JPEG")
        worker = self._worker(VLMCompilerBackend(processor=Processor(), model=Model(), device="cpu"))
        request = _request(image_jpeg=jpeg.getvalue(), crop_boxes=((0.0, 0.0, 0.5, 0.5),))
        self._offer(worker, request)
        self.assertTrue(worker.drain(2))
        result = worker.poll_result(request.stamp)
        self.assertTrue(result.schema_valid, result.error)
        self.assertNotEqual(observed["thread"], threading.get_ident())
        system, *few_shot, user = observed["messages"]
        self.assertEqual(len(few_shot), 6)
        self.assertEqual(system["role"], "system")
        self.assertIn("JSON object only", system["content"])
        self.assertEqual(user["role"], "user")
        self.assertEqual([item["type"] for item in user["content"]], ["image", "image", "image", "text"])
        self.assertEqual(json.loads(user["content"][-1]["text"])["category"], request.category)
        self.assertEqual(observed["prompt"], ["formatted chat"])
        self.assertEqual(observed["return_tensors"], "pt")
        self.assertEqual(observed["device"], "cpu")
        self.assertEqual(observed["max_new_tokens"], MAX_OUTPUT_TOKENS)
        self.assertFalse(observed["do_sample"])
        self.assertEqual(observed["tokens"], [[3, 4]])
        self.assertEqual(len(observed["images"]), 3)
        self.assertTrue(all(is_image and mode == "RGB" for is_image, mode, _ in observed["images"]))
        self.assertEqual(observed["images"][0][2], (64, 48))
        self.assertEqual(observed["images"][1][2], (32, 24))
        self.assertEqual(result.fallback_crops, 1)
        self.assertEqual(result.input_tokens, 2)
        self.assertEqual(result.visual_tokens, 1)
        self.assertEqual(result.output_tokens, 2)
        self.assertGreaterEqual(result.latency_ms, result.ttft_ms)
        self.assertEqual(result.gpu_seconds, 0)

        bad = _request(8, image_jpeg=b"broken jpeg")
        self._offer(worker, bad)
        self.assertTrue(worker.drain(2))
        self.assertEqual(worker.poll_result(bad.stamp).status, "error")

    def test_token_clock_counts_mtp_multi_token_chunks(self):
        import numpy as np
        from src.game_compiler.compiler import _TokenClock

        clock = _TokenClock()
        # First call is the prompt (must be skipped)
        clock.put(np.array([[10, 11, 12, 13, 14]]))
        self.assertEqual(clock.count, 0)
        self.assertIsNone(clock.first)
        # Transformers MTP / speculative decoding delivers 3 tokens then 1 token -> must count as 4
        clock.put(np.array([[101, 102, 103]]))
        clock.put(np.array([[104]]))
        self.assertEqual(clock.count, 4)
        self.assertIsNotNone(clock.first)
        self.assertGreaterEqual(clock.last, clock.first)


if __name__ == "__main__":
    unittest.main()
