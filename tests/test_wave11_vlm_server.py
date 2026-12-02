"""Exercise Wave 11.1 with real spawned backend processes and real IPC."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
import unittest
from dataclasses import FrozenInstanceError
from typing import Any, Callable

from src.game_compiler.vlm_server import VLMClient


def _mock_factory() -> Callable[[dict[str, Any]], str]:
    def infer(payload: dict[str, Any]) -> str:
        mode = payload.get("mode")
        if mode == "crash":
            os._exit(1)
        if mode == "error":
            raise RuntimeError("mock inference failed")
        if mode == "slow":
            time.sleep(0.25)
        if mode == "hang":
            time.sleep(30)
        return payload["text"]

    return infer


class VLMServerTests(unittest.TestCase):
    def make_client(self, **options):
        client = VLMClient(f"{__name__}:_mock_factory", **options)
        self.addCleanup(client.close, 0)
        return client

    def wait_for(self, check: Callable[[], Any], timeout: float = 5.0) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = check()
            if result:
                return result
            time.sleep(0.003)
        self.fail("condition was not met before the test deadline")

    def submit(self, client, mode=None, **overrides):
        stamp = {"episode_epoch": 7, "scene_epoch": 12, "source_frame": 100, **overrides}
        return client.submit({"text": "compiled", "mode": mode}, **stamp)

    def poll(self, client, **overrides):
        stamp = {"episode_epoch": 7, "scene_epoch": 12, "current_frame": 101, **overrides}
        return client.poll(**stamp)

    def warm(self, client):
        self.assertIsNotNone(self.submit(client))
        return self.wait_for(lambda: self.poll(client))

    def assert_reaped(self, pid: int) -> None:
        self.assertNotIn(pid, {child.pid for child in mp.active_children()})

    def test_spawned_worker_returns_stamped_text(self):
        client = self.make_client()
        ticket = self.submit(client)
        self.assertIsNotNone(ticket)
        reply = self.wait_for(lambda: self.poll(client))
        self.assertEqual((reply.ticket_id, reply.episode_epoch, reply.scene_epoch, reply.source_frame), (ticket, 7, 12, 100))
        self.assertTrue(reply.ok)
        self.assertEqual(reply.raw_text, "compiled")
        self.assertIsNone(reply.error)
        self.assertGreater(reply.latency_ms, 0)
        self.assertNotEqual(reply.worker_pid, os.getpid())
        self.assertIn(reply.worker_pid, {child.pid for child in mp.active_children()})
        with self.assertRaises(FrozenInstanceError):
            reply.ok = False
        stats = client.stats()
        self.assertEqual((stats.submitted, stats.completed), (1, 1))
        self.assertFalse(stats.inflight)
        self.assertTrue(stats.healthy)

    def test_slow_inference_keeps_100_p0_call_pairs_below_2ms_p95(self):
        client = self.make_client()
        warm = self.warm(client)
        ticket = self.submit(client, "slow")
        self.assertIsNotNone(ticket)
        time.sleep(0.04)

        samples = []
        for _ in range(100):
            started = time.perf_counter()
            duplicate = self.submit(client)
            reply = self.poll(client)
            samples.append((time.perf_counter() - started) * 1000)
            self.assertIsNone(duplicate)
            self.assertIsNone(reply)

        pair_p95 = sorted(samples)[94]
        self.assertLess(pair_p95, 2.0)
        self.assertLess(client.stats().p0_call_p95_ms, 2.0)
        print(f"\n  P95 for 100 submit/poll pairs: {pair_p95:.3f} ms", flush=True)
        reply = self.wait_for(lambda: self.poll(client))
        self.assertEqual((reply.ticket_id, reply.worker_pid), (ticket, warm.worker_pid))
        self.assertGreaterEqual(reply.latency_ms, 240)

    def test_invalidation_cross_episode_cross_scene_and_frame_expiry(self):
        client = self.make_client()
        cases = (
            (True, {}),
            (False, {"episode_epoch": 8}),
            (False, {"scene_epoch": 13}),
            (False, {"current_frame": 221}),
            (False, {"current_frame": 102, "max_age_frames": 1}),
        )
        for index, (invalidate, poll_stamp) in enumerate(cases, 1):
            with self.subTest(invalidate=invalidate, poll_stamp=poll_stamp):
                self.assertIsNotNone(self.submit(client))
                if invalidate:
                    client.invalidate_epoch()

                def dropped():
                    self.assertIsNone(self.poll(client, **poll_stamp))
                    return client.stats().dropped_stale_epoch == index

                self.wait_for(dropped)
                self.assertFalse(client.stats().inflight)
        self.assertIsNotNone(self.submit(client))
        self.assertTrue(self.wait_for(lambda: self.poll(client, current_frame=220)).ok)
        self.assertEqual(client.stats().completed, len(cases) + 1)
        self.assertEqual(client.stats().dropped_stale_epoch, len(cases))

    def test_single_inflight_slot_applies_backpressure(self):
        client = self.make_client()
        ticket = self.submit(client)
        self.assertIsNotNone(ticket)
        for _ in range(3):
            self.assertIsNone(self.submit(client))
        self.assertEqual(client.stats().dropped_busy, 3)
        self.assertEqual(client.stats().submitted, 1)
        self.assertTrue(client.stats().inflight)
        self.assertEqual(self.wait_for(lambda: self.poll(client)).ticket_id, ticket)
        self.assertGreater(self.submit(client), ticket)

    def test_backend_exception_returns_error_without_restarting(self):
        client = self.make_client()
        self.assertIsNotNone(self.submit(client, "error"))
        reply = self.wait_for(lambda: self.poll(client))
        self.assertFalse(reply.ok)
        self.assertIsNone(reply.raw_text)
        self.assertIn("mock inference failed", reply.error)
        self.assertEqual(self.warm(client).worker_pid, reply.worker_pid)
        self.assertEqual(client.stats().worker_crashes, 0)

    def test_hard_crash_restarts_once_then_degrades(self):
        client = self.make_client()
        original = self.warm(client)
        self.assertIsNotNone(self.submit(client, "crash"))

        def restarted():
            self.assertIsNone(self.poll(client))
            stats = client.stats()
            return stats.worker_crashes == 1 and stats.restarts == 1 and stats.healthy

        self.wait_for(restarted)
        replacement = self.warm(client)
        self.assertNotEqual(original.worker_pid, replacement.worker_pid)
        self.assert_reaped(original.worker_pid)
        self.assertIsNotNone(self.submit(client, "crash"))

        def degraded():
            self.assertIsNone(self.poll(client))
            return client.stats().worker_crashes == 2

        self.wait_for(degraded)
        self.assertIsNone(self.submit(client))
        self.assertEqual(client.stats().restarts, 1)
        self.assertFalse(client.stats().inflight)
        self.assertFalse(client.stats().healthy)
        self.assertEqual(client.stats().timed_out, 0)
        client.close()
        self.assert_reaped(replacement.worker_pid)

    def test_poll_times_out_hung_backend_without_waiting_for_cleanup(self):
        client = self.make_client(request_timeout_s=0.4)
        self.wait_for(lambda: client.stats().healthy)
        original = self.warm(client)
        self.assertIsNotNone(self.submit(client, "hang"))

        def expired():
            started = time.perf_counter()
            self.assertIsNone(self.poll(client))
            duration_ms = (time.perf_counter() - started) * 1000
            return (duration_ms,) if client.stats().timed_out else None

        (timeout_poll_ms,) = self.wait_for(expired)
        self.assertLess(timeout_poll_ms, 2.0)
        self.wait_for(lambda: client.stats().healthy and client.stats().restarts == 1)
        self.assert_reaped(original.worker_pid)
        self.assertNotEqual(self.warm(client).worker_pid, original.worker_pid)
        self.assertEqual(client.stats().timed_out, 1)
        self.assertEqual(client.stats().worker_crashes, 0)

    def test_close_reaps_idle_and_hung_workers(self):
        for hanging in (False, True):
            with self.subTest(hanging=hanging):
                client = self.make_client()
                pid = self.warm(client).worker_pid
                if hanging:
                    self.assertIsNotNone(self.submit(client, "hang"))
                    time.sleep(0.04)
                client.close(timeout=0.03 if hanging else 3.0)
                client.close()
                self.assert_reaped(pid)
                self.assertFalse(client._supervisor.is_alive())
                self.assertFalse(client.stats().healthy)
                self.assertFalse(client.stats().inflight)
                self.assertIsNone(self.submit(client))
                self.assertIsNone(self.poll(client))

    def test_immediate_close_reaps_worker_during_spawn_bootstrap(self):
        client = self.make_client()
        worker = client._worker
        self.assertIsNotNone(worker)
        pid = worker.process.pid
        client.close(timeout=0)
        self.assert_reaped(pid)
        self.assertFalse(worker.receiver.is_alive())
        self.assertTrue(worker.process._closed)
