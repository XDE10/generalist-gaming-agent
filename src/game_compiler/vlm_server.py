"""Single-flight VLM inference over a spawned process.

Construct and close the client outside the real-time loop. A factory path names
a no-argument function returning a callable from a picklable payload to text.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
import traceback
from collections import deque
from dataclasses import dataclass
from importlib import import_module
from multiprocessing.context import get_spawning_popen
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue as ProcessQueue
from pathlib import Path
from queue import Empty, Full, SimpleQueue
from threading import Event, Lock, Thread
from typing import Any, Callable

__all__ = ["VLMClient", "VLMJob", "VLMReply", "VLMServerStats"]

_CHECK_INTERVAL_S = 0.01
_TERMINATE_GRACE_S = 0.2


@dataclass(slots=True)
class _ChildPipe:
    connection: Any

    def __reduce__(self):
        pipe = self.connection
        handle = get_spawning_popen().duplicate_for_child(pipe.fileno())
        return type(pipe), (handle, pipe.readable, pipe.writable)


class _SpawnQueue(ProcessQueue):
    def __getstate__(self):
        state = super().__getstate__()
        if os.name == "nt":
            # The default reducer leaves duplicates in the parent for the child
            # to claim. A child killed during bootstrap never claims them.
            return (*state[:2], _ChildPipe(state[2]), _ChildPipe(state[3]), *state[4:])
        return state


@dataclass(frozen=True, slots=True)
class VLMJob:
    ticket_id: int
    episode_epoch: int
    scene_epoch: int
    source_frame: int
    payload: dict[str, Any]
    submitted_monotonic: float


@dataclass(frozen=True, slots=True)
class VLMReply:
    ticket_id: int
    episode_epoch: int
    scene_epoch: int
    source_frame: int
    ok: bool
    raw_text: str | None
    error: str | None
    latency_ms: float
    worker_pid: int


@dataclass(frozen=True, slots=True)
class VLMServerStats:
    submitted: int
    completed: int
    dropped_busy: int
    dropped_stale_epoch: int
    timed_out: int
    worker_crashes: int
    restarts: int
    inflight: bool
    healthy: bool
    p0_call_p95_ms: float


def _offline_backend_factory() -> Callable[[dict[str, Any]], str]:
    """Load GGC_MODEL_DIR locally, using GGC_VLM_ENGINE (transformers or vllm)."""
    local_dir = os.environ.get("GGC_MODEL_DIR")
    if not local_dir or not Path(local_dir).is_dir():
        raise ValueError("GGC_MODEL_DIR must name an existing local model directory")
    model_dir = str(Path(local_dir).resolve())
    engine = os.environ.get("GGC_VLM_ENGINE", "transformers")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if engine == "transformers":
        compiler = import_module(f"{__package__}.compiler")
        contracts = import_module(f"{__package__}.contracts")
        backend = compiler.VLMCompilerBackend(
            model_dir,
            model_family=os.environ.get("GGC_MODEL_FAMILY", "auto"),
            quantization=os.environ.get("GGC_VLM_QUANTIZATION", "nf4"),
        )

        def infer(payload: dict[str, Any]) -> str:
            # Wire request fields are plain dicts; CompileRequest freezes them locally.
            request = payload["request"].copy()
            request["stamp"] = contracts.FrameStamp(**request["stamp"])
            return backend.compile(contracts.CompileRequest(**request)).raw

        return infer

    if engine == "vllm":
        os.environ["VLLM_NO_USAGE_STATS"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        vllm = import_module("vllm")
        model = vllm.LLM(model=model_dir)

        def infer(payload: dict[str, Any]) -> str:
            options = {"temperature": 0, "max_tokens": 384, **payload.get("sampling", {})}
            results = model.generate([payload["inputs"]], vllm.SamplingParams(**options), use_tqdm=False)
            return results[0].outputs[0].text

        return infer

    raise ValueError(f"Unsupported GGC_VLM_ENGINE: {engine!r}")


def _worker_main(factory_path: str, requests: ProcessQueue, replies: ProcessQueue) -> None:
    # Each pipe must have a single writer owner so a crash is visible as EOF.
    requests._writer.close()
    replies._reader.close()
    try:
        module_name, _, factory_name = factory_path.partition(":")
        try:
            infer = getattr(import_module(module_name), factory_name)()
            if not callable(infer):
                raise TypeError("VLM backend factory must return a callable")
        except Exception as exc:
            raise SystemExit(f"VLM backend startup failed: {exc}") from exc

        pid = os.getpid()
        replies.put_nowait(None)
        while (job := requests.get()) is not None:
            try:
                raw_text = infer(job.payload)
                if not isinstance(raw_text, str):
                    raise TypeError("VLM backend must return a string")
                error = None
            except Exception:
                raw_text = None
                error = traceback.format_exc()
            replies.put_nowait(VLMReply(
                job.ticket_id, job.episode_epoch, job.scene_epoch, job.source_frame,
                error is None, raw_text, error,
                (time.monotonic() - job.submitted_monotonic) * 1000, pid,
            ))
    finally:
        requests._reader.close()
        replies.close()
        replies.join_thread()
        replies._writer.close()


def _receive_replies(replies: ProcessQueue, inbox: SimpleQueue[tuple[float, VLMReply]], ready: Event) -> None:
    # Even get_nowait() can wait for the rest of a multiprocessing pipe message.
    try:
        while True:
            reply = replies.get()
            if reply is None:
                ready.set()
            else:
                inbox.put_nowait((time.monotonic(), reply))
    except (EOFError, OSError):
        return


@dataclass(slots=True)
class _Worker:
    process: BaseProcess
    requests: ProcessQueue
    replies: ProcessQueue
    inbox: SimpleQueue[tuple[float, VLMReply]]
    ready: Event
    receiver: Thread


class VLMClient:
    """Send at most one job at a time from the P0 thread.

    The caller transfers a picklable payload at submit and must leave it
    unchanged until the job retires. The timeout includes queueing and cold
    model startup. Stats mark the worker healthy after the factory is ready.
    An invalidated job keeps its slot until it retires.
    """

    def __init__(
        self,
        backend_factory_path: str = f"{__name__}:_offline_backend_factory",
        *,
        request_timeout_s: float = 12.0,
        max_restarts: int = 1,
    ) -> None:
        module_name, separator, factory_name = backend_factory_path.partition(":")
        if not separator or not module_name or not factory_name or ":" in factory_name:
            raise ValueError("backend_factory_path must be 'module:callable'")
        if not math.isfinite(request_timeout_s) or request_timeout_s <= 0:
            raise ValueError("request_timeout_s must be finite and positive")
        if type(max_restarts) is not int or max_restarts < 0:
            raise ValueError("max_restarts must be a nonnegative integer")

        self._ctx = mp.get_context("spawn")
        self._factory_path = backend_factory_path
        self._request_timeout_s = request_timeout_s
        self._max_restarts = max_restarts
        self._lock = Lock()
        # The single-flight slot bounds the local mailboxes as well as the wire queues.
        self._outbox: SimpleQueue[tuple[_Worker, VLMJob]] = SimpleQueue()
        self._inflight: VLMJob | None = None
        self._generation = 0
        self._job_generation = 0
        self._close_deadline: float | None = None
        self._submitted = self._completed = self._dropped_busy = self._dropped_stale_epoch = 0
        self._timed_out = self._worker_crashes = self._restarts = 0
        self._p0_samples: deque[float] = deque(maxlen=256)

        worker = self._start_worker()
        self._worker = worker
        self._supervisor = Thread(target=self._supervise, args=(worker,), name="VLM-supervisor", daemon=True)
        self._supervisor.start()

    def _start_worker(self) -> _Worker | None:
        requests = _SpawnQueue(maxsize=2, ctx=self._ctx)
        replies = _SpawnQueue(maxsize=2, ctx=self._ctx)
        requests._ignore_epipe = True
        process = self._ctx.Process(
            target=_worker_main, args=(self._factory_path, requests, replies), name="VLM-inference", daemon=True,
        )
        try:
            process.start()
        except (OSError, RuntimeError):
            for pipe in (requests, replies):
                pipe.close()
                pipe._reader.close()
                pipe._writer.close()
            process.close()
            with self._lock:
                self._worker_crashes += 1
            return None

        requests._reader.close()
        replies._writer.close()
        inbox: SimpleQueue[tuple[float, VLMReply]] = SimpleQueue()
        ready = Event()
        receiver = Thread(target=_receive_replies, args=(replies, inbox, ready), name="VLM-replies", daemon=True)
        receiver.start()
        return _Worker(process, requests, replies, inbox, ready, receiver)

    @staticmethod
    def _reap(worker: _Worker, deadline: float | None) -> None:
        process = worker.process
        if deadline is not None and process.is_alive():
            try:
                worker.requests.put_nowait(None)
            except Full:
                pass
            process.join(max(0.0, deadline - time.monotonic()))
        if process.is_alive():
            process.terminate()
            process.join(_TERMINATE_GRACE_S)
        if process.is_alive():
            process.kill()
        process.join()
        worker.receiver.join()
        worker.requests.close()
        worker.requests.join_thread()
        worker.requests._writer.close()
        worker.replies.close()
        worker.replies._reader.close()
        process.close()

    def _detect_crash(self) -> None:
        # Called with the state lock held. A retired process belongs to the supervisor.
        if self._worker is not None and not self._worker.process.is_alive():
            self._worker_crashes += 1
            self._worker = None
            self._inflight = None

    def _supervise(self, worker: _Worker | None) -> None:
        while True:
            if worker is not None and self._worker is worker and not worker.receiver.is_alive():
                with self._lock:
                    self._detect_crash()
            active = worker is not None and self._worker is worker
            close_deadline = self._close_deadline
            if not active or close_deadline is not None:
                # Detached generations can no longer receive submissions.
                try:
                    self._outbox.get_nowait()
                except Empty:
                    pass
                if worker is not None:
                    self._reap(worker, close_deadline)
                with self._lock:
                    if self._close_deadline is not None or self._restarts >= self._max_restarts:
                        return
                    self._restarts += 1
                worker = self._start_worker()
                with self._lock:
                    if self._close_deadline is None:
                        self._worker = worker
                continue

            try:
                target, job = self._outbox.get(timeout=_CHECK_INTERVAL_S)
            except Empty:
                continue
            if target is worker:
                # The extra queue slot is reserved for the close sentinel.
                worker.requests.put_nowait(job)

    def submit(
        self, payload: dict[str, Any], *, episode_epoch: int, scene_epoch: int, source_frame: int,
    ) -> int | None:
        """Offer one job without waiting on a worker, IPC, or the supervisor."""
        started = time.monotonic()
        try:
            if not self._lock.acquire(blocking=False):
                return None
            try:
                self._detect_crash()
                if self._worker is None:
                    return None
                if self._inflight is not None:
                    self._dropped_busy += 1
                    return None

                ticket = self._submitted + 1
                job = VLMJob(ticket, episode_epoch, scene_epoch, source_frame, payload, started)
                self._outbox.put_nowait((self._worker, job))
                self._inflight = job
                self._job_generation = self._generation
                self._submitted += 1
                return ticket
            finally:
                self._lock.release()
        finally:
            self._p0_samples.append((time.monotonic() - started) * 1000)

    def poll(
        self, *, episode_epoch: int, scene_epoch: int, max_age_frames: int = 120, current_frame: int | None = None,
    ) -> VLMReply | None:
        """Drain available replies and schedule recovery when a job exceeds its deadline."""
        started = time.monotonic()
        try:
            if not self._lock.acquire(blocking=False):
                return None
            try:
                return self._poll_locked(episode_epoch, scene_epoch, max_age_frames, current_frame)
            finally:
                self._lock.release()
        finally:
            self._p0_samples.append((time.monotonic() - started) * 1000)

    def _poll_locked(
        self, episode_epoch: int, scene_epoch: int, max_age_frames: int, current_frame: int | None,
    ) -> VLMReply | None:
        self._detect_crash()
        worker, job = self._worker, self._inflight
        if worker is None or job is None:
            return None

        deadline = job.submitted_monotonic + self._request_timeout_s
        while True:
            try:
                received, reply = worker.inbox.get_nowait()
            except Empty:
                break
            if reply.ticket_id != job.ticket_id:
                continue
            if received > deadline:
                break
            self._inflight = None
            self._completed += 1
            if (
                self._job_generation != self._generation
                or reply.episode_epoch != episode_epoch
                or reply.scene_epoch != scene_epoch
                or (current_frame is not None and not 0 <= current_frame - reply.source_frame <= max_age_frames)
            ):
                self._dropped_stale_epoch += 1
                return None
            return reply

        if time.monotonic() >= deadline:
            self._timed_out += 1
            self._inflight = None
            self._worker = None
        return None

    def invalidate_epoch(self) -> None:
        """Prevent all earlier submissions from being delivered to P0."""
        with self._lock:
            self._generation += 1

    def stats(self) -> VLMServerStats:
        """Count consumed replies, including stale ones, and sample the last 256 P0 calls."""
        samples = sorted(self._p0_samples.copy())
        p95 = samples[math.ceil(0.95 * len(samples)) - 1] if samples else 0.0
        with self._lock:
            healthy = self._worker is not None and self._worker.ready.is_set()
            return VLMServerStats(
                self._submitted, self._completed, self._dropped_busy, self._dropped_stale_epoch,
                self._timed_out, self._worker_crashes, self._restarts,
                self._inflight is not None, healthy, p95,
            )

    def close(self, timeout: float = 3.0) -> None:
        """Stop accepting work, wait for the sentinel grace period, then reap the worker."""
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("close timeout must be finite and nonnegative")
        with self._lock:
            if self._close_deadline is None:
                self._close_deadline = time.monotonic() + timeout
                self._worker = None
                self._inflight = None
        self._supervisor.join()
