"""Budget competition games and publish degradation directives to the caller."""

from __future__ import annotations

import gc
import math
import os
import sys
import time
from bisect import bisect_left, insort
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from functools import lru_cache
from typing import Any


_RSS_CHECK_INTERVAL = 128
_MIB = 1024 * 1024


class DegradeTier(IntEnum):
    FULL = 0
    FAST_NO_FLOW = 1
    RULE_SHIELD_ONLY = 2
    EMERGENCY_SKIP = 3


@dataclass(frozen=True)
class RuntimeGuardConfig:
    total_games: int = 32
    frames_per_game: int = 12_000
    total_wall_budget_s: float = 30_600.0
    step_deadline_ms: float = 130.0
    p95_warn_ms: float = 75.0
    p95_critical_ms: float = 105.0
    overrun_streak_to_degrade: int = 3
    healthy_streak_to_recover: int = 30
    rolling_window: int = 128
    rss_warn_mb: float = 24_000.0
    rss_critical_mb: float = 40_000.0
    max_boundary_reports: int = 64

    def __post_init__(self) -> None:
        counts = (
            self.total_games,
            self.frames_per_game,
            self.rolling_window,
            self.overrun_streak_to_degrade,
            self.healthy_streak_to_recover,
        )
        if min(counts) < 1:
            raise ValueError("game, frame, window, and streak counts must be positive")
        if self.max_boundary_reports < 0:
            raise ValueError("max_boundary_reports must be nonnegative")
        if not math.isfinite(self.total_wall_budget_s) or self.total_wall_budget_s <= 0:
            raise ValueError("total_wall_budget_s must be finite and positive")
        if not 0 < self.p95_warn_ms < self.p95_critical_ms < math.inf:
            raise ValueError("latency thresholds must be finite, positive and increasing")
        if not 0 < self.step_deadline_ms < math.inf:
            raise ValueError("step_deadline_ms must be finite and positive")
        if not 0 < self.rss_warn_mb < self.rss_critical_mb < math.inf:
            raise ValueError("RSS thresholds must be finite, positive and increasing")


@dataclass(frozen=True)
class StepDirective:
    tier: DegradeTier
    allow_vlm_dispatch: bool
    allow_optical_flow: bool
    allow_topo_planner: bool
    allow_cpg_execution: bool
    remaining_game_budget_s: float
    remaining_total_budget_s: float
    rolling_p95_ms: float
    reason: str


@dataclass(frozen=True)
class GameBoundaryReport:
    game_index: int
    steps: int
    wall_elapsed_s: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    deadline_misses: int
    max_tier_reached: DegradeTier
    rss_mb_before_gc: float | None
    rss_mb_after_gc: float | None
    vram_mb_after_cleanup: float | None
    gc_collected_objects: int
    registered_cache_sizes: dict[str, int]
    registered_cache_sizes_before_cleanup: dict[str, int] = field(default_factory=dict)


def _percentile(sorted_samples: list[float], fraction: float) -> float:
    if not sorted_samples:
        return 0.0
    return sorted_samples[math.ceil(len(sorted_samples) * fraction) - 1]


@lru_cache(maxsize=1)
def _windows_rss_reader() -> Callable[[], float | None]:
    from ctypes import POINTER, Structure, WinDLL, byref, c_size_t, sizeof
    from ctypes.wintypes import BOOL, DWORD, HANDLE

    class ProcessMemoryCounters(Structure):
        _fields_ = [
            ("cb", DWORD),
            ("PageFaultCount", DWORD),
            ("PeakWorkingSetSize", c_size_t),
            ("WorkingSetSize", c_size_t),
            ("QuotaPeakPagedPoolUsage", c_size_t),
            ("QuotaPagedPoolUsage", c_size_t),
            ("QuotaPeakNonPagedPoolUsage", c_size_t),
            ("QuotaNonPagedPoolUsage", c_size_t),
            ("PagefileUsage", c_size_t),
            ("PeakPagefileUsage", c_size_t),
        ]

    get_current_process = WinDLL("kernel32").GetCurrentProcess
    get_current_process.argtypes = []
    get_current_process.restype = HANDLE
    process = get_current_process()
    get_memory_info = WinDLL("psapi").GetProcessMemoryInfo
    get_memory_info.argtypes = [HANDLE, POINTER(ProcessMemoryCounters), DWORD]
    get_memory_info.restype = BOOL

    def read() -> float | None:
        counters = ProcessMemoryCounters()
        counters.cb = sizeof(counters)
        if get_memory_info(process, byref(counters), counters.cb):
            return counters.WorkingSetSize / _MIB
        return None

    return read


def _process_rss_mb() -> float | None:
    if sys.platform.startswith("linux"):
        with open("/proc/self/statm", encoding="ascii") as statm:
            resident_pages = int(statm.readline().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE") / _MIB
    if sys.platform == "win32":
        return _windows_rss_reader()()
    return None


def _initialized_cuda() -> Any:
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    if cuda is not None and cuda.is_initialized():
        return cuda
    return None


def _cuda_reserved_mb() -> float | None:
    cuda = _initialized_cuda()
    if cuda is None:
        return None
    return cuda.memory_reserved() / _MIB


def _read_memory(provider: Callable[[], float | None]) -> float | None:
    try:
        value = provider()
        if value is not None and math.isfinite(value) and value >= 0:
            return float(value)
    except Exception:
        pass
    return None


class RuntimeGuard:
    """Track one sequential run, including time spent between games.

    Call ``on_new_game`` at each boundary and pair each ``begin_step`` with
    ``end_step``, including skipped steps. In FAST_NO_FLOW the caller can use
    the tier to reduce VLM polling frequency while keeping dispatch available.
    """

    def __init__(
        self,
        config: RuntimeGuardConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        rss_provider: Callable[[], float | None] | None = None,
        vram_provider: Callable[[], float | None] | None = None,
        cuda_cleanup: bool = True,
    ) -> None:
        self.config = RuntimeGuardConfig() if config is None else config
        self._clock = clock
        self._rss_provider = _process_rss_mb if rss_provider is None else rss_provider
        self._vram_provider = _cuda_reserved_mb if vram_provider is None else vram_provider
        self._cuda_cleanup = cuda_cleanup
        self._started_at = clock()
        self._total_end = self._started_at + self.config.total_wall_budget_s
        self._total_warn_at = self._started_at + self.config.total_wall_budget_s * 0.95
        self._total_critical_at = self._started_at + self.config.total_wall_budget_s * 0.992
        self._completed_games = 0
        self._total_steps = 0
        self._total_deadline_misses = 0
        self._last_rss_mb: float | None = None
        self._cache_probes: dict[str, Callable[[], int]] = {}
        self._boundary_reports: deque[GameBoundaryReport] = deque(maxlen=self.config.max_boundary_reports)
        self._rolling: deque[float] = deque(maxlen=self.config.rolling_window)
        self._rolling_sorted: list[float] = []
        self._game_latencies: deque[float] = deque(maxlen=self.config.frames_per_game)
        self._reset_game()

    def _reset_game(self) -> None:
        self._game_id: str | None = None
        self._game_started_at: float | None = None
        self._game_budget_s = 0.0
        self._step_started_at: float | None = None
        self._steps = 0
        self._deadline_misses = 0
        self._next_rss_check = 0
        self._tier = DegradeTier.FULL
        self._max_tier = DegradeTier.FULL
        self._reason = "healthy"
        self._pressure_tier = DegradeTier.FULL
        self._rolling_p95_ms = 0.0
        self._overrun_streak = 0
        self._healthy_streak = 0
        self._elevated_samples = 0

    def register_cache_probe(self, name: str, size_fn: Callable[[], int]) -> None:
        """Register a size-only callback sampled before and after boundary cleanup."""
        self._cache_probes[name] = size_fn

    def _cache_sizes(self) -> dict[str, int]:
        sizes: dict[str, int] = {}
        for name, size_fn in self._cache_probes.copy().items():
            try:
                size = int(size_fn())
                if size >= 0:
                    sizes[name] = size
            except Exception:
                continue
        return sizes

    def _sample_rss(self) -> float | None:
        rss = _read_memory(self._rss_provider)
        if rss is not None:
            self._last_rss_mb = rss
        return rss

    def _start_game(self, now: float, game_id: str | None = None) -> None:
        self._game_id = game_id
        self._game_started_at = now
        remaining_games = max(1, self.config.total_games - self._completed_games)
        self._game_budget_s = max(0.0, self._total_end - now) / remaining_games

    def on_new_game(self, game_id: str | None = None) -> GameBoundaryReport | None:
        now = self._clock()
        if self._game_started_at is None:
            self._start_game(now, game_id)
            return None

        cache_sizes_before = self._cache_sizes()
        rss_before = self._sample_rss()
        latencies = sorted(self._game_latencies)
        p50 = _percentile(latencies, 0.50)
        p95 = _percentile(latencies, 0.95)
        p99 = _percentile(latencies, 0.99)
        del latencies
        self._game_latencies.clear()
        self._rolling.clear()
        self._rolling_sorted.clear()
        collected = gc.collect()
        if self._cuda_cleanup:
            try:
                cuda = _initialized_cuda()
                if cuda is not None:
                    cuda.empty_cache()
            except Exception:
                pass
        rss_after = self._sample_rss()
        vram_after = _read_memory(self._vram_provider)
        self._completed_games += 1
        report = GameBoundaryReport(
            game_index=self._completed_games,
            steps=self._steps,
            wall_elapsed_s=now - self._game_started_at,
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
            deadline_misses=self._deadline_misses,
            max_tier_reached=self._max_tier,
            rss_mb_before_gc=rss_before,
            rss_mb_after_gc=rss_after,
            vram_mb_after_cleanup=vram_after,
            gc_collected_objects=collected,
            registered_cache_sizes=self._cache_sizes(),
            registered_cache_sizes_before_cleanup=cache_sizes_before,
        )
        self._boundary_reports.append(report)
        self._reset_game()
        self._start_game(self._clock(), game_id)
        return report

    def _pressure(
        self, now: float, frame: int, remaining_game: float, step_elapsed_s: float
    ) -> tuple[DegradeTier, str]:
        config = self.config
        if now >= self._total_critical_at:
            return DegradeTier.EMERGENCY_SKIP, "total_wall_budget_critical"
        if step_elapsed_s * 1000 >= config.step_deadline_ms:
            return DegradeTier.EMERGENCY_SKIP, "step_deadline_exhausted"
        if now >= self._total_warn_at:
            return DegradeTier.RULE_SHIELD_ONLY, "total_wall_budget_warning"
        if remaining_game <= 0.0:
            return DegradeTier.EMERGENCY_SKIP, "game_wall_budget_exhausted"

        rss = self._last_rss_mb
        if rss is not None and rss >= config.rss_critical_mb:
            return DegradeTier.RULE_SHIELD_ONLY, "rss_critical"

        remaining_frames = max(1, config.frames_per_game - max(frame, self._steps))
        planned_remaining = self._game_budget_s * (remaining_frames / config.frames_per_game)
        if remaining_game <= planned_remaining * 0.50:
            return DegradeTier.RULE_SHIELD_ONLY, "game_wall_budget_critical"
        if remaining_game <= planned_remaining * 0.75:
            return DegradeTier.FAST_NO_FLOW, "game_wall_budget_warning"
        if rss is not None and rss >= config.rss_warn_mb:
            return DegradeTier.FAST_NO_FLOW, "rss_warning"
        return DegradeTier.FULL, "healthy"

    def begin_step(self, frame: int) -> StepDirective:
        started = now = self._clock()
        if self._game_started_at is None:
            self._start_game(now)
        self._step_started_at = started
        if self._steps >= self._next_rss_check:
            self._sample_rss()
            self._next_rss_check = self._steps + _RSS_CHECK_INTERVAL
            now = self._clock()

        remaining_total = max(0.0, self._total_end - now)
        remaining_game = max(0.0, self._game_budget_s - (now - self._game_started_at))
        pressure_tier, reason = self._pressure(now, frame, remaining_game, now - started)
        self._pressure_tier = pressure_tier
        tier = self._tier
        config = self.config
        if pressure_tier > tier:
            tier = pressure_tier
        elif tier < DegradeTier.RULE_SHIELD_ONLY:
            p95_threshold = config.p95_warn_ms if tier == DegradeTier.FULL else config.p95_critical_ms
            if self._overrun_streak >= config.overrun_streak_to_degrade:
                tier = DegradeTier(tier + 1)
                reason = "latency_overrun_streak"
            elif (
                self._elevated_samples >= config.overrun_streak_to_degrade
                and self._rolling[-1] > p95_threshold
                and self._rolling_p95_ms > p95_threshold
            ):
                tier = DegradeTier(tier + 1)
                reason = "rolling_latency_p95"

        if (
            tier == self._tier
            and tier > DegradeTier.FULL
            and pressure_tier == DegradeTier.FULL
            and self._healthy_streak >= config.healthy_streak_to_recover
        ):
            tier = DegradeTier(tier - 1)
            reason = "healthy_streak_recovery"
        if tier != self._tier:
            self._tier = tier
            self._max_tier = max(self._max_tier, tier)
            self._healthy_streak = 0
            self._overrun_streak = 0
            self._elevated_samples = 0
            self._reason = reason
        elif pressure_tier == tier and pressure_tier > DegradeTier.FULL:
            self._reason = reason

        advanced_features = tier < DegradeTier.RULE_SHIELD_ONLY
        return StepDirective(
            tier=tier,
            allow_vlm_dispatch=advanced_features,
            allow_optical_flow=tier == DegradeTier.FULL,
            allow_topo_planner=advanced_features,
            allow_cpg_execution=advanced_features,
            remaining_game_budget_s=remaining_game,
            remaining_total_budget_s=remaining_total,
            rolling_p95_ms=self._rolling_p95_ms,
            reason=self._reason,
        )

    def end_step(self, elapsed_ms: float | None = None) -> float:
        started = self._step_started_at
        if started is None:
            raise RuntimeError("end_step requires a preceding begin_step")
        if elapsed_ms is None:
            elapsed_ms = (self._clock() - started) * 1000
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
            raise ValueError("elapsed_ms must be finite and nonnegative")
        self._step_started_at = None

        config = self.config
        self._steps += 1
        self._total_steps += 1
        missed_deadline = elapsed_ms > config.step_deadline_ms
        if missed_deadline:
            self._deadline_misses += 1
            self._total_deadline_misses += 1
        if missed_deadline or elapsed_ms > config.p95_critical_ms:
            self._overrun_streak += 1
        else:
            self._overrun_streak = 0
        if elapsed_ms < config.p95_warn_ms and self._pressure_tier == DegradeTier.FULL:
            self._healthy_streak += 1
        else:
            self._healthy_streak = 0
        p95_threshold = config.p95_warn_ms if self._tier == DegradeTier.FULL else config.p95_critical_ms
        if elapsed_ms > p95_threshold:
            self._elevated_samples += 1

        rolling = self._rolling
        sorted_rolling = self._rolling_sorted
        if len(rolling) == config.rolling_window:
            del sorted_rolling[bisect_left(sorted_rolling, rolling[0])]
        rolling.append(elapsed_ms)
        insort(sorted_rolling, elapsed_ms)
        self._rolling_p95_ms = _percentile(sorted_rolling, 0.95)
        self._game_latencies.append(elapsed_ms)
        return elapsed_ms

    def detect_memory_leaks(self, *, growth_threshold: int = 100) -> list[str]:
        """Flag sustained growth in post-cleanup cache sizes over consecutive games."""
        flagged: set[str] = set()
        runs: dict[str, tuple[int, int, int]] = {}
        for report in self._boundary_reports:
            next_runs: dict[str, tuple[int, int, int]] = {}
            for name, size in report.registered_cache_sizes.items():
                first, previous, length = runs.get(name, (size, size, 0))
                if size > previous:
                    length += 1
                    if length >= 3 and size - first >= growth_threshold:
                        flagged.add(name)
                else:
                    first, length = size, 1
                next_runs[name] = (first, size, length)
            runs = next_runs
        return sorted(flagged)

    def summary(self) -> dict[str, Any]:
        now = self._clock()
        remaining_game = 0.0
        if self._game_started_at is not None:
            remaining_game = max(0.0, self._game_budget_s - (now - self._game_started_at))
        reports = []
        for report in self._boundary_reports:
            snapshot = asdict(report)
            snapshot["max_tier_reached"] = report.max_tier_reached.name
            reports.append(snapshot)
        return {
            "total_games": self.config.total_games,
            "completed_games": self._completed_games,
            "total_steps": self._total_steps,
            "total_deadline_misses": self._total_deadline_misses,
            "total_wall_budget_s": self.config.total_wall_budget_s,
            "wall_elapsed_s": now - self._started_at,
            "remaining_total_budget_s": max(0.0, self._total_end - now),
            "current_game_index": self._completed_games + 1 if self._game_started_at is not None else None,
            "current_game_id": self._game_id,
            "current_game_steps": self._steps,
            "remaining_game_budget_s": remaining_game,
            "tier": self._tier.name,
            "reason": self._reason,
            "rolling_p95_ms": self._rolling_p95_ms,
            "rss_mb": self._last_rss_mb,
            "detected_memory_leaks": self.detect_memory_leaks(),
            "boundary_reports": reports,
        }
