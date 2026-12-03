"""Official Kaggle GGA submission thin entrypoint exporting `Agent`.

Loaded by `data/kaggle_evaluation/gga/gga_inference_server.py` (requires `class Agent`
with `step(obs, tools) -> Action`). All implementation lives in `src/chimera_agent.py`.
"""
from __future__ import annotations

import atexit
import math
import os
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent
if not (_ROOT / "src" / "chimera_agent.py").is_file():
    _ROOT = _ROOT.parent
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.chimera_agent import ChimeraAgent
from src.game_compiler.consultation_budget import ConsultationBudget
from src.game_compiler.gemma_profile import (
    GEMMA_PROFILE_ID as GEMMA_C0_PROFILE, verify_frozen_gemma_config, verify_loaded_gemma,
)


class Agent(ChimeraAgent):
    """Official entrypoint with an explicit local-only opt-in for VLM play."""

    def __init__(self) -> None:
        requested = os.environ.get("CHIMERA_MODE", "rule").strip().casefold()
        mounted = os.environ.get("GGC_VLM_DIR", "").strip()
        budget = ConsultationBudget.from_environment(os.environ)
        mode, backend, reason = self._runtime(requested, mounted)
        self.submission_status = {
            "requested_mode": requested if requested in {"rule", "shadow", "compiler"} else "invalid",
            "effective_mode": mode,
            "fallback_reason": reason,
            "compiler_backend": "vlm" if backend is not None else "heuristic" if mode == "shadow" else None,
            "effective_budget": budget.to_dict(),
            "consultation_budget_sha256": budget.sha256,
            "runtime_profile": dict(getattr(backend, "runtime_profile", {})),
        }
        super().__init__(enable_ocr=True, sync_ocr_on_menu=False, mode=mode, compiler_backend=backend,
                         **budget.controller_kwargs())
        self._closed = False
        self._step_fault: tuple[int, float] | None = None
        self._step_faults = 0
        self._last_step_fault: str | None = None
        atexit.register(self.close)

    @staticmethod
    def _frame_clock(obs: Any) -> tuple[int, float] | None:
        frame, elapsed = getattr(obs, "frame", None), getattr(obs, "elapsed_s", None)
        if type(frame) is int and frame >= 0 and type(elapsed) in (int, float) and math.isfinite(elapsed):
            return frame, float(elapsed)
        return None

    @staticmethod
    def _safe_stop(obs: Any, reason: str):
        from gga.protocol import Action

        held = getattr(obs, "held", None)
        if getattr(obs, "program", None) or (isinstance(held, dict) and (held.get("keys") or held.get("buttons"))):
            return Action("wait", {"duration_ms": 50, "release_inputs": True}, {"reason": reason})
        return Action("skip", {}, {"reason": reason})

    def _eval_fail_fast(self) -> bool:
        """Local/Colab opt-in. Unset or \"0\" keeps Kaggle's safe-stop path."""
        forced = getattr(self, "_eval_fail_fast_forced", None)
        if forced is True or forced is False:
            return forced
        return os.environ.get("GGC_EVAL_FAIL_FAST", "0").strip() == "1"

    def step(self, obs: Any, tools: list[Any]):
        if self._closed:
            return self._safe_stop(obs, "agent_closed")
        if self._eval_fail_fast() and self._step_faults > 0:
            raise RuntimeError(
                f"GGC_EVAL_FAIL_FAST: step_faults={self._step_faults} ({self._last_step_fault})"
            )
        try:
            if self._step_fault is not None:
                clock = self._frame_clock(obs)
                prior_frame, prior_elapsed = self._step_fault
                if clock is None or not (
                    clock[0] < prior_frame or clock[1] < prior_elapsed - 1e-6
                    or (clock == (0, 0.0) and not getattr(obs, "last_action", None))
                ):
                    return self._safe_stop(obs, "failed_episode_observe_only")
                self._reset_episode()
                self._step_fault = None
            return super().step(obs, tools)
        except Exception as exc:
            # A partially updated ledger or macro cannot authorize further input.
            self._step_fault = self._frame_clock(obs) or (0, 0.0)
            self._step_faults += 1
            self._last_step_fault = type(exc).__name__[:64]
            if self._eval_fail_fast():
                raise
            return self._safe_stop(obs, "step_exception")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            atexit.unregister(self.close)
            super().close()

    @staticmethod
    def _runtime(requested: str, mounted: str):
        if requested == "rule":
            return "rule", None, None
        if requested not in {"shadow", "compiler"}:
            return "rule", None, "invalid_mode"
        profile = os.environ.get("GGC_VLM_PROFILE", "").strip()
        if os.environ.get("GGC_VLM_ENGINE", "").strip().casefold() == "vllm":
            endpoint = os.environ.get("GGC_VLM_ENDPOINT", "").strip()
            if not endpoint and not os.environ.get("GGC_BACKEND_ROUTE_SPEC", "").strip():
                return ("shadow" if requested == "shadow" else "rule"), None, "vlm_endpoint_missing"
            from src.game_compiler.vllm_backend import BackendRouteSpec

            try:
                spec = BackendRouteSpec.from_environment(os.environ)
            except (ValueError, TypeError):
                return ("shadow" if requested == "shadow" else "rule"), None, "vlm_endpoint_invalid"
            try:
                backend = spec.build(require_ready=True)
            except Exception:
                return ("shadow" if requested == "shadow" else "rule"), None, "vlm_endpoint_unavailable"
            return requested, backend, None
        if profile and profile != GEMMA_C0_PROFILE:
            return "rule", None, "vlm_profile_requires_local_server"
        if requested == "shadow" and not mounted:
            return "shadow", None, None
        if not mounted:
            return "rule", None, "vlm_mount_missing"
        mount = Path(mounted)
        if not mount.is_absolute() or "://" in mounted or mounted.startswith(("\\\\", "//")):
            return "rule", None, "vlm_mount_not_local"
        try:
            if not mount.is_dir():
                return "rule", None, "vlm_mount_missing"
            if not (mount / "config.json").is_file():
                return "rule", None, "vlm_mount_incomplete"
        except (OSError, ValueError):
            return "rule", None, "vlm_mount_unreadable"

        try:
            import torch

            from src.game_compiler.compiler import VLMCompilerBackend, require_kaggle_blackwell
        except Exception:
            return "rule", None, "vlm_dependencies_unavailable"
        try:
            require_kaggle_blackwell(torch)
        except Exception:
            return "rule", None, "hardware_unsupported"
        try:
            options: dict[str, Any] = {}
            if profile == GEMMA_C0_PROFILE:
                identity = verify_frozen_gemma_config(mount)
                if (os.environ.get("GGC_VLM_QUANTIZATION", "").strip().casefold() != "bf16"
                        or os.environ.get("GGC_VLM_SUBPROCESS", "0") != "0"):
                    raise ValueError("Frozen Gemma C0 requires native BF16 Gemma4 without subprocess replacement")
                options.update(model_family="gemma4", quantization="bf16")
            if quantization := os.environ.get("GGC_VLM_QUANTIZATION"):
                options["quantization"] = quantization.strip().casefold()
            if visual_tokens := os.environ.get("GGC_MAX_VISUAL_TOKENS"):
                options["max_visual_tokens"] = int(visual_tokens)
            backend = VLMCompilerBackend(mount, **options)
            if profile == GEMMA_C0_PROFILE:
                if getattr(backend, "_model_family", None) != "gemma4" or getattr(backend, "_model", None) is None:
                    raise ValueError("Frozen Gemma did not load the expected model family")
                verify_loaded_gemma(backend._model)
                backend.runtime_profile = identity
            return requested, backend, None
        except Exception:
            return "rule", None, "vlm_load_failed"

    def telemetry_summary(self) -> dict:
        return {**super().telemetry_summary(), "submission": {
            **self.submission_status,
            "step_faults": self._step_faults,
            "last_step_fault": self._last_step_fault,
            "ocr_warmup_ok": self.ocr.warmup_ok,
            "ocr_warmup_error": self.ocr.warmup_error,
        }}
