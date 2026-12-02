"""Official Kaggle GGA submission thin entrypoint exporting `Agent`.

Loaded by `data/kaggle_evaluation/gga/gga_inference_server.py` (requires `class Agent`
with `step(obs, tools) -> Action`). All implementation lives in `src/chimera_agent.py`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if not (_ROOT / "src" / "chimera_agent.py").is_file():
    _ROOT = _ROOT.parent
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.chimera_agent import ChimeraAgent


class Agent(ChimeraAgent):
    """Official entrypoint with an explicit local-only opt-in for VLM play."""

    def __init__(self) -> None:
        requested = os.environ.get("CHIMERA_MODE", "rule").strip().casefold()
        mounted = os.environ.get("GGC_VLM_DIR", "").strip()
        mode, backend, reason = self._runtime(requested, mounted)
        self.submission_status = {
            "requested_mode": requested if requested in {"rule", "shadow", "compiler"} else "invalid",
            "effective_mode": mode,
            "fallback_reason": reason,
            "compiler_backend": "vlm" if backend is not None else "heuristic" if mode == "shadow" else None,
        }
        super().__init__(enable_ocr=True, sync_ocr_on_menu=False, mode=mode, compiler_backend=backend)

    @staticmethod
    def _runtime(requested: str, mounted: str):
        if requested == "rule":
            return "rule", None, None
        if requested not in {"shadow", "compiler"}:
            return "rule", None, "invalid_mode"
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
            return requested, VLMCompilerBackend(mount), None
        except Exception:
            return "rule", None, "vlm_load_failed"

    def telemetry_summary(self) -> dict:
        return {**super().telemetry_summary(), "submission": dict(self.submission_status)}
