"""Official Kaggle GGA submission thin entrypoint exporting `Agent`.

Loaded by `data/kaggle_evaluation/gga/gga_inference_server.py` (requires `class Agent`
with `step(obs, tools) -> Action`). All implementation lives in `src/chimera_agent.py`.
"""
from __future__ import annotations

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
    """Competition Agent wrapper using default offline async OCR + rule/GGC runtime."""

    def __init__(self) -> None:
        super().__init__(enable_ocr=True, sync_ocr_on_menu=False, mode="rule")
