"""Strict JSON output for reports carrying numeric telemetry."""
from __future__ import annotations

import json
from types import MappingProxyType
from typing import Any

import numpy as np


def _json_default(value: Any) -> Any:
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer) and value.dtype.kind in ("i", "u"):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, MappingProxyType):
        return dict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def dumps(value: Any, **options: Any) -> str:
    """Serialize numeric scalars in their JSON types and reject non-finite numbers."""
    return json.dumps(value, default=_json_default, allow_nan=False, **options)
