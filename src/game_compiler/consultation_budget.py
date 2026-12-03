"""Explicit, shared consultation limits for production and paired experiments.

The worker owns charging; this module only validates the single configuration
used by its router. No model-specific caller receives a separate allowance.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Mapping


@dataclass(frozen=True)
class ConsultationBudget:
    max_consults: int = 16
    max_inference_s: float = 6.0
    emergency_reserve: float = .25
    accounting_mode: str = "backend_reported"

    def __post_init__(self) -> None:
        if type(self.max_consults) is not int or self.max_consults < 0:
            raise ValueError("max_consults must be a nonnegative integer")
        if (type(self.max_inference_s) not in (int, float)
                or not math.isfinite(self.max_inference_s) or self.max_inference_s < 0):
            raise ValueError("max_inference_s must be finite and nonnegative")
        if (type(self.emergency_reserve) not in (int, float)
                or not math.isfinite(self.emergency_reserve) or not 0 <= self.emergency_reserve < 1):
            raise ValueError("emergency_reserve must be in [0, 1)")
        if self.accounting_mode not in {"backend_reported", "request_wall"}:
            raise ValueError("Unknown consultation accounting mode")
        object.__setattr__(self, "max_inference_s", float(self.max_inference_s))
        object.__setattr__(self, "emergency_reserve", float(self.emergency_reserve))

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> "ConsultationBudget":
        names = {
            "GGC_MAX_CONSULTS_PER_EPISODE": ("max_consults", int),
            "GGC_MAX_INFERENCE_SECONDS_PER_EPISODE": ("max_inference_s", float),
            "GGC_CONSULT_EMERGENCY_RESERVE": ("emergency_reserve", float),
            "GGC_INFERENCE_ACCOUNTING": ("accounting_mode", str),
        }
        values = {}
        for name, (field, parse) in names.items():
            if name in environ:
                value = environ[name].strip()
                if not value:
                    raise ValueError(f"Empty consultation setting: {name}")
                try:
                    values[field] = parse(value)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Invalid consultation setting: {name}") from exc
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True,
                                         separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def controller_kwargs(self) -> dict:
        return {
            "max_consults_per_episode": self.max_consults,
            "max_gpu_seconds_per_episode": self.max_inference_s,
            "consult_emergency_reserve": self.emergency_reserve,
            "inference_accounting_mode": self.accounting_mode,
        }
