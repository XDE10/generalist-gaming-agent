"""Telemetry round-trips preserve scalar types and fail closed on invalid numbers."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import numpy as np

from src.game_compiler.compiler import serialize_compact_state
from src.game_compiler.contracts import CompileRequest, FrameStamp
from src.game_forge import runner
from src.game_forge.lockstep_adapter import EpisodeResult
from src.game_forge.merge_registry import DATA, MERGED, merge_forge_into_registry
from src.telemetry_json import dumps


class StrictTelemetryJsonTests(unittest.TestCase):
    def test_legacy_forge_registry_cannot_write_into_official_data(self) -> None:
        self.assertFalse(MERGED.resolve().is_relative_to(DATA.resolve()))
        with patch.object(Path, "is_file", return_value=True), patch.object(Path, "write_text") as write:
            with self.assertRaisesRegex(ValueError, "outside the official data directory"):
                merge_forge_into_registry(out_path=DATA / "games.forge_merged.json")
            write.assert_not_called()

    def test_nested_numpy_scalars_remain_json_numbers_and_booleans(self) -> None:
        payload = {"metadata": (MappingProxyType({
            "count": np.int64(5), "rate": np.float32(0.625), "ok": np.bool_(True),
            "large": np.uint64(2**63 + 7), "none": None,
        }),)}
        normalized = json.loads(dumps(payload))["metadata"][0]
        self.assertEqual(normalized, {"count": 5, "rate": 0.625, "ok": True, "large": 2**63 + 7, "none": None})
        self.assertIs(type(normalized["count"]), int)
        self.assertIs(type(normalized["rate"]), float)
        self.assertIs(type(normalized["ok"]), bool)

    def test_nonfinite_and_unhandled_objects_do_not_become_strings(self) -> None:
        for scalar in (float("nan"), float("inf"), np.float32("nan"), np.float32("-inf"), np.float64("inf")):
            with self.subTest(scalar=repr(scalar)), self.assertRaises(ValueError):
                dumps({"trace": [{"latency": scalar}]})
        for unsupported in (np.array([1]), np.complex64(1j), np.timedelta64(1, "ns"), Path("untagged")):
            with self.subTest(unsupported=type(unsupported).__name__), self.assertRaises(TypeError):
                dumps({"trace": unsupported})

    def test_compact_state_preserves_progress_shape_and_rejects_nonfinite(self) -> None:
        fields = dict(request_id="probe", stamp=FrameStamp(1, 2, 3), brief_description="", brief_controls="",
                      viewport=(100, 100), facts={}, targets=(), allowed_skills=("observe",))
        row = {"channel": "effect_observed", "before": 0.0, "after": 1.0, "frame_window": (1, 3)}
        state = serialize_compact_state(CompileRequest(**fields, recent_progress=(row,)))
        self.assertEqual(json.loads(state)["progress"], [{**row, "frame_window": [1, 3]}])
        with self.assertRaises(ValueError):
            serialize_compact_state(CompileRequest(**fields, recent_progress=({**row, "after": float("nan")},)))

    def test_forge_report_serializes_nested_trace_and_does_not_write_nan(self) -> None:
        result = EpisodeResult("s03_keel", False, 42, "rule", [1600, 900], 12, "seed=42", {})
        result.timing_ok = True
        evidence = {"pixels": np.int64(15), "gain": np.float32(0.375), "changed": np.bool_(False)}
        result.decision_trace = [{"step_ms": np.float32(12.25), "receipt": {"wall_latency_s": 0.008},
                                  "bootstrap": {"evidence": evidence}}]
        args = ["--cases", "eight", "--modes", "rule", "--timing-only", "--frames", "12",
                "--out", str(Path.cwd() / "telemetry-test.json")]
        with (
            patch.object(runner, "_run_cases", side_effect=lambda *_: [result.to_dict()]),
            patch.object(runner, "_provenance", return_value={}),
            patch.object(Path, "write_text", autospec=True) as write,
            patch.object(Path, "replace", autospec=True) as replace,
            patch("builtins.print"),
        ):
            self.assertEqual(runner.main(args), 0)
            trace = json.loads(write.call_args.args[1])["results"][0]["decision_trace"]
            self.assertEqual(trace[0]["bootstrap"]["evidence"], {"pixels": 15, "gain": 0.375, "changed": False})
            self.assertIs(type(trace[0]["bootstrap"]["evidence"]["changed"]), bool)
            replace.assert_called_once()

            write.reset_mock()
            replace.reset_mock()
            evidence["gain"] = np.float32("nan")
            with self.assertRaises(ValueError):
                runner.main(args)
            write.assert_not_called()
            replace.assert_not_called()
