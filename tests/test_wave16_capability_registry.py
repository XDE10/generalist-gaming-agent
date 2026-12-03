"""Wave 16: generic mechanism capability registry (R14 PR-4)."""
from __future__ import annotations

import dataclasses
import inspect
import re
import unittest
from types import MappingProxyType

from game_compiler import capability_registry as cr
from game_compiler.contracts import TriState

EXPECTED = {
    "cardinal_move", "pointer_aim_fire", "hold_release_charge",
    "pointer_transaction", "grid_step", "ui_escape",
}

VALID_PARAMS = {
    "cardinal_move": {"direction": "left", "duration_frames": 2},
    "pointer_aim_fire": {"x": 10, "y": 20, "button": "left", "primitive": "click"},
    "hold_release_charge": {"hold_frames": 60, "release_frames": 1, "tool": "sequence"},
    "pointer_transaction": {"x": 1, "y": 2, "end_x": 30, "end_y": 40, "duration_ms": 200, "tool": "drag"},
    "grid_step": {"direction": "up", "count": 1},
    "ui_escape": {"method": "scroll", "wheel": -3, "primitive": "scroll"},
}


def _true_facts(spec):
    return {name: TriState.TRUE for name in spec.required_facts}


def _controls(spec):
    return {role: {"key": "k"} for role in spec.required_control_roles}


class RegistryIntegrityTest(unittest.TestCase):
    def test_contains_required_mechanisms_sorted(self):
        ids = cr.list_mechanisms()
        self.assertIsInstance(ids, tuple)
        self.assertEqual(ids, tuple(sorted(ids)))
        self.assertTrue(EXPECTED.issubset(ids))

    def test_fields_and_types(self):
        for mid in cr.list_mechanisms():
            spec = cr.get_mechanism(mid)
            self.assertEqual(spec.mechanism_id, mid)
            self.assertIsInstance(spec.required_facts, tuple)
            self.assertIsInstance(spec.verification_conditions, tuple)
            self.assertIsInstance(spec.termination_reasons, tuple)
            self.assertIsInstance(spec.effect_types, frozenset)
            self.assertIsInstance(spec.allowed_primitives, frozenset)
            self.assertIsInstance(spec.param_bounds, MappingProxyType)
            self.assertTrue(spec.effect_types and spec.verification_conditions and spec.termination_reasons)
            self.assertTrue(spec.allowed_primitives <= cr.PROTOCOL_PRIMITIVES)
            self.assertTrue(spec.version)

    def test_immutability(self):
        spec = cr.get_mechanism("cardinal_move")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.version = "x"  # type: ignore[misc]
        with self.assertRaises(TypeError):
            spec.param_bounds["new"] = None  # type: ignore[index]
        with self.assertRaises(TypeError):
            cr.MECHANISM_REGISTRY["new"] = spec  # type: ignore[index]
        bound = spec.param_bounds["direction"]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            bound.maximum = 1  # type: ignore[misc]

    def test_unknown_mechanism_raises(self):
        with self.assertRaises(KeyError):
            cr.get_mechanism("no_such_mechanism")
        ok, errors = cr.validate_mechanism_params("no_such_mechanism", {})
        self.assertFalse(ok)
        self.assertTrue(errors)


class ParamValidationTest(unittest.TestCase):
    def test_valid_params_pass(self):
        for mid, params in VALID_PARAMS.items():
            ok, errors = cr.validate_mechanism_params(mid, params)
            self.assertTrue(ok, (mid, errors))
            self.assertEqual(errors, [])

    def test_out_of_bounds_rejected(self):
        cases = [
            ("cardinal_move", {"direction": "left", "duration_frames": 0}),
            ("cardinal_move", {"direction": "diagonal", "duration_frames": 1}),
            ("pointer_aim_fire", {"x": -1, "y": 0, "button": "left"}),
            ("hold_release_charge", {"hold_frames": 10_000}),
            ("ui_escape", {"method": "scroll", "wheel": 99}),
        ]
        for mid, params in cases:
            ok, errors = cr.validate_mechanism_params(mid, params)
            self.assertFalse(ok, (mid, params))
            self.assertTrue(any("out of bounds" in e for e in errors), errors)

    def test_missing_param_rejected(self):
        ok, errors = cr.validate_mechanism_params("grid_step", {"direction": "up"})
        self.assertFalse(ok)
        self.assertIn("missing param: count", errors)

    def test_unknown_field_rejected(self):
        params = dict(VALID_PARAMS["grid_step"], teleport=True)
        ok, errors = cr.validate_mechanism_params("grid_step", params)
        self.assertFalse(ok)
        self.assertTrue(any("unknown field" in e for e in errors))

    def test_type_errors_rejected(self):
        for mid, params in [
            ("grid_step", {"direction": "up", "count": True}),
            ("grid_step", {"direction": "up", "count": 1.5}),
            ("cardinal_move", {"direction": 3, "duration_frames": 1}),
        ]:
            ok, errors = cr.validate_mechanism_params(mid, params)
            self.assertFalse(ok)
            self.assertTrue(any("type error" in e for e in errors), errors)
        ok, errors = cr.validate_mechanism_params("grid_step", ["direction"])  # type: ignore[arg-type]
        self.assertFalse(ok)

    def test_unknown_primitive_rejected(self):
        for field in ("primitive", "tool"):
            for bad in ("drag", "teleport", 7):
                params = dict(VALID_PARAMS["cardinal_move"], **{field: bad})
                ok, errors = cr.validate_mechanism_params("cardinal_move", params)
                self.assertFalse(ok)
                self.assertTrue(any("unknown primitive" in e for e in errors), errors)


class PreconditionTest(unittest.TestCase):
    def test_all_satisfied(self):
        for mid in cr.list_mechanisms():
            spec = cr.get_mechanism(mid)
            ok, errors = cr.check_preconditions(mid, _true_facts(spec), _controls(spec))
            self.assertTrue(ok, (mid, errors))
        spec = cr.get_mechanism("grid_step")
        facts = {name: True for name in spec.required_facts}
        self.assertTrue(cr.check_preconditions("grid_step", facts, _controls(spec))[0])

    def test_missing_or_non_true_fact_rejected(self):
        spec = cr.get_mechanism("pointer_aim_fire")
        ok, errors = cr.check_preconditions("pointer_aim_fire", {}, _controls(spec))
        self.assertFalse(ok)
        self.assertTrue(any("missing fact" in e for e in errors))
        for bad in (TriState.UNKNOWN, TriState.FALSE, False, "yes", 1):
            facts = dict(_true_facts(spec), target_visible=bad)
            ok, errors = cr.check_preconditions("pointer_aim_fire", facts, _controls(spec))
            self.assertFalse(ok, bad)

    def test_unverified_control_rejected(self):
        spec = cr.get_mechanism("cardinal_move")
        facts = _true_facts(spec)
        for controls in ({}, None, {"move": {}}, {"move": {"key": ""}}, {"move": {"key": "  "}},
                         {"move": {"key": 5}}, {"move": "ArrowLeft"}):
            ok, errors = cr.check_preconditions("cardinal_move", facts, controls)
            self.assertFalse(ok, controls)
            self.assertTrue(any("unverified control" in e for e in errors), errors)


class NoGameHardcodingTest(unittest.TestCase):
    GAME_NAMES = (
        "mario", "zelda", "tetris", "pacman", "pac-man", "minecraft", "sokoban", "doom",
        "celeste", "pong", "breakout", "asteroids", "frogger", "galaga", "sonic", "pokemon",
        "flappy", "2048", "chess", "sudoku", "minesweeper", "snake",
    )

    def test_source_has_no_game_ids_or_titles(self):
        source = inspect.getsource(cr)
        lowered = source.lower()
        for name in self.GAME_NAMES:
            self.assertNotIn(name, lowered, name)
        self.assertIsNone(re.search(r"\b[a-z]{2}\d{2}\b", lowered))


if __name__ == "__main__":
    unittest.main()
