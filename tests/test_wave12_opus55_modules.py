"""Wave 12 (Opus 5.5) tests: CPG v3 prompt engineering and the bestScore meta scheduler."""
from __future__ import annotations

import csv
import json
import math
import random
import re
import unittest
from pathlib import Path

from PIL import Image

from src.game_compiler.compiler import contains_raw_coordinates
from src.game_compiler.contracts import TriState
from src.game_compiler.cpg_v3_prompt import (
    ARCHETYPES,
    CRITICAL_FACTS,
    UNREPAIRABLE_JSON,
    build_cpg_v3_messages,
    cpg_v3_few_shot_examples,
    cpg_v3_system_prompt,
    infer_model_class_hint,
    repair_cpg_v3_json,
    repair_cpg_v3_json_report,
    select_few_shot,
)
from src.game_compiler.meta_scheduler import (
    BestScoreMetaScheduler,
    DetrendedArmEvaluator,
    MetaSchedulerConfig,
    Phase,
    RestartDecision,
    ScoreMode,
    expected_best,
)
from src.game_compiler.policy_engine import MODEL_CLASSES, validate_policy_spec
from src.game_compiler.som import ALLOWED_ROLES, MarkItem, render_som, validate_cpg_eval_response

ROOT = Path(__file__).resolve().parents[1]

PUBLIC_TITLES = (
    "pac-man", "pacman", "tetris", "super mario", "mario", "zelda", "flappy bird", "asteroids",
    "breakout", "arkanoid", "space invaders", "frogger", "minecraft", "doom", "galaga", "sokoban",
    "cookie clicker", "angry birds", "candy crush", "geometry dash", "2048", "minesweeper",
    "solitaire", "subway surfers", "temple run", "agar.io", "slither.io", "celeste", "hollow knight",
    "undertale", "stardew valley", "vampire survivors", "balatro", "doodle jump", "jetpack joyride",
    "crossy road", "fruit ninja", "chrome dino", "street fighter", "sonic the hedgehog", "pokemon",
    "fortnite", "among us", "hearthstone", "slay the spire", "plants vs", "bejeweled", "lemmings",
    "missile command", "donkey kong", "bomberman", "pong", "lode runner", "dig dug", "centipede",
    "bubble bobble", "dead cells", "cuphead", "terraria", "factorio", "wordle",
)


def _catalog_titles() -> list[str]:
    """Multi-word game titles from the Forge catalog (dynamic leak list)."""
    path = ROOT / "game_factory" / "catalog.csv"
    if not path.is_file():
        return []
    titles: list[str] = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = [
            c for c in (reader.fieldnames or [])
            if c and c.strip().lower() in {"name", "title", "game", "game_name", "display_name"}
        ]
        for row in reader:
            for col in cols:
                value = (row.get(col) or "").strip().lower()
                if len(value) >= 10 and " " in value:
                    titles.append(value)
    return titles


def _valid_doc(roles: dict[str, str] | None = None, model_class: str = "grid") -> dict:
    return {
        "policy": {
            "schema_version": "ggc_policy_v2",
            "ttl_frames": 600,
            "model_class": model_class,
            "weights": {"survive": 1.2, "reward": 0.8, "progress": 0.5, "explore": 0.3},
            "rules": [
                {"id": "evade", "when": {"fact": "hazard_imminent", "op": "eq", "value": "TRUE"},
                 "action_kind": "evade_max_ttc"},
            ],
            "params": {
                "ttc_horizon_frames": 8,
                "dodge_margin_px": 16.0,
                "bfs_horizon": 8,
                "bfs_budget_us": 1500,
                "roi_min_samples": 2,
                "stall_frames": 120,
            },
        },
        "roles": dict(roles if roles is not None else {"M1": "hero", "M2": "hazard"}),
    }


def _play_short_runs(sched, finals, *, dur=20.0, start=0.0, read_dt=1.0) -> float:
    """Simulate SHORT_RUN runs: score grows linearly in-run and resets to baseline after each death."""
    t = start
    for final in finals:
        rate = final / dur
        steps = int(round(dur / read_dt))
        for k in range(1, steps + 1):
            sched.observe_score(t + k * read_dt, rate * k * read_dt)
            sched.tick(t + k * read_dt)
        t += dur
        sched.on_run_end(t, final)
    return t


class CPGV3PromptTests(unittest.TestCase):
    def test_few_shot_library_covers_all_six_prototypes_and_validates(self) -> None:
        exs = cpg_v3_few_shot_examples()
        self.assertEqual(len(exs), 6)
        self.assertEqual(tuple(ex.model_class for ex in exs), ARCHETYPES)
        self.assertEqual({ex.model_class for ex in exs}, set(MODEL_CLASSES))
        for ex in exs:
            res = validate_cpg_eval_response(ex.output_text, ex.mark_ids)
            self.assertTrue(res["schema_valid"], (ex.model_class, res["errors"]))
            self.assertEqual(res["illegal_bindings"], 0)
            self.assertEqual(res["parsed_policy"].model_class, ex.model_class)
            self.assertEqual(set(res["parsed_roles"]), set(ex.mark_ids))
            self.assertTrue(ex.input_text.startswith("EXAMPLE "))

        hints = {
            "constant_velocity": {"model_class_hint": "constant_velocity"},
            "kinematic": {"on_ground": False},
            "grid": {"lane_aligned": TriState.TRUE},
            "incremental": {"bought": "FALSE"},
            "turn_based": {"animation_active": "TRUE"},
            "ui_stack": {"modal_open": True},
        }
        covered: set[str] = set()
        for expected, world in hints.items():
            self.assertEqual(infer_model_class_hint(world), expected)
            shots = select_few_shot(world, 3)
            self.assertEqual(len(shots), 3)
            self.assertEqual(shots[0].model_class, expected)
            self.assertEqual(len({s.model_class for s in shots}), 3)
            covered.update(s.model_class for s in shots)
        self.assertEqual(covered, set(MODEL_CLASSES))
        self.assertIsNone(infer_model_class_hint({}))
        self.assertEqual([s.model_class for s in select_few_shot({}, 3)], ["constant_velocity", "grid", "ui_stack"])

    def test_prompt_and_exemplars_have_zero_leakage(self) -> None:
        exs = cpg_v3_few_shot_examples()
        texts = [cpg_v3_system_prompt()]
        for ex in exs:
            texts.extend((ex.input_text, ex.output_text, ex.scene))
        haystack = "\n".join(texts).lower()
        for title in PUBLIC_TITLES:
            pattern = r"(?<![a-z0-9])" + re.escape(title) + r"(?![a-z0-9])"
            self.assertIsNone(re.search(pattern, haystack), f"public title leaked: {title}")
        for title in _catalog_titles():
            self.assertNotIn(title, haystack, f"forge catalog title leaked: {title}")
        pixel_pair = re.compile(r"[\[(]\s*-?\d+\s*,\s*-?\d+\s*[\])]")
        for ex in exs:
            payload = json.loads(ex.input_text[len("EXAMPLE "):])
            self.assertFalse(contains_raw_coordinates(payload), ex.model_class)
            self.assertIsNone(pixel_pair.search(ex.input_text), ex.model_class)
            self.assertIsNone(pixel_pair.search(ex.output_text), ex.model_class)
            for banned in ("badge_px", "bbox", "box_norm", "pixel"):
                self.assertNotIn(banned, ex.input_text)
            for mid, mark in payload["marks"].items():
                self.assertRegex(mid, r"^M\d+$")
                self.assertTrue(0.0 <= mark["c"] <= 1.0)
                for comp in mark.get("v", []):
                    self.assertLessEqual(abs(comp), 1.0)
            self.assertTrue(validate_cpg_eval_response(ex.output_text, ex.mark_ids)["no_coord_violation"])

    def test_system_prompt_is_static_and_pins_contract(self) -> None:
        sp = cpg_v3_system_prompt()
        self.assertEqual(sp, cpg_v3_system_prompt())
        self.assertIn("ggc_policy_v2", sp)
        for name in MODEL_CLASSES:
            self.assertIn(name, sp)
        for role in ALLOWED_ROLES:
            self.assertIn(role, sp)
        for fact in CRITICAL_FACTS:
            self.assertIn(fact, sp)
        self.assertIsNone(re.search(r"\bM\d+\b", sp), "system prompt must stay request-independent")

    def test_default_build_has_three_shots_and_paired_arms(self) -> None:
        img = Image.new("RGB", (320, 240), (10, 10, 10))
        _, mmap = render_som(img, [
            MarkItem("M1", 0.3, 0.4, 0.08, 0.08, kind_hint="hero"),
            MarkItem("M2", 0.7, 0.6, 0.08, 0.08, vx=-0.2, kind_hint="entity"),
        ])
        world = {"hazard_imminent": TriState.FALSE, "gameplay_confirmed": True, "modal_open": False}
        som = build_cpg_v3_messages(world, mmap, use_som=True)
        raw = build_cpg_v3_messages(world, mmap, use_som=False)
        self.assertEqual([m["role"] for m in som], ["system"] + ["user", "assistant"] * 3 + ["user"])
        self.assertEqual(som[:-1], raw[:-1], "static prefix must be identical across arms")
        self.assertEqual(som[-1]["content"][0], {"type": "image"})
        som_text = som[-1]["content"][1]["text"]
        p_som, p_raw = json.loads(som_text), json.loads(raw[-1]["content"][1]["text"])
        self.assertEqual((p_som["arm"], p_raw["arm"]), ("som", "no_som"))
        self.assertNotIn("box_norm", p_som["marks"]["M1"])
        self.assertIn("box_norm", p_raw["marks"]["M1"])
        self.assertNotIn("badge_px", som_text)
        self.assertEqual(p_som["world"]["hazard_imminent"], "FALSE")
        self.assertEqual(p_som["world"]["gameplay_confirmed"], "TRUE")
        self.assertLessEqual(len(som_text), 4800)
        for i in (2, 4, 6):
            shot_in = json.loads(som[i - 1]["content"][0]["text"][len("EXAMPLE "):])
            res = validate_cpg_eval_response(som[i]["content"][0]["text"], list(shot_in["marks"]))
            self.assertTrue(res["schema_valid"], res["errors"])
        self.assertEqual(len(build_cpg_v3_messages(world, mmap, few_shot=False)), 2)

    def test_budget_keeps_high_confidence_marks_and_key_facts(self) -> None:
        mark_map = {
            f"M{i}": {
                "bbox_norm": [0.1, 0.1, 0.05, 0.05],
                "vel_norm": [0.0, 0.0],
                "kind_hint": "entity",
                "text": f"label{i}",
                "confidence": round(1.0 - 0.03 * i, 2),
                "badge_px": [3, 4, 30, 17],
            }
            for i in range(1, 25)
        }
        world = {
            "hazard_imminent": TriState.TRUE,
            "gameplay_confirmed": True,
            "hero_locked": "UNKNOWN",
            "tooltip_visible": False,
            "bought": None,
            "hero_xy": [10, 20],
            "modal_open": False,
            "free_text": "z" * 40,
        }
        full = json.loads(build_cpg_v3_messages(world, mark_map, few_shot=False)[-1]["content"][1]["text"])
        self.assertEqual(len(full["marks"]), 24)
        self.assertNotIn("omitted", full)
        for budget in (420, 700, 1100):
            msgs = build_cpg_v3_messages(world, mark_map, use_som=False, few_shot=False, max_text_chars=budget)
            text = msgs[-1]["content"][1]["text"]
            self.assertLessEqual(len(text), budget)
            payload = json.loads(text)
            kept = sorted(payload["marks"], key=lambda m: int(m[1:]))
            self.assertGreater(len(kept), 0)
            self.assertLess(len(kept), 24)
            self.assertEqual(kept, [f"M{i}" for i in range(1, len(kept) + 1)], "must keep a confidence prefix")
            self.assertEqual(payload["omitted"], 24 - len(kept))
            self.assertEqual(payload["world"]["hazard_imminent"], "TRUE")
            self.assertEqual(payload["world"]["gameplay_confirmed"], "TRUE")
            self.assertEqual(payload["world"]["hero_locked"], "UNKNOWN")
            self.assertIs(payload["world"]["modal_open"], False)
            self.assertNotIn("hero_xy", payload["world"])
            self.assertNotIn("badge_px", text)
        with self.assertRaises(ValueError):
            build_cpg_v3_messages(world, mark_map, max_text_chars=40)

    def test_repair_fences_think_prose_comments_and_literals(self) -> None:
        allowed = ["M1", "M2"]
        valid = json.dumps(_valid_doc(), indent=2)
        commented = (
            valid.replace('"ttl_frames": 600,', '"ttl_frames": 600, // frames\n')
            .replace('"stall_frames": 120\n', '"stall_frames": 120,\n')
            .replace('"value": "TRUE"', '"value": True')
        )
        variants = [
            "```json\n" + valid + "\n```",
            "Sure! Here is the policy {as requested}:\n```json\n" + valid + "\n```\nLet me know.",
            "<think>The hero is {M1}; maybe {x: 3}.</think>\n" + valid,
            "reasoning about {draft}</think>" + valid,
            valid + "\n\nThis policy should work {trust me}.",
            commented,
        ]
        self.assertFalse(validate_cpg_eval_response(variants[0], allowed)["raw_json_ok"])
        for raw in variants:
            rep = repair_cpg_v3_json(raw, allowed)
            res = validate_cpg_eval_response(rep, allowed)
            self.assertTrue(res["schema_valid"], (raw[:60], res["errors"]))
            self.assertEqual(res["parsed_roles"], {"M1": "hero", "M2": "hazard"})
            self.assertEqual(res["parsed_policy"].rules[0].when_value, "TRUE")

    def test_repair_truncation_sweep_always_validates(self) -> None:
        allowed = ["M1", "M2"]
        doc = _valid_doc({"M1": "hero", "M2": "hazard"})
        pol = doc["policy"]
        ordered = {
            "roles": doc["roles"],
            "policy": {"model_class": pol["model_class"], **{k: v for k, v in pol.items() if k != "model_class"}},
        }
        raw = json.dumps(ordered)
        anchor = raw.index('"model_class": "grid"') + len('"model_class": "grid"')
        for cut in range(anchor, len(raw)):
            rep = repair_cpg_v3_json(raw[:cut], allowed)
            res = validate_cpg_eval_response(rep, allowed)
            self.assertTrue(res["schema_valid"], (cut, raw[:cut][-40:], res["errors"]))
            self.assertEqual(res["parsed_roles"], {"M1": "hero", "M2": "hazard"})
        roles_last = json.dumps({"policy": pol, "roles": {"M1": "hero", "M2": "hazard"}})
        cut_text = roles_last[: roles_last.rindex('"hazard"') + 4]  # ends with "M2": "haz
        self.assertEqual(json.loads(repair_cpg_v3_json(cut_text, allowed))["roles"], {"M1": "hero"})

    def test_repair_type_coercion_and_tristate(self) -> None:
        raw = json.dumps({
            "policy": {
                "schema_version": "ggc_policy_v2",
                "ttl_frames": "300",
                "model_class": "Turn-Based",
                "weights": {"Survive": "1.2", "reward": 0.8, "progress": 3.5, "explore": "0.1"},
                "rules": [
                    {"id": "r1", "when": {"fact": "Animation Active", "op": "==", "value": "false"},
                     "action_kind": "commit-turn"},
                    {"id": "r2", "when": {"fact": "hazard_imminent", "op": "is", "value": "yes"},
                     "action_kind": "evade_max_ttc"},
                    {"id": "r3", "when": {"fact": "tooltip_visible", "op": "!=", "value": "unknown"},
                     "action_kind": "ui_affordance"},
                    {"id": "bad", "when": {"fact": "laser_ready", "op": "eq", "value": True},
                     "action_kind": "fire_primary"},
                    {"id": "dead", "when": {"fact": "on_ground", "op": "gt", "value": 0},
                     "action_kind": "platform_jump"},
                ],
                "params": {"ttc_horizon_frames": "8", "dodge_margin_px": "16px", "bfs_horizon": 7.0,
                           "bfs_budget_us": 9999, "roi_min_samples": 2, "stall_frames": "120"},
            },
            "roles": {"M1": "Hero", "M2": "UI Button"},
        })
        rep = repair_cpg_v3_json(raw, ["M1", "M2"])
        out = json.loads(rep)
        pol = out["policy"]
        self.assertEqual(pol["ttl_frames"], 300)
        self.assertIs(type(pol["ttl_frames"]), int)
        self.assertEqual(pol["model_class"], "turn_based")
        self.assertEqual(pol["weights"], {"survive": 1.2, "reward": 0.8, "progress": 2.0, "explore": 0.1})
        self.assertEqual([r["id"] for r in pol["rules"]], ["r1", "r2", "r3"])
        self.assertEqual(pol["rules"][0], {"id": "r1", "when": {"fact": "animation_active", "op": "eq", "value": "FALSE"},
                                           "action_kind": "commit_turn"})
        self.assertEqual(pol["rules"][1]["when"]["value"], "TRUE")
        self.assertEqual(pol["rules"][2]["when"], {"fact": "tooltip_visible", "op": "ne", "value": "UNKNOWN"})
        self.assertEqual(pol["params"], {"ttc_horizon_frames": 8, "dodge_margin_px": 16.0, "bfs_horizon": 7,
                                         "bfs_budget_us": 2500, "roi_min_samples": 2, "stall_frames": 120})
        self.assertIs(type(pol["params"]["bfs_horizon"]), int)
        self.assertIs(type(pol["params"]["dodge_margin_px"]), float)
        self.assertEqual(out["roles"], {"M1": "hero", "M2": "ui_button"})
        spec, errors = validate_policy_spec(pol)
        self.assertIsNotNone(spec, errors)
        self.assertTrue(validate_cpg_eval_response(rep, ["M1", "M2"])["schema_valid"])

    def test_repair_drops_unknown_marks_illegal_roles_and_extra_keys(self) -> None:
        allowed = ["M1", "M2", "M3"]
        doc = _valid_doc()
        doc["roles"] = {"M1": "hero", "M9": "hazard", "m2": "Hazard", "M3": "dragon", "M4": "reward"}
        doc["reasoning"] = "M1 moves with input"
        doc["x"] = 5
        raw = json.dumps(doc)
        self.assertFalse(validate_cpg_eval_response(raw, allowed)["schema_valid"])
        report = repair_cpg_v3_json_report(raw, allowed)
        out = json.loads(report.text)
        self.assertEqual(set(out), {"policy", "roles"})
        self.assertEqual(out["roles"], {"M1": "hero", "M2": "hazard"})
        self.assertIn("M9", report.dropped_mark_ids)
        self.assertIn("M4", report.dropped_mark_ids)
        self.assertIn("illegal_role_dropped:M3", report.repairs)
        res = validate_cpg_eval_response(report.text, allowed)
        self.assertTrue(res["schema_valid"], res["errors"])
        self.assertEqual(res["illegal_bindings"], 0)
        self.assertTrue(res["no_coord_violation"])

        dup = '{"policy": ' + json.dumps(doc["policy"]) + ', "roles": {"M1": "hero", "M2": "hazard", "M2": "hero"}}'
        self.assertEqual(json.loads(repair_cpg_v3_json(dup, allowed))["roles"], {"M1": "hero"})
        inv = json.dumps({"policy": doc["policy"], "roles": {"hero": ["M1"], "hazard": ["M2", "M7"]}})
        self.assertEqual(json.loads(repair_cpg_v3_json(inv, allowed))["roles"], {"M1": "hero", "M2": "hazard"})
        lst = json.dumps({"policy": doc["policy"],
                          "roles": [{"mark_id": "M3", "role": "reward"}, ["M1", "hero"], {"id": "M8", "role": "hazard"}]})
        self.assertEqual(json.loads(repair_cpg_v3_json(lst, allowed))["roles"], {"M1": "hero", "M3": "reward"})

    def test_repair_never_fabricates_under_fuzz(self) -> None:
        rng = random.Random(20261203)
        allowed = ["M1", "M2", "M3", "M4"]
        role_pool = ["hero", "hazard", "reward", "ui_button", "neutral", "Hero", "UI Button", "enemy", "boss", "", "unknown"]
        id_pool = ["M1", "M2", "M3", "M4", "m3", "M5", "M9", "Z1", "M12", "[M2]"]
        classes = sorted(MODEL_CLASSES)
        for trial in range(300):
            roles = {rng.choice(id_pool): rng.choice(role_pool) for _ in range(rng.randint(1, 6))}
            doc = _valid_doc(roles, model_class=rng.choice(classes))
            if rng.random() < 0.3:
                doc["notes"] = "extra"
            raw = json.dumps(doc, indent=rng.choice([None, 2]))
            mode = rng.randrange(5)
            if mode == 1:
                raw = "```json\n" + raw + "\n```"
            elif mode == 2:
                raw = "<think>scan {M7} first</think>" + raw
            elif mode == 3:
                raw = raw[: rng.randint(len(raw) // 2, len(raw))]
            elif mode == 4:
                raw = "Answer: " + raw + " -- done"
            report = repair_cpg_v3_json_report(raw, allowed)
            out = json.loads(report.text)
            res = validate_cpg_eval_response(report.text, allowed)
            self.assertTrue(res["raw_json_ok"])
            self.assertEqual(res["illegal_bindings"], 0, (trial, raw, report.text, res["errors"]))
            self.assertTrue(res["no_coord_violation"])
            squashed_raw = re.sub(r"[^a-z0-9]", "", raw.lower())
            for mid, role in out["roles"].items():
                self.assertIn(mid, allowed)
                self.assertIn(role, ALLOWED_ROLES)
                self.assertIn(mid.lower(), raw.lower(), "mark id must come from the model output")
                self.assertIn(role.replace("_", ""), squashed_raw, "role must come from the model output")
            expected_ok = isinstance(out["policy"], dict) and "model_class" in out["policy"] and bool(out["roles"])
            self.assertEqual(res["schema_valid"], expected_ok, (trial, report.errors, res["errors"]))

    def test_repair_unrepairable_and_idempotent(self) -> None:
        for bad in ("", "   ", "I cannot help with that.", "<think>no json here</think>", "[1, 2, 3]"):
            rep = repair_cpg_v3_json(bad, ["M1"])
            self.assertEqual(rep, UNREPAIRABLE_JSON)
            res = validate_cpg_eval_response(rep, ["M1"])
            self.assertTrue(res["raw_json_ok"])
            self.assertFalse(res["schema_valid"])
        self.assertEqual(repair_cpg_v3_json(None, ["M1"]), UNREPAIRABLE_JSON)  # type: ignore[arg-type]
        for ex in cpg_v3_few_shot_examples():
            once = repair_cpg_v3_json(ex.output_text, ex.mark_ids)
            self.assertEqual(json.loads(once), json.loads(ex.output_text))
            self.assertEqual(repair_cpg_v3_json(once, ex.mark_ids), once)
            report = repair_cpg_v3_json_report(ex.output_text, ex.mark_ids)
            self.assertEqual(report.repairs, ())
            self.assertEqual(report.errors, ())


class MetaSchedulerTests(unittest.TestCase):
    def test_four_phase_deadlines_without_evidence(self) -> None:
        cfg = MetaSchedulerConfig()
        self.assertEqual((cfg.fps, cfg.total_frames, cfg.total_s), (20, 12_000, 600.0))
        with self.assertRaises(ValueError):
            MetaSchedulerConfig(bootstrap_end_s=120.0)
        sched = BestScoreMetaScheduler(arms=("A", "B"))
        t = 0.0
        while t <= 600.0:
            sched.tick(t)
            t += 0.25
        hist = sched.phase_history
        self.assertEqual([h[0] for h in hist], ["BOOTSTRAP", "DISCOVERY", "POLICY_SEARCH", "EXPLOIT"])
        self.assertEqual([h[1] for h in hist], [0.0, 35.0, 100.0, 240.0])
        self.assertEqual([h[2] for h in hist[1:]], ["deadline"] * 3)
        sched.tick(10.0)  # virtual time never runs backwards, phases never regress
        self.assertIs(sched.phase, Phase.EXPLOIT)
        self.assertEqual(sched.elapsed_s, 600.0)
        jump = BestScoreMetaScheduler(arms=("A", "B"))
        self.assertIs(jump.tick(300.0), Phase.EXPLOIT)
        self.assertEqual([h[1] for h in jump.phase_history], [0.0, 35.0, 100.0, 240.0])

    def test_explicit_early_exit_conditions(self) -> None:
        sched = BestScoreMetaScheduler(arms=("A", "B"))
        score, t, recorded = 0.0, 0.0, False
        while t < 600.0 and sched.phase is not Phase.EXPLOIT:
            t = round(t + 0.5, 6)
            score += 2.0
            sched.observe_score(t, score)
            if sched.phase is Phase.POLICY_SEARCH and not recorded:
                for i in range(8):
                    arm = sched.current_arm()
                    rate = (3.0 if arm == "A" else 2.0) + 0.05 * i + (0.01 if i % 3 == 0 else -0.01)
                    start = t + 2.5 * i
                    sched.record_arm_segment(arm, start, start + 2.5, rate * 2.5)
                recorded = True
            sched.tick(t, controls_verified=t >= 12.0, mechanism_stable=t >= 30.0)
        hist = {h[0]: (h[1], h[2]) for h in sched.phase_history}
        self.assertEqual(hist["DISCOVERY"], (12.0, "early_exit:system_id_complete"))
        disc_exit_t, disc_reason = hist["POLICY_SEARCH"]
        self.assertEqual(disc_reason, "early_exit:mechanism_resolved")
        self.assertGreaterEqual(disc_exit_t, 12.0 + 15.0)
        self.assertLess(disc_exit_t, 100.0)
        self.assertIs(sched.score_mode, ScoreMode.CUMULATIVE)
        exploit_t, exploit_reason = hist["EXPLOIT"]
        self.assertEqual(exploit_reason, "early_exit:arm_decided:A")
        self.assertGreaterEqual(exploit_t, disc_exit_t + 20.0)
        self.assertLess(exploit_t, 240.0)
        self.assertEqual(sched.exploit_arm(), "A")
        self.assertEqual(sched.current_arm(), "A")

    def test_single_arm_skips_policy_search(self) -> None:
        sched = BestScoreMetaScheduler(arms=("only",))
        self.assertIs(sched.tick(99.0), Phase.DISCOVERY)
        self.assertIs(sched.tick(100.0), Phase.EXPLOIT)
        self.assertEqual(sched.phase_history[-1][1:], (100.0, "early_exit:single_arm"))
        self.assertEqual(sched.current_arm(), "only")

    def test_short_run_mode_requires_repeated_resets(self) -> None:
        sched = BestScoreMetaScheduler(arms=("A", "B"))
        t = _play_short_runs(sched, [100.0, 120.0])
        self.assertEqual(sched.classifier.resets, 1)
        self.assertIs(sched.score_mode, ScoreMode.UNKNOWN)
        for k in range(1, 4):
            sched.observe_score(t + k, 6.0 * k)
        self.assertEqual(sched.classifier.resets, 2)
        self.assertIs(sched.score_mode, ScoreMode.SHORT_RUN)

    def test_cumulative_mode_from_monotone_window_and_carryover(self) -> None:
        sched = BestScoreMetaScheduler()
        for k in range(1, 39):
            sched.observe_score(float(k), 3.0 * k)
        self.assertIs(sched.score_mode, ScoreMode.UNKNOWN)  # 37 s window < 40 s
        for k in range(39, 46):
            sched.observe_score(float(k), 3.0 * k)
        self.assertIs(sched.score_mode, ScoreMode.CUMULATIVE)
        carry = BestScoreMetaScheduler()
        for k in range(1, 11):
            carry.observe_score(float(k), 10.0 * k)
        carry.on_run_end(10.0, 100.0)
        for k in range(11, 14):
            carry.observe_score(float(k), 10.0 * k)
        self.assertEqual(carry.classifier.carryovers, 1)
        self.assertIs(carry.score_mode, ScoreMode.CUMULATIVE)

    def test_terminal_only_mode_requires_repeated_terminal_runs(self) -> None:
        self.assertIs(BestScoreMetaScheduler().score_mode, ScoreMode.UNKNOWN)
        sched = BestScoreMetaScheduler()
        sched.observe_score(30.0, 50.0, in_play=False, terminal=True)
        sched.on_run_end(30.0, 50.0)
        self.assertIs(sched.score_mode, ScoreMode.UNKNOWN)
        sched.observe_score(61.0, 70.0, in_play=False, terminal=True)
        sched.on_run_end(61.0, 70.0)
        self.assertIs(sched.score_mode, ScoreMode.TERMINAL_ONLY)
        self.assertEqual(sched.best_score, 70.0)
        self.assertEqual(sched.should_restart(100.0, 0.0, 70.0, 39.0).reason, "mode_terminal_only")

    def test_cumulative_game_never_restarts(self) -> None:
        sched = BestScoreMetaScheduler(arms=("A", "B"))
        fake_ends = {100.0, 220.0, 330.0, 450.0, 520.0}
        score, t, restarts, checks = 0.0, 0.0, 0, 0
        while t < 600.0:
            t += 0.5
            score += 3.0
            glitch = int(t * 2) % 37 == 0  # transient OCR misread
            sched.observe_score(t, 0.0 if glitch else score)
            if t in fake_ends:
                sched.on_run_end(t, score)  # e.g. a level-complete screen; score carries over
            sched.tick(t, controls_verified=True, mechanism_stable=True)
            self.assertIsNot(sched.score_mode, ScoreMode.SHORT_RUN)
            for cur, best, age, hp in ((score, score + 100.0, 60.0, None), (0.0, score, 300.0, 0.05),
                                       (score * 0.1, score, 120.0, 0.5)):
                restarts += int(sched.should_restart(t, cur, best, age, hp_ratio=hp).restart)
                checks += 1
        self.assertEqual(restarts, 0)
        self.assertGreater(checks, 3000)
        self.assertIs(sched.score_mode, ScoreMode.CUMULATIVE)
        self.assertEqual(sched.classifier.resets, 0)
        self.assertGreaterEqual(sched.classifier.carryovers, 1)

    def test_short_run_restart_gates_and_expected_value(self) -> None:
        self.assertFalse(bool(RestartDecision(False, "x")))
        early = BestScoreMetaScheduler(arms=("A", "B"))
        t = _play_short_runs(early, [500.0, 520.0], dur=100.0)
        self.assertEqual(early.should_restart(t + 30.0, 0.0, 520.0, 30.0).reason, "mode_unknown")
        for k in range(1, 4):
            early.observe_score(t + k, 5.0 * k)
        self.assertIs(early.score_mode, ScoreMode.SHORT_RUN)
        self.assertEqual(early.completed_runs, 2)
        self.assertEqual(early.should_restart(t + 30.0, 0.0, 520.0, 30.0).reason, "insufficient_completed_runs")

        sched = BestScoreMetaScheduler(arms=("A", "B"))
        t = _play_short_runs(sched, [500.0, 520.0, 480.0, 510.0], dur=100.0)
        self.assertEqual(t, 400.0)
        self.assertIs(sched.score_mode, ScoreMode.SHORT_RUN)
        self.assertEqual(sched.completed_runs, 4)
        bad = sched.should_restart(430.0, 0.0, 520.0, 30.0)
        self.assertTrue(bad.restart, bad)
        self.assertEqual(bad.reason, "expected_best_gain")
        self.assertGreater(bad.ev_restart, bad.ev_continue)
        good = sched.should_restart(430.0, 300.0, 520.0, 30.0)
        self.assertFalse(good.restart)
        self.assertEqual(good.reason, "continue_expected_better")
        self.assertEqual(sched.should_restart(430.0, 530.0, 520.0, 30.0).reason, "beating_best")
        self.assertEqual(sched.should_restart(410.0, 0.0, 520.0, 10.0).reason, "run_too_young")
        for elapsed in (555.5, 560.0, 599.0):
            tail = sched.should_restart(elapsed, 0.0, 520.0, 60.0)
            self.assertFalse(tail.restart)
            self.assertEqual(tail.reason, "tail_lock")
        self.assertTrue(sched.should_retry_after_terminal(590.0))
        self.assertFalse(sched.should_retry_after_terminal(599.5))

    def test_expected_best_math(self) -> None:
        self.assertEqual(expected_best(10.0, []), 10.0)
        self.assertAlmostEqual(expected_best(0.0, [(0.0, 1.0, 1)]), 1.0 / math.sqrt(2.0 * math.pi), places=3)
        vals = [expected_best(1.0, [(0.0, 1.0, k)]) for k in range(1, 6)]
        self.assertEqual(vals, sorted(vals))

    def test_abba_detrended_evaluator_beats_order_bias(self) -> None:
        noise = [0.05, -0.03, 0.02, -0.04, 0.01, 0.03, -0.02, 0.0]

        def truth(arm: str, t: float) -> float:
            return (10.0 if arm == "A" else 9.0) + 2.0 * t

        naive = DetrendedArmEvaluator(("A", "B"))
        for i in range(8):
            arm = "A" if i < 4 else "B"  # confounded order: the worse arm always runs later
            naive.record(arm, truth(arm, i) + noise[i], float(i))
        means = naive.naive_means()
        self.assertGreater(means["B"], means["A"], "raw means are fooled by the shared trend")
        d = naive.decision()
        self.assertEqual(d.winner, "A")
        self.assertAlmostEqual(d.effect, 1.0, delta=0.15)
        self.assertAlmostEqual(d.trend, 2.0, delta=0.05)

        abba = DetrendedArmEvaluator(("A", "B"))
        order: list[str] = []
        for i in range(16):
            arm = abba.next_arm()
            order.append(arm)
            abba.record(arm, truth(arm, i) + noise[i % 8], float(i))
        self.assertEqual("".join(order[:8]), "ABBABAAB")
        a_idx = [i for i, a in enumerate(order) if a == "A"]
        b_idx = [i for i, a in enumerate(order) if a == "B"]
        self.assertAlmostEqual(sum(a_idx) / len(a_idx), sum(b_idx) / len(b_idx))
        d2 = abba.decision()
        self.assertEqual(d2.winner, "A")
        self.assertTrue(d2.confident, d2)
        self.assertGreaterEqual(d2.z, 2.0)
        self.assertAlmostEqual(d2.effect, 1.0, delta=0.1)
        report = abba.report()
        self.assertEqual(report["order"], order)
        self.assertEqual(report["schedule_adherence"], 1.0)
        self.assertIsNotNone(report["carryover_switch_effect"])

    def test_log_outcomes_handle_compounding_trend(self) -> None:
        def truth(arm: str, t: float) -> float:
            return 100.0 * (1.2 if arm == "A" else 1.0) * math.exp(0.3 * t)

        ev = DetrendedArmEvaluator(("A", "B"), log_outcomes=True)
        for i in range(8):
            arm = "A" if i < 4 else "B"
            ev.record(arm, truth(arm, i), float(i))
        self.assertGreater(ev.naive_means()["B"], ev.naive_means()["A"])
        d = ev.decision()
        self.assertEqual(d.winner, "A")
        self.assertAlmostEqual(d.effect, math.log(1.2), delta=0.02)
        seeded = DetrendedArmEvaluator(("A", "B", "C"), seed=3)
        seq = [seeded.scheduled_arm(i) for i in range(6)]
        self.assertEqual(seq[:3], seq[3:][::-1])
        self.assertEqual(sorted(seq[:3]), ["A", "B", "C"])

    def test_reset_game_32_games_zero_leakage(self) -> None:
        cfg = MetaSchedulerConfig(arm_seed=7)
        arms = ("A", "B", "C")
        fresh = BestScoreMetaScheduler(cfg, arms).snapshot()
        sched = BestScoreMetaScheduler(cfg, arms)
        self.assertEqual(sched.snapshot(), fresh)
        rng = random.Random(1234)
        for game in range(32):
            old_classifier, old_evaluator = sched.classifier, sched.evaluator
            kind = game % 3
            if kind == 0:
                t = _play_short_runs(sched, [rng.uniform(50.0, 150.0) for _ in range(4)], dur=rng.uniform(10.0, 30.0))
            elif kind == 1:
                for k in range(1, 120):
                    sched.observe_score(k * 0.5, 4.0 * k)
                t = 60.0
                sched.on_run_end(t, 4.0 * 119)
            else:
                t = 0.0
                for _ in range(3):
                    t += 25.0
                    sched.observe_score(t, rng.uniform(10.0, 90.0), in_play=False, terminal=True)
                    sched.on_run_end(t, None)
            for i in range(6):
                arm = sched.evaluator.next_arm()
                sched.record_arm_segment(arm, t + i, t + i + 1.0, rng.uniform(0.0, 5.0))
            sched.tick(t + 10.0, controls_verified=True, mechanism_stable=bool(game % 2))
            sched.should_restart(t + 10.0, 1.0, 100.0, 40.0, hp_ratio=0.3)
            self.assertNotEqual(sched.snapshot(), fresh)
            sched.reset_game()
            self.assertEqual(sched.snapshot(), fresh, f"state leaked after game {game}")
            self.assertIsNot(sched.classifier, old_classifier)
            self.assertIsNot(sched.evaluator, old_evaluator)
            self.assertIs(sched.phase, Phase.BOOTSTRAP)
            self.assertIs(sched.score_mode, ScoreMode.UNKNOWN)
            self.assertIsNone(sched.best_score)
            self.assertEqual(sched.completed_runs, 0)
            self.assertEqual(sched.evaluator.n_segments, 0)
            self.assertIsNone(sched.last_restart)


if __name__ == "__main__":
    unittest.main()
