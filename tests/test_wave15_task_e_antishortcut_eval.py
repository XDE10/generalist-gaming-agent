"""Wave 15 Task E: anti-shortcut multi-frame CPG corpus and shortcut audit."""
from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.audit_corpus_shortcuts import FIXED_ROLE_COLORS, audit_corpus, main as audit_main
from scripts.build_antishortcut_cpg_eval import (
    ARCHETYPES,
    FAMILIES,
    PER_ARCHETYPE,
    build_corpus,
    main as build_main,
    self_check,
)
from src.game_compiler.cpg_v3_prompt import build_cpg_v3_messages
from src.game_compiler.som import ALLOWED_ROLES


def _run(main, argv):
    with redirect_stdout(io.StringIO()) as stdout:
        code = main(argv)
    return code, stdout.getvalue()


def _fill_box(draw: ImageDraw.ImageDraw, mark: dict, color: tuple[int, int, int], pad: int = 3) -> None:
    width, height = 320, 240
    x, y, bw, bh = mark["x"], mark["y"], mark["w"], mark["h"]
    x0 = max(0, int(math.floor((x - bw / 2.0) * width)) - pad)
    y0 = max(0, int(math.floor((y - bh / 2.0) * height)) - pad)
    x1 = min(width - 1, int(math.ceil((x + bw / 2.0) * width)) + pad)
    y1 = min(height - 1, int(math.ceil((y + bh / 2.0) * height)) + pad)
    draw.rectangle([x0, y0, x1, y1], fill=color)


def _write_fixed_color_corpus(root: Path) -> Path:
    """Oracle-box corpus painted with the Section 2.2 fixed role colors."""
    specs = (
        ("hero", 0.25, 0.55, 0.12, 0.16),
        ("hazard", 0.55, 0.28, 0.12, 0.14),
        ("reward", 0.78, 0.62, 0.10, 0.12),
        ("ui_button", 0.48, 0.82, 0.18, 0.12),
        ("neutral", 0.22, 0.24, 0.10, 0.12),
    )
    (root / "raw").mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(4):
        image = Image.new("RGB", (320, 240), (16, 18, 22))
        draw = ImageDraw.Draw(image)
        marks, truth, oracles = [], {}, []
        for role_index, (role, x, y, w, h) in enumerate(specs, 1):
            mark = {
                "mark_id": f"M{role_index}", "x": x, "y": y, "w": w, "h": h,
                "vx": 0.0, "vy": 0.0, "kind_hint": "entity", "text": "",
            }
            _fill_box(draw, mark, FIXED_ROLE_COLORS[role])
            marks.append(mark)
            truth[mark["mark_id"]] = role
            oracles.append({"role": role, "x": x, "y": y, "w": w, "h": h})
        sample_id = f"fixed_color_{index:02d}"
        relative = f"raw/{sample_id}.png"
        image.save(root / relative, format="PNG")
        family_id = f"fixed_palette_family_{index}"
        rows.append({
            "sample_id": sample_id,
            "family_id": family_id,
            "raw_image": relative,
            "marks": marks,
            "truth_roles": truth,
            "oracle_boxes": oracles,
            "world_summary": {"family_id": family_id, "model_class_hint": "constant_velocity"},
        })
    manifest = root / "fixed_color_shortcut.jsonl"
    manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return manifest


class AntiShortcutCorpusTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="wave15-antishortcut-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_builds_twenty_four_family_grouped_samples(self):
        first = build_corpus(self.root / "a", seed=15)
        second = build_corpus(self.root / "b", seed=15)
        other = build_corpus(self.root / "c", seed=16)
        self.assertEqual(first["samples"], 24)
        self.assertEqual(first["per_archetype"], {archetype: PER_ARCHETYPE for archetype in ARCHETYPES})
        self.assertEqual(first["per_family"], {family: PER_ARCHETYPE for family in FAMILIES})
        self.assertEqual(first["corpus_sha256"], second["corpus_sha256"])
        self.assertNotEqual(first["corpus_sha256"], other["corpus_sha256"])
        self.assertGreaterEqual(len(FAMILIES), 6)
        self.assertGreaterEqual(len(ARCHETYPES), 6)

        rows = [json.loads(line) for line in Path(first["manifest"]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({row["sample_id"] for row in rows}), 24)
        self.assertEqual(Counter(row["family_id"] for row in rows), Counter({family: 4 for family in FAMILIES}))
        self.assertEqual(Counter(row["archetype"] for row in rows), Counter({archetype: 4 for archetype in ARCHETYPES}))
        self.assertTrue(set(FAMILIES).isdisjoint(ARCHETYPES))
        actions = {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"}
        for family in FAMILIES:
            grouped = [row["archetype"] for row in rows if row["family_id"] == family]
            self.assertGreaterEqual(len(set(grouped)), 2)
        for archetype in ARCHETYPES:
            seen = {row["temporal"]["last_action"] for row in rows if row["archetype"] == archetype}
            self.assertEqual(seen, actions)

        pickups = {row["temporal"]["pickup"] for row in rows}
        self.assertEqual(pickups, {"static", "collected"})
        for row in rows:
            self.assertEqual(row["schema"], "antishortcut_cpg_v3")
            self.assertEqual(row["candidate_source"], "neural_virtual_mod_connected_components")
            self.assertEqual(row["candidate_recall"], 1.0)
            self.assertEqual(row["id_continuity"], 1.0)
            self.assertEqual(row["iou_matched_marks"], len(row["marks"]))
            self.assertGreaterEqual(len(row["marks"]), 3)
            self.assertTrue(set(row["truth_roles"].values()) <= ALLOWED_ROLES)
            self.assertEqual(set(row["truth_roles"]), {mark["mark_id"] for mark in row["marks"]})
            self.assertIn("hero", row["truth_roles"].values())
            self.assertNotIn("palette_id", row["world_summary"])
            self.assertEqual(row["world_summary"]["family_id"], row["family_id"])
            self.assertEqual(row["world_summary"]["last_action"], row["temporal"]["last_action"])
            for mark in row["marks"]:
                self.assertNotIn(mark["kind_hint"], ALLOWED_ROLES)
                self.assertGreater(mark["w"], 0.0)
                self.assertGreater(mark["h"], 0.0)
            copied = 0
            for mark in row["marks"]:
                if any(all(abs(mark[key] - oracle[key]) <= 1e-4 for key in ("x", "y", "w", "h")) for oracle in row["oracle_boxes"]):
                    copied += 1
            self.assertEqual(copied, 0)
            corpus = self.root / "a"
            for field in ("raw_image", "prev_image", "som_image"):
                with Image.open(corpus / row[field]) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertEqual(image.size, (320, 240))
            with Image.open(corpus / row["raw_image"]) as current, Image.open(corpus / row["prev_image"]) as previous:
                self.assertNotEqual(current.tobytes(), previous.tobytes())
            for use_som in (True, False):
                messages = build_cpg_v3_messages(row["world_summary"], row["mark_map"], use_som=use_som)
                payload = json.loads(messages[-1]["content"][-1]["text"])
                self.assertEqual(payload["arm"], "som" if use_som else "no_som")
                self.assertTrue(set(payload["marks"]) <= set(row["truth_roles"]))
                boxes = [isinstance(item, dict) and "box_norm" in item for item in payload["marks"].values()]
                if use_som:
                    self.assertFalse(any(boxes))
                else:
                    self.assertTrue(all(boxes))

        report = self_check(seed=15)
        self.assertTrue(report["ok"], report["problems"])
        self.assertTrue(report["deterministic"])
        self.assertTrue(report["shortcut_resistant"])
        self.assertLess(report["color_shortcut_macro_f1"], 0.55)
        self.assertGreaterEqual(report["candidate_recall_mean"], 0.9)
        self.assertGreaterEqual(report["family_count"], 6)
        code, text = _run(build_main, ["--self-check", "--seed", "15"])
        self.assertEqual(code, 0, text)
        self.assertTrue(json.loads(text)["ok"])

    def test_audit_rejects_fixed_color_and_passes_antishortcut_corpus(self):
        built = build_corpus(self.root / "anti", seed=15)
        manifest = Path(built["manifest"])
        archive = Path(built["archive"])
        for source in (manifest, archive):
            report = audit_corpus(source)
            self.assertTrue(report["shortcut_resistant"], report)
            self.assertLess(report["color_shortcut_macro_f1"], 0.55)
            self.assertGreaterEqual(report["candidate_recall_mean"], 0.9)
            self.assertGreaterEqual(report["family_count"], 6)
            self.assertLess(report["oracle_box_dependency"], 0.5)
            self.assertGreater(report["color_prediction_coverage"], 0.5)
            self.assertEqual(report["samples"], 24)
        code, text = _run(audit_main, ["--corpus", str(archive)])
        self.assertEqual(code, 0, text)
        self.assertTrue(json.loads(text)["shortcut_resistant"])

        shortcut = _write_fixed_color_corpus(self.root / "shortcut")
        caught = audit_corpus(shortcut)
        self.assertFalse(caught["shortcut_resistant"], caught)
        self.assertGreaterEqual(caught["color_shortcut_macro_f1"], 0.9)
        self.assertGreaterEqual(caught["family_count"], 4)
        self.assertEqual(caught["oracle_box_dependency"], 1.0)
        self.assertEqual(caught["candidate_recall_mean"], 1.0)
        self.assertGreaterEqual(caught["color_prediction_coverage"], 0.9)
        code, text = _run(audit_main, ["--corpus", str(shortcut)])
        self.assertEqual(code, 1, text)
        self.assertFalse(json.loads(text)["shortcut_resistant"])


if __name__ == "__main__":
    unittest.main()
