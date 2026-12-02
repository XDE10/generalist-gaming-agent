"""CPU-only contract checks for the wild js13k runner and v2 visual corpus."""
from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.ggc_blackwell_bench import load_visuals, read_calibration_manifest, read_manifest
from src.game_compiler.contracts import CompileRequest, FrameStamp
from src.game_forge import wild_js13k_runner as wild
from src.game_forge.wild_corpus import (
    CALIBRATION_MANIFEST,
    CATEGORIES,
    DATASET_VERSION,
    FORMAL_MANIFEST,
    CorpusCollector,
    export_corpus,
)

VIEWPORT = (112, 96)
CROPS = ((.10, .10, .74, .59), (.54, .51, .97, .95))
ROOT = Path(__file__).resolve().parents[1]
GGA_ROOT = Path(os.environ.get("GGA_ROOT", ROOT / "data")).resolve()
HAS_GGA = (GGA_ROOT / "gga" / "protocol.py").is_file()


def _scratch():
    if "GGA_TEST_TMP" in os.environ:
        root = Path(os.environ["GGA_TEST_TMP"])
    elif os.name == "nt":
        root = Path("D:/Codex/Artifacts/wild-js13k-tests")
    else:
        root = Path(tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="gga-wild-", dir=root)


def _shot(index: int, *, low_contrast=False) -> bytes:
    image = Image.new("RGB", VIEWPORT, (39, 39, 39) if low_contrast else (18, 26, 49))
    pen = ImageDraw.Draw(image)
    pen.rectangle((17, 10, 95, 64), fill=(59, 59, 59) if low_contrast else (220, 180, 96))
    ink = (30, 30, 30) if low_contrast else (244, 235, 214)
    pen.text((10, 67), str(index), fill=ink)
    for bit in range(12):
        if index & (1 << bit):
            x = 2 + 8 * bit
            pen.rectangle((x, 82, x + 5, 92), fill=ink)
    with io.BytesIO() as file:
        image.save(file, format="JPEG", quality=88)
        return file.getvalue()


def _request(index: int, category: str = "menu_ambiguity", *, jpeg: bytes | None = None) -> CompileRequest:
    stamp = FrameStamp(2, 3, index * 4)
    low = category == "low_contrast_icon_only"
    modal = category == "dialog_modal"
    raw_category = "menu_ambiguity" if low or modal else category
    return CompileRequest(
        f"2:3:{stamp.frame}", stamp, "A game observation", "Click or press Space",
        VIEWPORT, {"gameplay_confirmed": "FALSE" if raw_category == "menu_ambiguity" else "TRUE"},
        ({
            "handle_id": "region", "kind": "ui_region", "label": "visual region",
            "cx": .4, "cy": .3, "w": .3, "h": .2, "conf": .9, "expires_at_frame": stamp.frame + 4,
            "episode_epoch": stamp.episode_epoch, "scene_epoch": stamp.scene_epoch, "visible": True,
        },),
        (), ("observe", "activate_target"), crop_boxes=CROPS,
        image_jpeg=_shot(index, low_contrast=low) if jpeg is None else jpeg,
        capabilities=frozenset({"mouse"}), scene_hash=f"scene-{index}", category=raw_category,
        ledger={"program_summary": [{"keys": ("Space",), "end_frame": stamp.frame + 4}]},
        crop_witnesses=(
            {"box": CROPS[0], "reason": "modal_ambiguity" if modal else "ui_navigation", "score": .52},
            {"box": CROPS[1], "reason": "overview_detail", "score": .4},
        ),
        source_timestamp_s=stamp.frame / 20,
    )


class CorpusTests(unittest.TestCase):
    def test_collector_keeps_bounded_category_coverage_and_transferable_evidence(self):
        collection = CorpusCollector("alpha", "puzzle", 913, "rule", max_candidates=3)
        first = _request(1)
        self.assertTrue(collection.add(first))
        self.assertFalse(collection.add(first))
        self.assertFalse(collection.add(replace(first, crop_boxes=(CROPS[0],))))
        self.assertFalse(collection.add(replace(first, crop_boxes=(None, CROPS[1]))))
        for index in range(2, 13):
            collection.add(_request(index))
        self.assertEqual(len(collection.captures), 3)
        collection.add(_request(21, "dialog_modal"), source_phase="menu")
        collection.add(_request(23, "continuous_action"), source_phase="playing")
        caps = pickle.loads(pickle.dumps(collection.captures))
        self.assertEqual({cap.category_hint for cap in caps}, {"menu_ambiguity", "dialog_modal", "continuous_action"})
        self.assertEqual(len(caps), 3)
        motion = next(cap for cap in caps if cap.category_hint == "continuous_action")
        row = json.loads(motion.request_json)
        self.assertEqual(row["stamp"], {"episode_epoch": 2, "scene_epoch": 3, "frame": 92})
        self.assertEqual(row["ledger"]["program_summary"], [{"keys": ["Space"], "end_frame": 96}])
        self.assertEqual(motion.source_phase, "playing")

    def test_export_balances_300_real_visual_rows_and_separates_11_calibration_images(self):
        collection = [
            CorpusCollector(f"case_{family}", f"family_{family}", 42, "rule", max_candidates=125)
            for family in range(4)
        ]
        for type_index, category in enumerate(CATEGORIES):
            for number in range(64):
                index = 1 + 64 * type_index + number
                self.assertTrue(collection[number % len(collection)].add(_request(index, category)))
        captures = tuple(cap for group in collection for cap in group.captures)
        with _scratch() as temp:
            output = Path(temp)
            report = export_corpus(reversed(captures), output, workers=4)
            self.assertTrue(report["target_met"])
            self.assertEqual(report["categories"], dict.fromkeys(CATEGORIES, 60))
            self.assertEqual(report["duplicates"], 0)
            self.assertEqual(report["missing_categories"], [])
            manifest = output / FORMAL_MANIFEST
            rows = read_manifest(manifest, 300)
            self.assertEqual(len(rows), len({row["request_id"] for row in rows}))
            self.assertEqual({row["dataset_version"] for row in rows}, {DATASET_VERSION})
            self.assertEqual(set(Counter(row["capture"]["source_game_family"] for row in rows).values()), {75})
            self.assertEqual(read_calibration_manifest(output / CALIBRATION_MANIFEST, rows)[0]["calibration_stage"], "cold")
            for row in rows[::19]:
                with self.subTest(category=row["category"], request=row["request_id"]):
                    jpeg_sha = row["capture"]["source_sha256"]
                    png = output / row["image_path"]
                    self.assertEqual(hashlib.sha256(png.read_bytes()).hexdigest(), row["image_sha256"])
                    self.assertNotEqual(jpeg_sha, row["image_sha256"])
                    self.assertEqual([image.mode for image in load_visuals(manifest, row)], ["RGB"] * 3)
                    self.assertEqual(row["capture"]["source_frame"], row["stamp"]["frame"])
                    self.assertIsNone(row["capture"]["source_phase"])
                    self.assertEqual(row["targets"][0]["episode_epoch"], row["stamp"]["episode_epoch"])
            basis = {
                row["category"]: row["capture"]["category_basis"] for row in rows
                if row["category"] in {"dialog_modal", "low_contrast_icon_only"}
            }
            self.assertEqual(basis, {
                "dialog_modal": "scored_modal_crop", "low_contrast_icon_only": "measured_luma_span",
            })
            self.assertEqual(export_corpus(captures, output, limit=300, workers=2)["categories"], report["categories"])
            self.assertEqual(
                [json.loads(line)["request_id"] for line in manifest.read_text(encoding="utf-8").splitlines()],
                [row["request_id"] for row in rows],
            )

    def test_export_deduplicates_exact_pixels_across_encodings_and_rejects_broken_captures(self):
        original = _shot(7)
        with_comment = original[:2] + b"\xff\xfe\x00\x06TEST" + original[2:]
        self.assertNotEqual(original, with_comment)
        collection = CorpusCollector("alpha", "action", 1, "rule")
        for request in (
            _request(7, jpeg=original),
            _request(8, jpeg=with_comment),
            _request(9, jpeg=b"broken jpeg"),
            replace(_request(10), viewport=(96, 112)),
        ):
            self.assertTrue(collection.add(request))
        with _scratch() as temp:
            report = export_corpus(collection.captures, temp, limit=4, workers=2)
            self.assertEqual(report["written"], 1)
            self.assertEqual(report["duplicates"], 1)
            self.assertEqual(report["invalid_image"], 2)
            self.assertFalse(report["target_met"])
            self.assertIsNone(report["calibration_manifest"])
            self.assertEqual(len(list((Path(temp) / "images").iterdir())), 1)


class WildRunnerTests(unittest.TestCase):
    def test_discovery_lists_nested_games_and_enforces_manifest_and_asset_root(self):
        with _scratch() as scratch:
            root = Path(scratch) / "games"
            entry = root / "My Tiny Game" / "index.html"
            sibling = root / "nested" / "Second" / "index.html"
            for page in (entry, sibling):
                page.parent.mkdir(parents=True)
                page.write_text("<!doctype html><canvas></canvas>", encoding="utf-8")
            self.assertEqual([row.game_id for row in wild.discover_games(root)], ["my_tiny_game", "nested_second"])
            registry = root / "games_extra.json"
            registry.write_text(json.dumps({"games": {"manifest_game": {
                "entry": "My Tiny Game/index.html", "asset_root": "My Tiny Game",
                "controls": "Arrow keys move", "viewport": {"width": 640, "height": 480},
                "title": "Explicit metadata", "family": "board",
            }}}), encoding="utf-8")
            self.assertEqual(wild.discover_games(root), [
                wild.WildGame("manifest_game", entry, entry.parent, "Explicit metadata", "",
                              "Arrow keys move", (640, 480), "board"),
            ])
            self.assertEqual(wild._asset_path(entry.parent, "token", "/token/wild-local/index.html"), entry)
            self.assertIsNone(wild._asset_path(entry.parent, "token", "/token/wild-local/%2e%2e/nested/Second/index.html"))
            self.assertIsNone(wild._asset_path(entry.parent, "token", "/wrong/wild-local/index.html"))
            outside = Path(scratch) / "outside.html"
            outside.write_text("<!doctype html>", encoding="utf-8")
            registry.write_text(json.dumps([{"entry": "../outside.html"}]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside"):
                wild.discover_games(root)

    @unittest.skipUnless(HAS_GGA, "official API 1.3 is supplied via GGA_ROOT")
    def test_injected_official_observations_use_grid_receipts_and_corpus_callback(self):
        from gga.protocol import Observation, tools
        from src.chimera_agent import ChimeraAgent

        size = (320, 240)

        def jpeg(light: int) -> bytes:
            image = Image.new("RGB", size, (light, light, light))
            pen = ImageDraw.Draw(image)
            pen.rectangle((26, 20, 114, 80), fill=(110, 204, 255))
            pen.rectangle((214, 168, 290, 227), fill=(200, 150, 51))
            with io.BytesIO() as file:
                image.save(file, "JPEG")
                return file.getvalue()

        still, changed = jpeg(18), jpeg(90)

        class Game:
            driver_error = None

            def __init__(self, case):
                self.case = case
                self.frame = 0
                self.commands = []
                self.receipt = {}
                self.stopped = False

            def initialize(self, settings):
                self.settings = settings

            def tools(self):
                return tools(*self.case.viewport)

            def get_observation(self):
                self.frame += 4
                if self.frame > 12:
                    raise AssertionError("runner advanced beyond the terminal grid")
                image = changed if self.frame == 12 else still
                return Observation(
                    image=image, elapsed_s=self.frame / 20, frame=self.frame,
                    info={"width": size[0], "height": size[1], "fps": 20, "grid_frames": 4,
                          "remaining_s": (12 - self.frame) / 20, "controls": "Click to aim."},
                    frames=[(self.frame / 20, image)],
                    held={"keys": [], "buttons": [], "pointer": None},
                    last_action=self.receipt,
                )

            def handle_tool(self, name, params):
                self.commands.append((self.frame, name, params))
                self.receipt = {"tool": name, "ok": True, "frame": self.frame + 4,
                                "received_frame": self.frame + 1, "wall_latency_s": .02}
                return self.receipt

            def stop(self):
                self.stopped = True

        def agent_factory(mode):
            agent = ChimeraAgent(enable_ocr=False, mode=mode)
            agent.bootstrap.active = False
            agent._gameplay_fallback_action = lambda obs, *_: (
                ("click", {"x": 72, "y": 54}, "probe") if obs.frame == 4 else ("skip", {}, "followup")
            )
            return agent

        case = wild.WildGame("injected", ROOT / "no-page.html", ROOT, viewport=size, family="arcade")
        game = Game(case)
        collection = wild.CorpusCollector(case.game_id, case.family, 11, "rule")
        outcome = wild.run_episode(case, frames=12, seed=11, game_factory=lambda _: game,
                                   agent_factory=agent_factory, capture=collection.add)
        self.assertTrue(outcome["ok"], outcome["error"])
        self.assertIsNone(outcome["capture_error"])
        self.assertEqual(game.settings, {"minutes": 12 / 1200})
        self.assertEqual([row[:2] for row in game.commands], [(4, "click"), (8, "skip")])
        self.assertTrue(game.stopped)
        self.assertEqual(outcome["frames_run"], 12)
        self.assertEqual(outcome["next_grid_hit_rate"], 1.0)
        self.assertEqual(outcome["action_effect_opportunities"], 1)
        self.assertEqual(outcome["action_effect_rate"], 1.0)
        self.assertAlmostEqual(outcome["unique_frame_ratio"], 2 / 3)
        self.assertEqual(outcome["bootstrap_state"], "CONFIRMED")
        self.assertEqual(len(collection.captures), 1)
        data = json.loads(collection.captures[0].request_json)
        self.assertEqual(data["stamp"]["frame"], 4)
        self.assertEqual(data["source_timestamp_s"], .2)
        self.assertEqual(len(data["crop_boxes"]), 2)
        self.assertEqual(collection.captures[0].image_jpeg, still)


if __name__ == "__main__":
    unittest.main()
