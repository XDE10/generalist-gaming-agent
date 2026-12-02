"""CPU-only checks for Forge modal sampling and isolated Blackwell reporting."""
from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from scripts.ggc_blackwell_bench import check_corpus, read_calibration_manifest
from src.game_forge.wild_corpus import (
    CALIBRATION_MANIFEST, DIALOGUE_MODAL, FORGE_MODAL_POOL, FORMAL_MANIFEST, WILD_POOL,
    CorpusCollector, classify_forge_modal, export_corpus, merge_modal_corpus,
)
from src.ocr_helper import OCRBox
from tests.test_wild_js13k_and_corpus import _request, _scratch


def _box(label: str, x: float, y: float, confidence: float = .94) -> OCRBox:
    return OCRBox(label, confidence, x, y, .12, .03)


def _choice_boxes() -> list[OCRBox]:
    return [_box("Choose a reward", .50, .23), _box("Health", .23, .51),
            _box("Energy", .52, .51), _box("Shield", .77, .51)]


class ForgeModalCorpusTests(unittest.TestCase):
    def test_semantic_ui_classification_requires_observed_cues(self):
        cases = (
            ("choice_panel", "playing", _choice_boxes()),
            ("multi_page_dialogue", "menu", [_box("Page 1 / 3", .42, .30), _box("Next", .72, .72)]),
            ("card_hand", "playing", [_box("End Turn", .73, .75), _box("Draw 5", .27, .74),
                                      _box("Energy 3", .51, .72)]),
            ("shop_panel", "playing", [_box("Shop", .55, .23), _box("Scroll", .62, .35),
                                       _box("Item", .56, .47), _box("Owned", .62, .59), _box("Cost", .52, .71)]),
        )
        for expected, phase, boxes in cases:
            with self.subTest(expected=expected):
                self.assertEqual(classify_forge_modal(_request(1), source_phase=phase, boxes=boxes)[0], expected)
                self.assertIsNone(classify_forge_modal(_request(1), source_phase="loading", boxes=boxes))
                self.assertIsNone(classify_forge_modal(
                    _request(1), source_phase=phase, boxes=[replace(box, conf=.49) for box in boxes],
                ))

    def test_icon_navigation_requires_foreground_symbols_and_menu_phase(self):
        image = np.zeros((144, 192, 3), dtype=np.uint8)
        for x in (56, 91, 126):
            cv2.circle(image, (x, 49), 6, (242, 212, 180), 2)
        brief = replace(_request(1), brief_description="This menu uses icon-only navigation.")
        proof = classify_forge_modal(brief, source_phase="menu", boxes=[], image=image)
        self.assertEqual(proof[0], "icon_navigation")
        self.assertIsNone(classify_forge_modal(brief, source_phase="playing", boxes=[], image=image))
        self.assertIsNone(classify_forge_modal(brief, source_phase="menu", boxes=[], image=np.zeros_like(image)))

    def test_merge_preserves_wild_split_and_benchmark_separates_pools(self):
        wild = CorpusCollector("wild-sample", "platform", 42, "rule", max_candidates=400)
        forge = [CorpusCollector(f"forge-{catalog}", "choice", 42, "rule", max_candidates=70,
                                 source_pool=FORGE_MODAL_POOL, source_catalog=catalog, mutate=False)
                 for catalog in ("main", "blindspot")]
        wild_categories = ("menu_ambiguity", "continuous_action", "static_board", "low_contrast_icon_only")
        for index in range(1, 332):
            self.assertTrue(wild.add(_request(index, wild_categories[index % len(wild_categories)])))
        for index in range(332, 398):
            self.assertTrue(forge[index % 2].add_forge_modal(_request(index), source_phase="playing",
                                                          boxes=_choice_boxes(), image=None))
        # Even a different source game with the same decoded screenshot is excluded.
        self.assertTrue(forge[0].add_forge_modal(_request(401, jpeg=_request(1).image_jpeg), source_phase="playing",
                                                boxes=_choice_boxes(), image=None))
        with _scratch() as temp:
            root = Path(temp)
            wild_dir, out = root / "wild", root / "merged"
            forge_dirs = (root / "forge-main", root / "forge-blindspot")
            export_corpus(wild.captures, wild_dir, limit=320, workers=4)
            for collector, folder in zip(forge, forge_dirs, strict=True):
                report = export_corpus(collector.captures, folder, limit=40)
                self.assertIsNone(report["calibration_manifest"])
            result = merge_modal_corpus(wild_dir, forge_dirs, out)
            self.assertEqual((result["written"], result["dialogue_modal"], result["calibration_written"]), (380, 60, 11))
            self.assertTrue(result["target_met"])
            preflight = check_corpus(out)
            self.assertEqual(preflight["scenario_counts_by_source_pool"][FORGE_MODAL_POOL], {DIALOGUE_MODAL: 60})
            self.assertEqual(sum(preflight["scenario_counts_by_source_pool"][WILD_POOL].values()), 320)
            formal = [json.loads(line) for line in (out / FORMAL_MANIFEST).read_text(encoding="utf-8").splitlines()]
            calibration = read_calibration_manifest(out / CALIBRATION_MANIFEST, formal)
            self.assertEqual({row["source_pool"] for row in calibration}, {WILD_POOL})
            forge_rows = [row for row in formal if row["source_pool"] == FORGE_MODAL_POOL]
            self.assertTrue(all(row["capture"]["evaluation_only"] for row in forge_rows))
            self.assertEqual({row["capture"]["source_forge_catalog"] for row in forge_rows}, {"main", "blindspot"})
            self.assertEqual(len({row["capture"]["pixel_sha256"] for row in formal + calibration}), 391)

    def test_merge_rejects_relabeling_wild_photos_as_forge(self):
        wild = CorpusCollector("wild-sample", "platform", 42, "rule")
        for index in range(20):
            wild.add(_request(index))
        with _scratch() as temp:
            root = Path(temp)
            wild_dir, fake_forge_dir = root / "wild", root / "fake-forge"
            export_corpus(wild.captures, wild_dir, limit=4)
            fake_forge_dir.mkdir()
            row = json.loads((wild_dir / FORMAL_MANIFEST).read_text(encoding="utf-8").splitlines()[0])
            row.update(source_pool=FORGE_MODAL_POOL, category=DIALOGUE_MODAL)
            (fake_forge_dir / FORMAL_MANIFEST).write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unexpected source pool"):
                merge_modal_corpus(wild_dir, [fake_forge_dir], root / "merged", minimum=1)
            duplicate = CorpusCollector("different-game", "choice", 43, "rule", source_pool=FORGE_MODAL_POOL,
                                        source_catalog="main", mutate=False)
            encoded = next(cap.image_jpeg for cap in wild.captures if cap.source_sha256 == row["capture"]["source_sha256"])
            request = _request(100, jpeg=encoded)
            self.assertTrue(duplicate.add_forge_modal(request, source_phase="playing", boxes=_choice_boxes(), image=None))
            export_corpus(duplicate.captures, fake_forge_dir, limit=1)
            with self.assertRaisesRegex(ValueError, "Only 0 distinct Forge dialogue_modal captures"):
                merge_modal_corpus(wild_dir, [fake_forge_dir], root / "merged", minimum=1)


if __name__ == "__main__":
    unittest.main()
