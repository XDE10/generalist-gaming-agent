from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.build_game_factory_registry import build, ROOT


class Wave10RegistryTests(unittest.TestCase):
    def test_overlay_preserves_official_rows_and_writes_outside_data(self):
        official = {"comment": "official", "default_viewport": [1280, 720],
                    "default_minutes": 7, "schema_version": "official-v1",
                    "future_metadata": {"keep": [1, 2]}, "games": {
            "official_one": {"entry": "official/index.html", "published": True}
        }}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "games.json"
            output = Path(tmp) / "overlay.json"
            source.write_text(json.dumps(official), encoding="utf-8")
            result = build(source, output)
            merged = json.loads(result.read_text(encoding="utf-8"))
            self.assertEqual(merged["games"]["official_one"], official["games"]["official_one"])
            for name in ("default_viewport", "default_minutes", "schema_version", "future_metadata"):
                self.assertEqual(merged[name], official[name])
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), official)
            self.assertEqual(len([k for k in merged["games"] if k.startswith("w10_") or k.startswith("s3")]), 5)
            self.assertTrue(all(row["published"] is False for key, row in merged["games"].items()
                                if row.get("factory_source") == "wave10"))
            self.assertFalse(result.resolve().is_relative_to((ROOT / "data").resolve()))

    def test_rejects_output_inside_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "games.json"
            source.write_text(json.dumps({"games": {}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside official data"):
                build(source, ROOT / "data" / "forbidden-wave10.json")

    def test_rejects_overwriting_source_and_id_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "games.json"
            official = {"games": {"w10_pulse": {"entry": "original.html"}}}
            source.write_text(json.dumps(official), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overwrite official registry"):
                build(source, source)
            with self.assertRaisesRegex(ValueError, "IDs collide"):
                build(source, Path(tmp) / "overlay.json")
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), official)

    def test_rejects_unsafe_or_missing_game_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "games.json"
            manifest = Path(tmp) / "wave.json"
            output = Path(tmp) / "overlay.json"
            source.write_text(json.dumps({"games": {}}), encoding="utf-8")
            for entry in ("/games/S31_tidegrid/index.html", "games/../game_factory/catalog.csv",
                          "games\\S31_tidegrid\\index.html", "games/missing/index.html"):
                with self.subTest(entry=entry):
                    manifest.write_text(json.dumps({"games": {"unsafe": {"entry": entry}}}), encoding="utf-8")
                    with patch("scripts.build_game_factory_registry.WAVE10", manifest):
                        with self.assertRaisesRegex(ValueError, "under games/"):
                            build(source, output)
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

