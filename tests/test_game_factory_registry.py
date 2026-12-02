from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_game_factory_registry import build, ROOT


class Wave10RegistryTests(unittest.TestCase):
    def test_overlay_preserves_official_rows_and_writes_outside_data(self):
        official = {"comment": "official", "default_viewport": [1280, 720], "games": {
            "official_one": {"entry": "official/index.html", "published": True}
        }}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "games.json"
            output = Path(tmp) / "overlay.json"
            source.write_text(json.dumps(official), encoding="utf-8")
            result = build(source, output)
            merged = json.loads(result.read_text(encoding="utf-8"))
            self.assertEqual(merged["games"]["official_one"], official["games"]["official_one"])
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


if __name__ == "__main__":
    unittest.main()
