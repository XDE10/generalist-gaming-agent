import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import evaluate
from export_agent import export_agent, source_sha256


class ExportTests(unittest.TestCase):
    def test_isolated_snapshots_and_legacy_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "renamed.py"
            player = entry.parent / "player"
            player.mkdir()
            entry.write_text("from player import a\nfrom player.a import value\n")
            (player / "a.py").write_text("from .b import value\n")
            dependency = player / "b.py"
            dependency.write_text("value = 1\n")
            source, digest = evaluate._agent_snapshot(entry)
            self.assertEqual(digest, source_sha256(entry))
            dependency.write_text("value = 2\n")
            self.assertNotEqual(digest, source_sha256(entry))
            paths = sys.path[:]
            first = evaluate._import_agent(entry, source)
            second = evaluate._import_agent(entry)
            self.assertEqual((first.value, second.a.value), (1, 2))
            self.assertEqual(sys.path, paths)
            entry.write_bytes(b"value = 'from player import a'\r\n")
            self.assertEqual(evaluate._agent_snapshot(entry), (entry.read_bytes(), evaluate._sha(entry)))

    def test_renamed_export_and_sample_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "candidate.py"
            digest = export_agent(evaluate.AGENT_PATH, entry)
            self.assertEqual(digest, source_sha256(evaluate.AGENT_PATH))
            self.assertEqual(evaluate._agent_snapshot(entry)[1], evaluate._sha(entry))
            with patch.dict(os.environ, GGA_SAMPLE_ROUTES="0", GGA_FLASH_URL="http://127.0.0.1:8111"):
                module = evaluate._import_agent(entry)
            self.assertFalse(module.SAMPLE_ROUTES)
            self.assertEqual(module.MANAGER.flash.url, "http://127.0.0.1:8111")
            module.FLASH_URL = "http://127.0.0.1:8222"
            self.assertEqual(module.BackendManager().flash.url, module.FLASH_URL)
            reference = entry.parent / "reference"
            reference.mkdir()
            shutil.copy(evaluate.ROOT / "reference/gga-agent-0-429.ipynb", reference)
            with patch.dict(os.environ, GGA_SAMPLE_ROUTES="1"):
                routed = evaluate._import_agent(entry).Agent()
            self.assertIs(routed._new_solver(SimpleNamespace(info={})), routed.fallback)
            sample = routed._new_solver(SimpleNamespace(info={"game_id": "off_line"}))
            self.assertEqual(type(sample).__module__.split(".")[-1], "off_line")


if __name__ == "__main__":
    unittest.main()
