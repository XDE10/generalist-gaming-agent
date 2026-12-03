"""CPU-only checks for the Kaggle submission preflight."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from scripts.verify_blackwell_preflight import ROOT, WILD_CATALOG, _scan_runtime, run_preflight


def _temporary_checkout():
    scratch = Path("D:/Codex/Artifacts") if os.name == "nt" else None
    return tempfile.TemporaryDirectory(prefix="wave12-blackwell-preflight-test-", dir=scratch)


def _scan_fixture(root: Path, runtime: str, *, submission: bool = False):
    catalogs = {
        "data/games.json": {"practice_game": {"title": "Practice Game"}},
        "games/forge_games.json": {"s21_survivor_draft": {"title": "Survivor Draft"}},
        WILD_CATALOG: {"radius_raid": {"title": "Radius Raid"}},
    }
    for name, games in catalogs.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"games": games}), encoding="utf-8")
    for name in ("src/example.py", "submission/agent.py"):
        path = root / name
        path.parent.mkdir()
        path.write_text(runtime if name.startswith("submission/") == submission else "pass\n", encoding="utf-8")
    return _scan_runtime(root, ())


class BlackwellPreflightTests(unittest.TestCase):
    def test_live_repository_passes_all_five_gates(self):
        gates = run_preflight(ROOT)
        self.assertEqual(len(gates), 5)
        self.assertEqual({gate.name: gate.issues for gate in gates if not gate.passed}, {})

    def test_rejects_hardcoded_game_id(self):
        with _temporary_checkout() as temporary:
            games, network = _scan_fixture(Path(temporary), 'policy = "s21_survivor_draft"\n')
        self.assertFalse(games.passed)
        self.assertEqual(games.issues, ("src/example.py:1: catalog game 's21_survivor_draft'",))
        self.assertTrue(network.passed, network.issues)

    def test_rejects_requests_get_in_submission(self):
        with _temporary_checkout() as temporary:
            games, network = _scan_fixture(
                Path(temporary), 'import requests\nrequests.get("https://example.com/model.bin")\n', submission=True,
            )
        self.assertTrue(games.passed, games.issues)
        self.assertFalse(network.passed)
        self.assertEqual(len(network.issues), 2)
        self.assertIn("submission/agent.py:2: HTTP client call requests.get", network.issues)
        self.assertIn("submission/agent.py:2: external HTTP URL with authority 'https://example.com'", network.issues)

    def test_game_titles_and_joined_literals_match(self):
        with _temporary_checkout() as temporary:
            games, network = _scan_fixture(Path(temporary), 'labels = ["See RADIUS RAID", "s21_" + "survivor_draft"]\n')
        self.assertEqual(games.issues, (
            "src/example.py:1: catalog game 'radius raid'",
            "src/example.py:1: catalog game 's21_survivor_draft'",
        ))
        self.assertTrue(network.passed, network.issues)

    def test_literal_url_without_http_client_is_rejected(self):
        with _temporary_checkout() as temporary:
            _, network = _scan_fixture(Path(temporary), 'endpoint = "https://" + "example.com/file"\n')
        self.assertEqual(network.issues, ("src/example.py:1: external HTTP URL with authority 'https://example.com'",))

    def test_aliased_http_clients_without_a_literal_url_are_rejected(self):
        source = """from urllib.request import urlopen as fetch
import http.client as client
import requests as rq
fetch(endpoint)
client.HTTPSConnection(host)
rq.post(endpoint)
"""
        with _temporary_checkout() as temporary:
            _, network = _scan_fixture(Path(temporary), source)
        self.assertEqual(network.issues, (
            "src/example.py:4: HTTP client call urllib.request.urlopen",
            "src/example.py:5: HTTP client call http.client.HTTPSConnection",
            "src/example.py:6: HTTP client call requests.post",
        ))

    def test_loopback_statically_disabled_calls_and_queue_get_are_allowed(self):
        source = """from typing import TYPE_CHECKING
from urllib.request import urlopen
if TYPE_CHECKING:
    urlopen(endpoint)
if False:
    urlopen(endpoint)
local = f"http://127.0.0.1:{port}/data"
def receive(requests):
    return requests.get()
"""
        with _temporary_checkout() as temporary:
            _, network = _scan_fixture(Path(temporary), source)
        self.assertTrue(network.passed, network.issues)


if __name__ == "__main__":
    unittest.main()
