"""Read-only catalog and JavaScript contract checks for Forge S21–S30."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path

from src.game_forge.lockstep_adapter import load_forge_catalog, load_mutate_viewports


ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
FUNCTIONS = {
    "getScore", "getBestScore", "getPhase", "isDead", "getHealth", "getHeroPos", "getMetadata",
}
NETWORK = re.compile(
    r"https?://|//[^\s/]+\.[a-z]{2,}/|\b(?:fetch|import)\s*\(|"
    r"\b(?:XMLHttpRequest|WebSocket|EventSource|sendBeacon|RTCPeerConnection)\b|"
    r"@import\b|url\s*\(",
    re.IGNORECASE,
)


class InlineGame(HTMLParser):
    def __init__(self, html: str):
        super().__init__()
        self.title = ""
        self.scripts: list[str] = []
        self.canvas_count = 0
        self.resource_attrs: list[tuple[str, str, str | None]] = []
        self._tag = ""
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag in ("title", "script"):
            self._tag = tag
        if tag == "script":
            self.scripts.append("")
        if tag == "canvas":
            self.canvas_count += 1
        for name, value in attrs:
            if name in {"src", "srcset", "href", "poster", "data", "action"}:
                self.resource_attrs.append((tag, name, value))

    def handle_endtag(self, tag):
        if tag == self._tag:
            self._tag = ""

    def handle_data(self, data):
        if self._tag == "title":
            self.title += data
        elif self._tag == "script":
            self.scripts[-1] += data


# A VM exercises the shipped script and hooks without a browser or pixel rendering.
IDLE_CHECK = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const script = new vm.Script(input.source, {filename: input.name});
const noop = () => {};
const drawingCalls = "arc arcTo beginPath bezierCurveTo clearRect clip closePath fill fillRect fillText lineTo moveTo putImageData quadraticCurveTo rect restore rotate save scale stroke strokeRect strokeText translate";
function createCanvas() {
  const context = Object.fromEntries(drawingCalls.split(" ").map(name => [name, noop]));
  context.createLinearGradient = () => ({addColorStop: noop});
  context.createRadialGradient = context.createLinearGradient;
  context.createPattern = () => ({});
  context.createImageData = (w, h) => ({width: w, height: h, data: new Uint8ClampedArray(w * h * 4)});
  context.drawImage = noop;
  context.measureText = text => ({width: String(text).length * 8});
  return {getContext: () => context, addEventListener: noop};
}
function run(mutate, seed) {
  const canvas = createCanvas();
  const window = {addEventListener: noop};
  const math = Object.create(Math);
  math.random = () => { throw new Error("ambient randomness used despite explicit seed"); };
  let callbacks = [];
  script.runInNewContext({
    Math: math, URLSearchParams, window,
    location: {search: "?seed=" + seed + "&mutate=" + Number(mutate)},
    document: {getElementById: () => canvas, createElement: createCanvas},
    console: {log: noop, warn: noop, error: (...args) => { throw new Error(args.join(" ")); }},
    requestAnimationFrame: fn => callbacks.push(fn),
  }, {timeout: 1000});
  const bench = window.__GGA_BENCH__;
  for (const [name, hook] of Object.entries(bench)) assert.equal(typeof hook, "function", name);
  const phases = new Set();
  const sample = () => {
    const phase = bench.getPhase();
    assert.ok(["loading", "menu"].includes(phase), "idle unexpectedly entered " + phase);
    assert.equal(bench.getScore(), 0);
    assert.equal(bench.getBestScore(), 0);
    assert.equal(bench.isDead(), false);
    assert.ok(Number.isFinite(bench.getHealth()));
    assert.equal(bench.getHeroPos(), null);
    phases.add(phase);
  };
  sample();
  for (let frame = 1; frame <= 1200; frame++) {
    const thisFrame = callbacks;
    callbacks = [];
    assert.ok(thisFrame.length > 0, "animation loop stopped at frame " + frame);
    for (const callback of thisFrame) callback(frame * 50);
    sample();
  }
  assert.equal(bench.getPhase(), "menu");
  return {
    methods: Object.keys(bench), metadata: bench.getMetadata(),
    canvas: [canvas.width, canvas.height], phases: [...phases],
  };
}
process.stdout.write(JSON.stringify([run(false, 42), run(true, 913)]));
"""


def run_node(args: list[str], data: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [NODE, *args], input=data, capture_output=True, encoding="utf-8", timeout=20, check=False,
    )


class BlindspotHoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_forge_catalog("blindspot")
        cls.pages = {
            game_id: (ROOT / spec["entry"]).read_text(encoding="utf-8")
            for game_id, spec in cls.catalog.items()
        }
        cls.inline = {game_id: InlineGame(html) for game_id, html in cls.pages.items()}

    def test_catalog_is_separate_and_paths_scoring_and_assets_are_self_contained(self):
        self.assertEqual(
            {row.upper() for row in (name.split("_", 1)[0] for name in self.catalog)},
            {f"S{index}" for index in range(21, 31)},
        )
        self.assertEqual(len(self.catalog), 10)
        self.assertFalse(self.catalog.keys() & load_forge_catalog().keys())
        mutate = load_mutate_viewports(self.catalog, "blindspot")
        hashes = {hashlib.sha256(page.encode("utf-8")).digest() for page in self.pages.values()}
        self.assertEqual(len(hashes), len(self.catalog))
        for game_id, spec in self.catalog.items():
            with self.subTest(game=game_id):
                path = Path(spec["entry"])
                self.assertEqual(path.parts, ("games", game_id[0].upper() + game_id[1:], "index.html"))
                self.assertEqual({file.name for file in (ROOT / path).parent.iterdir()}, {"index.html"})
                self.assertEqual(self.inline[game_id].title, spec["title"])
                self.assertEqual(self.inline[game_id].canvas_count, 1)
                self.assertEqual(self.inline[game_id].resource_attrs, [])
                self.assertEqual(len(self.inline[game_id].scripts), 1)
                self.assertIsNone(NETWORK.search(self.pages[game_id]))
                self.assertTrue(spec["controls"].strip())
                self.assertNotEqual(spec["viewport"], mutate[game_id])
                score = spec["scoring"]
                self.assertEqual((score["metric"], score["direction"], score["floor"]), ("score", "maximize", 0))
                self.assertTrue(math.isfinite(score["reference"]) and score["reference"] > 0)

    @unittest.skipUnless(NODE, "Node.js is needed to check the inline JavaScript")
    def test_inline_javascript_syntax_in_parallel(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                game_id: pool.submit(run_node, ["--check", "-"], page.scripts[0])
                for game_id, page in self.inline.items()
            }
            for game_id, future in futures.items():
                with self.subTest(game=game_id):
                    result = future.result()
                    self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(NODE, "Node.js is needed to exercise the benchmark hooks in a VM")
    def test_all_twenty_idle_variants_have_exact_live_canvas_metadata_and_zero_scores(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                game_id: pool.submit(run_node, ["--eval", IDLE_CHECK], json.dumps({
                    "name": self.catalog[game_id]["entry"], "source": page.scripts[0],
                }))
                for game_id, page in self.inline.items()
            }
            for game_id, future in futures.items():
                spec = self.catalog[game_id]
                with self.subTest(game=game_id):
                    result = future.result()
                    self.assertEqual(result.returncode, 0, result.stderr)
                    base, mutated = json.loads(result.stdout)
                    for row, mutate, seed in ((base, False, 42), (mutated, True, 913)):
                        with self.subTest(mutate=mutate):
                            expected = spec["mutate_viewport"] if mutate else spec["viewport"]
                            self.assertEqual(set(row["methods"]), FUNCTIONS)
                            self.assertEqual(row["canvas"], expected)
                            self.assertEqual(row["metadata"], {
                                "id": game_id.split("_", 1)[0].upper(),
                                "title": spec["title"], "viewport": expected, "mutate": mutate, "seed": seed,
                            })


if __name__ == "__main__":
    unittest.main()
