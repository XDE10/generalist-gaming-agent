"""Forge scoring, driver boundaries, and packaged submission contracts."""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GGA_ROOT = Path(os.environ.get("GGA_ROOT", ROOT / "data")).resolve()
HAS_GGA = (GGA_ROOT / "gga" / "protocol.py").is_file()
for path in (ROOT, ROOT / "src", GGA_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.game_forge import lockstep_adapter as adapter
from src.game_forge import runner
from src.game_forge.lockstep_adapter import EpisodeResult, ForgeCase, load_forge_catalog, resolve_case_viewport

GGA_ONLY = unittest.skipUnless(HAS_GGA, "official GGA API 1.3 is supplied separately via GGA_ROOT")


class ForgeLockstepContractTests(unittest.TestCase):
    def test_catalog_and_frozen_case_sets(self) -> None:
        catalog = load_forge_catalog()
        self.assertEqual(len(catalog), 20)
        self.assertEqual(len(adapter.load_mutate_viewports(catalog)), 20)
        self.assertEqual(len(set(runner.EIGHT_CASES)), 8)
        self.assertEqual(len(set(runner.SLICE_CASES)), 10)
        for spec in catalog.values():
            self.assertGreaterEqual(resolve_case_viewport(spec, False, None)[0], 320)
            self.assertGreaterEqual(resolve_case_viewport(spec, True, None)[0], 320)

    def test_missing_mutate_viewport_cannot_fall_back_even_with_an_override(self) -> None:
        catalog = load_forge_catalog()
        spec = catalog["s03_keel"]
        with patch.object(adapter, "load_mutate_viewports", return_value={}):
            self.assertEqual(resolve_case_viewport(spec, False, None), [1600, 900])
            for override in (None, (1600, 900)):
                with self.subTest(override=override), self.assertRaisesRegex(ValueError, "missing mutate viewport"):
                    resolve_case_viewport(spec, True, override)
        manifest = json.loads((ROOT / "games" / "forge_holdout_mutate.json").read_text(encoding="utf-8"))
        del manifest["games"][0]["viewport"]
        with patch.object(Path, "read_text", return_value=json.dumps(manifest)):
            with self.assertRaisesRegex(ValueError, "mutate: expected"):
                adapter.load_mutate_viewports(catalog)

    def test_forge_rejects_unavailable_compiler_backends_before_loading_harness(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported Forge"):
            adapter.run_episode(ForgeCase("s03_keel", mode="compiler", compiler_backend="vlm"))
        with self.assertRaisesRegex(ValueError, "requires a replay cache"):
            adapter.run_episode(ForgeCase("s03_keel", mode="shadow", compiler_backend="replay"))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.main(["--modes", "compiler", "--compiler-backend", "replay"])

    def test_clean_checkout_visual_fixtures(self) -> None:
        directory = ROOT / "tests" / "fixtures" / "ggc_bench_sample"
        path = directory / "compile_requests_v1_5.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 5)
        self.assertEqual(len({row["image_sha256"] for row in rows}), 5)
        for row in rows:
            with self.subTest(row=row["image_path"]):
                self.assertEqual(row["schema_version"], "ggc_dsl_v1")
                png = (directory / row["image_path"]).resolve()
                self.assertTrue(png.is_relative_to(directory))
                self.assertEqual(hashlib.sha256(png.read_bytes()).hexdigest(), row["image_sha256"])
                with Image.open(png) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertGreater(min(image.size), 1)
                    self.assertLessEqual(max(image.size), 160)
                    image.verify()
                self.assertEqual(len(row["crop_boxes"]), 2)
                self.assertNotEqual(*row["crop_boxes"])
                for left, top, right, bottom in row["crop_boxes"]:
                    self.assertTrue(0 <= left < right <= 1 and 0 <= top < bottom <= 1)

    def test_notebook_visual_path_runs_with_cpu_stand_ins(self) -> None:
        from scripts.ggc_blackwell_bench import smoke_test

        self.assertEqual(smoke_test(), {
            "requests": 5, "visual_inputs_per_request": 3, "schema_valid": 5, "wrong_gpu_rejected": True,
            "cpu_buffer_residency_checked": True,
            "family_cpu_smoke_counts": {"gemma4": 5, "qwen3_5": 5, "qwen3_vl": 5},
        })

    def test_grid_metrics_include_unobserved_and_exclude_terminal(self) -> None:
        decisions = [
            {"source_frame": 4, "tool": "click", "receipt": {
                "tool": "click", "ok": True, "received_frame": 7, "frame": 8, "wall_latency_s": .125}},
            {"source_frame": 8, "tool": "skip", "receipt": {
                "tool": "skip", "ok": True, "received_frame": 13, "frame": 16, "wall_latency_s": .25}},
            {"source_frame": 16, "tool": "skip", "receipt": {
                "tool": "click", "ok": True, "received_frame": 17, "frame": 20}},
            {"source_frame": 20, "tool": "skip", "receipt": {"ok": False}},
        ]
        for decision in decisions:
            decision["step_ms"] = 5.0
        result = EpisodeResult("synthetic", False, 42, "rule", [320, 240], 24, "seed=42", {})
        result.decision_trace = decisions
        adapter._latencies(result, 4)
        self.assertEqual([row["status"] for row in result.grid_trace], [
            "hit", "late_or_wrong_grid", "unobserved", "missing_or_mismatched_receipt", "terminal",
        ])
        self.assertEqual(result.next_grid_hit_rate, 0.25)
        self.assertEqual(result.longest_missed_grid_streak, 3)
        self.assertAlmostEqual(result.p50_wall_latency_ms, 187.5)
        decisions[0]["agent_meta"] = {"validated_fallback": "invalid args"}
        self.assertEqual(adapter.summarize_grid(decisions, 24, 4)[0]["status"], "policy_fallback")

    @GGA_ONLY
    def test_paired_scoring_uses_independent_floors_and_worst_four(self) -> None:
        cases, rows = [], []
        for index in range(40):
            for mode in ("idle", "rule"):
                engine_id = f"game{index // 2}"
                case = ForgeCase(engine_id, bool(index % 2), 42, (320, 240), 1200, mode)
                cases.append(case)
                row = EpisodeResult(engine_id, case.mutate, 42, mode, [320, 240], 1200,
                                    "seed=42", {"direction": "maximize", "reference": 100, "floor": 0})
                row.ok = True
                row.raw_best = index if mode == "idle" else index + index / 2
                rows.append(row.to_dict())
        report = runner.paired_scores(rows, cases)
        self.assertTrue(report["complete"])
        self.assertEqual(report["valid_pairs"], 40)
        self.assertEqual(report["idle_mean"], 0)
        self.assertEqual(len(report["worst_10_percent_conditions"]), 4)
        self.assertAlmostEqual(report["worst_10_percent"], sum(i / 2 / (100 - i) for i in range(4)) / 4)
        missing = runner.paired_scores(rows[1:], cases)
        self.assertEqual(missing["valid_pairs"], 39)
        self.assertFalse(missing["complete"])
        self.assertIsNone(missing["worst_10_percent"])
        self.assertFalse(runner.paired_scores([rows[0], *rows], cases)["complete"])

        rows[3]["raw_best"] = 0
        self.assertEqual(runner.paired_scores(rows, cases)["raw_regressions"], 1)
        frozen = {runner._condition_key(row): {**row, "seed": 7, "raw_best": 0}
                  for row in rows if row["mode"] == "idle"}
        independent = runner.paired_scores(rows, cases, frozen)
        self.assertEqual(independent["calibration_method"], "frozen_idle_artifact")
        self.assertAlmostEqual(independent["worst_10_percent_conditions"][0]["delta"], -.01)
        self.assertEqual(independent["pairs"][0]["idle_floor_seed"], 7)

    @GGA_ONLY
    def test_scoring_cli_dispatches_80_unique_jobs_and_persists_40_pairs(self) -> None:
        def fake_pool(cases, workers):
            self.assertEqual(workers, 4)
            self.assertEqual(len(set(cases)), 80)
            self.assertTrue(all(case.episode_frames == 1200 and case.seed == 42 for case in cases))
            rows = []
            for case in cases:
                row = EpisodeResult(case.game_id, case.mutate, case.seed, case.mode,
                                    list(case.viewport), case.episode_frames, "fixture-query",
                                    {"direction": "maximize", "reference": 10, "floor": 0})
                row.ok = True
                row.raw_best = 1 if case.mode == "idle" else 2
                rows.append(row.to_dict())
            return rows

        scratch = Path(os.environ.get("GGA_TEST_TMP", tempfile.gettempdir()))
        with tempfile.TemporaryDirectory(prefix="forge-cli-", dir=scratch) as tmp:
            output = Path(tmp) / "report.json"
            args = ["--cases", "all", "--modes", "idle,rule", "--frames", "1200",
                    "--seed", "42", "--workers", "4", "--out", str(output)]
            with patch.object(runner, "_run_cases", side_effect=fake_pool), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(args), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["expected_episodes"], 80)
            self.assertEqual(report["paired"]["valid_pairs"], 40)
            self.assertAlmostEqual(report["paired"]["paired_mean_delta"], 1 / 9)
            self.assertEqual(report["provenance"]["command"][-len(args):], args)
            self.assertEqual(report["provenance"]["gga_api"], "1.3")

    @GGA_ONLY
    def test_blindspot_cli_is_separate_and_labels_cpu_compiler_arms(self) -> None:
        def fake_pool(cases, workers):
            self.assertEqual(len(set(cases)), 80)
            self.assertTrue(all(case.holdout == "blindspot" for case in cases))
            self.assertFalse(set(case.game_id for case in cases) & set(load_forge_catalog()))
            scores = {"idle": 0, "rule": 1, "shadow": 1, "compiler": 3}
            rows = []
            for case in cases:
                backend = case.compiler_backend if case.mode in {"shadow", "compiler"} else None
                row = EpisodeResult(case.game_id, case.mutate, case.seed, case.mode,
                                    list(case.viewport), case.episode_frames, "fixture-query",
                                    {"direction": "maximize", "reference": 10, "floor": 0},
                                    holdout=case.holdout, compiler_backend=backend)
                row.ok, row.raw_best = True, scores[case.mode]
                rows.append(row.to_dict())
            return rows

        scratch = Path(os.environ.get("GGA_TEST_TMP", tempfile.gettempdir()))
        with tempfile.TemporaryDirectory(prefix="forge-compiler-cli-", dir=scratch) as tmp:
            output = Path(tmp) / "report.json"
            args = ["--cases", "blindspot", "--modes", "idle,rule,shadow,compiler", "--out", str(output)]
            with patch.object(runner, "_run_cases", side_effect=fake_pool), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(args), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["selection"]["holdout"], "blindspot")
            self.assertEqual(report["selection"]["compiler_backend"], "heuristic")
            self.assertEqual(report["paired"]["valid_pairs"], 20)
            self.assertEqual(report["compiler_paired"]["valid_pairs"], 20)
            self.assertAlmostEqual(report["compiler_vs_rule"]["paired_mean_delta"], .2)
            self.assertTrue(all(row["compiler_backend"] == "heuristic"
                                for row in report["compiler_vs_rule"]["pairs"]))

    def test_truth_recorder_rejects_stale_document_clock_and_tracks_first_transition(self) -> None:
        class Page:
            raw_frame = 30
            phase = "menu"
            time_origin = 10.0

            async def evaluate(self, _js):
                return {"document_time_origin": self.time_origin, "document_frame": self.raw_frame,
                        "url": "http://game/?seed=42", "canvas_wh": [320, 240],
                        "canvas_css_wh": [320, 240], "viewport": [320, 240],
                        "phase": self.phase, "score": self.raw_frame, "best_score": self.raw_frame}

        page = Page()
        browser = SimpleNamespace(page=page, episode_frame=0)
        recorder = adapter._TruthRecorder(browser, [320, 240], 2)
        recorder.expected_url = "http://game/?seed=42"

        async def drive():
            await recorder.sample("pre")
            recorder.without_input(0)
            browser.episode_frame = 1
            page.raw_frame = 31
            await recorder.sample("pre")
            page.phase = "playing"
            await recorder.sample("post")
            browser.episode_frame = 2
            await recorder.sample("pre")  # wrong document frame, even though the phase is available

        asyncio.run(drive())
        result = EpisodeResult("synthetic", False, 42, "rule", [320, 240], 2, "seed=42", {})
        recorder.finish(result, 4)
        self.assertEqual(result.first_playing_frame, 1)
        self.assertEqual(result.handoff_trace[1]["truth_pre"]["phase"], "menu")
        self.assertEqual(result.handoff_trace[1]["truth_post"]["phase"], "playing")
        self.assertIsNone(result.raw_best)
        self.assertTrue(any("stale" in error for error in result.errors))
        self.assertTrue(any("missing same-document" in error for error in result.errors))

    @GGA_ONLY
    def test_episode_cleanup_after_configuration_failure_and_process_reuse(self) -> None:
        from gga import browser, game
        from playwright.async_api import BrowserType

        original = game.load_games, browser._serve_assets, BrowserType.launch
        keys = ("GGA_HEADLESS", "GGA_SEED", "GGA_GAMES_JSON", "GGA_PAGE_QUERY")
        cases = ((False, 17), (True, 43), (False, 19))
        with patch.dict(os.environ, {key: f"outside-{key}" for key in keys}):
            saved = [os.environ[key] for key in keys]

            def fail_after_configuration(*args):
                stack = args[0]
                real_game = configure(*args)
                stack.callback(real_game.stop)
                self.assertEqual(os.environ["GGA_SEED"], str(args[1].seed))
                self.assertEqual(real_game._browser.seed, args[1].seed)
                self.assertEqual(os.environ["GGA_GAMES_JSON"], saved[2])
                raise RuntimeError("injected after installing patches")

            configure = adapter._configure_game
            with patch.object(adapter, "_configure_game", side_effect=fail_after_configuration):
                for mutate, seed in cases:
                    with self.subTest(mutate=mutate, seed=seed):
                        result = adapter.run_episode(ForgeCase("s03_keel", mutate, seed, mode="idle"))
                        self.assertFalse(result.ok)
                        self.assertIn("injected", result.error)
                        self.assertEqual([os.environ[key] for key in keys], saved)
                        self.assertEqual((game.load_games, browser._serve_assets, BrowserType.launch), original)

    @GGA_ONLY
    def test_scoring_fails_closed_on_missing_or_invalid_endpoint(self) -> None:
        case = ForgeCase("s03_keel", seed=42, episode_frames=1, mode="idle")
        width, height = resolve_case_viewport(load_forge_catalog()[case.game_id], False, None)
        for error_kind in ("missing", "phase", "score", "viewport", "driver", "early"):
            with self.subTest(failure=error_kind):
                browser = SimpleNamespace(seed=42, episode_frame=0, _url="http://fixture/?seed=42")
                game = SimpleNamespace(
                    _browser=browser, driver_error="synthetic failure" if error_kind == "driver" else None,
                    initialize=lambda _config: None, stop=lambda: None,
                )

                async def samples(recorder):
                    recorder.expected_url = browser._url
                    raw = {"document_time_origin": 100.0, "document_frame": 50, "phase": "menu",
                           "viewport": [width, height], "canvas_wh": [width, height],
                           "canvas_css_wh": [width, height], "score": 0, "best_score": 0, "url": browser._url}

                    async def evaluate(_js):
                        return dict(raw)

                    browser.page = SimpleNamespace(evaluate=evaluate)
                    await recorder.sample("pre")
                    recorder.without_input(0)
                    browser.episode_frame = 0 if error_kind == "early" else 1
                    if error_kind in ("missing", "early"):
                        return
                    raw["document_frame"] += 1
                    if error_kind == "phase":
                        raw["phase"] = "incorrect"
                    elif error_kind == "score":
                        raw["best_score"] = float("inf")
                    elif error_kind == "viewport":
                        raw["canvas_wh"] = [width + 1, height]
                    await recorder.sample("pre")
                    recorder.without_input(1)

                def play(_game, _agent, _case, _result, recorder, _cadence):
                    asyncio.run(samples(recorder))

                with patch.object(adapter, "_configure_game", return_value=game), patch.object(
                        adapter._TruthRecorder, "install"), patch.object(adapter, "_play", side_effect=play):
                    result = adapter.run_episode(case)
                self.assertFalse(result.ok)
                self.assertTrue(result.errors)
                json.dumps(result.to_dict(), allow_nan=False)

    @GGA_ONLY
    def test_packaged_agent_runs_a_real_observation_through_the_official_loader(self) -> None:
        loader_root = GGA_ROOT / "kaggle_evaluation"
        self.assertTrue((loader_root / "gga" / "gga_inference_server.py").is_file())
        scratch = Path(os.environ.get("GGA_TEST_TMP", tempfile.gettempdir()))
        with tempfile.TemporaryDirectory(prefix="forge-loader-", dir=scratch) as tmp:
            working = Path(tmp) / "working"
            working.mkdir()
            shutil.copy2(ROOT / "submission" / "agent.py", working / "agent.py")
            shutil.copytree(ROOT / "src", working / "src", ignore=shutil.ignore_patterns("__pycache__"))
            smoke = """
import importlib.util, io, json, sys
from pathlib import Path
from PIL import Image
dataset, working = map(Path, sys.argv[1:])
path = dataset / 'kaggle_evaluation' / 'gga' / 'gga_inference_server.py'
sys.path.insert(0, str(dataset))
spec = importlib.util.spec_from_file_location('official_gga_inference_server', path)
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)
from gga.protocol import Action, Observation, tools, validate
agent = official._load_agent(working)
try:
    jpg = io.BytesIO()
    Image.new('RGB', (320, 240), (45, 22, 14)).save(jpg, 'JPEG')
    data = jpg.getvalue()
    obs = Observation(data, 0.2, {'width': 320, 'height': 240, 'fps': 20, 'grid_frames': 4,
        'remaining_s': 1.8, 'description': 'Follow the path.', 'controls': 'Press Space to start.'},
        [(0.2, data)], {'keys': [], 'buttons': [], 'pointer': None}, frame=4)
    action = agent.step(obs, tools(320, 240))
    assert isinstance(action, Action)
    assert Path(sys.modules['src.chimera_agent'].__file__).is_relative_to(working)
    validate(action.tool, action.params, 320, 240)
    print(json.dumps({'tool': action.tool, 'ocr_backend': agent.ocr.backend_name}))
finally:
    agent.ocr.close()
"""
            env = {
                **os.environ, "GGA_ROOT": str(GGA_ROOT), "TMP": tmp, "TEMP": tmp, "TMPDIR": tmp,
                "KAGGLE_KERNEL_RUN_TYPE": "Interactive",
            }
            process = subprocess.run(
                [sys.executable, "-I", "-B", "-W", "error", "-c", smoke, str(GGA_ROOT), str(working)],
                cwd=tmp, env=env, capture_output=True, text=True, encoding="utf-8", timeout=45,
            )
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        self.assertEqual(process.stderr, "")
        evidence = json.loads(process.stdout.strip().splitlines()[-1])
        self.assertTrue(evidence["tool"])
        self.assertTrue(evidence["ocr_backend"])

    @GGA_ONLY
    @unittest.skipUnless(os.environ.get("GGA_FORGE_BROWSER_SMOKE") == "1", "single-browser smoke opt-in")
    def test_real_browser_frame_boundary_and_exact_non_grid_cap(self) -> None:
        from gga.protocol import Action

        class Agent:
            def __init__(self, **_kwargs):
                self.ocr = SimpleNamespace(close=lambda: None)
                self.bootstrap = SimpleNamespace(active=True, bootstrap_uncertain=False)

            def step(self, obs, _tools):
                if obs.frame == 4:
                    self.assert_no_identity(obs)
                    return Action("press_key", {"key": "Space", "hold_ms": 50})
                if obs.frame >= 12:
                    self.bootstrap.active = False
                return Action("skip", {})

            @staticmethod
            def assert_no_identity(obs):
                assert not ({"game_id", "title", "genre"} & obs.info.keys())

        catalog = {"synthetic": {
            "entry": "tests/fixtures/forge/instant_phase.html", "viewport": [320, 240],
            "title": "Synthetic", "genre": "Test", "controls": "", "description": "",
            "scoring": {"direction": "maximize", "reference": 1000, "floor": 0},
        }}
        with patch.object(adapter, "load_forge_catalog", return_value=catalog), patch(
                "src.chimera_agent.ChimeraAgent", Agent):
            result = adapter.run_episode(ForgeCase("synthetic", seed=27, episode_frames=38))

        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.frames_run, 38)
        receipt = result.decision_trace[0]["receipt"]
        self.assertTrue(receipt["ok"], receipt)
        applied = receipt["frame"]
        self.assertEqual(applied, 8)
        self.assertEqual(result.handoff_trace[applied]["truth_pre"]["phase"], "menu")
        self.assertEqual(result.handoff_trace[applied]["truth_post"]["phase"], "playing")
        self.assertEqual(result.handoff_trace[applied + 1]["truth_pre"]["phase"], "playing")
        self.assertEqual(result.first_playing_frame, applied)
        self.assertEqual(result.first_terminal_frame, applied + 5)
        self.assertEqual(result.handoff_frame, 12)
        self.assertEqual(result.handoff_post_phases, {"+1": "gameover", "+3": "gameover", "+6": "gameover"})
        self.assertEqual(result.raw_best, 100 + 38 - applied)
        self.assertEqual(result.handoff_trace[-1]["truth_pre"]["episode_frame"], 38)


if __name__ == "__main__":
    unittest.main()
