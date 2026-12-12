"""Exercise the evaluation gates without a browser, game assets or model server."""

import io
import json
import sys
import tempfile
import unittest
import urllib.request
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from PIL import Image

import evaluate


Action = namedtuple("Action", "tool params")


def jpeg(image):
    buf = io.BytesIO()
    image.save(buf, "JPEG")
    return buf.getvalue()


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        video = self.root / "recording.webm"
        video.write_bytes(b"fixture")
        self.game = Mock(reader=True, video=str(video), reading=None, best_value=51,
                         elapsed_s=0.2, render_stats={}, driver_error=None, wall_capped=None)
        self.game.get_score.return_value = 0.5
        self.game.get_observation.return_value = NS(frame=4, elapsed_s=0.2, info={},
                                                    image=jpeg(Image.linear_gradient("L")))
        self.agent = NS(solver=None, fallback=object())
        self.manager = NS(state="starting", ready=self.warmup)
        self.mod = NS(Agent=lambda: self.agent, MANAGER=self.manager,
                      FLASH_URL="http://fixture", SAMPLE_ROUTES=False)
        self.duration = 60.0
        self.now = 0.0
        self.reply = b'{"choices":[{"message":{"content":"tap left"}}]}'

    def request(self):
        req = urllib.request.Request(self.mod.FLASH_URL + "/v1/chat/completions", data=b"{}")
        with urllib.request.urlopen(req, timeout=1) as response:
            response.read()

    def warmup(self):
        if self.manager.state != "ready":
            self.request()
            self.request()
            self.manager.state = "ready"
        return True

    def episode(self, steps, *, model=True, decision_s=0.0, install_error=None):
        actions = iter(steps)

        def step(obs, tools):
            self.now += decision_s
            if model:
                self.request()
            tool, receipt = next(actions)
            self.game.handle_tool.return_value = receipt
            return Action(tool, {})

        def stop():
            self.game.elapsed_s = self.duration
            self.game.reading = {"value": 0, "state": "menu"}

        self.agent.step = step
        self.game.stop.side_effect = stop
        self.game.is_terminal.side_effect = lambda: self.game.handle_tool.call_count >= len(steps)
        args = NS(out=self.root / "out", pack_dir=self.root, harness_dir=self.root,
                  game="test", minutes=1.0, seed=42)
        modules = {
            "gga": NS(lockstep=NS(frames=lambda s: round(20 * s), FPS=20)),
            "gga.agent_worker": NS(DECISION_LIMIT_S=90.0),
            "gga.game": NS(Game=lambda *a, **kw: self.game),
            "gga.protocol": NS(Action=Action, EpisodeEnded=RuntimeError),
            "gga_practice.install": NS(install=Mock(side_effect=install_error)),
        }
        with (patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path.copy()),
              patch.object(evaluate, "time", NS(monotonic=lambda: self.now)),
              patch.object(evaluate, "_runtime_env"), patch.object(evaluate, "_import_agent", return_value=self.mod),
              patch.object(evaluate, "_published_sdk_sample", return_value=self.mod.SAMPLE_ROUTES),
              patch.object(urllib.request, "urlopen", side_effect=lambda *a, **kw: io.BytesIO(self.reply))):
            evaluate.run_eval(args)
        return json.loads((args.out / "RESULT.json").read_bytes())

    def test_install_failure_still_writes_result(self):
        r = self.episode([], install_error=RuntimeError("install failed"))
        self.assertIn("runtime_error", r["fail_reasons"])
        self.assertIn("install failed", r["error"])

    def test_warmup_and_one_skip_before_early_end(self):
        self.duration = 0.2
        r = self.episode([("skip", {"ok": True})], model=False)
        self.assertFalse(r["ok"])
        self.assertEqual(r["wire"]["responses"], 2)
        self.assertEqual(r["wire"]["play_requests"], 0)
        self.assertCountEqual(r["fail_reasons"], ["missing_model_response", "no_non_skip_accepted", "truncated"])

    def test_terminal_race_does_not_erase_replacement_or_peak(self):
        r = self.episode([("skip", {"ok": True}), ("press_key", {"ok": True, "replaced": {}}),
                          ("press_key", {"ok": False, "error": "episode is stopped"})])
        self.assertTrue(r["ok"], r["fail_reasons"])
        self.assertEqual((r["replaced"], r["refused"], r["protocol_errors"]), (1, 0, 0))
        self.assertEqual((r["successful_actions"], r["non_skip_accepted"]), (2, 1))
        self.assertEqual((r["raw_best"], r["raw_terminal"], r["elapsed_s"]), (51, 0, 60))
        self.assertEqual(r["first_frame"], {"frame": 4, "t": 0.2})
        self.game.get_score.assert_called_once()

    def test_refusal_and_wall_cap(self):
        self.game.render_stats = {"wall_capped_s": 59.95}
        r = self.episode([("press_key", {"ok": False, "error": "bad key"})])
        self.assertEqual(r["refused"], 1)
        self.assertCountEqual(r["fail_reasons"], ["protocol_errors", "no_non_skip_accepted", "truncated"])

    def test_same_tool_dropped_is_accepted_but_uncertain(self):
        dropped = [{"tool": "press_key", "code": "relaunch"}]
        r = self.episode([("press_key", {"ok": True, "dropped": dropped}), ("skip", {"ok": True})])
        self.assertEqual(r["fail_reasons"], ["no_confirmed_non_skip"])
        self.assertEqual((r["non_skip_accepted"], r["dropped"], r["refused"]), (1, 1, 0))

    def test_other_tool_drop_does_not_invalidate_new_action(self):
        dropped = [{"tool": "press_key", "code": "input_failed"}]
        r = self.episode([("press_key", {"ok": True, "dropped": dropped}),
                          ("move", {"ok": True, "dropped": dropped})])
        self.assertTrue(r["ok"], r["fail_reasons"])
        self.assertEqual((r["non_skip_accepted"], r["non_skip_unconfirmed"], r["dropped"]), (2, 1, 2))

    def test_late_decision_is_logged_but_not_sent(self):
        r = self.episode([("press_key", {"ok": True})], decision_s=90.001)
        self.assertFalse(r["ok"])
        self.assertIn("decision_timeout", r["fail_reasons"])
        self.assertEqual(r["decision_timeout"], dict(frame=4, step_s=90.001, limit_s=90.0))
        self.game.handle_tool.assert_not_called()

    def test_waiting_for_sdk_is_outside_decision_limit(self):
        def handle(*args):
            self.now += 10.0
            return {"ok": True}

        self.game.handle_tool.side_effect = handle
        r = self.episode([("press_key", {"ok": True})], decision_s=90.0)
        self.assertTrue(r["ok"], r["fail_reasons"])
        self.game.initialize.assert_called_once_with({"minutes": 1.0})

    def test_close_fallback_before_draining_coach_and_snapshot_after(self):
        convo = NS(abandoned=False)
        self.agent.solver = self.agent.fallback = NS(gemma=NS(convo=convo))
        self.mod.COACH_STATS = {"http_requests": 0}

        def shutdown(wait):
            self.assertTrue(wait and convo.abandoned)
            self.mod.COACH_STATS["http_requests"] += 1

        self.mod.BACKGROUND_COACH = NS(pool=NS(shutdown=shutdown))
        r = self.episode([("press_key", {"ok": True})])
        self.assertTrue(r["ok"], r["fail_reasons"])
        self.assertEqual(r["coach_stats"], {"http_requests": 1})

    def test_empty_model_message(self):
        self.reply = b'{"choices":[{"message":{"content":""}}]}'
        r = self.episode([("press_key", {"ok": True})])
        self.assertEqual(r["fail_reasons"], ["missing_model_response"])

    def test_all_skip_despite_full_duration_and_replies(self):
        r = self.episode([("skip", {"ok": True})])
        self.assertEqual(r["fail_reasons"], ["no_non_skip_accepted"])

    def test_blank_or_corrupt_frames_do_not_count_as_visible(self):
        (self.root / "blank.jpg").write_bytes(jpeg(Image.new("L", (64, 64))))
        (self.root / "bad.jpg").write_bytes(b"corrupt")
        self.assertFalse(evaluate._visible_frame(self.root))
        (self.root / "later.jpg").write_bytes(jpeg(Image.linear_gradient("L")))
        self.assertTrue(evaluate._visible_frame(self.root))

    def test_script_needs_no_server_or_reader(self):
        self.mod.SAMPLE_ROUTES = True
        self.agent.solver = object()
        self.game.reader = None
        r = self.episode([("press_key", {"ok": True})], model=False)
        self.assertTrue(r["ok"], r["fail_reasons"])
        self.assertEqual((r["solver_mode"], r["wire"]["requests"], r["score"]), ("sample", 0, None))
        self.game.get_score.assert_not_called()

    def test_sample_fallback_still_needs_model(self):
        self.mod.SAMPLE_ROUTES = True
        self.agent.solver = self.agent.fallback
        r = self.episode([("press_key", {"ok": True})], model=False)
        self.assertEqual(r["solver_mode"], "generic")
        self.assertEqual(r["fail_reasons"], ["missing_model_response"])
