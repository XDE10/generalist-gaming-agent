"""Phase 0 Track A regression tests: 8-case bootstrap boundaries, stale OCR Futures,
post-validation ledger intent, and external-ledger reload cleanup."""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GGA_ROOT = Path(os.environ.get("GGA_ROOT", ROOT / "data")).resolve()
HAS_GGA = (GGA_ROOT / "gga" / "protocol.py").is_file()
for p in (str(ROOT), str(ROOT / "src"), str(GGA_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.action_ledger import ActionLedger
from src.chimera_agent import ChimeraAgent
from src.game_lifecycle import LifecycleState
from src.neural_virtual_mod import NeuralVirtualMod
from src.ocr_helper import OCRBox, OCRStamp, OfflineOCRHelper
from src.ui_bootstrap import UIBootstrapEngine


def _encode_jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    assert ok
    return buf.tobytes()


def _verdict(tool: str, target: int, received: int) -> dict:
    return {"tool": tool, "ok": True, "frame": target, "received_frame": received}


def _observation(frame: int, image: bytes, *, strip=None, last_action=None, history=(), controls=""):
    return SimpleNamespace(
        image=image, elapsed_s=frame / 20, frame=frame,
        info={"width": 320, "height": 180, "fps": 20, "grid_frames": 4, "controls": controls},
        frames=list(strip) if strip is not None else [(frame / 20, image)],
        held={"keys": ["ArrowRight"], "buttons": [], "pointer": None},
        program=[], last_action=last_action or {}, history=list(history),
    )


class BootstrapAndLedgerHandoffTests(unittest.TestCase):
    def test_s03_multiline_cast_off_ocr_merges_and_outranks_visual(self) -> None:
        boot = UIBootstrapEngine()
        img = np.full((180, 320, 3), 24, dtype=np.uint8)
        # Background decoy contour far from button
        cv2.rectangle(img, (20, 20), (100, 70), (220, 220, 220), 2)
        ocr_boxes = [
            OCRBox(text="CAST", conf=0.98, cx=0.50, cy=0.58, w=0.08, h=0.04),
            OCRBox(text="OFF", conf=0.97, cx=0.50, cy=0.63, w=0.07, h=0.04),
        ]
        cands = boot.build_candidates(
            "Click CAST OFF. Arrow keys push the hull; it coasts.",
            img,
            1600,
            900,
            ocr_boxes=ocr_boxes,
        )
        self.assertTrue(cands)
        self.assertEqual(cands[0].tool, "click")
        self.assertEqual(cands[0].source, "ocr_brief:CAST OFF")
        self.assertAlmostEqual(cands[0].params["x"], 800, delta=10)
        self.assertAlmostEqual(cands[0].params["y"], int(0.605 * 900), delta=25)

    def test_s03_native_roi_recovers_line_missed_by_full_scene_ocr(self):
        view = np.full((640, 640, 3), 24, dtype=np.uint8)
        cv2.circle(view, (320, 397), 54, (140, 140, 140), 2)
        cv2.putText(view, "CAST", (293, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)
        cv2.putText(view, "OFF", (302, 411), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)
        helper = OfflineOCRHelper()
        self.addCleanup(helper.close)
        helper._engine = object()
        helper._init_attempted = True

        def recognize(decoded):
            if decoded.shape[:2] == (640, 640):
                return [OCRBox("CAST", 0.95, 0.5, 0.598, 0.085, 0.025)]
            self.assertEqual(decoded.shape[:2], (256, 256))
            self.assertGreater(decoded[139:158, 100:155].max(), 200)
            return [OCRBox("OFF", 0.99, 0.50, 0.59, 0.16, 0.06)]

        helper._run_engine_raw = recognize
        boxes = helper._detect_jpeg_bytes(_encode_jpeg(view), reduced=2, roi=(0.30, 0.40, 0.70, 0.80))
        candidates = UIBootstrapEngine().build_candidates(
            "Click CAST OFF. Arrow keys push the hull.", view[::4, ::4], 640, 640, ocr_boxes=boxes,
        )
        self.assertEqual(candidates[0].source, "ocr_brief:CAST OFF")
        self.assertAlmostEqual(candidates[0].params["y"], 395, delta=10)

    def test_s17_loading_to_menu_resets_menu_epoch_and_uses_fresh_screen_key(self) -> None:
        boot = UIBootstrapEngine()
        loading_img = np.full((180, 240, 3), 10, dtype=np.uint8)
        menu_img = np.full((180, 240, 3), 28, dtype=np.uint8)
        cv2.putText(menu_img, "PRESS J", (50, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)

        # Turn 0: loading bar
        act0 = boot.step(
            loading_img,
            "After the loading bar, press F to start and to catch.",
            960,
            720,
            0.0,
            False,
            0.2,
            ocr_boxes=[OCRBox("LOADING...", 0.99, 0.5, 0.5, 0.2, 0.05)],
            frame=4,
            ocr_fresh=True,
            ocr_source_frame=4,
        )
        self.assertIsNotNone(act0)
        self.assertEqual(act0[2], "loading_guard")
        old_gen = boot.menu_generation

        # Turn 1: loading -> menu transition MUST settle & advance menu_generation (NOT press F!)
        act1 = boot.step(
            menu_img,
            "After the loading bar, press F to start and to catch.",
            960,
            720,
            0.15,
            True,
            0.4,
            ocr_boxes=[],
            frame=8,
            ocr_fresh=False,
        )
        self.assertIsNotNone(act1)
        self.assertEqual(act1[2], "loading_to_menu_settle")
        self.assertEqual(boot.menu_generation, old_gen + 1)
        self.assertTrue(boot.active)

        # Turn 2: fresh OCR from new menu reports PRESS J -> must press J, overriding stale brief F!
        act2 = boot.step(
            menu_img,
            "After the loading bar, press F to start and to catch.",
            960,
            720,
            0.0,
            False,
            0.6,
            ocr_boxes=[OCRBox("PRESS J", 0.99, 0.5, 0.5, 0.2, 0.06)],
            frame=12,
            ocr_fresh=True,
            ocr_source_frame=12,
        )
        self.assertIsNotNone(act2)
        self.assertEqual(act2[0], "press_key")
        self.assertEqual(act2[1]["key"], "j")
        self.assertEqual(act2[2], "bootstrap:ocr_screen_key:j")
        applied = boot.step(menu_img, "", 960, 720, 0.0, False, 0.8, last_action=_verdict("press_key", 16, 13), frame=16)
        self.assertEqual(applied[2], "verify_transition")
        playing = np.full_like(menu_img, 35)
        cv2.circle(playing, (120, 70), 20, (240, 150, 70), -1)
        cv2.putText(playing, "0  5", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 2)
        handoff = boot.step(
            playing, "", 960, 720, 0.005, True, 1.2, frame=24,
            ocr_boxes=[OCRBox("0 5", 0.92, 0.07, 0.07, 0.09, 0.06)], ocr_source_frame=20,
        )
        self.assertIsNone(handoff)
        self.assertEqual(boot.handoff_trace[-1]["applied_frame"], 16)

    def _start_static(self):
        boot = UIBootstrapEngine()
        menu = np.full((180, 320, 3), 22, dtype=np.uint8)
        cv2.rectangle(menu, (240, 130), (305, 165), (210, 210, 210), -1)

        play = np.full((180, 320, 3), 22, dtype=np.uint8)
        # Button vanished; quiet static maze grid appeared
        for gx in range(40, 220, 24):
            cv2.line(play, (gx, 30), (gx, 150), (140, 140, 140), 1)
        cv2.putText(play, "SCORE 0", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 2)

        ocr_menu = [OCRBox("ENTER", 0.99, 0.85, 0.82, 0.14, 0.10)]
        a0 = boot.step(menu, "Click the ENTER rune at the lower right.", 1280, 720, 0.0, False, 0.2, ocr_boxes=ocr_menu, frame=4, ocr_source_frame=4)
        self.assertIsNotNone(a0)
        self.assertEqual(a0[0], "click")
        return boot, menu, play

    def _static_step(self, boot, image, frame, text="SCORE 0", *, source=None, verdict=None):
        ocr = [OCRBox(text, 0.95, 0.10, 0.08, 0.18, 0.09)] if text else []
        return boot.step(
            image, "Click the ENTER rune at the lower right.", 1280, 720, 0.0, False, frame / 20,
            ocr_boxes=ocr, frame=frame, ocr_source_frame=frame if source is None else source, last_action=verdict,
        )

    def test_static_gameplay_needs_distinct_current_pixels_applied_grid_and_fresh_hud(self) -> None:
        boot, menu, play = self._start_static()
        # Even a gameplay-like screenshot at the effect grid is pre-input evidence.
        self.assertEqual(self._static_step(boot, play, 8, verdict=_verdict("click", 8, 5))[2], "verify_transition")
        self.assertEqual(self._static_step(boot, play, 12, source=8)[2], "verify_transition")
        self.assertIsNone(self._static_step(boot, play, 16, source=12))
        self.assertFalse(boot.active)
        self.assertFalse(boot.bootstrap_uncertain)
        self.assertEqual(boot.attempt_idx, 1)

    def test_static_negative_mirrors(self):
        for scenario in ("identical pixel miss", "missing receipt", "wrong tool", "settings", "gameover"):
            with self.subTest(scenario=scenario):
                boot, menu, play = self._start_static()
                verdict = _verdict("click", 8, 5)
                if scenario == "wrong tool":
                    verdict = _verdict("skip", 8, 5)
                if scenario == "missing receipt":
                    verdict = None
                self._static_step(boot, menu, 8, "ENTER", verdict=verdict)
                image = menu if scenario == "identical pixel miss" else play
                text = {
                    "identical pixel miss": "",
                    "settings": "SETTINGS",
                    "gameover": "GAME OVER",
                }.get(scenario, "SCORE 0")
                for frame in (12, 16, 20):
                    action = self._static_step(boot, image, frame, text)
                    if action is not None:
                        self.assertEqual(action[0], "skip")
                self.assertFalse(any(item["state"] == "CONFIRMED" for item in boot.handoff_trace))
                if scenario == "gameover":
                    self.assertTrue(boot.reentry_mode)
                if scenario in ("settings", "gameover"):
                    self.assertEqual(boot.attempt_idx, 0 if scenario == "gameover" else 1)

    def test_late_matching_click_receipt_anchors_to_effective_grid(self):
        boot, menu, play = self._start_static()
        self.assertEqual(self._static_step(boot, menu, 12, "ENTER", verdict=_verdict("click", 12, 9))[2], "verify_transition")
        self.assertEqual(self._static_step(boot, play, 16, source=12)[2], "verify_transition")
        self.assertIsNone(self._static_step(boot, play, 20, source=16))
        self.assertEqual(boot.handoff_trace[-1]["applied_frame"], 12)

    def test_textless_playfield_confirms_only_after_consecutive_post_input_motion(self):
        menu = np.full((160, 240, 3), 24, dtype=np.uint8)
        cv2.rectangle(menu, (72, 60), (168, 99), (180, 180, 180), 2)
        cv2.circle(menu, (120, 81), 14, (210, 210, 210), -1)
        field = np.full_like(menu, 24)
        cv2.line(field, (20, 122), (218, 55), (60, 205, 80), 3)

        for variant in ("qualifying motion", "no receipt", "whole screen flash", "fade", "edge motion"):
            with self.subTest(variant=variant):
                boot = UIBootstrapEngine()
                intro = boot.step(menu, "Press any key to begin.", 240, 160, 0, False, .2, frame=4)
                self.assertEqual(intro[0], "press_key")
                ack = None if variant == "no receipt" else _verdict("press_key", 8, 5)
                boot.step(menu, "", 240, 160, 0, False, .4, last_action=ack, frame=8)
                for index, frame in enumerate((12, 16, 20)):
                    picture = field.copy()
                    if variant == "whole screen flash":
                        picture[:] = 45 + index * 65
                    elif variant == "fade":
                        picture = cv2.convertScaleAbs(field, alpha=.2 + index * .5)
                    else:
                        y = 82 if variant != "edge motion" else 4
                        cv2.circle(picture, (88 + index * 22, y), 7, (245, 245, 245), -1)
                    result = boot.step(picture, "", 240, 160, .045, False, frame / 20, frame=frame)
                    if frame < 20 or variant != "qualifying motion":
                        self.assertEqual(result[0], "skip")
                if variant == "qualifying motion":
                    self.assertIsNone(result)
                    self.assertEqual(boot.handoff_trace[-1]["gameplay_signal"], "post_action_dynamics")
                    self.assertEqual(boot.handoff_trace[-1]["applied_frame"], 8)
                else:
                    self.assertFalse(any(event["state"] == "CONFIRMED" for event in boot.handoff_trace))

    def test_static_board_uses_non_hud_structure_and_three_grid_ocr_window(self):
        for source, expected in ((12, True), (8, False), (11, False)):
            with self.subTest(source=source):
                boot, menu, board = self._start_static()
                board[:] = 22
                for x in range(44, 290, 24):
                    cv2.line(board, (x, 45), (x, 140), (165, 165, 165), 2)
                for y in range(45, 141, 16):
                    cv2.line(board, (44, y), (286, y), (165, 165, 165), 2)
                self._static_step(boot, menu, 8, "ENTER", verdict=_verdict("click", 8, 5))
                for frame in (12, 16, 20):
                    result = boot.step(board, "", 1280, 720, 0, True, frame / 20, frame=frame)
                    self.assertEqual(result[0], "skip")
                result = boot.step(
                    board, "", 1280, 720, 0, False, 1.2, frame=24,
                    ocr_boxes=[OCRBox("BOARD", .95, .5, .45, .12, .09)], ocr_source_frame=source,
                )
                if expected:
                    self.assertIsNone(result)
                    self.assertEqual(boot.handoff_trace[-1]["gameplay_signal"], "static_board_transition")
                else:
                    self.assertTrue(boot.active)

    def test_right_top_and_bottom_hud_geometry_without_recognized_text(self):
        for y in (21, 166):
            with self.subTest(y=y):
                boot, menu, board = self._start_static()
                board[:] = 22
                cv2.rectangle(board, (36, 48), (225, 122), (170, 170, 170), -1)
                cv2.putText(board, "09", (245 if y < 100 else 122, y), cv2.FONT_HERSHEY_SIMPLEX,
                            .62, (240, 240, 240), 2)
                self._static_step(boot, menu, 8, "ENTER", verdict=_verdict("click", 8, 5))
                result = self._static_step(boot, board, 12, "", source=12)
                self.assertIsNone(result)
                self.assertEqual(boot.handoff_trace[-1]["gameplay_signal"], "new_hud_geometry")

    def test_corner_help_allows_novel_hud_but_centered_panel_and_terminal_block(self):
        heading = {
            "corner help": OCRBox("HELP", .99, .96, .85, .07, .03),
            "centered settings": OCRBox("SETTINGS", .95, .52, .42, .17, .05),
            "terminal": OCRBox("GAME OVER", .97, .52, .42, .19, .05),
        }
        for case, label in heading.items():
            with self.subTest(case=case):
                boot, menu, play = self._start_static()
                self._static_step(boot, menu, 8, "ENTER", verdict=_verdict("click", 8, 5))
                result = boot.step(
                    play, "", 1280, 720, 0, False, .6, frame=12, ocr_source_frame=12,
                    ocr_boxes=[label, OCRBox("SCORE 0", .98, .08, .09, .14, .08)],
                )
                if case == "corner help":
                    self.assertIsNone(result)
                    self.assertEqual(boot.handoff_trace[-1]["gameplay_signal"], "new_hud_text")
                else:
                    self.assertEqual(result[0], "skip")
                    self.assertNotEqual(boot.handoff_trace[-1]["state"], "CONFIRMED")

    def test_prompt_pixels_overrule_ocr_miss_and_animated_background(self):
        boot, menu, _ = self._start_static()
        self._static_step(boot, menu, 8, "ENTER", verdict=_verdict("click", 8, 5))
        for index, frame in enumerate((12, 16, 20, 24)):
            picture = menu.copy()
            cv2.circle(picture, (53 + 24 * index, 68), 17, (220, 145, 80), -1)
            cv2.putText(picture, "SCORE 0", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (235, 235, 235), 2)
            result = self._static_step(boot, picture, frame, source=frame)
            self.assertEqual(result[0], "skip")
            self.assertFalse(boot.handoff_trace[-1]["control_exit"])

    def test_busy_ocr_drops_old_page_and_automatically_runs_newest_queue(self):
        helper = OfflineOCRHelper()
        self.addCleanup(helper.close)
        old_started = threading.Event()
        old_finished = threading.Event()
        newest_started = threading.Event()
        self.addCleanup(old_finished.set)
        calls: list[bytes] = []

        def fake_decode(image, *_):
            calls.append(image)
            if image == b"old":
                old_started.set()
                if not old_finished.wait(2):
                    raise TimeoutError("test did not release old OCR")
            if image == b"newest":
                newest_started.set()
            return [OCRBox(image.decode(), 0.99, 0.5, 0.5, 0.2, 0.05)]

        helper._detect_jpeg_bytes = fake_decode
        self.assertTrue(helper.offer(OCRStamp(1, 1, 4), b"old"))
        self.assertTrue(old_started.wait(2))
        self.assertTrue(helper.offer(OCRStamp(1, 1, 8), b"old pending"))
        self.assertIsNone(helper.poll_stamped(1, 1))
        helper.reset_generation()
        self.assertTrue(helper.offer(OCRStamp(1, 2, 12), b"new pending"))
        self.assertTrue(helper.offer(OCRStamp(1, 2, 16), b"newest"))
        self.assertFalse(helper.offer(OCRStamp(1, 2, 14), b"out of order"))
        old_finished.set()
        self.assertTrue(newest_started.wait(2))
        deadline = time.monotonic() + 2
        safe = None
        while safe is None and time.monotonic() < deadline:
            self.assertIsNone(helper.poll_stamped(1, 1))
            safe = helper.poll_stamped(1, 2)
            if safe is None:
                time.sleep(0.002)
        self.assertEqual(calls, [b"old", b"newest"])
        self.assertIsNotNone(safe)
        self.assertEqual(safe.stamp, OCRStamp(1, 2, 16))
        self.assertIsNone(helper.poll_stamped(1, 2, min_frame=17))
        helper.close()
        self.assertFalse(helper.offer(OCRStamp(1, 2, 20), b"closed"))
        self.assertIsNone(helper.poll_stamped(1, 2))

    def test_completion_between_poll_and_offer_is_kept_until_new_frame_finishes(self):
        helper = OfflineOCRHelper()
        self.addCleanup(helper.close)
        release_first, release_followup = threading.Event(), threading.Event()
        self.addCleanup(release_first.set)
        self.addCleanup(release_followup.set)

        def recognize(img, *_):
            gate = release_first if img == b"first" else release_followup
            self.assertTrue(gate.wait(2))
            return [OCRBox(img.decode(), 1.0, 0.5, 0.5, 0.2, 0.05)]

        helper._detect_jpeg_bytes = recognize
        self.assertTrue(helper.offer(OCRStamp(1, 1, 4), b"first"))
        self.assertIsNone(helper.poll_stamped(1, 1))
        release_first.set()
        deadline = time.monotonic() + 2
        while helper._working and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertTrue(helper.offer(OCRStamp(1, 1, 8), b"second"))
        first = helper.poll_stamped(1, 1)
        self.assertIsNotNone(first)
        self.assertEqual((first.stamp.source_frame, first.boxes[0].text), (4, "first"))
        self.assertFalse(helper.offer(OCRStamp(1, 1, 4), b"old"))
        self.assertIsNone(helper.poll_stamped(1, 1, min_frame=8))
        release_followup.set()
        deadline = time.monotonic() + 2
        newest = None
        while newest is None and time.monotonic() < deadline:
            newest = helper.poll_stamped(1, 1, min_frame=8)
            if newest is None:
                time.sleep(0.001)
        self.assertIsNotNone(newest)
        self.assertEqual(newest.boxes[0].text, "second")

    @unittest.skipUnless(HAS_GGA, "official GGA API 1.3 is supplied separately via GGA_ROOT")
    def test_record_intent_records_validated_skip_on_invalid_action(self) -> None:
        agent = ChimeraAgent(enable_ocr=False)
        img = _encode_jpeg(np.full((180, 320, 3), 30, dtype=np.uint8))
        agent.bootstrap.active = False
        agent._gameplay_fallback_action = lambda *a, **kw: ("invalid_tool_xyz", {"bad": 1}, "bad_test")  # type: ignore[method-assign]
        obs = SimpleNamespace(
            image=img,
            elapsed_s=0.2,
            frame=4,
            info={"width": 320, "height": 180, "controls": "", "grid_frames": 4},
            frames=[(0.2, img)],
            held={"keys": [], "buttons": [], "pointer": None},
            program=[],
            last_action={},
        )
        act = agent.step(obs, [])
        self.assertEqual(act.tool, "skip")
        self.assertEqual(agent.ledger._pending_intent["tool"], "skip")
        self.assertEqual(agent.ledger._pending_intent["source_frame"], 4)
        self.addCleanup(agent.ocr.close)
        agent.step(_observation(8, img, last_action=_verdict("skip", 8, 5)), [])
        self.assertEqual(agent.ledger.receipt_hits, 1)
        self.assertEqual(agent.ledger.last_receipt["matched_tool"], "skip")

    @unittest.skipUnless(HAS_GGA, "official GGA API 1.3 is supplied separately via GGA_ROOT")
    def test_uncertain_handoff_never_dispatches_directional_probes(self):
        agent = ChimeraAgent(enable_ocr=False)
        self.addCleanup(agent.ocr.close)
        agent.bootstrap.active = False
        agent.bootstrap.bootstrap_uncertain = True
        image = _encode_jpeg(np.full((180, 320, 3), 80, dtype=np.uint8))
        for frame in range(4, 40, 4):
            act = agent.step(_observation(frame, image, controls="WASD to move"), [])
            self.assertEqual(act.tool, "skip")
            self.assertEqual(act.meta["reason"], "uncertain_observe_only")

    def test_external_ledger_reload_flushes_visual_mod_state(self) -> None:
        ledger = ActionLedger()
        mod = NeuralVirtualMod()
        base = np.random.default_rng(42).integers(30, 200, (180, 320, 3), dtype=np.uint8)
        images = [_encode_jpeg(np.roll(base, -i, axis=1)) for i in range(9)]
        obs1 = _observation(0, images[0])
        ledger.on_observation(obs1)
        mod.update(obs1, ledger=ledger)
        mod._estimate_ego_motion_ransac = lambda *_: (-2.0, 0.0, 0.9)
        mod._detect_moving_blobs = lambda *_: ([(0.5, 0.5, 0.08, 0.08, 0.0064, (20, 140, 250))], 0.01)
        for frame in (4, 8):
            obs = _observation(frame, images[frame], strip=[(f / 20, images[f]) for f in range(frame - 3, frame + 1)])
            ledger.on_observation(obs)
            mod.update(obs, ledger=ledger)
        self.assertTrue(mod._tracks)
        self.assertGreater(mod._camera_causal_score, 0.1)
        self.assertEqual(len(mod._forensic_ring), 9)
        self.assertEqual(len(mod._thumb_history), 3)
        self.assertTrue(mod._motion_history)
        old_lifecycle = mod._lifecycle
        old_lifecycle.update(death_ui=True)
        old_lifecycle.update(death_ui=True)
        self.assertEqual(old_lifecycle.state, LifecycleState.DEATH_SUSPECTED)
        mod._suspected_hazard_prototypes.append(((20, 140, 250), 0.0064))

        # External ledger processes a reload event (incrementing epoch)
        obs2 = _observation(
            12, images[0], strip=[(f / 20, images[8]) for f in range(9, 12)] + [(0.6, images[0])],
            history=[(0.4, images[8])], last_action={"dropped": [{"code": "reload"}]},
        )
        ledger.on_observation(obs2)
        self.assertEqual(ledger.epoch, 1)
        state = mod.update(obs2, ledger=ledger)
        self.assertEqual(mod._last_ledger_epoch, (ledger.episode_epoch, 1))
        self.assertEqual(len(mod._tracks), 0)
        self.assertEqual(mod._camera_causal_score, 0.0)
        self.assertEqual(list(mod._motion_history), [0.0])
        self.assertEqual([record.frame_idx for record in mod._forensic_ring], [12])
        self.assertFalse(mod._forensic_ring[0].action_known)
        self.assertEqual(len(mod._thumb_history), 1)
        self.assertFalse(mod._suspected_hazard_prototypes)
        self.assertIsNot(mod._lifecycle, old_lifecycle)
        self.assertEqual(mod._lifecycle.state, LifecycleState.UNKNOWN)
        self.assertFalse(state.scene_cut)
        self.assertFalse(state.death_suspected)

    def test_sparse_frame_history_uses_real_timestamps_and_separates_reuse(self):
        ledger, mod = ActionLedger(), NeuralVirtualMod(capture_hud=False)
        image = _encode_jpeg(np.full((180, 320, 3), 80, dtype=np.uint8))
        img0 = _observation(4, image)
        ledger.on_observation(img0)
        mod.update(img0, ledger=ledger)
        skipped = _observation(16, image, history=[(0.3, image), (0.45, image)], strip=[(0.65, image), (0.8, image)])
        ledger.on_observation(skipped)
        state = mod.update(skipped, ledger=ledger)
        self.assertEqual([r.frame_idx for r in mod._forensic_ring], [4, 6, 9, 13, 16])
        self.assertEqual(state.picture_frame, 16)
        self.assertTrue(state.reused_picture)
        self.assertEqual(list(mod._thumb_history), [])


if __name__ == "__main__":
    unittest.main()
