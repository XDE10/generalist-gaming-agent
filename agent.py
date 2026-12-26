import collections as _collections
import hashlib
import io
import json
import numpy as np
import os
import random
import re
import sys
import tempfile as _oz_tempfile
import time
import warnings
from PIL import Image
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from gga.protocol import Action
from pathlib import Path
from player.actions import (
    COMMIT_MAX_S, apply_receipt, Compiler, ToolTable, _refusal, _target_vacated, _turn_batch,
    fmt_program, norm_key, parse_program,
)
from player.history import (
    BIG_CHANGE, CROP, CROP_MARGIN, CROP_MIN_CUT, CROP_MIN_SIDE, DIFF_EPS, DIFF_MIN_SHARE,
    PlayHistory, UPSCALE_TO, _jpeg_of, _screen_key, _small, change_report, content_box,
)
from player.live import (
    CTL_MAX_ERR, CTL_PLAN_EVERY_S, CTL_RESEND_S, CTL_STILL, CTL_TRACE, Controller, _FIELD, _limited,
    ctl_compile, ctl_source, ctl_trial, ctl_unlabelled_block,
)
from player.model import (
    BackgroundCoach, COACH_LIFETIME, COACH_STATS, CONVO_KEEP_TOKENS, CONVO_WINDOW, CoachConvo,
    FlashNextBackend, OPENING_MODE_PROMPT, SYSTEM_ACT, SYSTEM_PLAN,
    _Batch, _PolicyEnd, _INCOMPLETE, _Install, _NO_PLAN, _OUT_OF_TIME,
    _compute, _compute_request, _live_mode, _mode_guide, _native_reply, _signatures, _stop_code, _tool_messages,
    _turn_mode, advice_fields, _ROLLBACK,
)
from player.opening import Opening, START_PATIENCE_S, Scene
from player.tracking import (
    CtlTracker, _LIVE_DECODE, _TrialView, _cv, _history_image, _live_frame, _prepare_live,
    ctl_palette, ctl_still, ctl_view,
)
from player.vision import CTL_TOL, CtlState, _clamp, _vision_np, ctl_blobs
from player.turns import (
    BoardReader, TURN_LIVE_EPS, TURN_QUIET_S, TURN_SETTLE_MAX_S, TURN_SETTLE_S, TurnExperience,
    _GridPlan, _GutterGrid, _board, _board_overlay, _map_cells, grid_overlay,
)

os.environ.setdefault('PYTHONHASHSEED', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
random.seed(0)
np.random.seed(0)
warnings.filterwarnings('ignore')
SAMPLE_ROUTES = os.environ.get('GGA_SAMPLE_ROUTES') == '1'
_NB_SOLVERS_SHA = 'db9f3f0561d5f506b87dc6c257cc3241f180c9913b980fa34e1f8606a985671d'
_NB_SOLVERS = Path(__file__).resolve().parent / 'reference' / 'gga-agent-0-429.ipynb'
_WRITEFILE_SOLVERS = '%%writefile /kaggle/working/solvers/'
SERVED_MODEL_NAME = os.environ.get('GGA_SERVED_MODEL_NAME', 'flashnext')
SERVED_MODEL_PORT = int(os.environ.get('GGA_SERVED_MODEL_PORT', '8001'))
_LOOPBACK = '127.0.0.1'
FLASH_URL = os.environ.get('GGA_FLASH_URL', 'http://' + _LOOPBACK + ':' + str(SERVED_MODEL_PORT))
NOTEBOOK_START_TIME = time.time()


def _flash_healthy(timeout=2.0):
    import urllib.request
    try:
        with urllib.request.urlopen(FLASH_URL + '/health', timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


class BackendManager:

    def __init__(self):
        self.flash = FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME)
        self.state, self.errors = 'starting', 0
        self._last_poll = 0.0
        self.timing = FlashNextBackend.timing

    def ready(self):
        if self.state == 'ready':
            return True
        now = time.time()
        if now - self._last_poll < 3.0:
            return False
        self._last_poll = now
        if _flash_healthy(1.5):
            try:
                self.flash.warmup()
                self.state, self.errors = 'ready', 0
                print(f'Flash-Next ready at notebook {now - NOTEBOOK_START_TIME:.0f}s')
                return True
            except Exception as e:
                print('Flash-Next warm-up failed:', repr(e)[:200])
        return False

    def generate(self, *args, **kwargs):
        try:
            out = self.flash.generate(*args, **kwargs)
            self.errors = 0
            return out
        except Exception:
            self.errors += 1
            if self.errors >= 3 and not _flash_healthy(2.0):
                self.state = 'starting'
            raise

    def look(self, frame, box, question, cache=None, lock=None):
        if not self.ready():
            return '?'
        return self.flash.look(frame, box, question, cache=cache, lock=lock)


MANAGER = BackendManager()
_SCORE_POOL = ThreadPoolExecutor(max_workers=1)
_READ_POOL = ThreadPoolExecutor(max_workers=1)
PROBE_OPEN_S = 3.2


def T(key):
    return MANAGER.timing[key]


IMG_SIDE = 1024
FROZEN_EPS = 0.004
GRID_OVERLAY = True
UNSTICK = [
    'click 500 500', 'tap Enter', 'tap Space', 'click 500 620', 'click 500 760', 'tap ArrowDown; tap Enter',
    'click 500 380', 'hold ArrowRight 600; tap ArrowUp', 'click 500 880', 'click 320 500',
]
BACKGROUND_COACH = BackgroundCoach(FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME))
JOURNAL_N = 8
JOURNAL_FIELD_MAX = 400
JOURNAL_MAX_CHARS = 4000


class QwenAgent:
    def __init__(self):
        self.last_elapsed = float('inf')
        self.desc = None
        self.game_epoch = 0
        self.table, self._tools_id = ToolTable([]), None
        self._new_game()

    def reset_game(self):
        self.last_elapsed = float('inf')
        self.desc = None
        self._new_game()

    def _new_game(self):
        self.game_epoch = getattr(self, 'game_epoch', 0) + 1
        print('coach thinking so far:', COACH_STATS)
        self.steps = 0
        self.notes = ''
        self.note_view = None
        self.big_before = None
        self.play = PlayHistory()
        self.ignored = ''
        self.turn_before = self.turn_window = self.plan_box = None
        self.plan_grid = self.board_cache = None
        self.turn_experience = TurnExperience()
        self.opening_drag = self.skip_direction = None
        self.discrete = False
        self.unsent = self.turn_reference = None
        self.score_box = None
        self.score_box_full = None
        self._score_box_src = None
        self._score_future = None
        self.program_wait = False
        self.convo = CoachConvo(ctl_trial)
        self.search_plan = None
        self.search_report = []
        self.live_frame = None
        self.ordinary_before = None
        self.journal = []
        self.turn_hold, self.turn_ops, self.turn_until, self.turn_t = False, None, None, 0.0
        self.turn_live, self.turn_live_prev, self.turn_moves, self.turn_still = 0.0, 0.0, 0, 0
        self.last_prog_s = 0.0
        self.actor_advanced = False
        self.plan_t = None
        self.pending_plan = None
        self.coach_reply_can_act = False
        self.log = deque(maxlen=48)
        self.frames = deque(maxlen=48)
        self.prev_small = None
        self.live_boundary = None
        self.frozen = 0
        self.pointer = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.noop = {}
        self.unstick_i = 0
        self.last_action = 'none'
        self.actor_misses = 0
        self.thought_s = 0.0
        self.mode = ''
        self.run_entry = None
        self.next_entry = None
        self.commit_until = -1.0
        self.lat_est = 0.4
        self.win_active = 0.0
        self.union, self.full = None, False
        self.box = self.fbox = None
        self.view_box = None
        self.ctl = None
        self.ctl_next_ver = 0
        self.programs = {}
        self.previous_controller = None
        self.macro_note = ''
        self.ctl_cur = self.ctl_prev = None
        self.ctl_note = ''
        self.ctl_handoff = None
        self.ctl_events = []
        self.ctl_track = CtlTracker()
        self.ctl_vnow = None
        self.ctl_track.sources = deque(maxlen=3)
        self.ctl_deferred = deque(maxlen=3)
        self.ctl_samples = deque(maxlen=3)

    def step(self, obs, tools):
        t0 = time.time()
        pad = T('ACT_SECONDS')
        try:
            action, pad = self._step(obs, tools)
        except Exception as e:
            print('agent error:', repr(e)[:300])
            action = Action('skip')
        self.thought_s = time.time() - t0
        time.sleep(max(0.0, pad - self.thought_s))
        return action

    def _step(self, obs, tools):
        tick_deadline = time.monotonic() + .16
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        info = getattr(obs, 'info', None) or {}
        desc = str(info.get('description', ''))
        receipt = getattr(obs, 'last_action', None) or {}
        restarted = any(d.get('code') in ('reload', 'relaunch') for d in (receipt.get('dropped') or []))
        if restarted or (self.steps and el < self.last_elapsed - 0.5) or (self.desc is not None and desc != self.desc):
            self._new_game()
        self.desc = desc
        if not self.steps:
            rules = desc + ' ' + str(info.get('controls', ''))
            skip = re.search(r'\b(?:drag|swipe) (left|right|up|down) to skip\b[^.]*'
                             r'\b(?:do not count|no points|no credit)\b', rules, re.I)
            self.opening_drag = skip[1].lower() if skip else None
            self.discrete = bool(skip or re.search(
                r'\b(?:turn[- ]based|move limit|(?:moves?|steps?) per (?:turn|press)|slide (?:\w+ )?tiles?)\b', rules, re.I))
        self.last_elapsed = el
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)

        refused = _refusal(receipt)
        frame, delta, active, boundary, ran, started = self._observe_frame(obs, info, el, receipt, refused)
        W, H = int(info.get('width') or frame.width), int(info.get('height') or frame.height)
        skey = _screen_key(self.prev_small)
        if boundary is None:
            self.mode = 'scene-check'
            return Action('skip'), 0.0
        running = getattr(obs, 'program_left_s', 0) and not (boundary or refused or receipt.get('dropped'))
        if self.plan_t is not None and self.run_entry and self.run_entry['source'] == 'macro' and self.run_entry['t'] >= self.plan_t:
            if running or (started and started.get('ack') == 'accepted' and not boundary):
                self.mode = 'commit'
                return Action('skip'), 0.0
            self._request_coach(info, el, refused, frame)
        if self.turn_hold or (self.ctl and self.ctl.on):
            self.frozen = 0
        since = None if self.plan_t is None else el - self.plan_t
        need_plan = (since is None or since >= (self.ctl.review_gap() if self.ctl is not None and self.ctl.on
                                               else T('PLAN_EVERY_S'))
                     or (self.frozen >= 3 and since >= T('PLAN_MIN_GAP_S'))
                     or (delta > BIG_CHANGE and since >= T('PLAN_MIN_GAP_S'))
                     or (self._looping() and since >= T('PLAN_MIN_GAP_S')))

        if self._consume_plan(el, running) is False:
            self.mode = 'commit'
            return Action('skip'), 0.0
        if self.turn_ops and not self.turn_hold:
            ops, self.turn_ops = self.turn_ops, None
            self.mode = 'macro'
            self.program_wait = True
            self.turn_before = self.frames[-1]
            return self._send(ops, W, H, el, skey), 0.0
        if self.search_plan is not None:
            fast = self.search_plan.start is not None and self.search_plan.policy and self.search_plan.entry
            if fast and (self.search_plan.entry['change'] is None or
                         getattr(obs,'program_left_s',0) or any((getattr(obs,'held',None) or {}).get(k) for k in ('keys','buttons'))) and el < self.turn_t + TURN_SETTLE_MAX_S:
                self.mode = 'turn-wait'
                return Action('skip'), 0.0
            early_grid = None
            if not fast and self.turn_until is not None and (el < self.turn_until or
                    (self.turn_still < 3 and el < self.turn_until + TURN_SETTLE_MAX_S)):
                early_grid = self._early_grid(frame, el, obs, receipt)
                if early_grid is None:
                    self.mode = 'turn-wait'
                    return Action('skip'), 0.0
            if self._check_search(frame, el, obs, receipt, tick_deadline, early_grid):
                self.mode = 'turn-wait'
                return Action('skip'), 0.0
        if self.turn_hold and self.turn_ops is None and self.turn_until is not None and el >= self.turn_until + 0.6:
            self.turn_live = max(self.turn_live, active)
        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            need_plan = (self.turn_ops is None and self.turn_until is not None and el >= self.turn_until
                         and (self.turn_still >= 3 or el >= self.turn_until + TURN_SETTLE_MAX_S))
        if self.ctl is not None and self.ctl.on:
            observed_from, calls_at_reply = self.ctl.feedback_from
            if el - observed_from < self.ctl.review_gap() or self.ctl.n <= calls_at_reply:
                need_plan = False
            if self.ctl.report or (self.ctl.blind() and not self.ctl.blind(31)):
                need_plan = True
        if self.plan_t is None and not self.turn_hold and not self.ctl and self.frames:
            if (self.steps == 1 or self.discrete and (boundary or started or self.turn_still == 1)):
                self.plan_grid, self.board_cache = _board(frame, self.fbox, self.board_cache, self.desc)
            if self.plan_grid and self.discrete:
                self.turn_hold, self.turn_t = True, el
                self.turn_until = el + (getattr(obs, 'program_left_s', 0.) or 0.)
                need_plan = not started and self.turn_until == el and (self.steps == 1 or self.turn_still > 0)
                if not need_plan:
                    self.board_cache = None
            if (not self.plan_grid and not self.opening_drag and self.turn_still == self.steps - 1
                    and BACKGROUND_COACH.available()):
                if self.turn_still < 3:
                    self.mode = 'observe'
                    return Action('skip'), 0.0
                need_plan = True
            elif (not self.plan_grid and (self.steps == 1 or not boundary)
                    and el < self.frames[0][0] + 10 and len(self.frames) < self.frames.maxlen and self.frozen < 3):
                need_plan = False
        elif (self.pending_plan is None and not self.turn_hold and not (self.ctl and self.ctl.on) and self.play.plan
              and self.plan_t is not None and self.play.issued > self.plan_t and not boundary):
            need_plan = el - self.play.issued >= T('PLAN_MIN_GAP_S')
        if need_plan or self.ctl_handoff or self.program_wait or (self.search_report and not self.turn_hold):
            self._request_coach(info, el, refused, frame)

        if self.ctl is not None and self.ctl.on:
            if (self.run_entry and self.run_entry['source'] == 'Actor' and self.run_entry.get('ack') == 'accepted'
                    and not boundary and not refused and not receipt.get('notice') and not receipt.get('dropped')
                    and any((p['keys'] or p['buttons']) and p['start_frame'] >= obs.frame + info.get('grid_frames', 4)
                            for p in getattr(obs, 'program', None) or ())):
                self.mode = 'commit'
                return Action('skip'), 0.0
            calls = self.ctl.n
            res = self._ctl_step(frame, el, delta, refused, W, H, skey, getattr(obs, 'held', None), bool(running))
            if res and self.ctl and self.ctl.on and self.ctl.n > calls and not self.ctl.errors and not self.ctl.fn.reads:
                c = self.ctl
                c.measure(frame, self.fbox, el, getattr(obs, 'held', None), c.trace[-1][0], ran, started, getattr(obs, 'frame', None))
            if res is not None:
                return res
            self._request_coach(info, el, refused, frame)

        if self.turn_hold and not (self.ctl and self.ctl.on):
            result = self._turn_step(obs, frame, el, receipt, active, refused, W, H, skey)
            if result is not None:
                return result

        if self.program_wait or self.ctl_handoff or (self.pending_plan and self.coach_reply_can_act
                and (getattr(self, 'macro_wait', False)
                     or (not self.play.plan and self.turn_still >= 3)
                     or (self.convo.repeat_allowed and (self.turn_still or el == self.plan_t)))
                and self.plan_t is not None and el - self.plan_t <= self.convo.lifetime):
            self.mode = 'coach-wait'
            return Action('skip'), 0.0

        if (self.run_entry is not None and el + self.lat_est < self.commit_until - 0.05
                and delta <= BIG_CHANGE and not refused):
            self.mode = 'commit'
            return Action('skip'), 0.0

        return self._actor_step(obs, info, frame, el, refused, W, H, skey)

    def _observe_frame(self, obs, info, el, receipt, refused):
        live = self.ctl and self.ctl.on
        cached = self.live_frame if live else None
        recent = getattr(obs, 'frames', None) or ()
        pair = len(recent)>=2
        before = None
        if pair:
            a,b = _jpeg_of(recent[0]),_jpeg_of(recent[-1])
            if a and b and a!=b and a!=obs.image and live and (not cached or a!=cached[0]):
                before = _LIVE_DECODE.submit(lambda raw: _small(Image.open(io.BytesIO(raw))), a)
        reduced = small = None
        if cached and cached[0] == obs.image:
            frame,small = cached[1:3]
            if live and cached[3] == self.fbox:
                reduced = cached[4]
        else:
            if live:
                reduced, frame = _prepare_live(obs.image,self.fbox)
            else:
                frame = _live_frame(obs.image)
        W = int(info.get('width') or frame.size[0])
        H = int(info.get('height') or frame.size[1])

        predicted_box = self.fbox
        if reduced is None and self.ctl and self.ctl.on:
            reduced = _LIVE_DECODE.submit(ctl_view, frame, predicted_box)
        crop = None
        if reduced and CROP and not self.full:
            crop = cached[5] if live and cached and frame is cached[1] else None
            if crop is None:
                crop = _LIVE_DECODE.submit(content_box,frame)
        last_view = self.play.recent[-1] if self.play.recent else None
        reuse = last_view and last_view[4] == predicted_box and last_view[2] == obs.image
        history_preview = _LIVE_DECODE.submit(_history_image,frame,predicted_box) if reduced and not reuse else None
        if small is None:
            small = _small(frame)
        self.live_frame = (obs.image,frame,small,predicted_box,reduced,crop) if live else None
        diff = None if self.prev_small is None else np.abs(small - self.prev_small)
        delta = 1.0 if diff is None else float(diff.mean())
        window = self.turn_window if self.turn_hold else None
        local_motion = window is not None and diff is not None and np.count_nonzero(diff[window] > 0.02) >= 2
        motion = 0.0
        if pair:
            if a and b and a!=b:
                first = (small if a == obs.image else cached[2] if cached and a == cached[0]
                         else before.result() if before else _small(Image.open(io.BytesIO(a))))
                last = (small if b == obs.image else cached[2] if cached and b == cached[0]
                        else _small(Image.open(io.BytesIO(b))))
                span = np.abs(last-first)
                motion = float(span.mean())
                if window is not None:
                    local_motion |= np.count_nonzero(span[window] > 0.02) >= 2
        active = max(delta, motion) if self.prev_small is not None else 1.0
        ran, started = self._receive_input(obs, receipt, el, delta, active)
        self.win_active = max(self.win_active, active)
        self.turn_still = self.turn_still + 1 if active < FROZEN_EPS and not local_motion else 0
        previous, self.prev_small = self.prev_small, small

        self._update_crop(frame, W, H, crop)
        self.play.observe(el, frame, obs.image, self.fbox, getattr(obs, 'held', None) or {}, receipt,
                          f"{started['source']} {started['cmd']}" if started and started['ack'] == 'accepted' else None,
                          history_preview if predicted_box == self.fbox else None)
        boundary = self._live_change(previous, small, delta, el, refused)
        self.play.actor_window(ran, started, obs, boundary, self.fbox)
        if boundary and self.search_plan is not None and self.search_plan.start is None:
            self.unsent = 'Scene changed. Not sent: '+fmt_program(self.turn_ops or [])
            self._finish_program(el)
        if (boundary is None or boundary) and self.ctl:
            self.ctl.effect = None
            self.ctl.response_note = ''
            self.macro_note = ''
        if boundary is not None:
            if boundary:
                delta = max(delta, BIG_CHANGE + 1e-6)
                self.turn_before = None
                self.coach_reply_can_act = False
                if self.frames and self.steps > 2:
                    self.big_before = (self.frames[-1][0], self.frames[-1][1], el)
            self.frames.append((el, obs.image))
            if not boundary and delta > BIG_CHANGE:
                delta = 0.0
            held = ran['cmd'] if ran is not None and el - ran['t'] < 2.0 else None
            self._observe_controller(frame, el, held, delta > BIG_CHANGE, reduced if predicted_box == self.fbox else None)
            self.steps += 1
        return frame, delta, active, boundary, ran, started

    def _receive_input(self, obs, receipt, el, delta, active):
        if self.run_entry is not None and self.prev_small is not None:
            e = self.run_entry
            e['change'] = max(e['change'] or 0.0, delta)
            e['active'] = max(e['active'], active)
        ran = self.run_entry
        apply_receipt(ran, self.next_entry, receipt)
        if self.next_entry is not None:
            c = self.ctl
            if (c and self.next_entry.get('owner') == c.owner and self.next_entry['ack'] == 'accepted'
                    and (not c.first_input or c.first_input['ack'] != 'accepted')):
                c.first_input = self.next_entry
            self._finish(self.run_entry)
            self.run_entry, self.next_entry = self.next_entry, None
            self.lat_est = _clamp(0.7 * self.lat_est + 0.3 * (el - self.run_entry['t']), 0.2, 1.5)
            self.commit_until = el + self.run_entry['commit']
        prog = getattr(obs, 'program', None) or []
        self.ctl_tail_pending = (len(prog) > 2 and prog[-2]['keys'] and not any(p['buttons'] for p in prog)
                                 and prog[-2]['start_frame'] > (getattr(obs, 'frame', None) or receipt.get('frame') or 0))
        started = self.run_entry if self.run_entry is not ran else None
        if (self.pending_plan and not self.turn_hold and ran and ran['source'] == 'Actor'
                and ran.get('ack') == 'accepted' and ran.get('start') is not None
                and ran['t'] >= self.plan_t and ran['start'] < obs.frame
                and any(op['op'] not in ('wait', 'move') for op in ran.get('ops') or ())):
            self.actor_advanced = True
        self._timeline(ran, started, obs, receipt, prog)
        if started and started['tool'] == 'sequence':
            if started['ack'] == 'refused':
                self.seq_refusals += 1
                if self.seq_refusals >= 3:
                    self.use_sequence = False
            elif started['ack'] == 'accepted':
                self.seq_refusals = 0

        return ran, started

    def _consume_plan(self, el, running=False):
        if not self.pending_plan or not self.pending_plan[0].done():
            return
        fut, fut_epoch, memory, requested = self.pending_plan
        try:
            advice = fut.result()
        except Exception as e:
            print('coach error:', repr(e)[:200])
            advice = ''
        if fut_epoch != self.game_epoch:
            self.pending_plan = None
            return
        if self.ctl_handoff or (self.ctl and self.ctl.report and not requested):
            self.pending_plan = None
            self.convo.scratch, self.convo.helpers = memory
            self.ignored = 'The review predated the latest controller event. Its actions, code and memory edits were not applied.'
            return
        if advice and (not self.coach_reply_can_act or
                self.plan_t is None or el - self.plan_t > self.convo.lifetime
                or (self.convo.deadline is not None and time.monotonic() >= self.convo.deadline)):
            self.ignored = 'Previous reply ignored after scene change or timeout. No code or ACT from it ran.'
            advice = ''
        if advice and (running or getattr(self, 'macro_wait', False)):
            if isinstance(advice, (_GridPlan, _Install)):
                return False
            fields = advice_fields(advice,self.convo.guide)
            if not _stop_code(fields.get('ACT') or 'none') or _ROLLBACK.fullmatch(fields.get('CODE','').lower()) or 'def control(' in advice:
                return False
        self.pending_plan = None
        if (requested and self.ctl and self.ctl.on and self.coach_reply_can_act
                and (not advice or advice in (_INCOMPLETE,_NO_PLAN,_OUT_OF_TIME))):
            self.ctl.report = '\n'.join(filter(None,(requested,self.ctl.report)))
        if advice:
            if self.convo.deep and self.turn_hold:
                self.turn_t = el
            self._read_advice(advice, self.plan_t, allow_actions=self.coach_reply_can_act)
            if self.coach_reply_can_act and self.ctl is not None and self.ctl.on:
                self.ctl.feedback_from = (el, self.ctl.n)

    def _turn_step(self, obs, frame, el, receipt, active, refused, W, H, skey):
        if self.turn_ops:
            first = self.turn_until is None
            reason = ''
            if not first and self.search_plan is None:
                held = getattr(obs, 'held', None) or {}
                if refused or receipt.get('dropped') or receipt.get('ok') is False:
                    reason = 'previous input refused or dropped'
                elif (held.get('keys') or held.get('buttons') or getattr(obs, 'program_left_s', 0)
                      or el < self.turn_until - TURN_SETTLE_S or (self.run_entry and self.run_entry.get('start') == getattr(obs, 'frame', -1))):
                    self.mode = 'turn-wait'
                    return Action('skip'), 0.0
                elif self.box != self.plan_box:
                    reason = 'viewport changed'
                elif self.turn_reference and self.turn_ops[0]['op'] in ('click', 'clicks', 'drag'):
                    data, crop = self.turn_reference
                    before = Image.open(io.BytesIO(data)).convert('RGB')
                    if _target_vacated(before.crop(crop) if crop else before,
                                       frame.crop(self.fbox) if self.fbox else frame, self.turn_ops[0]['xy']):
                        if self.turn_still < 3 and el < self.turn_until + TURN_SETTLE_MAX_S:
                            self.mode = 'turn-wait'
                            return Action('skip'), 0.0
                        reason = 'next target appears to have disappeared'
            plan = self.search_plan
            if plan is not None and (not plan.policy or plan.start is not None):
                ops, rest = self.turn_ops[:1], self.turn_ops[1:] or None
            else:
                ops, rest = _turn_batch(self.turn_ops, self.table, self.use_sequence)
            if reason or not ops:
                self.unsent = 'Not sent (' + (reason or 'SDK limit') + '): ' + fmt_program(self.turn_ops)
                self.turn_ops, self.turn_until = None, el
                self.mode = 'turn-wait'
                return Action('skip'), 0.0
            self.turn_ops = rest
            self.mode = 'turn'
            self.turn_moves += 1
            if first:
                self.turn_before = self.frames[-1]
            self.turn_still = 0
            act = self._send(ops, W, H, el, skey)
            if self.search_plan is not None:
                if act.tool=='skip' or self.next_entry is None:
                    if not self.search_plan.policy: self.search_report.append(self.search_plan.progress())
                    self.search_report.append('Stopped before submission: '+str(self.unsent or 'no action')+'. Not sent: '+fmt_program(ops+(rest or [])))
                    self._finish_program(el)
                    return act, 0.0
                else:
                    self.search_plan.sent += 1
                    self.search_plan.entry = self.next_entry
                    if not self.search_plan.policy and rest and self.search_plan.steps[0][1] is None:
                        self.search_plan.previous = obs.image
                self.turn_t = el
            self.turn_until = (el if self.search_plan and self.search_plan.policy else
                               el + self.lat_est + self.last_prog_s + TURN_SETTLE_S)
            return act, 0.0
        else:
            if self.turn_until is not None and el >= self.turn_until + TURN_QUIET_S:
                self.turn_live = max(self.turn_live, active)
            self.mode = 'turn-wait'
            return Action('skip'), 0.0

    def _actor_step(self, obs, info, frame, el, refused, W, H, skey):
        self.frozen = self.frozen + 1 if self.win_active < FROZEN_EPS else 0
        self.win_active = 0.0

        if not MANAGER.ready():
            self.mode = 'no-model'
            if self.plan_t is not None or el > PROBE_OPEN_S:
                return Action('skip'), 0.0
            ops = parse_program(UNSTICK[self.unstick_i % len(UNSTICK)])
            self.unstick_i += 1
            return self._send(ops, W, H, el, None), 1.0
        self.mode = 'act'
        img = self._view(frame)
        try:
            actor_request = self.play.plan_id, getattr(obs, 'frame', None)
            text = MANAGER.generate(SYSTEM_ACT, [img], self._act_prompt(info, el, refused, skey), '',
                                    T('ACT_MAX_TOKENS'), 'line')
        except Exception as e:
            print('actor error:', repr(e)[:160])
            text = ''

        issues=[]
        ops = parse_program(text,issues)
        if issues and ops:
            self._missed('Actor: invalid tail omitted after '+fmt_program(ops))
        if not ops:
            self.actor_misses += 1
            self.last_action = '[act] no parsed command'
            return Action('skip'), T('ACT_SECONDS')
        action = self._send(ops, W, H, el, skey)
        if self.next_entry:
            self.next_entry['plan_id'], self.next_entry['actor_frame'] = actor_request
            self.next_entry['actor_crop'] = self.fbox
        return action, T('ACT_SECONDS')

    def _send(self, ops, W, H, el, skey):
        turn = self.mode == 'turn'
        opening = False
        if self.opening_drag or self.skip_direction:
            for op in ops:
                if op['op'] != 'drag':
                    continue
                dx, dy = (u-x for u,x in zip(op['xy2'],op['xy']))
                direction = ('right' if dx>0 else 'left') if abs(dx)>abs(dy) else ('down' if dy>0 else 'up')
                if (dx or dy) and direction == self.opening_drag and not self.skip_direction:
                    opening = True
                    if len(ops)>1 or (turn and self.turn_ops):
                        self.unsent = 'Not sent: isolate potential skip gesture. '+fmt_program(ops+(self.turn_ops or []))
                        if turn: self.turn_ops = None
                        return Action('skip')
                if (dx or dy) and direction == self.skip_direction:
                    rest = self.turn_ops if turn and self.turn_ops else []
                    self.unsent = f'Not sent (controls: {direction} skips without credit): ' + fmt_program(ops+rest)
                    if turn:
                        self.turn_ops = None
                    self.last_prog_s = 0.
                    self.last_action = self.unsent
                    return Action('skip')
        comp = Compiler(W, H, self.table, self.pointer, self.plan_box if turn else self.box)
        if turn:
            self.turn_window = None
            for op in ops:
                if op['op'] == 'drag':
                    self.turn_window = np.s_[:, :]
                    break
                if op['op'] in ('click', 'clicks'):
                    x, y = comp.pix(op['xy'])
                    u, v = x * 96 // W, y * 54 // H
                    self.turn_window = np.s_[max(0, v-3):v+4, max(0, u-3):u+4]
        action = comp.compile(ops, self.use_sequence)
        tail = ops[comp.sent:]
        if tail:
            ops = ops[:comp.sent]
            if turn and self.turn_ops:
                tail += self.turn_ops
                self.turn_ops = None
            note = 'Not sent (SDK program boundary): ' + fmt_program(tail)
            if note not in (self.unsent or ''):
                self._missed(note)
        self.last_prog_s = comp.committed_ms / 1000.0
        self.pointer = (comp.px, comp.py)
        cmd = fmt_program(ops) or 'skip'
        self.last_action = f'[{self.mode}] {cmd}'
        entry = {'t': el, 'cmd': cmd, 'tool': action.tool, 'change': None, 'active': 0.0, 'key': skey if ops else None,
                 'ops': ops if self.mode in ('act', 'repeat') and ops else None,
                 'commit': min(comp.committed_ms / 1000.0, COMMIT_MAX_S) if action.tool == 'sequence' else 0.0}
        entry['source'] = ('Python' if self.search_plan is not None else 'Coach' if turn else
                           'Controller' if self.mode=='ctl' else 'Actor' if self.mode=='act' else self.mode)
        if self.mode == 'macro':
            entry['box'] = self.box
        if entry['source'] == 'Controller' and self.ctl and action.tool != 'skip':
            entry['owner'] = self.ctl.owner
            if action.tool == 'sequence' and (len(ops) > 1 or ops[0].get('n', 1) > 1):
                entry['stages'] = tuple(bool(s.get('keys') or s.get('buttons')) for s in action.params['steps'])
            elif action.tool == 'sequence' and len(ops) == 1 and ops[0]['op'] == 'drag':
                entry['drag'] = True
            elif len(ops) == 1 and ops[0]['op'] in ('hold', 'tap', 'move', 'click'):
                if ops[0]['op']=='hold' and ops[0].get('ms'):
                    entry['hold_ms'] = ops[0]['ms']
                entry['queries'] = tuple(q for q, hits in self.ctl.last_seen.items()
                                         if hits and q[0] in ('me', 'find'))
        if turn and self.plan_grid:
            targets = []
            for op in ops:
                if op['op'] in ('click','clicks','drag'):
                    for xy in ([op['xy'],op['xy2']] if op['op']=='drag' else [op['xy']]):
                        cell = tuple(next((i for i,(l,r) in enumerate(zip(axis,axis[1:]))
                                           if l<=v/999<r),None) for axis,v in zip(self.plan_grid,xy))
                        targets.append('outside grid' if None in cell else str(cell))
            if targets:
                entry['target_cells'] = ' mapped to '+','.join(targets)
        if tail:
            entry['unsent'] = fmt_program(tail)
        self.log.append(entry)
        if (turn and ops and ops[0]['op'] in ('click', 'drag')
                and (len(ops) == 1 or (len(ops) == 2 and ops[1]['op'] == 'wait' and action.tool == 'sequence'))
                and action.tool in ('sequence', 'click', 'drag') and self.prev_small is not None):
            entry.update(board=self.prev_small, box=self.plan_box, tool=action.tool, target=ops[0]["xy"])
        if not turn:
            self.turn_experience.probes.clear()
        if turn and self.frames:
            if self.search_plan is None and self.plan_grid and not self.turn_experience.pending:
                self.ordinary_before = self.frames[-1][1], self.plan_grid, self.fbox
            if self.search_plan is None and len(ops)==1 and ops[0].get('hypothesis'):
                entry['hypothesis'] = ops[0]['hypothesis']
            self.turn_experience.sent(entry, self.frames[-1][1], self.plan_grid, self.fbox)
        if opening and self.plan_t is not None and not turn and self.mode in ('act','repeat') and action.tool!='skip':
            self.turn_hold, self.turn_ops, self.turn_t = True, None, el
            self.turn_until = el + self.lat_est + self.last_prog_s + TURN_SETTLE_S
            self.coach_reply_can_act = False
        self.next_entry = entry
        return action

    def _timeline(self, ran, started, obs, receipt, prog):
        self.macro_wait = False
        tick = getattr(obs, 'frame', None)
        if not self.ctl or not self.ctl.on:
            return
        if tick is None or receipt.get('dropped') or receipt.get('notice') or not getattr(obs, 'image', None):
            self.ctl.effect = None
            return
        if started and started.get('owner') == self.ctl.owner and started.get('ack') == 'accepted':
            start = receipt.get('frame')
            if start is None and prog:
                start = prog[0]['start_frame']
            if start == tick and prog and prog[0]['start_frame'] == start:
                started['start'] = start
                if started.get('hold_ms'): started['hold_until'] = prog[0]['end_frame']
                stages = started.get('stages')
                if stages and len(prog) <= len(stages):
                    times = [start] * (len(stages)-len(prog)) + [p['start_frame'] for p in prog]
                    started['starts'] = [t for t, active in zip(times, stages) if active]
                elif 'queries' in started:
                    held = getattr(obs, 'held', None)
                    keys = {k for p in prog for k in p['keys']}
                    buttons = {b for p in prog for b in p['buttons']}
                    if held and len(keys) + len(buttons) > 1:
                        ops = parse_program(started['cmd'])
                        p = prog[0]
                        if (len(ops) == 1 and ops[0]['op'] == 'hold'
                                and keys == set(ops[0]['keys']) == set(held['keys']) == set(p['keys'])
                                and buttons == set(ops[0]['buttons']) == set(held['buttons']) == set(p['buttons'])
                                and (not buttons or list(held.get('pointer') or []) == [p.get('x'), p.get('y')])
                                and not any(q['keys'] or q['buttons'] for q in prog[1:])):
                            started['chord'] = True
                    elif held:
                        move = started['cmd'].startswith('move ') and held.get('pointer') is not None
                        started['single'] = (set(held['keys']) == keys and set(held['buttons']) == buttons
                                             and bool(keys or buttons or move))
        if (ran and ran.get('owner')==self.ctl.owner and ran.get('start',tick)<tick<ran.get('hold_until',tick)
                and started and started.get('start')==tick and started.get('owner')==self.ctl.owner):
            released = (receipt.get('replaced') or {}).get('released',{})
            lost = list(released.get('keys',())) + list(released.get('buttons',()))
            if lost:
                n = tick-ran['start']
                self.ctl.cut = f"SDK f{tick}: {ran['cmd'][:60]} cut short by {started['cmd'][:60]}. {'+'.join(lost)} released after {n}f ({n*50}ms of {ran['hold_ms']}ms)."
        if (ran and ran.get('owner') == self.ctl.owner and ran.get('ack') == 'accepted'
                and ran.get('starts') and tick > ran['start']):
            n = sum(t < tick for t in ran['starts'])
            total = len(ran['starts'])
            tail = f"{total-n} not reached before replacement" if ran.get('replaced') and n<total else 'effects unverified'
            note = (f"SDK macro {ran['t']:.1f}s {ran['cmd'][:110]}: {n}/{total} "
                    f"key/button stages had time before frame {tick}; {tail}.")
            cuts = [line for line in self.macro_note.splitlines() if 'not reached before replacement' in line]
            self.macro_note = '\n'.join(cuts[-2:]+[note])
        item = self.run_entry
        if (item and item.get('owner') == self.ctl.owner and item.get('drag')
                and item.get('ack') == 'accepted' and item.get('start') is not None):
            self.macro_wait = any(p['buttons'] and p['end_frame'] > tick for p in prog)
        if item and item.get('owner') == self.ctl.owner and item.get('starts') and item.get('ack') == 'accepted':
            elapsed = (tick - item['start']) / 20
            self.macro_wait = (elapsed < item['commit'] or
                               (elapsed < COMMIT_MAX_S and tick < item['starts'][-1]))

    def _finish(self, e):
        if (e and e.get('ops') and e['key'] and e.get('ack') == 'accepted' and not e.get('replaced')
                and e['change'] is not None and e['active'] < FROZEN_EPS):
            self.noop.setdefault(e['key'], set()).add(e['cmd'])

    def _inspect_target(self):
        entry = self.log[-1] if self.log else {}
        if (not self.turn_hold or not entry.get('accepted') or not entry.get('target')
                or entry['box'] != self.box or entry['change'] is None
                or entry['active'] >= FROZEN_EPS):
            return None
        im = Image.open(io.BytesIO(self.frames[-1][1])).convert('RGB')
        if self.fbox:
            im = im.crop(self.fbox)
        w, h = im.size
        side = min(320, w, h)
        x, y = entry['target']
        left = max(0, min(w - side, round(x * (w - 1) / 999) - side // 2))
        top = max(0, min(h - side, round(y * (h - 1) / 999) - side // 2))
        bounds = (left, top, left + side, top + side)
        grid = tuple(round(999 * a / max(1, b - 1)) for a, b in
                     zip((left, top, left + side - 1, top + side - 1), (w, h, w, h)))
        return im.crop(bounds).resize((512, 512), Image.NEAREST), grid

    def _turn_attempts(self):
        tried = []
        for e in list(self.log)[-8:]:
            if ('board' in e and e.get('accepted') and not e.get('replaced') and e['box'] == self.plan_box and e['change'] is not None
                    and np.max(np.abs(e['board'] - self.prev_small)) < 32 / 255):
                tried.append(e['cmd'])
        if not tried:
            return ''
        counts = _collections.Counter(tried)
        return 'SDK accepted from similar-looking screens: ' + ' | '.join(
            f'{cmd} x{counts[cmd]}' for cmd in list(dict.fromkeys(reversed(tried)))[:3])

    def _update_crop(self, frame, W, H, crop=None):
        if not CROP or self.full:
            self.box = self.fbox = None
            return
        b = crop.result() if crop else content_box(frame)
        if b is None:
            self.full, self.box, self.fbox = True, None, None
            return
        u = self.union
        self.union = b if u is None else (min(u[0], b[0]), min(u[1], b[1]), max(u[2], b[2]), max(u[3], b[3]))
        fw, fh = frame.size
        x0, y0, x1, y1 = self.union
        x0, y0 = max(0.0, x0 - CROP_MARGIN * fw), max(0.0, y0 - CROP_MARGIN * fh)
        x1, y1 = min(float(fw), x1 + CROP_MARGIN * fw), min(float(fh), y1 + CROP_MARGIN * fh)
        if (x1 - x0 < CROP_MIN_SIDE * fw or y1 - y0 < CROP_MIN_SIDE * fh
                or (x1 - x0) * (y1 - y0) > (1 - CROP_MIN_CUT) * fw * fh):
            self.box = self.fbox = None
            return
        self.fbox = tuple(int(round(v)) for v in (x0, y0, x1, y1))
        sx, sy = W / fw, H / fh
        self.box = (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))

    def _view(self, frame, *, coach=False):
        im = frame.crop(self.fbox) if self.fbox else frame.copy()
        side = max(im.size)
        if side < UPSCALE_TO:
            k = min(3, -(-UPSCALE_TO // side))
            im = im.resize((im.size[0] * k, im.size[1] * k), Image.NEAREST)
        im.thumbnail((IMG_SIDE, IMG_SIDE))
        self.view_box = self.box
        return grid_overlay(im) if GRID_OVERLAY and not coach else im

    def _looping(self):
        if len(self.log) < 4:
            return False
        last = list(self.log)[-4:]
        same = len({e['cmd'] for e in last}) == 1
        changes = [e['change'] for e in last if e['change'] is not None]
        return same and bool(changes) and max(changes) < 0.02

    def _brief(self, info):
        parts = []
        for key in ('title', 'genre'):
            if info.get(key):
                parts.append(f'{key.capitalize()}: {info[key]}')
        parts.append(f"Brief: {info.get('description', '')}")
        parts.append(f"Controls: {info.get('controls', '')}")
        return '\n'.join(parts)

    def _log_text(self, n, receipts=False):
        rows = []
        for e in list(self.log)[-n:]:
            ch = 'not seen yet' if e['change'] is None else f"{100 * e['change']:.1f}%"
            if receipts:
                state = e.get('ack', 'pending') + (' then replaced' if e.get('replaced') else '')
                rows.append(f"  {e['t']:.2f}s {e.get('source','')} {e['cmd'][:90]}{e.get('target_cells','')} / {e['tool']} {state} "
                            f"effect_frame={e.get('start')} observed change={ch}")
                continue
            source = f"Coach once ({e.get('ack','pending')}): " if e.get('source') == 'macro' else ''
            rows.append(f"  t={e['t']:.0f}s: {source}{e['cmd'][:90]} -> screen change while it ran: {ch}")
            if not receipts and e.get('unsent'):
                rows[-1] += '; not sent: ' + e['unsent'][:90]
        return '\n'.join(rows) if rows else '  (no player log yet; startup probes are separate)'

    def _warnings(self, refused, skey, measured=False):
        w = []
        if refused:
            w.append(f'The game refused your previous input: {refused}')
        if measured or self.turn_hold or (self.ctl and self.ctl.on):
            return '\n'.join(w)
        if self.frozen >= 3:
            w.append(f'Little visible change over {self.frozen} Actor decisions. Check progress or counters.')
        if self._looping():
            w.append('Same command 4 times with little visible change. Check its effect.')
        dead = sorted(self.noop.get(skey, ()))[:5]
        if dead:
            w.append('Previously little visible change here after: ' + ' | '.join(d[:60] for d in dead))
        return '\n'.join(w)

    def _time(self, info, el):
        rem = info.get('remaining_s')
        return f'Game time: {el:.0f} s played' + (f', {float(rem):.0f} s left.' if rem is not None else '.')

    def _act_prompt(self, info, el, refused, skey):
        text = [self._brief(info), self._time(info, el)]
        if self.notes:
            text.append('NOTES from your coach:\n' + self.notes)
        text.append('Recent inputs (oldest first):\n' + self._log_text(4))
        w = self._warnings(refused, skey)
        if w:
            text.append('WARNING: ' + w)
        if self.last_action == '[act] no parsed command':
            text.append('Last reply sent no input. Return commands only. To wait, write wait 200.')
        text.append('The screenshot is NOW. Your commands:')
        return '\n'.join(text)

    def _request_coach(self, info, el, refused, frame=None):
        if self.pending_plan is None and BACKGROUND_COACH.available():
            remaining = info.get('remaining_s')
            left = (600-el if remaining is None else float(remaining)) - 2
            if not self.convo.token_budget(left):
                return
            self.coach_reply_can_act = True
            request = self._plan_request(info, el, refused, frame)
            memory = self.convo.scratch, self.convo.helpers
            requested = self.ctl.report if self.ctl else ''
            self.pending_plan = BACKGROUND_COACH.start(request), self.game_epoch, memory, requested
            self.actor_advanced = False
            self.plan_t = el
            self.ignored = ''
            if self.ctl: self.ctl.cut = self.ctl.report = ''
            self.ctl_note = ''
            self.ctl_handoff = None

    def _plan_request(self, info, el, refused, frame=None):
        started = time.monotonic()
        e = self.run_entry
        macro = e and e['source']=='macro' and self.plan_t is not None and e['t']>=self.plan_t
        before = self.turn_before if self.turn_hold or macro else None
        imgs = self._plan_images(el, frame, before)
        self.turn_before = None
        now = imgs[-1][1]
        self.plan_box = self.view_box
        self.turn_reference = self.frames[-1][1], self.fbox
        text = ([] if self.convo.turns else [self._brief(info)]) + [self._time(info, el)]
        if self.convo.turns:
            pass
        elif self.journal:
            text.append(self._journal_text(el))
        elif self.notes:
            text.append('Your previous notes:\n' + self.notes)
        if not self.convo.turns:
            text.append(OPENING_MODE_PROMPT)
        text.append('Recent inputs (oldest first):\n' + self._log_text(8, receipts=True))
        if self.ignored:
            text.append(self.ignored)
        if self.plan_t is not None and not any(e['t'] >= self.plan_t for e in self.log):
            text.append('No new program submitted since last request. Earlier outcomes are history, not new events.')
        if self.probe_feedback:
            text.append(self.probe_feedback)
        if self.turn_hold and self.turn_experience.contrasts:
            text.append('Past observations, not rules (lost may mean occlusion). Compare predicted and actual endpoints, including unchanged positions. Test a different explanation before reusing a route.\n'
                        + '\n'.join(self.turn_experience.contrasts))
        w = self._warnings(refused, _screen_key(self.prev_small), bool(self.probe_feedback))
        if w:
            text.append('WARNING: ' + w)
        opening_grid = self.plan_grid and self.plan_t is None
        turns = bool((self.turn_hold or opening_grid) and not (self.ctl and self.ctl.on))
        if turns:
            t = ('Grid detected. Decide whether the game actually waits for input. If time-critical, reply MODE: live with a PLAN.'
                 if opening_grid else f'MODE turns: {self.turn_moves} moves so far. Check which actions actually ran.')
            live_motion = max(self.turn_live, self.turn_live_prev)
            if live_motion >= TURN_LIVE_EPS:
                t += (f' But with no input the screen kept changing by itself (up to '
                      f'{100 * live_motion:.1f}% a step): if things move on their own, the game is live.')
            text.append(t+' For turns, use the available tools or one ACT. A reset or skip is not proof of success.')
            history = self._turn_attempts()
            if history:
                text.append(history)
        if self.actor_misses:
            text.append(f'Actor replies without a parsed command: {self.actor_misses}. No new input sent for those replies.')
            self.actor_misses = 0
        if self.unsent:
            text.append(self.unsent)
            self.unsent = None
        if self.convo.tool_error:
            text.append(self.convo.tool_error)
            self.convo.tool_error = ''
        if self.search_report:
            text.append('Python execution:\n' +
                        '\n'.join(self.search_report))
            self.search_report = []
        brief = '' if turns else self._ctl_brief(el)
        if brief:
            text.append(brief)
        stopped_view = None
        if self.ctl_handoff and not turns:
            stopped_at, calls, reason, failed_src, stopped_view = self.ctl_handoff
            if reason not in brief or stopped_view is not None:
                text.append(f'Controller stopped at {stopped_at:.1f}s after {calls} calls: {reason}')
            if failed_src:
                text.append('Failed controller at this stop:\n' + failed_src)
        bb, self.big_before = self.big_before, None
        since = self.plan_t if self.plan_t is not None else -1
        action = before[0] if before else None
        review = self.play.followup()
        if review:
            text.append(review)
        event = self.play.take_event(max(since, action) if action is not None else since, action)
        trials = []
        if not macro and not turns and stopped_view is None and not (self.ctl and self.ctl.on):
            frames = dict(self.frames)
            trials = self.play.trials(self.log, frames, max(since, bb[2] if bb else -1), self.fbox)
        if stopped_view is not None and stopped_at < el:
            stopped_view.info['event_label'] = f'Controller stopped at {stopped_at:.2f}s'
            imgs = [(stopped_at, stopped_view), imgs[-1]]
            text.append(f'NOW at {el:.2f}s. Inputs after the stop are separate.')
            if event:
                text.append(event[3][:180])
        elif macro and before:
            imgs = imgs[-2:]
            imgs[0][1].info['event_label'] = f'Before submission at {before[0]:.2f}s'
            text.append(f"One-shot test: requested from {since:.2f}s, submitted at {e['t']:.2f}s, "
                        f"SDK {e.get('ack','pending')} effect_frame={e.get('start')}, NOW {el:.2f}s. "
                        "Compare the submission frame with NOW, not the earlier request.")
            if event:
                text.append(event[3][:180])
            if (bb and bb[2] > before[0]) or self.box != e.get('box'):
                text.append('Scene or viewport changed during the test. Do not infer motion across the cut.')
                self.convo.snapshot_dt = 0.
        elif trials:
            if event:
                text.append(f'Also observed at {event[1][0]:.2f}s: {event[3][:140]}')
            imgs = self._trial_images(trials, frames, el, now, text)
        elif event:
            before, transient, after, evidence = event
            imgs = [(r[0], self._view(Image.open(io.BytesIO(r[2])).convert('RGB'), coach=True))
                    for r in (before, transient, after) if r[0] < el] + imgs[-1:]
            labels = ['Approach', 'During change', 'After event (historical)'][:len(imgs)-1]
            for (t, im), label in zip(imgs, labels+['NOW, act here']):
                im.info['event_label'] = f'{label} at {t:.2f}s'
            text.append(self.play.describe(event, el))
            text.append('Approach to transient only. ' + change_report(imgs[0][1], imgs[1][1]))
            if 'resembles earlier' in evidence:
                trace = ' | '.join(dict.fromkeys(r[3][1][:160] for r in (before,transient)))
                self.play.returns.append(f'{transient[0]:.1f}s {evidence[:110]} Inputs: {trace}')
            self.play.last_event = (after[0], after[1])
        elif bb and bb[2] > since:
            imgs = [(bb[0], self._view(Image.open(io.BytesIO(bb[1])).convert('RGB'), coach=True)), imgs[-1]]
            text.append(f'Scene boundary: pre-change {bb[0]:.2f}s, then NOW. Check what changed and the current objective.')
        else:
            ages = ', '.join(f'{el-t:.1f} s ago' for t, _ in imgs[:-1])
            diff = self._diff_image(imgs[-2][1], imgs[-1][1]) if len(imgs) >= 2 else None
            text.append(f'Screenshots: {ages + ", " if ages else ""}NOW (last).')
            if diff is not None:
                text[-1] = text[-1].replace('NOW (last).', 'NOW, then CHANGES (changed pixels in color).')
                if self.turn_hold:
                    text.append(change_report(imgs[-2][1], imgs[-1][1]))
                diff.info['event_label'] = 'CHANGES only, not a scene'
                imgs.append((el, diff))
        if not event and bb and bb[2] > since and self.play.recent:
            self.play.last_event = (el, self.play.recent[-1][1])
        self.play.reported = el
        detail = self._inspect_target()
        if detail is not None:
            zoom, bounds = detail
            text[-1] = text[-1].replace("NOW (last)", "NOW")
            text.append(f'Extra detail of NOW near last input, bounds x1,y1,x2,y2={bounds}. '
                        'Use the full NOW grid for all actions.')
            zoom.info['event_label'] = 'NOW detail, not action coordinates'
            imgs.append((el, zoom))
        elif not self.turn_hold and self.ctl and self.ctl.inspection:
            note, pair = self.ctl.inspection
            self.ctl.inspection = None
            text[-1] = text[-1].replace("NOW (last)", "NOW")
            text.append(note)
            pair.info['event_label'] = 'Controller inspection'
            imgs.append((el, pair))
        if self.turn_experience.panel is not None:
            text = [s.replace('NOW (last).','NOW.') for s in text]
            text.append('Last image: changed margins only, timestamped BEFORE above AFTER for each input. '
                        'Compare visible counters with the same input and nearby lost/new marks. Ignore unrelated animation.')
            self.turn_experience.panel.info['event_label'] = 'Counters: before above after, paired by time'
            imgs.append((el,self.turn_experience.panel))
        for t, im in imgs:
            im.info.setdefault('event_label', f'{"NOW" if im is now else "History"} at {t:.2f}s')
        text = '\n'.join(text)
        self.skip_direction = self.opening_drag if self.plan_grid else None
        if self.opening_drag and not self.plan_grid:
            text += ('\nA navigation gesture can skip without credit. Check NOW. For a static page '
                     'use MODE: turns and only one explicitly requested gesture. Wait through transitions.')
        if self.plan_grid and turns:
            xs, ys = self.plan_grid
            _board_overlay(now, xs, ys)
            text += (f'\nGRID {len(xs)-1}x{len(ys)-1} on NOW: yellow labels col,row from 0. '
                     'For turns board targets write ACT: cell c r. Never use click with cell indices. click X Y uses 0..999 screen units.')
            if self.skip_direction:
                text += (f'\nControls: do not drag {self.skip_direction} to skip. Skips earn no credit. '
                         'After solving, wait for automatic advance before any navigation.')
            if self.turn_hold:
                text += (' Compare the last prediction with observed changes. Correct LEARNED from actual inputs, '
                         'keep useful prefixes and recheck what moves together before chaining.')
        c = self.convo
        c.controller = self.ctl.src if self.ctl else self.ctl_handoff[3] if self.ctl_handoff else ''
        c.coding = bool(turns and self.plan_grid)
        c.probe_board = None
        c.repeat_allowed = c.coding
        if self.plan_grid and not c.coding:
            x,y = self.plan_grid
            text += f'\nOptional grid {len(x)-1}x{len(y)-1}: cell col row from 0. Bare pairs here are screen points.'
        c.deep = bool(c.coding and (c.programming or c.reader.pending or any(a is not None for a in c.reader.moves)))
        rem = info.get('remaining_s')
        c.remaining = max(0., min(600.-el, float(rem)) if rem is not None else 600.-el)
        c.lifetime = min(c.remaining-2, COACH_LIFETIME)
        c.deadline = started+c.lifetime
        if c.coding:
            xs,ys = self.plan_grid
            if (len(xs)-1)*(len(ys)-1)<=144:
                data,crop = self.turn_reference
                def view(buf):
                    raw = Image.open(io.BytesIO(buf)).convert('RGB')
                    return raw.crop(crop) if crop else raw
                c.reader.ingest(view,crop,self.plan_grid)
                board = c.probe_board = c.reader.read(view(data),self.plan_grid)
                if board:
                    text += '\nNOW visual IDs (rows top down; match to image):\n' + '\n'.join(
                        ' '.join(map(str,r)) for r in board)
                    matches = [f"{i}~{v['shape']}+{v['rotation']}" for i,v in c.reader.describe(board).items()
                               if i!=v['shape']]
                    if matches:
                        text += '\nPossible same shape (ID~other+clockwise degrees): '+', '.join(matches[:12])
        if c.deep and c.reader.comparison:
            text += '\n'+c.reader.comparison
            c.reader.comparison = ''
        if c.deep:
            text += ('\nUse the extra budget only for reusable code or hard search. '
                     'For simple probes or known moves act promptly. Test learned rules on history before play.')
        track = 'board' if c.coding else 'manual' if turns else 'live'
        changed = c.trial or c.guide != track
        c.guide, c.trial = track, bool(trials and not c.turns)
        mode = 'trial' if c.trial else track
        guide = _mode_guide(mode)
        if c.helpers:
            text += '\nReusable: ' + _signatures(c.helpers)
        c.recovery_head = self._brief(info)+'\n'+guide+'\n'
        trims = c.trims
        self._convo_trim(info, el, imgs, text+'\n'+guide)
        if c.trims != trims or not c.messages:
            text += '\n'+guide
        elif changed:
            text += '\n'+_mode_guide(mode, include_analysis=False)
        return (SYSTEM_PLAN, [im for _, im in imgs], text, 'SCREEN:', T('PLAN_MAX_TOKENS'), 'plan',
                None, self.convo)

    def _trial_images(self, trials, frames, el, now, text):
        labels = {}
        if self.play.plan:
            text.append(f'Actor P{self.play.plan_id} issued at {self.play.issued:.2f}s: {self.play.plan}')
        text.append('SDK observations. Compare the predicted and observed effects. Combined inputs do not isolate individual keys.')
        for e in trials:
            (a, _), (b, _) = e['before'], e['after']
            frames.update((t,jpeg) for t,jpeg in (e['before'],e['after']) if jpeg)
            label = f"f{e['actor_frame']}→{e['observed_frame']}"
            labels.setdefault(a, []).append(f"Before input f{e['start']}")
            labels.setdefault(b, []).append(f"After input f{e['start']}")
            cut = ' replaced' if e.get('replaced') else ''
            text.append(f"Actor P{e['plan_id']} request→result {label}: {e['cmd']} accepted, SDK applied f{e['start']}{cut}, "
                        f"observed {e['observed_dt']:.2f}s after start.")
        imgs = []
        for t, names in labels.items():
            if t == el:
                continue
            im = self._view(Image.open(io.BytesIO(frames[t])).convert('RGB'), coach=True)
            im.thumbnail((640,640))
            im.info['event_label'] = ', '.join(names)+f' at {t:.2f}s'
            imgs.append((t,im))
        now.info['event_label'] = ', '.join(labels.get(el, []) + [f'NOW at {el:.2f}s'])
        text.append('Act on NOW (last).')
        return imgs + [(el, now)]

    def _stale_target(self, xy):
        data, crop = self.turn_reference
        before = Image.open(io.BytesIO(data)).convert('RGB')
        now = Image.open(io.BytesIO(self.frames[-1][1])).convert('RGB')
        if crop:
            before = before.crop(crop)
        if self.fbox:
            now = now.crop(self.fbox)
        if np.abs(_small(before) - _small(now)).mean() < 2 * TURN_LIVE_EPS:
            return False
        def patch(im):
            x, y = (round(v*(n-1)/999) for v,n in zip(xy,im.size))
            r = max(1, min(im.size)//24)
            area = max(0,x-r), max(0,y-r), min(im.width,x+r+1), min(im.height,y+r+1)
            return np.asarray(im.crop(area).resize((32,32)), np.int16)
        return (np.abs(patch(before)-patch(now)).max(-1) > CTL_TOL).mean() > .5

    def _turn_advice(self, fields):
        mode = fields.get('MODE','').strip()
        turns = _turn_mode(mode) or (not mode and self.turn_hold)
        act = fields.get('ACT', '').strip()
        if _stop_code(act):
            act = ''
        if re.search(r'\bcell\b', act, re.I):
            try:
                act = _map_cells(act, self.plan_grid)
            except ValueError as exc:
                self.unsent = f'Not sent ({exc}): {act}'
                act = ''
        issues=[]
        ops = parse_program('ACT: ' + act,issues,tap_keys=True) if act else []
        if issues and not _stop_code(act): self._missed(issues[0])
        busy = self.ctl is not None and self.ctl.on
        self.turn_live_prev, self.turn_live = self.turn_live, 0.0
        if busy and turns and ops and fields.get('_passive'):
            self._ctl_stop('coach switched to turns', self.last_elapsed)
            self.turn_t = self.last_elapsed
            busy = False
        if self.convo.guide in ('board','manual') and not busy and turns and not ops:
            self.turn_hold = True
            self.convo.tool_error = 'No valid ACT; nothing sent. Give one valid ACT or use python.'
            self.turn_ops, self.turn_until, self.turn_t = None, self.last_elapsed, self.last_elapsed
            return
        if turns and ops and not busy:
            self.turn_hold, self.turn_ops, self.turn_until = True, ops, None
            if len(ops)==1 and ops[0]['op']=='tap' and fields.get('PLAN'):
                ops[0]['hypothesis'] = fields['PLAN'][:160]
            self.turn_t = self.last_elapsed
        else:
            live = (_live_mode(mode) or (not mode and not self.turn_hold)) and not busy
            self.turn_hold, self.turn_ops, self.turn_until = False, (ops or None) if live else None, None
            self.turn_before = self.turn_window = None

    def _convo_trim(self, info, el, imgs, text):
        c = self.convo
        visual = sum(((im.width + 27) // 28) * ((im.height + 27) // 28) for _, im in imgs)
        reserve = visual + len(text.encode()) // 2 + 4096
        reserve += c.program_tokens
        if c.snapshot:
            reserve += 2048 + int(T('PLAN_MAX_TOKENS'))
        if not c.messages or c.tokens + reserve < CONVO_WINDOW:
            return
        keep = n = 0
        for cost in reversed(c.pair_tokens):
            if keep and keep + cost > CONVO_KEEP_TOKENS:
                break
            keep += cost
            n += 1
        cut = c.history_cut(len(c.messages) - 2*n)
        kept = c.messages[cut:]
        c.pair_tokens = c.pair_tokens[cut//2:]
        if not kept:
            c.messages, c.tokens = [], 0
            c.trims += 1
            COACH_STATS['trims'] += 1
            return
        kept[0] = json.loads(json.dumps(kept[0]))
        head = (self._brief(info) + '\n' + self._journal_text(el) + '\n(The earlier turns of this game were '
                'dropped to save memory; the replies listed above are yours from them.)\n\n')
        if self.play.returns:
            head += ('Observed possible returns, not proof of death. Recheck the last decision before each:\n'
                     + '\n'.join(self.play.returns) + '\n')
        first = kept[0]
        if isinstance(first['content'], list):
            for p in reversed(first['content']):
                if p.get('type') == 'text':
                    p['text'] = head + p['text']
                    break
        else:
            first['content'] = head + str(first['content'])
        c.messages, c.tokens = kept, 0
        c.trims += 1
        COACH_STATS['trims'] += 1

    def _diff_image(self, prev, cur):
        try:
            a = np.asarray(prev.convert('RGB'), dtype=np.int16)
            b = np.asarray(cur.convert('RGB'), dtype=np.int16)
            if a.shape != b.shape:
                return None
            mask = np.abs(a - b).max(axis=2) > DIFF_EPS
            if mask.mean() < DIFF_MIN_SHARE:
                return None
            out = (b.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.18 + 12).astype(np.uint8)
            out[mask] = b[mask].astype(np.uint8)
            return Image.fromarray(out)
        except Exception as e:
            print('diff image error:', repr(e)[:120])
            return None

    def _journal_text(self, el):
        rows = []
        for t, f in self.journal:
            parts = [f'{k}: {f[k]}' for k in ('SCREEN', 'LEARNED', 'PLAN', 'MODE', 'ACT') if f.get(k)]
            rows.append(f'[{max(0.0, el - t):.0f} s ago] ' + ' | '.join(parts))
        while len(rows) > 1 and sum(len(r) + 1 for r in rows) > JOURNAL_MAX_CHARS:
            rows.pop(0)
        return ('Your replies so far in this game (oldest first; this is your memory of the game: build on '
                'what you established, and change it where the screenshots now contradict it):\n' + '\n'.join(rows))

    def _early_grid(self, frame, el, obs, receipt):
        plan = self.search_plan
        e = plan.entry
        if plan.policy or not e or not self.turn_ops or plan.index+1 >= len(plan.steps):
            return
        expected = plan.steps[plan.index][1]
        last = e.pop('preview_match', None)
        held = getattr(obs, 'held', None) or {}
        if (expected is None or expected == plan.start or frame.size != plan.size
                or el-self.turn_t < .399 or e.get('ack')!='accepted' or e.get('replaced')
                or e.get('accepted') is False or e.get('change') is None or receipt.get('dropped')
                or held.get('keys') or held.get('buttons') or getattr(obs,'program_left_s',0)):
            return
        crop = self.turn_reference[1]
        grid = self.plan_grid
        if not isinstance(grid,_GutterGrid) or not grid.visible(frame):
            grid,_ = _board(frame,crop,None,self.desc)
        if not grid or type(grid) is not type(self.plan_grid) or any(
                len(a)!=len(b) or max(abs(x-y) for x,y in zip(a,b))>.01
                for a,b in zip(grid,self.plan_grid)):
            return
        trial = BoardReader()
        trial.shape = self.convo.reader.shape
        trial.tiles = self.convo.reader.tiles.copy()
        if trial.read(frame.crop(crop) if crop else frame,grid) != expected or len(trial.tiles)!=len(self.convo.reader.tiles):
            return
        e['preview_match'] = el
        if self.turn_still and last is not None and 0 < el-last <= .201:
            return grid

    def _policy_result(self, plan):
        result = plan.pending.result()
        rstate = getattr(plan, '_repeat_state', None)
        if getattr(rstate, 'score_box', None):
            self._set_score_box(rstate.score_box, getattr(rstate, 'score_box_fbox', self.fbox),
                                getattr(rstate, 'score_box_size', None))
        if isinstance(result, _PolicyEnd):
            plan.memory = None
            self.convo.scratch = result.scratch
            if result.scratch != '{}':
                self.search_report.append('Final mem (Python): ' + result.scratch[:500] + ('…' if len(result.scratch)>500 else ''))
        return result

    def _repeat_observation(self, plan, image, el):
        import copy
        state = copy.copy(self.convo)
        state.snapshot = (image,plan.previous,self.turn_reference[1],self.plan_grid)
        state.snapshot_time, state.snapshot_dt = el, el-plan.sample_time
        state.policy_clock = (el-plan.started, plan.sent, plan.entry['cmd'] if plan.entry else '')
        plan.sample_time, plan.previous = el, image
        plan._repeat_state = state
        return state

    def _check_search(self, frame, el, obs, receipt, tick_deadline=0, early_grid=None):
        plan = self.search_plan
        reason = ''
        e = plan.entry
        held = getattr(obs,'held',None) or {}
        crop = self.turn_reference[1]
        remaining = (getattr(obs,'info',None) or {}).get('remaining_s')
        if el>=598 or remaining is not None and float(remaining)<=2:
            reason = 'game budget exhausted'
        elif plan.policy and self.ctl and self.ctl.on:
            reason = 'live controller took control'
        elif receipt.get('dropped') or (e and receipt.get('ok') is False):
            reason = 'SDK refused or dropped input'
        elif plan.policy and plan.pending is not None and not plan.pending.done():
            return True
        elif frame.size != plan.size or (not plan.policy and len(plan.steps)>1
                and plan.steps[0][1] is None and self.fbox != crop):
            reason = 'viewport changed'
        elif e and (e.get('ack')!='accepted' or e.get('replaced') or e['change'] is None
                    or receipt.get('dropped') or e.get('accepted') is False):
            reason = 'unverified SDK execution: '+str(e.get('ack'))
        elif getattr(obs,'program_left_s',0) or (e and e.get('start') == getattr(obs,'frame',-1)):
            self.turn_still = 0
            return True
        elif held.get('keys') or held.get('buttons'):
            if not e and el < self.turn_t + TURN_SETTLE_MAX_S:
                return True
            reason = 'previous input still active'
        elif e and plan.start is not None and plan.policy and plan.pending is None and not e.get('sampled'):
            e['sampled'] = True
            return True
        elif plan.start is None:
            if self.fbox != crop:
                reason = 'viewport changed'
            elif plan.policy:
                if self.turn_ops:
                    return False
                if plan.pending is None:
                    if e:
                        batch = fmt_program([op for op,_ in plan.steps])
                        plan.recent.append(batch if obs.image == plan.previous else None)
                    state = self._repeat_observation(plan,obs.image,el)
                    plan.entry = None
                    plan.pending = BACKGROUND_COACH.pool.submit(_compute,state,'TOOL: python\nrepeat('+plan.policy+')',[],plan.memory)
                    return True
                try:
                    prop = self._policy_result(plan)
                except Exception as exc:
                    prop = str(exc)
                if not isinstance(prop,_GridPlan) or prop.policy != plan.policy:
                    reason = str(prop)[:250]
                else:
                    plan.pending, plan.steps, plan.memory = None, prop.steps, prop.memory
                    self.turn_ops = [op for op,_ in prop.steps]
                    if not self.turn_ops:
                        return True
                    if len(plan.recent)>1 and plan.recent[-2]==plan.recent[-1]==fmt_program(self.turn_ops):
                        reason = 'two identical frames after the same action'
            elif e:
                plan.index += 1
                plan.entry = None
                if not self.turn_ops: self.turn_ops = plan.batch()
        elif e and self.turn_still < 3 and not plan.policy and early_grid is None:
            reason = 'board still moving'
        else:
            grid = early_grid or self.plan_grid
            if early_grid is None and not (plan.policy and isinstance(grid,_GutterGrid) and grid.visible(frame)):
                grid,_ = _board(frame,crop,self.board_cache,self.desc)
            if not grid and el < (self.turn_until if e else self.turn_t) + TURN_SETTLE_MAX_S:
                return True
            if not grid or any(len(a)!=len(b) or max(abs(x-y) for x,y in zip(a,b))>.01
                               for a,b in zip(grid,self.plan_grid)):
                reason = 'grid changed or lost'
            else:
                known = len(self.convo.reader.tiles)
                current = frame.crop(crop) if crop else frame
                cur = self.convo.reader.read(current, self.plan_grid if plan.policy else grid)
                if cur is None:
                    reason = 'visual ID budget exhausted'
                elif not e:
                    if plan.policy and plan.pending is not None:
                        try:
                            proposal = self._policy_result(plan)
                        except Exception as exc:
                            proposal = 'Policy error: '+str(exc)[:160]
                        plan.pending = None
                        if (isinstance(proposal,_GridPlan) and proposal.policy==plan.policy
                                and proposal.start==cur):
                            plan.start, plan.steps, plan.memory = cur, proposal.steps, proposal.memory
                            plan.options = proposal.options
                            self.turn_ops = [plan.steps[0][0]]
                            self.search_report.append('Recomputed first action on current board.')
                        else:
                            reason = 'unstable first board or policy stopped: '+str(proposal)[:160]
                    elif cur != plan.start and plan.policy:
                        state = self._repeat_observation(plan,obs.image,el)
                        plan.pending = BACKGROUND_COACH.pool.submit(
                            _compute,state,'TOOL: python\nrepeat('+plan.policy+')',cur,plan.memory,current)
                        return True
                    elif cur != plan.start:
                        if plan.index==0 and el-self.turn_t < 1.0:
                            return True
                        reason = 'board changed while computing'
                else:
                    settled_key = e.get('tool')=='press_key' and self.turn_still>=2 and el-self.turn_t>=.599
                    if plan.policy and cur == plan.start and not settled_key and el < self.turn_t + TURN_SETTLE_MAX_S:
                        return True
                    expected = plan.steps[plan.index][1]
                    diff = [(x,y,a,b) for y,row in enumerate(cur)
                            for x,b in enumerate(row) if (a:=plan.start[y][x])!=b]
                    if not diff and (not plan.policy or expected is not None):
                        reason = 'no visible tile change'
                    elif expected is not None and cur!=expected:
                        mismatch = [(x,y,expected[y][x],b) for y,row in enumerate(cur)
                                    for x,b in enumerate(row) if b!=expected[y][x]]
                        reason = 'mismatch (col,row,predicted,seen) '+str(mismatch[:5])
                    ranked_retry = not diff and plan.policy and plan.options is not None and not reason
                    if plan.policy and not reason and not ranked_retry and (plan.pending is None or cur!=plan.observed):
                        if plan.pending is not None and plan.retried:
                            reason = 'board kept changing during calculation'
                        else:
                            import copy
                            plan.retried = plan.pending is not None
                            plan.observed = cur
                            state = self._repeat_observation(plan,obs.image,el)
                            state.reader = copy.copy(self.convo.reader)
                            state.reader.history = state.reader.history.copy()
                            state.reader.moves = state.reader.moves.copy()
                            state.reader.boundaries = state.reader.boundaries.copy()
                            state.reader.record(e['cmd'],plan.start,cur,self.plan_grid,expected)
                            plan.pending = BACKGROUND_COACH.pool.submit(
                                _compute,state,'TOOL: python\nrepeat('+plan.policy+')',cur,plan.memory,current)
                            if (expected is not None or plan.retried or e.get('tool')!='press_key'
                                    or len(self.convo.reader.tiles)!=known or tick_deadline<=time.monotonic()):
                                return True
                            from concurrent.futures import wait
                            if not wait([plan.pending],timeout=max(0,tick_deadline-time.monotonic())).done:
                                return True
                    self.convo.reader.record(e['cmd'],plan.start,cur,self.plan_grid,expected)
                    reader = self.convo.reader
                    seen = next((i for i,(_,b,_) in reversed(list(enumerate(reader.history))) if diff and b==cur),None)
                    tag = f' matches board before #{seen}' if seen is not None else ''
                    self.search_report.append(f'#{len(reader.moves)-1} {reader.moves[-1]} ok changes {diff[:5]}{tag}')
                    if not plan.policy and len(self.search_report)>14:
                        self.search_report[1:-12] = [f'{plan.index} earlier moves checked; last changes:']
                    if not reason and not plan.policy and expected is None and self.turn_ops:
                        loop = seen is not None and seen >= len(reader.history)-1-plan.index
                        if loop or reader.boundaries[-1] or reader._boundary(plan.start,cur,plan.start):
                            reason = 'possible reset or new board'
                        elif self.turn_ops[0]['op'] in ('click','drag'):
                            prior = Image.open(io.BytesIO(plan.previous)).convert('RGB')
                            if _target_vacated(prior.crop(crop) if crop else prior,current,self.turn_ops[0]['xy']):
                                reason = 'next target appears to have disappeared'
                    if plan.policy and not reason:
                        plan.recent.append((plan.start,plan.steps[0][0]))
                        self.search_report = self.search_report[:1]+self.search_report[1:][-12:]
                        try:
                            if ranked_retry:
                                proposal = plan
                                while plan.options and (cur,plan.options[0][0]) in plan.recent:
                                    plan.options.pop(0)
                                if plan.options:
                                    plan.steps = [plan.options.pop(0)]
                                else:
                                    proposal = 'ranked keys exhausted without visible change'
                            else:
                                proposal = self._policy_result(plan)
                        except Exception as exc:
                            proposal = 'Policy error: '+str(exc)[:200]
                        if not isinstance(proposal,_GridPlan) or proposal.policy!=plan.policy:
                            reason = str(proposal)[:500]
                        elif (cur,proposal.steps[0][0]) in plan.recent:
                            reason = 'repeated board and same action'
                        else:
                            plan.memory,plan.options = proposal.memory,proposal.options
                            plan.steps,plan.pending = proposal.steps,None
                            self.turn_ops = [plan.steps[0][0]]
                    else:
                        if not reason:
                            plan.index += 1
                            if not self.turn_ops:
                                self.turn_ops = plan.batch()
                    plan.start = cur
        if reason or not self.turn_ops:
            if not plan.policy:
                self.search_report.append(plan.progress())
            if reason:
                self.search_report.append('Stopped: '+reason+'. Not sent: '+(fmt_program(self.turn_ops) if self.turn_ops else 'none'))
            self._finish_program(el)

    def _finish_program(self, el):
        plan = self.search_plan
        if plan is not None and plan.policy and plan.memory:
            scratch = plan.memory[0]
            if len(scratch.encode()) <= 32768:
                self.convo.scratch = scratch
            else:
                self.search_report.append('Final mem exceeds 32 KiB. Previous game memory kept.')
        self.search_plan = self.turn_ops = None
        self.turn_hold = self.convo.guide != 'live'
        self.program_wait = not self.turn_hold
        self.turn_until = el if self.turn_hold else None

    def _read_advice(self, out, el, *, allow_actions=True):
        if not allow_actions:
            return
        program = isinstance(out,(_Install,_GridPlan))
        fields = getattr(out,'fields',{}) if program else advice_fields(out,self.convo.guide)
        if fields.get('SCORE_BOX'):
            nums = [int(x) for x in re.findall(r'\d+', fields['SCORE_BOX'])[:4]]
            if len(nums) == 4:
                x0, y0, x1, y1 = nums
                box = (max(0,min(999,min(x0,x1))), max(0,min(999,min(y0,y1))),
                       max(0,min(999,max(x0,x1))), max(0,min(999,max(y0,y1))))
                ref_jpeg, ref_fbox = self.turn_reference if self.turn_reference else (None, self.fbox)
                ref_size = Image.open(io.BytesIO(ref_jpeg)).size if ref_jpeg else None
                self._set_score_box(box, ref_fbox, ref_size)
        notes = {k: fields[k] for k in ('SCREEN', 'LEARNED', 'PLAN') if fields.get(k)}
        kept = {k: fields[k][:JOURNAL_FIELD_MAX] for k in ('SCREEN', 'LEARNED', 'PLAN', 'MODE', 'ACT')
                if fields.get(k)}
        if kept:
            self.journal.append((el, kept))
            del self.journal[:-JOURNAL_N]
        if isinstance(out,_Install):
            if self.search_plan is not None:
                self._missed('Controller not installed: Python plan still running.')
            else:
                installed = self._install_controller(out)
                if installed:
                    self.turn_hold = self.program_wait = False
                    self.turn_ops = self.turn_until = None
                if installed and self.note_view and self.note_view != self.turn_reference:
                    self.notes = self.notes.partition('\n')[2]
                    self.note_view = None
                if getattr(out,'probe',''):
                    self.ctl_note += '\n'+out.probe
            return
        if isinstance(out,_GridPlan):
            if self.ctl and self.ctl.on:
                self._ctl_stop('coach submitted a Python program', self.last_elapsed)
            self.program_wait = False
            out.entry, out.index, out.sent = None, 0, 0
            out.size = Image.open(io.BytesIO(self.turn_reference[0])).size
            if out.policy:
                self.convo.program_tokens = 6144
                out.started = self.last_elapsed
                out.sample_time = getattr(self.convo,"snapshot_time",el)
                out.recent = deque(maxlen=8)
                out.previous = self.turn_reference[0]
            self.search_plan = out
            self.search_report.append((f'repeat({out.policy}) ' if out.policy else '')+str(out))
            self.turn_hold,self.turn_until,self.turn_t = True,None,self.last_elapsed
            self.turn_ops = out.batch()
            return
        if isinstance(out,_PolicyEnd):
            self.search_report.append(str(out))
            self._finish_program(self.last_elapsed)
            self.convo.scratch = out.scratch
            return
        if out in (_OUT_OF_TIME, _INCOMPLETE, _NO_PLAN):
            self.convo.tool_error = self.convo.tool_error or out.removeprefix('SCREEN: ')
            if self.turn_hold or self.convo.repeat_allowed:
                self.turn_hold = True
                self.turn_ops, self.turn_until, self.turn_t = None, self.last_elapsed, self.last_elapsed
            return
        self.program_wait = False
        if 'CODE' in fields:
            out = 'CODE: ' + fields['CODE']
        code = re.search(r'(?im)^[ 	*#]*CODE[ 	*]*:', out)
        fields['_passive'] = not code or _stop_code(out[code.end():])
        if code or not _turn_mode(fields.get('MODE', '')):
            self._ctl_advice(out)
        entering = not self.turn_hold and not self.turn_moves and self.actor_advanced
        self._turn_advice(fields)
        once = bool(self.turn_ops and not self.turn_hold)
        if once:
            notes.pop('PLAN', None)
            if self.play.plan:
                notes['PLAN'] = self.play.plan
        if notes:
            self.notes = '\n'.join(f'{k}: {notes[k]}' for k in notes)
            self.note_view = self.turn_reference if 'SCREEN' in notes else None
            if not once:
                self.play.publish(notes.get('PLAN', ''), self.last_elapsed)
        if (entering and self.turn_hold and self.turn_ops and self.turn_reference and self.frames
                and self.turn_ops[0]['op'] in ('click', 'clicks', 'drag')
                and self._stale_target(self.turn_ops[0]['xy'])):
            self.unsent = 'Not sent (view and target changed during Actor play). Recheck NOW: '+fmt_program(self.turn_ops)
            self.turn_ops, self.turn_until = None, self.last_elapsed
            return
        if self.turn_ops or not self.turn_hold:
            self.convo.stalled_tools = 0
        act = fields.get('ACT','')
        if act and not _stop_code(act) and not self.turn_ops:
            why = ('controller active' if self.ctl and self.ctl.on else
                   'invalid or unsupported command')
            self._missed(f'Unsent ACT ({why}): {act[:220]!r}')

    def _live_change(self, previous, small, delta, el, refused):
        changed = delta > BIG_CHANGE
        if (self.turn_hold or self.search_plan is not None or refused or previous is None
                or self.convo.guide != 'live'):
            pending, self.live_boundary = self.live_boundary, None
            return changed or pending is not None
        if self.live_boundary is None:
            if not changed:
                return False
            self.live_boundary = (previous, el, self.fbox)
        before, start, box = self.live_boundary
        returned = box == self.fbox and np.abs(before-small).mean() < BIG_CHANGE / 4
        if not returned and el-start < 0.39:
            return None
        self.live_boundary = None
        if returned and self.ctl and self.ctl.on:
            self.ctl.last = ''
        return not returned

    def _observe_controller(self, frame, el, held, changed, reduced=None):
        defer = self.turn_hold and self.ctl is None
        if len(self.ctl_deferred) == self.ctl_deferred.maxlen and self.ctl_track.view is not None:
            self.ctl_track.reset()
            self.ctl_track.sources.clear()
            self.ctl_samples.clear()
            self.ctl_vnow = None
        self.ctl_deferred.append((frame, self.fbox, el, held, changed))
        if not defer:
            self._flush_controller(reduced)

    def _flush_controller(self, reduced=None):
        while self.ctl_deferred:
            frame, box, el, held, changed = self.ctl_deferred.popleft()
            try:
                self.ctl_vnow = reduced.result() if reduced and not self.ctl_deferred else ctl_view(frame, box)
                self.ctl_track.sources.append((self.ctl_vnow, frame, box))
                sources = self.ctl_track.sources
                changed = changed or (len(sources)>1 and sources[-2][2]!=box)
                if changed:
                    self.ctl_samples.clear()
                self.ctl_samples.append((el,self.ctl_vnow))
                self.ctl_track.update(self.ctl_vnow, el, held, scene_change=changed)
                if changed:
                    self.ctl_track.prev = None
            except Exception as e:
                print('ctl tracker error:', repr(e)[:160])
                self.ctl_vnow = None

    def _ctl_step(self, frame, el, delta, refused, W, H, skey, held=None, busy=False):
        c = self.ctl
        why = ('scene change' if delta > BIG_CHANGE else
               'input refused: ' + refused[:60] if refused else '')
        if c.pending and (pixels := c.pending[0]._pixels) and (pixels[0].size != frame.size or pixels[1] != self.fbox):
            why = 'viewport changed'
        if not why:
            self.ctl_prev, self.ctl_cur = self.ctl_cur, (self.ctl_vnow if self.ctl_vnow is not None
                                                        else ctl_view(frame, self.fbox))
            c.still = c.still + 1 if ctl_still(self.ctl_cur, self.ctl_prev) else 0
            self.win_active = 0.0
            if c.still >= CTL_STILL and not c.pending:
                why = 'frozen screen'
        if not why:
            if getattr(self, 'macro_wait', False) and self.run_entry['t'] == c.last_t:
                self.last_action = '[ctl] (commit) ' + c.last
                return Action('skip'), 0.0
            tracker,read = self.ctl_track,None
            if getattr(c.fn,'reads',False) and not c.pending:
                tracker = _TrialView(tracker,el)
                view = frame.crop(self.fbox) if self.fbox else frame
                cache,lock = self.convo.look_cache,self.convo.look_lock
                def read(*args, question='Read the exact visible text, numbers, or card rank/suit. Be concise and literal. If unreadable, say ?.'):
                    if args and isinstance(args[-1],str):
                        *args,question = args
                    box = args[0] if len(args)==1 else args
                    return MANAGER.look(view,box,question,cache,lock)
            text, fail = c.call(self.ctl_cur, self.ctl_prev, el, tracker, held, busy, read, _READ_POOL)
            self.mode = 'ctl'
            if fail:
                if c.errors < CTL_MAX_ERR:
                    self.last_action = '[ctl] error: ' + fail[:100]
                    return Action('skip'), 0.0
                why = 'error: ' + fail
            elif text.upper().startswith('DONE'):
                why = 'it returned ' + text[:200]
                self.program_wait = True
            elif not text or (text == c.last and el - c.last_t < CTL_RESEND_S
                              and text.lower().startswith(('hold ', 'keys ', 'move '))
                              and len(c.ops) == 1 and not c.ops[0].get('ms')):
                self.last_action = '[ctl] (keep) ' + c.last
                return Action('skip'), 0.0
            else:
                ops = c.ops
                if ops:
                    if text == c.last and self.run_entry and (el + 0.20 < self.commit_until - 0.05
                            or (getattr(self, 'ctl_tail_pending', False) and c.last_t == self.run_entry['t']
                                and any(o['op'] == 'tap' or o.get('keys') for o in ops[:-1])
                                and ops[-1]['op'] == 'hold' and ops[-1]['ms'] is None)):
                        self.last_action = '[ctl] (commit) ' + c.last
                        return Action('skip'), 0.0
                    c.last, c.last_t = text, el
                    return self._send(ops, W, H, el, skey), 0.0
                c.errors += 1
                c.err = 'unreadable command ' + repr(text[:60])
                if c.errors < CTL_MAX_ERR:
                    self.last_action = '[ctl] ' + c.err
                    return Action('skip'), 0.0
                why = 'error: ' + c.err
        self._ctl_stop(why, el, drop=why.startswith('error'))
        stopped_view = self._view(frame, coach=True) if self.pending_plan else None
        self.ctl_handoff = (el, c.n, why, c.src if why.startswith('error:') else '', stopped_view)
        return None

    def _set_score_box(self, box, fbox=None, size=None):
        box = tuple(box)
        if size is None and self.frames:
            size = Image.open(io.BytesIO(self.frames[-1][1])).size
        self.score_box = self.convo.score_box = box
        self.convo.score_box_fbox = fbox
        self.convo.score_box_size = size
        if fbox and size:
            fw, fh = size
            fx0, fy0, fx1, fy1 = fbox
            vw, vh = max(1, fx1 - fx0), max(1, fy1 - fy0)
            px0 = fx0 + box[0] * max(0, vw - 1) / 999
            px1 = fx0 + box[2] * max(0, vw - 1) / 999
            py0 = fy0 + box[1] * max(0, vh - 1) / 999
            py1 = fy0 + box[3] * max(0, vh - 1) / 999
            self.score_box_full = (
                max(0, min(999, round(px0 * 999 / max(1, fw - 1)))),
                max(0, min(999, round(py0 * 999 / max(1, fh - 1)))),
                max(0, min(999, round(px1 * 999 / max(1, fw - 1)))),
                max(0, min(999, round(py1 * 999 / max(1, fh - 1)))),
            )
        else:
            self.score_box_full = None if fbox else box
        self._score_box_src = (box, fbox, size)

    def _sample_score(self, frame=None, jpeg=None, ctl=None, force=False):
        if getattr(self.convo, 'score_box', None):
            src = (tuple(self.convo.score_box), getattr(self.convo, 'score_box_fbox', None),
                   getattr(self.convo, 'score_box_size', None))
            if src != self._score_box_src:
                self._set_score_box(*src)
        target = ctl or self.ctl
        if not self.score_box or target is None or not target.on or not MANAGER.ready():
            return
        if not force and self._score_future is not None and not self._score_future.done():
            return
        if frame is None and jpeg is None:
            if not self.frames:
                return
            jpeg = self.frames[-1][1]
        if self.score_box_full is not None:
            box, fbox = self.score_box_full, None
        else:
            box, fbox = self.score_box, self.fbox
        cache, lock = self.convo.look_cache, self.convo.look_lock
        def _run():
            try:
                im = frame if frame is not None else Image.open(io.BytesIO(jpeg)).convert('RGB')
                crop_view = im.crop(fbox) if fbox else im
                w, h = crop_view.size
                lo_x, hi_x = sorted(round(max(0, min(999, x)) * (w - 1) / 999) for x in (box[0], box[2]))
                lo_y, hi_y = sorted(round(max(0, min(999, y)) * (h - 1) / 999) for y in (box[1], box[3]))
                if hi_x + 1 - lo_x < 2 or hi_y + 1 - lo_y < 2:
                    return
                patch = np.asarray(crop_view.crop((lo_x, lo_y, hi_x + 1, hi_y + 1)), np.int16)
                prev_patch = getattr(target, '_score_patch', None)
                if not force and prev_patch is not None and prev_patch.shape == patch.shape and int(np.abs(patch - prev_patch).max()) < 12:
                    return
                ans = MANAGER.look(crop_view, box,
                                   'Read ONLY the single numeric score or wave number. If none visible, say ?.',
                                   cache=cache, lock=lock)
                if target.record_score(ans):
                    target._score_patch = patch
            except Exception:
                pass
        self._score_future = _SCORE_POOL.submit(_run)

    def _ctl_stop(self, why, el, drop=False):
        c = self.ctl
        if c is None:
            return
        sample_jpeg = (self.frames[-2][1] if why == 'scene change' and len(self.frames) >= 2
                       else self.frames[-1][1] if self.frames else None)
        self._sample_score(jpeg=sample_jpeg, ctl=c, force=True)
        if c.on:
            c.pause(el)
            self.ctl_events.append(f'stop {el:.1f}s after {c.n} calls: {why}')
            c.stop_t = el
        c.effect = None
        c.on, c.stopped = False, why
        self.ctl_cur = self.ctl_prev = None
        if drop:
            self.ctl_note = self.ctl_note or f'your last controller was dropped: {why}'
            self.ctl = None
            self.macro_note = ''

    def _ctl_resume(self, compiled=None):
        c = self.ctl
        el = self.last_elapsed
        if not c.on:
            if c.fn is None:
                c.fn, error = (compiled, '') if compiled else ctl_compile(c.src)
                if c.fn is None:
                    self._missed(f'Controller not resumed: {error}')
                    return
            c.resume(el)
            suffix = ' (same code)' if compiled else ''
            self.ctl_events.append(f'resume {el:.1f}s{suffix}')
            c.still = 0
            c.last, c.last_t = '', el
        c.on, c.errors, c.stopped = True, 0, ''

    def _missed(self, note):
        self.unsent = (self.unsent+'\n' if self.unsent else '') + note

    def _ctl_advice(self, out):
        m = re.search(r'(?im)^[ \t*#]*CODE[ \t*]*:', out)
        rest = out[m.end():] if m else ctl_unlabelled_block(out)
        if rest is None:
            return
        if not m and rest.startswith('def control('):
            return self._install_controller(rest)
        head = rest.strip().splitlines()[0].strip().strip('`*_').lower().rstrip('.!') if rest.strip() else ''
        if 'def control' not in rest:
            if head == 'keep' and self.ctl is not None:
                self.ctl.keeps += 1
                self._ctl_resume()
            elif match := _ROLLBACK.fullmatch(head):
                version = match[1]
                src = self.previous_controller if not version else (
                    self.ctl.src if self.ctl and str(self.ctl.version) == version and not self.ctl.errors
                    and self.ctl.first_input and self.ctl.first_input['ack'] == 'accepted'
                    else next((s for s, run in self.programs.items() if str(run[0]) == version), None))
                if src:
                    self._install_controller(src, fresh=True)
                else:
                    self._missed(f'Unavailable in this game: {head}. Saved: '+', '.join(f'v{r[0]}' for r in self.programs.values()))
            elif _stop_code(head):
                if self.ctl is not None:
                    self._ctl_stop('the coach said none', self.last_elapsed)
                    self._remember_controller()
                    self.ctl = None
                    self.macro_note = ''
            elif head:
                why = 'no controller to keep' if head.startswith('keep') else 'missing def control(s)'
                self._missed(f'Unparsed CODE ({why}): {rest.strip()[:220]!r}')
            return
        self._install_controller(ctl_source(rest))

    def _remember_controller(self):
        c = self.ctl
        if c and not c.errors and c.first_input and c.first_input['ack'] == 'accepted':
            self.previous_controller = c.src
            end_t = c.stop_t if not c.on else self.last_elapsed
            e = c.first_input
            note = f'({c.activity(end_t)}), first accepted: '+(e.get('cmd') or e['tool'])[:80]
            if e.get('change') is not None:
                note += f" (screen change {e['change']:.1%})"
            if log := c._signal():
                note += ' program log: '+log
            self.programs[c.src] = c.version, c.t0, end_t, c.n, note, c.stopped or 'replaced', c.scores

    def _install_controller(self, code, fresh=False):
        el = self.last_elapsed
        tested, code = isinstance(code,_Install), str(code)
        note = ''
        fn, err = ctl_compile(code)
        if fn is not None and not tested and (fresh or self.ctl is None or self.ctl.src != code):
            self._flush_controller()
            t_err, note = ctl_trial(fn, code, list(self.ctl_samples), self.ctl_track)
            if t_err:
                fn, err = None, t_err
            else:
                fn, err = ctl_compile(code)
        if fn is None:
            self._missed(f'CODE never installed ({err}): {code[:220]!r}')
            self.ctl_events.append(f'reject {el:.1f}s: {err}\n{code[:1500]}')
            return
        if not fresh and self.ctl is not None and self.ctl.src == code:
            self._ctl_resume(fn)
            return self.ctl.on
        pending = self.ctl.report if self.ctl else ''
        if self.ctl and self.ctl.on:
            self._sample_score(force=True)
        self._remember_controller()
        if self.previous_controller == code:
            self.previous_controller = None
        prior = self.programs.get(code)
        self.ctl = Controller(fn, code, el)
        self.convo.installed_helpers = self.convo.helpers
        self.ctl.trims = self.convo.trims
        self._sample_score(ctl=self.ctl, force=True)
        if prior:
            self.ctl.version = prior[0]
        else:
            self.ctl_next_ver += 1
            self.ctl.version = self.ctl_next_ver
        self.convo.program_tokens = 6144
        self.macro_note = ''
        self.ctl_note = '\n'.join(filter(None, (note,'Previous controller requested review: '+pending if pending else '')))
        self.ctl_cur = self.ctl_prev = None
        self.ctl_events.append(f'start {el:.1f}s:\n{code}')
        return True

    def _ctl_brief(self, el):
        parts = []
        try:
            self._flush_controller()
            tr = self.ctl_track
            if tr.view is not None:
                cur, prev = tr.view, tr.prev
            else:
                tr = None
                fr = list(self.frames)
                cur = ctl_view(Image.open(io.BytesIO(fr[-1][1])).convert('RGB'), self.fbox)
                prev = ctl_view(Image.open(io.BytesIO(fr[-2][1])).convert('RGB'), self.fbox) if len(fr) >= 2 else None
            parts.append(f'NOW s.img.shape={cur.shape} [row,col,RGB]; s.region(x0,y0,x1,y1), s.blobs(mask), s.rgb(x,y) use 0..999.')
            parts.append('COLOURS now (approximate rgb, share of the game area, blobs as center x,y wxh on the '
                         '0-999 grid; static = unchanged for 5 s):\n' + ctl_palette(cur, prev, tracker=tr))
        except Exception as e:
            print('ctl palette error:', repr(e)[:160])
        if self.ctl is not None:
            self._sample_score()
            if getattr(self, 'macro_note', ''):
                parts.append(self.macro_note)
            show_src = (not self.ctl.on) or bool(self.ctl.err) or self.ctl.blind() or (self.convo.trims > getattr(self.ctl, 'trims', 0))
            head = f'CONTROLLER: v{self.ctl.version} ' + self.ctl.status(el)
            parts.append(head + ('\n' + self.ctl.src if show_src else ' (code unchanged in history above)'))
        else:
            parts.append('CONTROLLER: none')
        saved = [f'v{v} {a:.1f}-{b:.1f}s {n} calls, {note}, {why}{Controller.score_summary(scores)}'
                 for src,(v,a,b,n,note,why,scores) in self.programs.items() if not self.ctl or src != self.ctl.src]
        if saved:
            parts.append('Saved runs (CODE: rollback vN, fresh state):\n'+'\n'.join(saved))
        if self.ctl_note:
            parts.append(self.ctl_note)
        return '\n'.join(parts)

    def _plan_images(self, el, frame=None, before=None):
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        for age in ((8.0,) if before else (8.0, 3.0)):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        if before and before[0] < now[0]:
            chosen = [f for f in chosen if f[0] < before[0]] + [before]
        if self.convo.turns:
            chosen = chosen[-1:]
        if frame is None:
            frame = Image.open(io.BytesIO(now[1])).convert('RGB')
        earlier = [(t, self._view(Image.open(io.BytesIO(j)).convert('RGB'), coach=True)) for t, j in chosen]
        if self.ctl and self.ctl.on:
            self.plan_grid = self.board_cache = None
        else:
            self.plan_grid, self.board_cache = _board(frame, self.fbox, self.board_cache, self.desc)
        before, self.ordinary_before = self.ordinary_before, None
        entries = self.turn_experience.pending
        if (before and self.turn_hold and self.plan_grid and before[2]==self.fbox and entries
                and all(e.get('ack')=='accepted' and e.get('accepted') is not False
                        and not e.get('replaced') and e['change'] is not None for e in entries)):
            self.convo.reader.pending.append(('; '.join(e['cmd'] for e in entries),before[0],
                                              now[1],before[1],self.plan_grid,self.fbox))
        self.convo.snapshot_time = now[0]
        self.convo.snapshot_dt = now[0] - chosen[-1][0] if chosen else 0.
        self._flush_controller()
        tr = self.ctl_track
        snap_key = (now[1], self.fbox) if tr.t == now[0] else None
        self.convo.sense = _TrialView(tr, tr.t, self.ctl_samples, key=snap_key) if tr.view is not None else None
        self.convo.snapshot = (now[1], chosen[-1][1] if chosen else None, self.fbox, self.plan_grid)
        self.probe_feedback = self.turn_experience.feedback(frame,self.plan_grid if self.turn_hold else None,self.fbox)
        return earlier + [(now[0], self._view(frame, coach=True))]
MODEL_AGENT = QwenAgent


class Agent(Opening):
    def __init__(self):
        super().__init__()
        self.gemma = MODEL_AGENT()

    def reset_game(self):
        self.last_elapsed = float('inf')
        self._new_game(None)

    def _new_game(self, info):
        super()._new_game(info)
        if getattr(self, 'gemma', None) is not None:
            if hasattr(self.gemma, 'reset_game'):
                self.gemma.reset_game()
            else:
                self.gemma.last_action = 'none'

    def step(self, obs, tools):
        began = time.time()
        la = getattr(obs, 'last_action', None) or {}
        restarted = any(d.get('code') in ('reload', 'relaunch') for d in (la.get('dropped') or []))
        if restarted or obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not la and self.steps > 0):
            self._new_game(obs.info)
        self.last_elapsed = obs.elapsed_s
        self.steps += 1
        ctl = getattr(self.gemma, 'ctl', None)
        playing = bool(ctl and ctl.on)
        scene = self.last_scene if getattr(self, '_scene_jpeg', None) == obs.image else None
        if playing:
            pending = _LIVE_DECODE.submit(Scene, obs.image) if scene is None else None
            action = self.gemma.step(obs, tools)
            if pending:
                scene = pending.result()
        elif scene is None:
            scene = Scene(obs.image)
        self._menu_state(obs, scene)
        g = self.gemma
        if (self.on_menu and self.candidates and not playing and not getattr(g, 'turn_hold', False)
                and obs.elapsed_s <= PROBE_OPEN_S and getattr(g,'plan_t',None) is None):
            option = self._start_candidate(obs)
            if option is not None or obs.elapsed_s - self.menu_since < START_PATIENCE_S:
                action = self._play_candidate(option, obs.info) if option else Action('skip')
                self.previous = option.label if option else 'skip'
                if getattr(g, 'next_entry', None) or getattr(g, 'run_entry', None):
                    g._observe_frame(obs, obs.info, obs.elapsed_s, la, _refusal(la))
                    if option:
                        g.next_entry = dict(source='Menu', cmd=option.label, t=obs.elapsed_s, tool=action.tool,
                                            change=None, active=0.0, commit=0.0)
                self.step_s = time.time() - began
                return action
        if not playing:
            action = self.gemma.step(obs, tools)
        self.previous = self.gemma.last_action
        self.step_s = time.time() - began
        return action

    last_action = property(lambda self: self.previous)
    thought_s = property(lambda self: self.step_s)
if SAMPLE_ROUTES:
    _oz_modules_dir = _oz_tempfile.TemporaryDirectory(prefix='gga-solvers-')
    _OZ_MODULE_ROOT = Path(_oz_modules_dir.name)
    sys.path.insert(0, str(_OZ_MODULE_ROOT))
    _raw = _NB_SOLVERS.read_bytes()
    if hashlib.sha256(_raw).hexdigest() != _NB_SOLVERS_SHA:
        raise RuntimeError('reference notebook sha mismatch')
    _dest = _OZ_MODULE_ROOT / 'solvers'
    _dest.mkdir(parents=True, exist_ok=True)
    for _cell in json.loads(_raw.decode('utf-8'))['cells']:
        _src = ''.join(_cell.get('source', []))
        _first, _, _body = _src.partition('\n')
        if _first.startswith(_WRITEFILE_SOLVERS):
            (_dest / _first.rsplit('/', 1)[-1]).write_bytes(_body.replace('\r\n', '\n').encode('utf-8'))
    from solvers.dispatch import Agent as Dispatch
    _StartStepAgent = Agent

    class Agent(Dispatch):
        def __init__(self):
            super().__init__(fallback=_StartStepAgent())
