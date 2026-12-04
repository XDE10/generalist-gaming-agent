from dataclasses import replace
MODEL_AGENT = QwenAgent   # any agent with step(obs, tools), last_action, thought_s

import time
from o1_actions import starter_options
from o1_agent import MENU_MATCH, START_PATIENCE_S, STATIC_DISTANCE, TwoTierAgent
from o1_perception import GRID, MIN_INK, Scene


class _NoPicker:   # TwoTierAgent calls new_game() on its picker; Gemma decides in step() instead
    def new_game(self):
        pass


class Agent(TwoTierAgent):
    """The start step from o1_agent in front of the starter's Gemma agent (GemmaAgent above)."""
    def __init__(self):
        super().__init__(None, _NoPicker(), options=starter_options())
        self.gemma = MODEL_AGENT()   # the model slot

    def _new_game(self, info):
        super()._new_game(info)
        self.opening_started_at = 0.0
        self._opening_ink = None
        self._known_menu_return = False
        if getattr(self, 'gemma', None) is not None:
            pending = getattr(self.gemma, 'pending_plan', None)
            if pending is not None:
                pending.cancel()
            self.gemma._new_game()

    def _needs_menu_scene(self, menu_obs, frame=None):
        """Reproduce the opening's exact Scene.ink_match without constructing Scene.

        Background changes cannot hide an otherwise matching menu. The sentinel
        only requests full layout processing; it never authorizes an input.
        """
        known = getattr(self, '_opening_ink', None)
        returned = False
        if frame is not None and known is not None:
            indices, buckets = known
            current = np.asarray(frame.resize(GRID, Image.Resampling.NEAREST), dtype=np.uint8).reshape(-1, 3)
            matches = int(np.count_nonzero(np.all((current[indices] >> 5) == buckets, axis=1)))
            returned = matches / len(indices) >= MENU_MATCH
        ctl = getattr(self.gemma, 'ctl', None)
        return (self.opening is None or returned
                or ((menu_obs.elapsed_s <= PROBE_OPEN_S
                     or coach_reads_menu(getattr(self.gemma, 'notes', '')))
                    and not (ctl is not None and ctl.on)))

    def _observe_menu(self, menu_obs, frame):
        self._known_menu_return = False
        if not self._needs_menu_scene(menu_obs, frame):
            self.on_menu = False
            self.menu_now = None
            return None
        scene = Scene(frame)
        self.static_steps = (self.static_steps + 1 if self.last_scene is not None
                             and scene.distance(self.last_scene) < STATIC_DISTANCE else 0)
        self.last_scene = scene
        self._menu_state(menu_obs, scene)
        if self.opening is scene:
            indices = np.asarray(scene.ink(), dtype=np.intp)
            if len(indices) >= MIN_INK * len(scene.buckets):
                self._opening_ink = (indices, np.asarray(scene.buckets, dtype=np.uint8)[indices])
        self._known_menu_return = bool(self.on_menu and self.menu_now is self.opening
                                      and menu_obs.elapsed_s > PROBE_OPEN_S)
        return scene

    def step(self, obs, tools):
        began = time.time()
        receipt = obs.last_action or {}
        restarted = any(drop.get('code') in {'reload', 'relaunch'}
                        for drop in (receipt.get('dropped') or ()))
        if restarted or obs.elapsed_s < self.last_elapsed:
            self._new_game(obs.info)
            if restarted:
                self.opening_started_at = obs.elapsed_s
            self.gemma.last_elapsed = obs.elapsed_s
            self.gemma.desc = str(obs.info.get('description', ''))
        self.last_elapsed = obs.elapsed_s
        menu_obs = (replace(obs, elapsed_s=obs.elapsed_s - self.opening_started_at)
                    if self.opening_started_at else obs)
        self.steps += 1
        frame = self.gemma._frame_for(obs)
        scene = self._observe_menu(menu_obs, frame)
        ctl = getattr(self.gemma, 'ctl', None)
        if self._known_menu_return and ctl is not None and ctl.on:
            host = getattr(self.gemma, '_be_host', None)
            if host is not None:
                host.handoff = 'known opening menu returned'
            else:
                self.gemma._ctl_stop('known opening menu returned', obs.elapsed_s, drop=True)
                ctl = None
        if (self.on_menu and not ((RTC_PREFETCH or RTC_OPEN_HOLD_FIX or BORROWED_EYES_CTL)
                              and committed_left_s(self.gemma, obs) > 0)
                and not (hasattr(self.gemma, "_be_host") and
                (committed_left_s(self.gemma, obs) > 0 or self.gemma._be_host.pending is not None))
                and not (ctl is not None and ctl.on)   # no menu probes while a controller plays
                and (self._known_menu_return or menu_obs.elapsed_s <= PROBE_OPEN_S
                     or coach_reads_menu(getattr(self.gemma, 'notes', '')))):
            option = self._start_candidate(menu_obs)
            if option is not None:
                action = self.inputs.play(option, obs.info['width'], obs.info['height'], scene, self.world)
                _r21_external_start(self.gemma, obs, action)
                self.previous = option.label
                self.step_s = time.time() - began
                return action
            if menu_obs.elapsed_s - self.menu_since < START_PATIENCE_S:
                self.step_s = time.time() - began
                return Action('skip')            # between two candidates: let the last one take effect
        action = self.gemma.step(obs, tools)
        self.previous = self.gemma.last_action
        self.step_s = time.time() - began
        return action

    # what the Play cell prints
    last_action = property(lambda self: self.previous)
    thought_s = property(lambda self: self.step_s)
