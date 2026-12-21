import io
import json
import os
import re
from collections import Counter
from typing import NamedTuple

import numpy as np
from PIL import Image
from gga.protocol import Action


_MENU_SIZE = (96, 60)
INK_SHARE = 0.10
MIN_INK = 0.01
STATIC_DISTANCE = 0.004
MENU_MATCH = 0.6
OPENING_WINDOW_S = 3.0
START_EVERY = 2
START_PATIENCE_S = 10.0


class Scene:
    _palette = [(i >> 6, i >> 3 & 7, i & 7) for i in range(512)]

    def __init__(self, jpeg):
        with Image.open(io.BytesIO(jpeg)) as im:
            im.draft("RGB", tuple(n * 4 for n in _MENU_SIZE))
            rgb = im if im.mode == "RGB" else im.convert("RGB")
            self._thumb = rgb.resize(_MENU_SIZE, Image.NEAREST)
        r, g, b = np.asarray(self._thumb, dtype=np.uint16).reshape(-1, 3).T
        codes = (r >> 5) * 64 + (g >> 5) * 8 + (b >> 5)
        self.buckets = list(map(self._palette.__getitem__, codes.tolist()))
        self._counts = Counter(self.buckets)
        coarse = (r >> 6) * 16 + (g >> 6) * 4 + (b >> 6)
        counts = np.bincount(coarse)
        self._signature = {(i >> 4, i >> 2 & 3, i & 3): int(counts[i]) / len(codes)
                           for i in dict.fromkeys(coarse.tolist())}
        self._ink = None

    @property
    def pixels(self):
        return list(self._thumb.getdata())

    def signature(self):
        return self._signature

    def distance(self, other):
        a, b = self.signature(), other.signature()
        return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2

    def ink(self):
        if self._ink is None:
            limit = INK_SHARE * len(self.buckets)
            self._ink = [i for i, bucket in enumerate(self.buckets) if self._counts[bucket] < limit]
        return self._ink

    def ink_match(self, menu):
        ink = menu.ink()
        if len(ink) < MIN_INK * len(menu.buckets):
            return 0.0
        return sum(self.buckets[i] == menu.buckets[i] for i in ink) / len(ink)


class _StartCandidate(NamedTuple):
    label: str
    key: str = ""
    target: tuple = ()


_KEY_WORDS = {
    "space": "Space", "spacebar": "Space", "enter": "Enter", "return": "Enter",
    "shift": "Shift", "escape": "Escape", "tab": "Tab", "ctrl": "Control", "control": "Control",
}
_START_CLICKS = [_StartCandidate(f"click {x}%,{y}%", target=(x / 100, y / 100))
                 for x in (50, 30, 70) for y in range(20, 93, 6)]


def start_candidates(controls):
    options = []
    text = re.sub(r"\b(?:after|when)\b[^.;]*", "", controls or "", flags=re.I)
    for sentence in re.split(r"[.;,]|\b(?:and|or)\s+(?=(?:press )?[A-Z]\s+to\b)", text):
        low = sentence.lower()
        if (not re.search(r"\b(?:start|begin|play|continue|any key|in (?:the )?menu)\b", low)
                or re.search(r"\b(?:restart|reset|retry|play again|drag|swipe|slide)", low)):
            continue
        keys = [key for word, key in _KEY_WORDS.items() if re.search(rf"\b{word}\b", low)]
        if "any key" in low:
            keys.append("Space")
        keys.extend(k.lower() for k in re.findall(r"(?<![A-Za-z'])([A-Z])(?![A-Za-z'])", sentence))
        options.extend(_StartCandidate(f"tap {key}", key) for key in keys)
        if "click" in low:
            options.extend(_START_CLICKS)
    return list(dict.fromkeys(options))


def _starter_labels():
    keys = ["Space", "Enter", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "w", "a", "s", "d",
            "Shift", "Control", "Escape", "Tab", "Backspace", *"bcefghijklmnopqrtuvxyz0123456789"]
    keys.extend(f"{v} and {h}" for v in ("ArrowUp", "ArrowDown") for h in ("ArrowLeft", "ArrowRight"))
    keys.extend(f"{v} and {h}" for v in "ws" for h in "ad")
    keys.extend(f"{k} and Space" for k in ("ArrowLeft", "ArrowRight", "a", "d"))
    clicks = [f"click {(c + 0.5) / 15:.0%} {(r + 0.5) / 13:.0%}" for r in range(13) for c in range(15)]
    return ["wait", *(f"hold {key}" for key in keys), *clicks]


class Opening:
    def __init__(self):
        self.trace_path = os.environ.get("O1_TRACE")
        self.last_elapsed = float("inf")
        self.step_s = 0.0
        self.game = 0
        self._new_game(None)

    def _new_game(self, info):
        self.game += 1
        self.previous = "none"
        self.steps = self.static_steps = 0
        self._scene_jpeg = self.last_scene = None
        self.menus = []
        self.menu_now = self.opening = None
        self.on_menu = False
        self.menu_since = 0.0
        self.start_index = 0
        self.worked = self.last_candidate = None
        self._pointer = None
        self.candidates = start_candidates(info["controls"]) if info else []
        if info is not None and self.trace_path:
            self._trace(event="plan", t=0.0, source="fixed", options=_starter_labels())

    def _trace(self, **record):
        if self.trace_path:
            with open(self.trace_path, "a") as file:
                file.write(json.dumps({"game": self.game, **record}) + "\n")

    def _menu_state(self, obs, scene):
        self._scene_jpeg = obs.image
        static = self.last_scene is not None and scene.distance(self.last_scene) < STATIC_DISTANCE
        self.static_steps = self.static_steps + 1 if static else 0
        self.last_scene = scene
        if self.opening is None and obs.elapsed_s <= OPENING_WINDOW_S and len(scene.ink()) >= MIN_INK * len(scene.buckets):
            self.menus.append(scene)
            self.opening = scene
        self.menu_now = self.opening if self.opening and scene.ink_match(self.opening) >= MENU_MATCH else None
        on_menu = self.menu_now is not None
        if on_menu and not self.on_menu:
            self.menu_since, self.start_index = obs.elapsed_s, 0
            self._trace(event="menu", t=round(obs.elapsed_s, 2))
        if self.on_menu and not on_menu:
            self.worked = self.last_candidate
            self._trace(event="menu_left", t=round(obs.elapsed_s, 2), after_s=round(obs.elapsed_s - self.menu_since, 2),
                        last_candidate=self.worked.label if self.worked else None)
        self.on_menu = on_menu

    def _start_candidate(self, obs):
        waited = obs.elapsed_s - self.menu_since
        if not self.candidates or self.steps % (START_EVERY if waited < START_PATIENCE_S else 5):
            return None
        ordered = self.candidates
        if self.worked is not None:
            ordered = [self.worked, *(o for o in ordered if o != self.worked)]
        self.last_candidate = ordered[self.start_index % len(ordered)]
        self.start_index += 1
        return self.last_candidate

    def _play_candidate(self, option, info):
        width = int((info or {}).get("width") or 640)
        height = int((info or {}).get("height") or 640)
        if option.target:
            self._pointer = option.target
        point = {}
        if self._pointer is not None:
            x, y = self._pointer
            point = {"x": round(x * (width - 1)), "y": round(y * (height - 1))}
        steps = [{"keys": [], "buttons": [], "duration_ms": 50, **point}] if option.target else []
        steps.append({"keys": [option.key] if option.key else [], "buttons": ["left"] if option.target else [],
                      "duration_ms": 100, **point})
        steps.append({"keys": [], "buttons": [], "duration_ms": 0, **point})
        return Action("sequence", {"steps": steps})
