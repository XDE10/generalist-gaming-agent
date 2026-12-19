# Standalone ozertuu 0.429 generic agent (QwenFN + o1 start step).
# Optional sample-game solvers: GGA_SAMPLE_ROUTES=1 (from reference/gga-agent-0-429.ipynb).
import os, sys, time, random, warnings, tempfile as _oz_tempfile
from pathlib import Path
import numpy as np

os.environ.setdefault('PYTHONHASHSEED', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
random.seed(0)
np.random.seed(0)
warnings.filterwarnings('ignore')

SAMPLE_ROUTES = os.environ.get('GGA_SAMPLE_ROUTES') == '1'
_NB_SOLVERS_SHA = 'db9f3f0561d5f506b87dc6c257cc3241f180c9913b980fa34e1f8606a985671d'
_NB_SOLVERS = Path(__file__).resolve().parent / 'reference' / 'gga-agent-0-429.ipynb'
_WRITEFILE_SOLVERS = '%%writefile /kaggle/working/solvers/'

_oz_modules_dir = _oz_tempfile.TemporaryDirectory(prefix='gga-ozertuu-0429-o1-')
_OZ_MODULE_ROOT = Path(_oz_modules_dir.name)
for _oz_name, _oz_src in {'o1_perception': b'"""Generic perception from pixels, with no model: one Scene per frame.\n\nA Scene is the frame reduced to GRID cells. From it, code answers four questions:\n  - did the screen change (colour_signature / signature_distance: scrolling keeps it, a new screen changes it);\n  - is this a known menu screen (ink_match: do the menu\'s non-background cells still show);\n  - where are the things that stand out (salient: rare-colour blobs);\n  - where is a named colour, and which way is it from the player (colour cells, direction_keys).\nIt knows no game and no object, only colours and positions.\n"""\nimport colorsys\nimport io\nfrom collections import Counter\n\nfrom PIL import Image\n\n# Tuning numbers, in one block.\nGRID = (96, 60)                # the frame is reduced to this many cells\nRARE_SHARE = 0.04              # a colour bucket covering less of the frame than this is "rare" (salient)\nCENTRE_HOLE = 0.06             # salient-near ignores blobs closer to the centre than this (the player itself)\nINK_SHARE = 0.10               # a colour bucket covering less of the frame than this is layout ("ink")\nMIN_INK = 0.01                 # a frame with less non-background than this has no layout to match\nPLAYER_HOLE = 0.06             # cells this close to the player are the player, when it shares the colour\nTOUCH = 0.025                  # closer than this to a colour counts as on it: no key is pressed\nAXIS_SHARE = 0.4               # an axis gets a key when its part of the direction is at least this share\n\nCOLOURS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white", "black")\n# hue limits as shares of the colour circle: orange from 15 degrees, yellow from 45, green from 68, cyan from 165 ...\n_HUES = ((0.042, "red"), (0.125, "orange"), (0.19, "yellow"), (0.46, "green"), (0.53, "cyan"), (0.70, "blue"),\n         (0.80, "purple"), (0.93, "pink"), (1.01, "red"))\n\n\ndef colour_name(r, g, b):\n    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)\n    if v < 0.16:\n        return "black"\n    if s < 0.18:\n        return "white" if v > 0.85 else None\n    if s < 0.35 or v < 0.3:\n        return None\n    return next(name for limit, name in _HUES if h < limit)\n\n\nclass Scene:\n    def __init__(self, jpeg):\n        image = Image.open(io.BytesIO(jpeg))\n        image.draft("RGB", (GRID[0] * 4, GRID[1] * 4))      # the JPEG decoder does most of the shrinking\n        # NEAREST keeps a thin line\'s own colour; averaging would blend it into the background\n        self.pixels = list(image.convert("RGB").resize(GRID, Image.NEAREST).getdata())\n        self.buckets = [(r >> 5, g >> 5, b >> 5) for r, g, b in self.pixels]\n        self._counts = Counter(self.buckets)\n        self.background = self._counts.most_common(1)[0][0]\n        self._signature = self._salient = self._colours = self._ink = None\n\n    # ---- did the screen change ----\n    def signature(self):\n        if self._signature is None:\n            counts = Counter((r >> 1, g >> 1, b >> 1) for r, g, b in self.buckets)    # 64 buckets\n            self._signature = {k: n / len(self.buckets) for k, n in counts.items()}\n        return self._signature\n\n    def distance(self, other):\n        a, b = self.signature(), other.signature()\n        return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2\n\n    # ---- is this a known menu screen ----\n    def ink(self):\n        """The cells that make up the screen\'s layout: text, buttons, small objects. Large even areas\n        (the background, a page margin around the canvas) are left out: they stay when the menu goes."""\n        if self._ink is None:\n            limit = INK_SHARE * len(self.buckets)\n            self._ink = [i for i, bucket in enumerate(self.buckets) if self._counts[bucket] < limit]\n        return self._ink\n\n    def ink_match(self, menu):\n        """Share of `menu`\'s non-background cells that this frame still shows; 0 when the menu has no layout."""\n        ink = menu.ink()\n        if len(ink) < MIN_INK * len(menu.buckets):\n            return 0.0\n        return sum(self.buckets[i] == menu.buckets[i] for i in ink) / len(ink)\n\n    # ---- what stands out ----\n    def _blobs(self, wanted):\n        cols, rows = GRID\n        blobs, seen = [], set()\n        for start in range(len(wanted)):\n            if not wanted[start] or start in seen:\n                continue\n            stack, cells = [start], []\n            seen.add(start)\n            while stack:\n                cell = stack.pop()\n                cells.append(cell)\n                x, y = cell % cols, cell // cols\n                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):\n                    neighbour = ny * cols + nx\n                    if 0 <= nx < cols and 0 <= ny < rows and wanted[neighbour] and neighbour not in seen:\n                        seen.add(neighbour)\n                        stack.append(neighbour)\n            blobs.append((len(cells), sum(c % cols + 0.5 for c in cells) / len(cells) / cols,\n                          sum(c // cols + 0.5 for c in cells) / len(cells) / rows))\n        return blobs\n\n    def salient(self):\n        """{\'salient-near\': (x, y), \'salient-big\': (x, y)} as frame fractions; {} when nothing stands out."""\n        if self._salient is None:\n            limit = RARE_SHARE * len(self.buckets)\n            blobs = self._blobs([self._counts[b] < limit for b in self.buckets])\n            out = {}\n            if blobs:\n                out["salient-big"] = max(blobs)[1:]\n                away = [(((x - 0.5) ** 2 + (y - 0.5) ** 2) ** 0.5, x, y) for _, x, y in blobs]\n                away = [blob for blob in away if blob[0] >= CENTRE_HOLE]\n                if away:\n                    out["salient-near"] = min(away)[1:]\n            self._salient = out\n        return self._salient\n\n    # ---- named colours ----\n    def colours(self):\n        """{colour name: [(x, y), ...]} cell centres as frame fractions; the background colour is left out."""\n        if self._colours is None:\n            cols, rows = GRID\n            out = {}\n            for i, (pixel, bucket) in enumerate(zip(self.pixels, self.buckets)):\n                if bucket == self.background:\n                    continue\n                name = colour_name(*pixel)\n                if name:\n                    out.setdefault(name, []).append(((i % cols + 0.5) / cols, (i // cols + 0.5) / rows))\n            self._colours = out\n        return self._colours\n\n    def player(self, colour, previous):\n        """The player\'s position: the cell of `colour` nearest where it was (the centre at first)."""\n        anchor = previous or (0.5, 0.5)\n        cells = self.colours().get(colour) if colour else None\n        if not cells:\n            return anchor\n        near = min(cells, key=lambda c: (c[0] - anchor[0]) ** 2 + (c[1] - anchor[1]) ** 2)\n        group = [c for c in cells if abs(c[0] - near[0]) < 0.04 and abs(c[1] - near[1]) < 0.06]\n        return (sum(c[0] for c in group) / len(group), sum(c[1] for c in group) / len(group))\n\n    def nearest(self, colour, origin, hole=0.0):\n        """(distance, dx, dy) from `origin` to the nearest cell of `colour`, or None when it is not on screen.\n        Cells closer than `hole` are left out: the player\'s own cells, when it has that colour."""\n        cells = self.colours().get(colour)\n        if cells and hole:\n            cells = [c for c in cells if (c[0] - origin[0]) ** 2 + (c[1] - origin[1]) ** 2 >= hole * hole]\n        if not cells:\n            return None\n        x, y = min(cells, key=lambda c: (c[0] - origin[0]) ** 2 + (c[1] - origin[1]) ** 2)\n        dx, dy = x - origin[0], y - origin[1]\n        return ((dx * dx + dy * dy) ** 0.5, dx, dy)\n\n\ndef direction_keys(dx, dy, keys4):\n    """The direction keys for a move along (dx, dy); keys4 is (left, right, up, down)."""\n    length = (dx * dx + dy * dy) ** 0.5\n    if length < TOUCH:\n        return []\n    left, right, up, down = keys4\n    out = []\n    if abs(dx) >= AXIS_SHARE * length:\n        out.append(right if dx > 0 else left)\n    if abs(dy) >= AXIS_SHARE * length:\n        out.append(down if dy > 0 else up)\n    return out\n', 'o1_actions': b'"""The generic action library for the two-tier agent, and the input state that plays it.\n\nNothing here knows a game. An option is one line of a small fixed grammar:\n\n    wait                       let go of every key and button\n    hold K | hold K1+K2        keep these keys down (the mouse stays as it is)\n    tap K                      press K once (keys already held stay held)\n    aim T                      move the pointer to T, no button (the keys stay as they are)\n    fire T                     pointer at T with the left button held (the keys stay as they are)\n    click T                    one left click at T\n    toward C | away C          move toward / away from the nearest thing of colour C, with the direction\n                               keys the controls name (code finds the colour and the player in the frame)\n\n    T is a region (top-left, top, top-right, left, center, right, bottom-left, bottom, bottom-right),\n    a position "X%,Y%" (across, down), or a salient target found in the frame by code:\n    salient-near (the rare-colour blob nearest the screen centre) or salient-big (the largest one).\n    C is a colour name from o1_perception.COLOURS.\n\nKeys and mouse are two channels: a key option does not release the mouse and a mouse option does\nnot release the keys. That lets a picker that returns one option per step fly and fire at once.\nThe 255 options of the host\'s Drex Max starter are also built here, with the starter\'s own\nlabels and the starter\'s own actions, for the full-action-set arms.\n"""\nimport re\nfrom dataclasses import dataclass, field\n\nfrom gga.protocol import Action, normalize_key, valid_key\nfrom o1_perception import COLOURS, PLAYER_HOLE, direction_keys\n\nMAX_OPTIONS = 16\nREGIONS = {\n    "top-left": (1 / 6, 1 / 6), "top": (1 / 2, 1 / 6), "top-right": (5 / 6, 1 / 6),\n    "left": (1 / 6, 1 / 2), "center": (1 / 2, 1 / 2), "right": (5 / 6, 1 / 2),\n    "bottom-left": (1 / 6, 5 / 6), "bottom": (1 / 2, 5 / 6), "bottom-right": (5 / 6, 5 / 6),\n}\nSALIENT = ("salient-near", "salient-big")\nMOUSE_KINDS = ("aim", "fire", "click")\n\n@dataclass(frozen=True)\nclass Option:\n    label: str                 # the grammar line; this is what a picker sees\n    kind: str                  # wait | hold | tap | aim | fire | click | toward | away | starter_hold | starter_click\n    keys: tuple = ()\n    target: object = None      # (x_frac, y_frac), a SALIENT name, or a colour name for toward / away\n    note: str = ""             # the orchestrator\'s few words on what the option is for\n\n\n@dataclass\nclass Plan:\n    goal: str\n    options: list\n    source: str                       # which orchestrator wrote it, or "default" / "fixed"\n    latency_s: float = 0.0\n    raw: str = ""\n    rejected: list = field(default_factory=list)   # reply lines that are not in the library\n    screen: str = ""                  # the text the orchestrator read on the screen\n    phase: str = ""                   # menu | playing | gameover | "" (not said)\n    player: str = ""                  # the player\'s colour, "" when unknown\n    targets: dict = field(default_factory=dict)    # colour -> follow | take | avoid\n\n\ndef parse_option(line):\n    """One grammar line -> Option, or None when the line is not in the library."""\n    text = line.strip().strip("-*\xe2\x80\xa2`\'\\" \\t")\n    text = re.sub(r"^\\d+[.)]\\s*", "", text)\n    note = ""\n    if "|" in text:\n        text, note = (part.strip() for part in text.split("|", 1))\n    words = text.split(None, 1)\n    if not words:\n        return None\n    kind = words[0].lower().rstrip(":")\n    kind = {"press": "tap", "move": "toward", "avoid": "away", "shoot": "fire"}.get(kind, kind)\n    rest = words[1].strip() if len(words) > 1 else ""\n    if kind == "wait" and not rest:\n        return Option("wait", "wait", note=note[:80])\n    if kind in ("hold", "tap"):\n        keys = [normalize_key(k) for k in re.split(r"\\s*\\+\\s*|\\s+and\\s+|\\s*,\\s*", rest) if k.strip()]\n        if not keys or len(keys) > (1 if kind == "tap" else 3) or not all(valid_key(k) for k in keys):\n            return None\n        if len(set(keys)) != len(keys):\n            return None\n        return Option(f"{kind} {\'+\'.join(keys)}", kind, keys=tuple(keys), note=note[:80])\n    if kind in ("toward", "away"):\n        colour = rest.lower().replace("the ", "").strip()\n        colour = {"gray": "white", "grey": "white", "violet": "purple", "magenta": "pink"}.get(colour, colour)\n        return Option(f"{kind} {colour}", kind, target=colour, note=note[:80]) if colour in COLOURS else None\n    if kind in MOUSE_KINDS:\n        target = rest.lower().replace(" ", "")\n        if target in ("centre", "middle"):\n            target = "center"\n        if target in REGIONS or target in SALIENT:\n            return Option(f"{kind} {target}", kind, target=REGIONS.get(target, target), note=note[:80])\n        match = re.fullmatch(r"(\\d{1,3})%?,(\\d{1,3})%?", target)\n        if match:\n            x, y = (min(max(int(v), 2), 98) for v in match.groups())\n            return Option(f"{kind} {x}%,{y}%", kind, target=(x / 100, y / 100), note=note[:80])\n    return None\n\n\ndef parse_options(lines):\n    """Grammar lines -> at most MAX_OPTIONS distinct options, in the order given."""\n    seen, out = set(), []\n    for line in lines:\n        option = parse_option(line)\n        if option and option.label not in seen:\n            seen.add(option.label)\n            out.append(option)\n        if len(out) == MAX_OPTIONS:\n            break\n    return out\n\n\n# ---- the first list, before the orchestrator has answered: read from the controls text ----\n\n_KEY_WORDS = {\n    "space": ["Space"], "spacebar": ["Space"], "enter": ["Enter"], "return": ["Enter"],\n    "shift": ["Shift"], "escape": ["Escape"], "tab": ["Tab"], "ctrl": ["Control"], "control": ["Control"],\n}\n_DIRECTION_SETS = {"arrow": ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"], "wasd": ["a", "d", "w", "s"]}\n\n\ndef default_options(controls):\n    """The fallback option list, from the controls text alone (no model, no screenshot)."""\n    text = controls or ""\n    low = text.lower()\n    start, moves, mouse = [], [], []\n    for word, keys in _KEY_WORDS.items():\n        if re.search(rf"\\b{word}\\b", low):\n            start += [f"tap {k}" for k in keys]\n    if "any key" in low and "tap Space" not in start:\n        start.append("tap Space")\n    # single keys named in capitals: "press R", "Q, W, E or R"\n    for letter in re.findall(r"(?<![A-Za-z\'])([A-Z])(?![A-Za-z\'])", text):\n        if letter not in "AI" or re.search(rf"\\b(press|key)\\s+{letter}\\b", text):\n            start.append(f"tap {letter.lower()}")\n    direction_sets = [keys for word, keys in _DIRECTION_SETS.items() if word in low]\n    if "arrow" in low and "wasd" in low:\n        direction_sets = direction_sets[:1]              # the brief offers either set: one is enough\n    for keys in direction_sets:\n        moves += [f"hold {k}" for k in keys]\n    has_mouse = bool(re.search(r"\\b(click|mouse|pointer|hover|drag|cursor)", low))\n    if has_mouse:\n        mouse += ["click salient-big", "click center"]\n        if re.search(r"\\b(aim|fire|shoot|hold the left)", low):\n            mouse += ["fire salient-near", "fire left", "fire right", "fire top", "fire bottom"]\n        else:\n            mouse += ["click salient-near", "click left", "click right", "click top", "click bottom"]\n    lines = start[:4] + moves + mouse + start[4:] + ["wait"]\n    if len(parse_options(lines)) < 3:                    # a brief that names nothing we recognise\n        lines = ["tap Space", "tap Enter", "click center", "hold ArrowLeft", "hold ArrowRight",\n                 "hold ArrowUp", "hold ArrowDown", "wait"]\n    options = parse_options(lines)\n    if options[-1].kind != "wait":                       # the cap must not cut the release option\n        options[-1] = Option("wait", "wait")\n    return options\n\n\ndef movement_keys(controls):\n    """(left, right, up, down) as the controls name them: WASD only when arrow keys are not offered."""\n    low = (controls or "").lower()\n    if "wasd" in low and "arrow" not in low:\n        return ("a", "d", "w", "s")\n    return ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")\n\n\n# Where a start button usually is: the centre column, swept from the top down, then the columns beside it.\n# Top down, because a menu lists its main button first. Measured on the cavebots title (PLAY, SETTINGS,\n# CREDITS): a click at the largest salient blob opened CREDITS; a sweep from the top reaches PLAY first.\nSTART_CLICK_GRID = [(x, y) for x in (50, 30, 70) for y in range(20, 93, 6)]\n\n\ndef start_candidates(controls):\n    """Inputs that may start or restart a game, from the controls text alone, most likely first.\n\n    Keys the text ties to starting come first. Clicks follow when the text says to click: a sweep\n    down the middle of the screen, from the top (a start button\'s place is not in the text; the\n    orchestrator\'s reading of the screen replaces this guess when it arrives).\n    """\n    text = controls or ""\n    lines = []\n    for sentence in re.split(r"(?<=[.;])\\s+", text):\n        low = sentence.lower()\n        if not re.search(r"\\b(start|begin|play|restart|again|continue)", low):\n            continue\n        for word, keys in _KEY_WORDS.items():\n            if re.search(rf"\\b{word}\\b", low):\n                lines += [f"tap {k}" for k in keys]\n        if "any key" in low:\n            lines.append("tap Space")\n        for letter in re.findall(r"(?<![A-Za-z\'])([A-Z])(?![A-Za-z\'])", sentence):\n            lines.append(f"tap {letter.lower()}")\n        if "click" in low:\n            lines += [f"click {x}%,{y}%" for x, y in START_CLICK_GRID]\n    if not lines:\n        lines = ["tap Space", "tap Enter"] + [f"click {x}%,{y}%" for x, y in START_CLICK_GRID[:13]]\n    seen, out = set(), []\n    for line in lines:\n        option = parse_option(line)\n        if option and option.label not in seen:\n            seen.add(option.label)\n            out.append(option)\n    return out\n\n\n# ---- the host starter\'s 255 options, with its labels and its actions ----\n\nSTARTER_KEYS = [[\'Space\'], [\'Enter\'], [\'ArrowLeft\'], [\'ArrowRight\'], [\'ArrowUp\'], [\'ArrowDown\'], [\'w\'], [\'a\'], [\'s\'],\n                [\'d\'], [\'Shift\'], [\'Control\'], [\'Escape\'], [\'Tab\'], [\'Backspace\'],\n                *[[k] for k in \'bcefghijklmnopqrtuvxyz0123456789\'],\n                *[[v, h] for v in [\'ArrowUp\', \'ArrowDown\'] for h in [\'ArrowLeft\', \'ArrowRight\']],\n                *[[v, h] for v in \'ws\' for h in \'ad\'], *[[k, \'Space\'] for k in [\'ArrowLeft\', \'ArrowRight\', \'a\', \'d\']]]\nSTARTER_GRID = 15, 13\n\n\ndef starter_options():\n    cells = [((c + 0.5) / STARTER_GRID[0], (r + 0.5) / STARTER_GRID[1])\n             for r in range(STARTER_GRID[1]) for c in range(STARTER_GRID[0])]\n    options = [Option("wait", "wait")]\n    options += [Option("hold " + " and ".join(keys), "starter_hold", keys=tuple(keys)) for keys in STARTER_KEYS]\n    options += [Option(f"click {x:.0%} {y:.0%}", "starter_click", target=(x, y)) for x, y in cells]\n    assert len(options) == 255\n    return options\n\n\n# ---- playing an option ----\n\nclass InputState:\n    """What the agent holds: keys, mouse buttons and the pointer. One option changes one channel."""\n\n    def __init__(self):\n        self.keys, self.buttons, self.pointer = [], [], None\n\n    def _step(self, width, height, duration_ms, keys=None, buttons=None):\n        step = {"keys": list(self.keys if keys is None else keys),\n                "buttons": list(self.buttons if buttons is None else buttons), "duration_ms": duration_ms}\n        if self.pointer is not None:\n            step["x"] = round(self.pointer[0] * (width - 1))\n            step["y"] = round(self.pointer[1] * (height - 1))\n        return step\n\n    def play(self, option, width, height, scene, world):\n        """The harness Action for this option.\n\n        scene is the current frame\'s o1_perception.Scene. world is what the agent knows of the game:\n        {"keys4": (left, right, up, down), "player": colour or None, "player_at": (x, y) or None}.\n        """\n        kind = option.kind\n        if kind == "wait":\n            self.keys, self.buttons = [], []\n            return Action("wait", {"duration_ms": 1, "release_inputs": True})\n        if kind == "starter_hold":      # the starter: let go of everything for a frame, then hold these\n            self.keys, self.buttons = list(option.keys), []\n            return Action("sequence", {"steps": [{"keys": [], "duration_ms": 50},\n                                                 {"keys": list(option.keys), "duration_ms": 0}]})\n        if kind == "starter_click":\n            x, y = option.target\n            return Action("click", {"x": round(x * (width - 1)), "y": round(y * (height - 1))})\n        if kind == "hold":\n            self.keys = list(option.keys)\n            return Action("sequence", {"steps": [self._step(width, height, 0)]})\n        if kind in ("toward", "away"):  # the colour is found now, in this frame; not on screen: keep the keys\n            found = scene.nearest(option.target, world["player_at"] or (0.5, 0.5),\n                                  PLAYER_HOLE if option.target == world["player"] else 0.0)\n            if found is not None:\n                sign = 1 if kind == "toward" else -1\n                dx, dy = sign * found[1] * width, sign * found[2] * height      # in pixels: cells are not square\n                scale = max(width, height)\n                if kind == "away":      # always move: the distance does not matter, only the direction\n                    scale = ((dx * dx + dy * dy) ** 0.5) or 1.0\n                    dx = dx or (scale if dy == 0 else 0.0)\n                self.keys = direction_keys(dx / scale, dy / scale, world["keys4"])\n            return Action("sequence", {"steps": [self._step(width, height, 0)]})\n        if kind == "tap":\n            key = option.keys[0]\n            others = [k for k in self.keys if k != key]\n            steps = [self._step(width, height, 100, keys=others + [key])]\n            if key in self.keys:        # already down: let go first, so the game sees a new press\n                steps.insert(0, self._step(width, height, 50, keys=others))\n            self.keys = others\n            return Action("sequence", {"steps": steps + [self._step(width, height, 0)]})\n        # the mouse channel\n        target = option.target\n        if isinstance(target, str):\n            target = scene.salient().get(target)\n        if target is not None:\n            self.pointer = (min(max(target[0], 0.0), 1.0), min(max(target[1], 0.0), 1.0))\n        elif self.pointer is None:      # a salient option with nothing salient and no pointer yet\n            self.pointer = (0.5, 0.5)\n        if kind == "aim":\n            self.buttons = []\n            return Action("sequence", {"steps": [self._step(width, height, 0)]})\n        if kind == "fire":\n            self.buttons = ["left"]\n            return Action("sequence", {"steps": [self._step(width, height, 0)]})\n        if kind == "click":\n            self.buttons = []\n            return Action("sequence", {"steps": [self._step(width, height, 50),\n                                                 self._step(width, height, 100, buttons=["left"]),\n                                                 self._step(width, height, 0)]})\n        raise ValueError(f"unknown option kind {kind!r}")\n', 'o1_pickers': b'"""Pickers: the fast tier. pick(options, context) returns the index of one option, every step.\n\ncontext is a dict: jpeg (the current frame), scene (its o1_perception.Scene), description, controls,\ngoal (None when no orchestrator runs), notes (text the orchestrator read on the screens), previous (the\nlabel played last step), static_steps (steps in a row the screen did not change), targets (colour ->\nfollow | take | avoid, from the orchestrator), player (its colour or None), player_at ((x, y) or None).\n\n    RandomPicker   uniform over the list\n    RulePicker     a code rule: play the orchestrator\'s first option, move down the list when the screen stalls\n    ColourRulePicker  a code rule on the orchestrator\'s colour targets and the blob positions: no model per step\n    DrexPicker     Drex Max: one forward pass gives every option a probability\n"""\nimport io\nimport random\nimport time\n\nfrom PIL import Image\n\nfrom o1_perception import PLAYER_HOLE\n\n# Tuning numbers, in one block.\nDREX_IMAGE_SIDE = 448          # for the short list. Measured on the RTX Pro 6000 (kernel gga-drex-latency v2, bf16,\n                               # median of 20): 16 options 263 ms at 768 px, 199 ms at 448, 195 ms at 256;\n                               # 255 options 1,009 / 946 / 917 ms. The option count sets the latency.\nSTARTER_IMAGE_SIDE = 768       # the host starter\'s frame size, for the 255-option arm\nRULE_STALL_STEPS = 10          # 2 s without a screen change: the rule moves to the next option\nRULE_HOLD_STEPS = 5            # the rule stays on an option at least this many steps\nAVOID_RADIUS = 0.12            # an "avoid" colour closer than this share of the frame: move away from it\nTAKE_RADIUS = 0.15             # a "take" colour closer than this: go and take it before following\n\nSTARTER_INSTRUCTIONS = (\n    \'You are playing the video game in the image. Choose the input that best makes progress in the game. \'\n    \'hold X holds key X until your next choice, and choosing it again presses it again. \'\n    \'click X% Y% clicks X% across and Y% down the screen. wait lets go of every key and button.\')\nLIST_INSTRUCTIONS = (\n    \'You are playing the video game in the image. Choose the input that best makes progress toward the goal \'\n    \'right now. hold keeps keys down until another key option is chosen. tap presses a key once. \'\n    \'aim moves the mouse pointer, fire holds the left mouse button with the pointer there, click clicks once. \'\n    \'toward and away move with the direction keys relative to the nearest thing of that colour. \'\n    \'A key option leaves the mouse as it is and a mouse option leaves the keys as they are. \'\n    \'wait lets go of every key and button.\')\n\n\nclass RandomPicker:\n    def __init__(self, seed=0):\n        self.seed = seed\n        self.rng = random.Random(seed)\n\n    def new_game(self):\n        self.rng = random.Random(self.seed)       # the same sequence in every game, as baselines/random_agent.py\n\n    def pick(self, options, context):\n        return self.rng.randrange(len(options))\n\n\nclass RulePicker:\n    """No model. The orchestrator orders its list (start or restart input first), so the first\n    option is its best guess; when the screen has not changed for RULE_STALL_STEPS the rule tries the next."""\n\n    def __init__(self):\n        self.new_game()\n\n    def new_game(self):\n        self.index, self.held, self.labels = 0, 0, None\n\n    def pick(self, options, context):\n        labels = [option.label for option in options]\n        if labels != self.labels:                 # a new list: start again from its first option\n            self.labels, self.index, self.held = labels, 0, 0\n        self.held += 1\n        if context["static_steps"] >= RULE_STALL_STEPS and self.held >= RULE_HOLD_STEPS:\n            self.index, self.held = (self.index + 1) % len(options), 0\n        return self.index\n\n\nclass ColourRulePicker:\n    """The orchestrator reads what each colour means once; this rule turns that into a move every step.\n\n    Order: move away from an "avoid" colour that is close; else go to a "take" colour that is close;\n    else move toward the "follow" colour; else toward any "take" colour on screen. With no colour\n    target known or on screen it falls back to RulePicker.\n    """\n\n    def __init__(self):\n        self.fallback = RulePicker()\n\n    def new_game(self):\n        self.fallback.new_game()\n\n    def pick(self, options, context):\n        index = {option.label: i for i, option in enumerate(options)}\n        scene, origin = context["scene"], context["player_at"] or (0.5, 0.5)\n        found = {}\n        for colour, role in context["targets"].items():\n            label = f"{\'away\' if role == \'avoid\' else \'toward\'} {colour}"\n            near = scene.nearest(colour, origin, PLAYER_HOLE if colour == context["player"] else 0.0)\n            if near is not None and label in index:\n                found.setdefault(role, []).append((near[0], index[label]))\n        close_avoid = [hit for hit in found.get("avoid", []) if hit[0] < AVOID_RADIUS]\n        if close_avoid:\n            return min(close_avoid)[1]\n        close_take = [hit for hit in found.get("take", []) if hit[0] < TAKE_RADIUS]\n        if close_take:\n            return min(close_take)[1]\n        if found.get("follow"):\n            return min(found["follow"])[1]\n        if found.get("take"):\n            return min(found["take"])[1]\n        return self.fallback.pick(options, context)\n\n\nclass DrexPicker:\n    """`model` is a drex_max.model.DecisionModel, or anything with its predict(rows) method.\n\n    With goal None, STARTER_INSTRUCTIONS and STARTER_IMAGE_SIDE the request is the host starter\'s request,\n    word for word. Every token costs time (about 3 ms per option), so the request carries the option\n    labels only: no per-option notes and no screen text beyond the one-line goal.\n    """\n\n    def __init__(self, model, instructions=LIST_INSTRUCTIONS, image_side=DREX_IMAGE_SIDE):\n        self.model, self.instructions, self.image_side = model, instructions, image_side\n        self.probability, self.thought_s = 0.0, 0.0\n\n    def new_game(self):\n        pass\n\n    def pick(self, options, context):\n        start = time.time()\n        frame = Image.open(io.BytesIO(context["jpeg"])).convert("RGB")\n        frame.thumbnail((self.image_side, self.image_side))\n        state = f"Brief: {context[\'description\']}\\nControls: {context[\'controls\']}\\n"\n        if context["goal"]:                       # the goal already carries what the orchestrator read on the screen\n            state += f"Goal now: {context[\'goal\']}\\n"\n        state += f"Previous action: {context[\'previous\']}"\n        question = {"type": "choice", "instructions": self.instructions,\n                    "criteria": {option.label: None for option in options}}      # labels only: text costs time\n        probabilities = self.model.predict([{"state": state, "question": question, "images": [frame]}])[0]\n        if len(probabilities) != len(options):\n            raise ValueError(f"{len(probabilities)} probabilities for {len(options)} options")\n        best = max(range(len(options)), key=probabilities.__getitem__)\n        self.probability, self.thought_s = probabilities[best], time.time() - start\n        return best\n', 'o1_agent': b'"""The two-tier agent (O1): a slow orchestrator reads the screen and writes the option list, a fast\npicker picks every step, and a start step in code gets the game off its menu.\n\n    TwoTierAgent(orchestrator, picker)                      the orchestrator\'s list, refreshed in a background thread\n    TwoTierAgent(None, picker, options=default_options)     a fixed list built from the controls text, no orchestrator\n    TwoTierAgent(None, picker, options=starter_options(), start=False)\n                                                            the host starter\'s 255 options, nothing else\n\nstep() never waits for the orchestrator. Until its first answer the list is default_options(controls);\nwhen it fails or is slow, the last list stays. There is no sleep: a reply goes out as soon as it is ready.\n\nThe start step. The first frame of a game is taken as its opening screen (title, rules, PLAY). While the\ncurrent frame still shows that screen\'s layout (Scene.ink_match), the agent plays start candidates, one\nevery START_EVERY steps: the input that left this screen last time, the orchestrator\'s first option for a\nmenu or game-over screen, then start_candidates(controls). The picker takes over on the first frame that\nno longer matches. A game that dies back to the same screen is caught on the first frame, with no model call.\nA screen the orchestrator labels menu or gameover is remembered as a menu screen too, on trial: if the\nstart candidates do not get the game off it within START_PATIENCE_S, it was not a menu (or not one we\ncan leave) and it is forgotten. The opening screen is never forgotten.\n"""\nimport json\nimport os\nimport sys\nimport time\nimport traceback\nfrom concurrent.futures import ThreadPoolExecutor\n\nfrom gga.protocol import Action\nfrom o1_actions import (MAX_OPTIONS, InputState, Plan, default_options, movement_keys, parse_option,\n                        start_candidates)\nfrom o1_perception import MIN_INK, Scene\n\n# Tuning numbers, in one block.\nREFRESH_S = 25.0               # game seconds between orchestrator requests when the screen is steady\nMIN_GAP_S = 4.0                # never ask more often than this, whatever the screen does\nCHANGE_DISTANCE = 0.30         # colour-signature distance from the planned-on frame that counts as a new screen\nSTATIC_DISTANCE = 0.004        # below this between two steps, the screen "did not change"\nSTALL_STEPS = 15               # 3 s without a screen change: ask the orchestrator to look again\nMENU_MATCH = 0.6               # share of a menu screen\'s layout still showing that counts as "on that menu"\nOPENING_WINDOW_S = 3.0         # the opening screen is the first frame with a layout inside this time\nSTART_EVERY = 2                # steps between start candidates (400 ms: time for the game to react)\nSTART_PATIENCE_S = 10.0        # after this long on a menu, the picker plays too and candidates come every 5th step\nMENU_STATIC_STEPS = 3          # a screen the orchestrator calls a menu is kept only if it stood still this long\nMAX_LEARNED_MENUS = 2          # menu screens taken from the orchestrator per game, beside the opening screen\nNOTES_CHARS = 600              # screen text kept for the prompts\n\n\nclass TwoTierAgent:\n    def __init__(self, orchestrator, picker, options=None, start=True):\n        self.orchestrator, self.picker, self.start = orchestrator, picker, start\n        self.fixed_options = options                # a list, a callable(controls) -> list, or None\n        self.pool = ThreadPoolExecutor(1, thread_name_prefix="orchestrator") if orchestrator else None\n        self.trace_path = os.environ.get("O1_TRACE")\n        self.last_elapsed = float("inf")\n        self.step_s = 0.0                           # how long the last step() took\n        self.game = 0\n        self._new_game(None)\n\n    # ---- per-game state ----\n    def _new_game(self, info):\n        self.game += 1\n        self.inputs = InputState()\n        self.previous = "none"\n        self.steps = 0\n        self.static_steps = 0\n        self.last_scene = None\n        self.pending = None                         # (future, game, asked_at_elapsed_s, scene, screen stood still)\n        self.asked_at = None\n        self.retry = False                          # the last request failed: ask again after MIN_GAP_S\n        self.asked_on_menu = None\n        self.plan_scene = None\n        self.plan = None\n        self.menus = []                             # Scenes known to be menu screens; the opening screen first\n        self.learned = 0                            # how many of them came from the orchestrator, ever\n        self.menu_now = None                        # the menu Scene the current frame matches\n        self.opening = None                         # the opening screen\'s Scene\n        self.on_menu = False\n        self.menu_since = 0.0\n        self.start_index = 0\n        self.start_option = None                    # the orchestrator\'s input for a menu or game-over screen\n        self.worked = None                          # the start candidate played last before a menu went away\n        self.last_candidate = None\n        self.notes = ""\n        self.targets = {}\n        self.world = {"keys4": movement_keys(info["controls"] if info else ""), "player": None, "player_at": None}\n        self.candidates = start_candidates(info["controls"]) if info else []\n        if info is not None:\n            if callable(self.fixed_options):\n                options = self.fixed_options(info["controls"])\n            else:\n                options = self.fixed_options or default_options(info["controls"])\n            self.plan = Plan(None, options, "fixed" if self.fixed_options else "default")\n            self._trace({"event": "plan", "t": 0.0, "source": self.plan.source,\n                         "options": [o.label for o in options]})\n        self.picker.new_game()\n\n    def _trace(self, record):\n        if self.trace_path:\n            with open(self.trace_path, "a") as file:\n                file.write(json.dumps({"game": self.game, **record}) + "\\n")\n\n    # ---- the slow tier ----\n    def _take(self, plan, asked_scene, asked_static, t, asked_at):\n        """A new plan: the list, the goal, and what the orchestrator read off the screen."""\n        if plan.screen and plan.screen not in self.notes:\n            self.notes = (self.notes + " / " + plan.screen).strip(" /")[:NOTES_CHARS]\n        if plan.player:\n            self.world["player"] = plan.player\n        self.targets.update(plan.targets)\n        if plan.phase in ("menu", "gameover"):\n            self.start_option = plan.options[0]\n            known = any(asked_scene.ink_match(menu) >= MENU_MATCH for menu in self.menus)\n            # a new menu screen is remembered only if the screen stood still when it was read: a wrong\n            # "menu" on a moving gameplay frame must not make the start step fire during play\n            if not known and asked_static and self.learned < MAX_LEARNED_MENUS \\\n                    and len(asked_scene.ink()) >= MIN_INK * len(asked_scene.buckets):\n                self.menus.append(asked_scene)\n                self.learned += 1\n                self._trace({"event": "menu_learned", "t": t})\n        labels = {option.label for option in plan.options}\n        extra = []                                  # the colour targets as options, right after the first option\n        for colour, role in self.targets.items():\n            option = parse_option(f"{\'away\' if role == \'avoid\' else \'toward\'} {colour} | {role}")\n            if option.label not in labels:\n                extra.append(option)\n        plan.options = (plan.options[:1] + extra + plan.options[1:])[:MAX_OPTIONS]\n        self.plan, self.plan_scene = plan, asked_scene\n        self._trace({"event": "plan", "t": t, "asked_t": round(asked_at, 2), "source": plan.source,\n                     "latency_s": round(plan.latency_s, 2), "phase": plan.phase, "goal": plan.goal,\n                     "screen": plan.screen, "player": plan.player, "targets": plan.targets,\n                     "options": [o.label for o in plan.options], "rejected": plan.rejected})\n\n    def _orchestrate(self, obs, scene):\n        t = round(obs.elapsed_s, 2)\n        if self.pending is not None:\n            future, game, asked_at, asked_scene, asked_static = self.pending\n            if not future.done():\n                return\n            self.pending = None\n            if game == self.game:                   # an answer for a game that is over is dropped\n                try:\n                    self._take(future.result(), asked_scene, asked_static, t, asked_at)\n                except Exception as exc:            # the last list stays; ask again MIN_GAP_S from now\n                    self.plan_scene = asked_scene\n                    self.asked_at, self.retry = obs.elapsed_s, True\n                    self._trace({"event": "plan_failed", "t": t, "asked_t": round(asked_at, 2),\n                                 "error": f"{type(exc).__name__}: {exc}"[:400]})\n        since = float("inf") if self.asked_at is None else obs.elapsed_s - self.asked_at\n        why = None\n        if since >= REFRESH_S:\n            why = "timer"\n        elif since >= MIN_GAP_S:\n            if self.retry:\n                why = "retry after a failure"\n            elif self.asked_on_menu is not None and self.on_menu != self.asked_on_menu:\n                why = "menu appeared" if self.on_menu else "menu left"\n            elif self.plan_scene is not None and scene.distance(self.plan_scene) > CHANGE_DISTANCE:\n                why = "screen changed"\n            elif self.static_steps >= STALL_STEPS:\n                why = "screen stalled"\n        if why:\n            self.retry = False\n            self.asked_at, self.asked_on_menu = obs.elapsed_s, self.on_menu\n            future = self.pool.submit(self.orchestrator.propose, obs.info["description"], obs.info["controls"],\n                                      obs.image, self.plan.goal, self.notes)\n            self.pending = (future, self.game, obs.elapsed_s, scene, self.static_steps >= MENU_STATIC_STEPS)\n            self._trace({"event": "ask", "t": t, "why": why})\n\n    # ---- the start step ----\n    def _menu_state(self, obs, scene):\n        if not self.menus and obs.elapsed_s <= OPENING_WINDOW_S and len(scene.ink()) >= MIN_INK * len(scene.buckets):\n            self.menus.append(scene)\n            self.opening = scene\n        self.menu_now = next((menu for menu in self.menus if scene.ink_match(menu) >= MENU_MATCH), None)\n        if self.menu_now is not None and self.menu_now is not self.opening and self.on_menu \\\n                and obs.elapsed_s - self.menu_since >= START_PATIENCE_S:\n            self.menus.remove(self.menu_now)        # a learned "menu" the start step could not leave: forget it\n            self.menu_now = None\n            self._trace({"event": "menu_forgotten", "t": round(obs.elapsed_s, 2)})\n        on_menu = self.menu_now is not None\n        if on_menu and not self.on_menu:\n            self.menu_since, self.start_index = obs.elapsed_s, 0\n            self._trace({"event": "menu", "t": round(obs.elapsed_s, 2)})\n        if self.on_menu and not on_menu:\n            self.worked = self.last_candidate\n            self._trace({"event": "menu_left", "t": round(obs.elapsed_s, 2), "after_s": round(\n                obs.elapsed_s - self.menu_since, 2), "last_candidate": self.worked.label if self.worked else None})\n        self.on_menu = on_menu\n\n    def _start_candidate(self, obs):\n        """The start candidate due at this step, or None when it is not a candidate\'s turn."""\n        waited = obs.elapsed_s - self.menu_since\n        if self.steps % (START_EVERY if waited < START_PATIENCE_S else 5):\n            return None\n        seen, ordered = set(), []\n        for option in [self.worked, self.start_option, *self.candidates]:\n            if option is not None and option.label not in seen:\n                seen.add(option.label)\n                ordered.append(option)\n        option = ordered[self.start_index % len(ordered)]\n        self.start_index += 1\n        self.last_candidate = option\n        return option\n\n    # ---- one decision ----\n    def step(self, obs, tools):\n        began = time.time()\n        if obs.elapsed_s < self.last_elapsed:       # the clock started again: a new game\n            self._new_game(obs.info)\n        self.last_elapsed = obs.elapsed_s\n        self.steps += 1\n        scene = Scene(obs.image)\n        if self.last_scene is not None and scene.distance(self.last_scene) < STATIC_DISTANCE:\n            self.static_steps += 1\n        else:\n            self.static_steps = 0\n        self.last_scene = scene\n        self._menu_state(obs, scene)\n        if self.orchestrator is not None:\n            self._orchestrate(obs, scene)\n        if self.world["player"]:\n            self.world["player_at"] = scene.player(self.world["player"], self.world["player_at"])\n        options = self.plan.options\n        mode, option = "pick", None\n        if self.start and self.on_menu:\n            option = self._start_candidate(obs)\n            mode = "start" if option else "pick"\n            if option is None and obs.elapsed_s - self.menu_since < START_PATIENCE_S:\n                mode = "hold"                       # between two candidates: let the last one take effect\n        if mode == "pick":\n            try:\n                index = self.picker.pick(options, {\n                    "jpeg": obs.image, "scene": scene, "description": obs.info["description"],\n                    "controls": obs.info["controls"], "goal": self.plan.goal, "notes": self.notes,\n                    "previous": self.previous, "static_steps": self.static_steps, "targets": self.targets,\n                    "player": self.world["player"], "player_at": self.world["player_at"]})\n            except Exception:                       # a picker failure must not cost the step: play the first option\n                print(traceback.format_exc(), file=sys.stderr, flush=True)\n                self._trace({"event": "pick_failed", "t": round(obs.elapsed_s, 2),\n                             "error": traceback.format_exc()[-400:]})\n                index = 0\n            option = options[index]\n        if option is None:\n            action, label = Action("skip"), "skip"\n        else:\n            action = self.inputs.play(option, obs.info["width"], obs.info["height"], scene, self.world)\n            label = self.previous = option.label\n        last = obs.last_action or {}\n        self._trace({"event": "step", "t": round(obs.elapsed_s, 2), "mode": mode, "pick": label, "n": len(options),\n                     "menu": self.on_menu, "ms": round(1000 * (time.time() - began), 1), "last_ok": last.get("ok"),\n                     "last_error": last.get("error"), "lat": last.get("wall_latency_s")})\n        self.step_s = time.time() - began\n        return action\n'}.items():
    (_OZ_MODULE_ROOT / (_oz_name + '.py')).write_bytes(_oz_src)
sys.path.insert(0, str(_OZ_MODULE_ROOT))

SERVED_MODEL_NAME = os.environ.get('GGA_SERVED_MODEL_NAME', 'flashnext')
SERVED_MODEL_PORT = int(os.environ.get('GGA_SERVED_MODEL_PORT', '8001'))
_LOOPBACK = '127.0.0.1'
FLASH_URL = os.environ.get('GGA_FLASH_URL', 'http://' + _LOOPBACK + ':' + str(SERVED_MODEL_PORT))
FLASH_PROC = FLASH_ARGS = FLASH_ENV = None
NOTEBOOK_START_TIME = time.time()


def _flash_healthy(timeout=2.0):
    import urllib.request
    try:
        with urllib.request.urlopen(FLASH_URL + '/health', timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def launch_flash():
    raise RuntimeError('Standalone ozertuu generic export cannot launch or restart SGLang')


def show_log_tail(*args, **kwargs):
    pass

# From GGA: QwenFN agent by nihilisticneuralnet (Version 4): https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent?scriptVersionId=373376666
# 3. Model backend: Qwen3.8-Flash-Next over SGLang's OpenAI-compatible API, plus a manager that waits for the server
#    and relaunches it if it dies.
import base64, contextlib, io, json, os, re, signal, threading, time, urllib.request
from PIL import Image


COACH_THINK = 2000   # tokens of coach reasoning per call (0: thinking off)
COACH_STATS = {'calls': 0, 'fallbacks': 0, 'think_chars': 0, 'seconds': 0.0}


CONVO_WINDOW = 98304     # server context, including this request and its continuation
CONVO_KEEP_TOKENS = 36864  # low-water mark for recent complete exchanges after eviction
COACH_STATS.update(prompt_tokens=0, cached_tokens=0, trims=0, errors=0, think_in_content=0)
CONVO_THINK_IN_CONTENT = False   # set if the server refuses reasoning_content in earlier assistant turns


# A fresh interpreter per request. No game objects, files, network or action channel.
_COMPUTE_WORKER = r'''
import ast, sys, json, math, heapq, itertools, collections, dis, traceback, builtins, time
from types import SimpleNamespace
import difflib, mmap, copy, bisect, cmath, functools, statistics, random, fractions, decimal, numbers, re, string
payload = json.loads(sys.stdin.buffer.readline())
if sys.platform.startswith('linux'):
    import resource, signal
    def cpu_limit(sig, frame):
        signal.signal(sig, signal.SIG_DFL)
        while frame and frame.f_code.co_filename not in ('compute','retained'):
            frame = frame.f_back
        if frame:
            print(f'{frame.f_code.co_filename} L{frame.f_lineno} {frame.f_code.co_name}',file=sys.stderr,flush=True)
        if globals().get('output'): print(output[-400:],file=sys.stderr,flush=True)
        signal.raise_signal(sig)
    signal.signal(signal.SIGXCPU, cpu_limit)
    resource.setrlimit(resource.RLIMIT_AS, (192<<20,)*2)
    cpu = payload.get('cpu',1)
    if 'senses' not in payload:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu,cpu+1))
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
w,h = payload['size']
if payload.get('memory') is not None:
    print('repeat:prepare',file=sys.stderr,flush=True)
if 'pixel_map' in payload:
    handle,size = payload['pixel_map']
    if sys.platform=='win32':
        pixels = mmap.mmap(-1,size,tagname=handle,access=mmap.ACCESS_READ)
    else:
        pixels = mmap.mmap(handle,size,access=mmap.ACCESS_READ)
else:
    pixels = sys.stdin.buffer.read()
def sample_rgb(x,y,offset):
    if not (0 <= x <= 999 and 0 <= y <= 999):
        raise ValueError('coordinates must be 0..999')
    i = 3*(offset+round(y*(h-1)/999)*w+round(x*(w-1)/999))
    return tuple(pixels[i:i+3])
def rgb(x,y):
    return sample_rgb(x,y,0)
def cell(c,r):
    xs,ys = payload['grid']
    if not (0 <= c < len(xs)-1 and 0 <= r < len(ys)-1):
        raise ValueError('out of grid')
    return tuple(round(999*(axis[i]+axis[i+1])/2) for axis,i in ((xs,c),(ys,r)))
output = ''
def emit(*args,sep=' ',end='\n'):
    global output
    output += sep.join(map(str,args))+end
    if len(output)>12288:
        output = output[:8100]+'\n... output shortened ...\n'+output[-4100:]
# Project public numerical APIs, not module globals (some reference sys, os or file loaders).
api = {}
for mod in (math,cmath,itertools,collections,heapq,bisect,statistics,random,fractions,decimal,numbers,re):
    names = getattr(mod,'__all__',vars(mod))
    api[mod.__name__] = SimpleNamespace(**{k:getattr(mod,k) for k in names
        if not k.startswith('_') and k not in ('SystemRandom','namedtuple','seed','getstate','setstate')})
api['functools'] = SimpleNamespace(**{k:getattr(functools,k) for k in
    'cache lru_cache partial reduce cmp_to_key cached_property total_ordering'.split()})
api['string'] = SimpleNamespace(**{k:v for k,v in vars(string).items() if not k.startswith('_') and isinstance(v,str)})
api['copy'] = SimpleNamespace(copy=copy.copy,deepcopy=copy.deepcopy)
api['difflib'] = SimpleNamespace(SequenceMatcher=difflib.SequenceMatcher,get_close_matches=difflib.get_close_matches)
api['time'] = SimpleNamespace(monotonic=time.monotonic,perf_counter=time.perf_counter)
# Report a stalled expansion only if the entire program made just one pop.
class ObservedQueue(collections.deque):
    pops = 0
    def popleft(self):
        item = super().popleft()
        ObservedQueue.pops += 1
        return item
api['collections'].deque = ObservedQueue
def load(name, globals=None, locals=None, fromlist=(), level=0):
    if name == 'PIL':
        raise ImportError('No PIL imports. Use rgb(x,y) on the current image directly.')
    if level or name not in api:
        raise ImportError('available: '+', '.join(api))
    return api[name]
safe = {k:getattr(builtins,k) for k in (
        'abs all any ascii bin bool bytearray bytes callable chr classmethod complex dict divmod enumerate '
        'filter float format frozenset hash hex int isinstance issubclass iter len list map max memoryview '
        'min next object oct ord pow property range repr reversed round set slice sorted staticmethod str '
        'sum super tuple zip __build_class__').split()}
safe.update({k:v for k,v in vars(builtins).items() if isinstance(v,type) and issubclass(v,Exception)})
safe.update(print=emit, deque=ObservedQueue, __import__=load, type=lambda obj: type(obj), __name__='compute')
MAX_PATH = 64
plan = []
policy = []
def repeat(fn):
    if not payload['board'] and not payload.get('manual'):
        raise ValueError('No action sent. repeat needs a turns board or manual turns. Use MODE: turns with one ACT for a discrete move.')
    if policy or plan or not callable(fn):
        raise ValueError('choose one repeat(function) OR play(...)')
    policy.append(fn)
cut = ''
def play(actions, predictions=None, *, start=None, render=None):
    global cut
    if plan: raise ValueError('one plan per call')
    cut = ''
    def prefix(n,why):
        global cut
        cut = f'Unsent tail: {len(actions)-n} starting at #{n+1} {str(actions[n])[:50]} ({why}).'
        return actions[:n]
    if not payload['board']:
        raise ValueError('No action sent. play needs a turns board. Use decide for a single move, or repeat(choose) for a screen policy in non-grid turns.')
    unverified = predictions is None
    if unverified: predictions = ()
    # A custom solver must map its own state back to observable IDs.
    if start is not None or render is not None:
        if not callable(predictions) or not callable(render) or freeze(render(start)) != freeze(payload['board']):
            raise ValueError('play(path,step,start=state,render=to_board) must reproduce NOW')
        if not isinstance(actions,(list,tuple)) or not 1<=len(actions)<=MAX_PATH:
            raise ValueError('need 1..64 actions')
        step, predictions, state = predictions, [], start
        for a in actions:
            state = step(state,a)
            if state is None:
                raise ValueError('unknown transition at move '+str(len(predictions)+1))
            predictions.append(freeze(render(state)))
    if callable(predictions) and isinstance(actions,(list,tuple)):
        step, predictions, state = predictions, [], freeze(payload['board'])
        for a in actions[:MAX_PATH]:
            state = advance(step,state,tuple(a) if isinstance(a,list) else a)
            if state is None:
                actions = prefix(len(predictions),'step returned None on visual IDs')
                if not actions: return
                break
            predictions.append(state)
    if not isinstance(actions,(list,tuple)) or not isinstance(predictions,(list,tuple)):
        raise ValueError('play expects a list of actions and a list of predictions')
    if plan or not 1<=len(actions)<=MAX_PATH:
        raise ValueError('need a board and one plan of 1..64 actions')
    if len(predictions)>len(actions):
        raise ValueError('more predictions than actions')
    if unverified:
        if len(actions)>8:
            actions = prefix(8,'unpredicted limit 8')
    elif len(predictions)<len(actions)-1:
        actions = prefix(len(predictions)+1,'no further predictions')
    for i,a in enumerate(actions):
        after = predictions[i] if i<len(predictions) else None
        if not unverified and after is None and i+1<len(actions):
            raise ValueError('missing intermediate prediction')
        plan.append([a,after])
objects = {int(k):v for k,v in payload['objects'].items()}
for obj in objects.values():
    obj['cells'] = [tuple(pos) for pos in obj['cells']]
def changes(index=-1):
    if not payload['history']: return []
    _,before,after = payload['history'][index]
    return [(x,y,t,after[y][x]) for y,r in enumerate(before) for x,t in enumerate(r) if t!=after[y][x]]
moves = [tuple(a) if isinstance(a,list) else a for a in payload['moves']]
def freeze(state):
    if not isinstance(state,(tuple,list)) or not state or not all(
        isinstance(r,(tuple,list)) and len(r)==len(state[0]) for r in state) or (
        set(map(type,itertools.chain.from_iterable(state))) - {int}):
        raise ValueError('expected rectangular board of integer visual IDs')
    return tuple(map(tuple,state))

def advance(transition,state,action):
    predicted = transition(list(map(list,state)),action)
    if predicted is None:
        return None
    predicted = freeze(predicted)
    if len(predicted)!=len(state) or len(predicted[0])!=len(state[0]):
        raise ValueError('transition changed board dimensions')
    return predicted

def check_history(transition):
    errors = []
    tested = 0
    boundaries = {i for i,v in enumerate(payload.get('boundaries',[])) if v}
    if boundaries:
        emit('Skipped possible boundaries at history indices',sorted(boundaries))
    for i,((cmd,before,after),a) in enumerate(zip(payload['history'],moves)):
        if i in boundaries or a is None:
            continue
        tested += 1
        try:
            guess = advance(transition,before,a)
            delta = [(x,y,guess[y][x] if guess else None,v) for y,r in enumerate(after)
                     for x,v in enumerate(r) if not guess or guess[y][x]!=v][:5]
            if delta:
                errors.append((i,a,delta if guess else 'returned None on observed action'))
        except Exception as exc:
            errors.append((i,a,type(exc).__name__+': '+str(exc)[:120]))
    emit('history checked',tested,'of',len(moves),'mismatches',len(errors),
         'first (index,move,col/row/predicted/seen):',errors[:1] if tested else 'no evidence')
    return errors

def search(start,actions,transition,goal):
    # Parent links avoid copying whole paths. Only play() or repeat() can submit a proposal.
    start = freeze(start)
    parent = {start:None}
    queue = collections.deque([(start,0)])
    fixed = None if callable(actions) else tuple(actions)
    trials = 0
    def stats():
        emit('BFS: visited',len(parent),'tried',trials,'first action',str(first)[:80],
             'root candidates',root,'new successors',children)
    first, root, children = None, 0, 0
    solved = goal(list(map(list,start)))
    while queue:
        state,depth = queue.popleft()
        if solved:
            path,boards = [],[]
            while parent[state] is not None:
                boards.append(list(map(list,state)))
                state,a = parent[state]
                path.append(a)
            stats()
            emit('search found',len(path),'moves')
            return path[::-1],boards[::-1]
        if depth>=MAX_PATH:
            continue
        for a in (actions(list(map(list,state))) if fixed is None else fixed):
            if depth==0:
                if not root: first = a
                root += 1
            trials += 1
            if trials>48000 or len(parent)>=12000:
                stats()
                emit('Search budget reached; reduce branching. No impossibility proved.')
                return None
            if not (isinstance(a,str) or isinstance(a,(tuple,list)) and len(a) in (2,4) and
                    all(type(v) is int and 0<=v<n for v,n in zip(a,(len(state[0]),len(state))*2))
                    and (len(a)==2 or a[:2]!=a[2:])):
                raise ValueError('use a cell, a drag with distinct endpoints, or a key name')
            a = tuple(a) if isinstance(a,list) else a
            nxt = advance(transition,state,a)
            if nxt is not None and nxt not in parent:
                if not depth: children += 1
                parent[nxt] = state,a
                if goal(list(map(list,nxt))):
                    solved = True
                    queue.appendleft((nxt,depth+1))
                    break
                queue.append((nxt,depth+1))
    stats()
    emit('No path found within 64 steps under this model. Recheck rules or try a subgoal.')
    return None

ns = dict(__builtins__=safe,mem=ast.literal_eval(payload.get("scratch","{}")),objects=objects,changes=changes,rgb=rgb,cell=cell,grid=tuple(payload['shape']),
          moves=moves,check_history=check_history,search=search,diff_regions=lambda:payload['diff'],
          board=payload['board'],history=payload['history'],play=play,repeat=repeat,
          source=lambda name:payload['helpers'].get(name,'No such helper'))
if payload.get('manual'):
    def before_rgb(x,y):
        return sample_rgb(x,y,w*h) if payload.get('last') else None
    ns['before_rgb'] = before_rgb
if 'senses' in payload:
    # Trusted detector definitions run outside the model namespace. No game or parent objects.
    meta = payload['senses']
    sys.path.append(meta['packages'])
    import numpy as _np
    _math = math
    exec(meta['api'])
    def plane(key,dtype):
        shape = meta[key]
        if not shape: return None
        global offset
        arr = _np.frombuffer(pixels,dtype=dtype,count=math.prod(shape),offset=offset).reshape(shape)
        offset += arr.nbytes
        return arr
    offset = 3*w*h
    view = plane('view','int16')
    prev = plane('prev','int16')
    mask = plane('mask','bool')
    l,t,_,_ = meta['box']
    def rgb_at(xy):
        x,y = xy[0]-l,xy[1]-t
        i = 3*(y*w+x)
        return tuple(pixels[i:i+3])
    raw = SimpleNamespace(getpixel=rgb_at)
    player = Blob(*meta['player']) if meta['player'] else None
    tr = SimpleNamespace(view=view,prev=prev,t=meta['t'],shift=meta['shift'],tracks=meta['tracks'],
                         static_mask=lambda:mask,me=lambda:player,sources=[(view,raw,meta['box'])])
    ns['s'] = CtlState(view,prev,ns['mem'],meta['t'],0,'',tr)
    if sys.platform.startswith('linux'):
        # Keep the model's CPU budget independent of the cost of loading NumPy.
        limit = math.ceil(time.process_time()+cpu)
        resource.setrlimit(resource.RLIMIT_CPU, (limit,limit+1))
        signal.signal(signal.SIGPROF,cpu_limit)
        signal.setitimer(signal.ITIMER_PROF,cpu)
    def read_blob(obj,key,*default):
        if type(obj) is not Blob or type(key) is not str or key.startswith('_'):
            raise ValueError('getattr supports public Blob fields only')
        return getattr(obj,key,*default)
    safe['getattr'] = read_blob
    if 'draft' in payload:
        exec(payload['compiler'])
        fn,error = ctl_compile(payload['draft'])
        state = CtlState(view,prev,{},0.,0,'',tr)
        try:
            out = _limited(fn,(state,)) if fn else None
            hits = [f'{key}: {len(bs)} hits, first {bs[:2]}' for key,bs in state.seen.items()]
            result = json.dumps([out,error,hits])
            if len(result)>65536: raise ValueError('Dry run output too large')
        except BaseException as exc:
            lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename==_CTL_FILE]
            where = f'L{_ctl_lines(payload["draft"])[lines[-1]-1][0]}: ' if lines else ''
            result = json.dumps([None,where+type(exc).__name__+': '+str(exc)[:100],[]])
        print(result)
        sys.exit()
reserved = set(ns)
def validate(tree):
    for node in ast.walk(tree):
        if isinstance(node,ast.Attribute) and (node.attr.startswith(('_','gi_','cr_','ag_','tb_','f_'))
                or node.attr in ('format_map','format','mro','tofile','fromfile')):
            raise ValueError('private or indirect attribute '+node.attr)
        if isinstance(node,ast.Name) and node.id.startswith('__'):
            raise ValueError('private name')
        if isinstance(node,ast.ImportFrom) and node.module=='math' and not node.level:
            if len(node.names)==1 and node.names[0].name=='*':
                continue  # load() returns only the projected public math namespace.
        if isinstance(node,(ast.Import,ast.ImportFrom)) and any(a.name.startswith('_') or a.name=='*' for a in node.names):
            raise ValueError('explicit public imports only')

def standalone(fn,literals):
    # Restrict what is replayed on future turns, not what may run in this call.
    if fn.decorator_list or getattr(fn,'type_params',()) or any(isinstance(n,ast.Global) for n in ast.walk(fn)):
        return False
    fn.returns = None
    for arg in ast.walk(fn.args):
        if isinstance(arg,ast.arg):
            arg.annotation = None
    for defaults in (fn.args.defaults,fn.args.kw_defaults):
        for i,arg in enumerate(defaults):
            if arg is None: continue
            if isinstance(arg,ast.Name) and arg.id in literals:
                defaults[i] = literals[arg.id]
            if (isinstance(arg,ast.Attribute) and isinstance(arg.value,ast.Name)
                    and arg.value.id=='time' and arg.attr in ('monotonic','perf_counter')
                    and ns.get('time') is api['time']):
                continue
            try: ast.literal_eval(defaults[i])
            except (ValueError,TypeError): return False
    return True
def globals_used(code):
    # Only executable global loads count, including nested functions and comprehensions.
    names = set()
    local = {op.argval for op in dis.get_instructions(code) if op.opname=='STORE_NAME'}
    for op in dis.get_instructions(code):
        if op.opname == 'LOAD_GLOBAL' or (op.opname=='LOAD_NAME' and op.argval!='__name__' and op.argval not in local):
            names.add(op.argval)
        elif op.opname == 'LOAD_CONST' and isinstance(op.argval,type(code)):
            names.update(globals_used(op.argval))
    return names
try:
    old = {}
    prior_imports = {}
    imports = []
    provided = {**safe, **ns}
    exports = {key:vars(mod).copy() for key,mod in api.items()}
    for key,source in payload['helpers'].items():
        try:
            tree = ast.parse(source)
            validate(tree)
            exec(compile(tree,'retained','exec'), ns)
            prior_imports[key] = tree.body[:-1]
            imports.extend(tree.body[:-1])
            old[key] = tree.body[-1]
        except Exception as exc:
            emit('Skipped helper',key,type(exc).__name__,str(exc)[:100])
    restored = {key:ns[key] for key in old}
    prior = ns.copy()
    text = payload['code']
    tree = ast.parse(text)
    validate(tree)
    failure = None
    try:
        # Display a final value once, without replaying any side effects.
        tail = tree.body.pop() if tree.body and isinstance(tree.body[-1],ast.Expr) else None
        exec(compile(tree,'compute','exec'),ns)
        if tail:
            value = eval(compile(ast.Expression(tail.value),'compute','eval'),ns)
            if value is not None: emit(value)
    except Exception as exc:
        failure = exc
        plan.clear()
        policy.clear()
    if ObservedQueue.pops==1 and not plan and not policy:
        emit('Only one deque pop overall. If no solution, check successors and action format.')
    if 'result' in ns:
        emit(ns['result'])
    # Restore only individual aliases that still refer to the sandbox export.
    imports.extend(n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)))
    bindings = {}
    for node in imports:
        for alias in node.names:
            key = alias.asname or alias.name
            if isinstance(node,ast.Import):
                expected = api.get(alias.name)
                single = ast.Import(names=[alias])
            else:
                if node.level: continue
                expected = exports.get(node.module,{}).get(alias.name)
                single = ast.ImportFrom(module=node.module,names=[alias],level=0)
            if expected is not None and ns.get(key) is expected:
                bindings[key] = single
    available = {k for k,v in provided.items() if ns.get(k,safe.get(k)) is v}
    saved = {}
    literals = {}
    for stmt in tree.body:
        if isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name):
            key = stmt.targets[0].id
            try:
                value = ast.literal_eval(stmt.value)
                if key not in reserved and key not in safe and len(repr(value))<=2048 and key in ns and repr(value)==repr(ns[key]):
                    literals[key] = stmt.value
            except (ValueError,TypeError):
                # Keep small derived constants for repeat. Never capture observations
                # or execute the original expression again on subsequent boards.
                if not (policy and key.isupper() and key in ns and key not in reserved and key not in safe
                        and (type(ns[key]) in (int,float) or
                             (type(ns[key]) in (list,tuple,dict) and len(ns[key])<=256))):
                    continue
                expr = compile(ast.Expression(stmt.value),'table','eval')
                names = globals_used(expr) | {op.argval for op in dis.get_instructions(expr) if op.opname=='LOAD_NAME'}
                if names - literals.keys() - {'range','len','tuple','list','dict'}:
                    continue
                try:
                    value = repr(ns[key])
                    if len(value)<=2048 and ast.literal_eval(value)==ns[key]:
                        literals[key] = ast.parse(value,mode='eval').body
                except (SyntaxError,ValueError,TypeError,RecursionError):
                    pass
    # A later exception may leave either the new or the restored definition live.
    candidates = {k:fn for k,fn in old.items() if failure or ns.get(k) is restored[k]}
    for fn in tree.body:
        if not isinstance(fn,ast.FunctionDef): continue
        value = ns.get(fn.name)
        if fn.decorator_list and value is not None and value is not restored.get(fn.name):
            emit('Not retained: decorated function',fn.name,'use a plain def for reuse')
            continue
        if (type(value) is not type(emit) or value.__name__!=fn.name
                or value.__code__.co_filename!='compute' or value.__code__.co_firstlineno!=fn.lineno):
            continue
        if fn.name in safe or fn.name in reserved or len(fn.name)>48:
            emit('Not retained: reserved or long name',fn.name)
            continue
        if not standalone(fn,literals):
            emit('Ran this turn only:',fn.name)
            continue
        candidates[fn.name] = fn
    library = {}
    for fn in candidates.values():
        if fn is old.get(fn.name):
            # Old helpers keep their own imports even if this call reused the alias.
            kept = []
            for node in prior_imports[fn.name]:
                alias = node.names[0]
                key = alias.asname or alias.name
                if ns.get(key) is not prior.get(key):
                    fn.body.insert(0,node)
                    emit('Retained original import for',fn.name,key)
                else:
                    kept.append(node)
            library[fn.name] = ast.unparse(ast.Module(body=kept+[fn],type_ignores=[]))
            continue
        used = globals_used(compile(ast.unparse(fn),'fn','exec'))
        # Bind only referenced constant literals, never a board or a computed plan.
        for key in sorted(used & literals.keys()):
            # Do not consume user keywords. Mutable captures travel in repeat's function state.
            literal = ast.unparse(literals[key])
            if any(isinstance(n,(ast.List,ast.Dict,ast.Set)) for n in ast.walk(literals[key])):
                attr = fn.name+'.bound_'+key
                bind = f'try: {key} = {attr}\nexcept AttributeError: {key} = {attr} = {literal}'
            else:
                bind = f'{key} = {literal}'
            fn.body[:0] = ast.parse(bind).body
        used.update(n.id for arg in fn.args.defaults+fn.args.kw_defaults if arg for n in ast.walk(arg) if isinstance(n,ast.Name))
        deps = [bindings[k] for k in sorted(used & bindings.keys())]
        source = ast.unparse(ast.Module(body=deps+[fn],type_ignores=[]))
        library[fn.name] = source
        if fn is not old.get(fn.name):
            saved[fn.name] = source
    while True:
        invalid, links = {}, {}
        for name,src in library.items():
            code = compile(src,'fn','exec')
            local = {op.argval for op in dis.get_instructions(code) if op.opname=='STORE_NAME'}
            required = globals_used(code)-local-available
            links[name] = required & library.keys()
            missing = required-library.keys()
            if missing:
                invalid[name] = sorted(missing)
        if not invalid: break
        for name,missing in invalid.items():
            del library[name]
            emit('Not retained:',name,'pass as arguments:',missing)
    for key in old.keys()-candidates.keys():
        emit('Not retained: replaced or removed',key)
    if failure:
        for key in saved.keys() & old.keys() & library.keys():
            emit('Retained new definition of',key)
    if len(library)>16 or sum(map(len,library.values()))>49152:
        # Pack complete dependency groups. Keep execution order and bound cyclic graphs.
        keep = set()
        roots = [k for k in library if policy and ns.get(k) is policy[0]]
        for root in roots + list(reversed(saved)) + list(reversed(library)):
            if root in keep or root not in library:
                continue
            group, stack = set(), [root]
            while stack and len(keep)+len(group)<=16:
                key = stack.pop()
                if key not in keep and key not in group:
                    group.add(key)
                    stack.extend(links[key])
            if len(keep)+len(group)<=16 and sum(len(library[k]) for k in keep|group)<=49152:
                keep.update(group)
        emit('Helper budget (16 defs/49152 chars), not retained:', ', '.join(k for k in library if k not in keep)[:180])
        library = {k:v for k,v in library.items() if k in keep}
    name = None
    if failure is not None: raise failure
    extra = []
    if 'scratch' in payload:
        scratch = repr(ns['mem'])
        try:
            if (type(ns['mem']) is not dict or len(scratch.encode())>32768
                    or ast.literal_eval(scratch)!=ns['mem']):
                raise ValueError()
        except (ValueError,TypeError,SyntaxError,RecursionError):
            raise ValueError('mem must be a literal dict <=32 KiB. Previous mem kept. Reduce data and retry.')
        extra = [scratch]
    if policy:
        name = next((n for n in library if ns.get(n) is policy[0]),None)
        if plan or not name or (name in saved and library.get(name)!=saved[name]):
            raise ValueError('repeat needs a retained function and no separate play. '+output[-220:])
        # A rejected redefinition must never silently dispatch the previous callable.
        pending, checked = [name], set()
        while pending:
            key = pending.pop()
            if key in checked: continue
            checked.add(key)
            if (library[key]!=saved[key] if key in saved else ns.get(key) is not restored.get(key)):
                raise ValueError(f'repeat: replacement {key} not retained. Prior version not run. '+output[-220:])
            pending.extend(links[key])
        # Use the same retained definitions on the first and all subsequent boards.
        env = {k:ns[k] for k in reserved}
        for src in library.values():
            exec(compile(src,'retained','exec'),env)
        # Keep only bounded literal data. The parent never evaluates worker state.
        def snapshot(fn):
            args = {i:v for i,v in enumerate(fn.__defaults__ or ()) if v is not time.monotonic and v is not time.perf_counter}
            kwargs = {k:v for k,v in (fn.__kwdefaults__ or {}).items() if v is not time.monotonic and v is not time.perf_counter}
            return args,kwargs,vars(fn)
        if payload.get('memory'):
            data,states = ast.literal_eval(payload['memory'])
            env['mem'].update(data)
            for key,(args,kwargs,attrs) in states.items():
                fn = env[key]
                if args: fn.__defaults__ = tuple(args.get(i,v) for i,v in enumerate(fn.__defaults__))
                if kwargs: fn.__kwdefaults__.update(kwargs)
                vars(fn).update(attrs)
        if payload.get('memory') is not None:
            print('repeat:choose',file=sys.stderr,flush=True)
        action = env[name](payload.get('last') if payload.get('manual') else [row[:] for row in payload['board']])
        if payload.get('memory') is not None:
            print('repeat:result',file=sys.stderr,flush=True)
        if action is not None or plan:
            states = {k:snapshot(env[k]) for k in library if any(snapshot(env[k]))}
            memory = repr((env['mem'],states))
            if len(memory)>32768:
                raise ValueError('repeat memory exceeds 32K characters')
            try:
                if ast.literal_eval(memory)!=(env['mem'],states): raise ValueError()
            except (SyntaxError,ValueError,TypeError,RecursionError):
                raise ValueError('repeat memory needs small acyclic literal data')
        if action is not None:
            if payload.get('manual'):
                plan.append([action,None])
            else:
                play([action])
        if len(plan)>1:
            raise ValueError('repeat permits one move per settled board')
        if not plan:
            emit('Policy returned None; hand back to Coach.')
    if len(json.dumps(plan))>65536:
        raise ValueError('plan too large')
    if cut: output = cut+'\n'+output
    print(json.dumps([output or 'No output; use print or result.', library, plan, name]+([memory] if name and plan and 'memory' in payload else [])+extra))
except Exception as exc:
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename in ('compute','retained')]
    where = ' -> '.join(f'{f.filename} L{f.lineno} {f.name}' for f in frames[-3:])
    line = frames[-1].lineno if frames else getattr(exc,'lineno',None)
    lines = text.splitlines() if not frames or frames[-1].filename=='compute' else []
    stmt = lines[line-1].strip()[:160] if line and 0<line<=len(lines) else ''
    detail = f'{type(exc).__name__} at line {line or "?"}: {str(exc)[:300]}\n{where} {stmt}'
    if output: detail += '\nBefore exception:\n'+output[-1800:]
    print(json.dumps([detail,library if globals().get('failure') is exc and 'library' in globals() else None,[],None]))
if payload.get('memory') is not None:
    # The one-shot policy process owns no persistent resources. Flush the complete
    # reply before exiting without the cost of Python module teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    import os
    os._exit(0)
'''


def _excerpt(text,limit):
    if len(text)<=limit:
        return text
    tail = limit//3
    return text[:limit-tail-5]+' ... '+text[-tail:]


def _compute_request(out):
    if isinstance(out, (_Decision, _DecisionError)):
        return None
    return re.match(r'(?i)^\s*(?:SCREEN:\s*)?TOOL:\s*python\b', out)


_PY_TOOL = dict(type='function',function=dict(name='python',
    description='Run Python on this observation. Pass only Python source as code. Do not combine with ACT.',
    parameters=dict(type='object',properties=dict(code=dict(type='string')),required=['code'])))


_DECIDE_TOOL = dict(type='function',function=dict(name='decide',
    description='Submit one decision. Live: plan for the fast player and/or keep or stop control. Turns: act. Do not combine with python.',
    parameters=dict(type='object',properties=dict(
        mode=dict(type='string',enum=['live','turns']),
        plan=dict(type='string',description='Next tactic and expected visible effect.'),
        act=dict(type='string',description='Turns command, e.g. tap KEY, click X Y or cell C R.'),
        controller=dict(type='string',enum=['keep','none'],description='Live only. none hands back to the fast player.'),
        screen=dict(type='string'),learned=dict(type='string'),score=dict(type='string')),required=['mode'])))


class _Decision(str):
    """Keep native arguments through async delivery and history. Text is for existing logs."""
    def __new__(cls, args):
        if not isinstance(args,dict):
            raise ValueError('expected an object')
        fields = {}
        for key,value in args.items():
            if value is None or value=='':
                continue
            key = key.upper()
            if key in ('CONTROLLER','CODE'):
                key = 'CODE'
            if key not in ('MODE','ACT','PLAN','CODE','SCREEN','LEARNED','SCORE'):
                raise ValueError('unknown field '+key[:60])
            if not isinstance(value,str) and not (key=='SCORE' and isinstance(value,(int,float))):
                raise ValueError(key+' needs text')
            if key in fields:
                raise ValueError('duplicate '+key)
            fields[key] = ' '.join(str(value).splitlines()).strip()
        mode = fields.get('MODE','').lower()
        if mode=='turn': mode='turns'
        act = fields.get('ACT','').lower() not in ('','none')
        ctl = fields.get('CODE','').lower()
        if not mode and (act or ctl):
            mode = 'turns' if act else 'live'
        if mode not in ('turns','live'):
            raise ValueError('choose live or turns')
        if mode=='turns':
            if not act or (ctl and not _stop_code(ctl)):
                raise ValueError('turns needs act without an active controller')
            fields.pop('CODE',None)  # Yield only once a valid turn is ready.
        else:
            if act or (ctl and ctl!='keep' and not _stop_code(ctl)):
                raise ValueError('live uses plan or controller keep/none; install via python')
            if not fields.get('PLAN') and not ctl:
                raise ValueError('supply a live plan or controller choice')
            if ctl: fields['CODE'] = 'keep' if ctl=='keep' else 'none'
        fields['MODE'] = mode
        obj = super().__new__(cls,'\n'.join(f'{k}: {fields[k]}' for k in
                              ('SCREEN','SCORE','LEARNED','PLAN','MODE','ACT','CODE') if k in fields))
        obj.fields = fields
        obj.args = args
        return obj


class _DecisionError(str):
    pass


def _tool_messages(messages):
    # Keep trim accounting in complete user/answer pairs. Render tool exchanges only on the wire.
    result = []
    for i,msg in enumerate(messages):
        msg = msg.copy()
        serial = msg.pop('_serial',i)
        batch = msg.pop('_batch',None)
        decision = msg.pop('_decision',None)
        if decision is not None:
            uid = f'decide_{serial}'
            head,marker,_ = msg['content'].partition('</think>') if msg['content'].startswith('<think>') else ('','','')
            fn = dict(name='decide',arguments=json.dumps(decision))
            result.append(dict(msg,content=head+marker if marker else '',
                               tool_calls=[dict(id=uid,type='function',function=fn)]))
            result.append(dict(role='tool',tool_call_id=uid,content='Decision submitted. Check the next observation for actual execution.'))
            continue
        text = msg.get('content')
        if msg['role']=='user' and isinstance(text,str) and text.startswith('Python observation') and result and result[-1]['role']=='tool':
            result[-1]['content'] = text
            continue
        if msg['role']=='assistant' and i+1<len(messages) and isinstance(text,str):
            thought,marker,out = text.partition('</think>')
            out = out if marker else text
            match = _compute_request(out)
            if match and out[match.end():].strip():
                import hashlib
                code = out[match.end():].strip()
                calls, replies = [], []
                clean = dict(msg,content=thought+marker if marker else '')
                for j,(src,value) in enumerate(batch or [(code,'See the next observation for actual execution.')]):
                    uid = 'call_'+hashlib.sha256(f'{serial}/{j}\n{src}'.encode()).hexdigest()[:16]
                    calls.append(dict(id=uid,type='function',function=dict(name='python',arguments=json.dumps(dict(code=src)))))
                    replies.append(dict(role='tool',tool_call_id=uid,content=value))
                result.append(dict(clean,tool_calls=calls))
                result.extend(replies)
                continue
        result.append(msg)
    return result


def _native_reply(msg, text):
    calls = msg.get('tool_calls')
    if not calls:
        if '<think>' in text and '</think>' not in text:
            return _DecisionError('Unfinished reasoning. No action sent.')
        reply = _tool_reply(text.removesuffix('<|im_end|>').strip())
        if reply.strip()=='TOOL: python' and '<tool_call>' in text:
            return _DecisionError('Malformed tool markup. Use native decide or python. Nothing sent.')
        if reply and not _compute_request(reply) and not any(_FIELD.match(x) for x in reply.splitlines()) and not ctl_unlabelled_block(reply):
            return _DecisionError('No actionable fields. Use decide or a labeled PLAN, ACT or CODE. Nothing sent.')
        return reply
    if any(isinstance(c,dict) and isinstance(c.get('function'),dict)
           and c['function'].get('name')=='decide' for c in calls):
        if len(calls)!=1:
            return _DecisionError('Use decide alone or python alone. No action submitted.')
        try:
            args = calls[0]['function']['arguments']
            return _Decision(json.loads(args) if isinstance(args,str) else args)
        except (KeyError,ValueError,TypeError) as exc:
            return _DecisionError(f'Invalid decide arguments: {str(exc)[:120]}. Nothing sent.')
    if re.search(r'(?im)^ACT:',text):
        return 'TOOL: python'
    codes = []
    for call in calls:
        try:
            fn = call['function']
            args = fn['arguments']
            if isinstance(args,str):
                args = json.loads(args)
            if fn['name']=='python' and set(args)=={'code'} and isinstance(args['code'],str):
                codes.append(args['code'])
                continue
        except (TypeError,ValueError,KeyError,IndexError):
            pass
        codes.append('')
    if len(codes)==1:
        return 'TOOL: python\n'+codes[0]
    out = _Batch('TOOL: python\n'+'\n'.join(codes))
    out.batch = [(src,'Not run.') for src in codes]
    return out


class _Batch(str):
    pass


_OUT_OF_TIME = 'SCREEN: Time budget exhausted; nothing sent.'
_INCOMPLETE = 'SCREEN: Incomplete post-tool reply; no action sent.'
_NO_PLAN = 'SCREEN: Python did not submit a plan.'
_NO_CONTROLLER = 'SCREEN: No controller installed.'
_FINAL_REQUIRED = 'SCREEN: Final answer required. Python was not run; nothing sent.'

def _turn_mode(mode):
    return bool(re.match(r'^\s*\**\s*turns?\b', mode, re.I))


def _stop_code(text):
    return text.strip().lower().strip('*`.。!！').strip() in ('none','no','stop','n/a','-')


class _Install(str):
    """Validated source, not tool stdout. Recheck against current frames at handoff."""


def _run_calls(convo,out):
    if not isinstance(out,_Batch):
        return _compute(convo,out)
    if any(not code.strip() for code,_ in out.batch):
        return 'Invalid or empty Python arguments in batch. No calls executed. Supply a code string for each call.'
    # One snapshot, independent workers. Never submit two plans for one board.
    for j,(src,_) in enumerate(out.batch):
        if j>=4 or (convo.deadline and time.monotonic()>=convo.deadline):
            return 'Batch or time limit reached. Remaining calls not run.'
        result = _compute(convo,'TOOL: python\n'+src)
        out.batch[j] = (src,str(result))
        if isinstance(result,(_GridPlan,_Install)):
            return result
    return result


def _tool_reply(text):
    """Recover one complete Python request from final text only, never from reasoning."""
    if not re.search(r'(?im)^\s*TOOL:\s*python\b|<tool_call>',text):
        return text
    if not _compute_request(text) and re.search(r'(?im)^ACT:\s*\w+',text):
        return text
    if '<tool_call>' in text:
        call = re.fullmatch(r'(?:TOOL:\s*python\s*)?<tool_call>\s*<function=python>\s*'
                            r'<parameter=code>\s*(.*?)\s*</parameter>\s*</function>\s*</tool_call>',text.strip(),re.S)
        if call and '<tool_call>' not in call[1] and '</parameter>' not in call[1]:
            return 'TOOL: python\n'+call[1]
        return 'TOOL: python'
    return text if _compute_request(text) else 'TOOL: python'


class _GridPlan(str):
    """Carry typed actions on the originating future, never parse actions from stdout."""
    policy = pending = memory = None

    screen_policy = False

    @classmethod
    def screen(cls, action, policy, memory, note):
        if isinstance(action,list) and len(action) in (2,4) and all(type(v) is int for v in action):
            action = ('click ' if len(action)==2 else 'drag ')+' '.join(map(str,action))
        if not isinstance(action,str):
            raise ValueError('return one click, drag or key, or None')
        cmd = action.strip()
        if re.fullmatch(r'\w+',cmd) and norm_key(cmd):
            cmd = 'tap '+cmd
        if not re.fullmatch(r'(?:click\s+\d+\s+\d+|drag(?:\s+\d+){4}|tap\s+\S+)',cmd,re.I) or (
                not cmd.lower().startswith('tap') and any(int(n)>999 for n in cmd.split()[1:])):
            raise ValueError('one click X Y, drag X Y X2 Y2 (0..999) or tap KEY expected')
        ops = parse_program('ACT: '+cmd)
        if len(ops)!=1 or ops[0]['op'] not in ('click','drag','tap'):
            raise ValueError('unrecognized command '+cmd[:80])
        obj = str.__new__(cls,'Python proposed '+fmt_program(ops))
        obj.steps, obj.policy, obj.memory = [(ops[0],None)], policy, memory
        obj.screen_policy, obj.note = True, _excerpt(note,180) if note and not note.startswith('No output;') else ''
        return obj

    def __new__(cls, plan, grid, board, note):
        steps = []
        for action, expected in plan:
            if isinstance(action,list) and len(action)==2 and all(type(x) is int for x in action):
                cmd = _map_cells('cell %d %d'%tuple(action),grid)
            elif isinstance(action,list) and len(action)==4 and all(type(x) is int for x in action):
                ends = [_map_cells('cell %d %d'%tuple(pair),grid).split(' ',1)[1]
                        for pair in (action[:2],action[2:])]
                if ends[0]==ends[1]:
                    raise ValueError('drag needs different endpoints')
                cmd = 'drag '+' '.join(ends)
            elif isinstance(action,str) and re.fullmatch(r'\w+',action) and norm_key(action):
                cmd = 'tap '+norm_key(action)
            else:
                raise ValueError('expected (col,row), (col,row,col2,row2) or key name')
            ops = parse_program('ACT: '+cmd)
            if len(ops)!=1 or ops[0]['op'] not in ('click','tap','drag'):
                raise ValueError('unsupported move')
            if expected is not None and not (isinstance(expected,list) and len(expected)==len(board)
                    and all(isinstance(row,list) and len(row)==len(board[0]) and
                            all(type(v) is int for v in row) for row in expected)):
                raise ValueError('each prediction must match board dimensions and contain integer IDs')
            steps.append((ops[0],expected))
        obj = super().__new__(cls,'Python proposed '+fmt_program([op for op,_ in steps])+
                              ('. '+note if note and note!='No output; use print or result.' else ''))
        obj.steps, obj.start = steps,board
        return obj


def _live_snapshot(tracker, el):
    """Capture only the evidence visible at request time, never the evolving live tracker."""
    from types import SimpleNamespace
    player = tracker.me()
    mask = tracker.static_mask()
    tracks = [{k:r[k] for k in ('seen','rgb','x','y','velocity') if k in r}
              for r in tracker.tracks if r['seen']==tracker.t]
    return SimpleNamespace(view=tracker.view, prev=tracker.prev, t=el, shift=tracker.shift,
                           tracks=tracks, static_mask=lambda:mask, me=lambda:player)


def _api_source(obj):
    # The SDK loads agent.py without registering the module. Resolve classes
    # from this function's source file, never through sys.modules[class.__module__].
    import inspect
    if not isinstance(obj, type):
        return inspect.getsource(obj)
    lines, _ = inspect.findsource(_api_source)
    start = next(i for i,line in enumerate(lines) if line.startswith(
        ('class '+obj.__name__+':', 'class '+obj.__name__+'(')))
    return ''.join(inspect.getblock(lines[start:]))


def _draft_api():
    # Send trusted definitions separately from the untrusted controller source.
    if not hasattr(_draft_api,'src'):
        _draft_api.src = ('import random as _random, sys as _sys, re as _re, ast as _ast\n'
            f'CTL_MAX_LINES={CTL_MAX_LINES}; CTL_SRC_MAX={CTL_SRC_MAX}; _CTL_FILE={_CTL_FILE!r}\n'
            f'_BAD_NAMES={_BAD_NAMES!r}; _IMPORT_OK=_re.compile({_IMPORT_OK.pattern!r})\n'
            f'_BAD_NODES=tuple(getattr(_ast,k) for k in {[n.__name__ for n in _BAD_NODES]!r})\n'
            f'_SAFE_BUILTINS={{k:getattr(builtins,k) for k in {list(_SAFE_BUILTINS)!r}}}\n'
            '_SAFE_BUILTINS["print"]=lambda *a,**k:None\n'
            '_MATH_NAMES={k:getattr(math,k) for k in dir(math) if not k.startswith("_")}\n'
            + '\n'.join(_api_source(f) for f in (_make_point,_Budget,_limited,_ctl_lines,ctl_compile)))
    return _draft_api.src


def _sense_payload(tr, box):
    # Use the same implementations in the isolated interpreter, including stable order of equal blobs.
    if not hasattr(_sense_payload,'api'):
        constants = f'CTL_CELL={CTL_CELL}\nCTL_TOL={CTL_TOL}\nCTL_SHIFT_MIN={CTL_SHIFT_MIN}\n'
        _sense_payload.api = constants + '\n'.join(_api_source(fn) for fn in
            (Blob, _blob_order, _blob_stats, ctl_blobs, ctl_motion_mask, _clamp, _near_rgb, lead, CtlState))
    b = tr.me()
    meta = dict(api=_sense_payload.api, packages=str(Path(np.__file__).resolve().parent.parent),
                box=box,t=tr.t,shift=tr.shift,tracks=tr.tracks,
                player=[getattr(b,k) for k in Blob.__slots__] if b is not None else None)
    planes = []
    for key,arr in [('view',tr.view),('prev',tr.prev),('mask',tr.static_mask())]:
        meta[key] = None if arr is None else arr.shape
        if arr is not None:
            planes.append(arr.tobytes())
    return meta,b''.join(planes)


def _new_worker(**opts):
    import subprocess
    # Avoid the Windows venv redirector for this isolated stdlib-only child.
    exe = getattr(sys,'_base_executable',None) if sys.platform=='win32' else None
    return subprocess.Popen([exe or sys.executable,'-I','-S','-c',_COMPUTE_WORKER],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,**opts,
        env=dict({k:os.environ[k] for k in ('SystemRoot','WINDIR') if k in os.environ},
                 OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


# Serialized on the Coach executor. Only preload the interpreter, never reuse a
# process that has received game data or executed model code.
def _check_blank():
    child = BACKGROUND_COACH.blank
    if child is not None and child.poll() is not None:
        _close_blank()


def _prime_repeat(screen=True):
    _check_blank()
    if BACKGROUND_COACH.blank is None:
        # The preloaded process gets a private empty file descriptor, never a game file.
        fd = None
        if screen and sys.platform.startswith('linux') and hasattr(os,'memfd_create'):
            try:
                fd = os.memfd_create('repeat-rgb')
            except OSError:
                pass
        try:
            BACKGROUND_COACH.blank = _new_worker(**({'pass_fds':(fd,)} if fd is not None else {}))
            BACKGROUND_COACH.blank.pixel_fd = fd
        except BaseException:
            if fd is not None: os.close(fd)
            raise


def _pixel_map(fd,size):
    import mmap
    if sys.platform=='win32':
        name = 'gga-'+os.urandom(16).hex()
        return mmap.mmap(-1,size,tagname=name),name
    if fd is not None:
        os.ftruncate(fd,size)
        return mmap.mmap(fd,size),fd
    return None,None


def _repeat_job(state, *args, **kwargs):
    # Only repeat snapshots own a disposable interpreter. Never target the shared blank.
    future = BACKGROUND_COACH.pool.submit(_compute, state, *args, **kwargs)
    future.repeat_state = state
    return future


def _discard_preview(preview):
    def discard_inner(f):
        if not f.cancelled() and not f.exception() and f.result():
            _discard_job(f.result()[2])
    if preview is not None and not preview.cancel():
        preview.add_done_callback(discard_inner)


def _discard_job(future):
    if future is None or future.cancel() or future.done():
        return
    state = getattr(future, 'repeat_state', None)
    if state is not None:
        state.discarded = True
        child = getattr(state, 'repeat_child', None)
        if child is not None and child.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                child.kill()


def _run_worker(data, wall, repeat, pixels=b'', extra=b'', state=None):
    import subprocess
    proc = None
    if repeat:
        _check_blank()
        proc, BACKGROUND_COACH.blank = BACKGROUND_COACH.blank, None
    with (proc or _new_worker()) as child:
        fd = getattr(child,'pixel_fd',None)
        mapping = None
        try:
            if state is not None:
                state.repeat_child = child
                if getattr(state,'discarded',False):
                    raise InterruptedError('obsolete repeat')
            if repeat and pixels and (data.get('manual') or sys.platform=='win32'):
                size = len(pixels)+len(extra)
                try:
                    mapping,handle = _pixel_map(fd,size)
                except OSError:
                    pass  # Shared memory unavailable: keep the original pipe transport.
                if mapping is not None:
                    mapping.write(pixels)
                    mapping.write(extra)
                    data['pixel_map'] = (handle,size)
                    pixels = extra = b''
            if isinstance(data,dict):
                data = json.dumps(data).encode()+b'\n'+pixels+extra
            stdout,stderr = child.communicate(data,timeout=wall)
        except BaseException as exc:
            child.kill()
            _,errors = child.communicate()
            if isinstance(exc,subprocess.TimeoutExpired):
                exc.stderr = errors or exc.stderr
            raise
        finally:
            if state is not None:
                state.repeat_child = None
            if mapping is not None: mapping.close()
            if fd is not None: os.close(fd)
        if repeat and child.returncode:
            stderr = b'\n'.join(x for x in stderr.splitlines() if not x.startswith(b'repeat:'))
        return subprocess.CompletedProcess(child.args,child.returncode,stdout,stderr)


def _compute(convo, out, settled=None, memory=None, current=None, last=None):
    import subprocess
    code = out[_compute_request(out).end():].strip()
    preview = getattr(convo,'preview',None)
    if not code:
        return 'No executable code received. Call python once with a nonempty code argument. No other fields.'
    if code.startswith(chr(96)*3):
        match = re.fullmatch(r'\x60{3}(?:python|py)?\s*\n(.*?)\n\x60{3}',code,re.S|re.I)
        if not match:
            return 'Incomplete Python fence. Nothing executed.'
        code = match[1]
    if len(code)>(49152 if convo.deep else 12000):
        return 'Snippet too large.'
    now,prev,box,grid = convo.snapshot
    def raw(buf):
        im = Image.open(io.BytesIO(buf)).convert('RGB')
        return im.crop(box) if box else im
    frame = raw(now) if current is None else current
    live = settled is None and getattr(convo,'guide',None)=='live'
    tr = getattr(convo,'senses',None) if live else None
    if live and tr is None:
        tracker = CtlTracker()
        tracker.update(ctl_view(frame),getattr(convo,'observed_t',0.))
        tr = _live_snapshot(tracker,tracker.t)
    if settled is None and last is None and re.search(r'(?m)^(?:install|preview)\s*\(',code):
        convo.preview = None
        if getattr(convo,'guide',None)!='live':
            return ('install is only available in live mode. Use decide(mode="live", plan=...) to switch first, '
                    'then preview or install on the next live frame. For a single turns action use decide(mode="turns", act=...).')
        try:
            body = _ast.parse(code).body
        except SyntaxError as exc:
            return f'Install rejected: line {exc.lineno}: {exc.msg}'
        if len(body)==1 and isinstance(body[0],_ast.Expr) and _ast.unparse(body[0].value)=='install(control)':
            if not preview or preview[0] is not convo.snapshot:
                return 'No current preview. Submit def control(s) then install(control).'
            # This exact source already passed on this observation. Handoff checks current frames.
            return _Install(preview[1])
        if (len(body)!=2 or not isinstance(body[0],_ast.FunctionDef) or body[0].decorator_list
                or body[0].name!='control' or not isinstance(body[1],_ast.Expr)
                or _ast.unparse(body[1].value) not in ('install(control)','preview(control)')):
            return 'Install rejected: submit only def control(s) then install(control) in a separate Python call.'
        src = _ast.get_source_segment(code,body[0])
        # Run the actual controller with fresh state in a disposable sensing worker.
        deadline = getattr(convo,'deadline',None)
        wall = min(5.,deadline-time.monotonic()) if deadline is not None else 5.
        if wall<=0:
            return 'Controller deadline reached. Nothing installed.'
        try:
            meta,extra = _sense_payload(tr,box or (0,0,*frame.size))
            data = dict(size=frame.size,senses=meta,cpu=1,objects={},moves=[],history=[],shape=[],board=None,
                        draft=src,compiler=_draft_api())
            run = _run_worker(data,wall,False,frame.tobytes(),extra)
            if run.returncode:
                return f'Controller dry run stopped (worker exit {run.returncode}). Nothing installed.'
            out,error,hits = json.loads(run.stdout)
            if out is not None and not isinstance(out,(dict,str)):
                return 'Install rejected: expected a command string or dictionary.'
            line = (_controller_line(out) or '').strip().splitlines()
            line = line[0].strip() if line else ''
            if not error and line and not line.upper().startswith('DONE') and not parse_program(line):
                error = 'unreadable command '+line[:60]
        except subprocess.TimeoutExpired:
            return 'Controller dry run timed out. Nothing installed.'
        except (OSError,ValueError,TypeError,AttributeError) as exc:
            error = type(exc).__name__+': '+str(exc)[:140]
        if error:
            return 'Install rejected: '+error+'\n'+CTL_SCOPE
        if body[1].value.func.id=='preview':
            convo.preview = (convo.snapshot,src)
            prior = ' No previous frame.' if tr.prev is None else ''
            return '\n'.join([f'Dry run only. Would return {line[:120]!r}. No input sent.'+prior,*hits])
        return _Install(src)
    manual = getattr(convo,'guide',None)=='manual'
    board = settled
    if not convo.board_actions:
        board = grid = None
    elif board is None:
        convo.reader.ingest(raw,box,grid)
        board = convo.reader.read(frame,grid) if grid else None
    # A plan may use spare Coach time. Per-move repeat jobs have a separate clock.
    initial = settled is None and last is None
    planning = initial and (getattr(convo,'repeat_allowed',False) or manual)
    deadline = getattr(convo,'deadline',None) if initial else None
    sensing = live and re.search(r'\bs\b',code+'\n'+'\n'.join(convo.helpers.values()))
    wall = 17.5 if planning else 5. if sensing else 1.5
    if deadline is not None:
        wall = min(wall,deadline-time.monotonic()-.5)
        if wall < .15:
            return 'Coach deadline reached before computation. Nothing sent.'
    cpu = min(16,max(1,int(wall-.5))) if planning else 1
    # Include all retained definitions, including imported aliases and indirect helpers.
    refs = None if initial else code+'\n'+'\n'.join(convo.helpers.values())
    def needs(name):
        return refs is None or name in refs
    prior = raw(prev) if prev and (needs('before_rgb') or needs('diff_regions')) else None
    data = dict(cpu=cpu, manual=manual, last=last, memory=memory, size=frame.size, code=code, helpers=convo.helpers, grid=grid or [[],[]],
                objects=convo.reader.describe(board) if board and needs('objects') else {},
                board=board,history=list(convo.reader.history) if board else [],
                moves=list(convo.reader.moves) if board else [],
                boundaries=list(convo.reader.boundaries) if board else [],
                shape=[len(a)-1 for a in grid] if grid else [0,0],
                diff=change_report(prior,frame) if prior is not None and needs('diff_regions') else 'No prior frame.')
    if initial:
        data['scratch'] = convo.scratch
    try:
        extra = prior.tobytes() if manual and last and needs('before_rgb') else b''
        if sensing:
            data['senses'],extra = _sense_payload(tr,box or (0,0,*frame.size))
        pixels = frame.tobytes() if needs('rgb') else b''
        run = _run_worker(data,wall,not initial,pixels,extra,None if initial else convo)
        if run.returncode:
            cause = 'worker exit '+str(run.returncode)
            if sys.platform.startswith('linux') and run.returncode == -signal.SIGXCPU:
                where,_,tail = run.stderr.decode(errors='replace').strip().partition('\n')
                cause = f'CPU time limit ({cpu}s) {where[:100]}. Reduce expansion or submit a verified prefix'
                if tail: cause += '\nLast output: '+tail[-400:]
            return 'Compute stopped: '+cause+'. No action sent; prior helpers unchanged.'
        if deadline is not None and time.monotonic()>=deadline:
            return 'Coach deadline reached after computation. Nothing sent.'
        answer, library, plan, policy, *state = json.loads(run.stdout)
    except subprocess.TimeoutExpired as exc:
        phase = ''
        if not initial:
            log = (exc.stderr or b'').splitlines()
            phase = (' after choose returned' if b'repeat:result' in log else
                     ' during choose' if b'repeat:choose' in log else
                     ' preparing policy' if b'repeat:prepare' in log else ' before policy setup')
        return f'Compute stopped: wall time limit ({wall:.2f}s){phase}. No action sent; prior helpers unchanged.'
    except (OSError,ValueError,TypeError,AttributeError,StopIteration) as exc:
        return f'Compute worker failure ({type(exc).__name__}: {str(exc)[:160]}). No input sent; prior helpers unchanged.'
    if (plan or policy) and not (convo.board_actions or (manual and policy)):
        return 'No action sent. Use play on a settled board, repeat in turns, or decide for one move.'
    if initial and state:
        convo.scratch = state.pop()
    if library is not None:
        convo.helpers = library
    if policy and not plan:
        return 'Policy stopped, no action. '+_excerpt(answer,500)
    if plan:
        try:
            if manual:
                return _GridPlan.screen(plan[0][0],policy,state[0],answer)
            # A ranked key list is a single choice, never a queued macro.
            ranked = policy and len(plan)==1 and plan[0][1] is None and isinstance(plan[0][0],list) and any(isinstance(k,str) for k in plan[0][0])
            if ranked:
                keys = plan[0][0]
                if not 1<=len(keys)<=8 or not all(isinstance(k,str) for k in keys):
                    raise ValueError('rank 1..8 key names')
                options = [_GridPlan([(key,None)],grid,board,'').steps[0] for key in keys]
                plan = [(keys[0],None)]
            proposal = _GridPlan(plan,grid,board,_excerpt(answer,300))
            proposal.options = options[1:] if ranked else None
            proposal.policy = policy
            proposal.memory = state[0] if state else None
            return proposal
        except ValueError as exc:
            return f'Not submitted: {exc}'
    if not live and re.search(r"(?m)^NameError at line \d+: name 's' is not defined", answer):
        answer += '\nPython analysis has no s. Use rgb(x,y) and mem.'
    return answer + '\nRetained: ' + _signatures(convo.helpers)


def _signatures(helpers):
    def signature(name,src):
        fn = next((n for n in _ast.parse(src).body if isinstance(n,_ast.FunctionDef)),None)
        if not fn: return name
        args = [a.arg for a in fn.args.posonlyargs+fn.args.args]
        if fn.args.vararg: args.append('*'+fn.args.vararg.arg)
        elif fn.args.kwonlyargs: args.append('*')
        args.extend(a.arg for a in fn.args.kwonlyargs)
        if fn.args.kwarg: args.append('**'+fn.args.kwarg.arg)
        return name+'('+', '.join(args)+')'
    return ', '.join(signature(k,v) for k,v in helpers.items())



class CoachConvo:
    """One game's coach conversation: user turns and the coach's replies with their reasoning, appended and
    never rewritten between trims, so SGLang reuses the cached prefix."""

    def __init__(self):
        self.messages, self.turns, self.trims, self.tokens = [], 0, 0, 0
        self.pair_tokens = []
        self.inline_reasoning = False
        self.guide = None
        self.programming = False
        self.repeat_allowed = False
        self.helpers, self.snapshot, self.senses, self.preview = {}, None, None, None
        self.scratch, self.stalled_tools = '{}', 0
        self.actor_intervals = ()
        self.reader = BoardReader()
        self.tool_error = ''
        self.probe_board = None
        self.coding = False
        self.remaining = None
        self.last_move = False
        self.deep = False
        self.deadline = None
        self.lifetime = COACH_STALE_S
        self.rate = None

    @property
    def board_actions(self):
        return self.guide == 'board' and self.repeat_allowed

    def is_followup(self, i):
        content = self.messages[i]['content']
        return isinstance(content, str) and content.startswith('Python observation')

    def assistant(self, out, thought):
        if out.strip()=='TOOL: python':
            return {'role':'assistant','content':'Invalid Python request. No code executed.'}
        a = {'role': 'assistant', 'content': str(out)}
        if isinstance(out,_Decision):
            a['_decision'] = out.args
        if isinstance(out,_Decision) or _compute_request(out):
            a['_serial'] = self.turns
        if isinstance(out,_Batch):
            a['_batch'] = out.batch
        if thought and CONVO_THINK_IN_CONTENT:
            a['content'] = '<think>\n' + thought + '\n</think>\n\n' + out
        elif thought:
            a['reasoning_content'] = thought
        return a

    def add(self, user, out, thought, size, observation=None):
        reply = self.assistant(out, thought)
        if observation is not None and not isinstance(out,_Batch):
            src = out[_compute_request(out).end():].strip()
            if src:
                reply['_batch'] = [(src,observation)]
        self.messages += [user, reply]
        self.turns += 1
        # After a trim the first usage includes the reinserted brief, journal and system.
        growth = size - self.tokens - (sum(self.pair_tokens) if not self.tokens else 0)
        self.pair_tokens.append(growth if growth > 0 else 8192)
        self.tokens = size or sum(self.pair_tokens)


class FlashNextBackend:
    """Qwen3.8-Flash-Next (125B MoE, 6B active) behind SGLang's OpenAI-compatible API; thinking off, greedy."""
    name = 'flashnext'
    # 6B active params + MTP drafting -> far faster replies than a dense 31B: more decisions, more planning
    timing = dict(ACT_SECONDS=0.25, PLAN_SECONDS=2.5, PLAN_EVERY_S=15.0, PLAN_MIN_GAP_S=6.0,
                  ACT_MAX_TOKENS=56, PLAN_MAX_TOKENS=1000)

    def __init__(self, url, model):
        self.url, self.model = url.rstrip('/'), model

    @staticmethod
    def _data_url(im):
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=90)
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()

    def generate(self, system, images, text, prefill, max_new, mode, budget=None, convo=None):
        if mode == 'plan' and convo is not None:
            return self._converse(convo, system, images, text, prefill, max_new)
        content = [{'type': 'image_url', 'image_url': {'url': self._data_url(im)}} for im in images]
        content.append({'type': 'text', 'text': text})
        body = {
            'model': self.model,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}],
            'temperature': 0.0, 'top_p': 1.0, 'top_k': 1, 'max_tokens': int(max_new),
            'chat_template_kwargs': {'enable_thinking': False},
            'skip_special_tokens': True,
        }
        if mode == 'line':
            body['stop'] = ['\n']
        if mode == 'plan' and COACH_THINK > 0:
            return self._think_plan(body, prefill, max_new)
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=15 if mode == 'line' else 60) as r:   # a hung actor call must not freeze a game for a minute
            msg = json.loads(r.read())['choices'][0]['message']
        out = (msg.get('content') or msg.get('reasoning_content') or '').strip()
        out = re.sub(r'(?s)<think>.*?</think>', '', out).strip()
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        return out

    def _post(self, body, timeout):
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())['choices'][0]

    def _think_plan(self, body, prefill, max_new):
        t0 = time.time()
        tb = dict(body, temperature=0.6, top_p=0.95, top_k=20, max_tokens=COACH_THINK + int(max_new),
                  chat_template_kwargs={'enable_thinking': True})
        ch = self._post(tb, 150)
        msg = ch.get('message') or {}
        out = re.sub(r'(?s)<think>.*?</think>', '', (msg.get('content') or '')).strip()
        thought = (msg.get('reasoning_content') or '').strip()
        COACH_STATS['calls'] += 1
        COACH_STATS['think_chars'] += len(thought)
        if not out or ch.get('finish_reason') == 'length':
            COACH_STATS['fallbacks'] += 1
            fb = json.loads(json.dumps(body))
            last = fb['messages'][1]['content'][-1]
            last['text'] = (last['text'] + '\n\nYOUR ANALYSIS SO FAR (unfinished):\n' + thought[-3000:]
                            + '\n\nNow reply in exactly the required format.')
            out = ((self._post(fb, 60).get('message') or {}).get('content') or '').strip()
        COACH_STATS['seconds'] += time.time() - t0
        return out

    def _post_full(self, body, timeout):
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return d['choices'][0], d.get('usage') or {}

    def _converse(self, convo, system, images, text, prefill, max_new):
        """A coach call inside the game's conversation (STATEFUL); the turn and reply are appended to it."""
        t0 = time.time()
        parts = []
        for im in images:
            if im.info.get('event_label'):
                parts.append({'type': 'text', 'text': im.info['event_label']})
            parts.append({'type': 'image_url', 'image_url': {'url': self._data_url(im)}})
        user = {'role': 'user', 'content': parts + [{'type': 'text', 'text': text}]}
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': system}] + convo.messages + [user],
                'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'max_tokens': 2800, 'separate_reasoning': False,
                'skip_special_tokens': True,
                'chat_template_kwargs': {'enable_thinking': True, 'preserve_thinking': True}}
        # Only settled grid turns can spend a long call without the Actor moving.
        deadline = convo.deadline or time.monotonic()+COACH_STALE_S
        def allowance(cap):
            seconds = deadline - time.monotonic()
            if seconds <= 1:
                return 0
            rate = convo.rate or (105 if convo.deep else 65)
            return min(cap, int(seconds * rate * .8))
        old_pairs = len(convo.messages)//2
        overflow = False
        def post(request, timeout):
            nonlocal overflow
            left = deadline-time.monotonic()
            if left <= 1:
                raise TimeoutError('No time for another Coach call')
            def send(q, limit, inline=False):
                if convo.snapshot:
                    q = dict(q,tools=[_PY_TOOL,_DECIDE_TOOL],messages=_tool_messages(q['messages']),skip_special_tokens=False)
                if inline or convo.inline_reasoning:
                    messages = [m.copy() for m in q['messages']]
                    for m in messages:
                        r = m.pop('reasoning_content', None)
                        if r:
                            m['content'] = '<think>\n'+r+'\n</think>\n\n'+(m.get('content') or '')
                    q = dict(q, messages=messages)
                choice, usage = self._post_full(q, min(timeout,limit))
                # Count each completed HTTP response exactly once, including repairs.
                COACH_STATS['http_responses'] = COACH_STATS.get('http_responses',0)+1
                COACH_STATS['prompt_tokens'] += int(usage.get('prompt_tokens') or 0)
                COACH_STATS['cached_tokens'] += int((usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
                return choice, usage
            try:
                return send(request, left)
            except urllib.error.HTTPError as exc:
                if exc.code not in (400, 422):
                    raise
                detail = exc.read(4096).lower()
                if exc.code != 400 or not re.search(rb'context (?:length|window)|maximum number of tokens|input length.*exceed',detail):
                    # A field-specific schema rejection, never merely a 4xx echoing the payload.
                    if (convo.inline_reasoning or deadline-time.monotonic() <= 1
                            or not any('reasoning_content' in m for m in request['messages'])
                            or not re.search(rb"""reasoning_content["'\] :,.]*(?:is )?(?:not (?:allowed|permitted|supported)|unsupported|unknown|extra)|(?:unsupported|unexpected|unrecognized|unknown|extra) (?:field|argument|parameter|keyword argument|input)[: "'=]+reasoning_content|extra_forbidden.{0,100}"loc"[^\]]*"reasoning_content"\s*\]""", detail)):
                        raise
                    reply = send(request, deadline-time.monotonic(), inline=True)
                    convo.inline_reasoning = True
                    COACH_STATS['think_in_content'] = 1
                    return reply
                # Evict only prior exchanges. Never re-run Python or orphan an observation.
                if overflow or not old_pairs or deadline-time.monotonic() <= 1:
                    overflow = True
                    raise
                cut = 2*((old_pairs+1)//2)
                while cut < 2*old_pairs and convo.is_followup(cut):
                    cut += 2
                msgs = request['messages']
                compact = msgs[:1] + msgs[1+cut:]
                first = compact[1]
                parts = first['content']
                head = getattr(convo,'recovery_head','')
                first = dict(first,content=([dict(type='text',text=head)]+parts if isinstance(parts,list) else head+parts))
                compact[1] = first
                overflow = True
                reply = send(dict(request,messages=compact), deadline-time.monotonic())
                request['messages'] = compact
                if body is not request:
                    body['messages'] = compact[:len(body['messages'])-cut]
                del convo.messages[:cut]
                del convo.pair_tokens[:cut//2]
                if convo.messages:
                    convo.messages[0] = first
                else:
                    user['content'] = first['content']
                convo.tokens = 0
                convo.trims += 1
                COACH_STATS['trims'] += 1
                return reply
        if convo.last_move:
            user['content'][-1]['text'] += '\nLast chance. Submit one short decide(mode="turns", act=...) now.'
            body['chat_template_kwargs']['enable_thinking'] = False
            body['max_tokens'] = allowance(128)
        elif convo.deep:
            budget = allowance(SEARCH_TOKENS+2200)
            body['max_tokens'] = budget - min(2200, budget//4)
        else:
            body['max_tokens'] = allowance(3600 if convo.repeat_allowed else 2800)
        if body['max_tokens'] < (48 if convo.last_move else 128):
            return _OUT_OF_TIME
        try:
            ch, usage = post(body, SEARCH_LIFETIME if convo.deep else 150)
        except Exception:
            COACH_STATS['errors'] += 1
            raise
        generated = int(usage.get('completion_tokens') or 0)
        elapsed = time.time()-t0
        if convo.coding and generated>=512 and elapsed>=1:
            rate = generated/elapsed
            convo.rate = rate if convo.rate is None else (convo.rate+rate)/2
        def decode(request, ch, usage, reserve=None):
            msg = ch.get('message') or {}
            raw = msg.get('content') or ''
            split = msg.get('reasoning_content') or ''
            if ch.get('finish_reason')=='length' and '</think>' not in raw:
                if split:
                    raw = '<think>'+split+('</think>'+raw if raw.strip() else '')
                elif raw.lstrip().startswith(('TOOL:', 'SCREEN:')):
                    raw = '<think></think>'+raw
            thought, marker, out = raw.partition('</think>')
            if marker:
                thought = thought.removeprefix('<think>').strip()
                out = out.strip()
            else:
                thought, out = (msg.get('reasoning_content') or '').strip(), raw.strip()
            size = int(usage.get('prompt_tokens') or 0) + int(usage.get('completion_tokens') or 0)
            if reserve is None:
                reserve = 2200 if convo.coding and (not marker or _compute_request(out)) else int(max_new)
            resume_cap = allowance(min(reserve, CONVO_WINDOW - size - 64))
            if ch.get('finish_reason') == 'length' and msg.get('tool_calls'):
                # Native arguments are outside content. Never execute a partial call or batch.
                if resume_cap>=128:
                    funcs = [x['function'] for x in msg['tool_calls'] if isinstance(x,dict) and isinstance(x.get('function'),dict)]
                    decision = any(f.get('name')=='decide' for f in funcs)
                    draft = _native_reply(msg,'')
                    if decision or not draft.removeprefix('TOOL: python').strip():
                        draft = str(funcs[0].get('arguments','')) if funcs else ''
                    draft = draft[:1800] + ('\n...\n'+draft[-600:] if len(draft)>2400 else draft[1800:])
                    repair = dict(request, max_tokens=resume_cap,
                                  chat_template_kwargs={**request['chat_template_kwargs'],'enable_thinking':False},
                                  messages=request['messages']+[
                                      dict(role='assistant',content='My tool call was truncated. Nothing executed.'),
                                      dict(role='user',content=('Return ONE complete decide call. Truncated decision:\n' if decision else
                                          'Return ONE shorter complete self-contained python call now. Do not continue mid-code.\nTruncated Python draft:\n')+draft)])
                    try:
                        ch2,u2 = post(repair,60)
                    except (OSError,TimeoutError):
                        COACH_STATS['errors'] += 1
                    else:
                        COACH_STATS['budget_resumes'] = COACH_STATS.get('budget_resumes',0)+1
                        text = (ch2.get('message') or {}).get('content') or ''
                        return thought,text.rpartition('</think>')[-1].strip(),ch2,u2,int(u2.get('prompt_tokens') or 0)+int(u2.get('completion_tokens') or 0)
            elif ch.get('finish_reason') == 'length' and raw and resume_cap>=128:
                if not marker:
                    thought = raw.removeprefix('<think>').strip()
                # Close reasoning only. Preserve partial code/fields byte for byte.
                suffix = '' if marker else '\n</think>\n\n'
                resume = dict(request, continue_final_message=True, max_tokens=resume_cap,
                              messages=request['messages'] + [{'role': 'assistant', 'content': raw + suffix}])
                try:
                    ch2, usage2 = post(resume, 60)
                except (OSError, TimeoutError):
                    COACH_STATS['errors'] += 1
                    if not marker:
                        out = ''
                else:
                    COACH_STATS['budget_resumes'] = COACH_STATS.get('budget_resumes', 0) + 1
                    thought = (thought if marker else raw.removeprefix('<think>')).strip()
                    prefix = raw.partition('</think>')[2] if marker else ''
                    tail = (ch2.get('message') or {}).get('content') or ''
                    out = (prefix + tail.removeprefix('</think>')).strip()
                    ch, usage = ch2, usage2
                    size = int(usage.get('prompt_tokens') or 0) + int(usage.get('completion_tokens') or 0)
            return thought, out, ch, usage, size

        COACH_STATS['calls'] += 1
        thought, out, ch, usage, size = decode(body, ch, usage, 0 if convo.last_move else None)
        COACH_STATS['think_chars'] += len(thought)
        if convo.snapshot:
            out = _native_reply(ch.get('message') or {},out)
        if convo.last_move and (not out or ch.get('finish_reason')=='length' or _compute_request(out)):
            return _OUT_OF_TIME
        # Keep both tools on the wire. A complete recovery call follows the normal execution path.
        if (not out or ch.get('finish_reason')=='length') and allowance(int(max_new))<128:
            convo.add(user,_OUT_OF_TIME,thought,size)
            return _OUT_OF_TIME
        if not out or (ch.get('finish_reason') == 'length' and not _compute_request(out)):
            COACH_STATS['fallbacks'] += 1
            fb = json.loads(json.dumps(body))
            fb.update(temperature=0.0, top_p=1.0, top_k=1, max_tokens=max(128,allowance(int(max_new))),
                      chat_template_kwargs={'enable_thinking': False, 'preserve_thinking': True})
            final_fields = 'MODE and ACT' if convo.guide in ('manual','board') else 'PLAN, MODE and CODE'
            last = fb['messages'][-1]['content'][-1]
            last['text'] = (last['text'] + '\n\nYOUR ANALYSIS SO FAR (unfinished):\n' + thought[-3000:]
                            + '\n\nSubmit one complete action now via decide, python or text with '+final_fields+'.')
            ch2, usage2 = post(fb, 60)
            out = ((ch2.get('message') or {}).get('content') or '').rpartition('</think>')[2].strip()
            out = _native_reply(ch2.get('message') or {},out)
            ch = ch2
            if not out or ch2.get('finish_reason')=='length':
                out = _FINAL_REQUIRED
            size = max(size, int(usage2.get('prompt_tokens') or 0) + int(usage2.get('completion_tokens') or 0))
        if convo.snapshot and _compute_request(out):
            before = (convo.scratch, convo.helpers.copy())
            stalls, convo.stalled_tools = convo.stalled_tools, 0
            planning = convo.repeat_allowed or convo.guide=='manual'
            if planning:
                convo.programming = True
            answer = ('Python truncated. No computation ran; shorten it next turn.'
                      if ch.get('finish_reason') == 'length' else _run_calls(convo, out))
            if isinstance(answer,(_GridPlan,_Install)):
                convo.add(user,out,thought,size)
                COACH_STATS['seconds'] += time.time()-t0
                COACH_STATS['computes'] = COACH_STATS.get('computes',0)+1
                return answer
            # One snapshot and deadline. Live can check a draft, then submit or correct it.
            delivered = None
            repeat_issue = ''
            for attempt in range(3):
                target = (7200, 5700, 4600)[attempt] if convo.deep else 4000 if planning else 3400
                room = CONVO_WINDOW - size - len(answer.encode()) - 512
                total = allowance(min(target, max(0, room)))
                repair_reserve = min(2200 if convo.deep else 1000, total//2)
                follow_cap = total - repair_reserve
                retry = planning and follow_cap >= 384
                final_fields = 'MODE and ACT' if convo.guide in ('manual','board') else 'PLAN, MODE and CODE'
                instruction = ('Think briefly about the first discrepancy. Correct the rule, recheck and submit '
                               'a python tool call ending with play(...) or repeat(fn) when offered, or call decide. '
                               'Submit as soon as verified. Use play([a]) for an uncertain probe. Reuse valid functions. Nothing sent.' if retry else
                               f'Call decide or give final text with {final_fields}. No more python. '
                               'Check predictions against the next observed result; use only verified steps.')
                if not planning and convo.guide=='live' and follow_cap>=128:
                    retry = True
                    instruction = ('For this snapshot submit def control(s) then install(control), or call decide. '
                                   + ('You may preview(control) first.' if attempt<2 else 'Final submission now.'))
                    if convo.preview:
                        instruction = ('If the dry run fits NOW, call install(control) alone. Otherwise submit a corrected '
                                       'def control(s) then install(control), or call decide.')
                    if CTL_SCOPE not in answer:
                        instruction += ' '+CTL_SCOPE
                elif retry and not convo.repeat_allowed:
                    instruction = ('No grid. Use repeat(choose) for visual feedback or call decide with mode and act '
                                   'using screen coordinates or keys. Nothing sent.')
                stalled = retry and convo.repeat_allowed and stalls>=2 and before==(convo.scratch,convo.helpers)
                if retry and re.search(r'\brepeat\s*\(',out):
                    repeat_issue = 'repeat returned no action: '+_excerpt(answer,450)
                observation = 'Python observation (no actions sent): ' + answer
                if not planning and convo.actor_intervals:
                    observation += _actor_evidence(convo.actor_intervals)
                follow = {'role': 'user', 'content': observation + '\n'+instruction}
                if stalled:
                    follow['content'] += ' Two rounds without progress. Try a safe playable move and check the result.'
                request = dict(body, messages=body['messages'] + [convo.assistant(out, thought), follow],
                    max_tokens=follow_cap,
                    chat_template_kwargs={'enable_thinking':True, 'preserve_thinking':True})
                try:
                    if not retry:
                        request.update(temperature=0.0, top_k=1, top_p=1.0)
                    ch2, u = post(request, 90 if convo.deep else 60) if follow_cap>=128 else ({},{})
                except (OSError, TimeoutError):
                    COACH_STATS['errors'] += 1
                    ch2, u = {}, {}
                reasoning, final, ch2, u, final_size = decode(request, ch2, u, reserve=repair_reserve)
                COACH_STATS['think_chars'] += len(reasoning)
                final = _native_reply(ch2.get('message') or {},final)
                # Correct a rejected decision against the same observation without rerunning Python.
                if (isinstance(final,_DecisionError) and retry and attempt<2
                        and allowance(768)>=768 and final_size+6000<CONVO_WINDOW):
                    answer += '\n'+str(final)+' Correct the submission.'
                    continue
                incomplete = (isinstance(final,_DecisionError) or ch2.get('finish_reason')=='length'
                              or not final or (_compute_request(final) and not retry))
                convo.add(user, out, thought, size, observation if incomplete else None)
                if incomplete:
                    if isinstance(final,_DecisionError):
                        convo.tool_error = str(final)
                        break
                    why = 'Unexpected Python call' if _compute_request(final) else 'Incomplete tool follow-up'
                    convo.tool_error = why+'. No action ran. Last Python result: '+_excerpt(answer,900)
                    final = _INCOMPLETE
                    break
                if not _compute_request(final):
                    convo.add(follow, final, reasoning, final_size)
                    break
                # Share a literal path only for an immediate correction on this same snapshot.
                if not isinstance(final,_Batch) and re.search(r'\bplay\(\s*path\b',final) and not re.search(r'(?m)^path\s*=',final):
                    path = re.search(r'(?m)^path[ \t]*=[ \t]*(\[[^\n]+\])[ \t]*$',out)
                    if path:
                        try:
                            literal = _ast.literal_eval(path[1])
                        except (SyntaxError,ValueError,RecursionError):
                            literal = None
                        if isinstance(literal,list) and 0<len(literal)<=64:
                            final = 'TOOL: python\npath='+repr(literal)+'\n'+final[_compute_request(final).end():].strip()
                delivered = _run_calls(convo,final)
                if isinstance(delivered,(_GridPlan,_Install)):
                    convo.add(follow, final, reasoning, final_size)
                    break
                draft = convo.preview or re.search(r'(?m)^(?:install|preview)\s*\(',final)
                if not (planning or draft) or attempt==2 or allowance(768)<768 or final==out or final_size+6000>=CONVO_WINDOW:
                    convo.add(follow, final, reasoning, final_size,
                              'Python observation (no actions sent): '+delivered)
                    if re.search(r'\brepeat\s*\(',final):
                        repeat_issue = 'repeat returned no action: '+_excerpt(delivered,450)
                    elif repeat_issue:
                        repeat_issue += '\nLatest Python result: '+_excerpt(delivered,900)
                    if not planning and convo.preview:
                        delivered = 'Preview expired. Next NOW submit full def control(s) then install(control). '+delivered
                    failure = 'Python returned no plan: ' if planning else 'Controller not installed: '
                    convo.tool_error = (repeat_issue or failure+_excerpt(delivered,700))+' Nothing sent.'
                    delivered = _NO_PLAN if planning else _NO_CONTROLLER
                    break
                body = dict(body,messages=request['messages'])
                user,out,thought,size,answer = follow,final,reasoning,final_size,delivered
                delivered = None
            COACH_STATS['seconds'] += time.time()-t0
            COACH_STATS['computes'] = COACH_STATS.get('computes',0)+1
            if planning and convo.tool_error and not isinstance(delivered,_GridPlan) and before==(convo.scratch,convo.helpers):
                convo.stalled_tools = stalls+1
            return delivered or final
        COACH_STATS['seconds'] += time.time() - t0
        if isinstance(out,_DecisionError) or out==_FINAL_REQUIRED:
            return out
        convo.add(user, out, thought, size)
        # Accept literal grid actions in ACT without evaluating Python from a text field.
        if convo.board_actions and any(_turn_mode(v) for v in re.findall(r'(?im)^MODE:(.*)$', out)):
            act = re.findall(r'(?im)^ACT:[ \t]*(.*)$', out)
            if len(act)==1 and re.match(r'(play|repeat)\s*\(', act[0]):
                try:
                    call = _ast.parse(act[0].strip(), mode='eval').body
                    if not (isinstance(call,_ast.Call) and isinstance(call.func,_ast.Name)
                            and call.func.id=='play' and len(call.args)==1 and not call.keywords):
                        raise ValueError
                    moves = _ast.literal_eval(call.args[0])
                    if not isinstance(moves,(tuple,list)) or not 1<=len(moves)<=64 or not convo.probe_board:
                        raise ValueError('Expected 1..64 moves and a visible board.')
                    first = list(moves[0]) if isinstance(moves[0],tuple) else moves[0]
                    note = 'No predictions. Unsent tail: '+repr(moves[1:])[:200] if len(moves)>1 else ''
                    return _GridPlan([(first,None)],convo.snapshot[3],convo.probe_board,note)
                except (ValueError,SyntaxError,RecursionError) as exc:
                    result = str(exc) or 'Use the python tool with a defined function for code.'
                convo.tool_error = 'ACT not sent. '+result[:300]
                return _NO_PLAN
        return out

    def warmup(self):
        # Exercise the two concurrent request shapes before the first playable frame.
        actor = Image.new('RGB', (1024,640), (40,44,52))
        coach = Image.new('RGB', (1024,576), (40,44,52))
        prompt = [{'type':'image_url','image_url':{'url':self._data_url(coach)}},
                  {'type':'text','text':'Warmup. Say OK.'}]
        body = dict(model=self.model,tools=[_PY_TOOL,_DECIDE_TOOL],max_tokens=4,
                    messages=[dict(role='system',content=SYSTEM_PLAN),dict(role='user',content=prompt)],
                    chat_template_kwargs={'enable_thinking':True},skip_special_tokens=False)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self._post,body,60)
            self.generate('Reply with one word.', [actor], 'Say ok.', '', 4, 'line')
            pending.result()


class BackendManager:
    """Waits for the SGLang server; relaunches it (once per crash, up to 2 times) if it dies mid-run."""

    def __init__(self):
        self.flash = FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME)
        self.backend, self.state, self.errors, self.relaunches = None, 'starting', 0, 0
        self._last_poll = 0.0
        self.timing = FlashNextBackend.timing

    def _relaunch(self, why):
        print(f'SGLang problem: {why}')
        show_log_tail()
        if self.relaunches >= 2 or FLASH_ARGS is None:
            return
        self.relaunches += 1
        with contextlib.suppress(Exception):
            if FLASH_PROC is not None and FLASH_PROC.poll() is None:
                os.killpg(FLASH_PROC.pid, signal.SIGKILL)
                FLASH_PROC.wait(timeout=60)
        time.sleep(5)   # let the driver release GPU memory
        launch_flash()
        self.backend, self.state = None, 'starting'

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
                self.backend, self.state, self.errors = self.flash, 'ready', 0
                print(f'Flash-Next ready at notebook {now - NOTEBOOK_START_TIME:.0f}s')
                return True
            except Exception as e:
                print('Flash-Next warm-up failed:', repr(e)[:200])
        if FLASH_PROC is not None and FLASH_PROC.poll() is not None:
            self._relaunch(f'server exited with code {FLASH_PROC.returncode}')
        return False

    def wait_until(self, deadline_s, poll=2.0):
        while time.time() - NOTEBOOK_START_TIME < deadline_s:
            if self.ready():
                return True
            if FLASH_PROC is not None and FLASH_PROC.poll() is not None and self.relaunches >= 2:
                raise RuntimeError('SGLang keeps exiting; see /kaggle/working/serve.log')
            time.sleep(poll)
        return self.ready()

    def generate(self, *args, **kwargs):
        try:
            out = self.flash.generate(*args, **kwargs)
            self.errors = 0
            return out
        except Exception:
            self.errors += 1
            if self.errors >= 3 and not _flash_healthy(2.0):
                self.state, self.backend = 'starting', None
                if FLASH_PROC is not None and FLASH_PROC.poll() is not None:
                    self._relaunch(f'server exited with code {FLASH_PROC.returncode}')
            raise


if 'MANAGER' not in globals():
    MANAGER = BackendManager()

# From GGA: QwenFN agent by nihilisticneuralnet (Version 4): https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent?scriptVersionId=373376666
# ======================================================================================================
# Generalist Gaming Agent — planner/actor harness around Qwen3.8-Flash-Next
#
# Problem notes
#  - Metric: per game, progress mapped to [0,1] between "do nothing" (0) and a human baseline (1), capped;
#    mean over 16 hidden games decides the rank. Rewards: never idling, escaping menus/game-over fast,
#    understanding unseen rules, and sustained input. Being stuck = 0.
#  - Real-time: 20 fps, decision point every 200 ms, the game never waits. A VLM answers in ~1 s, so
#    one-key-per-reply play wastes ~80% of game time. The `sequence` tool runs a timed input program
#    while the model thinks -> every reply is a 1-2 s program.
#  - Only pixels + a brief reach the agent for 28/32 games; score is read from the screen by the model.
#
# Design (chosen over: RL/decision model — no training signal for unseen games; one big JSON call per
#   step — too many tokens/slow; free chain-of-thought each step — 5-10 s latency kills real-time play)
#  0. MODEL: Qwen3.8-Flash-Next (125B MoE, 6B active, MTP drafting) on SGLang — the same serving stack as the
#     ARC-AGI-3 milestone-2 winner — behind MANAGER (local OpenAI-compatible API, greedy, thinking off).
#  1. ACTOR (every step, ~0.3 s): screenshot + brief + planner notes + input/effect log -> ONE line of a
#     compact command language (~15-25 tokens instead of ~50 JSON tokens), compiled to a `sequence`.
#  2. PLANNER (game start, every 20 s, on stagnation or scene change, ~2 s): 3 screenshots across the
#     last ~8 s + log -> SCREEN/SCORE/LEARNED/PLAN notes (persistent world model, as in the ARC-3
#     winners' harness) + an immediate action.
#  3. GUARDS: frame-diff feedback for every input, a soft no-op memory (screen hash + input that changed
#     nothing, adapted from the ARC-3 noop_repeat_guard), loop detection, refusal tracking with a
#     fallback to single-tool actions, and a deterministic scripted "unstick" cycle for frozen screens.
#  4. PERCEPTION (from GUI-grounding work): faint 0-999 axis grid on every screenshot (axis-grid scaffold).
#  4b. REFLECTION (Gemini-Plays-Pokemon critic, GameVerse failure reflection): the planner reviews the
#     input/effect log like a replay and records causes of lost lives / stalls in LEARNED.
#  4c. SPEED: 6B-active MoE + MTP speculative decoding, newline stop for the actor, no chat history
#     (constant prompt length), server warm-up before the first game.
#  5. DETERMINISM: greedy decoding, one request at a time, replies padded to fixed wall-time slots
#     (ACT_SECONDS / PLAN_SECONDS), all triggers depend on game time and pixels only, no threads.
# ======================================================================================================
import contextlib, dataclasses, io, re, time, hashlib
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gga.protocol import Action, normalize_key

try:
    from gga.protocol import NAMED_KEYS as _NAMED_KEYS
    NAMED_KEYS = {str(k) for k in _NAMED_KEYS}
except Exception:
    NAMED_KEYS = set()
NAMED_LOWER = {k.lower(): k for k in NAMED_KEYS}

# ---- closed-loop controllers written by the coach (after AutoPILOT, Zhao et al. 2026) -----------------
# The actor answers every ~0.5 s, far too slow for shooters, dodging, steering or paddle games. The coach may
# write a small Python function `control(s)` that runs on every observation (every 0.2 s grid point) between
# model replies and plays from the pixels: find objects by colour or motion, aim, steer, dodge. It hands back
# to the actor on a frozen screen, a scene change (menu / game over), a refused input, an error, a slow call,
# 'DONE', or when the coach has not renewed it for CTL_MAX_S.
import ast as _ast
import builtins as _builtins
import collections as _collections
import math as _math
import random as _random
import re as _re
import sys as _sys
import time as _time

import numpy as _np
from PIL import Image as _Image

CTL_SIDE = 256          # long side (px) of the controller's view of the game area; coordinates are on the 0-999 grid
CTL_CELL = 4            # blobs: pixels within one 4 px cell of each other belong to one blob
CTL_TOL = 30            # default colour tolerance (largest |difference| over R, G, B)
CTL_MAX_S = 75.0        # a controller runs at most this long (game time) without the coach renewing it
CTL_MAX_ERR = 3         # consecutive failing calls before the controller is dropped
CTL_SLOW_S = 0.12       # a call taking longer than this is a failure
CTL_MAX_LINES = 20000   # lines of controller code one call may execute
CTL_RESEND_S = 1.0      # an unchanged command is re-sent after this long (open-ended holds last 1.6 s)
CTL_SRC_MAX = 3000      # longest controller source accepted (characters, without comment lines)
CTL_STILL = 8           # calls (0.2 s each) without a changed pixel in the game area before handing back
CTL_STILL_PX = 4        # fewer changed pixels (|diff| > CTL_TOL) than this between two calls = no change
CTL_TRACE = 50          # recent calls summarised for the coach (what each query found, what was sent)
CTL_STATIC_S = 5.0      # pixels unchanged this long are static (HUD text, labels, walls): blob.static
CTL_TRACK_R = 120       # largest move (0-999 grid) of one object between two observations that is still tracked
CTL_ME_N = 10           # unambiguous observations of an object before it can be called the player
CTL_ME_EV = 3           # ... over which the movement keys changed at least this many times
CTL_ME_R = 0.75         # correlation of its motion (relative to the scene) with the movement keys
CTL_SHIFT_MIN = 0.12    # phase-correlation peak below which the scene's shift is unknown (no evidence then)

_SAFE_BUILTINS = {k: getattr(_builtins, k) for k in (
    'abs', 'min', 'max', 'len', 'range', 'sorted', 'enumerate', 'zip', 'int', 'float', 'round', 'sum', 'any', 'all',
    'list', 'dict', 'tuple', 'set', 'bool', 'str', 'isinstance', 'reversed', 'map', 'filter', 'divmod', 'pow',
    'hasattr', 'callable', 'next', 'iter', 'ord', 'chr', 'repr', 'format', 'frozenset', 'slice', 'hex', 'bin',
    'Exception', 'ValueError', 'IndexError', 'KeyError', 'ZeroDivisionError', 'TypeError',
    'ArithmeticError', 'OverflowError', 'NameError', 'LookupError', 'AttributeError', 'StopIteration', 'RuntimeError', 'AssertionError')}
_SAFE_BUILTINS['print'] = lambda *a, **k: None
_BAD_NAMES = {'eval', 'exec', 'compile', 'open', 'input', 'globals', 'locals', 'vars', 'getattr', 'setattr',
              'delattr', 'breakpoint', 'exit', 'quit', 'help', 'memoryview', 'type', 'object', 'super', 'dir'}
_BAD_NODES = (_ast.Import, _ast.ImportFrom, _ast.While, _ast.AsyncFunctionDef, _ast.Await, _ast.Yield,
              _ast.YieldFrom, _ast.Global, _ast.Nonlocal, _ast.ClassDef, _ast.With, _ast.AsyncWith, _ast.AsyncFor)
_MATH_NAMES = {k: getattr(_math, k) for k in dir(_math) if not k.startswith('_')}
_IMPORT_OK = _re.compile(r'^\s*(import\s+(math|random)(\s+as\s+\w+)?|from\s+(math|random)\s+import\s+[\w\s,*]+)\s*$')
_FIELD = _re.compile(r'^\s*\**\s*(SCREEN|SCORE|LEARNED|PLAN|MODE|ACT|CODE)\s*\**\s*:', _re.I)
_CTL_FILE = '<controller>'


def _make_point(x, y, w=1, h=1):
    ix, iy = int(round(float(x))), int(round(float(y)))
    iw, ih = max(1, int(round(float(w)))), max(1, int(round(float(h))))
    return Blob(ix, iy, iw, ih, 1, ix, iy, ix + iw - 1, iy + ih - 1)


class Blob:
    """A connected patch of pixels; x, y = centre, w, h = size, x0..y1 = box, all on the 0-999 grid; n = pixels."""
    __slots__ = ('x', 'y', 'w', 'h', 'n', 'x0', 'y0', 'x1', 'y1', 'r', 'g', 'b', 'static', 'fill')

    def __init__(self, x, y, w, h, n, x0, y0, x1, y1, r=0, g=0, b=0, static=False, fill=None):
        self.x, self.y, self.w, self.h, self.n = x, y, w, h, n
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.r, self.g, self.b = r, g, b                # mean colour
        self.static = static                            # unchanged for CTL_STATIC_S (HUD, text, walls)
        self.fill = fill                                # fraction of pixel bounding box occupied

    @property
    def rgb(self):
        return (self.r, self.g, self.b)

    def __repr__(self):
        return f'({self.x},{self.y} {self.w}x{self.h} n={self.n}{" static" if self.static else ""})'

    # controllers written for (x, y) tuples work too: p[0], p[1] (p[2], p[3] = w, h), x, y = p, p['x']
    def __getitem__(self, k):
        if isinstance(k, str):
            if k not in Blob.__slots__ and k != 'rgb':
                raise KeyError(k)
            return getattr(self, k)
        return (self.x, self.y, self.w, self.h)[k]

    def __iter__(self):
        return iter((self.x, self.y))


try:
    import cv2 as _cv
except ImportError:
    _cv = None


def ctl_view(frame, fbox=None):
    """Keep the most distinct RGB pixel per block, with bounded scratch temporaries."""
    im = frame.crop(fbox) if fbox else frame
    pixels = _np.asarray(im if im.mode=='RGB' else im.convert('RGB'))
    return _reduce_pixels(pixels)


def _reduce_pixels(pixels):
    h, w, _ = pixels.shape
    k = max(1, min(h, w, -(-max(w, h) // CTL_SIDE)))
    if k == 1:
        return pixels.astype(_np.int16)
    H2, W2 = (h // k) * k, (w // k) * k
    pixels = pixels[:H2, :W2]
    sample = pixels[::2 * k, ::2 * k].reshape(-1, 3).astype(_np.int16)
    q = sample >> 4
    code = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    bg = sample[code == _np.bincount(code).argmax()].mean(0).astype(_np.int16)
    if _cv is not None:
        # Exact L-infinity distance on bytes, with the same row-major tie-break.
        r,g,b = _cv.split(_cv.absdiff(pixels, tuple(map(int,bg))))
        distance = _cv.max(_cv.max(r,g),b)
    else:
        distance = _np.empty((H2, W2), dtype=_np.int16)
        scratch = _np.empty_like(distance)
        _np.subtract(pixels[..., 0], bg[0], dtype=_np.int16, out=distance)
        _np.abs(distance, out=distance)
        for channel in (1, 2):
            _np.subtract(pixels[..., channel], bg[channel], dtype=_np.int16, out=scratch)
            _np.abs(scratch, out=scratch)
            _np.maximum(distance, scratch, out=distance)
    blocks = distance.reshape(H2 // k, k, W2 // k, k).transpose(0, 2, 1, 3).reshape(H2 // k, W2 // k, k * k)
    peak = (_cv.reduceArgMax(blocks.reshape(-1, k*k), axis=1).reshape(blocks.shape[:2])
            if hasattr(_cv, 'reduceArgMax') else blocks.argmax(-1))
    by, bx = _np.divmod(peak, k)
    yy = _np.arange(H2 // k)[:, None] * k + by
    xx = _np.arange(W2 // k)[None, :] * k + bx
    return pixels[yy, xx].astype(_np.int16)


def ctl_blobs(mask, limit=40, min_n=1, img=None, static=None, cell=CTL_CELL, labeler=None):
    """Blobs of a boolean (h, w) mask, largest first (8-connected 4 px cells, so fragments within a cell join);
    with img (h, w, 3) each blob also gets its mean colour; with static (h, w) bool, blob.static = at least 90% of
    its pixels are static."""
    h, w = mask.shape
    C = cell
    # Work on hits only. Preserve cell traversal and the tie-break of equal blobs.
    yb, xb = _np.nonzero(mask)
    if not len(yb):
        return []
    cm = _np.zeros((-(-h // C), -(-w // C)), bool)
    rows, cols = yb // C, xb // C
    cm[rows,cols] = True
    if labeler is not None:
        count, lab = labeler(cm.view(_np.uint8))
        n = count-1
    else:
        ys,xs = _np.nonzero(cm)
        on = set(zip(ys.tolist(), xs.tolist()))
        lab = _np.zeros(cm.shape, _np.int32)
        n = 0
        for cell in list(on):
            if cell not in on:
                continue
            n += 1
            on.discard(cell)
            stack = [cell]
            while stack:
                cy, cx = stack.pop()
                lab[cy, cx] = n
                for nb in ((cy - 1, cx - 1), (cy - 1, cx), (cy - 1, cx + 1), (cy, cx - 1), (cy, cx + 1),
                           (cy + 1, cx - 1), (cy + 1, cx), (cy + 1, cx + 1)):
                    if nb in on:
                        on.discard(nb)
                        stack.append(nb)
    lb = lab[rows,cols]
    cnt = _np.bincount(lb, minlength=n + 1)
    order = _blob_order(cnt,cm,lab,limit,min_n,labeler is not None)
    return _blob_stats(h,w,lb,xb,yb,cnt,order,img,static)


def _blob_order(cnt,cm,lab,limit,min_n,unordered,ids=None):
    if ids is None:
        ids = _np.flatnonzero(cnt[1:] >= min_n)+1
    if unordered and ids.size>1:
        # Recover the original first-visited rank only when a returned tie depends on it.
        sizes = _np.sort(cnt[ids])[::-1][:limit+1]
        if _np.any(sizes[1:]==sizes[:-1]):
            ys,xs = _np.nonzero(cm)
            on = set(zip(ys.tolist(), xs.tolist()))
            ids = _np.asarray([i for i in dict.fromkeys(lab[pos] for pos in on) if cnt[i]>=min_n])
    order = ids[_np.argsort(-cnt[ids],kind='stable')[:limit]].tolist()
    return order


def _blob_stats(h,w,lb,xb,yb,cnt,order,img,static):
    n = len(cnt)-1
    if not order:
        return []
    sx = _np.bincount(lb, weights=xb, minlength=n + 1)
    sy = _np.bincount(lb, weights=yb, minlength=n + 1)
    x0 = _np.full(n + 1, w)
    y0 = _np.full(n + 1, h)
    x1 = _np.zeros(n + 1, int)
    y1 = _np.zeros(n + 1, int)
    _np.minimum.at(x0, lb, xb)
    _np.minimum.at(y0, lb, yb)
    _np.maximum.at(x1, lb, xb)
    _np.maximum.at(y1, lb, yb)
    if img is not None and img.shape[:2] == (h, w):
        px = img[yb,xb]
        col = [_np.bincount(lb, weights=px[:, j], minlength=n + 1) for j in range(3)]
    else:
        col = None
    stc = (_np.bincount(lb, weights=static[yb,xb].astype(_np.float64), minlength=n + 1)
           if static is not None and static.shape == (h, w) else None)
    gx, gy = 1000.0 / w, 1000.0 / h
    out = []
    if len(order)>12:
        # Avoid hundreds of scalar operations on NumPy objects for busy, multicolour scenes.
        cnt,sx,sy,x0,y0,x1,y1 = (a.tolist() for a in (cnt,sx,sy,x0,y0,x1,y1))
        if col is not None:
            col = [a.tolist() for a in col]
        if stc is not None:
            stc = stc.tolist()
    for i in order:
        c = cnt[i]
        rgb = (int(col[0][i] / c), int(col[1][i] / c), int(col[2][i] / c)) if col is not None else (0, 0, 0)
        out.append(Blob(int((sx[i] / c + 0.5) * gx), int((sy[i] / c + 0.5) * gy),
                        max(1, int((x1[i] - x0[i] + 1) * gx)), max(1, int((y1[i] - y0[i] + 1) * gy)), int(c),
                        int(x0[i] * gx), int(y0[i] * gy), int((x1[i] + 1) * gx) - 1, int((y1[i] + 1) * gy) - 1,
                        *rgb, static=bool(stc is not None and stc[i] >= 0.9 * c),
                        fill=float(c) / int((x1[i] - x0[i] + 1) * (y1[i] - y0[i] + 1))))
    return out


def ctl_still(cur, prev):
    """True when (almost) no pixel of the game area changed between two controller views."""
    if cur is None or prev is None or cur.shape != prev.shape:
        return False
    return int((_np.abs(cur - prev).max(-1) > CTL_TOL).sum()) < CTL_STILL_PX


_DIRS = {'a': (-1, 0), 'arrowleft': (-1, 0), 'left': (-1, 0), 'd': (1, 0), 'arrowright': (1, 0), 'right': (1, 0),
         'w': (0, -1), 'arrowup': (0, -1), 'up': (0, -1), 's': (0, 1), 'arrowdown': (0, 1), 'down': (0, 1)}


def ctl_keys_dir(cmd):
    """Unit direction (x, y on the 0-999 grid, y down) of the movement keys in a command line, or None:
    'hold d+w+Mouse 500 500' -> (0.71, -0.71); opposite keys cancel; no movement keys -> None."""
    if not cmd:
        return None
    dirs = {_DIRS[t] for t in _re.split(r'[\s;+,]+', str(cmd).lower()) if t in _DIRS}
    ux, uy = sum(d[0] for d in dirs), sum(d[1] for d in dirs)
    if ux == 0 and uy == 0:
        return None
    m = _math.hypot(ux, uy)
    return (ux / m, uy / m)


def _near_rgb(a, b, tol=48):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= tol


def _gray(v):
    return v[..., 0] * 0.299 + v[..., 1] * 0.587 + v[..., 2] * 0.114


_WIN = {}


def ctl_scene_shift(prev, cur, static=None):
    """(dx, dy, strength): how far (px) the scene as a whole moved from prev to cur, i.e. the camera scrolling.
    Candidate shifts are the top peaks of a phase correlation (static pixels, the HUD, left out); the one kept is
    the shift that explains most of the change between the two views, and only if it explains most of it and a
    sizeable part of the view (a few sprites moving together do not make a scroll).
    (0, 0, 1.0) = the scene did not scroll; strength 0 = unknown (a flash, a fade, a new screen)."""
    if prev is None or cur is None or prev.shape != cur.shape:
        return 0, 0, 0.0
    h, w = cur.shape[:2]
    area = h * w
    live = _np.ones((h, w), bool) if static is None or static.shape != (h, w) else ~static
    def changes(a,b):
        d = _np.abs(a-b)
        return (d[:,:,0]>CTL_TOL) | (d[:,:,1]>CTL_TOL) | (d[:,:,2]>CTL_TOL)
    changed = changes(cur,prev) & live
    c0 = int(changed.sum())
    if c0 < max(20, 0.03 * area):                  # little changed: sprites moved, the scene did not scroll
        return 0, 0, 1.0
    big = 0.0 if c0 >= 0.25 * area else 1.0       # a large unexplained change = unknown
    a, b = _gray(prev).astype(_np.float32), _gray(cur).astype(_np.float32)
    if not live.all():
        a[~live] = a[live].mean()
        b[~live] = b[live].mean()
    win = _WIN.get((h, w))
    if win is None:
        win = _WIN[(h, w)] = _np.outer(_np.hanning(h), _np.hanning(w)).astype(_np.float32)
    F = _np.fft.rfft2((a - a.mean()) * win)
    G = _np.fft.rfft2((b - b.mean()) * win)
    R = G * _np.conj(F)
    R /= _np.abs(R) + 1e-9
    r = _np.fft.irfft2(R, s=(h, w))
    r[0, 0] = -1.0                                 # no shift is the default, not a candidate
    best = None
    for i in _np.argpartition(r.ravel(), -5)[-5:]:
        dy, dx = divmod(int(i), w)
        dy, dx = (dy - h if dy > h // 2 else dy), (dx - w if dx > w // 2 else dx)
        if abs(dx) >= w // 3 or abs(dy) >= h // 3:
            continue
        ys, xs = slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx))
        ys0, xs0 = slice(max(0, -dy), h + min(0, -dy)), slice(max(0, -dx), w + min(0, -dx))
        c, m = cur[ys, xs], live[ys, xs]
        cg = int((changes(c,prev[ys0,xs0]) & m).sum())
        cz = int(changed[ys,xs].sum())
        if cg <= 0.5 * cz and cz - cg >= 0.03 * area and (best is None or cz - cg > best[0]):
            best = (cz - cg, dx, dy, 1.0 - cg / max(1, cz))
    if best is None:
        return 0, 0, big
    return best[1], best[2], best[3]


def _key_events(h):
    """How many times the held keys changed over a track's history."""
    return sum(1 for p, q in zip(h, list(h)[1:]) if (p[0], p[1]) != (q[0], q[1]))


def _responses(h):
    """How many key changes the track answered by moving along the new keys (in that observation or the next):
    a correlation can rest on one lucky sample, this counts separate answers."""
    h = list(h)
    n = 0
    for i in range(1, len(h)):
        ux, uy = h[i][0], h[i][1]
        if (ux, uy) == (h[i - 1][0], h[i - 1][1]) or (ux, uy) == (0.0, 0.0):
            continue
        # a move along the new keys: at least 3 units their way, and more their way than across them (terrain
        # whose outline shifts as it scrolls in can wobble the keys' way by chance while it mostly moves across)
        if any(h[j][2] * ux + h[j][3] * uy >= max(3.0, abs(h[j][2] * uy - h[j][3] * ux))
               for j in (i, i + 1) if j < len(h) and (h[j][0], h[j][1]) == (ux, uy)):
            n += 1
    return n


def _sprite(b):
    """Shaped like a sprite: bars and lines are not, nor are chunks of ground or sky."""
    return max(b.w, b.h) <= 3.5 * min(b.w, b.h) and max(b.w, b.h) <= 180


def _worldly(h):
    """Most of a track's own moves were made by distant objects too: it is part of the world."""
    mov = [s for s in h if abs(s[2]) + abs(s[3]) >= 3]
    shr = sum(1 for s in mov if len(s) > 6 and s[6])
    return shr >= 3 and shr >= 0.4 * len(mov)


class CtlTracker:
    """Follows the objects of the game area from observation to observation (whoever plays, actor or controller)
    and finds the player: the object whose motion follows the movement keys, i.e. changes when they change (it
    stops, turns, starts with them). Motion is measured relative to the scene, whose own shift (the camera
    scrolling) is found by phase correlation, so scrolling ground does not count as moving; objects that drift, fly
    in formation or fall like rain move the same whatever the keys do and are not taken for the player. The keys
    must have changed CTL_ME_EV times while the object was followed (chance agreement over fewer changes is
    common), else me() is None. When the scene scrolls against the keys the camera follows the player, who then
    keeps its place on screen like the HUD and parallax layers do: me() is None and describe() says so.
    Pixels unchanged for CTL_STATIC_S are static (HUD text, labels, walls).
    Objects = blobs of each colour (8 levels per channel) that is neither the background nor a large area."""

    def __init__(self):
        self.prior = None                          # (rgb, pixels) of the last player, kept across scene changes
        self.reset()

    def reset(self):
        self.view = self.prev = None
        self.changed_t = None
        self.tracks = []
        self.t = 0.0
        self.moves = 0                             # observations with movement keys held since the reset
        self.u_prev = (0.0, 0.0)
        self.shift = (0.0, 0.0, 0.0)               # scene shift of the last observation (grid units) and strength
        self.ghist = _collections.deque(maxlen=40)  # (keys, -scene shift) samples: does the camera follow?
        self.follow = False
        self.follow_known = False                  # enough key changes seen to tell whether the camera follows
        self.me_ref = None                         # the player's track, kept while it lives
        self._me = (None, None)                    # (t, me_track() result) cache

    def static_mask(self):
        if self.changed_t is None:
            return None
        return (self.t - self.changed_t) >= CTL_STATIC_S

    def update(self, view, t, cmd=None, scene_change=False):
        """view: ctl_view() of this observation; cmd: the command line whose inputs were held during the interval
        that just ended (None when none or expired); scene_change: drop the tracks (the prior colour stays)."""
        if view is None:
            return
        if self.view is not None and view.shape != self.view.shape:
            self.reset()
        static = self.static_mask()
        self.prev, self.view, self.t = self.view, view, float(t)
        if self.changed_t is None:
            self.changed_t = _np.full(view.shape[:2], self.t, _np.float32)
        elif self.prev is not None:
            self.changed_t[ctl_motion_mask(view,self.prev,CTL_TOL)] = self.t
        if scene_change:
            self.tracks = []
            self.ghist.clear()
            self.follow = self.follow_known = False
        self.last_cmd, self.last_scene = cmd, bool(scene_change)   # (for recordings)
        u = ctl_keys_dir(cmd) or (0.0, 0.0)
        self.moves += u != (0.0, 0.0)
        h, w = view.shape[:2]
        if self.prev is not None and not scene_change:
            # Static from the previous sample is frozen. Objects use the updated mask.
            shift = _LIVE_DECODE.submit(ctl_scene_shift,self.prev,view,static)
            objects = self._objects(view)
            dx, dy, pk = shift.result()
            self.shift = (dx * 1000.0 / w, dy * 1000.0 / h, pk)
        else:
            self.shift = (0.0, 0.0, 0.0)
            objects = self._objects(view)
        gx, gy, pk = self.shift
        if pk >= CTL_SHIFT_MIN:
            self.ghist.append((u[0], u[1], -gx, -gy, self.u_prev[0], self.u_prev[1]))
            if len(self.ghist) >= 10 and _key_events(self.ghist) >= CTL_ME_EV:
                r, gain = self._fit(self.ghist)
                # (hysteresis: once the camera is seen to follow, a few quiet observations do not undo it)
                self.follow = (r >= 0.6 and gain >= 2.0) or (self.follow and r >= 0.35)
                self.follow_known = True
        self._match(objects, u)
        self.u_prev = u

    def _objects(self, view):
        h, w, _ = view.shape
        q = (view >> 5).astype(_np.int32)
        code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
        counts = _np.bincount(code.ravel(), minlength=512)
        total = float(h * w)
        order = _np.argsort(-counts, kind='stable')
        out, static = [], self.static_mask()
        colors = [c for c in order[:24] if 3<=counts[c]<=.2*total]
        if not colors:
            return []
        if _cv is None:
            groups = (ctl_blobs(code==c,limit=12,min_n=2,img=view,static=static) for c in colors)
        else:
            # Pack disjoint cell maps side by side with a blank separator. One
            # connected-component pass, still ranked independently per colour.
            rank = _np.full(512,-1,_np.int32)
            rank[colors] = _np.arange(len(colors))
            group = rank[code]
            y,x = _np.nonzero(group>=0)
            width = -(-w//CTL_CELL)+1
            cm = _np.zeros((-(-h//CTL_CELL),len(colors)*width),_np.uint8)
            rows,cols = y//CTL_CELL, x//CTL_CELL+group[y,x]*width
            cm[rows,cols] = 1
            n,lab = _cv.connectedComponents(cm)
            labels = lab[rows,cols]
            cnt = _np.bincount(labels,minlength=n)
            by_color = [[] for _ in colors]
            # One representative column per component identifies the colour.
            owner = _np.empty(n,_np.int32)
            owner[labels] = group[y,x]
            for label in (_np.flatnonzero(cnt[1:]>=2)+1).tolist():
                by_color[owner[label]].append(label)
            selected,ends = [],[0]
            for r,ids in enumerate(by_color):
                if ids:
                    sl = slice(r*width,(r+1)*width-1)
                    selected.extend(_blob_order(cnt,cm[:,sl],lab[:,sl],12,2,True,_np.asarray(ids)))
                ends.append(len(selected))
            blobs = _blob_stats(h,w,labels,x,y,cnt,selected,view,static)
            groups = (blobs[a:b] for a,b in zip(ends,ends[1:]))
        for group_blobs in groups:
            out.extend(b for b in group_blobs if b.n <= 0.04*total and b.w<=300 and b.h<=300)
            if len(out)>=80:
                break
        return out

    def _match(self, objs, u):
        t, cand = self.t, {}
        gx, gy, pk = self.shift
        known_shift = pk >= CTL_SHIFT_MIN
        if objs and self.tracks:
            # Conservative axis and size bounds; the original scalar distance decides ties.
            ox,oy,on,orr,og,ob = _np.asarray([(r['x'],r['y'],r['n'],*r['rgb']) for r in self.tracks],_np.int32).T[:,:,None]
            x,y,n,red,green,blue = _np.asarray([(b.x,b.y,b.n,*b.rgb) for b in objs],_np.int32).T
            mask = (n*2>=on)&(n<=on*2)
            dx,dy = x-ox,y-oy
            near = (_np.abs(dx)<=CTL_TRACK_R)&(_np.abs(dy)<=CTL_TRACK_R)
            if known_shift:
                near |= (_np.abs(dx-gx)<=CTL_TRACK_R)&(_np.abs(dy-gy)<=CTL_TRACK_R)
            mask &= near & (_np.abs(red-orr)<=48)&(_np.abs(green-og)<=48)&(_np.abs(blue-ob)<=48)
            ii,jj = _np.nonzero(mask)
            for i,j in zip(ii.tolist(),jj.tolist()):
                tr,b = self.tracks[i],objs[j]
                d = _math.hypot(b.x-tr['x'],b.y-tr['y'])
                if known_shift:
                    d = min(d,_math.hypot(b.x-tr['x']-gx,b.y-tr['y']-gy))
                if d <= CTL_TRACK_R:
                    cand.setdefault(i,[]).append((d,j))
        pairs = []
        for i, lst in cand.items():
            lst.sort()
            pairs.extend((d, i, j) for d, j in lst)
        pairs.sort()
        ti, oj = set(), set()
        matched = []
        for d, i, j in pairs:
            if i in ti or j in oj:
                continue
            ti.add(i)
            oj.add(j)
            lst = cand[i]
            # a look-alike nearly as close (textures, formations): the match may be wrong, so it is no evidence
            amb = len(lst) > 1 and lst[1][0] < max(1.5 * lst[0][0], lst[0][0] + 15)
            matched.append((self.tracks[i], objs[j], amb))
        # this observation's raw moves: a move that objects far away made too is the world's (a scroll too faint
        # to measure, e.g. a dark scene, or a formation), not one object's own
        mv = [(b.x, b.y, b.x - tr['x'], b.y - tr['y'], max(b.w, b.h)) for tr, b, amb in matched if not b.static]
        mv = _np.array(mv, _np.float32).reshape(-1, 5)
        for tr, b, amb in matched:
            if not amb and known_shift:
                dx, dy = b.x - tr['x'], b.y - tr['y']
                rx, ry = dx - gx, dy - gy          # its own move, the scene's taken out
                shared = False
                m = _math.hypot(dx, dy)
                if m >= 4 and len(mv) > 2:
                    far = _np.hypot(mv[:, 0] - b.x, mv[:, 1] - b.y) > _np.maximum(120.0, 0.75 * (mv[:, 4] + max(b.w, b.h)))
                    same = _np.hypot(mv[:, 2] - dx, mv[:, 3] - dy) <= max(5.0, 0.25 * m)
                    shared = int((far & same).sum()) >= 2
                tr['hist'].append((u[0], u[1], rx, ry, self.u_prev[0], self.u_prev[1], shared))
                if u != (0.0, 0.0) and rx * u[0] + ry * u[1] >= 3:
                    tr['mt'] = t                   # last time it moved along the keys
            update_motion(tr, b, t, amb)
            tr.update(x=b.x, y=b.y, n=b.n, rgb=b.rgb, blob=b, seen=t)
        pr = self.prior
        for j, b in enumerate(objs):
            if j in oj:
                continue
            known = pr is not None and _near_rgb(b.rgb, pr[0]) and 0.5 <= b.n / max(1, pr[1]) <= 2.0
            self.tracks.append({'x': b.x, 'y': b.y, 'n': b.n, 'rgb': b.rgb, 'blob': b, 'seen': t, 'known': known,
                                'hist': _collections.deque(maxlen=24), 'mt': -1e9})
        self.tracks = [tr for tr in self.tracks if t - tr['seen'] <= 1.0][-150:]

    @staticmethod
    def _fit(h):
        """(correlation, gain) of a track's moves with the held keys over its history, best of lag 0 and lag 1
        (the keys of this interval or of the one before); keys that never changed give (0, 0)."""
        n = len(h)
        best = (0.0, 0.0)
        for k in (0, 4):
            mux = sum(s[k] for s in h) / n
            muy = sum(s[k + 1] for s in h) / n
            mdx = sum(s[2] for s in h) / n
            mdy = sum(s[3] for s in h) / n
            cov = vu = vd = 0.0
            for s in h:
                ax, ay, bx, by = s[k] - mux, s[k + 1] - muy, s[2] - mdx, s[3] - mdy
                cov += ax * bx + ay * by
                vu += ax * ax + ay * ay
                vd += bx * bx + by * by
            if vu < 0.5 or vd < 1e-6:
                continue
            r = cov / _math.sqrt(vu * vd)
            if r > best[0]:
                best = (r, cov / vu)
        return best

    def me_track(self):
        """The player's track (its 'blob' is in this observation), or None."""
        if self._me[0] == self.t:
            return self._me[1]
        best = None
        scrolls = sum(1 for g in self.ghist if g[2] or g[3])
        if not self.follow and (self.follow_known or scrolls < 2):
            # (while the scene scrolls and it is not yet clear whether the camera follows the player, wait)
            # when the camera follows the player, everything fixed on screen (HUD, sky, parallax layers, the
            # player) moves against the scene alike, so the player cannot be told apart by its motion: None
            cands = []
            for tr in self.tracks:
                h, kn, b = tr['hist'], tr['known'], tr['blob']
                tr['r'] = 0.0
                if (tr['seen'] != self.t or b.static or len(h) < (4 if kn else CTL_ME_N)
                        or _key_events(h) < (1 if kn else CTL_ME_EV) or _responses(h) < (1 if kn else 2)
                        or not _sprite(b) or _worldly(h)):
                    continue
                r, gain = self._fit(h)
                tr['r'] = r
                if r >= (CTL_ME_R - 0.1 if kn else CTL_ME_R) and gain >= 2.0:
                    cands.append(tr)
            if cands:
                best = max(cands, key=lambda tr: tr['r'])
                # fragments of one sprite move together: the largest qualifying one close by stands for it
                near = [tr for tr in cands if _math.hypot(tr['x'] - best['x'], tr['y'] - best['y']) < 60]
                best = max(near, key=lambda tr: tr['n'])
                self.prior = (best['rgb'], best['n'])
            else:
                # the player found before keeps the role while its track lives (missed matches up to 0.6 s: a
                # sprite flickers or touches its own shots) and its moves do not go against the keys, also when
                # no movement keys are held for a while; its blob is then where it was last seen
                last = self.me_ref
                if (last is not None and self.t - last['seen'] <= 0.6 and not last['blob'].static
                        and _sprite(last['blob']) and not _worldly(last['hist'])
                        and any(tr is last for tr in self.tracks)):
                    h = last['hist']
                    if _key_events(h) < CTL_ME_EV or self._fit(h)[0] >= 0.3:
                        best = last
        self.me_ref = best
        self._me = (self.t, best)
        return best

    def me(self):
        """The player's blob in this observation, or None."""
        tr = self.me_track()
        return tr['blob'] if tr is not None else None

    def describe(self):
        """One line for the coach about the player."""
        tr = self.me_track()
        if tr is not None:
            b = tr['blob']
            return (f'  player (its motion followed your movement keys over {len(tr["hist"])} observations): {b!r} '
                    f'rgb({b.r},{b.g},{b.b}) = s.me()')
        if self.moves < 8:
            return '  player: not identified yet (s.me() is None until movement keys have moved it)'
        if self.follow:
            return ('  player: the scene scrolls against your movement keys, so the camera follows the player, who '
                    'keeps its place on screen (usually near the middle; s.me() is None: steer by the scene)')
        return '  player: no object followed the movement keys (s.me() is None; find it by colour)'


def ctl_palette(cur, prev=None, k=9, tracker=None):
    """Text for the coach: the main colours of the game area with their largest blobs (static ones marked), what
    moved, and (with a tracker) which object is the player."""
    h, w, _ = cur.shape
    static = tracker.static_mask() if tracker is not None else None
    q = (cur >> 5).astype(_np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    counts = _np.bincount(code.ravel(), minlength=512)
    total = float(h * w)
    lines, shown, bg = [], 0, None
    for c in _np.argsort(-counts, kind='stable'):
        nc = counts[c]
        if nc < max(4, total * 0.0002) or shown >= k:
            break
        mask = code == c
        r, g, b = (int(v) for v in cur[mask].mean(0))
        share = nc / total
        if not lines and share >= 0.25:
            lines.append(f'  background ({r},{g},{b}) {share:.0%}')
            bg = (r, g, b)
            continue
        if bg is not None and max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) < CTL_TOL:
            continue                                  # too close to the background to find by colour
        bl = ctl_blobs(mask, limit=999, min_n=2, static=static)
        if not bl:
            continue
        shown += 1
        more = f' (+{len(bl) - 6} more)' if len(bl) > 6 else ''
        lines.append(f'  ({r},{g},{b}) {100 * share:.1f}%: ' + ' '.join(map(repr, bl[:6])) + more)
    if prev is not None and prev.shape == cur.shape:
        mv = ctl_blobs(_np.abs(cur - prev).max(-1) > CTL_TOL, limit=6, min_n=2)
        lines.append('  moving now: ' + (' '.join(map(repr, mv)) if mv else 'nothing'))
    if tracker is not None:
        lines.append(tracker.describe())
    return '\n'.join(lines)


def ctl_motion_mask(current, previous, tolerance):
    moving = _np.abs(current[..., 0] - previous[..., 0]) > tolerance
    for band in (1, 2):
        moving |= _np.abs(current[..., band] - previous[..., band]) > tolerance
    return moving


class CtlState:
    """What a controller call gets as `s`."""

    def __init__(self, cur, prev, mem, t, n, last, tracker=None):
        self._cur, self._prev, self._cache = cur, prev, {}
        self._pixels = next(((im, box) for v, im, box in getattr(tracker, 'sources', ()) if v is cur), None)
        self.mem, self.t, self.n, self.last = mem, t, n, last
        self.applied = self._before = None
        self.W = self.H = 1000
        self.seen = {}                                # query -> blobs it found in this call (trace)
        self.samples, self.chosen = [], set()
        self._tracker = tracker if tracker is not None and tracker.view is cur else None
        self._static = self._tracker.static_mask() if self._tracker is not None else None
        sh = self._tracker.shift if self._tracker is not None else (0.0, 0.0, 0.0)
        self.shift = (int(round(sh[0])), int(round(sh[1]))) if sh[2] >= CTL_SHIFT_MIN else (0, 0)   # camera moved

    def find(self, rgb, tol=CTL_TOL, min_n=1):
        key = ('f', tuple(int(v) for v in list(rgb)[:3]), int(tol), int(min_n))
        if key not in self._cache:
            d = _np.abs(self._cur - _np.array(key[1], dtype=_np.int16)).max(-1)
            self._cache[key] = ctl_blobs(d <= tol, min_n=min_n, img=self._cur, static=self._static)
        if len(self.seen) < 12:
            self.seen[('find', *key[1:]) if key[3]!=1 else ('find', key[1], key[2])] = self._cache[key]
        return list(self._cache[key])

    def moving(self, tol=CTL_TOL, min_n=1):
        key = ('m', int(tol), int(min_n))
        if key not in self._cache:
            if self._prev is None or self._prev.shape != self._cur.shape:
                self._cache[key] = []
            else:
                self._cache[key] = ctl_blobs(ctl_motion_mask(self._cur, self._prev, tol), min_n=min_n,
                                             img=self._cur, static=self._static)
        if len(self.seen) < 12:
            self.seen[('moving', *key[1:]) if key[2]!=1 else ('moving', key[1])] = self._cache[key]
        return list(self._cache[key])

    def me(self):
        """The player: the object that has been moving along the held movement keys, or None."""
        if 'me' not in self._cache:
            self._cache['me'] = self._tracker.me() if self._tracker is not None else None
        if len(self.seen) < 12:
            b = self._cache['me']
            self.seen[('me',)] = [b] if b is not None else []
        return self._cache['me']

    @staticmethod
    def _xy(a):
        return (a.x, a.y) if isinstance(a, Blob) else (float(a[0]), float(a[1]))

    def dist(self, a, b):
        (ax, ay), (bx, by) = self._xy(a), self._xy(b)
        return _math.hypot(ax - bx, ay - by)

    def nearest(self, blobs, x, y=None):
        p = self._xy(x) if y is None else (float(x), float(y))
        blobs = [b for b in (blobs or []) if isinstance(b, Blob)]
        pick = min(blobs, key=lambda b: (b.x - p[0]) ** 2 + (b.y - p[1]) ** 2) if blobs else None
        if pick is not None:
            self.chosen.add(id(pick))
        return pick

    def lead(self, blob, seconds=0.2):
        return lead(self, blob, seconds)

    def before_pixel(self, x, y):
        return self._sample(self._before,x,y) if self._before else None

    @staticmethod
    def _sample(source, x, y):
        im, box = source
        l, t, r, b = box or (0, 0, im.width, im.height)
        return im.getpixel((round(l + _clamp(x, 0, 999) * (r-l-1) / 999),
                            round(t + _clamp(y, 0, 999) * (b-t-1) / 999)))

    def pixel(self, x, y):
        if len(self.samples) < 24:
            self.samples.append((int(_clamp(x, 0, 999)), int(_clamp(y, 0, 999))))
        # Inspect the unmarked observation, never the max-contrast block used by find().
        if self._pixels is not None:
            return self._sample(self._pixels,x,y)
        h, w, _ = self._cur.shape
        px = int(min(w - 1, max(0, x * w / 1000.0)))
        py = int(min(h - 1, max(0, y * h / 1000.0)))
        return tuple(int(v) for v in self._cur[py, px])

    rgb = pixel


class _Budget(Exception):
    pass


def _limited(fn, args, max_lines=CTL_MAX_LINES):
    """Run fn(*args), counting only lines of controller code; too many raises _Budget inside it."""
    left = [max_lines]

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != _CTL_FILE:
            return None                               # helpers (s.find ...) run untraced
        if event == 'return' and args and type(args[0]) is CtlState and frame.f_code is fn.__code__:
            state = args[0]
            if any(state.seen.values()):
                empty = [k for k,v in frame.f_locals.items() if v is None or (type(v) is list and not v)]
                if empty:
                    state.empty = frame.f_lineno, empty[:6]
        if event == 'line':
            left[0] -= 1
            if left[0] < 0:
                raise _Budget('too many steps (a loop that does not end?)')
        return tracer
    old = _sys.gettrace()
    _sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        _sys.settrace(old)


def ctl_unlabelled_block(reply):
    """Recover one trailing Python controller block from a structured coach reply."""
    # A complete live install can land in final text instead of a native tool call.
    if reply.rstrip().endswith('install(control)') and not re.search(r'(?im)^\s*(?:CODE\s*:|MODE\s*:\s*turns\b)', reply):
        live = re.search(r'(?ims)^MODE:\s*live\s*\n(def control\(s\):.+?)^install\(control\)\s*\Z', reply)
        if live:
            src = live[1].strip()
            try:
                body = _ast.parse(src).body
            except SyntaxError:
                return src  # let ctl_compile report the line
            if len(body) == 1 and isinstance(body[0], _ast.FunctionDef):
                return src
    if reply.count('```') != 2:
        return None
    match = re.search(r'(?ims)^[ \t]*```(?:python|py)[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\s*\Z', reply)
    if not match or not re.search(r'(?m)^def[ \t]+control[ \t]*\(', match[1]):
        return None
    fields = {field[1].upper() for line in reply[:match.start()].splitlines()
              if (field := _FIELD.match(line))}
    if 'CODE' in fields or not {'PLAN', 'ACT'} <= fields:
        return None
    return match[0]


def ctl_source(text):
    """The controller code in a coach reply (the part after 'CODE:'), without fences or trailing prose."""
    t = text.strip()
    in_fence = '```' in t
    if in_fence:
        parts = t.split('```')
        if len(parts) >= 2:
            t = parts[1]
            if _re.match(r'^(python|py)\b', t.lstrip(), _re.I):
                t = _re.sub(r'^\s*(?:python|py)\b', '', t, count=1, flags=_re.I)
    lines = [l.rstrip() for l in t.splitlines()]
    ctrl_idx = next((i for i, l in enumerate(lines) if l.lstrip().startswith('def control')), None)
    if ctrl_idx is None:
        return ''
    if in_fence:
        start = next((i for i, l in enumerate(lines[:ctrl_idx + 1]) if l.strip()), ctrl_idx)
    else:
        start = ctrl_idx
        while start > 0 and (not lines[start - 1].strip()
                             or _re.match(r'^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|\s+|#)', lines[start - 1])):
            if not _re.match(r'^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|#)', lines[start - 1]):
                if start < 2 or not lines[start - 1].startswith((' ', '\t')):
                    break
            start -= 1
    end = next((i for i in range(ctrl_idx + 1, len(lines)) if _FIELD.match(lines[i])), len(lines))
    body = lines[start:end]
    lead = min((len(l) - len(l.lstrip()) for l in body if l.strip()), default=0)
    body = [l[lead:] for l in body]
    while body and not body[-1].strip():
        body.pop()
    for cut in range(min(12, len(body))):             # drop prose written after the code until it parses
        src = '\n'.join(body[:len(body) - cut]).rstrip()
        try:
            _ast.parse(src)
            return src
        except SyntaxError:
            continue
    return '\n'.join(body)


def _ctl_lines(src):
    # Compile as before but preserve the mapping to the coach's original source.
    return [(i, l) for i, l in enumerate(src.splitlines(), 1)
            if not _IMPORT_OK.match(l) and not l.lstrip().startswith('#')]


def ctl_compile(src):
    """(control function, '') or (None, reason). Static checks, then exec with a small set of builtins."""
    if not src or 'def control' not in src:
        return None, 'no def control(s)'
    kept = _ctl_lines(src)
    src = '\n'.join(l for _, l in kept)
    if len(src) > CTL_SRC_MAX:
        return None, f'too long ({len(src)} characters)'
    try:
        tree = _ast.parse(src)
    except SyntaxError as e:
        line = kept[e.lineno - 1][0] if e.lineno and 0 < e.lineno <= len(kept) else e.lineno
        return None, f'syntax error line {line}: {e.msg}'
    # A bound direction variable is ordinary data. The builtin is not exposed.
    binds_dir = any(isinstance(n, _ast.Name) and n.id == 'dir' and isinstance(n.ctx, _ast.Store)
                    for n in _ast.walk(tree))
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and node.func.id == 'dir':
            return None, 'dir is not allowed'
        if isinstance(node, _ast.While):
            return None, 'while is not allowed; use a bounded for loop or arithmetic instead'
        if isinstance(node, _BAD_NODES):
            return None, f'{type(node).__name__} is not allowed'
        if isinstance(node, _ast.Attribute) and node.attr.startswith('_'):
            return None, f'attribute {node.attr} is not allowed'
        if isinstance(node, _ast.Name) and (node.id in _BAD_NAMES or node.id.startswith('__')):
            if node.id == 'dir' and binds_dir:
                continue
            return None, f'{node.id} is not allowed'
    # A probe copied into control should sample this callback's frame, never the draft.
    for fn in tree.body:
        if isinstance(fn,_ast.FunctionDef) and fn.name=='control' and fn.args.args:
            names = [n for n in _ast.walk(fn) if isinstance(n,_ast.Name) and n.id=='rgb']
            if (names and all(isinstance(n.ctx,_ast.Load) for n in names)
                    and not any(isinstance(n,(_ast.arg,_ast.FunctionDef)) and
                                getattr(n,'arg',getattr(n,'name',None))=='rgb' for n in _ast.walk(tree))):
                fn.body.insert(0,_ast.parse('rgb = '+fn.args.args[0].arg+'.pixel').body[0])
    g = dict(_MATH_NAMES)
    g.update({'__builtins__': _SAFE_BUILTINS, 'math': _math, 'random': _random, 'Point': _make_point, 'Blob': Blob})
    try:
        _limited(exec, (compile(tree, _CTL_FILE, 'exec'), g), 5000)
    except BaseException as e:
        return None, f'{type(e).__name__}: {str(e)[:80]}'
    fn = g.get('control')
    if not callable(fn):
        return None, 'no def control(s)'
    return fn, ''



def update_motion(track, blob, t, ambiguous):
    """Measure screen velocity only across two consistent, short matches."""
    dt = t - track['seen']
    last = track.pop('sample_velocity', None)
    track.pop('velocity', None)
    if ambiguous or dt < 0.08 or dt > 0.85:
        return
    v = ((blob.x - track['x']) / dt, (blob.y - track['y']) / dt)
    track['sample_velocity'] = v
    if last and _math.dist(v, last) <= max(24, 0.55 * _math.hypot(*v)):
        track['velocity'] = tuple((2 * x + y) / 3 for x, y in zip(v, last))


def lead(state, blob, seconds=0.2):
    """Aim at predicted future position for moving targets; fallback to current center."""
    point = state._xy(blob)
    tracker = state._tracker
    if not tracker or not isinstance(blob, Blob):
        return point
    matches = [tr for tr in tracker.tracks
               if tr['seen'] == tracker.t and _near_rgb(tr['rgb'], blob.rgb)
               and abs(tr['x'] - blob.x) + abs(tr['y'] - blob.y) <= 14]
    if len(matches) != 1 or not matches[0].get('velocity'):
        return point
    dt = min(0.45, max(0.0, float(seconds)))
    return tuple(int(_clamp(round(q + _clamp(dt * v, -100, 100)), 0, 999))
                 for q, v in zip(point, matches[0]['velocity']))


def _controller_line(out):
    """One structured command goes through the same grammar and limits as a text return."""
    if not isinstance(out, dict):
        return out
    d = dict(out)
    def take(name, alias):
        if name in d and alias in d and d[name] != d[alias]:
            raise ValueError(f'conflicting {name} and {alias}')
        return d.pop(name, d.pop(alias, None))
    op = str(take('op','action')).lower()
    if op == 'done' and not d:
        return 'DONE'
    try:
        if op == 'press_keys':  # AutoPILOT uses seconds. Other commands use ms.
            op = 'hold'
            if 'duration' in d and 'ms' not in d:
                d['ms'] = round(1000 * float(d.pop('duration')))
        if op == 'rclick':
            op = 'click'
            d.setdefault('b','right')
        if op == 'click':
            d['b'] = take('b','button') or 'left'
        if op in ('tap','clicks'):
            d.setdefault('n',1)
        if op == 'move':
            d.setdefault('ms',0)
        if op == 'hold':
            for k,alias in [('keys','key'),('buttons','button')]:
                v = take(k,alias)
                d[k] = v.split('+') if isinstance(v,str) else list(v or [])
            for key in d['keys'][:]:
                if key.lower() in _LMB | _RMB:
                    d['buttons'].append('left' if key.lower() in _LMB else 'right')
                    d['keys'].remove(key)
            d['keys'] = [norm_key(k) for k in d['keys']]
            d['buttons'] = sorted(set(d['buttons']))
            d.setdefault('ms',None)
        for key,x,y in [('xy','x','y'),('xy2','x2','y2')]:
            if key not in d and x in d and y in d:
                d[key] = d.pop(x),d.pop(y)
            if d.get(key) is not None:
                d[key] = tuple(d[key])
        if op == 'hold':
            d.setdefault('xy',None)
        d['op'] = op
        line = fmt_program([d])
        if line and parse_program(line) == [d]:
            return line
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, AttributeError):
        pass
    raise ValueError(f'invalid {op} arguments; use op, xy or x/y, keys, buttons, ms')


def ctl_trial(fn, src, samples, tracker):
    """Dry-run compiled controller on recent pixel frames before live activation."""
    if not samples:
        return ''
    shadow = Controller(fn, src, samples[0][0])
    prev = None
    error = ''
    for t, view in samples:
        text, error = shadow.call(view, prev, t, tracker)
        if text and not text.upper().startswith('DONE') and not parse_program(text):
            error = 'unreadable command ' + text[:60]
        if error:
            shadow = Controller(fn, src, t)
        elif text:
            shadow.last = text
        prev = view
    return error

class Controller:
    """A compiled controller and its run state."""

    def __init__(self, fn, src, el):
        self.fn, self.src = fn, src
        self.t0 = self.renewed = el
        self.feedback_from = (el, 0)
        self.mem, self.n, self.errors, self.still = {}, 0, 0, 0
        self.last, self.last_t, self.err, self.on, self.stopped = '', -1e9, '', True, ''
        self.trace = _collections.deque(maxlen=CTL_TRACE)   # (command or '(error)', {query: blobs found})
        self.last_seen = {}
        self.observation = self.inspection = self.effect = None
        self.owner = (id(self), el)
        self.takeover = None
        self.frozen_frame = None
        self.reset_review()

    def reset_review(self):
        self.first_input = self.response_pair = None
        self.aim_samples = _collections.deque(maxlen=CTL_TRACE)
        self.receipts = _collections.deque(maxlen=CTL_TRACE)
        self.effects = _collections.deque(maxlen=CTL_TRACE)
        self.response_note = ''

    def paired(self, ran, tick, frame, box, el):
        before = self.effect
        if (before and ran is before[0] and ran.get('ack') == 'accepted'
                and tick is not None and 0 < tick - ran['start'] <= 10
                and before[2] == box and before[1].size == frame.size and 0 < el-before[3] <= .5):
            return before

    def call(self, cur, prev, el, tracker=None, paired=None):
        """(command line, '') or (None, failure). An empty command line means: keep the current input."""
        # SDK timestamps are frame/20. Subtraction can round just below an exact tick.
        t = el - self.t0 if _math.isfinite(self.t0) else 0.0
        slot = round(t * 5)
        if abs(t - slot / 5) < 1e-10:
            t = slot / 5
            if t / .2 < slot:
                t = _math.nextafter(t, _math.inf)
        s = CtlState(cur, prev, self.mem, t, self.n, self.last, tracker)
        if paired and s._pixels is not None:
            s.applied, s._before = paired[0]['cmd'], paired[1:3]
        t0 = _time.perf_counter()
        why = ''
        try:
            out = _controller_line(_limited(self.fn, (s,)))
        except BaseException as e:
            out, why = None, f'{type(e).__name__}: {str(e)[:100]}'
            tb, line = e.__traceback__, None
            while tb:
                if tb.tb_frame.f_code.co_filename == _CTL_FILE:
                    line = tb.tb_lineno
                tb = tb.tb_next
            if line:
                kept = _ctl_lines(self.src)
                if 0 < line <= len(kept):
                    why = f'L{kept[line - 1][0]}: {why}'
        dt = _time.perf_counter() - t0
        self.n += 1
        if not why and dt > CTL_SLOW_S:
            why = f'call took {dt * 1000:.0f} ms'
        if not why and out is not None and not isinstance(out, str):
            why = f'returned {type(out).__name__}, not a command line'
        self.last_seen = s.seen
        self.empty = getattr(s,'empty',None)
        self.samples = s.samples
        self.focus = {q: [b for b in bs if id(b) in s.chosen] for q, bs in s.seen.items()} if s.chosen else {}
        if why:
            self.errors += 1
            self.err = why
            self.trace.append(('(error)', {q: len(b) for q, b in s.seen.items()}))
            return None, why
        out = (out or '').strip()
        line = out.splitlines()[0].strip() if out else ''
        if not line or line.upper().startswith('DONE') or parse_program(line):
            self.errors = 0
        self.trace.append((line, {q: len(b) for q, b in s.seen.items()}))
        return line, ''

    def measure(self, frame, box, el, held, command, ran, started, tick):
        # At the receipt boundary the image precedes the new input, held follows it.
        current = {q: self.focus.get(q) or hits for q, hits in self.last_seen.items()}
        before = self.paired(ran, tick, frame, box, el)
        self.effect = None
        if (started and started.get('owner') == self.owner and (started.get('single') or started.get('chord'))
                and tick is not None and started.get('start') == tick):
            queries = {q: current[q] for q in started['queries'] if current.get(q)}
            self.effect = started, frame, box, el, queries
        if before:
            _, prev, _, stamp, queries = before
            sent = ran['cmd']
            left, top, right, bottom = box or (0, 0, *frame.size)
            matches = []
            point = ran.get('pointer_xy')
            label = 'pointer'
            if point is not None:
                # Measure where we actually pointed, independently of blob order or the controller's filters.
                x,y = point
                px = left + round(_clamp(x,0,999)*(right-left-1)/999)
                py = top + round(_clamp(y,0,999)*(bottom-top-1)/999)
                a,b = prev.getpixel((px,py)),frame.getpixel((px,py))
                self.aim_samples.append((stamp,el,x,y,max(abs(i-j) for i,j in zip(a,b)) > CTL_TOL))
            for key in sorted(queries, key=lambda q: q[0] != 'me'):
                hits, now = queries[key], current.get(key)
                if not sent or key[0] not in ('find', 'me') or not hits or key not in self.last_seen:
                    continue
                if not now:
                    matches.append(f'{key} had {len(hits)} before, now empty')
                    if len(matches) == 2:
                        break
                    continue
                a, z = hits[0], now[0]
                if point is None:
                    point, label = (a.x,a.y), 'first '+str(key)
                sites = {(round(left + _clamp(a.x+i*a.w/3,0,999)*(right-left-1)/999),
                          round(top + _clamp(a.y+j*a.h/3,0,999)*(bottom-top-1)/999))
                         for i in (-1,0,1) for j in (-1,0,1)}
                changed = sum(max(abs(v-w) for v,w in zip(prev.getpixel(p), frame.getpixel(p))) > CTL_TOL
                              for p in sites)
                matches.append(f'{key} first match ({a.x},{a.y})->({z.x},{z.y}); '
                               f'{changed}/{len(sites)} old sites changed.')
                self.effects.append((stamp, el, key, sent, bool(ran.get('chord')), changed == 0, (a.x,a.y)==(z.x,z.y)))
                if len(matches) == 2:
                    break
            if point is not None:
                self.response_pair = (prev,frame,box,point,
                    f'{stamp:.2f}->{el:.2f}s {sent[:48]!r}, {label} at {point}.')
            if matches:
                scope = ' Combined input only; individual effects unknown.' if ran.get('chord') else ''
                self.response_note = (f'{stamp:.1f}->{el:.1f}s SDK accepted {sent[:50]!r}.{scope} '
                                      + ' '.join(matches)
                                      + ' Matches can differ. If motion was intended but absent, recheck target.')
        old = self.observation
        self.observation = frame, box, el, self.focus or self.last_seen, self.samples, command
        if not old or old[1] != box or old[0].size != frame.size or el - old[2] > 0.5:
            return
        before, _, t, seen, points, prior = old
        l, u, r, b = box or (0, 0, *frame.size)
        def pos(x, y):
            return round(l + x*(r-l-1)/999), round(u + y*(b-u-1)/999)
        reason = ''
        for q, blobs in seen.items():
            if q[0] not in ('find', 'me') or q not in self.last_seen:
                continue
            for obj in blobs[:3]:
                if obj.static or any(abs(o.x-obj.x) <= max(o.w,obj.w) and abs(o.y-obj.y) <= max(o.h,obj.h)
                                     for o in self.last_seen[q]):
                    continue
                x, y = _clamp(obj.x, 0, 999), _clamp(obj.y, 0, 999)
                reason = f'{q} lost nearby {obj.w}x{obj.h} match'
                break
            if reason:
                break
        patch_only = not reason
        if patch_only:
            if not self.samples or self.inspection or self.focus or len(set(points)) < 3:
                return
            changed = [(x,y) for x,y in points if max(abs(a-b) for a,b in zip(
                before.getpixel(pos(x,y)), frame.getpixel(pos(x,y)))) > CTL_TOL]
            if len(set(changed))*2 <= len(set(points)):
                return
            x, y = changed[0]
            reason = f'RGB changed at {len(changed)}/{len(points)} previous sample sites'
        cx, cy = pos(x, y)
        size = min(256, r-l, b-u)
        left, top = max(l,min(cx-size//2,r-size)), max(u,min(cy-size//2,b-size))
        rect = left, top, left+size, top+size
        # For a lost blob sample its old footprint, not unrelated background around it.
        if patch_only:
            gx, gy, gw, gh = rect[0], rect[1], size, size
        else:
            gw, gh = _clamp(round(obj.w*(r-l)/1000),1,r-l), _clamp(round(obj.h*(b-u)/1000),1,b-u)
            gx, gy = max(l,min(cx-gw//2,r-gw)), max(u,min(cy-gh//2,b-gh))
        grid = [frame.getpixel((gx + (2*i+1)*gw//6, gy + (2*j+1)*gh//6))
                for j in range(3) for i in range(3)]
        pair = Image.new('RGB', (size*2, size))
        for i, im in enumerate((before, frame)):
            pair.paste(im.crop(rect), (size*i, 0))
        note = (f'Controller check {t:.1f}->{el:.1f}s: {reason} at {x},{y}. '
                f'Fixed-site RGB {before.getpixel((cx,cy))}->{frame.getpixel((cx,cy))}. '
                f'Returns {prior[:55]!r}->{command[:55]!r}; SDK held at second frame {str(held)[:130]}. '
                f'Last image: same patch before | after. After RGB 3x3 over '
                f'{"patch" if patch_only else "old footprint"} row-major {grid}. '
                'Check motion, occlusion or colour change. '
                'If tracking failed, revise the detector from this evidence and keep working logic.')
        self.inspection = note, pair.resize((640,320), Image.NEAREST)
        if not patch_only:
            return self.inspection

    def blind(self, count=30):
        recent = list(self.trace)[-count:]
        return (len(recent)==count and bool(recent[0][0]) and
                all(cmd==recent[0][0] and seen and not any(seen.values()) for cmd,seen in recent))

    def status(self, el):
        """For the coach: running / paused, what each query found in the recent calls, what was sent."""
        if self.on:
            head = f'running for {el - self.t0:.0f} s ({self.n} calls)'
        else:
            recovery = 'CODE: keep resumes it'
            if self.stopped == 'frozen screen':
                recovery += ' once the screen changes'
            head = f'paused ({self.stopped}) after {self.n} calls; {recovery}'
        out = [head + f' (installed {self.t0:.1f}s)']
        if self.takeover is not None:
            out.append(f'First observed SDK input of this version at {self.takeover:.2f}s. Earlier progress belongs to the prior interval.')
        if self.receipts:
            rows = self.receipts
            n = sum(e.get('ack') == 'accepted' for e in rows)
            replaced = sum(bool(e.get('replaced')) for e in rows)
            out.append(f'{rows[0]["t"]:.1f}-{rows[-1]["t"]:.1f}s controller receipts by submit time: {n}/{len(rows)} SDK accepted, '
                       f'{replaced} marked replaced. Check the objective in NOW.')
        elif self.on and self.n:
            out.append('No new controller receipt in this review. A previous hold may continue.')
        if len(self.aim_samples) > 1:
            rows = self.aim_samples
            ts,ends,xs,ys,changes = zip(*rows)
            def spread(values):
                # Show repeated rows/columns even when the aim alternates with other targets.
                counts = _collections.Counter(v//10 for v in values)
                band,n = counts.most_common(1)[0]
                detail = f' ({n} in {band*10}..{band*10+9})' if 1<n<len(values) else ''
                return f'{min(values)}..{max(values)}'+detail
            out.append(f'{ts[0]:.2f}-{ends[-1]:.2f}s paired pointer inputs (0..999): x={spread(xs)}, '
                       f'y={spread(ys)}. Pixel under aim changed {sum(changes)}/{len(rows)}. '
                       'Verify the intended object vs UI or scenery in NOW. A stationary target may be valid.')
        if self.effects:
            # Compare the same query and command, never pool opposing actions or individual keys of chords.
            k, n = _collections.Counter(x[2:5] for x in self.effects).most_common(1)[0]
            if n > 1:
                group = [x for x in self.effects if x[2:5] == k]
                out.append(f'{group[0][0]:.1f}-{group[-1][1]:.1f}s {k[0]} after {k[1][:50]!r}'
                           f'{" (combined)" if k[2] else ""}: first match at same xy {sum(x[6] for x in group)}/{n}, '
                           f'old samples unchanged {sum(x[5] for x in group)}/{n}. Paired hits only, identity unverified.')
        if getattr(self, 'response_note', ''):
            out.append(self.response_note)
        if self.on and self.blind():
            out.append('30 identical commands with zero recorded blob hits. Check actual progress; repair targeting if stuck.')
        if getattr(self,'empty',None):
            line, names = self.empty
            lines = _ctl_lines(self.src)
            if 0 < line <= len(lines):
                out.append(f'Last return L{lines[line-1][0]}: raw hits but empty/None locals {names}. Check filters if unexpected.')
        if self.trace:
            hits, total = _collections.Counter(), _collections.Counter()
            for _, seen in self.trace:
                for q, k in seen.items():
                    total[q] += 1
                    hits[q] += k > 0
            recent = dict.fromkeys(q for _, seen in reversed(self.trace) for q in seen)
            for q in sorted(recent, key=lambda k:(k not in self.last_seen,k[0]!='me'))[:8]:
                name = (f's.find({q[1]}, tol={q[2]})' if q[0] == 'find' else 's.me()' if q[0] == 'me' else
                        f's.moving(tol={q[1]})')
                if len(q) == (4 if q[0]=='find' else 3):
                    name = name[:-1]+f', min_n={q[-1]})'
                last = self.last_seen.get(q)
                shown = (' '.join(f'{b!r} rgb({b.r},{b.g},{b.b})' for b in last[:4]) + (f' +{len(last) - 4}' if len(last) > 4 else '')
                         if last else 'nothing' if last is not None else 'not queried')
                out.append(f'  {name}: found something in {hits[q]} of the last {total[q]} calls; last call: {shown}')
            cmds = _collections.Counter(c for c, _ in self.trace)
            out.append(f'  Controller returns (last {len(self.trace)} calls, see Recent inputs for sends): '
                       + ', '.join(f'{(c or "(keep)")[:60]} x{k}' for c, k in cmds.most_common(4)))
        if self.err:
            out.append(f'  last error: {self.err}')
        return '\n'.join(out)


CTL_PLAN_EVERY_S = 6.0   # coach period while a controller plays
PROBE_OPEN_S = 3.2      # start-step candidates play freely this long into a game
MENU_SCREEN_RE = re.compile(r'title|main menu|start menu|pause menu|game menu|menu screen|on the menu|'
                            r'start screen|splash|press (any key|a key|space|enter|start)|'
                            r'click (to |on )?(start|play|begin|continue)|tap to (start|play)|'
                            r'play button|start button|game ?over|you (died|lose|lost)|try again|retry|'
                            r'continue\?|paused|level (complete|cleared|select)|stage clear|victory|'
                            r'you win|dialog|pop-?up|modal|enter (your )?name|loading', re.I)


def coach_reads_menu(notes):
    """The coach's latest SCREEN line names a screen that waits for a start / continue input."""
    screen = next((l for l in (notes or '').splitlines() if l.upper().startswith('SCREEN')), '')
    return bool(MENU_SCREEN_RE.search(screen))


PY_ANALYSIS = 'Python analysis only (no s): rgb(x,y) samples NOW; diff_regions() compares prior to NOW.'
TURN_MEMORY = ('mem is a game-long literal dict (32 KiB). Refresh stale keys after level changes. '
               'Reuse plain def helpers with source(name); pass changing data explicitly.')
LIVE_ANALYSIS = ('Python and control(s) share s.pixel, s.find, s.nearest, s.dist, s.moving, s.me and s.lead. '
                 'Probe NOW before installing when uncertain. Python s.t = game seconds, s.mem = game notes (mem, literal dict, 32 KiB). '
                 'rgb(x,y) and diff_regions() still work in analysis.')
CTL_SCOPE = ('In control(s) s.t starts at installation and s.mem starts empty. Reuse the tested expressions with fresh observations. '
             'No tool variables, helpers, imports or while. math and random are built in.')
CTL_COACH = '''For live call decide with mode=live and a plan, or use python. The fast player acts on PLAN until a controller takes over. Do not count your draft as an input.
Use short timed sequences for repeatable timing. Use s.n (zero-based call count) for sequences, s.t for seconds. Inside control(s), if s.applied (SDK command across the previous interval, else None), compare s.before_pixel(x,y) with s.pixel(x,y) to test a predicted effect before continuing. Movement can be unrelated. For changing targets use fresh observations. To take over, call python with only def control(s) then install(control) on its own line for immediate validation. Fenced CODE: remains available. It runs every 0.2s. Return one complete command string or dict, e.g. 'hold w+Mouse 610 340' or {'op':'hold','keys':['w'],'buttons':['left'],'xy':[610,340]}. Semicolons separate steps. A later command can replace unfinished steps. wait 100 releases. Empty string sends no new input; holds expire. DONE hands back. In decide, controller=keep preserves or resumes the controller, none stops it.
s.find((r,g,b),tol=30) gives largest blobs first. x,y center and w,h use 0..999, n sampled pixels (NOT w*h; inspect actual n before filtering), fill 0..1, rgb mean, static unchanged for 5s. s.moving() finds changes. s.nearest(blobs,x,y) may return None. s.dist(a,b) accepts points or blobs. s.lead(blob,0.2) predicts xy. s.me() is reliable only with a confirmed player track.
Choose who acts by phase. Let the fast player explore uncertain routes, read prompts and try short interactions. Automate predictable timing or a verified cue-to-action loop. Reassess after transitions.
Before changing code check the input time, expected local response and objective separately. A rejected draft never ran. A replaced sequence may have executed only a prefix. Count each timestamp once. Compare the labeled earlier frame to NOW. Ignore gains before takeover. Hits can be scenery. Check motion relative to landmarks, occlusion and color changes. Use COLOURS and s.pixel on NOW when uncertain. One miss, stillness or score change alone proves little. State the effect you expect in PLAN or a brief code comment. Next review, compare it with actual changes.
Probe example in python, replace x,y with your observed point on NOW:
    hue = s.pixel(x,y)
    hits = s.find(hue)
    p = s.nearest(hits,x,y)
    print(hue,len(hits),p,p.rgb if p else None)
Check the box against NOW. Reuse those expressions with the measured color and a current anchor. Avoid sampling a vacated point.
Alternatively, to check an entire draft in python, end your self-contained def control(s) with preview(control) on a separate unindented line instead of install(control). Check the returned command and hits. If correct, call install(control) alone next. No movement occurs during preview.
Examples of decisions (adapt to observations):
- Frequent matches stay fixed while the character moves. Recheck NOW with s.pixel, exclude scenery only if the target should move, then repair detection without rewriting working controls.
- Aim responds but travel stalls against terrain. Keep working aim if you can fix steering. If a new route needs visual exploration, hand back with a test:
decide arguments: {"mode":"live","controller":"none","plan":"Look for a reachable opening. Try a short move and check displacement relative to a landmark."}
- A moving target disappears briefly. Reacquire before giving up. Inside control(s), after deriving your own local values from observations (cue_ok, phase_ended, safe_cmd, cmd, recovery_time), a handoff pattern is:
    if phase_ended:
        return 'DONE'
    if cue_ok:
        s.mem['lost_since'] = None
        return cmd
    if s.mem.get('lost_since') is None:
        s.mem['lost_since'] = s.t
    if s.t - s.mem['lost_since'] > recovery_time:
        return 'DONE'
    return safe_cmd
Set recovery_time from observed gaps. Use only if the cue is essential. Define all locals yourself. If the cue is reliable and progress continues, use decide with controller=keep.
Opening hypotheses only. Use the supplied brief and controls first. Test one alternative at a time if repeated observations disagree:
* Follow prompts through tutorials, focus and start screens. Distinguish taps, holds and release. Hover, pointer movement and button presses can differ. Test a small movement if a stationary pointer stops working.
* Rhythm: identify lanes and the hit line visually. Estimate arrival from successive positions, check taps vs sustained notes and adjust from early/late judgments. In runners or tunnels watch closing gaps and speed changes.
* Shooting: test movement, aim and fire separately. Check auto-fire and camera motion. For avoidance predict crossings, not just nearest distance.
* Platforms: verify takeoff, landing and whether another jump needs release. After combat check for transitions or exits.
* Driving and sports: distinguish turning, sliding and lane changes. If stuck test braking or reversing when available. For aimed shots check drag direction, release and final resting point.
* Building and strategy: distinguish selection, placement and cost. Watch automatic waves before starting another. Check hover, selection and edge scrolling. Quiet clearing can be normal.
* Management: check production bottlenecks, tabs, upgrades and actual inventory or delivery. Passive income alone proves no purchase. Check consequences before resets.
* Cards and puzzles: verify both ends of a transfer after animations. Selection alone is not success. If the world waits for each decision consider turns, even without a grid.'''

# ---- timing / budget knobs ---------------------------------------------------------------------------
# reply timing and token limits live with the backend (MANAGER.timing)
def T(key):
    return MANAGER.timing[key]


TRAIL_HOLD_MS = 1600     # a final open-ended hold lasts this long (covers the next think time, then releases)
MAX_PROGRAM_MS = 5000
IMG_SIDE = 1024          # screenshot long side handed to the processor
FROZEN_EPS = 0.004       # mean |diff| (0..1) under which the screen counts as unchanged
BIG_CHANGE = 0.22        # scene change (level / game over / menu) -> re-plan
UNSTICK_AFTER = 6        # frozen replies before scripted probes are interleaved
GRID_OVERLAY = True      # faint 0-999 axis grid drawn on the screenshot (axis-grid grounding scaffold)

_COMMAND_AXES = 'Commands (coordinates are on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom'
_COMMAND_ROWS = '''; MS = milliseconds):
  click X Y               left click
  rclick X Y              right click
  clicks X Y N            N fast left clicks on one spot (N up to 40, about 16 per second)
  move X Y [MS]           move the pointer there (hover / aim), then wait MS
  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release
  scroll X Y DY           turn mouse wheel at X Y (DY>0 down, DY<0 up, e.g. 300 or -300)
  tap KEY [N]             press KEY once (or N times)
  hold KEYS [MS]          hold keys together for MS, join keys with + (example: hold ArrowRight+Space 400)
  hold KEYS+Mouse X Y [MS]  also hold the left mouse button with the pointer at X Y (aim and fire)
  wait MS                 do nothing
  clear                   clear pre-filled text in a focused input field (use before type)
  type TEXT               type letters
Keys: single characters (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace.'''

COMMANDS = _COMMAND_AXES + '; the faint magenta lines and labels mark every 100 units' + _COMMAND_ROWS + '''
Chain commands with ";" to make a short program that runs in order, e.g.
  hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight
  clicks 480 520 15; click 850 200
  hold w+Mouse 610 340 600; hold d+Mouse 650 330
Your program runs to its end (up to 1.5 s) before you are asked again; a final hold without MS keeps going until your next reply, about half a second later. So in fast action games write short programs (0.3-0.8 s) that end with an open hold; write a whole combo (move then jump, click then buy) when you need one; never pad with long waits.
In grid, puzzle and turn-based games each tap is one move and holding a key usually moves only once: use tap KEY N there.'''

SYSTEM_ACT = f'''You are an expert video-game player controlling a real-time browser game from screenshots. The game keeps running while you think, so act decisively and keep inputs going. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

How to play well:
- Follow the brief, the controls, and the NOTES from your coach.
- If a title, menu, pause, level-complete or game-over screen shows, get back into play: click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names (often Enter or Space).
- Click exactly on the centre of the buttons and targets you see.
- If recent inputs caused no visible change, do something different.
- The magenta grid lines are a coordinate aid, not part of the game.
When the cue in PLAN is visible, chain the timed steps with ; (up to 1.5 s). If the cue is absent or the next step depends on a new observation, take one action and look again.
Reply with ONE line of commands and nothing else.'''

SYSTEM_PLAN = f"""Maximize the best score within the remaining time. Evaluation keeps your peak across deaths and restarts, even if the HUD resets. Never idle to protect it. Restart promptly on confirmed game over if time remains. Learn from the brief, controls, screenshots and actual inputs. Find NOW by caption. Separate HUD, menus and animation from playable pieces. Verify a reset before retrying. A draft or a later action cannot explain an earlier change. Revise failed assumptions and keep verified rules across levels. Probe new elements briefly.

Coordinates use the current screenshot, 0..999 left to right and top to bottom.
Choose MODE from controls, objective and observed consequences. Use turns when each discrete input advances a decision, including keyboard moves. Use live when the world advances independently or timing matters, even on a grid. Menu animation is not evidence. Keep your mode unless actual gameplay contradicts it.

Use decide for a decision or python for computation and code. Never combine them in one reply. In decide, choose mode, then give a live plan or a turns act. Add screen, score or learned only when useful. Preserve verified rules and correct mistakes. Predict an observable outcome for a probe. Compute instead of guessing and print compact evidence. Legacy text fields still work."""
OPENING_MODE_PROMPT = """Does waiting cost playable time? A stationary start or waiting for a launch does not make continuous play turn-based. Read how the controls work AFTER launch. Prefer live for ongoing motion, production or timed waves even when building on a grid or between waves. The fast player can handle occasional choices without a controller. Prefer turns when the world waits for a deliberate move. Check brief, controls and actual changes, not menu animation. For decide use mode=live with plan or mode=turns with one act (click X Y, drag X Y X2 Y2 or tap KEY) or use the offered board tools. Use one safe probe if unclear."""

TURN_GUIDE = """For turns call decide with mode=turns and act set to one deliberate command (tap KEY, click X Y, drag X Y X2 Y2, wait MS) or use python. Verify one outcome before chaining moves. If there is no readable grid, use screen coordinates or keys."""
TURN_TOOLS = '''For a settled turns board, grid=(cols,rows); cell(c,r) gives center xy. Python planning has at most 16 CPU seconds per call, less near deadline. Test one transition before expensive search. Replay a solution and check the actual goal independently of the heuristic before submitting. On timeout keep a verified prefix or smaller subgoal. Use decide with act="cell c r" for one grid click, zero-based column then row. Separate multiple cells with semicolons (click X Y means screen coordinates, NOT cells). For computation call python with code only, e.g. print(moves[-1:]). Reuse saved definitions; recompute local variables on retry. Coordinates are (col,row), board[row][col] holds appearance labels, NOT values. Zero need not be empty. Distinct symbols may share an ID; check NOW. objects[id] gives cells, rgb, shape and relative rotation.
Actions: (c,r), (c,r,c2,r2) drag, or key name. history[i]=(command,before,after), moves[i]=action or None, changes(i) gives (col,row,old,new). A level change or reset may hide the last move.
{guide}
play([a]) probes once. play(path,step) calls step(board,action). For private states use play(path,step,start=state,render=to_board) where to_board(state) returns the visual ID matrix. For a confident short sequence call play(actions) directly (up to 8, stops on no change or suspected reset). For longer paths supply predictions; stops on mismatch. Printing a path does not play it.
For unpredictable outcomes use repeat(choose): choose(b) receives board (2D list of integer visual IDs, NOT the objects dict). Return one action or None to stop. Later moves have 1 CPU second each (aim below 0.3s), not the planning budget of up to 16s. You may return ranked key names [best,backup,...] (up to 8). If a key has no effect, the next ranked key is tried, or choose sees unchanged history once more. Check moves[-1] and changes() and avoid the ineffective key. Plain defs capture small literal constants. Each repeat takes a private copy of mem that persists across moves, e.g. mem['prev']=b. Mutable defaults and function attributes also persist. Store small literal data only. Changes in repeat stay private. Use play for verified paths.'''

TURN_SEARCH = '''Test before optimizing. Appearance or motion alone cannot establish an object's role. For an uncertain interaction that changes your plan, predict two competing outcomes and submit a short low-risk distinguishing trial NOW. Compare messages, counters and motion with a similar turn without the interaction. Revise or leave unresolved. Check a movement prediction on a fresh turn before committing a long route.
Choose by evidence: shortest path for fixed targets; for many choices under a budget use DP over progress, position and remaining resources, pruning dominated states. If outcomes vary, estimate possible replies from observations and use shallow expectimax (maximize expected return), replanning after each observation. Combine methods only when justified. Verify actual reward, not just arrival.
When search revisits states, cache pure values INSIDE choose for this move only. Include depth and all changing state in immutable keys. Never cache observations, random samples or side effects. Example after learning legal, advance and evaluate (immutable states, deterministic transitions):
def choose(b):
    from functools import lru_cache
    @lru_cache(4096)
    def value(state, depth):
        if depth <= 0: return evaluate(state)
        moves = list(legal(state))
        return max(value(advance(state,a),depth-1) for a in moves) if moves else evaluate(state)
    root = tuple(map(tuple,b))
    return max(legal(root), key=lambda a: value(advance(root,a),1), default=None)
repeat(choose)
For a deterministic puzzle, infer ONE short step(b,a) from the observed changes and visible pieces. It gets a fresh board. Return the resulting board or None if unknown. Define actions(b) for legal choices and goal(b) from the objective. Prefer built-in BFS on board directly. Submit a verified solution in the SAME call, not just print it:
bad = check_history(step)
if bad: print(bad[0], changes(bad[0][0]))
else:
    p = search(board, actions, step, goal)
    if p and p[0]: play(*p)
search returns (moves, predicted boards) up to 64 steps. Each move runs only after the previous prediction is checked. If a test contradicts a normal move, correct step first. Treat a reset or new level as a possible boundary: inspect bad before deciding which tests apply. If writing your own search, print a sample first action, legal successor count and visited count on failure. If only one state was visited, check action format before changing rules. If no path, test an unresolved interaction with one probe. Reuse and revise the model across levels.'''


SCREEN_REPEAT = """No grid. Use decide for one move. For visual trials use Python (planning up to 16 CPU seconds, less near deadline). repeat(choose) calls choose(None) first, then choose(last) after each accepted input settles. last has cmd, ack, start_frame, frame. Return one click (x,y), drag (x,y,x2,y2) in 0..999, or key name. Later calls get 1 CPU second each. Private mem persists within repeat. Print evidence and return None for Coach to inspect NOW.
Examples are alternatives. First set the named mem entries from this screen in the same Python call. Pick a stable indicator independent of the cursor. Set mem['noise'] to observed channel jitter on a stable patch. Predict a visible change, not just SDK acceptance.
1. Test a control. If the predicted indicator change is absent, revise the target once. Do not blindly retry or treat a color change as reward.
def probe(last):
    if last is None: return mem['first']
    p = mem['indicator']
    a,b = before_rgb(*p),rgb(*p)
    print(last['cmd'],a,b,diff_regions())
    if max(abs(i-j) for i,j in zip(a,b)) <= mem['noise'] and 'alternative' in mem:
        return mem.pop('alternative')
    return None
repeat(probe)
2. Chain only while a known visual cue matches. Set mem['steps'] to a short list of (action, check_point, expected_RGB) from prior trials. Use a measured tolerance for noisy colors.
def advance(last):
    steps = mem['steps']
    if last is not None:
        act,p,want = steps.pop(0)
        got = rgb(*p)
        old = before_rgb(*p)
        if max(abs(i-j) for i,j in zip(got,want)) > mem['noise'] or max(abs(i-j) for i,j in zip(old,want)) <= mem['noise']:
            print('Recheck',act,want,got,diff_regions())
            return None
    return steps[0][0] if steps else None
repeat(advance)"""


def _mode_guide(track):
    if track == 'live':
        return '\n'.join((LIVE_ANALYSIS, CTL_COACH, CTL_SCOPE, _COMMAND_AXES + _COMMAND_ROWS))
    planning = TURN_TOOLS.format(guide=TURN_SEARCH) if track == 'board' else SCREEN_REPEAT
    return '\n'.join((PY_ANALYSIS, TURN_MEMORY, 'Imports: collections (deque, Counter, defaultdict), heapq, itertools, math, copy, bisect, functools, statistics, random, fractions, decimal, cmath, numbers, re, string, time (monotonic/perf_counter only).', TURN_GUIDE, planning))


# ---- key normalisation -------------------------------------------------------------------------------
_ALIAS = {
    'space': 'Space', 'spacebar': 'Space', 'enter': 'Enter', 'return': 'Enter', 'esc': 'Escape',
    'escape': 'Escape', 'tab': 'Tab', 'shift': 'Shift', 'shiftleft': 'Shift', 'lshift': 'Shift',
    'ctrl': 'Control', 'control': 'Control', 'controlleft': 'Control', 'alt': 'Alt', 'backspace': 'Backspace',
    'delete': 'Delete', 'del': 'Delete', 'up': 'ArrowUp', 'arrowup': 'ArrowUp', 'uparrow': 'ArrowUp',
    'down': 'ArrowDown', 'arrowdown': 'ArrowDown', 'downarrow': 'ArrowDown', 'left': 'ArrowLeft',
    'arrowleft': 'ArrowLeft', 'leftarrow': 'ArrowLeft', 'right': 'ArrowRight', 'arrowright': 'ArrowRight',
    'rightarrow': 'ArrowRight', 'pageup': 'PageUp', 'pagedown': 'PageDown', 'home': 'Home', 'end': 'End',
    'insert': 'Insert', '↑': 'ArrowUp', '↓': 'ArrowDown', '←': 'ArrowLeft', '→': 'ArrowRight',
}
_LMB = {'mouse', 'lmb', 'mouseleft', 'leftmouse', 'leftclick', 'mouse1', 'leftbutton', 'lclick'}
_RMB = {'rmb', 'mouseright', 'rightmouse', 'rightclick', 'mouse2', 'rightbutton'}
_NUM = re.compile(r'^-?\d+(?:\.\d+)?$')


def norm_key(tok):
    t = tok.strip().strip('"\'`.,:[]{}()')
    literal = re.fullmatch(r'ascii([2-7][0-9a-f])', t, re.I)
    if literal:
        value = int(literal[1], 16)
        if value <= 0x7e:
            return normalize_key(chr(value))
        return None
    if t != '*':
        t = t.strip('*')
    if not t:
        return None
    low = t.lower()
    if low in _ALIAS:
        k = _ALIAS[low]
    elif len(t) == 1 and t.isascii() and t.isprintable():
        k = low if t.isalpha() else t
    elif low in NAMED_LOWER:
        k = NAMED_LOWER[low]
    elif re.fullmatch(r'f\d{1,2}', low):
        k = low.upper()
    elif re.fullmatch(r'key[a-z]', low):
        k = low[3]
    elif re.fullmatch(r'digit\d', low):
        k = low[5]
    else:
        return None
    if len(k)==1:
        return k if ' ' <= k <= '~' else None
    return NAMED_LOWER.get(k.lower()) if NAMED_KEYS else (k if k in _ALIAS.values() else None)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---- command language: parse -> ops -----------------------------------------------------------------
_VERBS = {'click', 'lclick', 'rclick', 'rightclick', 'dblclick', 'doubleclick', 'clicks', 'move', 'hover', 'aim',
          'drag', 'swipe', 'scroll', 'wheel', 'tap', 'press', 'key', 'hold', 'keys', 'wait', 'sleep', 'idle', 'clear', 'type', 'skip', 'noop'}


_LITERAL_TAP = re.compile(
    r"""(?im)(^|[;|][ \t]*)((?:tap|press|key)[ \t]+)(?:"([ -~])"|'([ -~])'|`([ -~])`|([!-~]))"""
    r"(?=(?:[ \t]+\d+)?[ \t]*(?:[;|]|$))"
)


def _command_line(line):
    line = re.sub(r'^[*-][ \t]+', '', line.strip())
    if line.startswith('**') and line.endswith('**'):
        line = line[2:-2].strip()
    if line.startswith('`') and line.endswith('`'):
        line = line[1:-1].strip()
    return line


def _pick_line(text):
    m = re.search(r'\bACT[ \t]*\*{0,2}[ \t]*(?::\*{0,2})[ \t]*([^\r\n]*)', text)
    if m and m.group(1).strip():
        return _command_line(m.group(1))
    for raw in text.splitlines():
        line = _command_line(raw)
        words = line.replace(';', ' ').split()
        if words and words[0].lower().rstrip(':') in _VERBS:
            return line
    return _command_line(text.splitlines()[0]) if text.strip() else ''


def parse_program(text):
    ops = []
    line = _LITERAL_TAP.sub(
        lambda m: m[1] + m[2] + f'ascii{ord(next(c for c in m.groups()[2:] if c is not None)):02x}',
        _pick_line(text),
    )
    for part in re.split(r'[;|]', line):
        keyboard = re.match(r'^\s*(?:tap|press|key|hold|keys)\b', part, re.I)
        # In keyboard commands, a bare "=" (including in a chord) is a key.
        separators = r'[,()]|(?<=\w)=|=(?=\w)' if keyboard else r'[,()=]'
        toks = re.sub(separators, ' ', part).split()
        if not toks:
            continue
        verb = toks[0].lower().rstrip(':')
        args = toks[1:]
        if (verb in ('hold','keys') and len(args)>=3 and _NUM.fullmatch(args[1])
                and any(k.lower() in _LMB | _RMB for k in args[0].split('+'))):
            y, plus, extra = args[2].partition('+')
            if plus and _NUM.fullmatch(y) and all(norm_key(k) for k in extra.split('+')):
                args[0] += '+'+extra
                args[2] = y
        if keyboard:
            # A chord is one token. Only immediately following numbers are parameters.
            if not args:
                continue
            if (args[0].lower() == 'a' and len(args) > 1 and not _NUM.match(args[1])
                    and args[1].lower() != 'to'):
                continue  # "press a button" does not name the A key
            for i in range(1, len(args)):
                if not _NUM.match(args[i]):
                    args = args[:i]
                    break
        if verb in ('hold', 'keys') and args[0] in '0123456789' and len(args[0]) == 1:
            args[0] = f'ascii{ord(args[0]):02x}'
        nums = [float(a) for a in args if _NUM.match(a)]
        words = [a for a in args if not _NUM.match(a)]
        xy = lambda i=0: (_clamp(int(nums[i]), 0, 999), _clamp(int(nums[i + 1]), 0, 999))
        try:
            if verb in ('click', 'lclick') and len(nums) >= 2:
                ops.append({'op': 'click', 'xy': xy(), 'b': 'left'})
            elif verb in ('rclick', 'rightclick') and len(nums) >= 2:
                ops.append({'op': 'click', 'xy': xy(), 'b': 'right'})
            elif verb in ('dblclick', 'doubleclick') and len(nums) >= 2:
                ops.append({'op': 'clicks', 'xy': xy(), 'n': 2})
            elif verb == 'clicks' and len(nums) >= 2:
                n = int(nums[2]) if len(nums) >= 3 else 10
                ops.append({'op': 'clicks', 'xy': xy(), 'n': _clamp(n, 1, 40)})
            elif verb in ('move', 'hover', 'aim') and len(nums) >= 2:
                ms = int(nums[2]) if len(nums) >= 3 else 0
                ops.append({'op': 'move', 'xy': xy(), 'ms': _clamp(ms, 0, 3000)})
            elif verb in ('drag', 'swipe') and len(nums) >= 4:
                ops.append({'op': 'drag', 'xy': xy(0), 'xy2': xy(2)})
            elif verb in ('scroll', 'wheel') and len(nums) >= 3:
                dy = int(_clamp(int(nums[2]), -2000, 2000))
                if dy != 0:
                    ops.append({'op': 'scroll', 'xy': xy(0), 'dy': dy})
            elif verb in ('tap', 'press', 'key'):
                if args and len(args[0]) == 1 and args[0] in '0123456789':
                    keys = [args[0]]
                    counts = nums[1:]
                else:
                    keys = [norm_key(k) for w in words for k in w.split('+')]
                    if not all(keys):
                        continue
                    counts = nums
                if len(keys) == 1:
                    n = _clamp(int(counts[0]), 1, 20) if counts else 1
                    ops.append({'op': 'tap', 'key': keys[0], 'n': n})
                elif keys:
                    ops.append({'op': 'hold', 'keys': keys, 'buttons': [], 'xy': None, 'ms': 120})
            elif verb in ('hold', 'keys') or (verb not in _VERBS and norm_key(toks[0]) and len(toks[0]) > 1):
                if verb not in ('hold', 'keys'):
                    if words:
                        continue  # bare key shorthand accepts numbers only
                    words = [toks[0]]
                keys, buttons = [], []
                for w in words:
                    if w.startswith('+') and w[1:].lower() in _LMB | _RMB and len(nums) >= 2:
                        w = w[1:]  # Empty movement prefix, mouse button only.
                    for k in w.split('+'):
                        lk = k.lower().strip()
                        if lk in _LMB:
                            buttons.append('left')
                        elif lk in _RMB:
                            buttons.append('right')
                        else:
                            nk = norm_key(k)
                            if not nk:
                                raise ValueError('invalid key in chord')
                            if nk not in keys:
                                keys.append(nk)
                pos, ms = None, None
                if len(nums) >= 3:
                    pos, ms = xy(), int(nums[2])
                elif len(nums) == 2:
                    pos = xy()
                elif len(nums) == 1:
                    ms = int(nums[0])
                if keys or buttons:
                    ops.append({'op': 'hold', 'keys': keys, 'buttons': sorted(set(buttons)), 'xy': pos,
                                'ms': None if ms is None else _clamp(ms, 0, 3000)})
            elif verb in ('wait', 'sleep', 'idle'):
                ops.append({'op': 'wait', 'ms': _clamp(int(nums[0]) if nums else 300, 0, 3000)})
            elif verb == 'clear':
                ops.append({'op': 'clear'})
            elif verb == 'type':
                txt = part.split(None, 1)[1].strip().strip('"\'') if len(part.split(None, 1)) > 1 else ''
                if txt:
                    ops.append({'op': 'type', 'text': txt[:30]})
            elif verb in ('skip', 'noop'):
                ops.append({'op': 'wait', 'ms': 300})
        except (ValueError, IndexError):
            continue
        if len(ops) >= 12:
            break
    return ops


def fmt_program(ops):
    out = []
    for o in ops:
        k = o['op']
        if k == 'click':
            out.append(f"{'click' if o['b'] == 'left' else 'rclick'} {o['xy'][0]} {o['xy'][1]}")
        elif k == 'clicks':
            out.append(f"clicks {o['xy'][0]} {o['xy'][1]} {o['n']}")
        elif k == 'move':
            out.append(f"move {o['xy'][0]} {o['xy'][1]}" + (f" {o['ms']}" if o['ms'] else ''))
        elif k == 'drag':
            out.append(f"drag {o['xy'][0]} {o['xy'][1]} {o['xy2'][0]} {o['xy2'][1]}")
        elif k == 'scroll':
            out.append(f"scroll {o['xy'][0]} {o['xy'][1]} {o['dy']}")
        elif k == 'clear':
            out.append("clear")
        elif k == 'tap':
            out.append(f"tap {o['key']}" + (f" {o['n']}" if o['n'] > 1 else ''))
        elif k == 'hold':
            ks = '+'.join(o['keys'] + [{'left':'Mouse','right':'RMB'}[b] for b in o['buttons']])
            s = f"hold {ks}"
            if o['xy']:
                s += f" {o['xy'][0]} {o['xy'][1]}"
            if o['ms'] is not None:
                s += f" {o['ms']}"
            out.append(s)
        elif k == 'wait':
            out.append(f"wait {o['ms']}")
        elif k == 'type':
            out.append(f"type {o['text']}")
    return '; '.join(out)


# ---- tool schemas (read at runtime, so compiled actions respect the harness' bounds) -----------------
def _as_dict(t):
    if isinstance(t, dict):
        return t
    if hasattr(t, 'model_dump'):
        return t.model_dump()
    if dataclasses.is_dataclass(t):
        return dataclasses.asdict(t)
    return dict(getattr(t, '__dict__', {}))


class ToolTable:
    def __init__(self, tools):
        self.schemas = {}
        for t in tools or []:
            d = _as_dict(t)
            name = d.get('name') or getattr(t, 'name', None)
            schema = d.get('parameters') or d.get('input_schema') or d.get('schema') or d.get('params') or {}
            if name:
                self.schemas[str(name)] = schema if isinstance(schema, dict) else {}
        self.has = lambda n: (not self.schemas) or n in self.schemas
        seq = self.schemas.get('sequence', {})
        steps = (seq.get('properties') or {}).get('steps') or {}
        items = steps.get('items') or {}
        self.step_fields = set((items.get('properties') or {}).keys())
        self.max_steps = int(steps.get('maxItems') or 200)
        dur = (items.get('properties') or {}).get('duration_ms') or {}
        self.max_dur = int(dur.get('maximum') or 10000)

    def props(self, name):
        return set(((self.schemas.get(name) or {}).get('properties') or {}).keys())


# ---- compile ops -> Action -----------------------------------------------------------------------------
def _target_vacated(before, now, xy):
    def patch(im, x, y):
        a, b = round(x*im.width/999), round(y*im.height/999)
        return np.asarray(im.crop((a-16,b-16,a+16,b+16)).convert("L"), np.int16)
    # Only question a formerly distinct target that faded into a flat patch.
    # A new object arriving at a planned destination is a reason to continue.
    a, b = (patch(im, *xy) for im in (before, now))
    return a.std() > 12 and b.std() <= 12 and np.abs(a-b).mean() > 16


def _turn_batch(ops, table, seq):
    """Bound by BOTH step slots and duration, never split an input gesture."""
    if not seq or not table.has('sequence') or ops[0]['op'] == 'scroll':
        return ops[:1], ops[1:] or None
    nsteps = 1  # reserve final release
    ms = 0
    batch = []
    contact = False
    for i, op in enumerate(ops):
        if op['op'] in ('click', 'clicks', 'drag'):
            if contact:
                break  # inspect the next target after release, never split a gesture
            contact = True
        if op['op'] == 'scroll':
            break
        if op['op'] == 'hold' and op['ms'] is None and i+1 < len(ops):
            op = dict(op, ms=300)
        # Use the existing compiler on one op, independent of the SDK cap.
        probe = Compiler(1000, 1000, _TURN_COST, None)
        steps = probe.sequence([op]).params['steps'][:-1]
        cost = sum(s['duration_ms'] for s in steps)
        if nsteps+len(steps)>table.max_steps or ms+cost>MAX_PROGRAM_MS:
            break
        batch.append(op)
        nsteps += len(steps)
        ms += cost
    return batch, ops[len(batch):] or None

_TURN_COST = ToolTable([])


class Compiler:
    def __init__(self, W, H, table, pointer, box=None):
        self.W, self.H, self.t = W, H, table
        self.box = box or (0, 0, W, H)      # the 0-999 grid covers this box (the game area the model sees)
        px, py = pointer if pointer else (W // 2, H // 2)
        self.px, self.py = int(_clamp(px, 0, max(0, W - 1))), int(_clamp(py, 0, max(0, H - 1)))
        self.sent = 0  # Number of operations represented in the SDK request.
        self.committed_ms = 0               # timed part of the last compiled program (not its open-ended hold)

    def pix(self, xy):
        x0, y0, x1, y1 = self.box
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        rx = int(round(x0 + xy[0] * (bw - 1) / 999))
        ry = int(round(y0 + xy[1] * (bh - 1) / 999))
        return (int(_clamp(rx, 0, max(0, self.W - 1))), int(_clamp(ry, 0, max(0, self.H - 1))))

    def single(self, o):
        """One op as a plain tool, when that is enough (fewer moving parts, never refused for length)."""
        t = self.t
        if o['op'] == 'click' and t.has('click'):
            x, y = self.pix(o['xy'])
            p = {'x': x, 'y': y}
            if o['b'] != 'left':
                if 'button' not in t.props('click'):
                    return None
                p['button'] = o['b']
            self.px, self.py = x, y
            return Action('click', p)
        if o['op'] == 'tap' and o['n'] == 1 and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'move' and not o['ms'] and t.has('move'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('move', {'x': x, 'y': y})
        if o['op'] == 'drag' and t.has('drag'):
            props = t.props('drag')
            (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
            if {'x', 'y', 'x2', 'y2'} <= props:
                self.px, self.py = x2, y2
                return Action('drag', {'x': x1, 'y': y1, 'x2': x2, 'y2': y2})
            if {'x1', 'y1', 'x2', 'y2'} <= props:
                self.px, self.py = x2, y2
                return Action('drag', {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
        if o['op'] == 'scroll' and t.has('scroll'):
            props = t.props('scroll')
            req = set((t.schemas.get('scroll') or {}).get('required') or ())
            x, y = self.pix(o['xy'])
            p = {}
            if not props or 'x' in props:
                p['x'], p['y'] = x, y
            if not props or 'delta_y' in props:
                p['delta_y'] = int(o['dy'])
            elif 'dy' in props:
                p['dy'] = int(o['dy'])
            if 'delta_x' in req:
                p['delta_x'] = 0
            elif 'dx' in req:
                p['dx'] = 0
            if p:
                self.px, self.py = x, y
                return Action('scroll', p)
        return None

    def sequence(self, ops):
        steps, total, open_ms = [], 0, 0
        cap = max(4, self.t.max_steps) - 1

        def add(keys, buttons, ms, pos=None):
            nonlocal total
            if len(steps) >= cap:
                return
            if pos is not None:
                self.px, self.py = pos
            ms = int(_clamp(ms, 0, self.t.max_dur))
            steps.append({'keys': list(keys), 'buttons': list(buttons), 'x': self.px, 'y': self.py,
                          'duration_ms': ms})
            total += ms

        for i, o in enumerate(ops):
            if total >= MAX_PROGRAM_MS or len(steps) >= cap:
                break
            self.sent = i + 1
            last = i == len(ops) - 1
            k = o['op']
            if k == 'click':
                xy = self.pix(o['xy'])
                # At 20 Hz, separate release from the next pointer move without extending the click.
                apart = not last and ops[i+1]['op'] == 'click' and self.pix(ops[i+1]['xy']) != xy
                add([], [], 10 if apart else 20, xy)
                add([], [o['b']], 50)
                add([], [], 50 if apart else 40)
            elif k == 'clicks':
                add([], [], 20, self.pix(o['xy']))
                for _ in range(o['n']):
                    add([], ['left'], 30); add([], [], 30)
            elif k == 'move':
                add([], [], max(40, o['ms']), self.pix(o['xy']))
            elif k == 'drag':
                (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
                add([], [], 30, (x1, y1)); add([], ['left'], 60, (x1, y1))
                for j in range(1, 7):
                    add([], ['left'], 30, (x1 + (x2 - x1) * j // 6, y1 + (y2 - y1) * j // 6))
                add([], ['left'], 60, (x2, y2)); add([], [], 30)
            elif k == 'tap':
                for _ in range(o['n']):
                    add([o['key']], [], 70); add([], [], 40)
            elif k == 'hold':
                ms = o['ms'] if o['ms'] is not None else (TRAIL_HOLD_MS if last else 300)
                if last and o['ms'] is None:
                    open_ms = ms                  # runs until the next reply: not part of the committed time
                add(o['keys'], o['buttons'], ms, self.pix(o['xy']) if o['xy'] else None)
            elif k == 'wait':
                add([], [], o['ms'])
            elif k == 'scroll':
                add([], [], 30, self.pix(o['xy']))
                skey = 'PageDown' if o['dy'] >= 0 else 'PageUp'
                if not NAMED_KEYS or skey in NAMED_KEYS:
                    add([skey], [], 60); add([], [], 30)
            elif k == 'clear':
                ctrl = 'Control' if (not NAMED_KEYS or 'Control' in NAMED_KEYS) else None
                bs = 'Backspace' if (not NAMED_KEYS or 'Backspace' in NAMED_KEYS) else None
                if ctrl and bs:
                    add([ctrl, 'a'], [], 45); add([], [], 20); add([bs], [], 45); add([], [], 20)
                if bs:
                    for _ in range(8):
                        add([bs], [], 25); add([], [], 15)
            elif k == 'type':
                for ch in o['text']:
                    key = 'Space' if ch == ' ' else (ch.lower() if ch.isalpha() else ch)
                    add([key], [], 50); add([], [], 30)
        steps.append({'keys': [], 'buttons': [], 'x': self.px, 'y': self.py, 'duration_ms': 0})  # release all
        self.committed_ms = max(0, total - open_ms)
        if self.t.step_fields:
            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]
        return Action('sequence', {'steps': steps})

    def fallback(self, o):
        """Without `sequence`: the first op as the closest single tool."""
        a = self.single(o)
        if a is not None:
            return a
        t = self.t
        if o['op'] in ('click', 'clicks') and t.has('click'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('click', {'x': x, 'y': y})
        if o['op'] == 'tap' and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'hold' and o['keys']:
            props = t.props('hold_keys')
            if 'hold_keys' in t.schemas and 'keys' in props:
                p = {'keys': o['keys']}
                for name in ('duration_ms', 'ms', 'duration'):
                    if name in props:
                        p[name] = o['ms'] if o['ms'] is not None else TRAIL_HOLD_MS
                return Action('hold_keys', p)
            if t.has('press_key'):
                return Action('press_key', {'key': o['keys'][0]})
        if o['op'] == 'hold' and o['xy'] and t.has('click'):
            x, y = self.pix(o['xy'])
            return Action('click', {'x': x, 'y': y})
        return Action('skip')

    def compile(self, ops, use_sequence):
        self.sent = 0
        if not ops:
            return Action('skip')
        # A wheel event is a standalone SDK request. Never reorder it ahead of earlier input.
        end = next((i for i,o in enumerate(ops) if o['op'] == 'scroll'), len(ops))
        if not end or not use_sequence or not self.t.has('sequence'):
            action = self.fallback(ops[0])
            self.sent = int(action.tool != 'skip')
            return action
        if end == 1 and ops[0]['op'] != 'drag':  # Keep the existing timed sequence when available.
            a = self.single(ops[0])
            if a is not None:
                self.sent = 1
                return a
        if end < len(ops) and ops[end-1]['op'] == 'hold' and ops[end-1]['ms'] is None:
            ops = ops[:end-1] + [dict(ops[end-1], ms=300)]
        return self.sequence(ops[:end])


# ---- perception scaffolds ------------------------------------------------------------------------------
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


_GRID_CACHE = {}


def _line_board(im):
    """Fit a shared square pitch; require repeated support on both axes."""
    a=im
    if min(a.shape[:2])<120:return
    axes=[]
    for b in (a,a.transpose(1,0,2)):
        gray=b[::max(1,len(b)//96),:,1].astype(np.int16)
        sig=np.r_[0.,(np.abs(np.diff(gray,axis=1))>10).mean(0)]
        v=np.maximum(0,sig-np.convolve(sig,np.ones(9)/9,'same'))
        power=v@v
        if power<.05:return
        ac=np.correlate(v,v,'full')[len(v)-1:]/power
        axes.append((sig,v,ac))
    n=min(240,min(a.shape[:2])//4)
    ac=axes[0][2][:n]*axes[1][2][:n]
    k=20+int(np.argmax(ac[20:]))
    if ac[k]<.045:return
    def fit(sig,v,p):
        offsets=np.arange(round(p))[:,None]
        seq=np.arange(int(len(v)/p)+1)
        loc=np.rint(offsets+p*seq).astype(int)
        vals=np.where(loc<len(v),v[loc.clip(max=len(v)-1)],0)
        cost=vals.sum(1)
        j=cost.argmax()
        return cost[j],j,vals[j]
    candidates=[k/i+d/20 for i in (1,2,3) if k/i>=19 for d in range(-10,11)]
    def merit(p):
        return p*fit(*axes[0][:2],p)[0]*fit(*axes[1][:2],p)[0]
    p=max(candidates,key=merit)
    # Sparse, borderless tiled scenes may have no continuous outer line. Require
    # independent support on both axes and an integral span between outer edges.
    sparse = []
    for sig,_,_ in axes:
        edges=np.flatnonzero(sig>.20)
        if len(edges)<2:
            break
        lo,hi = edges[0],edges[-1]
        count = round((hi-lo)/p)
        if count<6 or abs(hi-lo-count*p)>p*.08:
            break
        lines = np.linspace(lo,hi,count+1)
        if np.mean([max(sig[max(0,round(x)-1):round(x)+2])>.15 for x in lines])<.65:
            break
        sparse.append(tuple(lines))
    def centered(pairs, pitch):
        return all(abs(e[0]+e[-1]-len(sig))<pitch*.5 for e,(sig,_,_) in zip(pairs,axes))
    if len(sparse)==2 and any(sig.max()<.6 for sig,_,_ in axes) and centered(sparse,p):
        return tuple(sparse)
    # In textured tiles a repeated detail can outscore the true pitch.
    # Require two strong borders per axis and support at one and two periods.
    edges = [np.flatnonzero(sig>.6) for sig,_,_ in axes]
    if all(len(e)>=2 for e in edges):
        spans = np.array([e[-1]-e[0] for e in edges])
        for j in np.argsort(ac[40:])[::-1][:3]+40:
            counts = np.rint(spans/(j/2)).astype(int)
            if min(counts)<6 or max(counts)>48 or ac[j]<.15:
                continue
            pitch = spans/counts
            if (np.ptp(pitch)<.2 and abs(pitch.mean()*2-j)<.5 and ac[round(pitch.mean())]>.1
                    and centered(edges,pitch.mean())):
                return tuple(tuple(np.linspace(e[0],e[-1],n+1)) for e,n in zip(edges,counts))
    result=[]
    for sig,v,_ in axes:
        score,j,z=fit(sig,v,p)
        good=np.flatnonzero(z>max(.035,.25*np.quantile(z,.9)))
        if len(good)<5 or len(good)<.6*(good[-1]-good[0]+1):return
        lo,hi=good[0],good[-1]
        lines=j+p*np.arange(lo,hi+1)
        inner=np.array([np.mean(sig[round(x)+3:round(y)-2]) for x,y in zip(lines,lines[1:])])
        lim=max(.03,3*np.median(inner))
        lines=lines[int(inner[0]>lim):len(lines)-int(inner[-1]>lim)]
        if len(lines)<5:return
        # Snap to the outside borders, including the dark part of a textured edge cell.
        if np.median(inner) > .05:
            edges=np.flatnonzero(sig > .6)
            if len(edges)<2:return
            bounds=edges[0],edges[-1]
            if max(abs(x-y) for x,y in zip(bounds, (lines[0],lines[-1])))>p*1.25:return
            n=round((bounds[1]-bounds[0])/p)
            if abs(bounds[1]-bounds[0]-n*p)>p*.15:return
            lines=np.linspace(*bounds,n+1)
        def strength(x):
            return max(sig[max(0,round(x)-3):round(x)+4])
        if min(strength(lines[0]), strength(lines[-1])) < .25:return
        # A panel separator as strong as the outer frame makes the origin ambiguous.
        if any(strength(lines[i]) >= .95 * strength(lines[j]) for i,j in ((1,0),(-2,-1))):
            return
        result.append(tuple(lines))
    return tuple(result)


def _find_flat_board(arr: np.ndarray) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None]:
    h, w, _ = arr.shape
    s = 4
    small = arr[::s, ::s, :]
    sh, sw, _ = small.shape
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    q = (small // 16).astype(np.int32)
    keys = q[:, :, 0] * 256 + q[:, :, 1] * 16 + q[:, :, 2]
    vals, cnts = np.unique(keys, return_counts=True)
    for idx in np.argsort(-cnts)[:8]:
        if cnts[idx] < sh * sw * 0.12 or cnts[idx] > sh * sw * 0.85:
            continue
        k = int(vals[idx])
        c_est = np.array([(k // 256) * 16 + 8, ((k // 16) % 16) * 16 + 8, (k % 16) * 16 + 8], dtype=np.float32)
        if np.abs(c_est - bg).max() < 16:
            continue
        mask = np.abs(small.astype(np.float32) - c_est).max(axis=2) <= 18
        ys, xs = np.where(mask)
        if len(xs) < 100:
            continue
        x0, x1 = int(np.percentile(xs, 1)), int(np.percentile(xs, 99))
        y0, y1 = int(np.percentile(ys, 1)), int(np.percentile(ys, 99))
        if (x1 - x0 + 1) < sw * 0.25 or (y1 - y0 + 1) < sh * 0.25:
            continue
        sub_m = mask[y0:y1 + 1, x0:x1 + 1]
        ry = np.where(sub_m.mean(axis=1) >= 0.40)[0]
        rx = np.where(sub_m.mean(axis=0) >= 0.40)[0]
        if len(rx) < 20 or len(ry) < 20:
            continue
        bx0, bx1 = (x0 + int(rx[0])) * s, min(w, (x0 + int(rx[-1]) + 1) * s)
        by0, by1 = (y0 + int(ry[0])) * s, min(h, (y0 + int(ry[-1]) + 1) * s)
        sub_full = arr[by0:by1:2, bx0:bx1:2]
        m_full = np.abs(sub_full.astype(np.float32) - c_est).max(axis=2) <= 20
        if m_full.mean() < 0.45:
            continue
        bcol = np.median(sub_full[m_full], axis=0).astype(np.float32)
        # Re-tighten strictly (tol=8) to exclude 3D bottom drop-shadow strips
        strict = np.abs(sub_full.astype(np.float32) - bcol).max(axis=2) <= 8
        ry2 = np.where(strict.mean(axis=1) >= 0.45)[0]
        rx2 = np.where(strict.mean(axis=0) >= 0.45)[0]
        if len(rx2) < 40 or len(ry2) < 40:
            continue
        return (bx0 + 2*int(rx2[0]), by0 + 2*int(ry2[0]), bx0 + 2*int(rx2[-1]) + 2, by0 + 2*int(ry2[-1]) + 2), bcol
    return None, None


def _connected_blobs(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    h, w = mask.shape
    vis = np.zeros((h, w), dtype=bool)
    blobs = []
    ys, xs = np.where(mask)
    for y, x in zip(ys, xs):
        yi, xi = int(y), int(x)
        if vis[yi, xi]:
            continue
        q = deque([(yi, xi)])
        vis[yi, xi] = True
        x0 = x1 = xi
        y0 = y1 = yi
        area = 0
        while q:
            cy, cx = q.popleft()
            area += 1
            if cx < x0: x0 = cx
            if cx > x1: x1 = cx
            if cy < y0: y0 = cy
            if cy > y1: y1 = cy
            if cy > 0 and mask[cy - 1, cx] and not vis[cy - 1, cx]:
                vis[cy - 1, cx] = True; q.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not vis[cy + 1, cx]:
                vis[cy + 1, cx] = True; q.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not vis[cy, cx - 1]:
                vis[cy, cx - 1] = True; q.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not vis[cy, cx + 1]:
                vis[cy, cx + 1] = True; q.append((cy, cx + 1))
        blobs.append((x0, y0, x1 + 1, y1 + 1, area))
    return blobs


def _detect_implicit_board_grid(arr: np.ndarray):
    """Detect implicit N x M grid on flat-coloured boards.
    Handles touching/merged adjacent blocks by splitting blobs into single-tile units via median minor dimension."""
    box, bcol = _find_flat_board(arr)
    if box is None or bcol is None:
        return None
    bx0, by0, bx1, by1 = box
    bw, bh = bx1 - bx0, by1 - by0
    # A bounding box around the sky/background is not a bounded play surface.
    pad = max(4, min(bw, bh)//40)
    outside = [arr[by0:by1:4, x] for x in (max(0,bx0-pad), min(arr.shape[1]-1,bx1+pad))
               if x < bx0 or x >= bx1]
    outside += [arr[y, bx0:bx1:4] for y in (max(0,by0-pad), min(arr.shape[0]-1,by1+pad))
                if y < by0 or y >= by1]
    if sum((np.abs(strip-bcol).max(1) <= 22).mean() > .35 for strip in outside) >= 2:
        return None
    sub = arr[by0:by1, bx0:bx1]
    s = 4
    fg = np.abs(sub[::s, ::s].astype(np.float32) - bcol).max(axis=2) > 22
    fg[:1, :] = fg[-1:, :] = fg[:, :1] = fg[:, -1:] = False
    blobs = _connected_blobs(fg)
    raw = []
    for x0, y0, x1, y1, area in blobs:
        tw, th = (x1 - x0) * s, (y1 - y0) * s
        fill = area / max(1, (x1 - x0) * (y1 - y0))
        if tw >= 24 and th >= 24 and tw <= bw * 0.75 and th <= bh * 0.75 and fill >= 0.55:
            raw.append((x0 * s, y0 * s, x1 * s, y1 * s, tw, th, fill))
    if not raw:
        return None
    # Single-tile candidates (roughly square); if some blocks touch (2x1), minor side still reveals unit tile size
    singles = [r for r in raw if max(r[4], r[5]) / max(1, min(r[4], r[5])) <= 1.35 and r[4] <= bw * 0.45 and r[5] <= bh * 0.45 and r[6] >= 0.65]
    if singles:
        unit = float(np.median([min(r[4], r[5]) for r in singles]))
    else:
        unit = float(np.median([min(r[4], r[5]) for r in raw]))
    # Keep single tiles matching unit size (within 25%) + verify touching multi-tile blobs are integer multiples
    tiles = [r for r in singles if abs(min(r[4], r[5]) - unit) <= unit * 0.25]
    # Also decompose clean 2x1 / 1x2 / 3x1 touching strips into virtual tile centres if needed
    pts = [((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5) for r in tiles]
    for r in raw:
        if r in tiles:
            continue
        x0, y0, x1, y1, tw, th, fill = r
        nx_m = int(round(tw / (unit * 1.12)))
        ny_m = int(round(th / (unit * 1.12)))
        if 1 <= nx_m <= 4 and 1 <= ny_m <= 4 and (nx_m > 1 or ny_m > 1) and fill >= 0.60:
            if abs(tw / nx_m - unit) <= unit * 0.35 and abs(th / ny_m - unit) <= unit * 0.35:
                for ix in range(nx_m):
                    for iy in range(ny_m):
                        pts.append((x0 + (ix + 0.5) * tw / nx_m, y0 + (iy + 0.5) * th / ny_m))

    is_sq = 0.95 <= bw / max(1, bh) <= 1.05
    min_pts = 2 if is_sq else 3
    if len(pts) < min_pts or len(tiles) < 1:
        return None
    max_err = 0.10 if len(pts) == 2 else 0.14
    cxs = np.array([p[0] for p in pts], dtype=np.float64)
    cys = np.array([p[1] for p in pts], dtype=np.float64)

    best = None
    for cols in range(3, 17):
        dx = bw / cols
        if dx < unit * 0.95 or dx > unit * 1.50:
            continue
        err_x = float(np.abs((cxs / dx - 0.5) - np.round(cxs / dx - 0.5)).max())
        if err_x > max_err:
            continue
        for rows in ([cols] if is_sq else range(3, 17)):
            dy = bh / rows
            if dy < unit * 0.95 or dy > unit * 1.50 or max(dx, dy) / min(dx, dy) > 1.25:
                continue
            err_y = float(np.abs((cys / dy - 0.5) - np.round(cys / dy - 0.5)).max())
            if err_y > max_err:
                continue
            cells = {(int(round(cx / dx - 0.5)), int(round(cy / dy - 0.5))) for cx, cy in zip(cxs, cys)}
            if len(cells) != len(pts):
                continue
            score = err_x + err_y
            if best is None or score < best[0]:
                best = (score, cols, rows, dx, dy, err_x, err_y)
    if best is None:
        return None
    _, cols, rows, dx, dy, err_x, err_y = best
    return tuple(np.linspace(bx0, bx1, cols+1)), tuple(np.linspace(by0, by1, rows+1))


def _tile_lattice(a):
    """Regular, separated tiles on a borderless uniform page. Reject sparse or uneven UI."""
    small = a[::3,::3].astype(np.int16)
    rim = np.concatenate((small[0],small[-1],small[:,0],small[:,-1]))
    bg = rim[0]
    if (np.abs(rim-bg).max(1)>12).mean()>.02:
        return None
    mask = np.abs(small-bg).max(2)>32
    axes = []
    for dim in (0,1):
        edges = np.flatnonzero(np.diff(np.pad(mask.any(axis=dim).astype(int),1)))
        if not 6<=len(edges)<=32:
            return None
        left,right = edges[::2],edges[1::2]
        mid = (left+right)*1.5
        pitch = (mid[-1]-mid[0])/(len(mid)-1)
        if pitch<22 or np.max(abs(np.diff(mid)-pitch))>pitch*.07 or not np.all(
                (3*(right-left)>.72*pitch) & (3*(right-left)<pitch)):
            return None
        lines = mid[0]+(np.arange(len(mid)+1)-.5)*pitch
        if lines[0]<0 or lines[-1]>a.shape[1-dim]:
            return None
        axes.append(lines)
    xs,ys = axes
    dx,dy = xs[1]-xs[0],ys[1]-ys[0]
    if abs(dx-dy)>.12*dx:
        return None
    fill = [mask[round(y/3):round((y+dy)/3),round(x/3):round((x+dx)/3)].mean()
            for y in ys[:-1] for x in xs[:-1]]
    if np.mean(np.array(fill)>.48)>=.8 and all(v<.05 or v>.48 for v in fill):
        return xs,ys


class _SpriteGrid(tuple):
    """Grid inferred from colourful repeated sprites, without explicit lines."""

def _sprite_grid(a):
    """Find a dense array of similarly sized colourful pieces without grid lines."""
    stride=max(1,round(max(a.shape[:2])/220))
    z=a[::stride,::stride].astype(np.int16)
    hue=np.where(np.ptp(z,2)>55,1+3*z.argmax(2)+z.argmin(2),0)
    pts=[]
    for k in np.unique(hue):
        if not k: continue
        for l,t,r,b,n in _connected_blobs(hue==k):
            w,h=r-l,b-t
            if min(w,h)>=4 and max(w,h)<=min(w,h)*1.7 and n>.43*w*h:
                pts.append(((l+r-1)/2,(t+b-1)/2,max(w,h),k))
    if not 12<=len(pts)<=320: return
    xy=np.array(pts)
    x,y,size,color=xy.T
    dx,dy=np.abs(x-x[:,None]),np.abs(y-y[:,None])
    d=np.maximum(dx,dy)
    near=(np.minimum(dx,dy)<.16*d)&(size>.58*d)&(size<1.12*d)
    votes=d[near & near.T]
    if len(votes)<16: return
    pitch=np.bincount(np.rint(votes*2).astype(int)).argmax()/2
    pitch=np.mean(votes[abs(votes-pitch)<pitch*.14])
    good=(size>.56*pitch)&(size<1.15*pitch)
    for _ in range(2):
        fits=[]
        for axis in (x,y):
            phase=np.angle(np.exp(2j*np.pi*axis[good]/pitch).mean())/(2*np.pi)
            idx=np.rint(axis/pitch-phase)
            fits.append((idx,(idx+phase)*pitch))
        good &= np.maximum(abs(x-fits[0][1]),abs(y-fits[1][1]))<.2*pitch
        if good.sum()<12: return
        axes=[]
        for axis,(idx,_) in zip((x,y),fits):
            bins,count=np.unique(idx[good],return_counts=True)
            keep=bins[count>=2]
            if not 4<=len(keep)<=16 or keep[-1]-keep[0]>=16: return
            valid=good&(idx>=keep[0])&(idx<=keep[-1])
            centers=[np.median(axis[valid&(idx==k)]) for k in keep]
            p,offset=np.polyfit(keep-keep[0],centers,1)
            axes.append((offset+p*(np.arange(keep[-1]-keep[0]+2)-.5))*stride)
            good=valid
        pitch=np.mean([v[1]-v[0] for v in axes])/stride
    xs,ys=axes
    if any(v[0]<0 or v[-1]>n or abs((v[1]-v[0])/stride-pitch)>.05*pitch
           for v,n in zip(axes,a.shape[1::-1])): return
    occupied=set(zip(fits[0][0][good],fits[1][0][good]))
    if len(occupied)<.35*(len(xs)-1)*(len(ys)-1) or len(set(color[good]))<2:
        return
    # Recover sparse outer ranks using repeated artwork, including pieces
    # whose colours broke into several small components on the coarse pass.
    def samples(lines,limit):
        pitch=lines[1]-lines[0]
        centers=lines[0]+(np.arange(-1,len(lines))+.5)*pitch
        return np.clip(np.rint(centers[:,None]+np.linspace(-.3,.3,5)*pitch).astype(int),0,limit-1)
    ix,iy=samples(xs,a.shape[1]),samples(ys,a.shape[0])
    chips=a[iy[:,None,:,None],ix[None,:,None,:]].astype(np.int16)
    inside=chips[1:-1,1:-1].reshape(-1,5,5,3)
    colored=np.ptp(inside,axis=3).mean((1,2))>55
    if colored.sum()<.5*len(inside): return
    refs=inside[colored].reshape(-1,75)
    def repeats(edge):
        return sum(np.abs(refs-c.reshape(75)).mean(1).min()<24 for c in edge)>=2
    for j,(lines,limit,tiles) in enumerate(zip(axes,a.shape[1::-1],(chips.swapaxes(0,1),chips))):
        step=lines[1]-lines[0]
        if lines[0]>=step and repeats(tiles[0,1:-1]):
            lines=np.r_[lines[0]-step,lines]
        if lines[-1]+step<=limit and repeats(tiles[-1,1:-1]):
            lines=np.r_[lines,lines[-1]+step]
        axes[j]=lines
    return tuple(axes)


class _GutterGrid(tuple):
    """Visible cell gutters already locate each tile. Do not recenter on adjacent artwork."""

    def visible(self, frame):
        # Recheck both edges of every gutter at their original screen positions.
        w,h = frame.size
        for axis,(edges,minimum) in enumerate(self.edges):
            # Copy only the two RGB columns/rows at each edge, preserving the
            # exact every-third-pixel contrast check on both axes.
            for x in edges:
                x = int(x)
                strip = frame.crop((0,x-1,w,x+1) if axis else (x-1,0,x+1,h))
                a = np.asarray(strip,dtype=np.int16)
                d = a[1,::3]-a[0,::3] if axis else a[::3,1]-a[::3,0]
                if (np.abs(d).max(1)>8).sum() < minimum:
                    return False
        return True

def _gutter_grid(a, description):
    """Use a public board size only if both edges of every gutter are visible."""
    from itertools import combinations
    m = re.search(r'\b(\d+)\s*[x×]\s*(\d+)\s+(?:grid|board)\b', description or '', re.I)
    if not m or not all(3 <= int(n) <= 20 for n in m.groups()):
        return
    axes, pitches, checks = [], [], []
    for image, n in zip((a, a.transpose(1, 0, 2)), map(int, m.groups())):
        diff = np.diff(image[::3].astype(np.int16), axis=1)
        strength = np.r_[0, (np.abs(diff).max(2) > 8).sum(0)]
        edges = sorted(i for i in strength.argsort()[-8*n:] if strength[i] > .12*len(diff))
        if len(edges) < 2*n:
            return
        left, right = np.array(list(combinations(edges, 2))).T
        pitch = (right-left)[:, None]/n
        widths = np.arange(2, round(.24*pitch.max())+1)
        pair, index = np.where((widths >= .05*pitch) & (widths <= .24*pitch) & (pitch >= 24))
        if not len(pair):
            return
        gap = widths[index]
        step = (right[pair]-left[pair]-gap)/n
        starts = np.rint(np.arange(n+1)*step[:, None]+left[pair, None]).astype(int)
        peak = np.lib.stride_tricks.sliding_window_view(np.pad(strength, 2), 5).max(1)
        votes = peak[np.c_[starts, starts+gap[:, None]]]
        scores = votes.sum(1)*(votes.min(1) >= .26*step*n/3)
        k = scores.argmax()
        if not scores[k]:
            return
        target = np.r_[starts[k],starts[k]+gap[k]]
        nearby = (target[:,None]+np.arange(-2,3)).clip(1,len(strength)-1)
        checks.append((nearby[np.arange(len(target)),strength[nearby].argmax(1)],.26*step[k]*n/3))
        axes.append(starts[k]+gap[k]/2)
        pitches.append(step[k])
    if abs(pitches[0]/pitches[1]-1) < .08:
        grid = _GutterGrid(axes)
        grid.edges = checks
        return grid


def _board(frame, crop, cache, description=None):
    key = frame.size, crop
    sig = np.asarray(frame.resize((96, 64), Image.NEAREST), dtype=np.int16)
    if cache and key == cache[0]:
        delta = np.max(np.abs(sig-cache[1]), axis=2)
        if np.mean(delta > 24) < (.016 if cache[2] else .002):
            return cache[2], cache
    a = np.asarray(frame)
    gutters = _gutter_grid(a, description)
    raw = gutters or _line_board(a) or _detect_implicit_board_grid(a) or _tile_lattice(a)
    sprite = raw is None
    if sprite:
        raw = _sprite_grid(a)
    result = None
    if raw:
        l,t,r,b = crop or (0,0,*frame.size)
        xs,ys = raw
        if l <= xs[0] < xs[-1] <= r and t <= ys[0] < ys[-1] <= b:
            result = tuple(tuple((float(q)-lo)/(hi-lo) for q in lines)
                           for lines,lo,hi in ((xs,l,r),(ys,t,b)))
            if sprite:
                result = _SpriteGrid(result)
            elif gutters:
                result = _GutterGrid(result)
                result.edges = gutters.edges
    # Do not label a sliding board during a transition. Re-detect on the next request.
    if result and cache and key == cache[0] and cache[2]:
        if any(len(a) == len(b) and abs(a[0]-b[0]) > (a[1]-a[0])/2
               for a,b in zip(result,cache[2])):
            return None, None
    return result, (key,sig,result)


class BoardReader:
    """Visual labels only. A label describes a tile's appearance, not its meaning."""
    def __init__(self):
        self.tiles = []
        self.shape = None
        self.history = deque(maxlen=160)
        self.pending = deque(maxlen=3)
        self.moves = deque(maxlen=self.history.maxlen)
        self.boundaries = deque(maxlen=self.history.maxlen)
        self.comparison = ''

    def ingest(self,raw,box,grid):
        for command,before,after,old,new,crop in self.pending:
            if grid and box==crop and all(len(a)==len(b)==len(c) for a,b,c in zip(grid,old,new)):
                first,last = self.read(raw(before),old),self.read(raw(after),new)
                if first and last:
                    self.record(command,first,last,old)
        self.pending.clear()

    def record(self,cmd,before,after,grid,expected=None):
        # Resolve in the original input grid. Never assign a macro to a single cell.
        move = None
        tap = re.fullmatch(r'tap (\S+)',cmd)
        pointer = re.fullmatch(r'(?:click (\d+) (\d+)|drag (\d+) (\d+) (\d+) (\d+))',cmd)
        if tap:
            move = tap[1]
        elif pointer and grid:
            coords = [v for v in pointer.groups() if v is not None]
            axes = tuple(grid)*(len(coords)//2)
            xy = tuple(int(np.searchsorted(axis,int(v)/999,side='right'))-1
                       for axis,v in zip(axes,coords))
            if all(0<=i<len(axis)-1 for i,axis in zip(xy,axes)):
                move = xy
        while before and len(self.history) >= max(1, 24000//max(1,len(before)*len(before[0]))):
            self.history.popleft()
            self.moves.popleft()
            self.boundaries.popleft()
        boundary = self._boundary(before, after, expected)
        self.boundaries.append(boundary)
        self.history.append((cmd,before,after))
        self.moves.append(move)
        if boundary:
            self.comparison = ''
        elif isinstance(move,tuple) and before and after:
            mismatch = expected is not None and expected!=after
            note = self.contrast(len(self.history)-1,mismatch)
            self.comparison = note

    def _boundary(self, before, after, expected):
        # Keep the observation. Only quarantine a likely repopulation of a
        # sparse board, never a lone relabel, ordinary undo or predicted cascade.
        if not before or not after or before == after or expected == after:
            return False
        reset = any(after == old for _,old,_ in self.history)
        if not reset and expected is None:
            return False
        values = [v for row in before for v in row]
        bg, count = _collections.Counter(values).most_common(1)[0]
        if count*2 <= len(values):
            return False
        def occupied(b):
            return {(x,y) for y,row in enumerate(b) for x,v in enumerate(row) if v != bg}
        new, old = occupied(after), occupied(before)
        added = new - old
        if len(added)<2 or 2*len(added)<len(new):
            return False
        return (reset and len(new)>len(old)) or (expected is not None and
                len(new)>len(occupied(expected)) and len(new-occupied(expected))>=2 and
                any(before[y][x]!=after[y][x] for x,y in old))

    def contrast(self,index,mismatch):
        # Align by the action, compare the UNION of affected offsets. A cell
        # that did not change in one trial may explain a different outcome.
        def sample(k,offset):
            x,y = self.moves[k]
            x,y = x+offset[0],y+offset[1]
            _,b,t = self.history[k]
            return (b[y][x],t[y][x]) if 0<=y<len(b) and 0<=x<len(b[y]) else ('edge','edge')
        def effect(k):
            _,b,t = self.history[k]
            x,y = self.moves[k]
            return {(i-x,j-y):(v,t[j][i]) for j,row in enumerate(b) for i,v in enumerate(row)
                    if v!=t[j][i]}
        if not isinstance(self.moves[index],tuple) or len(self.moves[index])!=2:
            return ''
        key = sample(index,(0,0))[0]
        now = effect(index)
        if len(now)>12:
            return ''
        other = None
        for j in range(index-1,-1,-1):
            if self.boundaries[j] or not isinstance(self.moves[j],tuple) or len(self.moves[j])!=2 or sample(j,(0,0))[0]!=key:
                continue
            old = effect(j)
            if old==now and not mismatch:
                return ''
            if old!=now and len(old)<=12 and other is None:
                other = j,old
                if mismatch:
                    break
        if other:
            j,old = other
            offsets = sorted(set(old)|set(now)|{(0,0)},key=lambda p:(abs(p[0])+abs(p[1]),p))[:6]
            def row(k):
                return ' '.join('%s>%s'%sample(k,p) for p in offsets)
            return (f'Same clicked ID {key}, different effects. Relative offsets {offsets}: '
                    f'history[{j}] {row(j)} vs history[{index}] {row(index)}. '
                    'Compare unchanged context too. Test a conditional rule, not the latest patch.')
        return ''

    def describe(self, board):
        """Group like-looking tiles, not necessarily the same physical object."""
        groups = {}
        for y,row in enumerate(board):
            for x,k in enumerate(row):
                groups.setdefault(k,[]).append((x,y))
        poses = {}
        objects = {}
        for k,xy in sorted(groups.items()):
            tile = self.tiles[k]
            shape = tile[:-3].reshape(18,18)
            family,rot = k,0
            if shape.std()>10 and len(groups)<=32:
                # Align the ink, ignoring the position of the glyph in its tile.
                ink = np.abs(shape-np.median(shape))
                yy,xx = np.where(ink>ink.max()*.5)
                glyph = ink[yy.min():yy.max()+1,xx.min():xx.max()+1]
                norm = np.asarray(Image.fromarray(glyph).resize((12,12),Image.BILINEAR))
                norm = norm / max(1,float(np.sqrt(np.mean(norm**2))))
                for other,template in poses.items():
                    errors = [np.mean((np.rot90(template,-i)-norm)**2) for i in range(4)]
                    if min(errors)<.16:
                        family,rot = other,90*int(np.argmin(errors))
                        break
                if family==k:
                    poses[k] = norm
            objects[k] = dict(cells=xy,rgb=tuple(map(round,tile[-3:])),shape=family,rotation=rot)
        return objects

    def read(self, image, grid):
        xs,ys = grid
        shape = (len(ys)-1,len(xs)-1)
        if self.shape != shape:
            self.tiles.clear()
            self.history.clear()
            self.moves.clear()
            self.boundaries.clear()
            self.comparison = ''
            self.shape = shape
        h,w = shape
        bounds = tuple(round(p*n) for p,n in zip((xs[0],ys[0],xs[-1],ys[-1]),image.size*2))
        im = image.crop(bounds).resize((w*24,h*24),Image.BILINEAR)
        cells = np.asarray(im,dtype=np.float32).reshape(h,24,w,24,3).transpose(0,2,1,3,4)
        # Recenter isolated sprites on uniform boards before comparing them. A
        # subcell grid fit can move by a few pixels as edge sprites disappear.
        if h*w<=144 and not isinstance(grid,_GutterGrid):
            bg = np.median(cells[:,:,::4,::4].reshape(-1,3),axis=0)
            if (np.abs(cells-bg).max(-1)<12).mean()>.35:
                cells = cells.copy()
                for j,i in np.argwhere((np.abs(cells-bg).max(-1)>18).mean((2,3))>.2):
                    bounds = (xs[i],ys[j],xs[i+1],ys[j+1])
                    l,t,r,b = (round(p*n) for p,n in zip(bounds,image.size*2))
                    dx,dy = (r-l)//8,(b-t)//8
                    tile = image.crop((l-dx,t-dy,r+dx,b+dy))
                    # A margin outside the board can itself contrast with the board.
                    # Reject weak surrounding bands relative to the sprite, not its hue.
                    distance = np.abs(np.asarray(tile)-bg).max(2)
                    mask = distance>max(18, .4*np.median(distance[dy:dy+b-t,dx:dx+r-l]))
                    def central(axis):
                        indices = np.flatnonzero(mask.mean(axis)>.35)
                        return max(np.split(indices,np.flatnonzero(np.diff(indices)>1)+1),key=len)
                    x,y = central(0),central(1)
                    if len(x)>.4*tile.width and len(y)>.4*tile.height:
                        obj = tile.crop((x[0],y[0],x[-1]+1,y[-1]+1))
                        cells[j,i] = np.asarray(obj.resize((24,24),Image.BILINEAR))
        cores = cells[:,:,3:-3,3:-3].reshape(h*w,-1,3)
        patches = cores.mean(2)
        patches -= patches.mean(1,keepdims=True)
        if isinstance(grid,_GutterGrid):
            # Suppress subpixel jitter before comparing glyphs.
            a = cells[:,:,2:-2,2:-2].mean(4)
            a = (a[:,:,:-2]+2*a[:,:,1:-1]+a[:,:,2:])*.25
            patches = ((a[:,:,:,:-2]+2*a[:,:,:,1:-1]+a[:,:,:,2:])*.25).reshape(h*w,-1)
            patches -= patches.mean(1,keepdims=True)
        colors = cores.mean(1)
        if isinstance(grid,_SpriteGrid):
            # Ignore bevels and edge shadows, pool highlights to tolerate subpixel shifts.
            colors = cells[:,:,7:17,7:17].mean((2,3)).reshape(h*w,3)
            pooled = patches.reshape(-1,3,6,3,6).mean((2,4))
            patches = pooled.repeat(6,1).repeat(6,2).reshape(h*w,-1)
        # Compare interiors in RGB. Keep identities stable across moves and conversation trims.
        bank = np.empty((1024,patches.shape[1]+3),np.float32)
        if self.tiles:
            bank[:len(self.tiles)] = self.tiles
        labels = []
        for p,col,contrast in zip(patches,colors,patches.std(1)):
            n = len(self.tiles)
            if n:
                colors_ok = np.abs(bank[:n,-3]-col[0]) < 20
                colors_ok &= np.abs(bank[:n,-2]-col[1]) < 20
                colors_ok &= np.abs(bank[:n,-1]-col[2]) < 20
                candidates = np.flatnonzero(colors_ok)
                if len(candidates):
                    templates = bank[candidates,:-3]
                    err = ((templates-p)**2).mean(1)
                    limit = max(18 if isinstance(grid,_SpriteGrid) else 5,contrast*.20)
                    if h*w<=144 and not isinstance(grid,_SpriteGrid) and contrast>3:
                        # Match the nearest shape, allowing sub-cell rounding at grid boundaries.
                        limit = max(2,contrast*.30)
                        if err.min()>limit**2:
                            shifts = np.lib.stride_tricks.sliding_window_view(p.reshape(18,18),(16,16))
                            if isinstance(grid,_GutterGrid):
                                shifts = np.concatenate((shifts,(shifts[1:]+shifts[:-1])*.5))
                                shifts = np.concatenate((shifts,(shifts[:,1:]+shifts[:,:-1])*.5),axis=1)
                            delta = templates.reshape(-1,18,18)[:,None,None,1:-1,1:-1]-shifts
                            err = (delta*delta).mean((-2,-1)).min((1,2))
                    best = int(err.argmin())
                    if err[best]<limit**2:
                        labels.append(int(candidates[best]))
                        continue
            if n==len(bank):
                return None
            bank[n,:-3],bank[n,-3:] = p,col
            self.tiles.append(bank[n].copy())
            labels.append(n)
        return [labels[i:i+w] for i in range(0,len(labels),w)]


def _marks(frame,grid):
    """Representative contrasting RGB, from the unannotated grid interiors."""
    xs,ys = grid
    w,h = len(xs)-1,len(ys)-1
    box = tuple(round(q*n) for q,n in zip((xs[0],ys[0],xs[-1],ys[-1]),frame.size*2))
    im = frame.crop(box).resize((12*w,12*h),Image.BILINEAR)
    cells = np.asarray(im,dtype=np.int16).reshape(h,12,w,12,3).transpose(0,2,1,3,4)
    a = cells[:,:,1:-1,1:-1].reshape(-1,100,3)
    contrast = np.abs(a-np.median(a[:,::8],axis=(0,1))).max(2)
    hits = np.argpartition(contrast,-5,axis=1)[:,-5:]
    return a[np.arange(len(a))[:,None],hits].mean(1).round().astype(int)


def _probe_changes(a,b,w,events=None):
    # Pair nearby rare marks only when the match is unique both ways.
    if (np.abs(a-b).max(1)>45).mean()>.3:
        return 'broad change; do not infer a single transition'
    def xy(i):
        return f'{i%w},{i//w}'
    def local(ids,k):
        return ids[(abs(ids%w-k%w)<=1)&(abs(ids//w-k//w)<=1)]
    notes = []
    for i in np.argsort(-np.ptp(a,axis=1))[:16]:
        near = np.flatnonzero(np.abs(a-a[i]).max(1)<32)
        if len(near)>6:
            continue
        dst = local(np.flatnonzero(np.abs(b-a[i]).max(1)<32),i)
        if not len(dst):
            if events is not None:
                events.append((a[i], 'lost'))
            notes.append((False,len(near),f'{",".join(map(str,a[i]))}@{xy(i)}>lost'))
        elif len(dst)==1 and len(local(near,dst[0]))==1:
            j = dst[0]
            if events is not None:
                events.append((a[i], 'still' if i==j else 'moved'))
            notes.append((i==j,len(near),f'{",".join(map(str,a[i]))}@{xy(i)}>'+("same" if i==j else xy(j))))
    for i in np.argsort(-np.ptp(b,axis=1))[:16]:
        near = np.flatnonzero(np.abs(b-b[i]).max(1)<32)
        if len(near)<=6 and not len(local(np.flatnonzero(np.abs(a-b[i]).max(1)<32),i)):
            notes.append((False,len(near),f'new:{",".join(map(str,b[i]))}@{xy(i)}'))
    return ' '.join(t for _,_,t in sorted(notes,key=lambda r:(r[1],r[0]))[:10])


def _margin_delta(before, after, grid):
    """Visible changes outside the board. Show both readings, never infer a score."""
    w,h = before.size
    xs,ys = grid
    l,r = round(w*xs[0]),round(w*xs[-1])
    t,b = round(h*ys[0]),round(h*ys[-1])
    pairs = []
    for box in ((0,0,w,t),(0,b,w,h),(0,t,l,b),(r,t,w,b)):
        if min(box[2]-box[0],box[3]-box[1])<5:
            continue
        a,c = before.crop(box),after.crop(box)
        d = np.abs(np.asarray(a,dtype=np.int16)-np.asarray(c)).max(2)>55
        if d.sum()<4 or d.mean()>.18:
            continue
        y,x = np.nonzero(d)
        # Group nearby changed glyphs with their surrounding labels.
        for group in np.split(np.arange(len(y)),np.flatnonzero(np.diff(y)>16)+1)[:3]:
            xx = np.sort(x[group])
            for cols in np.split(xx,np.flatnonzero(np.diff(xx)>245)+1):
                if len(cols)<4: continue
                rect = (max(0,int(cols[0])-175),max(0,int(y[group[0]])-9),
                        min(a.width,int(cols[-1])+50),min(a.height,int(y[group[-1]])+10))
                if rect[3]-rect[1]<=70:
                    pairs.append((len(cols),a.crop(rect),c.crop(rect)))
    return sorted(pairs,key=lambda z:-z[0])[:3]


class TurnExperience:
    """Per-game visual experiments. Only compare settled observations across accepted input."""
    def __init__(self):
        self.path = deque(maxlen=128)
        self.examples = deque(maxlen=24)
        self.probes = deque(maxlen=4)
        self.observations = deque(maxlen=24)
        self.contrasts = deque(maxlen=3)
        self.pending = []
        self.before = None

    @staticmethod
    def patches(frame, grid):
        # Sample the interiors before drawing either coordinate overlay.
        xs, ys = grid
        cols, rows = len(xs)-1, len(ys)-1
        box = tuple(round(q*n) for q,n in zip((xs[0],ys[0],xs[-1],ys[-1]), frame.size*2))
        im = frame.crop(box).convert('L').resize((cols*12, rows*12), Image.BILINEAR)
        return np.asarray(im, dtype=np.int16).reshape(rows,12,cols,12).transpose(0,2,1,3)[:,:,1:-1,1:-1].copy()

    def feedback(self,frame,grid,crop):
        self.panel = None
        probes = list(self.probes)
        self.probes.clear()
        if not probes or not grid:
            return ''
        lines = []
        prev = frame.crop(crop) if crop else frame
        last = _marks(prev,grid)
        strips, batch = [], []
        for e,data,old,box in reversed(probes):
            if (box!=crop or not old or e.get('ack')!='accepted' or e.get('replaced')
                    or e.get('change') is None or e.get('accepted') is False
                    or any(len(a)!=len(b) or max(abs(x-y) for x,y in zip(a,b))>.01 for a,b in zip(old,grid))):
                break
            image = Image.open(io.BytesIO(data))
            if image.size!=frame.size:
                break
            view = (image.crop(box) if box else image).convert('RGB')
            first = _marks(view,grid)
            events = []
            diff = _probe_changes(first,last,len(grid[0])-1,events)
            batch.append((e['t'],events,e['cmd'],diff))
            pairs = _margin_delta(view,prev,grid)
            if pairs:
                strips.append((e['t'],pairs))
            if diff or pairs:
                lines.append(f"{e['t']:.1f}s {e['cmd']}: {diff}")
                if e.get('hypothesis'):
                    lines.append('Prior PLAN (untested; compare to the next observation): '+e['hypothesis'])
            last,prev = first,view
        for t,events,cmd,diff in reversed(batch):
            # Save observations independently of the model's interpretation.
            if '>lost' in diff:
                facts = sorted(diff.split(), key=lambda x: '>lost' not in x)[:4]
                self.contrasts.append(f"{t:.1f}s {cmd}: " + ' '.join(facts))
            if events:
                self.observations.append((t,events))
            else:
                self.observations.clear()
        if not lines:
            return ''
        if strips:
            rows = []
            for tm,pairs in reversed(strips):
                height = max(32,max(a.height for _,a,_ in pairs))
                row = Image.new('RGB',(1024,height*2+4),(36,36,36))
                draw = ImageDraw.Draw(row)
                for j,label in enumerate((f'{tm:.1f}s','after')):
                    draw.text((4,j*(height+4)),label,fill='white',font=ImageFont.load_default())
                x = 70
                for _,a,c in pairs:
                    width = min(round(a.width*height/a.height),940//len(pairs))
                    for j,im in enumerate((a,c)):
                        row.paste(im.resize((width,height)),(x,j*(height+4)))
                    x += width+4
                rows.append(row.crop((0,0,x,row.height)))
            self.panel = Image.new('RGB',(max(r.width for r in rows),sum(r.height+4 for r in rows)))
            y = 0
            for row in rows:
                self.panel.paste(row,(0,y))
                y += row.height+4
        evidence = []
        for rgb,_ in batch[0][1]:
            if any(np.max(abs(rgb-old))<32 for old,_ in evidence):
                continue
            seen = [(t,{kind for c,kind in marks if np.max(abs(c-rgb))<32})
                    for t,marks in self.observations]
            moves = [t for t,k in seen if 'moved' in k]
            lost = [t for t,k in seen if 'lost' in k]
            if moves or lost:
                evidence.append((rgb, f'{",".join(map(str,rgb))}: moved {len(moves)} turns, '
                                      + (f'last lost {lost[-1]:.1f}s' if lost else 'no loss seen')))
        if evidence:
            lines.insert(0,'Recent similar colours (not identities): ' + ' | '.join(s for _,s in evidence[:4])
                         + '. Compare a loss to ordinary motion on the indicated turns. If the effect is untested, '
                           'try a safe interaction rather than assuming danger or benefit.')
        return ('Accepted key probes, possible local matches RGB@col,row>next (same = same cell; '
                'lost/new = no nearby match, not proof of removal/spawn). Compare each action with its own '
                'outcome, even without displacement. Test competing explanations before repeating a failed plan.\n'
                + '\n'.join(reversed(lines)))

    def sent(self, entry, frame, grid, crop):
        if grid and entry.get('tool')=='press_key' and entry['cmd'].startswith('tap '):
            self.probes.append((entry,frame,grid,crop))
        else:
            self.probes.clear()
        if not self.pending:
            self.before = None
            if grid:
                image = Image.open(io.BytesIO(frame))
                self.before = self.patches(image.crop(crop) if crop else image, grid)
        self.pending.append(entry)

    def observe(self, frame, grid):
        entries, self.pending = self.pending, []
        old, self.before = self.before, None
        if not grid or old is None or not entries or any(
                e.get('ack') != 'accepted' or e.get('replaced') or e['change'] is None for e in entries):
            self.path.clear()
            return ''
        cur = self.patches(frame, grid)
        if cur.shape != old.shape:
            self.path.clear()
            return ''
        cols = cur.shape[1]
        def label(i):
            return f'({i%cols},{i//cols})'
        def fingerprint(a):
            return a.reshape(*a.shape[:2],5,2,5,2).mean((3,5)).astype(np.int16)
        state, now = fingerprint(old), fingerprint(cur)
        def same(a,b):
            if a.shape != b.shape:
                return False
            diff = np.abs(a-b)
            return diff.max() < 32 and diff.mean((2,3)).max() < 12
        if self.path and not same(self.path[-1][1],state):
            self.path.clear()
        actions = []
        for e in entries:
            cmd = e['cmd']
            drag = re.fullmatch(r'drag (\d+) (\d+) (\d+) (\d+)(?: \d+)?',cmd)
            if drag:
                x,y,u,v = map(int,drag.groups())
                cmd = f'drag dx={u-x:+} dy={v-y:+}'
            actions.append(cmd)
        cmd = '; '.join(actions)
        delta = np.abs(old-cur).mean((2,3)).ravel()
        changed = np.flatnonzero(delta > 16)
        effect = 'no clear cell change'
        if len(changed):
            effect = 'changed ' + ' '.join(map(label,changed[:8]))
            if len(changed)>8:
                effect += f' (+{len(changed)-8} more)'
        a,b = old.reshape(-1,100),cur.reshape(-1,100)
        # A repeated texture has no unique identity. Never assign a whole macro to its first click.
        if 1 < len(changed) <= 8 and len(entries) == 1 and 'target' in entries[0]:
            matches = []
            for i in changed:
                if a[i].std() <= 12:
                    continue
                hits = np.flatnonzero(np.abs(b[changed]-a[i]).mean(1)<16)
                if len(hits)==1:
                    j = changed[hits[0]]
                    if np.count_nonzero(np.abs(a[changed]-b[j]).mean(1)<16)==1:
                        matches.append(label(i)+'->'+label(j))
                        xy = entries[0]['target']
                        if (cmd.startswith('click ') and len(changed)==2
                                and all(axis[k] <= pos/999 < axis[k+1]
                                        for axis,k,pos in zip(grid,(i%cols,i//cols),xy))):
                            self.examples.append((a[i].copy(), (j%cols-i%cols,j//cols-i//cols)))
            if matches:
                effect += '; similar patches ' + ', '.join(matches[:4])
        self.path.append((state,now,cmd,effect))
        short = cmd if len(cmd)<=96 else cmd[:38]+' ... '+cmd[-50:]
        lines = [f'SDK accepted: {short}. Approximate visual changes (not a full ID diff): {effect}.']
        if not len(changed) and same(state,now):
            if re.fullmatch(r'wait(?: \d+)?',cmd):
                lines.append('Waiting left this board unchanged. Unless a timer or animation matters, '
                             'try a move or compute a plan now.')
            elif any(c==cmd and same(start,state) and same(end,state)
                     for start,end,c,_ in list(self.path)[:-1]):
                lines.append('Repeated input without visible effect. Recheck the rule or try a different '
                             'action; repeat only if timing or hidden state matters.')
        prior = [(i,c,r) for i,(start,_,c,r) in enumerate(self.path) if same(start,now)]
        if prior:
            lines.append('Similar layout before (not proof a move fails): ' + ' | '.join(
                f'{c[:48]}: {r[:80]}, back after {len(self.path)-i} plans' for i,c,r in prior[-3:]))
            route = [p[2][:45] for p in list(self.path)[prior[-1][0]:]]
            if len(route)>1:
                lines.append('Return path: '+' / '.join(route if len(route)<=4 else route[:2]+['...']+route[-2:]))
        if self.examples:
            seen = {}
            for patch,shift in self.examples:
                for i in np.flatnonzero(np.abs(b-patch).mean(1)<16):
                    seen.setdefault(i,set()).add(shift)
            hints = [f'{label(i)} {next(iter(shifts))}' for i,shifts in seen.items() if len(shifts)==1]
            if hints:
                lines.append('Past click on similar shape, observed (dc,dr): '+'; '.join(hints[:3]))
        return '\n'.join(lines)


def _map_cells(act, board):
    if not board:
        raise ValueError('no grid on NOW')
    parts = re.split(r'([;|])', _command_line(act))
    for i, part in enumerate(parts):
        if not re.search(r'\bcell\b', part, re.I):
            continue
        m = re.fullmatch(r'\s*cell\s+([0-9]+)\s+([0-9]+)\s*', part, re.I)
        if not m:
            raise ValueError('expected cell col row')
        xy = []
        for axis, idx in zip(board, map(int, m.groups())):
            if idx >= len(axis)-1:
                raise ValueError('cell outside grid')
            xy.append(round(999*(axis[idx]+axis[idx+1])/2))
        parts[i] = f'click {xy[0]} {xy[1]}'
    return ''.join(parts)


def _board_overlay(im, xs, ys):
    d = ImageDraw.Draw(im, 'RGBA')
    w,h = im.size
    xx,yy = [round(x*(w-1)) for x in xs], [round(y*(h-1)) for y in ys]
    font = _font(max(10,min(15,(xx[1]-xx[0])//2,(yy[1]-yy[0])//2)))
    for vertical, lines, a, b, extent in ((True,xx,yy[0],yy[-1],h),(False,yy,xx[0],xx[-1],w)):
        for i,v in enumerate(lines):
            d.line((v,a,v,b) if vertical else (a,v,b,v), (50,235,226,115))
            if i:
                mid = (v+lines[i-1])//2
                off = b+10 if b+19<extent else a-10
                d.text((mid,off) if vertical else (off,mid),str(i-1),font=font,anchor='mm',
                       fill='gold',stroke_width=1,stroke_fill='black')



def grid_overlay(img):
    """Faint lines every 100 units of the 0-999 action grid with edge labels (cached per resolution)."""
    im = img.convert('RGBA')
    w, h = im.size
    layer = _GRID_CACHE.get((w, h))
    if layer is None:
        if len(_GRID_CACHE) >= 8:
            _GRID_CACHE.pop(next(iter(_GRID_CACHE)))
        layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        fs = max(10, min(w, h) // 45)
        font = _font(fs)
        for v in range(100, 1000, 100):
            x = round(v * (w - 1) / 999)
            y = round(v * (h - 1) / 999)
            d.line([(x, 0), (x, h)], fill=(255, 0, 255, 46), width=1)
            d.line([(0, y), (w, y)], fill=(255, 0, 255, 46), width=1)
            for (tx, ty) in ((x + 2, 1), (1, y + 1)):
                d.rectangle([tx - 1, ty - 1, tx + 3 * fs * 0.62, ty + fs + 1], fill=(0, 0, 0, 120))
                d.text((tx, ty), str(v), fill=(255, 255, 255, 220), font=font)
        _GRID_CACHE[(w, h)] = layer
    return Image.alpha_composite(im, layer).convert('RGB')


# ---- pixels ------------------------------------------------------------------------------------------------
def _small(img):
    return np.asarray(img.convert('L').resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0


def _screen_key(small):
    q = (small[::6, ::6] * 7).astype(np.uint8)   # coarse: robust to small HUD/timer changes
    return hashlib.md5(q.tobytes()).hexdigest()[:12]


def _jpeg_of(item):
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, (tuple, list)):
        for v in item:
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    for name in ('image', 'jpeg', 'data'):
        v = getattr(item, name, None)
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
    return None


def _refusal(last):
    """Error text if the previous reply was refused, else ''."""
    if last is None:
        return ''
    d = last if isinstance(last, dict) else _as_dict(last)
    if not d:
        s = str(last)
        return s[:160] if re.search(r'refus|invalid|error', s, re.I) else ''
    ok = d.get('ok', True)
    err = d.get('error') or d.get('reason') or ''
    if ok is False or err:
        return str(err or 'refused')[:160]
    return ''


# deterministic probes for a screen that ignores the model's inputs (menus, focus, game-over)
UNSTICK = [
    'click 500 500', 'tap Enter', 'tap Space', 'click 500 620', 'click 500 760', 'tap ArrowDown; tap Enter',
    'click 500 380', 'hold ArrowRight 600; tap ArrowUp', 'click 500 880', 'click 320 500',
]


from concurrent.futures import ThreadPoolExecutor
_LIVE_DECODE = ThreadPoolExecutor(max_workers=3)

def _history_image(frame,box):
    view = frame.crop(box) if box else frame
    return np.asarray(view.resize((96,54), Image.BILINEAR), dtype=np.uint8)

def _prepare_live(data, box):
    # Decode the SDK JPEG once. Share full RGB bytes with the reduction before wrapping for PIL.
    if hasattr(_cv,'IMREAD_COLOR_RGB') and data[:2]==b'\xff\xd8':
        pixels = _cv.imdecode(np.frombuffer(data,np.uint8),_cv.IMREAD_COLOR_RGB | _cv.IMREAD_IGNORE_ORIENTATION)
        if pixels is not None:
            area = pixels
            if box:
                x,y,r,b = box
                area = pixels[y:b,x:r]
            return _LIVE_DECODE.submit(_reduce_pixels,area), Image.fromarray(pixels)
    frame = _live_frame(data)
    return _LIVE_DECODE.submit(ctl_view,frame,box), frame


def _live_frame(data):
    im = Image.open(io.BytesIO(data))
    if im.mode != 'RGB': return im.convert('RGB')
    im.load()
    return im


SEARCH_TOKENS = 12288
SEARCH_LIFETIME = 180.0
COACH_STALE_S = 75.0   # coach replies older than this (game time since the request started) are dropped


class BackgroundCoach:
    """One outstanding planner request across games (after lightningv08); the second server slot stays for the actor."""

    def __init__(self, client):
        self.client = client
        self.blank = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.current = None

    def available(self):
        return self.current is None or self.current.done()

    def start(self, request):
        def generate():
            try:
                return self.client.generate(*(request() if callable(request) else request))
            finally:
                print('coach thinking so far:', COACH_STATS, flush=True)
        self.current = self.pool.submit(generate)
        return self.current


BACKGROUND_COACH = BackgroundCoach(FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME))


def _close_blank():
    child, BACKGROUND_COACH.blank = BACKGROUND_COACH.blank, None
    if child is not None:
        try:
            with child:
                if child.poll() is None:
                    child.kill()
                child.communicate()
        finally:
            if child.pixel_fd is not None:
                os.close(child.pixel_fd)
                child.pixel_fd = None


import atexit
atexit.register(_close_blank)


# ---- v2 additions: game-area crop, program commit window, correct effect attribution -------------------
COMMIT_MAX_S = 1.5       # the timed part of a program (taps, clicks, waits, timed holds) runs to its end, up to this
CROP = True              # send the model only the game area when the page around it is a flat colour
CROP_TOL = 20            # colour distance (max over RGB, 0-255) still counted as the page colour
CROP_MIN_CUT = 0.15      # crop only when that removes at least this share of the frame
CROP_MIN_SIDE = 0.2      # ... and the game area is at least this share of each frame side
CROP_MARGIN = 0.03       # margin kept around the game area, share of each frame side
UPSCALE_TO = 448         # a game area smaller than this (long side) is enlarged by an integer factor (<= 3)


def content_box(frame):
    """Bounding box (frame px) of everything that differs from a flat page colour around the frame, or None
    when the frame's border is not one flat colour (the game reaches the edge of the page)."""
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    a = np.asarray(frame.reduce(k) if k > 1 else frame, dtype=np.int16)
    h, w, _ = a.shape
    ring = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3),
                           a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    if (np.abs(ring - bg).max(1) > CROP_TOL).mean() > 0.03:
        return None
    # Channel medians are integral or half-integral. Keep the comparison exact.
    mask = np.zeros((h,w),dtype=bool)
    for i in range(3):
        mask |= np.abs(a[:,:,i]*2-int(bg[i]*2)) > 2*CROP_TOL
    rows = np.flatnonzero(mask.sum(1) >= 2)
    cols = np.flatnonzero(mask.sum(0) >= 2)
    if rows.size == 0 or cols.size == 0:
        return (fw * 0.5, fh * 0.5, fw * 0.5, fh * 0.5)     # blank screen: an empty box
    sx, sy = fw / w, fh / h
    return (cols[0] * sx, rows[0] * sy, (cols[-1] + 1) * sx, (rows[-1] + 1) * sy)


TURN_SETTLE_S = 0.8       # turns mode: after the coach's move has played, wait this long, then for a still
TURN_SETTLE_MAX_S = 3.0   # screen (3 grid points) or this much longer, before asking the coach again
TURN_QUIET_S = 3.0        # motion later than this after a move, with no input, means the game is live
TURN_LIVE_EPS = 0.008     # ... when the screen changes by more than this (mean |diff|, 0..1)

JOURNAL_N = 8             # coach replies kept as the coach's memory of this game
JOURNAL_FIELD_MAX = 400    # characters kept per field of a remembered reply
JOURNAL_MAX_CHARS = 4000   # the remembered replies shown per coach request (oldest dropped first)
JOURNAL_NOTE_MAX = 450     # characters per SCREEN / LEARNED / PLAN line in the actor's notes

DIFF_EPS = 24            # CHANGES image: a pixel changed when a channel moved by more than this (0-255)
DIFF_MIN_SHARE = 0.0005  # ... and the image is left out when fewer than this share of pixels changed


class PlayHistory:
    """Observed transitions, never inferred engine flags. Timestamps are game seconds."""
    def __init__(self):
        self.recent = deque(maxlen=48)
        self.anchors = []
        self.jumps = deque(maxlen=47)
        # Same interior grid as event(), kept in planar byte order for fast comparisons.
        self.refs = np.empty((600, 3, 24*43), np.uint8)
        # Interleave spatial samples so the leading slice covers the whole view.
        self.order = np.arange(24*43).reshape(-1,8).T.ravel()
        self.sampled = -1.0
        self.reported = -1.0
        self.last_event = None

        self.saved_event = None
        self.returns = deque(maxlen=2)
        self.last_scan = -1.
        self.last_command = None

    def observe(self, t, frame, jpeg, box, held, receipt, command=None, preview=None):
        if self.recent and self.recent[-1][4] != box:
            self.recent.clear()
            self.anchors.clear()
            self.jumps.clear()
            self.sampled, self.last_event = -1.0, None
            self.saved_event = self.last_command = None
            self.returns.clear()
        # Keep full pictures only in the short observation ring. Store sparse
        # fingerprints for older layouts, including the beginning of the game.
        if self.recent and self.recent[-1][2] == jpeg:
            small = self.recent[-1][1]
        else:
            small = preview.result() if preview else _history_image(frame,box)
        down = tuple(held.get('keys') or ()) + tuple(held.get('buttons') or ())
        status = ('dropped' if receipt.get('dropped') else 'refused' if receipt.get('ok') is False
                  else 'ok' if receipt.get('ok') is True and not receipt.get('notice') else 'unconfirmed')
        ack = f"{receipt.get('tool','?')} {status} run_frame={receipt.get('run_frame','?')}"
        if command:
            self.last_command = (t,command[:90],ack)
        if self.last_command and t-self.last_command[0] <= 2:
            at,cmd,result = self.last_command
            ack += f' previous command observed@{at:.2f}s={cmd} ({result})'
        if held.get('pointer') and held.get('buttons'):
            x,y = held['pointer']
            l,t0,r,b = box or (0,0,*frame.size)
            if l<=x<r and t0<=y<b:
                ack += f" pointer_0_999=({round((x-l)*999/max(1,r-l-1))},{round((y-t0)*999/max(1,b-t0-1))})"
            else:
                ack += " pointer outside view"
        if self.recent:
            delta = np.abs(small[3:-3,5:-5].astype(np.int16)-self.recent[-1][1][3:-3,5:-5])
            self.jumps.append(((delta[...,0]>32) | (delta[...,1]>32) | (delta[...,2]>32)).mean())
        self.recent.append((t, small, jpeg, (down, ack), box))
        if t-self.sampled >= 1:
            self.remember(t, small)
        # A long generation may outlive the frame ring. Archive one observed
        # transition before eviction. Prefer a return to a known layout.
        if len(self.recent)==self.recent.maxlen and t-self.last_scan >= 4:
            self.last_scan = t
            event = self.event(self.reported)
            if event:
                self.saved_event = self._prefer(self.saved_event,event)

    @staticmethod
    def _prefer(a,b):
        return max((e for e in (a,b) if e),default=None,
                   key=lambda e: ('resembles earlier' in e[3],e[1][0]))

    def take_event(self,since,action):
        old,self.saved_event = self.saved_event,None
        if old and old[0][0]<since:
            old = None
        return self._prefer(old,self.event(since,action))

    def remember(self, t, small):
        self.sampled = t
        if self.anchors:
            delta = np.abs(self.anchors[-1][1].astype(np.int16)-small)
            if delta.max() <= 2:
                return
        if len(self.anchors) == len(self.refs):
            self.anchors.pop(1)  # retain the opening
            self.refs[1:-1] = self.refs[2:]
        self.refs[len(self.anchors)] = small[3:-3:2,5:-5:2].reshape(-1,3)[self.order].T
        self.anchors.append((t, small))

    def _nearest(self, refs, target, limit):
        # A subset gives an exact lower bound on differing pixels. Discard only
        # frames which cannot beat the limit, then verify every remaining pixel.
        q = target[::2,::2].reshape(-1,3)[self.order].T.astype(np.int16, order='C')
        lo, hi = np.maximum(q-32,0).astype(np.uint8), np.minimum(q+32,255).astype(np.uint8)
        def counts(x, l, h):
            bad = (x < l) | (x > h)
            return (bad[:,0] | bad[:,1] | bad[:,2]).sum(axis=1, dtype=np.int32)
        n = q.shape[1]
        lower = counts(refs[:,:,:129],lo[:,:129],hi[:,:129])
        if not len(lower) or lower.min() >= limit*n:
            return None
        best = int(lower.argmin())
        bound = counts(refs[best:best+1], lo, hi)[0]
        if bound == 0:
            return 0., best
        keep = np.flatnonzero((lower <= bound) & (lower < limit*n))
        errors = counts(refs[keep], lo, hi)
        i = int(errors.argmin())
        if errors[i]/n < limit:
            return float(errors[i]/n), int(keep[i])

    def followup(self):
        if not self.last_event or not self.recent:
            return ''
        stamp, panel = self.last_event
        self.last_event = None
        old = sum(t < stamp-1 for t, _ in self.anchors)
        now = self.recent[-1][1]
        if np.mean(np.abs(now.astype(np.int16)-panel).max(-1)>32) < .005:
            return f'View from {stamp:.1f}s persists. No new outcome established.'
        match = self._nearest(self.refs[:old], now[3:-3,5:-5], .04)
        state = (f'resembles pre-event layout at {self.anchors[match[1]][0]:.1f}s'
                 if match else 'has no verified pre-event match')
        return (f'Recheck previous NOW at {stamp:.1f}s against subsequent inputs. Current view {state}. '
                'If the attempt ended, check whether your revised action got farther. Use current controls.')

    @staticmethod
    def _return_patch(old, during, after):
        # Match a compact, contrasting patch at a previous location. No semantic identity claim.
        first, mid, last = [im.transpose(2,0,1).astype(np.int16, order='C') for im in (old, during, after)]
        changed = np.abs(mid - first).max(0) > 55
        same = np.abs(last - first).max(0) < DIFF_EPS
        contrast = np.abs(first - np.asarray(Image.fromarray(old).resize((16,9)).resize((old.shape[1],old.shape[0]))).transpose(2,0,1)).max(0)
        # Reject long terrain edges: an isolated feature contrasts on both axes.
        def local(axis):
            return np.minimum(*(np.abs(first-np.roll(first,k,axis+1)).max(0) for k in (-3, 3)))
        mask = changed & same & (contrast > 45) & (local(0) > 35) & (local(1) > 35)
        mask[:3] = mask[-3:] = False
        mask[:,:3] = mask[:,-3:] = False
        patches = [f'{b.x},{b.y}' for b in ctl_blobs(mask, min_n=2, limit=8, cell=1)
                   if max(b.w, b.h) < 160 and 100 < b.y < 900]
        if patches:
            return 'Contrasting patches changed then restored near ' + ' / '.join(patches[:3]) + ' (identity uncertain).'
        return 'No reliable local reappearance.'

    def event(self, since, action=None):
        rows = list(self.recent)
        if len(rows) < 3 or rows[-1][0] <= since:
            return
        a = [r[1][3:-3,5:-5] for r in rows]
        def distance(x,y):
            d = np.abs(np.asarray(x, dtype=np.int16)-y)
            return ((d[...,0]>32) | (d[...,1]>32) | (d[...,2]>32)).mean(axis=(-1,-2))
        jumps = np.asarray(self.jumps)
        # Only compare boundaries within new observations. A large change can
        # be a flash, so keep both its approach and its aftermath.
        lower = max(since, self.reported)
        start = next((i for i, row in enumerate(rows) if row[0] >= lower), len(rows))
        first = start + 2 if start + 2 < len(rows) else None
        if first is None:
            return
        j = first + int(jumps[first-1:].argmax())
        peak = jumps[j-1]
        abrupt = peak > max(0.025, 2*np.median(jumps))
        if abrupt:
            # Repeated attempts can end in one planning interval. Use the latest
            # comparable boundary and its immediate approach, even on long holds.
            candidates = np.flatnonzero(jumps[first-1:] >= max(.75*peak, .025, 2*np.median(jumps)))
            j = first + int(candidates[-1])
            peak = jumps[j-1]
            i, k = j-1, max(start, j-4)
        else:
            # A transient can leave identical endpoints. Search for a departure
            # and return independently of the ordinary endpoint diff.
            k, j = first-2, len(rows)-1
            away = distance(a[k+1:j], a[k])
            i = k+1+int(away.argmax())
            peak = away.max()
            if peak <= max(2*distance(a[k],a[j]),DIFF_MIN_SHARE):
                return
        # Compare the aftermath with older anchors, including past starts.
        old = [(t,f) for t,f in self.anchors if t < rows[k][0]-1]
        refs = self.refs[:len(old)]
        extra = [(r[0],r[1]) for r in rows[:k] if r[0]<rows[k][0]-1]
        banks = [(refs, 0)]
        if extra:
            tail = np.stack([f[3:-3:2,5:-5:2].reshape(-1,3)[self.order].T for _, f in extra])
            banks.append((tail, len(refs)))
            old.extend(extra)
        match = None
        if old:
            limit = min(0.04,peak/3)
            for post in range(j,min(j+4,len(rows))):
                for bank, offset in banks:
                    found = self._nearest(bank, a[post], limit)
                    if found:
                        limit, pos = found
                        idx = offset+pos
                        match = limit, old[idx][0], post, idx
                if limit == 0:
                    break
        if match:
            err,stamp,post,idx = match
            patch = self._return_patch(old[idx][1],rows[i][1],rows[post][1])
            result = (f'Layout at {rows[post][0]:.1f}s resembles earlier t={stamp:.1f}s '
                      f'({err:.1%} differing interior samples). {patch}')
            if abrupt and patch.startswith('Contrasting'):
                result += ' Possible restart or recurrent scene. Check failure/respawn FIRST.'
        else:
            result = 'No earlier match verified. ' + self._return_patch(rows[k][1],rows[i][1],rows[j][1])
        if not abrupt and not match and peak < 0.01:
            return
        return rows[start if action is not None else k], rows[i], rows[post if match else j], result

    def describe(self, event, now):
        before, transient, after, evidence = event
        lines = [f'New visual event at {transient[0]:.2f}s, NOW {now:.2f}s. {evidence}',
                 'SDK samples (keys/buttons down at that instant, not proof of cause):']
        for t, _, _, (down, ack), _ in (before, transient, after):
            lines.append(f'{t:.2f}s {ack} held={",".join(down) or "none"}')
        lines.append('Check if the attempt ended or restarted. Effects alone do not establish an end. '
                     'Treat every ended attempt as a failure for learning. Skip win/loss classification. '
                     'Keep the working prefix, identify the last decision to improve and try a concrete change '
                     'before that point next time. If the scene changed, follow the current objective.')
        return '\n'.join(lines)


def _actor_evidence(intervals):
    rows = []
    for (stamp,before),end,after,box,cmd in intervals:
        def view(data):
            im = Image.open(io.BytesIO(data)).convert('RGB')
            if box:
                im = im.crop(box)
            im.thumbnail((IMG_SIDE,IMG_SIDE))
            return im
        matches = _motion_evidence(view(before),view(after))
        if matches:
            paths = ' '.join(f'({q.x},{q.y})->({p.x},{p.y})' for q,p in matches)
            rows.append(f'{stamp:.2f}-{end:.2f}s {cmd[:48]}: {paths}')
    if not rows:
        return ''
    return ('\nLater Actor SDK intervals, possible local motion, not proof of control. Python still sees the original snapshot. '
            'Compare displacement with your predicted response. If ambiguous, ask the fast player via decide to test '
            'opposite inputs briefly where safe before coding.\n'+'\n'.join(rows))

def _motion_evidence(old, now):
    """Match distinctive local contrast, separate from diffuse scene changes."""
    from PIL import ImageFilter
    if old.size != now.size:
        return []
    def marks(im):
        im = im.convert('L').resize((384,240),Image.BILINEAR)
        a = np.asarray(im,dtype=np.int16)
        d = a - np.asarray(im.filter(ImageFilter.GaussianBlur(2)))
        return a, [p for p in ctl_blobs(abs(d)>24,limit=32,min_n=8,cell=2,img=np.repeat(a[:,:,None],3,axis=2))
                if max(p.w,p.h)<200]
    (a,before),(b,after) = marks(old),marks(now)
    delta = abs(a-b)
    def changed(p):
        x,y = round(p.x*383/999),round(p.y*239/999)
        return delta[max(0,y-2):y+3,max(0,x-2):x+3].mean()>DIFF_EPS
    def similar(p,q):
        return (abs(p.r-q.r)<32 and all(abs(i-j)<=max(5,.3*max(i,j))
                for i,j in ((p.w,q.w),(p.h,q.h),(p.n,q.n))))
    out=[]
    for p in after:
        matches=[q for q in before if similar(p,q)]
        if len(matches)!=1:continue
        q=matches[0]
        if (6<max(abs(p.x-q.x),abs(p.y-q.y))<250 and changed(p) and changed(q)
                and sum(similar(q,z) for z in after)==1):
            out.append((q,p))
    return out[:3]

def change_report(before, after):
    """Compact observed component changes, in the same grid as actions."""
    if before.size != after.size:
        return 'Viewport changed. Compare the new layout separately.'
    def sample(im):
        return np.asarray(im.resize((192,108), Image.BILINEAR), dtype=np.int16)
    a, b = sample(before), sample(after)
    mask = np.abs(a-b).max(-1) > DIFF_EPS
    inner = mask[6:-6, 10:-10]
    if not mask.any():
        return 'No visible change at sample resolution.'
    if not inner.any():
        return 'Change confined to edges. Check HUD or edge objects.'
    if mask.mean() > BIG_CHANGE:
        return 'Large change. Verify a new layout or restart before reusing earlier coordinates.'
    blobs = ctl_blobs(mask, limit=3, min_n=3, img=b)
    parts = []
    for blob in blobs:
        x0, y0 = blob.x0 * 192 // 1000, blob.y0 * 108 // 1000
        x1, y1 = (blob.x1+1)*192//1000+1, (blob.y1+1)*108//1000+1
        sl = np.s_[y0:y1, x0:x1]
        if not mask[sl].any():
            continue
        rgb = tuple(map(int, a[sl][mask[sl]].mean(0)))
        parts.append(f'{blob.x},{blob.y} {blob.w}x{blob.h} {rgb}->{blob.rgb}')
    return 'Changed patches (center size RGB): ' + ' | '.join(parts) if parts else 'Only isolated pixels changed.'


class QwenAgent:
    def __init__(self):
        self.last_elapsed = float('inf')
        self.desc = None
        self.game_epoch = 0
        self.table, self._tools_id = ToolTable([]), None
        self._new_game()

    # -- per-game state --------------------------------------------------------------------------------
    def reset_game(self):
        self.last_elapsed = float('inf')
        self.desc = None
        self._new_game()

    def _new_game(self):
        _discard_job(getattr(getattr(self,'search_plan',None),'pending',None))
        self.game_epoch = getattr(self, 'game_epoch', 0) + 1
        self.steps = 0
        self.notes = ''
        self.big_before = None
        self.play = PlayHistory()
        self.ignored = ''
        self.turn_before = self.turn_window = self.plan_box = None
        self.plan_grid = self.board_cache = None
        self.turn_experience = TurnExperience()
        self.opening_drag = self.skip_direction = None
        self.unsent = self.turn_reference = None
        self.convo = CoachConvo()
        self.search_plan = None
        self.search_report = []
        self.repeat_frame = self.live_frame = None
        self.ordinary_before = None
        self.journal = []
        self.turn_hold, self.turn_ops, self.turn_until, self.turn_t = False, None, None, 0.0
        self.turn_live, self.turn_live_prev, self.turn_moves, self.turn_still = 0.0, 0.0, 0, 0
        self.last_prog_s = 0.0
        self.actor_advanced = False
        self.plan_t = None
        self.pending_plan = None
        self.coach_reply_can_act = False
        self.log = deque(maxlen=8)          # {'t', 'cmd', 'change', 'active', 'key', 'ops', 'commit'}
        self.actor_clicks = deque(maxlen=16)
        self.opening_sample = None
        self.frames = deque(maxlen=48)      # (elapsed, jpeg bytes)
        self.prev_small = None
        self.live_boundary = None
        self.frozen = 0
        self.pointer = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.noop = {}                      # screen_key -> commands with low visual change
        self.unstick_i = 0
        self.last_action = 'none'
        self.thought_s = 0.0
        self.mode = ''
        self.run_entry = None               # log entry whose program ran during the last interval
        self.next_entry = None              # sent last step; it starts at the next observation
        self.commit_until = -1.0
        self.lat_est = 0.4                  # game seconds from a model step to its program's start
        self.win_active = 0.0               # largest change since the last model step
        self.union, self.full = None, False
        self.box = self.fbox = None         # crop box in screen px / frame px, None = whole frame
        self.view_box = None
        self.ctl = None                     # the coach's running controller (Controller) or None
        self.macro_note = ''
        self.ctl_cur = self.ctl_prev = None # controller views of this and the previous observation
        self.ctl_note = ''                  # why the last controller was rejected or dropped (told to the coach)
        self.ctl_handoff = None
        self.ctl_events = []                # start / stop / reject events (diagnostic logs)
        self.loss_check = None
        self.ctl_track = CtlTracker()       # objects of the game area: the player (s.me()), static pixels
        self.ctl_vnow = None                # controller view of this observation (the tracker's)
        self.ctl_track.sources = deque(maxlen=3)
        self.ctl_deferred = deque(maxlen=3)
        self.ctl_samples = deque(maxlen=3)  # recent views for compile-time controller dry-run

    # -- public interface ------------------------------------------------------------------------------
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

    # -- core --------------------------------------------------------------------------------------------
    def _step(self, obs, tools):
        tick_deadline = time.monotonic() + .16
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        info = getattr(obs, 'info', None) or {}
        desc = str(info.get('description', ''))
        receipt = getattr(obs, 'last_action', None) or {}
        restarted = any(d.get('code') in ('reload', 'relaunch') for d in (receipt.get('dropped') or []))
        # reset_game already initialized this epoch. Do not erase the pre-Actor observation.
        if restarted or (self.steps and el < self.last_elapsed - 0.5) or (self.desc is not None and desc != self.desc):
            self._new_game()
        self.desc = desc
        self.last_elapsed = el
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)

        # Reuse only identical encoded observations. Keep all SDK and motion checks.
        repeat = self.search_plan and self.search_plan.policy
        live = not repeat and self.ctl and self.ctl.on
        cached = self.repeat_frame if repeat else self.live_frame if live else None
        recent = getattr(obs, 'frames', None) or ()
        pair = len(recent)>=2
        before = None
        if pair:
            a,b = _jpeg_of(recent[0]),_jpeg_of(recent[-1])
            if a and b and a!=b and a!=obs.image and (repeat or live) and (not cached or a!=cached[0]):
                before = _LIVE_DECODE.submit(lambda raw: _small(Image.open(io.BytesIO(raw))), a)
        preview = reduced = small = None
        if cached and cached[0] == obs.image:
            frame,small = cached[1:3]
            if live and cached[3] == self.fbox:
                reduced = cached[4]
        else:
            if live:
                reduced, frame = _prepare_live(obs.image,self.fbox)
            else:
                frame = _live_frame(obs.image)
            plan = self.search_plan
            entry = plan.entry if repeat and not plan.screen_policy else None
            held = getattr(obs,'held',None) or {}
            if (entry and entry.get('sampled') and entry.get('tool')=='press_key'
                    and plan.pending is None and plan.steps[0][1] is None
                    and self.plan_grid and frame.size==plan.size
                    and entry.get('ack')=='accepted' and entry.get('change') is not None
                    and not entry.get('replaced') and not receipt.get('dropped')
                    and not getattr(obs,'program_left_s',0) and not held.get('keys') and not held.get('buttons')):
                state = self._policy_snapshot(plan,obs.image,self.turn_reference[1])
                preview = BACKGROUND_COACH.pool.submit(self._preview_grid,state,plan,frame)
        W = int(info.get('width') or frame.size[0])
        H = int(info.get('height') or frame.size[1])

        # Start the pure pixel reduction early. Only consume it for the same crop.
        predicted_box = self.fbox
        if reduced is None and self.ctl and self.ctl.on:
            reduced = _LIVE_DECODE.submit(ctl_view, frame, predicted_box)
        # screen change in the interval that just ended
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
        self.repeat_frame = (obs.image,frame,small) if repeat else None
        # Reuse pixels only. Motion, receipts, crop votes and tracking still advance every tick.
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
        # A reply takes effect at the grid point of the NEXT observation, so the change seen now belongs to the
        # program that was running before this point, not to the one sent last step (that one starts now).
        if self.run_entry is not None and self.prev_small is not None:
            e = self.run_entry
            e['change'] = max(e['change'] or 0.0, delta)
            e['active'] = max(e['active'], active)
        ran = self.run_entry
        if self.next_entry is not None:
            entry = self.next_entry
            if receipt.get('notice') or receipt.get('tool') != entry['tool']:
                entry['ack'] = 'unconfirmed'
            elif receipt.get('ok') is True:
                entry['ack'] = 'accepted'
            else:
                entry['ack'] = 'refused' if receipt.get('ok') is False else 'unconfirmed'
            entry['run_frame'] = receipt.get('run_frame')
            if entry['ack'] == 'accepted':
                entry['start'] = receipt.get('frame')
                if (self.search_plan and self.search_plan.screen_policy and self.search_plan.entry is entry
                        and entry['start'] is not None):
                    # Waiting for the SDK to start a command is not animation time.
                    self.turn_t = max(self.turn_t, min(el, entry['start']/20))
                    if entry['start'] == getattr(obs,'frame',-1):
                        self.search_plan.previous = obs.image
            if receipt.get('replaced') and ran:
                ran['replaced'] = True
        if receipt.get('dropped') and ran:
            ran['ack'] = 'dropped'
        if self.next_entry is not None and 'board' in self.next_entry:
            e = self.next_entry
            e['accepted'] = (receipt.get('ok') is True and receipt.get('tool') == e['tool']
                             and not receipt.get('notice') and not receipt.get('dropped'))
        if receipt.get('dropped') and ran and 'board' in ran:
            ran['accepted'] = False
        if self.next_entry is not None:
            self._finish(self.run_entry)
            self.run_entry, self.next_entry = self.next_entry, None
            self.lat_est = _clamp(0.7 * self.lat_est + 0.3 * (el - self.run_entry['t']), 0.2, 1.5)
            self.commit_until = el + self.run_entry['commit']
        prog = getattr(obs, 'program', None) or []
        self.ctl_tail_pending = (len(prog) > 2 and prog[-2]['keys'] and not any(p['buttons'] for p in prog)
                                 and prog[-2]['start_frame'] > (getattr(obs, 'frame', None) or receipt.get('frame') or 0))
        started = self.run_entry if self.run_entry is not ran else None
        # The newly accepted input cannot explain the picture at its own start frame.
        if (self.pending_plan and not self.turn_hold and ran and ran['source'] == 'Actor'
                and ran.get('ack') == 'accepted' and ran.get('start') is not None
                and ran['t'] >= self.plan_t and ran['start'] < obs.frame
                and any(op['op'] not in ('wait', 'move') for op in ran.get('ops') or ())):
            self.actor_advanced = True
        self._timeline(ran, started, obs, receipt, prog)
        if (started and started['ack']=='accepted' and started.get('start') is not None and started['start']==getattr(obs,'frame',-1)
                and not receipt.get('dropped') and started['tool']=='click'):
            if started.get('source')=='Actor':
                self.actor_clicks.append(started)
            elif 'target' in started:
                started['click_frame'] = obs.image
        self.win_active = max(self.win_active, active)
        # Small moving pieces can be invisible to the whole-frame mean.
        self.turn_still = self.turn_still + 1 if active < FROZEN_EPS and not local_motion else 0
        previous, self.prev_small = self.prev_small, small
        skey = _screen_key(small)

        refused = _refusal(getattr(obs, 'last_action', None))
        submitted = self.run_entry if self.run_entry is not ran else None
        if submitted and submitted['tool'] == 'sequence':
            if submitted['ack'] == 'refused':
                self.seq_refusals += 1
                if self.seq_refusals >= 3:
                    self.use_sequence = False
            elif submitted['ack'] == 'accepted':
                self.seq_refusals = 0

        actor_box = self.fbox
        if live or not cached or cached[0] != obs.image:
            self._update_crop(frame, W, H, crop)
        self.play.observe(el, frame, obs.image, self.fbox, getattr(obs, 'held', None) or {}, receipt,
                          submitted['cmd'] if submitted else None,history_preview if predicted_box==self.fbox else None)
        boundary = self._live_change(previous, small, delta, el, refused)
        if boundary is None or boundary:
            self.loss_check = None
        if (boundary is None or boundary) and self.ctl:
            self.ctl.effect = None
            self.ctl.reset_review()
            self.ctl.inspection = self.ctl.observation = None
            self.macro_note = ''
        if boundary is None:
            self.mode = 'scene-check'
            if any((getattr(obs,'held',None) or {}).get(k) for k in ('keys','buttons')):
                return self._send(parse_program('wait 100'), W, H, el, skey), 0.0
            return Action('skip'), 0.0
        if boundary:
            delta = max(delta, BIG_CHANGE + 1e-6)
            self.coach_reply_can_act = False
            if self.frames and self.steps > 2:
                self.big_before = (self.frames[-1][0], self.frames[-1][1], el)   # the screen just before a scene change
        if boundary or self.ctl or self.turn_hold or actor_box != self.fbox:
            self.convo.actor_intervals = ()
        elif (self.pending_plan and ran and ran.get('source')=='Actor' and ran.get('ack')=='accepted'
              and ran.get('start') is not None and self.frames and not receipt.get('dropped')
              and ran['start']==round(self.frames[-1][0]*20) and ran['start']<obs.frame
              and len(ran.get('ops') or ())==1 and el-self.frames[-1][0]<=1):
            # Immutable JPEG references; compute evidence only off the live path on a tool follow-up.
            row = (self.frames[-1],el,obs.image,self.fbox,ran['cmd'])
            self.convo.actor_intervals = (*self.convo.actor_intervals[-3:], row)
        self.frames.append((el, obs.image))
        if not boundary and delta > BIG_CHANGE:
            delta = 0.0  # returned to the pre-flash view
        held = ran['cmd'] if ran is not None and el - ran['t'] < 2.0 else None
        self._observe_controller(frame, el, held, delta > BIG_CHANGE, reduced if predicted_box==self.fbox else None)
        self.steps += 1

        if not MANAGER.ready():   # model server still loading or restarting: cheap probes, no model
            self.mode = 'no-model'
            ops = parse_program(UNSTICK[self.unstick_i % len(UNSTICK)])
            self.unstick_i += 1
            return self._send(ops, W, H, el, None), 1.0

        if self.turn_hold or (self.ctl and self.ctl.on):
            self.frozen = 0  # Only count consecutive Actor decision windows.
        since = None if self.plan_t is None else el - self.plan_t
        need_plan = (since is None or since >= (CTL_PLAN_EVERY_S if self.ctl is not None and self.ctl.on
                                               else T('PLAN_EVERY_S'))
                     or (self.frozen >= 3 and since >= T('PLAN_MIN_GAP_S'))
                     or (delta > BIG_CHANGE and since >= T('PLAN_MIN_GAP_S'))
                     or (self._looping() and since >= T('PLAN_MIN_GAP_S')))

        if self.pending_plan is not None:
            fut, fut_epoch = self.pending_plan
            if fut.done():
                try:
                    advice = fut.result()
                except Exception as e:
                    print('coach error:', repr(e)[:200])
                    advice = ''
                self.pending_plan = None
                if fut_epoch == self.game_epoch and advice and (not self.coach_reply_can_act or
                        self.plan_t is None or el - self.plan_t > self.convo.lifetime
                        or (self.convo.deadline is not None and time.monotonic() >= self.convo.deadline)):
                    self.ignored = 'Previous reply ignored after scene change or timeout. No code or ACT from it ran.'
                elif fut_epoch == self.game_epoch and advice:
                    if self.convo.deep and self.turn_hold:
                        self.turn_t = el
                    self._read_advice(advice, self.plan_t, allow_actions=self.coach_reply_can_act)
                    if self.coach_reply_can_act and self.ctl is not None and self.ctl.on:
                        self.ctl.feedback_from = (el, self.ctl.n)
        if self.search_plan is not None:
            fast = self.search_plan.policy and self.search_plan.entry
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
            if preview is not None and self.search_plan is not plan:
                _discard_preview(preview)
                preview = None
            if self._check_search(frame, el, obs, receipt, tick_deadline, early_grid, preview):
                self.mode = 'turn-wait'
                return Action('skip'), 0.0
        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            # turns: ask again once the coach's move has played and the screen has settled
            need_plan = (self.turn_ops is None and self.turn_until is not None and el >= self.turn_until
                         and (self.turn_still >= 3 or el >= self.turn_until + TURN_SETTLE_MAX_S))
        if self.ctl is not None and self.ctl.on:
            observed_from, calls_at_reply = self.ctl.feedback_from
            # A plan made at the old cadence can still be due on the same frame as a new controller.
            if el - observed_from < CTL_PLAN_EVERY_S or self.ctl.n <= calls_at_reply:
                need_plan = False
            if self.ctl.blind() and not self.ctl.blind(31):
                need_plan = True
        if need_plan or self.ctl_handoff:
            self._request_coach(info, el, refused, frame)

        # The coach's controller plays every grid point between model replies (variant C).
        if self.ctl is not None and self.ctl.on:
            calls = self.ctl.n
            paired = self.ctl.paired(ran, getattr(obs,'frame',None), frame, self.fbox, el)
            res = self._ctl_step(frame, el, delta, refused, W, H, skey, paired)
            if res and self.ctl and self.ctl.on and self.ctl.n > calls and not self.ctl.errors:
                c = self.ctl
                lost = c.measure(frame, self.fbox, el, getattr(obs, 'held', None), c.trace[-1][0], ran, started, getattr(obs, 'frame', None))
                if lost:
                    self.loss_check = (c.owner, el, lost)
                    c.inspection = None
            if res is not None:
                return res
            # The controller stopped on this tick. A busy coach gets the reason at its next free slot.
            self._request_coach(info, el, refused, frame)

        # Turns mode: the coach's move is the only input until its next reply.
        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            waiting_search = (self.pending_plan and self.convo.deep and self.coach_reply_can_act
                              and el-self.plan_t <= self.convo.lifetime
                              and time.monotonic() < self.convo.deadline)
            if not waiting_search and el - self.turn_t > COACH_STALE_S + 15.0:
                self.turn_before = self.turn_window = None
                if self.turn_ops:
                    self.unsent = "Not sent (timeout): " + fmt_program(self.turn_ops)
                self.turn_hold, self.turn_ops = False, None     # no reply for too long: the actor plays
            elif self.turn_ops:
                first = self.turn_until is None
                reason = ''
                if not first and self.search_plan is None:
                    held = getattr(obs, 'held', None) or {}
                    if refused or receipt.get('dropped') or receipt.get('ok') is False:
                        reason = 'previous input refused or dropped'
                    elif (held.get('keys') or held.get('buttons') or getattr(obs, 'program_left_s', 0)
                          or el < self.turn_until - TURN_SETTLE_S or receipt.get('run_frame') == getattr(obs, 'frame', -1)):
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
                if self.search_plan is not None:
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
                        self.search_report.append('Stopped before submission: '+str(self.unsent or 'no action')+'. Not sent: '+fmt_program(ops+(rest or [])))
                        self.search_plan = self.turn_ops = None
                    else:
                        self.search_plan.entry = self.next_entry
                        if self.search_plan.policy:
                            BACKGROUND_COACH.pool.submit(_prime_repeat, self.search_plan.screen_policy)
                        if self.search_plan.screen_policy:
                            self.search_plan.previous = obs.image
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

        # Tool follow-ups increment convo.turns before the first decision finishes.
        # Use the request's board ownership until completion or autonomous motion.
        if (self.pending_plan and self.convo.repeat_allowed
                and self.coach_reply_can_act and (self.turn_still or el == self.plan_t)
                and el-self.plan_t < COACH_STALE_S):
            self.mode = 'turn-wait'
            return Action('skip'), 0.0

        # Let the timed part of the running program finish: a reply now would cut it (the model plans
        # "move, then jump"; without this only the first ~0.4 s of every program ever ran).
        if (self.run_entry is not None and el + self.lat_est < self.commit_until - 0.05
                and delta <= BIG_CHANGE and not refused):
            self.mode = 'commit'
            return Action('skip'), 0.0

        self.frozen = self.frozen + 1 if self.win_active < FROZEN_EPS else 0
        self.win_active = 0.0

        if (self.frozen >= UNSTICK_AFTER and self.frozen % 2 == 0
                and (coach_reads_menu(self.notes) or (self.frozen >= 60 and self.frozen % 8 == 0))):
            self.mode = 'unstick'
            text = UNSTICK[self.unstick_i % len(UNSTICK)]
            self.unstick_i += 1
        else:
            self.mode = 'act'
            img = self._view(frame)
            try:
                text = MANAGER.generate(SYSTEM_ACT, [img], self._act_prompt(info, el, refused, skey), '',
                                        T('ACT_MAX_TOKENS'), 'line')
            except Exception as e:
                print('actor error:', repr(e)[:160])
                text = ''

        ops = parse_program(text)
        if self.mode == 'act' and not ops and self.frozen < 3:
            good = self._last_good()
            if good:
                ops, self.mode = good, 'repeat'   # no dead turn: keep playing what last moved the screen
        return self._send(ops, W, H, el, skey), T('ACT_SECONDS')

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
        if entry['source'] == 'Controller' and self.ctl and action.tool != 'skip':
            entry['owner'] = self.ctl.owner
            if len(ops) > 1 and action.tool == 'sequence':
                entry['stages'] = tuple(bool(s.get('keys') or s.get('buttons')) for s in action.params['steps'])
            elif action.tool == 'sequence' and len(ops) == 1 and ops[0]['op'] == 'drag':
                entry['drag'] = True
            elif len(ops) == 1 and ops[0]['op'] in ('hold', 'tap', 'move', 'click'):
                entry['pointer_xy'] = ops[0].get('xy')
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
        if opening and not turn and self.mode in ('act','repeat','unstick') and action.tool!='skip':
            # A title gesture can become a skip. Observe the settled result before another action.
            self.turn_hold, self.turn_ops, self.turn_t = True, None, el
            self.turn_until = el + self.lat_est + self.last_prog_s + TURN_SETTLE_S
            self.coach_reply_can_act = False
        self.next_entry = entry
        return action

    def _timeline(self, ran, started, obs, receipt, prog):
        """Use the SDK schedule, including shifts caused by the inherited input state."""
        self.macro_wait = False
        tick = getattr(obs, 'frame', None)
        if not self.ctl or not self.ctl.on:
            return
        if started and started.get('owner') == self.ctl.owner:
            self.ctl.receipts.append(started)
        if tick is None or receipt.get('dropped') or receipt.get('notice') or not getattr(obs, 'image', None):
            self.ctl.effect = None
            return
        if started and started.get('owner') == self.ctl.owner and started.get('ack') == 'accepted':
            if self.ctl.first_input is None and receipt.get('frame') == tick:
                self.ctl.first_input = (tick / 20, obs.image, self.fbox)
                if self.ctl.takeover is None:
                    self.ctl.takeover = tick / 20
            start = receipt.get('frame')
            if start is None and prog:
                start = prog[0]['start_frame']
            if start == tick and prog and prog[0]['start_frame'] == start:
                started['start'] = start
                stages = started.get('stages')
                if stages and len(prog) <= len(stages):
                    # program starts at the currently held step. Earlier steps ran at this same boundary.
                    times = [start] * (len(stages)-len(prog)) + [p['start_frame'] for p in prog]
                    started['starts'] = [t for t, active in zip(times, stages) if active]
                elif 'queries' in started:
                    held = getattr(obs, 'held', None)
                    keys = {k for p in prog for k in p['keys']}
                    buttons = {b for p in prog for b in p['buttons']}
                    if held and len(keys) + len(buttons) > 1:
                        # Only a simultaneous hold, never a union of successive stages.
                        ops = parse_program(started['cmd'])
                        p = prog[0]
                        if (len(ops) == 1 and ops[0]['op'] == 'hold'
                                and keys == set(ops[0]['keys']) == set(held['keys']) == set(p['keys'])
                                and buttons == set(ops[0]['buttons']) == set(held['buttons']) == set(p['buttons'])
                                and (not buttons or list(held.get('pointer') or []) == [p.get('x'), p.get('y')])
                                and not any(q['keys'] or q['buttons'] for q in prog[1:])):
                            started['chord'] = True
                    elif held:
                        # A move is a distinct input. Never attribute a chord to one key.
                        move = started['cmd'].startswith('move ') and held.get('pointer') is not None
                        started['single'] = (set(held['keys']) == keys and set(held['buttons']) == buttons
                                             and bool(keys or buttons or move))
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
        """Remember low visible change only for acknowledged, uninterrupted Actor input."""
        if (e and e.get('ops') and e['key'] and e.get('ack') == 'accepted' and not e.get('replaced')
                and e['change'] is not None and e['active'] < FROZEN_EPS):
            self.noop.setdefault(e['key'], set()).add(e['cmd'])

    def _last_good(self):
        for e in reversed(list(self.log)[-5:]):
            if (e['ops'] and e.get('ack')=='accepted' and not e.get('replaced') and not e.get('unsent')
                    and e['change'] is not None and e['active'] >= FROZEN_EPS):
                return e['ops']
        return None

    @staticmethod
    def _comparison(old, new, bounds, xy, size):
        # Mark a copy of the input boundary only. Perception and NOW use clean pixels.
        from PIL import ImageDraw
        pair = Image.new('RGB',(size*2,size))
        for x,im in ((0,old),(size,new)):
            pair.paste(im.crop(bounds).resize((size,size), Image.NEAREST),(x,0))
        u,v = ((round(q*(n-1)/999)-offset+.5)*size/(end-offset)
               for q,n,offset,end in zip(xy,old.size,bounds,bounds[2:]))
        ImageDraw.Draw(pair).ellipse((u-9,v-9,u+9,v+9),outline='red',width=2)
        return pair

    def _inspect_target(self):
        """A native crop after a visually ineffective turn, anchored to the same action grid."""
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
        if entry.get('click_frame') and not entry.get('replaced') and entry.get('ack')=='accepted':
            old = Image.open(io.BytesIO(entry['click_frame'])).convert('RGB')
            if self.fbox:
                old = old.crop(self.fbox)
            if old.size == im.size:
                return self._comparison(old, im, bounds, (x,y), 512), grid
        return im.crop(bounds).resize((512,512), Image.NEAREST), grid

    def _turn_attempts(self):
        # Compare thumbnails, as in Planner13. Similar thumbnails need not imply identical game state.
        tried = []
        for e in self.log:
            if ('board' in e and e.get('accepted') and not e.get('replaced') and e['box'] == self.plan_box and e['change'] is not None
                    and np.max(np.abs(e['board'] - self.prev_small)) < 32 / 255):
                tried.append(e['cmd'])
        if not tried:
            return ''
        counts = _collections.Counter(tried)
        return 'SDK accepted from similar-looking screens: ' + ' | '.join(
            f'{cmd} x{counts[cmd]}' for cmd in list(dict.fromkeys(reversed(tried)))[:3])

    # -- game-area crop --------------------------------------------------------------------------------
    def _update_crop(self, frame, W, H, crop=None):
        if not CROP or self.full:
            self.box = self.fbox = None
            return
        b = crop.result() if crop else content_box(frame)
        if b is None:                          # the game reaches the page edge: whole frame for this game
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
        """What the model sees: the game area (or the whole frame), at least UPSCALE_TO px, grid on top."""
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

    # -- prompts ---------------------------------------------------------------------------------------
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
                source = e.get('source','')
                if e.get('owner'):
                    source += f"@{e['owner'][1]:.1f}s"
                rows.append(f"  {e['t']:.2f}s {source} {e['cmd'][:90]}{e.get('target_cells','')} / {e['tool']} {state} "
                            f"frame={e.get('start')} observed change={ch}")
            else:
                issue = 'replaced' if e.get('replaced') else e.get('ack','pending')
                suffix = '' if issue=='accepted' else f' [{issue}]'
                rows.append(f"  t={e['t']:.0f}s: {e['cmd'][:90]}{suffix} -> screen change while it ran: {ch}")
            if e.get('unsent'):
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
        text.append('The screenshot is NOW. Your commands:')
        return '\n'.join(text)

    def _request_coach(self, info, el, refused, frame=None):
        if self.pending_plan is None and BACKGROUND_COACH.available():
            remaining = info.get('remaining_s')
            left = 600-el if remaining is None else float(remaining)
            if left<=5 and (left<=2 or not self.turn_hold or self.convo.last_move):
                return
            self.coach_reply_can_act = True
            defer = bool(self.ctl and self.ctl.on and not self.turn_hold and self.convo.guide=='live')
            request = self._plan_request(info, el, refused, frame, defer=defer)
            self.convo.actor_intervals = ()
            self.pending_plan = (BACKGROUND_COACH.start(request), self.game_epoch)
            self.actor_advanced = False
            self.actor_clicks.clear()
            self.plan_t = el
            self.ignored = ''
            self.ctl_note = ''  # consume only after submitting the request
            self.ctl_handoff = None
            if self.ctl and self.convo.guide == 'live':
                self.ctl.reset_review()
                self.macro_note = ''

    def _plan_request(self, info, el, refused, frame=None, *, defer=False):
        started = time.monotonic()
        imgs = self._plan_images(el, frame, defer=defer)
        self.plan_box = self.box if defer else self.view_box
        self.turn_reference = self.frames[-1][1], self.fbox
        text = ([] if self.convo.turns else [self._brief(info)]) + [self._time(info, el)]
        if self.convo.turns:
            pass                  # the conversation holds the coach's earlier replies
        elif self.journal:
            text.append(self._journal_text(el))
        elif self.notes:
            text.append('Your previous notes:\n' + self.notes)
        if not self.convo.turns:
            text.append(OPENING_MODE_PROMPT)
        text.append('Recent inputs (oldest first):\n' + self._log_text(8, receipts=True))
        earlier = [f"{e['start']/20:.2f}s {e['cmd'][:64]}" for e in self.actor_clicks
                   if e['start']<round(el*20) and e['ack']=='accepted' and not any(e is row for row in self.log)]
        if earlier:
            text.append('Earlier Actor clicks accepted since last request (effect unknown): '+'; '.join(earlier[-6:]))
        if self.plan_t is not None and self.ctl and self.ctl.t0 >= self.plan_t:
            text.append(f'Previous Coach snapshot {self.plan_t:.2f}s; installed {self.ctl.t0:.2f}s '
                        f'({self.ctl.t0-self.plan_t:.1f}s later). Check which inputs actually ran.')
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
        # Protect the initial computation on an apparent board, without deciding the mode for the model.
        opening_grid = self.plan_grid and not self.convo.turns and not self.turn_hold
        turns = bool((self.turn_hold or opening_grid) and not (self.ctl and self.ctl.on))
        if turns:
            t = ('Grid detected. Decide whether the game actually waits for input. If time-critical, call decide with mode=live and a plan.'
                 if opening_grid else f'MODE turns: {self.turn_moves} moves so far. Check which actions actually ran.')
            if self.turn_live_prev >= TURN_LIVE_EPS:
                t += (f' But with no input the screen kept changing by itself (up to '
                      f'{100 * self.turn_live_prev:.1f}% a step): if things move on their own, the game is live.')
            text.append(t+' For turns, use the available tools or one ACT. A reset or skip is not proof of success.')
            history = self._turn_attempts()
            if self.turn_evidence:
                text.append(self.turn_evidence)
            if history:
                text.append(history)
        if self.unsent:
            text.append(self.unsent)
            self.unsent = None
        if self.convo.tool_error:
            text.append(self.convo.tool_error)
            self.convo.tool_error = ''
        if self.search_report:
            text.append('Python execution (check your predictions and repair the model):\n' +
                        '\n'.join(self.search_report))
            self.search_report = []
        brief = '' if turns else self._ctl_brief(el, defer and not self.ctl_handoff and self.ctl_track.view is not None)
        if brief:
            text.append(brief)
        if self.ctl_handoff and not turns:
            stopped_at, calls, reason, failed_src = self.ctl_handoff
            if reason not in brief:
                text.append(f'Controller stopped at {stopped_at:.1f}s after {calls} calls: {reason}')
            if failed_src:
                text.append('Failed controller at this stop (not the current status above):\n' + failed_src)
        bb, self.big_before = self.big_before, None
        since = self.plan_t if self.plan_t is not None else -1
        action = self.turn_before[0] if self.turn_hold and self.turn_before else None
        review = self.play.followup()
        if review:
            text.append(review)
        event = self.play.take_event(max(since, action) if action is not None else since, action)
        self.play.reported = el
        if not event and bb and bb[2] > since and self.play.recent:
            self.play.last_event = (el, self.play.recent[-1][1])
        if event:
            before, transient, after, evidence = event
            if 'resembles earlier' in evidence:
                # Keep observed evidence through context drains, never a guessed win/loss.
                trace = ' | '.join(dict.fromkeys(r[3][1][:160] for r in (before,transient)))
                self.play.returns.append(f'{transient[0]:.1f}s {evidence[:110]} Inputs: {trace}')
            self.play.last_event = (after[0], after[1])
        if defer:
            # Freeze the review before the next input. Background rendering never
            # reads a later tracker, crop, or inspection; only the conversation
            # belongs to the worker, exactly as during generation.
            from copy import copy
            snap = copy(self)
            snap.ctl = copy(self.ctl)
            snap.turn_experience = copy(self.turn_experience)
            snap.ctl_track = _live_snapshot(self.ctl_track,el) if self.ctl_track.t==el else None
            if self.loss_check:
                self.loss_check = None
            else:
                self.ctl.inspection = None
            return lambda: snap._render_request(info,el,started,imgs(),text,turns,event,bb,since)
        return self._render_request(info,el,started,imgs() if defer else imgs,text,turns,event,bb,since)

    def _render_request(self,info,el,started,imgs,text,turns,event,bb,since):
        text = [item() if callable(item) else item for item in text]
        now = imgs[-1][1]
        if not (event or bb or self.plan_grid or self.ctl):
            prior = imgs[-2] if len(imgs)>1 else None
            if prior is None and self.opening_sample and not self.convo.turns:
                stamp, data = self.opening_sample
                prior = stamp, self._view(Image.open(io.BytesIO(data)).convert('RGB'),coach=True)
            if prior and prior[0]<el:
                matches = _motion_evidence(prior[1],now)
                if matches:
                    text.append(f'Local motion {prior[0]:.2f}->{el:.2f}s, possible matches on 0..999: '+
                                ' | '.join(f'({q.x},{q.y})->({p.x},{p.y}) size {p.w}x{p.h}' for q,p in matches)+
                                '. Compare with stationary objects. Which motion fits the controls? Test a change of direction '
                                'and verify displacement before trusting an identity. Motion alone could be animation.')
        if event:
            # Transients can hide a version change between two Coach observations.
            handoff = self.ctl.first_input if self.ctl and self.ctl.on and not turns else None
            before, transient, after, evidence = event
            anchored = (handoff and handoff[0] == self.ctl.takeover and handoff[2] == self.fbox
                        and len(imgs)>1 and imgs[0][0] == handoff[0] and imgs[0][0]<el)
            prior = imgs[0]
            imgs = [(r[0], self._view(Image.open(io.BytesIO(r[2])).convert('RGB'), coach=True))
                    for r in (before, transient, after) if r[0] < el] + imgs[-1:]
            labels = ['Approach', 'During change', 'After event (historical)'][:len(imgs)-1]
            for (t, im), label in zip(imgs, labels+['NOW, act here']):
                im.info['event_label'] = f'{label} at {t:.2f}s'
            text.append(self.play.describe(event, el))
            text.append('Approach to transient only. ' + change_report(imgs[0][1], imgs[1][1]))
            if anchored and all(t!=prior[0] for t,_ in imgs):
                imgs.append(prior)
                imgs.sort(key=lambda item:item[0])
        elif bb and bb[2] > since:
            imgs = [(bb[0], self._view(Image.open(io.BytesIO(bb[1])).convert('RGB'), coach=True)), imgs[-1]]
            text.append(f'Scene boundary: pre-change {bb[0]:.2f}s, then NOW. If the attempt ended, '
                        'review it as a failure and improve the preceding action. Use current controls.')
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
        detail = self._inspect_target()
        if detail is not None:
            zoom, bounds = detail
            text[-1] = text[-1].replace("NOW (last)", "NOW")
            text.append(f'Input detail, bounds x1,y1,x2,y2={bounds}. '
                        'Use the full NOW grid for all actions.')
            zoom.info['event_label'] = ('Before SDK click (red ring) | NOW at same location. Check aim before repeating.'
                                        if zoom.width>zoom.height else 'NOW detail, not action coordinates')
            imgs.append((el, zoom))
        elif not self.turn_hold and self.loss_check:
            owner, stamp, (note, pair) = self.loss_check
            self.loss_check = None
            source = 'current' if self.ctl and self.ctl.owner == owner else 'previous'
            text[-1] = text[-1].replace("NOW (last)", "NOW")
            text.append(f'Historical {source} controller, not NOW. '+note)
            pair.info['event_label'] = f'Loss check through {stamp:.1f}s, not NOW'
            imgs.append((stamp, pair))
        elif not self.turn_hold and self.ctl and self.ctl.inspection:
            note, pair = self.ctl.inspection
            self.ctl.inspection = None
            text[-1] = text[-1].replace("NOW (last)", "NOW")
            text.append(note)
            pair.info['event_label'] = 'Controller inspection'
            imgs.append((el, pair))
        elif not turns and self.ctl and self.ctl.response_pair:
            old, new, box, xy, note = self.ctl.response_pair
            if box == self.fbox:
                if box:
                    old, new = old.crop(box), new.crop(box)
                side = min(256,*old.size)
                x,y = (max(0,min(n-side,round(q*(n-1)/999)-side//2)) for q,n in zip(xy,old.size))
                pair = self._comparison(old,new,(x,y,x+side,y+side),xy,256)
                pair.info['event_label'] = note+' SDK interval: before (ring) | after, same area. Not NOW or proof of cause.'
                text[-1] = text[-1].replace('NOW (last)', 'NOW')
                imgs.append((el,pair))
        if self.turn_experience.panel is not None:
            text = [s.replace('NOW (last).','NOW.') for s in text]
            text.append('Last image: changed margins only, timestamped BEFORE above AFTER for each input. '
                        'Compare visible counters with the same input and nearby lost/new marks. Ignore unrelated animation.')
            self.turn_experience.panel.info['event_label'] = 'Counters: before above after, paired by time'
            imgs.append((el,self.turn_experience.panel))
        for t, im in imgs:
            im.info.setdefault('event_label', f'{"NOW" if im is now else "History"} at {t:.2f}s')
        text = '\n'.join(text)
        controls = str(info.get('controls', ''))
        skip = re.search(r'\b(?:drag|swipe) (left|right|up|down) to skip\b[^.]*'
                         r'\b(?:do not count|no points|no credit)\b', controls, re.I)
        self.opening_drag = skip[1].lower() if skip else None
        self.skip_direction = self.opening_drag if self.plan_grid else None
        if skip and not self.plan_grid:
            text += ('\nA navigation gesture can skip without credit. Check NOW. For a static page '
                     'use MODE: turns and only one explicitly requested gesture. Wait through transitions.')
        if self.plan_grid and turns:
            xs, ys = self.plan_grid
            _board_overlay(now, xs, ys)
            text += (f'\nGRID {len(xs)-1}x{len(ys)-1} on NOW: yellow labels col,row from 0. '
                     'For turns board targets use decide with act="cell c r". Never use click with cell indices. click X Y uses 0..999 screen units.')
            # Opening gestures may have a different meaning before a board is visible.
            if skip:
                text += (f'\nControls: do not drag {self.skip_direction} to skip. Skips earn no credit. '
                         'After solving, wait for automatic advance before any navigation.')
            if self.turn_hold:
                text += (' Compare the last prediction with observed changes. Correct LEARNED from actual inputs, '
                         'keep useful prefixes and recheck what moves together before chaining.')
        c = self.convo
        c.coding = bool(turns and self.plan_grid)
        c.probe_board = None
        c.repeat_allowed = c.coding
        if c.coding:
            c.snapshot = (*c.snapshot[:3], self.plan_grid)
        # Open the long budget after a probe, never on the opening live grid
        # or during controller ownership. The output type is unknown before decoding.
        c.deep = bool(c.coding and (c.programming or c.reader.pending or any(a is not None for a in c.reader.moves)))
        rem = info.get('remaining_s')
        c.remaining = max(0., min(600.-el, float(rem)) if rem is not None else 600.-el)
        c.last_move = bool(self.turn_hold and c.remaining<=5)
        c.lifetime = min(c.remaining-(.8 if c.last_move else 2), SEARCH_LIFETIME if c.deep else COACH_STALE_S)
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
        if c.deep and not c.last_move:
            text += ('\nUse the extra budget only for reusable code or hard search. '
                     'For simple probes or known moves act promptly. Test learned rules on history before play.')
        track = 'board' if c.coding else 'manual' if turns else 'live'
        tr = self.ctl_track
        c.preview = None
        c.observed_t = el
        c.senses = (_live_snapshot(tr,el) if track=='live' and tr is not None and tr.view is not None and tr.t==el else None)
        guide = _mode_guide(track)
        if turns and c.helpers:
            text += '\nReusable: ' + _signatures(c.helpers)
        c.recovery_head = self._brief(info)+'\n'+guide+'\n'
        trims = c.trims
        self._convo_trim(info, el, imgs, text+'\n'+guide)
        if c.guide != track or c.trims != trims or not c.messages:
            text += '\n'+guide
            c.guide = track
        return (SYSTEM_PLAN, [im for _, im in imgs], text, '', T('PLAN_MAX_TOKENS'), 'plan',
                None, self.convo)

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
        # Ignore a cursor or distant animation. Compare the same normalized patch.
        def patch(im):
            x, y = (round(v*(n-1)/999) for v,n in zip(xy,im.size))
            r = max(1, min(im.size)//24)
            area = max(0,x-r), max(0,y-r), min(im.width,x+r+1), min(im.height,y+r+1)
            return np.asarray(im.crop(area).resize((32,32)), np.int16)
        return (np.abs(patch(before)-patch(now)).max(-1) > CTL_TOL).mean() > .5

    def _turn_advice(self, fields):
        """MODE: turns -> the coach's ACT is the only input until its next reply (turn-based games)."""
        mode = fields.get('MODE','').strip()
        turns = _turn_mode(mode)
        act = fields.get('ACT', '')
        if ((turns or (not mode and self.convo.guide in ('board','manual')))
                and re.fullmatch(r'Arrow(?:Left|Right|Up|Down)', act.strip(), re.I)):
            act = 'tap '+act.strip()
            fields = dict(fields, ACT=act)
        if re.search(r'\bcell\b', act, re.I):
            try:
                act = _map_cells(act, self.plan_grid)
            except ValueError as exc:
                self.unsent = f'Not sent ({exc}): {act}'
                act = ''
        ops = parse_program('ACT: ' + act) if act else []
        busy = self.ctl is not None and self.ctl.on
        self.turn_live_prev, self.turn_live = self.turn_live, 0.0


        mouse = any(o.get('op') in ('click', 'clicks', 'drag') or (o.get('op') == 'hold' and o.get('buttons'))
                    for o in ops)
        # A single key probe also works on a detected board.
        waiting = (self.turn_hold or (busy and turns)) and ops and all(o['op'] == 'wait' for o in ops)
        single = (self.turn_hold and len(ops) == 1 and ops[0]['op'] == 'tap' and ops[0]['n'] == 1
                  and re.fullmatch(r'tap\s+(?:[^\s;|]+|[;|])(?:\s+1)?', _command_line(fields['ACT']), re.I))
        if (self.turn_hold and fields.get('_passive') and turns
                and [o['op'] for o in ops] == ['wait', 'tap'] and ops[1]['n'] == 1):
            canonical = fmt_program(ops).lower()
            single = _command_line(fields['ACT']).lower() in (canonical, canonical + ' 1')
        keyboard = (self.convo.coding or self.convo.guide is not None) and len(ops)==1 and ops[0]['op']=='tap' and ops[0]['n']==1
        # A bare single-key probe inherits an already established turns session.
        if (single and 'MODE' not in fields and fields.get('_passive') and not busy
                and self.convo.guide in ('board','manual')):
            turns = True
        valid = mouse or waiting or single or keyboard
        # Yield only when a real turn is ready. A malformed ACT cannot evict working code.
        if busy and turns and valid and fields.get('_passive'):
            self._ctl_stop('coach switched to turns', self.last_elapsed)
            self.turn_t = self.last_elapsed
            busy = False
        if self.convo.guide in ('board','manual') and not busy and (
                not mode or turns and not valid):
            self.turn_hold = True
            self.convo.tool_error = 'No valid ACT; nothing sent. Call decide with a valid act or use python.'
            self.turn_ops, self.turn_until, self.turn_t = None, self.last_elapsed, self.last_elapsed
            return
        if turns and valid and not busy:
            self.turn_hold, self.turn_ops, self.turn_until = True, ops, None
            if keyboard and fields.get('PLAN'):
                ops[0]['hypothesis'] = fields['PLAN'][:160]
            if mouse or keyboard:
                self.turn_t = self.last_elapsed
        else:
            self.turn_hold, self.turn_ops, self.turn_until = False, None, None
            self.turn_before = self.turn_window = None

    def _convo_trim(self, info, el, imgs, text):
        """Use actual history usage and reserve for new visual tokens, reasoning and continuation."""
        c = self.convo
        visual = sum(((im.width + 27) // 28) * ((im.height + 27) // 28) for _, im in imgs)
        reserve = visual + len(text.encode()) // 2 + 4096 + int(T('PLAN_MAX_TOKENS'))
        if c.deep:
            reserve += SEARCH_TOKENS - 2800 + 4400
        if c.coding:
            reserve += 2200 + (4800 if c.repeat_allowed and not c.deep else 2800) - 2*int(T("PLAN_MAX_TOKENS"))
        if c.snapshot:
            reserve += 2048 + int(T('PLAN_MAX_TOKENS'))
        if not c.messages or c.tokens + reserve < CONVO_WINDOW:
            return
        # Evict whole exchanges. A tool observation only makes sense with its originating user.
        keep = 0
        cut = len(c.pair_tokens)
        while cut:
            start = cut-1
            while start and c.is_followup(2*start):
                start -= 1
            cost = sum(c.pair_tokens[start:cut])
            if keep and keep + cost > CONVO_KEEP_TOKENS:
                break
            keep += cost
            cut = start
        if not cut:
            return
        kept = [m.copy() for m in c.messages[2*cut:]]
        c.pair_tokens = c.pair_tokens[cut:]
        head = (self._brief(info) + '\n' + self._journal_text(el) + '\n(The earlier turns of this game were '
                'dropped to save memory; the replies listed above are yours from them.)\n\n')
        if self.play.returns:
            head += ('Observed possible returns, not proof of death. Recheck the last decision before each:\n'
                     + '\n'.join(self.play.returns) + '\n')
        first = kept[0]
        if isinstance(first['content'], list):
            first['content'] = [part.copy() for part in first['content']]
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
        """Changed pixels in colour on dark grey; None when (almost) nothing changed or sizes differ."""
        try:
            if prev.size!=cur.size:
                return None
            from PIL import ImageChops
            a,b = prev.convert('RGB'),cur.convert('RGB')
            r,g,blue = ImageChops.difference(a,b).split()
            mask = ImageChops.lighter(ImageChops.lighter(r,g),blue).point(lambda x:255 if x>DIFF_EPS else 0)
            if mask.histogram()[255] < DIFF_MIN_SHARE * mask.width * mask.height:
                return None
            r,g,blue = np.asarray(b).transpose(2,0,1)
            grey = ((np.arange(766)/3)*.18+12).astype(np.uint8)
            dim = Image.fromarray(grey[r.astype(np.uint16)+g+blue]).convert('RGB')
            return Image.composite(b,dim,mask)
        except Exception as e:
            print('diff image error:', repr(e)[:120])
            return None

    def _journal_text(self, el):
        """The coach's memory of this game: its last replies, oldest first, with their age."""
        rows = []
        for t, f in self.journal:
            parts = [f'{k}: {f[k]}' for k in ('SCREEN', 'LEARNED', 'PLAN', 'MODE', 'ACT') if f.get(k)]
            rows.append(f'[{max(0.0, el - t):.0f} s ago] ' + ' | '.join(parts))
        while len(rows) > 1 and sum(len(r) + 1 for r in rows) > JOURNAL_MAX_CHARS:
            rows.pop(0)
        return ('Your replies so far in this game (oldest first; this is your memory of the game: build on '
                'what you established, and change it where the screenshots now contradict it):\n' + '\n'.join(rows))

    def _early_grid(self, frame, el, obs, receipt):
        """A queued path may advance only after two matching observations on released input."""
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
        # A provisional observation must not allocate IDs in the live reader.
        trial = BoardReader()
        trial.shape = self.convo.reader.shape
        trial.tiles = self.convo.reader.tiles.copy()
        if trial.read(frame.crop(crop) if crop else frame,grid) != expected or len(trial.tiles)!=len(self.convo.reader.tiles):
            return
        e['preview_match'] = el
        if self.turn_still and last is not None and 0 < el-last <= .201:
            return grid

    @staticmethod
    def _same_view(image, frame, crop, op):
        ref = Image.open(io.BytesIO(image)).convert('RGB')
        if crop: ref,frame = ref.crop(crop),frame.crop(crop)
        if np.abs(_small(ref)-_small(frame)).mean() >= FROZEN_EPS:
            return False
        for key in ('xy','xy2'):
            if key in op:
                x,y = (round(v*(d-1)/999) for v,d in zip(op[key],frame.size))
                box = (x-16,y-16,x+16,y+16)
                if np.abs(np.asarray(ref.crop(box),np.int16)-np.asarray(frame.crop(box))).mean()>DIFF_EPS:
                    return False
        return True

    def _policy_snapshot(self, plan, image, crop):
        import copy
        state = copy.copy(self.convo)
        state.reader = copy.copy(self.convo.reader)
        for name in ('tiles','history','moves','boundaries'):
            setattr(state.reader,name,getattr(state.reader,name).copy())
        state.snapshot = (image,plan.previous,crop,self.plan_grid)
        return state

    @staticmethod
    def _next_policy(state, plan, cur, current, expected):
        state.reader.record(plan.entry['cmd'],plan.start,cur,state.snapshot[-1],expected)
        return _repeat_job(state,'TOOL: python\nrepeat('+plan.policy+')',cur,plan.memory,current)

    def _preview_grid(self, state, plan, frame):
        # Work only on a detached reader. The foreground still owns all SDK checks.
        _,_,crop,grid = state.snapshot
        if isinstance(grid,_GutterGrid) and not grid.visible(frame):
            return
        known = len(state.reader.tiles)
        current = frame.crop(crop) if crop else frame
        cur = state.reader.read(current,grid)
        if cur is None or len(state.reader.tiles)!=known or cur==plan.start:
            return
        # Only a visible gutter grid already passed its viewport check.
        job = self._next_policy(state,plan,cur,current,None) if isinstance(grid,_GutterGrid) else None
        return current,cur,job

    def _check_search(self, frame, el, obs, receipt, tick_deadline=0, early_grid=None, preview=None):
        from concurrent.futures import wait
        plan = self.search_plan
        reason = ''
        e = plan.entry
        held = getattr(obs,'held',None) or {}
        crop = self.turn_reference[1]
        remaining = (getattr(obs,'info',None) or {}).get('remaining_s')
        # No provisional output or private state survives a changed frame. Allow
        # at most one speculative job, then use the normal settled-frame path.
        if plan.screen_policy and e and e.get('early') == 'pending' and plan.observed != obs.image:
            e['early'] = 'discarded'
            _discard_job(plan.pending)
            plan.pending = None
        if el>=598 or remaining is not None and float(remaining)<=2:
            reason = 'game budget exhausted'
        elif plan.policy and self.ctl and self.ctl.on:
            reason = 'live controller took control'
        elif receipt.get('dropped') or (e and receipt.get('ok') is False):
            reason = 'SDK refused or dropped input'
        elif plan.policy and plan.pending is not None and not plan.pending.done() and (plan.screen_policy or not wait(
                [plan.pending], timeout=max(0,min(.05,tick_deadline-time.monotonic()-.05))).done):
            return True
        elif frame.size != plan.size or (not plan.policy and len(plan.steps)>1
                and plan.steps[0][1] is None and self.fbox != crop):
            reason = 'viewport changed'
        elif e and (e.get('ack')!='accepted' or e.get('replaced') or e['change'] is None
                    or receipt.get('dropped') or e.get('accepted') is False):
            state = ('dropped' if receipt.get('dropped') else 'replaced before completion' if e.get('replaced')
                     else 'outcome not observed' if e.get('ack')=='accepted' else e.get('ack','unknown'))
            reason = f"unverified SDK execution: {e['cmd']} ({state})"
        elif held.get('keys') or held.get('buttons') or getattr(obs,'program_left_s',0):
            # Let a preceding program finish before validating the first board.
            if not e and el < self.turn_t + TURN_SETTLE_MAX_S:
                return True
            reason = 'previous input still active'
        elif plan.screen_policy:
            same_tick = plan.pending is None
            ready = self.turn_still >= 2
            can_start = (not ready and e and not e.get('early') and same_tick
                         and len(getattr(obs,'frames',None) or []) >= 2
                         and _jpeg_of(obs.frames[-2]) == obs.image)
            if crop != self.fbox or not self.coach_reply_can_act:
                reason = 'viewport or scene changed'
            elif not e:
                # A long first computation can leave even a discrete screen obsolete.
                if not self._same_view(plan.previous, frame, crop, self.turn_ops[0]):
                    reason = 'screen changed during planning'
            elif (not ready and not can_start) or e.get('start') is None or (getattr(obs,'frame',0) or 0)<=e['start']:
                if el < self.turn_t + TURN_SETTLE_MAX_S:
                    return True
                reason = 'no settled observation after input'
            elif plan.pending is None:
                import copy
                state = copy.copy(self.convo)
                state.snapshot = (obs.image,plan.previous,crop,None)
                last = dict(cmd=e['cmd'],ack=e['ack'],start_frame=e['start'],frame=obs.frame)
                if not ready:
                    e['early'] = 'pending'
                plan.observed = obs.image
                plan.pending = _repeat_job(state,'TOOL: python\nrepeat('+plan.policy+')',memory=plan.memory,
                    current=frame.crop(crop) if crop else frame,last=last)
                plan.observed_frame = obs.frame
                if not ready:
                    return True
                if not wait([plan.pending],timeout=max(0,min(.10,tick_deadline-time.monotonic()-.02))).done:
                    return True
            if not reason and e:
                self.search_report = self.search_report[:1]+self.search_report[1:][-10:]
                self.search_report.append(f"{e['cmd']} accepted f{e['start']} observed f{plan.observed_frame}; "
                                          f"screen delta {e['change']:.1%}")
                try:
                    proposal = plan.pending.result()
                except Exception as exc:
                    proposal = 'Policy error: '+str(exc)[:200]
                if not isinstance(proposal,_GridPlan) or not proposal.screen_policy or proposal.policy!=plan.policy:
                    reason = str(proposal)[:500]
                else:
                    op = proposal.steps[0][0]
                    if proposal.note: self.search_report.append(proposal.note)
                    self.turn_ops = [op]
                    identical = self.repeat_frame and frame is self.repeat_frame[1] and plan.observed == obs.image
                    if not (same_tick or identical) and not self._same_view(plan.observed, frame, crop, op):
                        reason = 'screen changed during computation'
                    elif op==plan.steps[0][0] and self._same_view(plan.previous,frame,crop,op):
                        reason = 'same action proposed on unchanged screen'
                    else:
                        plan.memory,plan.steps,plan.pending = proposal.memory,proposal.steps,None
        elif e and plan.policy and plan.pending is None and not e.get('sampled') and (
                not self.turn_still or (e.get('tool')=='press_key' and
                (len(getattr(obs,'frames',()) or ()) < 3 or
                 any(_jpeg_of(f)!=obs.image for f in obs.frames[-3:])))):
            # Key release may precede the final animation frame. Observe once before computing.
            e['sampled'] = True
            return True
        elif e and self.turn_still < 3 and not plan.policy and early_grid is None:
            reason = 'board still moving'
        else:
            # The ordinary crop can grow by a few pixels. Recheck the physical
            # grid in the original viewport used to compile the whole plan.
            grid = early_grid or self.plan_grid
            ahead = preview.result() if preview is not None and not preview.cancel() else None
            if early_grid is None and not (plan.policy and isinstance(grid,_GutterGrid) and (ahead or grid.visible(frame))):
                grid,self.board_cache = _board(frame,crop,self.board_cache,self.desc)
            # During a slide the tiles can briefly cover the gutters. Never
            # act on the cached matrix; wait for a readable current frame.
            if not grid and el < (self.turn_until if e else self.turn_t) + TURN_SETTLE_MAX_S:
                return True
            if not grid or any(len(a)!=len(b) or max(abs(x-y) for x,y in zip(a,b))>.01
                               for a,b in zip(grid,self.plan_grid)):
                reason = 'grid changed or lost'
            else:
                known = len(self.convo.reader.tiles)
                if ahead:
                    current,cur,job = ahead
                else:
                    current = frame.crop(crop) if crop else frame
                    cur = self.convo.reader.read(current, self.plan_grid if plan.policy else grid)
                if cur is None:
                    reason = 'visual ID budget exhausted'
                elif not e:
                    if plan.policy and cur != plan.start:
                        # An idle animation can change again during a replan. Re-evaluate
                        # from BEFORE the first call; never advance mem for an unsent move.
                        if plan.pending is None or plan.observed != cur:
                            if plan.pending is not None and el-self.turn_t >= TURN_SETTLE_MAX_S:
                                reason = 'opening board kept changing; no input sent'
                            else:
                                state = self._policy_snapshot(plan,obs.image,crop)
                                plan.observed = cur
                                plan.pending = _repeat_job(
                                    state,'TOOL: python\nrepeat('+plan.policy+')',cur,
                                    '('+state.scratch+', {})',current)
                                if not wait([plan.pending],timeout=max(0,tick_deadline-time.monotonic()-.02)).done:
                                    return True
                        if not reason:
                            try:
                                proposal = plan.pending.result()
                            except Exception as exc:
                                proposal = 'Policy error: '+str(exc)[:160]
                            plan.pending = None
                            if (isinstance(proposal,_GridPlan) and proposal.policy==plan.policy
                                    and proposal.start==cur):
                                plan.start,plan.steps,plan.memory = cur,proposal.steps,proposal.memory
                                plan.options = proposal.options
                                plan.previous = obs.image
                                self.turn_ops = [plan.steps[0][0]]
                                self.search_report.append('Recomputed first action on current board.')
                            else:
                                reason = 'opening policy stopped: '+str(proposal)[:160]
                    elif plan.policy:
                        plan.pending = None
                    elif cur != plan.start:
                        # Idle animation may cycle back. Never accept a mismatched start.
                        if plan.index==0 and el-self.turn_t < TURN_SETTLE_MAX_S:
                            return True
                        reason = 'board changed while computing'
                else:
                    # A released key on a still board can report a no-op without waiting for Coach.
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
                        # A late cascade invalidates the unsent decision. Retry on fresh pixels within the settle budget.
                        if plan.pending is not None and el-self.turn_t >= TURN_SETTLE_MAX_S:
                            reason = 'board kept changing during calculation'
                        else:
                            plan.retried = plan.pending is not None
                            plan.observed = cur
                            plan.pending = job if ahead and job is not None else self._next_policy(
                                self._policy_snapshot(plan,obs.image,crop),plan,cur,current,expected)
                            # After release + one observation, a reactive key policy on familiar
                            # tiles can finish inside this tick. Slow jobs still need revalidation.
                            if (expected is not None or plan.retried or e.get('tool')!='press_key'
                                    or len(self.convo.reader.tiles)!=known or tick_deadline<=time.monotonic()):
                                return True
                            if not wait([plan.pending],timeout=max(0,tick_deadline-time.monotonic()-.02)).done:
                                return True
                    self.convo.reader.record(e['cmd'],plan.start,cur,self.plan_grid,expected)
                    reader = self.convo.reader
                    seen = next((i for i,(_,b,_) in reversed(list(enumerate(reader.history))) if diff and b==cur),None)
                    tag = f' matches board before #{seen}' if seen is not None else ''
                    self.search_report.append(f'#{len(reader.moves)-1} {reader.moves[-1]} ok changes {diff[:5]}{tag}')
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
                                proposal = plan.pending.result()
                        except Exception as exc:
                            proposal = 'Policy error: '+str(exc)[:200]
                        if not isinstance(proposal,_GridPlan) or proposal.policy!=plan.policy:
                            reason = str(proposal)[:500]
                        elif (cur,proposal.steps[0][0]) in plan.recent:
                            reason = 'repeated board and same action'
                        else:
                            plan.memory,plan.options = proposal.memory,proposal.options
                            plan.steps,plan.pending,plan.previous = proposal.steps,None,obs.image
                            self.turn_ops = [plan.steps[0][0]]
                    else:
                        plan.index += 1
                    plan.start = cur
        if reason or not self.turn_ops:
            _discard_job(plan.pending)
            _discard_preview(preview)
            if reason:
                self.search_report.append('Stopped: '+reason.strip()+('. Not sent: '+fmt_program(self.turn_ops) if self.turn_ops else ''))
            self.search_plan = self.turn_ops = None
            self.turn_until = el

    def _read_advice(self, out, el, *, allow_actions=True):
        if not allow_actions:
            return
        if isinstance(out,_DecisionError):
            self.convo.tool_error = str(out)
            if self.turn_hold and self.turn_ops is None and self.turn_until is None:
                self.turn_until = self.last_elapsed
            return
        if isinstance(out,_Install):
            if self.turn_hold or self.convo.guide!='live' or self.search_plan is not None:
                self._missed('Controller not installed: no longer live.')
            else:
                self._install_controller(str(out))
            return
        if isinstance(out,_GridPlan):
            allowed = self.convo.guide=='manual' if out.screen_policy else self.convo.board_actions
            if not allowed:
                self.unsent = 'Python plan not sent: turns observation mode changed.'
                return
            if self.ctl and self.ctl.on:
                self.unsent = 'Python plan not sent: controller owns input.'
                return
            out.entry, out.index = None, 0
            out.size = Image.open(io.BytesIO(self.turn_reference[0])).size
            if out.policy:
                out.recent = deque(maxlen=8)
                out.previous = self.turn_reference[0]
            self.search_plan = out
            self.search_report.append((f'repeat({out.policy}) ' if out.policy else '')+str(out))
            if out.screen_policy and out.note: self.search_report.append(out.note)
            self.turn_hold,self.turn_until,self.turn_t = True,None,self.last_elapsed
            self.turn_ops = [op for op,_ in out.steps]
            return
        # Transport/tool diagnostics are not observations, tactics or requests to switch modes.
        if out in (_OUT_OF_TIME, _INCOMPLETE, _NO_PLAN, _NO_CONTROLLER, _FINAL_REQUIRED):
            self.convo.tool_error = self.convo.tool_error or out.removeprefix('SCREEN: ')
            if self.turn_hold or self.convo.repeat_allowed:
                self.turn_hold = True
                self.turn_ops, self.turn_until, self.turn_t = None, self.last_elapsed, self.last_elapsed
            return
        if isinstance(out,_Decision):
            fields = out.fields.copy()
        else:
            fields = {}
            for line in out.splitlines():
                m = _FIELD.match(line)
                if m:
                    if m[1].upper()=='CODE': break
                    fields[m[1].upper()] = line[m.end():].removeprefix('**').strip()
        notes = [f'{k}: {fields[k][:JOURNAL_NOTE_MAX]}' for k in ('SCREEN', 'LEARNED', 'PLAN') if fields.get(k)]
        kept = {k: fields[k][:JOURNAL_FIELD_MAX] for k in ('SCREEN', 'LEARNED', 'PLAN', 'MODE', 'ACT')
                if fields.get(k)}
        if kept:
            self.journal.append((el, kept))
            del self.journal[:-JOURNAL_N]
        if notes:
            self.notes = '\n'.join(notes)
        if isinstance(out,_Decision):
            fields['_passive'] = fields.get('CODE','none') == 'none'
            if 'CODE' in fields:
                self._ctl_advice(out)
        else:
            code = re.search(r'(?im)^[ 	*#]*CODE[ 	*]*:', out)
            fields['_passive'] = not code or _stop_code(out[code.end():])
            if code or not _turn_mode(fields.get('MODE', '')):
                self._ctl_advice(out)
        entering = not self.turn_hold and not self.turn_moves and self.actor_advanced
        self._turn_advice(fields)
        if (entering and self.turn_hold and self.turn_ops and self.turn_reference and self.frames
                and self.turn_ops[0]['op'] in ('click', 'clicks', 'drag')
                and self._stale_target(self.turn_ops[0]['xy'])):
            self.unsent = 'Not sent (view and target changed during Actor play). Recheck NOW: '+fmt_program(self.turn_ops)
            self.turn_ops, self.turn_until = None, self.last_elapsed
            return  # Valid ACT already reported as stale.
        if self.turn_ops or not self.turn_hold:
            self.convo.stalled_tools = 0
        act = fields.get('ACT','')
        if act and act.lower()!='none' and not self.turn_ops:
            why = ('controller active' if self.ctl and self.ctl.on else
                   'live player owns input' if fields.get('MODE','').lower()=='live' else
                   'invalid or unsupported turn command')
            self._missed(f'Unsent ACT ({why}): {act[:220]!r}')

    # -- coach-written controllers (variant C) ---------------------------------------------------------
    def _live_change(self, previous, small, delta, el, refused):
        # Defer live replies and controller inputs briefly, never replay stale ACTs.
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
            self.ctl.last = ''  # allow a fresh hold after releasing inputs
        return not returned

    def _observe_controller(self, frame, el, held, changed, reduced=None):
        # Settled turns never consume live tracking. Keep the original trial window.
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
                self.ctl_samples.append((el, self.ctl_vnow))
                self.ctl_track.sources.append((self.ctl_vnow, frame, box))
                sources = self.ctl_track.sources
                changed = changed or (len(sources)>1 and sources[-2][2]!=box)
                self.ctl_track.update(self.ctl_vnow, el, held, scene_change=changed)
                if changed:
                    self.ctl_track.prev = None
            except Exception as e:
                print('ctl tracker error:', repr(e)[:160])
                self.ctl_vnow = None

    def _ctl_step(self, frame, el, delta, refused, W, H, skey, paired=None):
        """One controller call; (action, pad) while it plays, None once it has handed back to the actor."""
        c = self.ctl
        why = ('scene change' if delta > BIG_CHANGE else
               'input refused: ' + refused[:60] if refused else
               'not renewed by the coach' if el - c.renewed > CTL_MAX_S else '')
        if not why:
            self.ctl_prev, self.ctl_cur = self.ctl_cur, (self.ctl_vnow if self.ctl_vnow is not None
                                                        else ctl_view(frame, self.fbox))
            c.still = c.still + 1 if ctl_still(self.ctl_cur, self.ctl_prev) else 0
            self.win_active = 0.0
            if c.still >= CTL_STILL:
                why = 'frozen screen'
        if not why:
            if getattr(self, 'macro_wait', False) and self.run_entry['t'] == c.last_t:
                self.last_action = '[ctl] (commit) ' + c.last
                return Action('skip'), 0.0
            # A fresh controller has no prior commands, but the scene has a prior view.
            prev = self.ctl_track.prev if self.ctl_track.view is self.ctl_cur else self.ctl_prev
            text, fail = c.call(self.ctl_cur, prev, el, self.ctl_track, paired)
            self.mode = 'ctl'
            if fail:
                if c.errors < CTL_MAX_ERR:
                    self.last_action = '[ctl] error: ' + fail[:100]
                    return Action('skip'), 0.0
                why = 'error: ' + fail
            elif text.upper().startswith('DONE'):
                why = 'it returned ' + text[:200]
            elif not text and el - max(c.t0, c.last_t) > 5.0:
                why = 'no command for five seconds'
            elif not text or (text == c.last and el - c.last_t < CTL_RESEND_S
                              and text.lower().startswith(('hold ', 'keys ', 'move '))
                              and len(parse_program(text)) == 1
                              and not parse_program(text)[0].get('ms')):
                self.last_action = '[ctl] (keep) ' + c.last
                return Action('skip'), 0.0
            else:
                ops = parse_program(text)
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
        # A reply already in flight can replace the controller before the next request.
        self.ctl_handoff = (el, c.n, why, c.src if why.startswith('error:') else '')
        return None

    def _ctl_stop(self, why, el, drop=False):
        c = self.ctl
        if c is None:
            return
        if c.on:
            self.ctl_events.append(f'stop {el:.1f}s after {c.n} calls: {why}')
        c.effect = None
        c.on, c.stopped, c.stop_t = False, why, el
        c.frozen_frame = self.prev_small if why == 'frozen screen' else None
        self.ctl_cur = self.ctl_prev = None
        if drop:
            self.ctl_note = self.ctl_note or f'your last controller was dropped: {why}'
            self.ctl = None
            self.macro_note = ''

    def _ctl_resume(self, same_code=False):
        c = self.ctl
        el = self.last_elapsed
        if not c.on:
            if c.stopped == 'frozen screen':
                frame, frozen = self.prev_small, c.frozen_frame
                if frame is None or frozen is None or np.abs(frame - frozen).mean() < FROZEN_EPS:
                    self.ctl_events.append(f'ignore resume {el:.1f}s: screen still frozen')
                    return
            suffix = ' (same code)' if same_code else ''
            self.ctl_events.append(f'resume {el:.1f}s{suffix}')
            c.still = 0
            c.reset_review()
            c.inspection = c.observation = None
            self.macro_note = ''
            c.frozen_frame = None
            c.last, c.last_t = '', el  # The previous hold and inactivity window ended at pause.
        c.on, c.renewed, c.errors = True, el, 0

    def _missed(self, note):
        self.unsent = (self.unsent+'\n' if self.unsent else '') + note

    def _ctl_advice(self, out):
        """The coach's CODE field: none / keep / a new controller."""
        if isinstance(out,_Decision):
            rest = out.fields['CODE']
        else:
            m = re.search(r'(?im)^[ \t*#]*CODE[ \t*]*:', out)
            rest = out[m.end():] if m else ctl_unlabelled_block(out)
            if rest is None:
                return
            if not m and rest.startswith('def control('):
                return self._install_controller(rest)
        head = rest.strip().lower()
        if 'def control' not in rest:
            if head.startswith('keep') and self.ctl is not None:
                self._ctl_resume()
                if not self.ctl.on:
                    self._missed('CODE keep not resumed: screen still frozen.')
            elif _stop_code(head):
                if self.ctl is not None:
                    self._ctl_stop('the coach said none', self.last_elapsed)
                    self.ctl = None
                    self.macro_note = ''
            elif head:
                why = 'no controller to keep' if head.startswith('keep') else 'missing def control(s)'
                self._missed(f'Unparsed CODE ({why}): {rest.strip()[:220]!r}')
            return
        self._install_controller(ctl_source(rest))

    def _install_controller(self, code):
        el = self.last_elapsed
        fn, err = ctl_compile(code)
        if fn is not None and (self.ctl is None or self.ctl.src != code):
            self._flush_controller()
            t_err = ctl_trial(fn, code, list(self.ctl_samples), self.ctl_track)
            if t_err:
                fn, err = None, t_err
        if fn is None:
            self._missed(f'CODE never installed ({err}): {code[:220]!r}')
            self.ctl_events.append(f'reject {el:.1f}s: {err}\n{code[:1500]}')
            return
        if self.ctl is not None and self.ctl.src == code:
            self._ctl_resume(same_code=True)
            if not self.ctl.on: self._missed('CODE not resumed: unchanged frozen scene.')
            return
        self.ctl = Controller(fn, code, el)
        self.macro_note = ''
        self.ctl_note = ''
        self.ctl_cur = self.ctl_prev = None
        self.ctl_events.append(f'start {el:.1f}s:\n{code}')

    def _ctl_brief(self, el, defer=False):
        """Coach request text: colours and blobs of the game area now, and the controller's state."""
        parts = ['Test s.pixel and s.find on NOW in python. Same 0..999 API in control(s), fresh memory and clock on install.']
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
            if defer:
                from types import SimpleNamespace
                mask, desc = tr.static_mask(), tr.describe()
                tr = SimpleNamespace(static_mask=lambda:mask,describe=lambda:desc)
            def palette():
                return ('COLOURS now (approximate rgb, share of the game area, largest blobs as x,y wxh on the '
                        '0-999 grid; static = unchanged for 5 s):\n' + ctl_palette(cur,prev,tracker=tr))
            parts.append(palette if defer else palette())
        except Exception as e:
            print('ctl palette error:', repr(e)[:160])
        if self.ctl is not None:
            if getattr(self, 'macro_note', ''):
                parts.append(self.macro_note)
            parts.append('CONTROLLER: ' + self.ctl.status(el) + '\n' + self.ctl.src)
            if self.ctl.on and self.ctl.receipts:
                parts.append('Review only progress AFTER takeover. Compare the prior objective with NOW. '
                             'Keep what worked. Test one changed assumption if the effect disagrees. '
                             'If repeated fixes fail or the next objective needs exploration, call decide with mode=live, '
                             'controller=none and a concrete alternative plan for the fast player.')
        else:
            parts.append('CONTROLLER: none')
        if self.ctl_note:
            parts.append(self.ctl_note)
        def render():
            return '\n'.join(item() if callable(item) else item for item in parts)
        return render if defer else render()

    def _plan_images(self, el, frame=None, *, defer=False):
        """Frames ~8 s and ~3 s ago and now, all cut to the CURRENT game area, so every image (and the
        coordinates in the coach's notes) share one frame of reference with the actor's screenshot."""
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        before = self.turn_before if self.turn_hold else None
        for age in ((8.0,) if before else (8.0, 3.0)):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        if before and before[0] < now[0]:
            chosen = [f for f in chosen if f[0] < before[0]] + [before]
        if self.convo.turns:
            chosen = chosen[-1:]  # Discard redundant history before decoding it.
        if frame is None:
            frame = Image.open(io.BytesIO(now[1])).convert('RGB')
        anchor = self.ctl.first_input if self.ctl and self.ctl.on else None
        if anchor and anchor[2] == self.fbox and anchor[0] < el and not self.turn_hold:
            chosen = [(anchor[0], anchor[1])]
        else:
            anchor = None
        if self.ctl and self.ctl.on:
            # An active controller owns this request. Re-detect on the first non-controller frame.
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
        self.convo.snapshot = (now[1], chosen[-1][1] if chosen else None, self.fbox, None)
        self.probe_feedback = self.turn_experience.feedback(frame,self.plan_grid if self.turn_hold else None,self.fbox)
        self.turn_evidence = self.turn_experience.observe(
            frame.crop(self.fbox) if self.fbox and self.turn_hold else frame,
            self.plan_grid if self.turn_hold else None)
        from copy import copy
        renderer = copy(self) if defer else self
        def render():
            earlier = [(t, renderer._view(Image.open(io.BytesIO(j)).convert('RGB'), coach=True)) for t,j in chosen]
            if anchor:
                earlier[0][1].info['event_label'] = f'Before controller input at {anchor[0]:.2f}s. Compare with NOW.'
            return earlier + [(now[0], renderer._view(frame, coach=True))]
        return render if defer else render()

MODEL_AGENT = QwenAgent   # any agent with step(obs, tools), last_action, thought_s

import time
from o1_actions import starter_options
from o1_agent import START_PATIENCE_S, STATIC_DISTANCE, TwoTierAgent
from o1_perception import Scene, GRID as _MENU_SIZE
from collections import Counter as _MenuCounts


class _MenuScene(Scene):
    # The menu uses the JPEG decoder's scaled IDCT, not a resize of full RGB.
    # Keep Scene's bucket order (including ties) and create RGB tuples only for
    # probes that need them. The normal live path just compares layouts.
    _palette = [(i >> 6, i >> 3 & 7, i & 7) for i in range(512)]

    def __init__(self, jpeg):
        with Image.open(io.BytesIO(jpeg)) as im:
            im.draft('RGB', tuple(n*4 for n in _MENU_SIZE))
            rgb = im if im.mode == 'RGB' else im.convert('RGB')
            self._thumb = rgb.resize(_MENU_SIZE, Image.NEAREST)
        r,g,b = np.asarray(self._thumb, dtype=np.uint16).reshape(-1,3).T
        codes = (r >> 5)*64 + (g >> 5)*8 + (b >> 5)
        self.buckets = list(map(self._palette.__getitem__, codes.tolist()))
        self._counts = _MenuCounts(self.buckets)
        self.background = self._counts.most_common(1)[0][0]
        coarse = (r >> 6)*16 + (g >> 6)*4 + (b >> 6)
        counts = np.bincount(coarse)
        self._signature = {(i >> 4, i >> 2 & 3, i & 3): int(counts[i])/len(codes)
                           for i in dict.fromkeys(coarse.tolist())}
        self._salient = self._colours = self._ink = None

    @property
    def pixels(self):
        return list(self._thumb.getdata())


class _NoPicker:   # TwoTierAgent calls new_game() on its picker; Gemma decides in step() instead
    def new_game(self):
        pass


class Agent(TwoTierAgent):
    """The start step from o1_agent in front of the starter's Gemma agent (GemmaAgent above)."""
    def __init__(self):
        super().__init__(None, _NoPicker(), options=starter_options())
        self.gemma = MODEL_AGENT()   # the model slot

    def reset_game(self):
        self.last_elapsed = float('inf')
        self._new_game(None)

    def _new_game(self, info):
        super()._new_game(info)
        self._scene_jpeg = None
        self._left_opening = False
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
        # Menu state cannot issue probes during control. Overlap its distinct JPEG
        # draft with full-resolution perception, then commit both on this tick.
        playing = bool(ctl and ctl.on)
        scene = self.last_scene if getattr(self, '_scene_jpeg', None) == obs.image else None
        if playing:
            pending = _LIVE_DECODE.submit(_MenuScene,obs.image) if scene is None else None
            action = self.gemma.step(obs, tools)
            if pending:
                scene = pending.result()
        elif scene is None:
            scene = Scene(obs.image)
        if not playing and not getattr(self.gemma,"steps",1) and self._scene_jpeg:
            self.gemma.opening_sample = self._scene_time, self._scene_jpeg
        self._scene_time = obs.elapsed_s
        self._scene_jpeg = obs.image
        self.static_steps = self.static_steps + 1 if (self.last_scene is not None and
                                                      scene.distance(self.last_scene) < STATIC_DISTANCE) else 0
        self.last_scene = scene
        # The inherited matcher learns the opening image even for games starting in play.
        # Keep its internal transitions separate from permission to probe a menu.
        self.on_menu = self.menu_now is not None
        self._menu_state(obs, scene)
        if self.opening is not None and self.menu_now is not self.opening:
            self._left_opening = True
        self.on_menu = bool(self.on_menu and not playing and not getattr(self.gemma, 'turn_hold', False)
                            and ((not self._left_opening and obs.elapsed_s <= PROBE_OPEN_S)
                                 or coach_reads_menu(getattr(self.gemma, 'notes', ''))))
        if self.on_menu:
            option = self._start_candidate(obs)
            if option is not None:
                self.previous = option.label
                self.step_s = time.time() - began
                return self.inputs.play(option, int((obs.info or {}).get('width') or 640), int((obs.info or {}).get('height') or 640), scene, self.world)
            if obs.elapsed_s - self.menu_since < START_PATIENCE_S:
                self.step_s = time.time() - began
                return Action('skip')            # between two candidates: let the last one take effect
        if not playing:
            action = self.gemma.step(obs, tools)
        self.previous = self.gemma.last_action
        self.step_s = time.time() - began
        return action

    # what the Play cell prints
    last_action = property(lambda self: self.previous)
    thought_s = property(lambda self: self.step_s)

if SAMPLE_ROUTES:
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
