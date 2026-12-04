"""R21 owned conversations, nonblocking cancellation, and menu-return liveness.

Build-time source transformations only. No candidate imports or model calls.
"""
from __future__ import annotations

import ast
import textwrap


def source(nb, i):
    return "".join(nb["cells"][i]["source"])


def replace_node(code, name, replacement, owner=None):
    tree = ast.parse(code)
    body = tree.body if owner is None else next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner).body
    node = next(n for n in body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
    lines = code.splitlines(keepends=True)
    replacement = textwrap.dedent(replacement).strip() + "\n"
    if owner is not None:
        replacement = textwrap.indent(replacement, "    ")
    lines[node.lineno - 1:node.end_lineno] = [replacement]
    return "".join(lines)


CONVERSATION = '''
class CoachConvo:
    """One game owns this conversation; network workers use detached snapshots.

    The lock covers only short memory operations, never HTTP or model work.
    Closing a retired conversation makes late worker commits harmless.
    """
    def __init__(self):
        self.messages, self.turns, self.trims, self.tokens = [], 0, 0, 0
        self._lock = threading.RLock()
        self._closed = False

    def snapshot(self, *, for_wire=False):
        import copy
        with self._lock:
            history = copy.deepcopy(self.messages)
        if for_wire and CONVO_THINK_IN_CONTENT:
            # A server-format fallback changes the wire representation for all
            # future snapshots, including turns stored before that fallback.
            for message in history:
                thought = message.pop('reasoning_content', None)
                if thought:
                    message['content'] = '<think>\\n' + thought + '\\n</think>\\n\\n' + message['content']
        return history

    def close(self):
        with self._lock:
            self._closed = True

    def mark_error(self):
        with self._lock:
            if not self._closed:
                self.tokens = 10 ** 9

    def add(self, user, out, thought, size):
        a = {'role': 'assistant', 'content': out}
        if thought and CONVO_THINK_IN_CONTENT:
            a['content'] = '<think>\\n' + thought + '\\n</think>\\n\\n' + out
        elif thought:
            a['reasoning_content'] = thought
        with self._lock:
            if self._closed:
                return False
            self.messages += [user, a]
            self.turns += 1
            self.tokens = size
            return True
'''


RESET_CONVERSATION = '''
def _ctl_reset_convo(agent):
    old = getattr(agent, 'convo', None)
    if old is not None:
        old.close()
    agent.convo = CoachConvo()
'''


CANCEL = '''
def cancel(self):
    """Wake a blocked socket reader; the worker alone closes its response.

    HTTPResponse.close can wait for a BufferedReader lock held by read().
    Calling it on the decision thread made a cancelled Coach block the Agent.
    shutdown wakes read without acquiring that buffered-reader lock.
    """
    self.cancelled.set()
    with self.lock:
        conn, response = self.connection, self.response
    if conn is not None:
        sock = conn.sock or getattr(getattr(getattr(response, 'fp', None), 'raw', None), '_sock', None)
        if sock is not None:
            with _rtc_contextlib.suppress(OSError):
                sock.shutdown(_rtc_socket.SHUT_RDWR)
'''


MENU = '''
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
'''


def apply(nb):
    c10 = source(nb, 10)
    c10 = replace_node(c10, "CoachConvo", CONVERSATION)
    tree = ast.parse(c10)
    backend = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FlashNextBackend")
    node = next(n for n in backend.body if isinstance(n, ast.FunctionDef) and n.name == "_converse")
    text = textwrap.dedent("".join(c10.splitlines(keepends=True)[node.lineno - 1:node.end_lineno]))
    text = text.replace("    t0 = time.time()\n", "    t0 = time.time()\n    history = convo.snapshot(for_wire=True)\n", 1)
    text = text.replace("convo.messages", "history")
    text = text.replace("convo.tokens = 10 ** 9", "convo.mark_error()")
    c10 = replace_node(c10, "_converse", text, "FlashNextBackend")
    c10 = replace_node(c10, "cancel", CANCEL, "RTCTransport")
    anchor = "            with self.lock:\n                self.response = response\n"
    if c10.count(anchor) != 1:
        raise ValueError("RTC response ownership anchor changed")
    c10 = c10.replace(anchor, anchor
        + "            if self.cancelled.is_set():\n"
          "                raise RuntimeError('RTC request cancelled after response headers')\n", 1)
    anchor = "        with self.lock:\n            self.connection = conn\n        try:\n"
    if c10.count(anchor) != 1:
        raise ValueError("RTC connection ownership anchor changed")
    c10 = c10.replace(anchor,
        "        response = None\n" + anchor, 1)
    anchor = "        finally:\n            conn.close()\n            with self.lock:\n"
    if c10.count(anchor) != 1:
        raise ValueError("RTC worker cleanup anchor changed")
    c10 = c10.replace(anchor,
        "        finally:\n"
        "            if response is not None:\n"
        "                with _rtc_contextlib.suppress(Exception):\n"
        "                    response.close()  # the worker alone owns buffered-reader closure\n"
        "            conn.close()\n            with self.lock:\n", 1)
    nb["cells"][10]["source"] = c10.splitlines(keepends=True)

    c13 = source(nb, 13)
    anchor = "        if not MANAGER.ready():   # model server still loading or restarting: cheap probes, no model\n"
    if c13.count(anchor) != 1:
        raise ValueError("model readiness ownership anchor changed")
    c13 = c13.replace(anchor,
        "        if RTC_OPEN_HOLD_FIX and not RTC_PREFETCH and committed_left_s(self, obs) > 0:\n"
        "            self.mode = 'commit'\n"
        "            return Action('skip'), 0.0\n\n" + anchor, 1)
    c13 = c13.replace("        self.convo = CoachConvo()", "        _ctl_reset_convo(self)")
    c13 = c13.replace("        agent.convo = CoachConvo()", "        _ctl_reset_convo(agent)")
    c13 += "\n" + textwrap.dedent(RESET_CONVERSATION).strip() + "\n"
    tree = ast.parse(c13)
    qwen = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QwenAgent")
    trim = next(n for n in qwen.body if isinstance(n, ast.FunctionDef) and n.name == "_convo_trim")
    text = textwrap.dedent("".join(c13.splitlines(keepends=True)[trim.lineno - 1:trim.end_lineno]))
    head, tail = text.split("    c = self.convo\n", 1)
    text = (head + "    c = self.convo\n    with c._lock:\n        if c._closed:\n            return\n"
            + textwrap.indent(tail, "    "))
    c13 = replace_node(c13, "_convo_trim", text, "QwenAgent")
    nb["cells"][13]["source"] = c13.splitlines(keepends=True)

    c15 = source(nb, 15)
    old = '        image = Image.open(io.BytesIO(jpeg))\n        image.draft("RGB", (GRID[0] * 4, GRID[1] * 4))'
    new = ('        image = jpeg if isinstance(jpeg, Image.Image) else Image.open(io.BytesIO(jpeg))\n'
           '        if not isinstance(jpeg, Image.Image):\n'
           '            image.draft("RGB", (GRID[0] * 4, GRID[1] * 4))')
    if c15.count(old) != 1:
        raise ValueError("Scene decode anchor changed")
    c15 = c15.replace(old, new)
    c15 = c15.replace('image.convert("RGB").resize(GRID, Image.NEAREST)',
                      '(image if image.mode == "RGB" else image.convert("RGB")).resize(GRID, Image.NEAREST)')
    nb["cells"][15]["source"] = c15.splitlines(keepends=True)

    c19 = source(nb, 19)
    c19 = c19.replace('from o1_agent import START_PATIENCE_S, STATIC_DISTANCE, TwoTierAgent',
                      'from o1_agent import MENU_MATCH, START_PATIENCE_S, STATIC_DISTANCE, TwoTierAgent', 1)
    c19 = c19.replace('from o1_perception import Scene', 'from o1_perception import GRID, MIN_INK, Scene', 1)
    c19 = c19.replace("        self.opening_started_at = 0.0\n",
                      "        self.opening_started_at = 0.0\n        self._opening_ink = None\n        self._known_menu_return = False\n", 1)
    c19 = replace_node(c19, "_needs_menu_scene", MENU, "Agent")
    start = c19.index("        scene = None\n")
    end = c19.index("        ctl = getattr(self.gemma, 'ctl', None)\n", start)
    c19 = c19[:start] + ("        frame = self.gemma._frame_for(obs)\n"
                         "        scene = self._observe_menu(menu_obs, frame)\n") + c19[end:]
    needle = "        if (self.on_menu and not (RTC_PREFETCH and committed_left_s(self.gemma, obs) > 0)"
    at = c19.index(needle)
    c19 = c19[:at] + ("        if self._known_menu_return and ctl is not None and ctl.on:\n"
                     "            host = getattr(self.gemma, '_be_host', None)\n"
                     "            if host is not None:\n"
                     "                host.handoff = 'known opening menu returned'\n"
                     "            else:\n"
                     "                self.gemma._ctl_stop('known opening menu returned', obs.elapsed_s, drop=True)\n"
                     "                ctl = None\n") + c19[at:]
    c19 = c19.replace("not (RTC_PREFETCH and committed_left_s(self.gemma, obs) > 0)",
                      "not ((RTC_PREFETCH or RTC_OPEN_HOLD_FIX or BORROWED_EYES_CTL)\n"
                      "                              and committed_left_s(self.gemma, obs) > 0)", 1)
    c19 = c19.replace("and (menu_obs.elapsed_s <= PROBE_OPEN_S or coach_reads_menu(getattr(self.gemma, 'notes', '')))):",
                      "and (self._known_menu_return or menu_obs.elapsed_s <= PROBE_OPEN_S\n"
                      "                     or coach_reads_menu(getattr(self.gemma, 'notes', '')))):")
    nb["cells"][19]["source"] = c19.splitlines(keepends=True)
    return nb
