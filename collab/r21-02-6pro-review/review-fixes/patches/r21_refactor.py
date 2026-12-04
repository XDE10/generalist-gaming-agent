"""Flatten the reviewed overlays into the two owning runtime classes.

The builder resolves overlays once. The emitted notebook contains no saved-old
methods, runtime class monkeypatches, or fallback through globals() lookups.
Feature flags choose class interfaces at definition time and ordinary branches
inside the owning lifecycle/send methods; no wrapper calls another wrapper.
"""
from __future__ import annotations

import ast
import textwrap


def extract(code, node):
    return textwrap.dedent("".join(code.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])).rstrip()


def function_body(text):
    return textwrap.dedent(text.split("\n", 1)[1]).rstrip()


def method(name, signature, body):
    return "def " + name + signature + ":\n" + textwrap.indent(body.rstrip(), "    ")


def replace_methods(text, replacements, append=()):
    tree = ast.parse(text)
    cls = tree.body[0]
    lines = text.splitlines(keepends=True)
    for n in sorted((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in replacements),
                    key=lambda n: n.lineno, reverse=True):
        lines[n.lineno - 1:n.end_lineno] = [textwrap.indent(replacements[n.name].rstrip() + "\n", "    ")]
    return "".join(lines).rstrip() + "\n\n" + "\n\n".join(textwrap.indent(s.rstrip(), "    ") for s in append)


def apply(nb):
    code = "".join(nb["cells"][13]["source"]).replace("\r\n", "\n")
    tree = ast.parse(code)
    functions = {n.name: extract(code, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    qwen_node, state_node = classes["QwenAgent"], classes["CtlState"]
    qwen = extract(code, qwen_node)
    state = extract(code, state_node)
    qm = {n.name: extract(code, n) for n in qwen_node.body if isinstance(n, ast.FunctionDef)}
    sm = {n.name: extract(code, n) for n in state_node.body if isinstance(n, ast.FunctionDef)}

    # One initialization path. Preserve any cache cleanup installed by preceding
    # audited patches on either side of the old lifecycle call.
    before, after = function_body(functions["_be_new_game"]).split("_be_old_new_game(self)", 1)
    init_body = ("if BORROWED_EYES_CTL:\n" + textwrap.indent(before.strip(), "    ") + "\n"
                 + function_body(qm["_new_game"]) + "\nif BORROWED_EYES_CTL:\n"
                 + textwrap.indent(after.strip(), "    ")
                 + "\n    if EYES_R4:\n        _r4_reset_host(self._be_host)")

    # The send gate, compiler, log update and causal binding are consecutive
    # blocks in one method. There is no recursive/forwarding fallback.
    gate, finish = function_body(functions["_be_send"]).split("action = _be_old_send(self,ops,W,H,el,skey)", 1)
    gate = gate.replace('left = committed_left_s(self,obs) if obs is not None and "committed_left_s" in globals() else (obs.program_left_s if obs is not None else 0)',
                        'left = committed_left_s(self, obs) if obs is not None else 0')
    gate = gate.replace('obs is not None and "is_open_tail_replaceable" in globals()\n                   and is_open_tail_replaceable(self,obs)',
                        'obs is not None and is_open_tail_replaceable(self,obs)')
    gate = gate.replace('    h._r4_proposal = None', '    if EYES_R4:\n        h._r4_proposal = None')
    send_body = function_body(qm["_send"]).rsplit("return action", 1)[0].rstrip()
    finish = finish.strip().rsplit("return action", 1)[0].rstrip()
    send_body = ("if RTC_OPEN_HOLD_FIX and not BORROWED_EYES_CTL:\n"
                 "    obs = self._rtc_obs\n"
                 "    if obs is not None and committed_left_s(self, obs) > 0:\n"
                 "        return Action('skip')\n"
                 "if BORROWED_EYES_CTL:\n" + textwrap.indent(gate.rstrip(), "    ") + "\n"
                 + send_body + "\nif BORROWED_EYES_CTL:\n" + textwrap.indent(finish, "    ")
                 + "\nreturn action")

    # Build one request, then append the optional host's bounded observations.
    plan = function_body(qm["_plan_request"])
    head, result = plan.rsplit("return ", 1)
    extra = function_body(functions["_be_plan"]).split("\n", 1)[1].rsplit("return tuple(args)", 1)[0].rstrip()
    plan_body = (head + "args = list(" + result.strip() + ")\nif BORROWED_EYES_CTL:\n"
                 + textwrap.indent(extra, "    ") + "\nreturn tuple(args)")

    warn_body = ("if BORROWED_EYES_CTL:\n" + textwrap.indent(function_body(functions["_be_warnings"]), "    ")
                 + "\n" + function_body(qm["_warnings"]))
    finish_body = ("if BORROWED_EYES_CTL:\n    return  # only calibrated ledger results penalize actions\n"
                   + function_body(qm["_finish"]))
    qwen = replace_methods(qwen, {
        "_new_game": method("_new_game", "(self)", init_body),
        "_send": method("_send", "(self, ops, W, H, el, skey)", send_body),
        "_plan_request": method("_plan_request", "(self, info, el, refused)", plan_body),
        "_warnings": method("_warnings", "(self, refused, skey)", warn_body),
        "_finish": method("_finish", "(self, e)", finish_body),
    }, ["if BORROWED_EYES_CTL:\n" + textwrap.indent(functions["_be_observe"] + "\n\n" + functions["_be_release"], "    ")])

    state_init = function_body(sm["__init__"])
    state_extra = function_body(functions["_be_state_init"]).split("\n", 1)[1]
    state_init += "\nif BORROWED_EYES_CTL:\n" + textwrap.indent(state_extra, "    ")
    request = functions["_be_request"].replace("def _be_request", "def request_handoff", 1)
    request = request.replace("    if not isinstance(reason, str)",
                              "    if EYES_R4:\n        _r4_reset_host(self._be_host)\n    if not isinstance(reason, str)", 1)
    interfaces = (functions["_be_grid"].replace("def _be_grid", "def grid_explore_step", 1)
                  + "\n\n" + functions["_be_macro"].replace("def _be_macro", "def step_macro", 1)
                  + "\n\n" + request
                  + "\n\nif EYES_R4:\n    pair_interact_cycle = pair_interact_cycle\n    work_and_shop_cycle = work_and_shop_cycle")
    state = replace_methods(state, {"__init__": method("__init__", "(self, cur, prev, mem, t, n, last, tracker=None)", state_init)},
                            ["if BORROWED_EYES_CTL:\n" + textwrap.indent(interfaces, "    ")])

    removed = {"_be_state_init", "_be_grid", "_be_macro", "_be_request", "_be_new_game",
               "_be_observe", "_be_release", "_be_send", "_be_plan", "_be_warnings",
               "_be_r4_reset", "_r4_pair_advance", "_r4_pair_after_success"}
    edits = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in removed)
             or (isinstance(n, ast.ClassDef) and n.name in {"CtlState", "QwenAgent"})
             or (isinstance(n, ast.If) and "GGA_BORROWED_EYES_CTL" in ast.unparse(n.test))]
    lines = code.splitlines(keepends=True)
    for node in sorted(edits, key=lambda n: n.lineno, reverse=True):
        lines[node.lineno - 1:node.end_lineno] = []
    code = "".join(lines)
    flags = ("\nBORROWED_EYES_CTL = os.environ.get('GGA_BORROWED_EYES_CTL', '0') == '1'\n"
             "EYES_R4 = BORROWED_EYES_CTL and os.environ.get('GGA_EYES_R4', '0') == '1'\n"
             "DEFEAT_MODAL_HANDOFF = os.environ.get('GGA_DEFEAT_MODAL_HANDOFF', '0') == '1'\n")
    code += flags + "\nif EYES_R4:\n    BE_HELP += _R4_BE_HELP\n\n" + state + "\n\n" + qwen + "\n"
    # These names are source-attestation aliases, not wrappers or class writes.
    code += ("\n_be_send = QwenAgent._send\n_be_plan = QwenAgent._plan_request\n"
             "if BORROWED_EYES_CTL:\n    _be_observe = QwenAgent._be_observe\n    _be_release = QwenAgent._be_release\n")
    code = code.replace('if "_r4_reset_host" in globals():', 'if EYES_R4:')
    code = code.replace('if "_r4_bind_sent" in globals():', 'if EYES_R4:')
    # Audit disabled means no event allocation and no output, while the
    # controller's functional state remains independent of that diagnostic flag.
    code = code.replace("def _ctl_audit(agent, event, **fields):\n",
                        "def _ctl_audit(agent, event, **fields):\n    if not CONTROLLER_AUDIT:\n        return\n", 1)
    if any(token in code for token in ("_be_old_", "_be_r4_old_", 'in globals()')):
        raise ValueError("a legacy wrapper or string-based feature probe remains")
    parsed = ast.parse(code)
    for node in parsed.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                   and n.value.id in {"QwenAgent", "CtlState"} for target in targets for n in ast.walk(target)):
                raise ValueError("runtime class mutation remains")
    # Collapse only empty separators left by deleted glue; source logic and its
    # comments retain normal formatting and are inspectable in the emitted cell.
    while "\n\n\n\n" in code:
        code = code.replace("\n\n\n\n", "\n\n\n")
    nb["cells"][13]["source"] = code.splitlines(keepends=True)
    return nb
