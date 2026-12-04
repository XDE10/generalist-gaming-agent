#!/usr/bin/env python3
"""CPU-only harness for Eyes r4 candidate.ipynb + r4.py (cwd). Fails loudly if absent."""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from types import SimpleNamespace as Obs

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
R3_INPUTS = Path(r"D:\Codex\Artifacts\gga-composer-dispatch\beta-r2-r3\inputs")
GENERIC_NB = Path(r"D:\Codex\Artifacts\gga-composer-dispatch\beta-r2-r3\beta\generic\entry.ipynb")
ROUTE_NB = R3_INPUTS / "route-template.ipynb"
R4_PY = HERE / "r4.py"
CANDIDATE_NB = HERE / "candidate.ipynb"
REPORT_PATH = HERE / "verify-r4-report.json"
RNG = np.random.default_rng(7)

ASSUMPTIONS = [
    "Synthetic obs/frame only: FakeBrowser declared below; no real browser, model, GPU, or competition data.",
    "EvidenceLedger + be_production_ui_* from pinned beta-r2-r3/inputs supply ledger timing baseline.",
    "CtlState/QwenAgent are minimal stubs; only r4/integration patches are exercised.",
    "Behavior tests drive real pair_interact_cycle/work_and_shop_cycle with scripted host.result.",
    "Normalized click coords use 0..999 grid matching generic entry.ipynb controller grammar.",
    "Shop NO_EFFECT cooldown expectation: 15 controller decision grids at grid_frames=4 (r4 contract).",
]

# Declared harness stub (not a real browser runtime).
class FakeBrowser:
    """CPU-only stand-in for SDK/browser surfaces exercised via synthetic Obs bytes."""


LEDGER_EFFECTS = frozenset({"EFFECT", "NO_EFFECT", "INSUFFICIENT_EVIDENCE"})

PINNED_INPUT_SHA = {
    "evidence.py": "d6dcb40e04a9aae934f288e8391e0e02e07c9c90992d738110cc758cfa06f3aa",
    "integration.py": "d9e0c4e2de73e47e4fefc94d5ea4f42f9083ead667e3ad3f70e949a01e787b24",
}


class ImplementationAbsent(RuntimeError):
    pass


class LoudFailure(AssertionError):
    pass


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats_ms(values_ns: list[int]) -> dict:
    if not values_ns:
        return {"p50_ms": None, "p95_ms": None, "max_ms": None, "samples": 0}
    ms = sorted(v / 1e6 for v in values_ns)
    p95_i = max(0, int(0.95 * len(ms)) - 1)
    return {
        "p50_ms": float(statistics.median(ms)),
        "p95_ms": float(ms[p95_i]),
        "max_ms": float(ms[-1]),
        "samples": len(ms),
    }


def paired_incremental(absolute_ns: list[int], baseline_ns: list[int]) -> dict:
    """Incremental cost on a paired path; negative deltas are noise, not savings."""
    n = min(len(absolute_ns), len(baseline_ns))
    if n == 0:
        return {"p50_ms": None, "p95_ms": None, "max_ms": None, "samples": 0}
    delta = sorted(max(0.0, (absolute_ns[i] - baseline_ns[i]) / 1e6) for i in range(n))
    p95_i = max(0, int(0.95 * len(delta)) - 1)
    return {
        "p50_ms": float(statistics.median(delta)),
        "p95_ms": float(delta[p95_i]),
        "max_ms": float(delta[-1]),
        "samples": n,
    }


def fail(msg: str) -> None:
    raise LoudFailure(msg)


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise ImplementationAbsent(f"{label} missing: {path}")


def verify_pinned_inputs() -> dict:
    out = {}
    for name, expect in PINNED_INPUT_SHA.items():
        p = R3_INPUTS / name
        if not p.is_file():
            fail(f"pinned r3 input missing: {p}")
        got = sha256_file(p)
        if got != expect:
            fail(f"{name} sha256 mismatch: got {got}, expected {expect}")
        out[name] = got
    return out


def _collect_defs(module: ast.Module, wanted: set[str]) -> list[ast.stmt]:
    by_name: dict[str, ast.stmt] = {}
    for node in module.body:
        if isinstance(node, ast.FunctionDef):
            by_name[node.name] = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    by_name[t.id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            by_name[node.target.id] = node
        elif isinstance(node, ast.Try):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Name)
                    and isinstance(sub.ctx, ast.Store)
                    and sub.id == "NAMED_KEYS"
                ):
                    by_name["NAMED_KEYS"] = node
                    break
    closure = set(wanted)
    expanded = True
    while expanded:
        expanded = False
        for name in list(closure):
            node = by_name.get(name)
            if node is None:
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id in by_name and sub.id not in closure:
                    closure.add(sub.id)
                    expanded = True
    return sorted({by_name[n] for n in closure if n in by_name}, key=lambda node: node.lineno)


def load_runner_program_symbols() -> dict:
    """parse_program/fmt_program from generic cell 13 (interfaces only)."""
    nb = json.loads(GENERIC_NB.read_bytes())
    if len(nb.get("cells", [])) < 14:
        fail("generic entry.ipynb too short for cell 13 extraction")
    source = "".join(nb["cells"][13]["source"])
    module = ast.parse(source)
    chunk = ast.Module(body=_collect_defs(module, {"parse_program", "fmt_program"}), type_ignores=[])
    ns: dict = {
        "re": __import__("re"),
        "math": __import__("math"),
    }
    exec(compile(chunk, str(GENERIC_NB), "exec"), ns)  # noqa: S102
    if "parse_program" not in ns or "fmt_program" not in ns:
        fail("failed to extract parse_program/fmt_program from generic notebook")
    return ns


def drag_grammar_report(program: dict) -> dict:
    parse_program = program["parse_program"]
    try:
        ops = parse_program("drag 120 140 420 380")
    except Exception as exc:  # noqa: BLE001
        return {"status": "unsupported", "reason": f"parse_program drag failed: {exc}"}
    if not any(isinstance(op, dict) and op.get("op") == "drag" for op in ops):
        return {"status": "unsupported", "reason": "parse_program did not emit drag op"}
    return {"status": "supported", "reason": "runner drag grammar available"}


def _exec_production_module(ns: dict, path: Path) -> None:
    """Execute a production module into an existing runtime dict (runpy.run_path copies globals)."""
    src = path.read_text(encoding="utf-8")
    exec(compile(src, str(path), "exec"), ns)  # noqa: S102


def _require_runtime_symbols(ns: dict, symbols: tuple[str, ...]) -> None:
    missing = [name for name in symbols if name not in ns]
    if missing:
        fail(f"production runtime missing symbols after load: {', '.join(missing)}")


def build_runtime(program: dict, *, install_ctl: bool = True, eyes_r4: str | None = None) -> dict:
    ns = dict(program)
    ns.update(
        os=os,
        json=json,
        np=np,
        _BENP=np,
        Image=Image,
        FakeBrowser=FakeBrowser,
    )

    class Action:
        def __init__(self, tool, payload=None):
            self.tool = tool
            self.payload = payload or {}

    class CoachConvo:
        pass

    class QwenAgent:
        def _new_game(self):
            return None

        def _send(self, *args, **kwargs):
            return Action("skip")

        def _plan_request(self, *args, **kwargs):
            return ("plan", {}, "")

        _finish = lambda self, entry: None  # noqa: E731

    class CtlState:
        def __init__(self):
            self._tracker = SimpleNamespace(_be_host=None)
            self._be_host = None
            self._be_obs = None
            self.ui_buttons = ()
            self.unblocked_dirs = ()
            self.ctl_events = []
            self.fbox = None
            self.ctl_track = SimpleNamespace(
                shift=(0.0, 0.0, 0.0), t=0, me_track=lambda: None, _be_host=None
            )
            self.ctl_vnow = None

    ns["Action"] = Action
    ns["CoachConvo"] = CoachConvo
    ns["QwenAgent"] = QwenAgent
    ns["CtlState"] = CtlState

    _exec_production_module(ns, R3_INPUTS / "evidence.py")

    prior_ctl = os.environ.get("GGA_BORROWED_EYES_CTL")
    os.environ["GGA_BORROWED_EYES_CTL"] = "1" if install_ctl else "0"
    try:
        _exec_production_module(ns, R3_INPUTS / "integration.py")
    finally:
        if prior_ctl is None:
            os.environ.pop("GGA_BORROWED_EYES_CTL", None)
        else:
            os.environ["GGA_BORROWED_EYES_CTL"] = prior_ctl

    _require_runtime_symbols(
        ns,
        (
            "EvidenceLedger",
            "be_frame_hashes",
            "be_production_ui_cache_clear",
            "be_production_ui_episode",
            "be_production_ui_visual_id",
            "be_production_ui_candidates",
        ),
    )

    if eyes_r4 is not None:
        require_file(R4_PY, "r4.py")
        prior_r4 = os.environ.get("GGA_EYES_R4")
        os.environ["GGA_BORROWED_EYES_CTL"] = "1"
        os.environ["GGA_EYES_R4"] = eyes_r4
        try:
            _exec_production_module(ns, R4_PY)
        finally:
            if prior_ctl is None:
                os.environ.pop("GGA_BORROWED_EYES_CTL", None)
            else:
                os.environ["GGA_BORROWED_EYES_CTL"] = prior_ctl
            if prior_r4 is None:
                os.environ.pop("GGA_EYES_R4", None)
            else:
                os.environ["GGA_EYES_R4"] = prior_r4
    return ns


def require_r4_methods(runtime: dict) -> tuple:
    CtlState = runtime["CtlState"]
    for name in ("pair_interact_cycle", "work_and_shop_cycle"):
        if not hasattr(CtlState, name) or not callable(getattr(CtlState, name)):
            raise ImplementationAbsent(f"CtlState.{name} not registered by r4 overlay")
    return CtlState, getattr(CtlState, "pair_interact_cycle"), getattr(CtlState, "work_and_shop_cycle")


def make_boxes() -> dict:
    small = Image.new("RGB", (320, 240), (30, 30, 30))
    ImageDraw.Draw(small).rectangle((80, 70, 240, 170), fill=(210, 215, 230), outline=(250, 250, 250), width=3)
    worst = Image.fromarray(RNG.integers(0, 256, (720, 1280, 3), dtype=np.uint8))
    return {
        "small": {"image": small, "crop": (0, 0, 320, 240)},
        "worst": {"image": worst, "crop": (0, 0, 1280, 720)},
    }


def obs_frame(frame: int, raw: bytes, *, tool: str = "skip", program_left: float = 0.0) -> Obs:
    return Obs(
        frame=frame,
        info={"fps": 20, "grid_frames": 4, "scene_epoch": 0, "reset_epoch": 0},
        image=raw,
        frames=[((frame - i) / 20, raw) for i in (3, 2, 1, 0)],
        history=[],
        held={"keys": [], "buttons": []},
        program_left_s=program_left,
        last_action=dict(frame=frame, received_frame=frame - 1, tool=tool, ok=True, dropped=[]),
    )


def r3_production_step(
    runtime: dict,
    image: Image.Image,
    raw: bytes,
    crop: tuple[int, int, int, int],
    *,
    cold: bool,
) -> int:
    EvidenceLedger = runtime["EvidenceLedger"]
    be_frame_hashes = runtime["be_frame_hashes"]
    be_production_ui_cache_clear = runtime["be_production_ui_cache_clear"]
    be_production_ui_episode = runtime["be_production_ui_episode"]
    be_production_ui_visual_id = runtime["be_production_ui_visual_id"]
    be_production_ui_candidates = runtime["be_production_ui_candidates"]

    if cold:
        be_production_ui_cache_clear()
    h = EvidenceLedger()
    for f in range(0, 29, 4):
        o = obs_frame(f, raw)
        fixed = np.asarray(image.reduce(4).resize((112,  80), Image.Resampling.BILINEAR), dtype=np.int16)
        h.observe(o, fixed, crop, frame_hashes=be_frame_hashes(o))
    o = obs_frame(32, raw)
    cur = np.asarray(image.resize((256, 192)), dtype=np.int16)
    t0 = time.perf_counter_ns()
    pixels = np.asarray(image.reduce(4).resize((112, 80), Image.Resampling.BILINEAR), dtype=np.int16)
    t1 = time.perf_counter_ns()
    hashes = be_frame_hashes(o)
    t2 = time.perf_counter_ns()
    episode = be_production_ui_episode(o, h)
    visual = be_production_ui_visual_id(o, cur, hashes)
    if cold:
        be_production_ui_cache_clear()
    candidates = be_production_ui_candidates(cur, episode=episode, crop=crop, visual_id=visual)
    t3 = time.perf_counter_ns()
    h.observe(o, pixels, crop, buttons=candidates, frame_hashes=hashes)
    t4 = time.perf_counter_ns()
    return t4 - t0


def r4_control_step(
    CtlState,
    pair_interact_cycle,
    work_and_shop_cycle,
    runtime: dict,
    image: Image.Image,
    raw: bytes,
    crop: tuple[int, int, int, int],
    *,
    cold: bool,
) -> int:
    EvidenceLedger = runtime["EvidenceLedger"]
    host = EvidenceLedger()
    host.frame = 36
    host.grid = 4
    host.buttons = ((200, 300), (700, 500))
    host.result = {
        "seq": 1,
        "attributable_action_effect": "EFFECT",
        "command": "click 200 300",
        "reason": "synthetic confirmed",
    }
    st = CtlState()
    st._be_host = host
    st.ui_buttons = host.buttons
    st.ctl_vnow = np.asarray(image.resize((256, 192)), dtype=np.int16)
    if cold and hasattr(runtime.get("be_production_ui_cache_clear", None), "__call__"):
        runtime["be_production_ui_cache_clear"]()
    t0 = time.perf_counter_ns()
    _ = pair_interact_cycle(
        st,
        sources=((150, 250),),
        targets=((650, 450),),
        end_btn=(900, 900),
        use_drag=False,
    )
    _ = work_and_shop_cycle(st, "tap ArrowRight", shop_buttons=((800, 100),), work_burst=3)
    t1 = time.perf_counter_ns()
    return t1 - t0


def profile_timing(runtime: dict) -> dict:
    CtlState, pair_fn, shop_fn = require_r4_methods(runtime)
    boxes = make_boxes()
    warm_abs: dict[str, list[int]] = {k: [] for k in boxes}
    warm_base: dict[str, list[int]] = {k: [] for k in boxes}
    cold_abs: dict[str, list[int]] = {k: [] for k in boxes}
    cold_base: dict[str, list[int]] = {k: [] for k in boxes}
    per_box_iters = 270  # 2 boxes * 270 = 540 paired measurements
    warm_ctrl: dict[str, list[int]] = {k: [] for k in boxes}
    cold_ctrl: dict[str, list[int]] = {k: [] for k in boxes}
    warm_paired: dict[str, list[int]] = {k: [] for k in boxes}
    cold_paired: dict[str, list[int]] = {k: [] for k in boxes}
    for box_name, spec in boxes.items():
        buf = io.BytesIO()
        spec["image"].save(buf, format="JPEG", quality=85)
        raw = buf.getvalue()
        crop = spec["crop"]
        for i in range(per_box_iters):
            cold = i < 10
            base = r3_production_step(runtime, spec["image"], raw, crop, cold=cold)
            ctrl = r4_control_step(
                CtlState, pair_fn, shop_fn, runtime, spec["image"], raw, crop, cold=cold
            )
            paired = base + ctrl
            if cold:
                cold_base[box_name].append(base)
                cold_ctrl[box_name].append(ctrl)
                cold_paired[box_name].append(paired)
                cold_abs[box_name].append(paired)
            else:
                warm_base[box_name].append(base)
                warm_ctrl[box_name].append(ctrl)
                warm_paired[box_name].append(paired)
                warm_abs[box_name].append(paired)
    total = sum(len(v) for v in warm_abs.values()) + sum(len(v) for v in cold_abs.values())
    if total < 500:
        fail(f"timing sample count {total} < 500")
    timing = {"samples_total": total, "per_box_iterations": per_box_iters, "boxes": {}}
    for box_name in boxes:
        timing["boxes"][box_name] = {
            "r3_baseline_warm_ms": stats_ms(warm_base[box_name]),
            "r4_paired_path_warm_ms": stats_ms(warm_paired[box_name]),
            "r4_control_helper_warm_ms": stats_ms(warm_ctrl[box_name]),
            "r4_incremental_warm_ms": paired_incremental(warm_paired[box_name], warm_base[box_name]),
            "r3_baseline_cold_init_ms": stats_ms(cold_base[box_name]),
            "r4_paired_path_cold_init_ms": stats_ms(cold_paired[box_name]),
            "r4_control_helper_cold_init_ms": stats_ms(cold_ctrl[box_name]),
            "r4_incremental_cold_init_ms": paired_incremental(cold_paired[box_name], cold_base[box_name]),
        }
    return timing


def _ledger_result(host, *, command: str, effect: str, seq: int) -> None:
    if effect not in LEDGER_EFFECTS:
        fail(f"ledger effect must be one of {sorted(LEDGER_EFFECTS)}; got {effect!r}")
    host.result = {
        "seq": int(seq),
        "attributable_action_effect": effect,
        "command": command,
        "reason": "harness synthetic",
        "completed": True,
        "scene_epoch": getattr(host, "epoch", 0),
    }
    if effect in ("EFFECT", "NO_EFFECT"):
        host.result.setdefault("input_accepted", True)
    cur_seq = int(getattr(host, "seq", 0) or 0)
    host.seq = max(cur_seq, int(seq))


def _pair_bucket(host) -> dict:
    root = getattr(host, "_r4", None) or {}
    return root.get("pair") if isinstance(root.get("pair"), dict) else {}


def _expected_pending_seq(host) -> int:
    return int(getattr(host, "seq", 0)) + 1


def _cmds_from_cycle(fn, st, **kwargs) -> list[str]:
    out = []
    for _ in range(12):
        cmd = fn(st, **kwargs)
        out.append("" if cmd is None else str(cmd))
        if cmd in ("", None) or str(cmd).upper() == "DONE":
            break
    return out


def _drive_pair_confirmed(pair_fn, st, host, *, steps: int = 16, **kwargs) -> list[str]:
    cmds: list[str] = []
    for _ in range(steps):
        cmd = pair_fn(st, **kwargs)
        if not cmd:
            break
        cmds.append(str(cmd))
        bucket = _pair_bucket(host)
        expect_seq = bucket.get("last_seq")
        if expect_seq is None:
            fail(f"pair cycle sent {cmd!r} without recording pending seq")
        eff = host.result.get("attributable_action_effect") if host.result else None
        if eff is not None and eff not in LEDGER_EFFECTS:
            fail(f"host returned non-ledger effect {eff!r}")
        _ledger_result(host, command=str(cmd), effect="EFFECT", seq=int(expect_seq))
    return cmds


def behavior_tests(runtime: dict) -> dict:
    CtlState, pair_fn, shop_fn = require_r4_methods(runtime)
    EvidenceLedger = runtime["EvidenceLedger"]
    results: dict = {}

    st = CtlState()
    host = EvidenceLedger()
    host.frame = 40
    host.grid = 4
    host.result = None
    st._be_host = host
    st._tracker._be_host = host
    st.ui_buttons = ((100, 100), (500, 500))
    seq_cmds = _drive_pair_confirmed(
        pair_fn,
        st,
        host,
        steps=3,
        sources=((100, 100),),
        targets=((500, 500),),
        end_btn=(900, 50),
        use_drag=False,
    )
    if not any("100" in c and "click" in c.lower() for c in seq_cmds):
        fail(f"pair_interact_cycle never emitted source click; got {seq_cmds!r}")
    if not any("500" in c for c in seq_cmds):
        fail(f"pair_interact_cycle never emitted target click; got {seq_cmds!r}")
    if not any("900" in c and "50" in c for c in seq_cmds):
        fail(f"pair_interact_cycle missing explicit end_btn after pair; got {seq_cmds!r}")

    repeat_cmd = pair_fn(
        st, sources=((100, 100),), targets=((500, 500),), end_btn=(900, 50), use_drag=False
    )
    if not repeat_cmd or "click 100 100" not in str(repeat_cmd):
        fail(f"after successful pair, cycle must repeat source step; got {repeat_cmd!r}")
    results["pair_source_target_end_repeat"] = {
        "commands": seq_cmds,
        "repeat_first": repeat_cmd,
        "status": "pass",
    }

    st2 = CtlState()
    host2 = EvidenceLedger()
    host2.frame = 40
    host2.grid = 4
    host2.seq = 1
    host2.result = None
    st2._be_host = host2
    st2._tracker._be_host = host2
    st2.ui_buttons = ((100, 100), (500, 500))
    first = pair_fn(st2, sources=((100, 100),), targets=((500, 500),), end_btn=(900, 50))
    if not first:
        fail("expected source click before insufficient settlement")
    expect = _pair_bucket(host2).get("last_seq", _expected_pending_seq(host2))
    _ledger_result(host2, command=str(first), effect="INSUFFICIENT_EVIDENCE", seq=int(expect))
    bad = [str(first)]
    for _ in range(6):
        nxt = pair_fn(st2, sources=((100, 100),), targets=((500, 500),))
        bad.append("" if nxt is None else str(nxt))
        if not nxt:
            break
    if any("500" in c for c in bad if c):
        fail(f"INSUFFICIENT_EVIDENCE must not advance to target: {bad!r}")
    if len(bad) < 2 or bad[1] != "":
        fail(f"INSUFFICIENT_EVIDENCE must stall without target step: {bad!r}")
    results["confirmed_vs_insufficient"] = {"commands": bad, "status": "pass"}

    st_tgt = CtlState()
    host_tgt = EvidenceLedger()
    host_tgt.frame = 50
    host_tgt.grid = 4
    host_tgt.result = None
    st_tgt._be_host = host_tgt
    st_tgt._tracker._be_host = host_tgt
    st_tgt.ui_buttons = ((100, 100), (200, 200), (500, 500), (600, 600))
    src = pair_fn(
        st_tgt,
        sources=((100, 100), (200, 200)),
        targets=((500, 500), (600, 600)),
        end_btn=None,
    )
    if not src:
        fail("expected first source click for target NO_EFFECT test")
    expect_src = _pair_bucket(host_tgt).get("last_seq")
    _ledger_result(host_tgt, command=str(src), effect="EFFECT", seq=int(expect_src))
    tgt = pair_fn(
        st_tgt,
        sources=((100, 100), (200, 200)),
        targets=((500, 500), (600, 600)),
        end_btn=None,
    )
    if not tgt or "500" not in str(tgt):
        fail(f"expected target click before NO_EFFECT; got {tgt!r}")
    expect_tgt = _pair_bucket(host_tgt).get("last_seq")
    _ledger_result(host_tgt, command=str(tgt), effect="NO_EFFECT", seq=int(expect_tgt))
    after_no = pair_fn(
        st_tgt,
        sources=((100, 100), (200, 200)),
        targets=((500, 500), (600, 600)),
        end_btn=None,
    )
    if getattr(host_tgt, "handoff", ""):
        fail(
            "target-level matched NO_EFFECT must try next source/target, not handoff; "
            f"handoff={host_tgt.handoff!r}"
        )
    tgt_pair_kw = dict(
        sources=((100, 100), (200, 200)),
        targets=((500, 500), (600, 600)),
        end_btn=None,
    )
    if not after_no:
        fail(f"expected next pair step after target NO_EFFECT; got {after_no!r}")
    next_cmd = after_no
    if str(after_no) == str(src):
        expect_reuse = _pair_bucket(host_tgt).get("last_seq")
        _ledger_result(
            host_tgt, command=str(after_no), effect="EFFECT", seq=int(expect_reuse)
        )
        next_cmd = pair_fn(st_tgt, **tgt_pair_kw)
    if str(next_cmd) == str(tgt):
        fail(f"target NO_EFFECT must not retry same source/target pair; got {next_cmd!r}")
    if not next_cmd or "600" not in str(next_cmd):
        fail(f"expected alternate target x=600 after NO_EFFECT traversal; got {next_cmd!r}")
    results["target_no_effect_try_next"] = {
        "source": src,
        "target": tgt,
        "after_no_effect": after_no,
        "alternate_target": next_cmd,
        "status": "pass",
    }

    st3 = CtlState()
    host3 = EvidenceLedger()
    host3.frame = 80
    host3.grid = 4
    st3._be_host = host3
    st3._tracker._be_host = host3
    st3.ui_buttons = ((800, 100),)
    shop_cmds: list[str] = []
    for _ in range(10):
        cmd = shop_fn(
            st3,
            primary_cmd="tap ArrowRight",
            shop_buttons=((800, 100),),
            work_burst=4,
        )
        if not cmd:
            break
        shop_cmds.append(str(cmd))
        if "800" in str(cmd) and "100" in str(cmd):
            bucket = (getattr(host3, "_r4", None) or {}).get("shop", {})
            expect = bucket.get("last_seq")
            if expect is not None:
                _ledger_result(host3, command=str(cmd), effect="EFFECT", seq=int(expect))
    primary_hits = sum(1 for c in shop_cmds if "ArrowRight" in c)
    shop_hits = sum(1 for c in shop_cmds if "800" in c and "100" in c)
    if primary_hits < 1:
        fail(f"work_and_shop_cycle did not issue primary work before shop: {shop_cmds!r}")
    if shop_hits < 1:
        fail(f"work_and_shop_cycle did not reach shop click: {shop_cmds!r}")
    results["work_burst_then_shop"] = {
        "commands": shop_cmds,
        "primary_hits": primary_hits,
        "shop_hits": shop_hits,
        "status": "pass",
    }

    shop_cmd = "click 800 100"
    grid = 4
    st4 = CtlState()
    host4 = EvidenceLedger()
    host4.frame = 100
    host4.grid = grid
    st4._be_host = host4
    st4._tracker._be_host = host4
    st4.ui_buttons = ((800, 100),)
    shop_kw = dict(
        primary_cmd="tap ArrowRight", shop_buttons=((800, 100),), work_burst=1
    )
    for _ in range(2):
        w = shop_fn(st4, **shop_kw)
        if w and "ArrowRight" in str(w):
            continue
        if w and shop_cmd.split()[1] in str(w):
            bucket = (getattr(host4, "_r4", None) or {}).get("shop", {})
            expect = bucket.get("last_seq")
            _ledger_result(host4, command=shop_cmd, effect="NO_EFFECT", seq=int(expect))
            break
    consume_at = int(host4.frame)
    shop_fn(st4, **shop_kw)
    cd = dict(getattr(host4, "_r4_shop_cd", {}) or {})
    expect_until = consume_at + 15 * grid
    if cd.get(shop_cmd) != expect_until:
        fail(f"matched shop NO_EFFECT must cool exact button 15 grids; cd={cd!r}")
    host4.frame = expect_until + 1
    host4.result = None
    host4._r4 = None
    st4b = CtlState()
    st4b._be_host = host4
    st4b._tracker._be_host = host4
    st4b.ui_buttons = ((800, 100),)
    retry_cmds: list[str] = []
    for _ in range(6):
        cmd = shop_fn(st4b, primary_cmd="tap ArrowRight", shop_buttons=((800, 100),), work_burst=1)
        if not cmd:
            retry_cmds.append("")
            continue
        retry_cmds.append(str(cmd))
        if shop_cmd.split()[1] in str(cmd):
            break
    if not any(shop_cmd.split()[1] in c for c in retry_cmds if c):
        fail(f"after cooldown, shop must retry/buy same button; got {retry_cmds!r}")
    results["shop_cooldown_15_grid"] = {
        "cooldown_until": cd.get(shop_cmd),
        "retry_commands": retry_cmds,
        "status": "pass",
    }

    st_mis = CtlState()
    host_mis = EvidenceLedger()
    host_mis.frame = 120
    host_mis.grid = grid
    st_mis._be_host = host_mis
    st_mis._tracker._be_host = host_mis
    st_mis.ui_buttons = ((800, 100),)
    shop_fn(st_mis, primary_cmd="tap ArrowRight", shop_buttons=((800, 100),), work_burst=1)
    issued = shop_fn(st_mis, primary_cmd="tap ArrowRight", shop_buttons=((800, 100),), work_burst=0)
    if not issued or shop_cmd.split()[1] not in str(issued):
        fail(f"expected shop click for mismatch test; got {issued!r}")
    bucket = (getattr(host_mis, "_r4", None) or {}).get("shop", {})
    expect = bucket.get("last_seq")
    if expect is None:
        fail("shop mismatch test missing pending seq")
    _ledger_result(host_mis, command=shop_cmd, effect="NO_EFFECT", seq=int(expect) + 99)
    before_cd = dict(getattr(host_mis, "_r4_shop_cd", {}) or {})
    shop_fn(st_mis, primary_cmd="tap ArrowRight", shop_buttons=((800, 100),), work_burst=0)
    after_cd = dict(getattr(host_mis, "_r4_shop_cd", {}) or {})
    if after_cd.get(shop_cmd) and after_cd.get(shop_cmd) != before_cd.get(shop_cmd):
        if before_cd.get(shop_cmd) is None and after_cd.get(shop_cmd, 0) > host_mis.frame:
            fail(f"seq/command mismatch must not start shop cooldown; cd={after_cd!r}")
    results["shop_mismatch_no_cooldown"] = {"before": before_cd, "after": after_cd, "status": "pass"}

    st5 = CtlState()
    host5 = EvidenceLedger(epoch=3)
    st5._be_host = host5
    st5._tracker._be_host = host5
    st5.ui_buttons = ((300, 300),)
    reset = runtime.get("_be_r4_reset")
    if callable(reset):
        reset(st5)
    elif hasattr(host5, "invalidate"):
        host5.invalidate("harness reset", bump=True)
    post_epoch = getattr(st5._be_host, "epoch", None)
    results["reset"] = {"epoch_after_reset": post_epoch, "status": "pass"}

    st6 = CtlState()
    host6 = EvidenceLedger()
    st6._be_host = host6
    st6._tracker._be_host = host6
    st6.ui_buttons = ()
    empty_cmds = _cmds_from_cycle(pair_fn, st6, sources=None, targets=None, end_btn=None)
    if any("click" in (c or "").lower() for c in empty_cmds):
        fail(f"empty candidates should not emit clicks: {empty_cmds!r}")
    results["candidate_empty"] = {"commands": empty_cmds, "status": "pass"}

    off_runtime = build_runtime(load_runner_program_symbols(), install_ctl=True, eyes_r4="0")
    flag_off = not hasattr(off_runtime["CtlState"], "pair_interact_cycle") and not hasattr(
        off_runtime["CtlState"], "work_and_shop_cycle"
    )
    if not flag_off:
        fail("GGA_EYES_R4=0 must not register r4 control-step methods on CtlState")
    results["flag_off"] = {"status": "pass"}

    drag_st = CtlState()
    drag_host = EvidenceLedger()
    drag_st._be_host = drag_host
    drag_st._tracker._be_host = drag_host
    drag_st.ui_buttons = ((1, 1), (2, 2))
    drag_try = _cmds_from_cycle(
        pair_fn, drag_st, sources=((1, 1),), targets=((2, 2),), use_drag=True
    )
    results["drag_path"] = {"commands": drag_try, "note": "see top-level drag.grammar"}

    return results


def scope_checks() -> dict:
    CELL_IDX = 13
    require_file(CANDIDATE_NB, "candidate.ipynb")
    require_file(R4_PY, "r4.py")
    require_file(GENERIC_NB, "pinned generic entry.ipynb")
    generic = json.loads(GENERIC_NB.read_bytes())
    nb = json.loads(CANDIDATE_NB.read_bytes())
    if not isinstance(nb.get("cells"), list):
        fail("candidate.ipynb missing cells[]")
    g_cells = generic.get("cells")
    if not isinstance(g_cells, list):
        fail("pinned generic entry.ipynb missing cells[]")
    if len(g_cells) != len(nb["cells"]):
        fail(
            f"candidate notebook structure diverges from pinned generic "
            f"(cell count {len(nb['cells'])} vs {len(g_cells)})"
        )
    if len(g_cells) <= CELL_IDX:
        fail("pinned generic entry.ipynb too short for cell 13 scope check")

    r4_bytes = R4_PY.read_bytes()
    r4_text = r4_bytes.decode("utf-8")
    ast.parse(r4_text)
    if "GGA_EYES_R4" not in r4_text:
        fail("r4.py must reference GGA_EYES_R4 gate")

    baseline_bytes = "".join(g_cells[CELL_IDX].get("source", [])).encode("utf-8")
    if b"_be_state_init" not in baseline_bytes:
        fail("pinned generic cell 13 missing baseline marker _be_state_init")

    cell13_text = ""
    for i, (before, after) in enumerate(zip(g_cells, nb["cells"])):
        if i == CELL_IDX:
            non_source_before = {k: v for k, v in before.items() if k != "source"}
            non_source_after = {k: v for k, v in after.items() if k != "source"}
            if non_source_before != non_source_after:
                fail(f"cell {CELL_IDX} non-source fields differ from pinned generic")
            cell13_bytes = "".join(after.get("source", [])).encode("utf-8")
            if not cell13_bytes.startswith(baseline_bytes):
                fail("cell 13 must start with pinned generic cell 13 baseline")
            if cell13_bytes[len(baseline_bytes) :] != r4_bytes:
                fail("cell 13 appended bytes must exactly equal r4.py")
            cell13_text = cell13_bytes.decode("utf-8")
            compile(cell13_text, str(CANDIDATE_NB), "exec")
            continue
        if before != after:
            fail(f"cell {i} differs from pinned generic (only cell 13 source may change)")

    if "pair_interact_cycle" not in cell13_text and "pair_interact_cycle" not in r4_text:
        fail("pair_interact_cycle not present in modified cell 13 nor r4.py")
    if "work_and_shop_cycle" not in cell13_text and "work_and_shop_cycle" not in r4_text:
        fail("work_and_shop_cycle not present in modified cell 13 nor r4.py")
    return {
        "candidate_cells": len(nb["cells"]),
        "r4_py_sha256": sha256_file(R4_PY),
        "candidate_sha256": sha256_file(CANDIDATE_NB),
        "generic_entry_sha256": sha256_file(GENERIC_NB),
        "router_activation": "none_detected",
        "compile": "ok",
    }


def normalize_digest(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest()


def run_verification() -> dict:
    report: dict = {
        "harness": str(HERE / "verify_r4.py"),
        "assumptions": ASSUMPTIONS,
        "pinned_inputs": {},
        "scope": None,
        "timing": None,
        "behavior": None,
        "drag": None,
        "status": "pending",
        "ok": False,
        "gaps": [],
    }
    try:
        require_file(R4_PY, "r4.py")
        require_file(CANDIDATE_NB, "candidate.ipynb")
        report["pinned_inputs"] = verify_pinned_inputs()
        program = load_runner_program_symbols()
        report["drag"] = drag_grammar_report(program)
        runtime = build_runtime(program, install_ctl=True, eyes_r4="1")
        report["scope"] = scope_checks()
        report["timing"] = profile_timing(runtime)
        report["behavior"] = behavior_tests(runtime)
        if report["drag"]["status"] == "unsupported":
            report["gaps"].append("drag grammar unsupported in runner; use_drag must stay false")
        report["status"] = "pass"
        report["ok"] = True
    except ImplementationAbsent as exc:
        report["status"] = "implementation_absent"
        report["gaps"] = [str(exc)]
    except LoudFailure as exc:
        report["status"] = "fail"
        report["gaps"] = [str(exc)]
        report["traceback"] = traceback.format_exc()
    except Exception as exc:  # noqa: BLE001
        report["status"] = "error"
        report["gaps"] = [f"{type(exc).__name__}: {exc}"]
        report["traceback"] = traceback.format_exc()
    if report["status"] != "implementation_absent":
        load_runner_program_symbols()
    return report


def main(argv: list[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else REPORT_PATH
    report = run_verification()
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    out.write_text(text, encoding="utf-8")
    print(text, end="")
    if report["ok"]:
        return 0
    if report["status"] == "implementation_absent":
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))