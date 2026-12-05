"""Deterministically build the independently authorized R21 review candidate.

Only transforms reviewed source. Never imports the candidate, installs software,
starts model serving, opens development assets, or executes notebook cells.
"""
from __future__ import annotations

import argparse
import ast
import copy
import difflib
import hashlib
import importlib.util
import io
import tokenize
import json
from pathlib import Path

from preflight import REQUIRED_ENV
from source_audit import audit, python_source

HERE = Path(__file__).resolve().parent
BASELINE_SHA = "f0f8910f932a4d76b4bd7097a165f47ba4ee9975ef031a3d34cae12dd37a7493"
ARCHIVE_SHA = "308a38abce8a86b0716db6b733a1b294ccf606720919b0f4a1b5ccb8dceb4996"
PARENT_COMMIT = "0aca786d82c85077809b7ad34b66ac287003dd1e"
PREVIOUS_CANDIDATE_SHA = "5dbc53a2cf0b7dd0f8c589f4762ca6c2c50841f1c8166636460bff042d07de64"
PREDECESSOR_PATH = "history/0aca786d/entry.ipynb"
INCREMENTAL_PATCH = "from-0aca786d.patch"
PATCH_SEQUENCE = ("rtc_patch", "causal_patch", "g1_patch", "g23_patch", "g4_patch",
                  "r21_hotpath", "r21_causality", "r21_contracts", "r21_lifecycle", "r21_refactor", "r21_07_evidence", "r21_07_perception")
R21_07_UI_DETECTOR = HERE / "patches" / "r21_07_ui_detector.py"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(nb, i):
    return "".join(nb["cells"][i]["source"])


def set_source(nb, i, code):
    nb["cells"][i]["source"] = code.splitlines(keepends=True)


def _replace_be_ui_candidates(cell13: str, detector_text: str) -> str:
    compile(detector_text, str(R21_07_UI_DETECTOR), "exec")
    det_tree = ast.parse(detector_text)
    expected = ("_be_rgb_int16", "_be_grid_candidates", "_be_foreground_components",
                "_be_normalize_box", "_be_rectangle_scan",
                "be_ui_candidates")
    if (len(det_tree.body) != len(expected)
            or any(not isinstance(n, ast.FunctionDef) for n in det_tree.body)
            or tuple(n.name for n in det_tree.body) != expected):
        raise ValueError(
            "detector must contain only the reviewed geometry helpers and entry point; got "
            + repr([getattr(n, 'name', type(n).__name__) for n in det_tree.body])
        )
    docstrings = set()
    for fn in ast.walk(det_tree):
        if isinstance(fn, ast.FunctionDef) and ast.get_docstring(fn):
            doc = fn.body[0]
            docstrings.update(range(doc.lineno, doc.end_lineno + 1))
    tokens = list(tokenize.generate_tokens(io.StringIO(detector_text).readline))
    ignored = {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
               tokenize.COMMENT, tokenize.ENDMARKER}
    code_lines = {token.start[0] for token in tokens if token.type not in ignored} - docstrings
    if len(code_lines) > 320 or any(token.type == tokenize.OP and token.string == ";" for token in tokens):
        raise ValueError(f"detector module violates Neon line/semicolon budget: {len(code_lines)} lines")
    definitions = [ast.get_source_segment(detector_text, node) for node in det_tree.body]
    if any(definition is None for definition in definitions):
        raise ValueError("cannot recover reviewed detector source in " + str(R21_07_UI_DETECTOR))
    entry = det_tree.body[-1]
    if entry.end_lineno - entry.lineno + 1 > 110:
        raise ValueError("be_ui_candidates exceeds the 110 physical-line hard limit")
    replacement = "\n\n\n".join(definitions)
    cell_tree = ast.parse(cell13)
    if any(isinstance(n, ast.FunctionDef) and n.name in expected[:-1] for n in cell_tree.body):
        raise ValueError("geometry helper already present before detector replacement")
    matches = [n for n in cell_tree.body if isinstance(n, ast.FunctionDef) and n.name == "be_ui_candidates"]
    if len(matches) != 1:
        raise ValueError("definition mismatch: be_ui_candidates (" + str(len(matches)) + " matches)")
    node = matches[0]
    lines = cell13.splitlines(keepends=True)
    body = replacement if replacement.endswith("\n") else replacement + "\n"
    lines[node.lineno - 1 : node.end_lineno] = [body]
    updated = "".join(lines)
    compile(updated, "cell_13.py", "exec")
    return updated


def build(baseline: Path, output: Path) -> dict:
    if digest(baseline) != BASELINE_SHA:
        raise ValueError("refuse an unrecognized baseline; never patch by filename alone")
    predecessor = HERE / PREDECESSOR_PATH
    if digest(predecessor) != PREVIOUS_CANDIDATE_SHA:
        raise ValueError("refuse an unrecognized authorized predecessor")
    if output.exists() and any(output.iterdir()):
        raise ValueError("refuse a nonempty build directory; preserve frozen outputs")
    original_text = baseline.read_bytes().decode("utf-8")
    original = json.loads(original_text)
    nb = copy.deepcopy(original)
    patches = []
    for name in PATCH_SEQUENCE:
        path = HERE / "patches" / (name + ".py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        nb = module.apply(nb)
        patches.append({"path": "patches/" + path.name, "sha256": digest(path)})

    cell6 = source(nb, 6)
    old = 'os.environ.update(GGA_RTC_PREFETCH="1", GGA_BORROWED_EYES_CTL="1", GGA_DEFEAT_MODAL_HANDOFF="0")'
    if cell6.count(old) != 1:
        raise ValueError("cell 6 configuration anchor mismatch")
    frozen = ("R21_ACCEPTANCE_ENV = " + repr(REQUIRED_ENV)
              + "\nfor _r21_key, _r21_value in R21_ACCEPTANCE_ENV.items():\n"
                "    os.environ.setdefault(_r21_key, _r21_value)")
    set_source(nb, 6, cell6.replace(old, frozen, 1))

    # R21-07 M2: splice be_ui_candidates from in-repo detector after reviewed patches.
    if not R21_07_UI_DETECTOR.is_file():
        raise ValueError("R21_07 ui detector source missing: " + str(R21_07_UI_DETECTOR))
    det_text = R21_07_UI_DETECTOR.read_text(encoding="utf-8")
    set_source(nb, 13, _replace_be_ui_candidates(source(nb, 13), det_text))
    patches.append({
        "path": "patches/r21_07_ui_detector.py",
        "sha256": digest(R21_07_UI_DETECTOR),
        "role": "r21_07_be_ui_candidates",
    })

    # A notebook proof cannot contain its own full-file SHA. The external build
    # manifest binds that SHA. This literal binds the prefix only, without claiming
    # that a runtime hash list alone detects monkeypatches or unpinned dependencies.
    prefix = [{"cell": i, "sha256": hashlib.sha256(source(nb, i).encode()).hexdigest()}
              for i, c in enumerate(nb["cells"][:20]) if c.get("cell_type") == "code"]
    proof = dict(arm="r21-02-independent-6pro-review", candidate_origin="independent_R21_review_build",
                 baseline_sha256=BASELINE_SHA, source_archive_sha256=ARCHIVE_SHA,
                 authorized_parent_commit=PARENT_COMMIT, predecessor_candidate_sha256=PREVIOUS_CANDIDATE_SHA,
                 review_revision="R21-07-M2-closed",
                 retained_prefix_cells=20, retained_code_sha256=prefix, sample_dispatch=False,
                 acceptance_environment=REQUIRED_ENV, coach_think=2000, enabled_by_default=True,
                 cpu_release_status="BLOCK_PENDING_COMPLETE_EVIDENCE",
                 production_dependency_closure_verified=False,
                 proof_scope="declared source identity plus runtime configuration/module checks; not a CPU/B release verdict")
    old20 = source(nb, 20)
    _, tail = old20.split("\n", 1)
    modules = {}
    for i in (15, 16, 17, 18):
        body, target = python_source(source(nb, i))
        modules[Path(target).stem] = hashlib.sha256(body.encode()).hexdigest()
    runtime_guard = '''
# R21 configuration/closure guard: evaluate the bound globals as well as env.
def _r21_require(condition, message):
    if not condition:
        raise RuntimeError(message)
_r21_require(all(os.environ.get(k) == v for k, v in generic_proof['acceptance_environment'].items()), 'R21 environment drift')
_r21_require(RTC_PREFETCH is True and RTC_OPEN_HOLD_FIX is True and CONTROLLER_AUDIT is True and COACH_THINK == 2000, 'R21 runtime binding drift')
_r21_require(getattr(CtlState, 'pair_interact_cycle', None) is pair_interact_cycle, 'r4 pair interface not mounted')
_r21_require(getattr(CtlState, 'work_and_shop_cycle', None) is work_and_shop_cycle, 'r4 work/shop interface not mounted')
_r21_require(QwenAgent._send is _be_send and QwenAgent._plan_request is _be_plan, 'borrowed-eyes binding drift')
import hashlib as _r21_hashlib
import importlib as _r21_importlib
for _r21_module, _r21_sha in R21_EMITTED_MODULE_HASHES.items():
    _r21_loaded = _r21_importlib.import_module(_r21_module)
    _r21_actual = Path(_r21_loaded.__file__).resolve()
    _r21_require(_r21_actual == Path('/kaggle/working/o1', _r21_module + '.py').resolve(), 'module origin drift')
    _r21_require(_r21_hashlib.sha256(_r21_actual.read_bytes()).hexdigest() == _r21_sha, 'module bytes drift')
'''
    tail = tail.replace("generic_proof.update(status='passed', agent_class=Agent.__name__,",
                        "generic_proof.update(status='runtime_identity_checks_passed', agent_class=Agent.__name__,")
    # The inherited model checks also need to remain active under python -O.
    tail_lines = tail.splitlines(keepends=True)
    for node in sorted((n for n in ast.walk(ast.parse(tail)) if isinstance(n, ast.Assert)), key=lambda n:n.lineno, reverse=True):
        message = ast.unparse(node.msg) if node.msg is not None else repr('R21 inherited runtime check: ' + ast.unparse(node.test))
        tail_lines[node.lineno-1:node.end_lineno] = [' ' * node.col_offset + '_r21_require(' + ast.unparse(node.test) + ', ' + message + ')\n']
    tail = ''.join(tail_lines)
    set_source(nb, 20, "generic_proof = " + repr(proof) + "\nR21_EMITTED_MODULE_HASHES = " + repr(modules) + "\n" + runtime_guard + tail)

    changed = [i for i, (a, b) in enumerate(zip(original["cells"], nb["cells"])) if a != b]
    if set(changed) - {6, 10, 13, 15, 19, 20}:
        raise ValueError("unexpected changed cells: " + repr(changed))
    if len(nb["cells"]) != len(original["cells"]):
        raise ValueError("cell count changed")
    for i in changed:
        if {k:v for k,v in original["cells"][i].items() if k != "source"} != {k:v for k,v in nb["cells"][i].items() if k != "source"}:
            raise ValueError("non-source notebook fields changed")
    for i,c in enumerate(nb["cells"]):
        if c.get("cell_type") == "code":
            py, _ = python_source(source(nb, i))
            compile(py, f"cell_{i:02}.py", "exec")
    output.mkdir(parents=True, exist_ok=True)
    entry = output / "entry.ipynb"
    # Keep the original outer JSON line endings. read_text() would normalize
    # CRLF, producing a patch that does not apply to the pinned original bytes.
    newline = "\r\n" if "\r\n" in original_text else "\n"
    entry_text = (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").replace("\n", newline)
    entry.write_bytes(entry_text.encode("utf-8"))
    (output / "entry.ipynb.patch").write_bytes("".join(difflib.unified_diff(
        original_text.splitlines(True), entry_text.splitlines(True),
        fromfile="a/entry.ipynb", tofile="b/entry.ipynb")).encode("utf-8"))
    (output / INCREMENTAL_PATCH).write_bytes("".join(difflib.unified_diff(
        predecessor.read_bytes().decode("utf-8").splitlines(True), entry_text.splitlines(True),
        fromfile="a/entry.ipynb", tofile="b/entry.ipynb")).encode("utf-8"))
    readable_patch = []
    cell_dir = output / "cells"
    cell_dir.mkdir(exist_ok=True)
    for i in changed:
        (cell_dir / f"cell_{i:02}.py").write_bytes(source(nb, i).encode("utf-8"))
        readable_patch.extend(difflib.unified_diff(source(original, i).splitlines(True), source(nb, i).splitlines(True),
            fromfile=f"a/cell_{i:02}.py", tofile=f"b/cell_{i:02}.py"))
    (output / "source.patch").write_bytes("".join(readable_patch).encode("utf-8"))

    # Deterministic export uses exactly the notebook's emitted local modules.
    # It connects to an existing model server only when the real runner calls it.
    module_dir = output / "agent_modules"
    module_dir.mkdir(exist_ok=True)
    for i in (15,16,17,18):
        body, target = python_source(source(nb, i))
        (module_dir / Path(target).name).write_bytes(body.encode("utf-8"))
    preamble = '''# Independent R21 source export; no model-server startup code.
from pathlib import Path
import os, sys, time, hashlib, importlib.util
R21_ACCEPTANCE_ENV = __ENV__
for _r21_key, _r21_value in R21_ACCEPTANCE_ENV.items():
    os.environ.setdefault(_r21_key, _r21_value)
_R21_MODULE_ROOT = Path(__file__).resolve().parent / 'agent_modules'
sys.path.insert(0, str(_R21_MODULE_ROOT))
for _name, _sha in __MODULES__.items():
    _expected = _R21_MODULE_ROOT / (_name + '.py')
    if hashlib.sha256(_expected.read_bytes()).hexdigest() != _sha:
        raise RuntimeError('R21 module bytes mismatch')
    _spec = importlib.util.find_spec(_name)
    if _spec is None or Path(_spec.origin).resolve() != _expected.resolve():
        raise RuntimeError('R21 module origin mismatch')
SERVED_MODEL_NAME = 'flashnext'
FLASH_URL = 'http://127.0.0.1:8001'
FLASH_PROC = FLASH_ARGS = FLASH_ENV = None
NOTEBOOK_START_TIME = time.time()
def _flash_healthy(timeout=2):
    import urllib.request
    try:
        with urllib.request.urlopen(FLASH_URL + '/health', timeout=timeout) as response:
            return response.status == 200
    except OSError:
        return False
def launch_flash():
    raise RuntimeError('Independent review export cannot launch or restart a model server')
def show_log_tail(*args, **kwargs):
    pass
'''.replace("__ENV__", repr(REQUIRED_ENV)).replace("__MODULES__", repr(modules))
    exported = preamble + "\n\n" + "\n\n".join(source(nb, i) for i in (10,13,19))
    compile(exported, "agent.py", "exec")
    (output / "agent.py").write_bytes(exported.encode("utf-8"))
    inspection = audit(entry)
    manifest = dict(candidate_origin="independent_R21_review_build", baseline_sha256=BASELINE_SHA,
                    source_archive_sha256=ARCHIVE_SHA, candidate_sha256=digest(entry),
                    authorized_parent_commit=PARENT_COMMIT, predecessor_candidate_sha256=PREVIOUS_CANDIDATE_SHA,
                    review_revision="R21-07-M2-closed", cumulative_patch_base="frozen original f0f8910f; prior R21 transforms, flat classes, exact evidence snapshots and R21-07 visual geometry",
                    incremental_patch_sha256=digest(output / INCREMENTAL_PATCH),
                    incremental_patch=INCREMENTAL_PATCH, predecessor_path=PREDECESSOR_PATH,
                    agent_export_sha256=digest(output / "agent.py"), changed_cells=changed,
                    patches=patches, builder_sha256=digest(Path(__file__)),
                    acceptance_environment=REQUIRED_ENV, coach_think=2000,
                    code_cells=inspection["code_cells"], emitted_module_sha256=modules,
                    detector_function_physical_lines={n.name: n.end_lineno-n.lineno+1 for n in ast.parse(det_text).body},
                    detector_file_physical_lines=len(det_text.splitlines()),
                    note="CPU/B release is decided by independent evidence; this manifest makes no PASS claim")
    (output / "manifest.json").write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, default=HERE.parent / "frozen-source/eyes-r4/candidate.ipynb")
    p.add_argument("--output", type=Path, default=HERE / "eyes-r4-fix")
    args = p.parse_args()
    result = build(args.baseline, args.output)
    print(json.dumps({k:result[k] for k in ("candidate_sha256","baseline_sha256","agent_export_sha256","changed_cells")}, indent=2))
