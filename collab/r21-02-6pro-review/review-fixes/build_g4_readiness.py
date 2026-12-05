"""Build a new, unreleased G4-readiness bundle from exact frozen R21 bytes.

No model/SDK import, game assets, network, Git operation, or source-bundle edits.
The two decision transforms deliberately leave the detector and model setup intact.
"""
from __future__ import annotations

import argparse
import ast
import copy
import difflib
import hashlib
import json
import re
import types
from pathlib import Path

from source_audit import audit

HERE = Path(__file__).resolve().parent
REVISION = "R21-08-G4-readiness"
PASSES = ("r21_g4_freshness", "r21_g4_decision_context")
DEFAULT_SOURCE_BUNDLE = HERE / "eyes-r4-fix"
DEFAULT_PARENT_COMMIT = "46dedd2648b42a45c06964d5a4a58da45771931f"
DEFAULT_NOTEBOOK_SHA256 = "06b37a8602f81280dc34e19ed476578d5827edf16321ddd3ed5c72e224de047d"
DEFAULT_MANIFEST_SHA256 = "c6a19d0f72e968f2d6ad3c20f2482e24f6189798b10a7207a93f898aef1e49b2"
MODULES = ("o1_perception", "o1_actions", "o1_pickers", "o1_agent")
DENIED = re.compile(r"wild_holdout_primary|replicated_holdout|forge_holdout_blindspot"
                    r"|(?:^|[^a-z0-9])s(?:24|25|26|27|28|29|30)(?:$|[^0-9])"
                    r"|family[:_/\\-]pulse", re.I)


def require(value, message):
    if not value:
        raise ValueError(message)


def safe(path):
    path = Path(path).resolve()
    text = path.as_posix().lower()
    require(not DENIED.search(text), "sealed source path")
    require("/generalist-gaming-agent/data/" not in text + "/", "repository data is forbidden")
    return path


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest(path):
    return digest_bytes(safe(path).read_bytes())


def source(nb, index):
    return "".join(nb["cells"][index]["source"])


def set_source(nb, index, value):
    nb["cells"][index]["source"] = value.splitlines(keepends=True)


def literal_assignment(code, name):
    nodes = [node for node in ast.parse(code).body if isinstance(node, ast.Assign)
             and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
             and node.targets[0].id == name]
    require(len(nodes) == 1, "expected one literal binding: " + name)
    return nodes[0], ast.literal_eval(nodes[0].value)


def replace_literal(code, name, value):
    node, _ = literal_assignment(code, name)
    lines = code.splitlines(keepends=True)
    lines[node.lineno - 1:node.end_lineno] = [name + " = " + repr(value) + "\n"]
    return "".join(lines)


def protected_geometry(code):
    """Pin original detector/helper bodies; new decision logic cannot alter them."""
    names = {"be_ui_candidates", "_be_grid_candidates", "_be_foreground_components",
             "_be_rgb_int16", "_be_normalize_box", "_be_rectangle_scan",
             "_evidence_pixels", "be_frame_hashes"}
    return {node.name: ast.get_source_segment(code, node) for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.FunctionDef) and node.name in names}


def build(source_bundle, output, source_notebook_sha256, parent_commit,
          source_manifest_sha256, stage="combined"):
    source_bundle, output = safe(source_bundle), safe(output)
    require(stage in ("freshness", "combined"), "unknown preregistered readiness stage")
    require(re.fullmatch(r"[0-9a-f]{64}", source_notebook_sha256), "full notebook SHA-256 required")
    require(re.fullmatch(r"[0-9a-f]{64}", source_manifest_sha256), "independent source manifest SHA-256 required")
    require(re.fullmatch(r"[0-9a-f]{40}", parent_commit), "full parent commit claim required")
    require(not output.is_relative_to(source_bundle) and not source_bundle.is_relative_to(output),
            "output overlaps frozen source")
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            "output must be a new or empty directory")
    paths = {"entry.ipynb": source_bundle / "entry.ipynb",
             "agent.py": source_bundle / "agent.py",
             "manifest.json": source_bundle / "manifest.json"}
    paths.update({"agent_modules/" + name + ".py": source_bundle / "agent_modules" / (name + ".py")
                  for name in MODULES})
    # Validate the complete filename closure before reading any input bytes.
    for path in paths.values():
        require(safe(path).is_relative_to(source_bundle), "source input symlink escapes frozen bundle")
    frozen = {name: path.read_bytes() for name, path in paths.items()}
    hashes = {name: digest_bytes(raw) for name, raw in frozen.items()}
    require(hashes["entry.ipynb"] == source_notebook_sha256, "frozen notebook identity mismatch")
    require(hashes["manifest.json"] == source_manifest_sha256, "frozen manifest identity mismatch")
    parent_manifest = json.loads(frozen["manifest.json"])
    require(parent_manifest["candidate_sha256"] == hashes["entry.ipynb"],
            "source manifest notebook mismatch")
    require(parent_manifest["agent_export_sha256"] == hashes["agent.py"],
            "source manifest export mismatch")
    module_hashes = parent_manifest["emitted_module_sha256"]
    require(set(module_hashes) == set(MODULES), "source must contain exactly four emitted modules")
    for name in MODULES:
        require(module_hashes[name] == hashes["agent_modules/" + name + ".py"],
                "source emitted module mismatch: " + name)

    original = json.loads(frozen["entry.ipynb"])
    require(len(original["cells"]) > 20, "frozen notebook is incomplete")
    _, proof = literal_assignment(source(original, 20), "generic_proof")
    _, declared_modules = literal_assignment(source(original, 20), "R21_EMITTED_MODULE_HASHES")
    require(declared_modules == module_hashes, "Cell20/module manifest mismatch")
    expected_prefix = [{"cell": i, "sha256": digest_bytes(source(original, i).encode())}
                       for i, cell in enumerate(original["cells"][:20]) if cell.get("cell_type") == "code"]
    require(proof["retained_code_sha256"] == expected_prefix, "source Cell20 retained-prefix mismatch")
    for index, name in zip((15, 16, 17, 18), MODULES):
        header, body = source(original, index).split("\n", 1)
        require(header.strip() == "%%writefile /kaggle/working/o1/" + name + ".py",
                "unexpected emitted module destination")
        require(body.encode() == frozen["agent_modules/" + name + ".py"],
                "notebook and emitted module bytes differ")
    original_blocks = "\n\n".join(source(original, index) for index in (10, 13, 19))
    original_agent = frozen["agent.py"].decode("utf-8")
    require(original_agent.endswith(original_blocks), "source export is not the notebook entry")
    preamble = original_agent[:-len(original_blocks)]

    nb = copy.deepcopy(original)
    patch_records = []
    for name in (PASSES[:1] if stage == "freshness" else PASSES):
        path = HERE / "patches" / (name + ".py")
        patch_raw = path.read_bytes()
        # Execute precisely the bytes being attested. A timestamp-valid .pyc
        # must never stand in for the just-hashed transform source.
        module = types.ModuleType(name)
        module.__file__ = str(path)
        exec(compile(patch_raw, str(path), "exec", dont_inherit=True), module.__dict__)
        nb = module.apply(nb)
        require(path.read_bytes() == patch_raw, "transform changed while building")
        patch_records.append({"path": "patches/" + path.name, "sha256": digest_bytes(patch_raw)})
    changed = [i for i, (before, after) in enumerate(zip(original["cells"], nb["cells"]))
               if before != after]
    require(len(nb["cells"]) == len(original["cells"]) and set(changed) <= {10, 13},
            "decision transforms changed an unapproved cell")
    require(protected_geometry(source(original, 13)) == protected_geometry(source(nb, 13)),
            "detector drift in a decision-only build")
    require({"be_ui_candidates", "_evidence_pixels", "be_frame_hashes"} <=
            set(protected_geometry(source(original, 13))), "frozen hot function missing")
    for i in changed:
        require({k:v for k,v in original["cells"][i].items() if k != "source"} ==
                {k:v for k,v in nb["cells"][i].items() if k != "source"},
                "non-source cell metadata changed")
        compile(source(nb, i), "cell_%02d.py" % i, "exec")

    proof = copy.deepcopy(proof)
    proof.update(review_revision=REVISION, candidate_origin="independent_R21_review_build", build_method="R21_G4_readiness_postbuild",
                 readiness_stage=stage,
                 retained_code_sha256=[
                     {"cell": i, "sha256": digest_bytes(source(nb, i).encode())}
                     for i, cell in enumerate(nb["cells"][:20]) if cell.get("cell_type") == "code"],
                 input_bundle_commit_claim=parent_commit,
                 input_notebook_sha256=source_notebook_sha256,
                 input_manifest_sha256=source_manifest_sha256,
                 readiness_transforms=patch_records,
                 cpu_release_status="BLOCK_NEW_BUILD_UNRELEASED",
                 production_dependency_closure_verified=False,
                 proof_scope="source/runtime identity only; no CPU release, Linux SDK, model closure, or score verdict")
    # Cell 20 is a byte-frozen B0 runtime guard. Its historical source declaration
    # remains B0 provenance; readiness identity is bound externally below.
    require(source(nb, 20) == source(original, 20), "frozen Cell20 drift")
    proof["frozen_cell20_sha256"] = digest_bytes(source(original, 20).encode())
    proof["cell20_declaration_scope"] = "unchanged B0 provenance; current prefix is attested by this external proof"
    compile(source(nb, 20), "cell_20.py", "exec")
    newline = "\r\n" if b"\r\n" in frozen["entry.ipynb"] else "\n"
    notebook_raw = ((json.dumps(nb, ensure_ascii=False, indent=1) + "\n").replace("\n", newline)).encode()
    exported = (preamble + "\n\n".join(source(nb, i) for i in (10, 13, 19))).encode()
    compile(exported, "agent.py", "exec")
    require(all(path.read_bytes() == frozen[name] for name, path in paths.items()),
            "source bundle changed while building")

    output.mkdir(parents=True, exist_ok=True)
    (output / "agent_modules").mkdir()
    (output / "cells").mkdir()
    (output / "entry.ipynb").write_bytes(notebook_raw)
    (output / "agent.py").write_bytes(exported)
    for name in MODULES:
        (output / "agent_modules" / (name + ".py")).write_bytes(frozen["agent_modules/" + name + ".py"])
    readable = []
    for i in (10, 13, 20):
        (output / "cells" / ("cell_%02d.py" % i)).write_bytes(source(nb, i).encode())
        readable.extend(difflib.unified_diff(source(original, i).splitlines(True),
                                             source(nb, i).splitlines(True),
                                             fromfile="a/cell_%02d.py" % i,
                                             tofile="b/cell_%02d.py" % i))
    (output / "source.patch").write_bytes("".join(readable).encode())
    inspection = audit(output / "entry.ipynb")
    require(inspection["all_code_cells_compile"], "a notebook code cell does not compile")
    manifest = dict(parent_manifest)
    manifest.update(review_revision=REVISION, candidate_origin="independent_R21_review_build", build_method="R21_G4_readiness_postbuild",
                    readiness_stage=stage,
                    candidate_sha256=digest_bytes(notebook_raw), agent_export_sha256=digest_bytes(exported),
                    builder_sha256=digest(Path(__file__)),
                    input_bundle_commit_claim=parent_commit, input_file_sha256=hashes,
                    independently_pinned_input_manifest_sha256=source_manifest_sha256,
                    readiness_transforms=patch_records, changed_cells=changed,
                    readiness_proof=proof,
                    frozen_cell20_sha256=digest_bytes(source(original, 20).encode()),
                    code_cells=inspection["code_cells"], emitted_module_sha256=module_hashes,
                    cpu_release_status="BLOCK_NEW_BUILD_UNRELEASED",
                    production_dependency_closure_verified=False,
                    note="Inherited fields describe the R21 parent; input_file_sha256 binds exact input bytes. "
                         "No claim that this new bundle is committed, pushed, released, or tested on G4.")
    manifest.pop("incremental_patch_sha256", None)
    manifest.pop("incremental_patch", None)
    (output / "manifest.json").write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, default=DEFAULT_SOURCE_BUNDLE)
    parser.add_argument("--source-notebook-sha256", default=DEFAULT_NOTEBOOK_SHA256)
    parser.add_argument("--source-manifest-sha256", default=DEFAULT_MANIFEST_SHA256)
    parser.add_argument("--parent-commit", default=DEFAULT_PARENT_COMMIT)
    parser.add_argument("--stage", choices=("freshness", "combined"), default="combined")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.source_bundle, args.output, args.source_notebook_sha256, args.parent_commit,
                   args.source_manifest_sha256, args.stage)
    print(json.dumps({key: result[key] for key in
                      ("review_revision", "readiness_stage", "candidate_sha256", "agent_export_sha256", "cpu_release_status")},
                     indent=2))

