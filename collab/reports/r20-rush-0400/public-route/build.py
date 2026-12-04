from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

BASE_COMMIT = "5a0fb534f4d7d7c7d46d731f76f70fccaa7a332d"
UPSTREAM_COMMIT = "be7b10e28b7a3ad4dc283537bacaf25913b40908"
BASE_HASH = "7e021ad14989fd289f04fe711fe56a7243ed143cdbee74aa9adcf330351fea99"
UPSTREAM_HASH = "d5b8b899f708291b454aff66dc01412e775e9a6badbd7e085e44a0b909c327fc"
ROUTES = ("asteroid_capitalist", "blarglike", "cavebots", "off_line")

def sha(body):
    return hashlib.sha256(body).hexdigest()

def source(cell):
    return "".join(cell["source"])

def code(cell, text):
    result = copy.deepcopy(cell)
    result.update(source=text.splitlines(keepends=True), execution_count=None, outputs=[])
    return result

def build(baseline_path, upstream_path, output):
    baseline_raw = baseline_path.read_bytes()
    upstream_raw = upstream_path.read_bytes()
    assert sha(baseline_raw) == BASE_HASH and sha(upstream_raw) == UPSTREAM_HASH
    baseline = json.loads(baseline_raw)
    upstream = json.loads(upstream_raw)
    nb = copy.deepcopy(baseline)
    assert len(baseline["cells"]) == 21 and len(upstream["cells"]) == 34
    assert "FULL_COMMIT = True" in source(baseline["cells"][6])
    assert "MODEL_AGENT = QwenAgent" in source(baseline["cells"][19])
    route_cells = copy.deepcopy(upstream["cells"][20:-1])
    route_files = {}
    for cell in route_cells:
        if cell["cell_type"] != "code":
            continue
        cell.update(execution_count=None, outputs=[])
        text = source(cell)
        if text.startswith("%%writefile "):
            declaration, text = text.split("\n", 1)
            filename = declaration.removeprefix("%%writefile ")
            route_files[filename] = sha(text.encode("utf-8"))
        ast.parse(text)
    assert {Path(name).stem for name in route_files} >= set(ROUTES)

    baseline_tail = source(baseline["cells"][-1])
    proof = dict(scope="Kaggle public-route candidate, restart-only generic fallback",
                 baseline_commit=BASE_COMMIT, baseline_sha256=BASE_HASH,
                 upstream_commit=UPSTREAM_COMMIT, upstream_sha256=UPSTREAM_HASH,
                 sample_dispatch=True, route_ids=ROUTES, route_files=route_files)
    tail = baseline_tail.split("\n", 1)[1]
    off_assertions = """    assert not Path('/kaggle/working/solvers').exists()
    assert not Path('/kaggle/working/scripted_agent.py').exists()
"""
    route_assertions = """    from hashlib import sha256 as route_sha256
    from solvers.dispatch import SOLVERS as live_solvers
    assert tuple(live_solvers) == route_proof['route_ids']
    for filename, digest in route_proof['route_files'].items():
        assert route_sha256(Path(filename).read_bytes()).hexdigest() == digest, filename
    assert Agent.__bases__ == (Dispatch,)
"""
    assert tail.count(off_assertions) == 1
    tail = tail.replace(off_assertions, route_assertions)
    tail = tail.replace("generic_proof", "route_proof").replace(
        "/kaggle/working/generic-offline-gate.json", "/kaggle/working/public-route-offline-gate.json")
    tail = f"route_proof = {proof!r}\n" + tail
    ast.parse(tail)
    assert tail.count("GGAInferenceServer().run()") == 1
    nb["cells"] = nb["cells"][:-1] + route_cells + [code(baseline["cells"][-1], tail)]
    assert all(c == n for c,n in zip(baseline["cells"][:20], nb["cells"][:20]))
    assert all(source(c) == source(n) for c,n in zip(upstream["cells"][20:-1], nb["cells"][20:-1]))

    output.mkdir(parents=True, exist_ok=True)
    nb_path = output / "entry.ipynb"
    nb_path.write_text(json.dumps(nb), encoding="utf-8")
    metadata = json.loads(baseline_path.with_name("kernel-metadata.json").read_bytes())
    assert metadata["is_private"] and not metadata["enable_internet"] and metadata["enable_gpu"]
    assert metadata["competition_sources"] == ["generalist-gaming-agent"]
    metadata.update(id=metadata["id"].split("/")[0]+"/gga-r20-rush-restart-public-route",
                    title="GGA R20 Rush Restart Public Route")
    (output/"kernel-metadata.json").write_text(json.dumps(metadata, indent=2)+"\n",encoding="utf-8")
    proof.update(notebook_sha256=sha(nb_path.read_bytes()), accelerator=metadata["machine_shape"],
                 offline=True, entrypoint="GGAInferenceServer().run()")
    (output/"manifest.json").write_text(json.dumps(proof, indent=2)+"\n",encoding="utf-8")
    print(json.dumps(proof, indent=2))

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("upstream", type=Path)
    cli.add_argument("output", type=Path)
    args=cli.parse_args()
    build(args.baseline,args.upstream,args.output)
