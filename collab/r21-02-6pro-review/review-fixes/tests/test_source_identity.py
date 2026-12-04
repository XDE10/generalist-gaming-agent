"""Whole-notebook byte/cell identity and real Agent.step route negative control."""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source_audit import audit, check_identity, identity_branches
from runtime_loader import load_notebook, new_agent, observation, TOOLS, cleanup


def run(path: Path, manifest: dict | None = None) -> dict:
    result = audit(path)
    checks = [{"name":"notebook_magic_equivalent_compile", "passed":result["all_code_cells_compile"],
               "code_cell_count":len(result["code_cells"])}]
    manifest = manifest or {"candidate_sha256":result["sha256"], "code_cells":result["code_cells"]}
    check_identity(path, manifest)
    checks.append({"name":"byte_and_cell_identity", "passed":True})
    nb = json.loads(path.read_bytes())
    def action_for(notebook, ident):
        ns = load_notebook(notebook)
        try:
            agent, info = new_agent(ns, command="tap ArrowRight")
            info = dict(info, game_id=ident, title=ident, genre="synthetic")
            with contextlib.redirect_stdout(io.StringIO()):
                action = agent.step(observation(400, info), TOOLS)
            return {"tool":action.tool, "arguments":action.arguments}
        finally:
            cleanup(ns)
    first = action_for(path, "synthetic_router_case")
    second = action_for(path, "different_identity")
    checks.append({"name":"real_entry_fixed_controller_identity_invariance", "passed":first == second,
                   "first":first, "second":second,
                   "scope":"two synthetic identities, same pixels/controls/controller; not proof for arbitrary model outputs"})
    with tempfile.TemporaryDirectory(prefix="r21-route-control-") as tmp:
        mutated = copy.deepcopy(nb)
        source = "".join(mutated["cells"][19]["source"])
        anchor = "    def step(self, obs, tools):\n"
        assert source.count(anchor) == 1
        source = source.replace(anchor, anchor + "        if obs.info.get('game_id') == 'synthetic_router_case':\n            return Action('press_key', {'key':'Space'})\n", 1)
        mutated["cells"][19]["source"] = source.splitlines(keepends=True)
        bad = Path(tmp)/"routed.ipynb"
        bad.write_text(json.dumps(mutated))
        changed = action_for(bad, "synthetic_router_case") != action_for(bad, "different_identity")
        findings = [x for row in audit(bad)["code_cells"] for x in row.get("identity_control_flow", [])]
        try:
            check_identity(bad, manifest)
            rejected = False
        except ValueError:
            rejected = True
        checks.append({"name":"real_Agent_step_identity_router_mutation", "passed":changed and bool(findings) and rejected,
                       "action_changed":changed, "tripwire_findings":findings, "frozen_identity_rejected":rejected})
        reordered = copy.deepcopy(nb)
        reordered["cells"][13], reordered["cells"][19] = reordered["cells"][19], reordered["cells"][13]
        bad.write_text(json.dumps(reordered))
        try:
            check_identity(bad, manifest)
            rejected = False
        except ValueError:
            rejected = True
        checks.append({"name":"cell_reordering_rejected", "passed":rejected})
    import ast
    router = "def choose(info):\n    routes={'synthetic_router_case':'tap Space'}\n    return routes.get(info.get('game_id'), 'hold ArrowLeft')\n"
    ns = {}
    exec(compile(router,"lookup-control","exec"),ns)
    changed = ns['choose']({'game_id':'synthetic_router_case'}) != ns['choose']({'game_id':'different_identity'})
    findings = identity_branches(ast.parse(router))
    checks.append({"name":"identity_dictionary_lookup_negative_control", "passed":changed and bool(findings), "findings":findings})
    return {"candidate_sha256":result['sha256'], "passed":sum(c['passed'] for c in checks),
            "total":len(checks), "checks":checks,
            "scope":"source/byte identity and hermetic real Agent.step with external SDK Action stub; no assets/model/browser"}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('notebook', type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--output',type=Path)
    a = p.parse_args()
    result = run(a.notebook, json.loads(a.manifest.read_text()) if a.manifest else None)
    text = json.dumps(result,indent=2,ensure_ascii=False)+'\n'
    if a.output: a.output.write_text(text)
    print(text)
    raise SystemExit(result['passed'] != result['total'])
