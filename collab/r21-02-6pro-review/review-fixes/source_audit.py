"""Read-only notebook compilation and review inventory; no cell is executed.

The identity-branch check is a tripwire, NOT a proof for arbitrary Python.
Production dependency closure and dynamic imports still require pinned bytes.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

IDENTITY_KEYS = {"game_id", "game_name", "game_url", "game_title", "title", "url", "slug"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def python_source(source: str) -> tuple[str, str | None]:
    if source.startswith("%%writefile "):
        first, body = source.split("\n", 1)
        target = first[len("%%writefile "):].strip()
        if not target or target.startswith("-"):
            raise ValueError("unsupported writefile magic")
        return body, target
    if any(line.lstrip().startswith(("%%", "%", "!")) for line in source.splitlines()):
        raise ValueError("unhandled IPython magic; do not silently strip")
    return source, None


def identity_branches(tree: ast.AST) -> list[dict]:
    """Find direct and name-propagated identity-to-control flow for manual review."""
    tainted: set[str] = set()

    def identity(node: ast.AST) -> bool:
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and n.id in tainted:
                return True
            if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and n.slice.value in IDENTITY_KEYS:
                return True
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get"
                    and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value in IDENTITY_KEYS):
                return True
        return False

    changed = True
    while changed:
        old = set(tainted)
        for n in ast.walk(tree):
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None and identity(n.value):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                for target in targets:
                    tainted.update(x.id for x in ast.walk(target) if isinstance(x, ast.Name))
        changed = old != tainted
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.If, ast.IfExp, ast.While)) and identity(n.test):
            out.append({"line": n.lineno, "expression": ast.unparse(n.test), "kind": "identity_control_flow"})
        if isinstance(n, ast.Subscript) and identity(n.slice):
            out.append({"line": n.lineno, "expression": ast.unparse(n), "kind": "identity_index"})
        if (isinstance(n, ast.Call)
                and ((isinstance(n.func, ast.Attribute) and n.func.attr in {"get", "__getitem__"})
                     or (isinstance(n.func, ast.Name) and n.func.id == "getattr"))
                and any(identity(arg) for arg in n.args)):
            out.append({"line": n.lineno, "expression": ast.unparse(n), "kind": "identity_lookup_call"})
    return out


def audit(path: Path) -> dict:
    body = path.read_bytes()
    nb = json.loads(body)
    rows, errors = [], []
    for index, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        row = {"cell": index, "sha256": sha(source.encode()), "lines": len(source.splitlines())}
        try:
            code, exported = python_source(source)
            tree = ast.parse(code, f"cell_{index:02}.py")
            compile(tree, f"cell_{index:02}.py", "exec")
            row.update(compiled=True, writefile_target=exported,
                       import_roots=sorted({(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
                                           | {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}),
                       identity_control_flow=identity_branches(tree),
                       dynamic_execution=[{"line": n.lineno, "call": ast.unparse(n.func)} for n in ast.walk(tree)
                                          if isinstance(n, ast.Call) and ((isinstance(n.func, ast.Name) and n.func.id in {"exec", "eval", "compile", "__import__"})
                                          or (isinstance(n.func, ast.Attribute) and n.func.attr in {"import_module", "run_path", "run_module"}))],
                       dynamic_executor_references=[{"line": n.lineno, "name": n.id} for n in ast.walk(tree)
                           if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in {"exec", "eval", "compile", "__import__"}])
        except Exception as e:
            row.update(compiled=False, error=f"{type(e).__name__}: {e}")
            errors.append(index)
        rows.append(row)
    return {"path": str(path), "sha256": sha(body), "code_cells": rows,
            "all_code_cells_compile": not errors,
            "execution_scope": "parse/compile only; no environment setup, model startup, asset access, or serving",
            "no_route_status": "manual source review plus tripwire; production dependency closure unverified"}


def check_identity(path: Path, manifest: dict) -> None:
    result = audit(path)
    if result["sha256"] != manifest["candidate_sha256"]:
        raise ValueError("candidate byte identity changed")
    got = [(r["cell"], r["sha256"]) for r in result["code_cells"]]
    expected = [(r["cell"], r["sha256"]) for r in manifest["code_cells"]]
    if got != expected:
        raise ValueError("cell source/order identity changed")
    if not result["all_code_cells_compile"]:
        raise ValueError("code cell compile failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("notebook", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = audit(args.notebook)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)
