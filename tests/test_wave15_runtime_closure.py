"""Guard: every src module reachable from submission/agent.py ships in the Kaggle bundle."""
from __future__ import annotations

import ast
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = "submission/agent.py"


def _load_bundle_builder():
    spec = importlib.util.spec_from_file_location(
        "build_submission_bundle_closure", ROOT / "scripts" / "build_submission_bundle.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _module_files() -> dict[str, Path]:
    files = {path.relative_to(ROOT).as_posix(): path for path in (ROOT / "src").rglob("*.py")}
    files[ENTRY] = ROOT / ENTRY
    return files


def _resolve(name: str, files: dict[str, Path]) -> str | None:
    for candidate in (name, f"src.{name}"):
        parts = candidate.split(".")
        for rel in ("/".join(parts) + ".py", "/".join(parts) + "/__init__.py"):
            if rel in files:
                return rel
    return None


def _imported_names(rel: str, path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    package = rel[:-3].split("/")[:-1]
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parent = package[: len(package) - (node.level - 1)]
                base = ".".join(parent + ([node.module] if node.module else []))
            names.append(base)
            names.extend(f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call):
            func = node.func
            func_name = getattr(func, "attr", None) or getattr(func, "id", None)
            if (func_name == "import_module" and node.args and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)):
                names.append(node.args[0].value)
    return names


def runtime_closure() -> set[str]:
    """Return repository modules statically reachable from the submission entry point."""
    files = _module_files()
    seen: set[str] = set()
    stack = [ENTRY]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        for name in _imported_names(current, files[current]):
            target = _resolve(name, files)
            if target is not None and target not in seen:
                stack.append(target)
    seen.discard(ENTRY)
    return seen


class SubmissionRuntimeClosureTest(unittest.TestCase):
    def test_every_reachable_src_module_is_bundled(self) -> None:
        builder = _load_bundle_builder()
        closure = runtime_closure()
        self.assertIn("src/chimera_agent.py", closure)
        self.assertIn("src/game_compiler/controller.py", closure)
        missing = sorted(closure - set(builder.RUNTIME_FILES))
        self.assertEqual(missing, [], f"Add these runtime modules to RUNTIME_FILES: {missing}")

    def test_every_bundled_runtime_file_exists(self) -> None:
        builder = _load_bundle_builder()
        absent = [name for name in builder.RUNTIME_FILES if not (ROOT / name).is_file()]
        self.assertEqual(absent, [])

    def test_offline_tooling_stays_out_of_the_bundle(self) -> None:
        builder = _load_bundle_builder()
        closure = runtime_closure()
        tooling = [name for name in builder.RUNTIME_FILES if name.startswith("src/game_forge/")]
        self.assertEqual(tooling, [])
        self.assertNotIn("src/game_forge/lockstep_adapter.py", closure)


if __name__ == "__main__":
    unittest.main()
