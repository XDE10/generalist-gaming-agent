"""Audit the offline Kaggle submission inputs without importing runtime modules."""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import py_compile
import re
import subprocess
import tarfile
import tempfile
import tokenize
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from html import unescape
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
WILD_CATALOG = "local_game_pool/open_js13k_54/data/extra_games/games_extra.json"
# These local benchmark entry points select named fixtures outside the submission runtime.
LOCAL_EVALUATORS = {"src/local_observe.py", "src/game_forge/runner.py"}
HTML_TITLE = re.compile(r"<title\s*>([^<]+)</title\s*>", re.IGNORECASE)
HTTP_URL = re.compile(r"https?://[^\s/'\"?#<>()]+", re.IGNORECASE)
THIRD_PARTY_HTTP = {"requests", "httpx", "aiohttp", "urllib3"}
HTTP_MODULES = THIRD_PARTY_HTTP | {"urllib", "http"}
HTTP_METHODS = {
    "delete", "get", "head", "options", "patch", "post", "put", "request",
    "Session", "session", "Client", "AsyncClient", "ClientSession", "PoolManager",
}
DOCSTRING_OWNERS = {ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef}
IDENTIFIER_FIELDS = {
    ast.Name: "id", ast.Attribute: "attr", ast.arg: "arg", ast.ClassDef: "name",
    ast.FunctionDef: "name", ast.AsyncFunctionDef: "name",
}


@dataclass(frozen=True)
class Gate:
    name: str
    summary: str
    issues: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.issues


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _fixture_root(root: Path, *required: str) -> Path:
    """Read untracked evaluation fixtures from the owning checkout when needed."""
    if all((root / name).is_file() for name in required) or not (root / ".git").is_file():
        return root
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=root, capture_output=True, text=True, encoding="utf-8", check=True, timeout=1.5,
        )
    except (OSError, subprocess.SubprocessError):
        return root
    common = Path(result.stdout.strip())
    return common.parent if common.is_absolute() and common.name == ".git" else root


def _game_terms(root: Path) -> set[str]:
    """Collect IDs and display titles from the public, Forge and js13k catalogs."""
    games_dir = root / "games"
    if not games_dir.is_dir():
        raise FileNotFoundError("missing games/ directory")
    evaluation = _fixture_root(root, "data/games.json", WILD_CATALOG)
    catalogs = [
        root / name if (root / name).is_file() else evaluation / name
        for name in ("data/games.json", WILD_CATALOG)
    ] + sorted(games_dir.glob("*.json"))
    terms = set()
    for catalog in catalogs:
        payload = _read_json(catalog)
        rows = payload.get("games") if isinstance(payload, dict) else None
        if isinstance(rows, dict):
            terms.update(rows)
            rows = rows.values()
        elif not isinstance(rows, list):
            raise ValueError(f"{catalog} has no games catalog")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"{catalog} has an invalid game entry")
            terms.update(row[key] for key in ("game_id", "id", "title") if isinstance(row.get(key), str))
    for entry in sorted(games_dir.rglob("index.html")):
        terms.add(entry.parent.name)
        if title := HTML_TITLE.search(entry.read_text(encoding="utf-8", errors="replace")):
            terms.add(unescape(title[1]))
    return {term.strip().casefold() for term in terms if term.strip()}


def _embedded_terms(terms: set[str]) -> re.Pattern[str]:
    # Single words can be ordinary gameplay vocabulary, so require a whole value for them.
    embedded = sorted((term for term in terms if not term.isalnum()), key=lambda term: (-len(term), term))
    if not embedded:
        return re.compile(r"(?!)")
    return re.compile(r"(?<![^\W_])(?:" + "|".join(map(re.escape, embedded)) + r")(?![^\W_])")


def _literal(node: ast.AST) -> str | bytes | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal(node.left), _literal(node.right)
        if left is not None and type(left) is type(right):
            return left + right
    return None


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        if parent:
            return f"{parent}.{node.attr}"
    return ""


def _import_bindings(nodes: list[ast.Import | ast.ImportFrom]) -> dict[str, str]:
    imports = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for item in node.names:
                name = item.name.split(".")[0]
                imports[item.asname or name] = item.name if item.asname else name
        elif node.module and not node.level:
            for item in node.names:
                imports[item.asname or item.name] = f"{node.module}.{item.name}"
    return imports


def _qualified_name(node: ast.AST, imports: dict[str, str]) -> str:
    head, dot, tail = _dotted_name(node).partition(".")
    return imports[head] + dot + tail if head in imports else ""


def _static_truth(node: ast.AST, imports: dict[str, str]) -> bool | None:
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        truth = _static_truth(node.operand, imports)
        return None if truth is None else not truth
    if _qualified_name(node, imports) == "typing.TYPE_CHECKING":
        return False
    return None


def _reachable_nodes(tree: ast.AST, imports: dict[str, str]):
    pending = [tree]
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, (ast.If, ast.IfExp)):
            truth = _static_truth(node.test, imports)
            if truth is not None:
                branch = node.body if truth else node.orelse
                pending.extend(branch if isinstance(branch, list) else [branch])
                pending.append(node.test)
                continue
        pending.extend(ast.iter_child_nodes(node))


def _http_client_call(name: str) -> bool:
    module, _, function = name.rpartition(".")
    if module == "urllib.request":
        return function in {"urlopen", "urlretrieve", "URLopener", "FancyURLopener", "build_opener"}
    if module == "http.client":
        return function in {"HTTPConnection", "HTTPSConnection"}
    if module.split(".")[0] in THIRD_PARTY_HTTP:
        return function in HTTP_METHODS
    return False


def _is_loopback(url: str) -> bool:
    try:
        return urlsplit(url).hostname in {"127.0.0.1", "localhost", "::1"}
    except ValueError:
        return False


def _guarded_loopback_transport(path: str, client: str, call: ast.Call) -> bool:
    if path != "src/game_compiler/vllm_backend.py" or client != "http.client.HTTPConnection":
        return False
    # Permit only a direct call whose complete peer tuple comes from the loopback validator.
    match call.args:
        case [ast.Starred(value=ast.Call(
            func=ast.Name(id="_loopback_address"),
            args=[ast.Attribute(value=ast.Name(id="self"), attr="_endpoint")], keywords=[],
        ))]:
            return all(keyword.arg == "timeout" for keyword in call.keywords)
        case _:
            return False


def _scan_runtime(root: Path, bundled: tuple[str, ...]) -> tuple[Gate, Gate]:
    game_issues: list[str] = []
    network_issues: list[str] = []
    try:
        terms = _game_terms(root)
    except (OSError, ValueError) as exc:
        game_issues.append(f"Cannot load game catalogs: {exc}")
        terms = set()
    embed = _embedded_terms(terms)
    excluded = LOCAL_EVALUATORS.difference(bundled)
    paths = sorted(path for folder in ("src", "submission") for path in (root / folder).rglob("*.py"))
    for folder in ("src", "submission"):
        if not any(path.relative_to(root).parts[0] == folder for path in paths):
            game_issues.append(f"No Python sources under {folder}/")
            network_issues.append(f"No Python sources under {folder}/")

    for path in paths:
        name = path.relative_to(root).as_posix()
        try:
            with tokenize.open(path) as source_file:
                source = source_file.read()
            tree = ast.parse(source, filename=name)
        except (OSError, SyntaxError, ValueError) as exc:
            detail = f"{name}: {exc}"
            game_issues.append(detail)
            network_issues.append(detail)
            continue

        scan_games = name not in excluded
        docstrings = set()
        import_nodes = []
        game_hits: set[tuple[int, str]] = set()
        network_hits: set[tuple[int, str]] = set()
        for node in ast.walk(tree):
            kind = type(node)
            if kind is ast.Import or kind is ast.ImportFrom:
                import_nodes.append(node)
            if kind in DOCSTRING_OWNERS and ast.get_docstring(node, clean=False) is not None:
                docstrings.add(node.body[0].value)
            if kind is not ast.Constant and kind is not ast.BinOp:
                if scan_games and (field := IDENTIFIER_FIELDS.get(kind)) and "_" in (identifier := getattr(node, field)):
                    game_hits.update((node.lineno, match[0]) for match in embed.finditer(identifier.casefold()))
                continue
            if node in docstrings or (value := _literal(node)) is None:
                continue
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            if scan_games:
                folded = value.strip().casefold()
                matches = {folded} if folded in terms else {match[0] for match in embed.finditer(folded)}
                game_hits.update((node.lineno, term) for term in matches)
            for match in HTTP_URL.finditer(value):
                if not _is_loopback(match[0]):
                    network_hits.add((node.lineno, f"external HTTP URL with authority {match[0]!r}"))

        imports = _import_bindings(import_nodes)
        if any(module.split(".", 1)[0] in HTTP_MODULES for module in imports.values()):
            for node in _reachable_nodes(tree, imports):
                if (
                    isinstance(node, ast.Call) and _http_client_call(client := _qualified_name(node.func, imports))
                    and not _guarded_loopback_transport(name, client, node)
                ):
                    network_hits.add((node.lineno, f"HTTP client call {client}"))
        game_issues.extend(f"{name}:{line}: catalog game {term!r}" for line, term in sorted(game_hits))
        network_issues.extend(f"{name}:{line}: {detail}" for line, detail in sorted(network_hits))

    game_count = sum(path.relative_to(root).as_posix() not in excluded for path in paths)
    return (
        Gate("Game hardcoding", f"{game_count} Python files, {len(terms)} catalog IDs and titles", tuple(game_issues)),
        Gate("Offline runtime", f"{len(paths)} Python files scanned", tuple(network_issues)),
    )


def _check_data(root: Path) -> Gate:
    name = "Tracked data integrity"
    if not (root / ".git").exists():
        return Gate(name, "Git check skipped (.git absent)")
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain=v1", "-z", "--untracked-files=no",
             "--ignore-submodules=none", "--", "data/"],
            cwd=root, capture_output=True, check=True, timeout=1.5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return Gate(name, "Git check failed", (str(exc),))
    changes = result.stdout.decode("utf-8", errors="replace").split("\0")
    issues = tuple(change for change in changes if change)
    return Gate(name, "No tracked data/ changes" if not issues else "Tracked data/ changes found", issues)


def _check_archive(root: Path) -> None:
    name = "runs/cpg_eval_48.tar.gz"
    path = _fixture_root(root, name) / name
    with gzip.open(path, "rb") as stream, tarfile.open(fileobj=stream, mode="r:") as archive:
        files = {}
        seen = set()
        for member in archive.getmembers():
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or "\\" in member.name or name in seen:
                raise ValueError(f"unsafe or duplicate archive member {member.name!r}")
            if member.isfile():
                files[name] = member
            elif not member.isdir():
                raise ValueError(f"unsupported archive member {member.name!r}")
            seen.add(name)

        manifest = PurePosixPath("cpg_eval_48/cpg_eval_48.jsonl")
        if manifest not in files:
            raise ValueError(f"missing manifest {manifest}")
        with archive.extractfile(files[manifest]) as manifest_stream:
            rows = [json.loads(line) for line in manifest_stream if line.strip()]
        if len(rows) != 48:
            raise ValueError(f"expected 48 manifest samples, found {len(rows)}")
        sample_ids = set()
        images = set()
        for row in rows:
            sample = row.get("sample_id") if isinstance(row, dict) else None
            if not isinstance(sample, str) or not sample.strip() or sample in sample_ids:
                raise ValueError(f"invalid or duplicate sample ID {sample!r}")
            sample_ids.add(sample)
            for field, folder in (("raw_image", "raw"), ("som_image", "som")):
                value = row.get(field)
                if not isinstance(value, str):
                    raise ValueError(f"{sample} has no {field}")
                member = manifest.parent / value
                if (member.parent != manifest.parent / folder or member in images
                        or member not in files or files[member].size == 0):
                    raise ValueError(f"{sample} has an invalid or missing {field}: {value!r}")
                images.add(member)
        if files.keys() != images | {manifest}:
            raise ValueError("archive contains files outside the sample manifest")
        # Read to EOF so gzip validates the complete stream, including the CRC and size trailer.
        stream.seek(0)
        while stream.read(64 * 1024):
            pass


def _check_notebook(root: Path) -> int:
    name = "notebooks/ggc_blackwell_bench.ipynb"
    notebook = _read_json(root / name)
    if not isinstance(notebook, dict) or notebook.get("nbformat") != 4 or not isinstance(notebook.get("cells"), list):
        raise ValueError("expected a notebook v4 JSON object with a cells list")
    code_count = 0
    for index, cell in enumerate(notebook["cells"], 1):
        if not isinstance(cell, dict) or cell.get("cell_type") not in ("code", "markdown", "raw"):
            raise ValueError(f"invalid cell {index}")
        if cell["cell_type"] == "code":
            source = cell.get("source")
            if isinstance(source, list) and all(isinstance(line, str) for line in source):
                source = "".join(source)
            if not isinstance(source, str):
                raise ValueError(f"invalid code source in cell {index}")
            compile(source, f"{name}: cell {index}", "exec", dont_inherit=True)
            code_count += 1
    if not code_count:
        raise ValueError("notebook has no Python code cells")
    return code_count


def _check_blackwell(root: Path) -> Gate:
    issues = []
    try:
        _check_archive(root)
    except (OSError, EOFError, ValueError, tarfile.TarError, zlib.error) as exc:
        issues.append(f"runs/cpg_eval_48.tar.gz: {exc}")
    try:
        code_count = _check_notebook(root)
    except (OSError, SyntaxError, ValueError) as exc:
        issues.append(f"notebooks/ggc_blackwell_bench.ipynb: {exc}")
    summary = "Archive or notebook check failed" if issues else f"48 paired samples; {code_count} Python cells compiled"
    return Gate("Blackwell artifacts", summary, tuple(issues))


def _runtime_files(root: Path) -> tuple[str, ...]:
    path = "scripts/build_submission_bundle.py"
    tree = ast.parse((root / path).read_bytes(), filename=path)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "RUNTIME_FILES"
                                                for target in node.targets):
            names = ast.literal_eval(node.value)
            if isinstance(names, (tuple, list)) and names and all(isinstance(name, str) for name in names):
                return tuple(names)
            break
    raise ValueError(f"{path}: expected a nonempty literal RUNTIME_FILES sequence")


def _check_bundle(root: Path, bundled: tuple[str, ...]) -> Gate:
    issues = []
    paths = ("submission/agent.py", *bundled)
    scratch_root = Path("D:/Codex/Artifacts") if os.name == "nt" else None
    with tempfile.TemporaryDirectory(prefix="blackwell-preflight-", dir=scratch_root) as scratch:
        for index, name in enumerate(paths):
            try:
                path = (root / name).resolve()
                if not path.is_relative_to(root) or path.suffix != ".py":
                    raise ValueError("expected a Python path inside the repository")
                py_compile.compile(str(path), cfile=str(Path(scratch) / f"{index}.pyc"), dfile=name, doraise=True)
            except (OSError, ValueError, py_compile.PyCompileError) as exc:
                issues.append(f"{name}: {exc}")
    summary = "Runtime compilation failed" if issues else f"{len(paths)} Python files compiled"
    return Gate("Submission runtime", summary, tuple(issues))


def run_preflight(root: Path = ROOT) -> tuple[Gate, ...]:
    root = root.resolve()
    with ThreadPoolExecutor(max_workers=4) as workers:
        data = workers.submit(_check_data, root)
        blackwell = workers.submit(_check_blackwell, root)
        try:
            bundled = _runtime_files(root)
        except (OSError, SyntaxError, ValueError) as exc:
            scan = workers.submit(_scan_runtime, root, ())
            bundle_gate = Gate("Submission runtime", "Cannot load RUNTIME_FILES", (str(exc),))
        else:
            scan = workers.submit(_scan_runtime, root, bundled)
            bundle = workers.submit(_check_bundle, root, bundled)
            try:
                bundle_gate = bundle.result()
            except OSError as exc:
                bundle_gate = Gate("Submission runtime", "Cannot compile runtime files", (str(exc),))
        return (*scan.result(), data.result(), blackwell.result(), bundle_gate)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path, metavar="PATH", help="write the five gate results as JSON")
    args = parser.parse_args(argv)
    gates = run_preflight()
    print(f"{'Gate':<23}  Status  Result")
    for gate in gates:
        status = "PASS" if gate.passed else "FAIL"
        print(f"{gate.name:<23}  {status:<6}  {gate.summary}")
        for issue in gate.issues:
            print(f"  {issue}")
    passed = all(gate.passed for gate in gates)
    if args.json_out is not None:
        result = {"passed": passed, "checks": [dict(asdict(gate), passed=gate.passed) for gate in gates]}
        try:
            args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            parser.exit(1, f"Unable to write JSON report: {exc}\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
