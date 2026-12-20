import argparse
import ast
import base64
import hashlib
import inspect
import json
from pathlib import Path
import zlib


def _player_imports(tree):
    import ast

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module.partition(".")[0] == "player":
            yield node


def _sources(entry):
    entry = Path(entry)
    source = entry.read_bytes()
    if not any(_player_imports(ast.parse(source, str(entry)))):
        return source, False
    files = {"agent.py": source.decode()}
    for path in sorted((entry.parent / "player").glob("*.py")):
        files["player/" + path.name] = path.read_bytes().decode()
    if len(files) == 1:
        raise FileNotFoundError(entry.parent / "player")
    return json.dumps(files, ensure_ascii=False, separators=(",", ":")).encode(), True


def source_sha256(entry):
    return hashlib.sha256(_sources(entry)[0]).hexdigest()


def _load_player(payload):
    import ast
    import base64
    import importlib.util
    import json
    from pathlib import Path
    import sys
    import tempfile
    import zlib

    files = json.loads(zlib.decompress(base64.b85decode(payload)))
    tree = ast.parse(files.pop("agent.py").encode(), __file__)
    folder = tempfile.TemporaryDirectory(prefix="_gga_player_")
    root = Path(folder.name)
    for path, text in files.items():
        (root / Path(path).name).write_bytes(text.encode())
    init = root / "__init__.py"
    init.touch()
    spec = importlib.util.spec_from_file_location(root.name, init)
    package = importlib.util.module_from_spec(spec)
    package._source_dir = folder
    sys.modules[root.name] = package
    spec.loader.exec_module(package)
    for node in _player_imports(tree):
        node.module = root.name + node.module.removeprefix("player")
    exec(compile(tree, __file__, "exec"), globals())


def agent_snapshot(entry):
    raw, modular = _sources(entry)
    if modular:
        payload = base64.b85encode(zlib.compress(raw, 9))
        loader = inspect.getsource(_player_imports) + "\n" + inspect.getsource(_load_player)
        content = f"{loader}\n_load_player({payload!r})\n".encode()
    else:
        content = raw
    return content, hashlib.sha256(raw).hexdigest()


def export_agent(entry, output):
    entry, output = Path(entry).resolve(), Path(output).resolve()
    if output == entry or output.parent == entry.parent / "player":
        raise ValueError("Choose an output outside the agent sources")
    content, digest = agent_snapshot(entry)
    output.write_bytes(content)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", type=Path, default=Path(__file__).with_name("agent.py"))
    parser.add_argument("--sha256", action="store_true")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.sha256 == bool(args.output):
        parser.error("Specify an output file or --sha256")
    print(source_sha256(args.entry) if args.sha256 else export_agent(args.entry, args.output))
