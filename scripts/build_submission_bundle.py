"""Build a deterministic, offline Kaggle submission bundle and verify its official loader."""
from __future__ import annotations

import argparse
import errno
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_NAME = "submission_manifest.json"
BUNDLE_FORMAT = "ggc_submission_bundle_v1"
RUNTIME_FILES = (
    "src/action_ledger.py",
    "src/chimera_agent.py",
    "src/dynamics_identifier.py",
    "src/game_compiler/__init__.py",
    "src/game_compiler/attribution.py",
    "src/game_compiler/behaviors_v3.py",
    "src/game_compiler/capability_registry.py",
    "src/game_compiler/competition_orchestrator.py",
    "src/game_compiler/compiler.py",
    "src/game_compiler/coach_context.py",
    "src/game_compiler/control_metrics.py",
    "src/game_compiler/consultation_budget.py",
    "src/game_compiler/gemma_profile.py",
    "src/game_compiler/contracts.py",
    "src/game_compiler/controller.py",
    "src/game_compiler/cpg_v3_adapter.py",
    "src/game_compiler/cpg_v3_graph.py",
    "src/game_compiler/cpg_v3_prompt.py",
    "src/game_compiler/dsl.py",
    "src/game_compiler/evidence.py",
    "src/game_compiler/evidence_extractor.py",
    "src/game_compiler/event_evidence.py",
    "src/game_compiler/facts.py",
    "src/game_compiler/flow_tracker.py",
    "src/game_compiler/frame_view.py",
    "src/game_compiler/gesture_prober.py",
    "src/game_compiler/grid_puzzle_solver.py",
    "src/game_compiler/hero_discovery.py",
    "src/game_compiler/identify.py",
    "src/game_compiler/learned_evidence.py",
    "src/game_compiler/macro.py",
    "src/game_compiler/memory.py",
    "src/game_compiler/meta_scheduler.py",
    "src/game_compiler/option_executor.py",
    "src/game_compiler/policy_engine.py",
    "src/game_compiler/program_ir.py",
    "src/game_compiler/program_runtime.py",
    "src/game_compiler/progress.py",
    "src/game_compiler/qwen_profile.py",
    "src/game_compiler/queue_context.py",
    "src/game_compiler/router.py",
    "src/game_compiler/runtime_guard.py",
    "src/game_compiler/safety_shield.py",
    "src/game_compiler/skill_cards.py",
    "src/game_compiler/skills.py",
    "src/game_compiler/som.py",
    "src/game_compiler/streaming_audit.py",
    "src/game_compiler/tracking.py",
    "src/game_compiler/topo_planner.py",
    "src/game_compiler/ui_state.py",
    "src/game_compiler/visual_reward.py",
    "src/game_compiler/vllm_backend.py",
    "src/game_compiler/vlm_server.py",
    "src/game_lifecycle.py",
    "src/neural_virtual_mod.py",
    "src/ocr_helper.py",
    "src/telemetry_json.py",
    "src/ui_bootstrap.py",
)


def _artifact_root() -> Path:
    root = Path("D:/Codex/Artifacts/ggc-submission-bundle") if os.name == "nt" else Path(tempfile.gettempdir()) / "ggc-submission-bundle"
    if os.name != "nt" and root.resolve().is_relative_to(ROOT):
        root = Path("/tmp/ggc-submission-bundle")
    if root.resolve().is_relative_to(ROOT):
        raise RuntimeError("Submission verification staging must resolve outside the repository")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_payload() -> dict[str, bytes]:
    paths = {"agent.py": "submission/agent.py", **{name: name for name in RUNTIME_FILES}}
    # Normalize source checkout line endings for the same bundle on Windows and Linux.
    return {name: (ROOT / paths[name]).read_bytes().replace(b"\r\n", b"\n") for name in sorted(paths)}


def _file_records(payload: dict[str, bytes]) -> dict[str, dict[str, int | str]]:
    return {name: {"sha256": _sha256(data), "size_bytes": len(data)} for name, data in sorted(payload.items())}


def _bundle_source_identity(payload: dict[str, bytes]) -> tuple[str | None, bool | None]:
    """Name HEAD only if every packaged byte agrees with that committed tree."""
    paths = {name: "submission/agent.py" if name == "agent.py" else name for name in payload}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True, timeout=2).stdout.strip()
        tree = subprocess.run(["git", "ls-tree", "-r", commit, "--", *paths.values()], cwd=ROOT,
                              capture_output=True, text=True, check=True, timeout=2).stdout
        blobs = {line.split("\t", 1)[1]: line.split("\t", 1)[0].split()[2]
                 for line in tree.splitlines() if "\t" in line}
        clean = all(blobs.get(paths[name]) == hashlib.sha1(
            f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
                    for name, data in payload.items())
        return (commit, False) if clean else (None, True)
    except (OSError, subprocess.SubprocessError, IndexError):
        return None, None


def _bundle_manifest(payload: dict[str, bytes]) -> dict[str, Any]:
    files = _file_records(payload)
    source_commit, source_dirty = _bundle_source_identity(payload)
    return {
        "source_commit": source_commit,
        "source_dirty": source_dirty,
        "format": BUNDLE_FORMAT,
        "bundle_sha256": _sha256(_json_bytes(files)),
        "file_count": len(files),
        "total_size_bytes": sum(len(data) for data in payload.values()),
        "files": files,
        "verification": {"status": "not_run"},
    }


def _validate_bundle(bundle: Path) -> dict[str, Any]:
    if not bundle.is_dir():
        raise FileNotFoundError(f"Submission bundle directory does not exist: {bundle}")
    actual = {}
    allowed = {"agent.py", *RUNTIME_FILES}
    allowed_dirs = {parent.as_posix() for name in allowed for parent in Path(name).parents} - {"."}
    for path in bundle.rglob("*"):
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise ValueError(f"Symlinks are not permitted in a submission bundle: {path.name}")
        name = path.relative_to(bundle).as_posix()
        if path.is_dir() and name not in allowed_dirs:
            raise ValueError(f"Unexpected bundle directory: {name}")
        if path.is_file() and name != MANIFEST_NAME:
            actual[name] = path
    if set(actual) != allowed:
        raise ValueError(f"Unexpected bundle contents. Missing={sorted(allowed - set(actual))}, extra={sorted(set(actual) - allowed)}")
    payload = {name: path.read_bytes() for name, path in actual.items()}
    expected = _bundle_manifest(payload)
    recorded = json.loads((bundle / MANIFEST_NAME).read_bytes())
    if not isinstance(recorded, dict) or not isinstance(recorded.get("verification"), dict):
        raise ValueError("Bundle manifest is missing verification metadata")
    if any(recorded.get(key) != value for key, value in expected.items()
           if key not in {"verification", "source_commit", "source_dirty"}):
        raise ValueError("Bundle files disagree with the manifest fingerprint")
    source = recorded.get("source_commit")
    if source is not None and (not isinstance(source, str) or len(source) not in {40, 64}
                               or any(c not in "0123456789abcdef" for c in source)):
        raise ValueError("Invalid bundle source commit")
    if recorded.get("source_dirty") is True and source is not None:
        raise ValueError("Dirty source cannot claim a committed bundle identity")
    return recorded


def verify_model_mount(model_dir: Path, *, model_family: str = "auto") -> dict[str, Any]:
    """Check the local offline checkpoint layout without importing or loading the model."""
    model_dir = Path(model_dir)
    if model_dir.anchor.startswith(("\\", "//")) or not model_dir.is_absolute() or not model_dir.is_dir():
        raise ValueError("The VLM mount must point to an existing absolute local directory")
    model_dir = model_dir.resolve()
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("The VLM mount requires a readable config.json") from exc
    if not isinstance(config, dict):
        raise ValueError("The VLM model configuration must be a JSON object")
    model_type = config.get("model_type")
    supported = ("qwen3_5", "qwen3_vl", "gemma4")
    if not isinstance(model_type, str) or model_family not in ("auto", *supported):
        raise ValueError("The VLM model family could not be validated")
    normalized = model_type.lower().replace("-", "_").replace(".", "_")
    family = next((name for name in supported if normalized == name or normalized.startswith(name + "_")), None)
    if family is None or model_family not in ("auto", family):
        raise ValueError(f"Unsupported or mismatched VLM model family: {model_type!r}")

    weights = []
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = model_dir / name
        if not index_path.is_file():
            continue
        index = json.loads(index_path.read_text(encoding="utf-8"))
        mapping = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(mapping, dict) or not mapping or any(not isinstance(v, str) or not v for v in mapping.values()):
            raise ValueError(f"Invalid VLM weight map in {name}")
        weights = [Path(v) for v in sorted(set(mapping.values()))]
        expected_suffix = ".safetensors" if name.startswith("model.") else ".bin"
        if any(path.is_absolute() or len(path.parts) != 1 or path.suffix != expected_suffix for path in weights):
            raise ValueError(f"Invalid offline shard references in {name}")
        break
    if not weights:
        for name in ("model.safetensors", "pytorch_model.bin"):
            if (model_dir / name).is_file():
                weights = [Path(name)]
                break
    sizes = {}
    for shard in weights:
        path = model_dir / shard
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"Missing or empty offline weight shard: {shard.name}")
        sizes[shard.name] = path.stat().st_size
    if not sizes:
        raise ValueError("No offline VLM weight shards found in the checkpoint")

    tokenizer = any((model_dir / name).is_file() for name in ("tokenizer.json", "tokenizer.model")) or all(
        (model_dir / name).is_file() for name in ("vocab.json", "merges.txt")
    )
    processor = any((model_dir / name).is_file() for name in ("preprocessor_config.json", "processor_config.json"))
    chat_template = (model_dir / "chat_template.jinja").is_file()
    for name in ("tokenizer_config.json", "processor_config.json"):
        path = model_dir / name
        if not chat_template and path.is_file():
            contents = json.loads(path.read_text(encoding="utf-8"))
            chat_template = isinstance(contents, dict) and bool(contents.get("chat_template"))
    return {
        "model_family": family,
        "model_type": model_type,
        "weight_files": sizes,
        "weight_size_bytes": sum(sizes.values()),
        "tokenizer_present": tokenizer,
        "processor_present": processor,
        "chat_template_present": chat_template,
        "metadata_ready": tokenizer and processor and chat_template,
        "weights_loaded": False,
    }


_LOADER_SMOKE = r"""
import dataclasses
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

def deny_network(event, _args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.sendto'):
        raise RuntimeError('Outbound networking is disabled for isolated verification')

sys.addaudithook(deny_network)

from PIL import Image

dataset, bundle = map(Path, sys.argv[1:])
if not sys.flags.isolated or not sys.flags.dont_write_bytecode or 'PYTHONPATH' in os.environ:
    raise RuntimeError('Python isolation flags/environment were not applied')
sys.path.insert(0, str(dataset))
loader_path = dataset / 'kaggle_evaluation' / 'gga' / 'gga_inference_server.py'
spec = importlib.util.spec_from_file_location('official_gga_inference_server', loader_path)
if spec is None or spec.loader is None:
    raise ImportError('The official Kaggle loader is unavailable')
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)

from gga import protocol

if protocol.API_VERSION != '1.3' or not Path(protocol.__file__).resolve().is_relative_to(dataset):
    raise RuntimeError('The expected dataset API 1.3 did not load')
agent = official._load_agent(bundle)
try:
    import src.game_compiler.controller
    import src.game_compiler.skill_cards
    for module_name in (
        'attribution', 'behaviors_v3', 'capability_registry', 'competition_orchestrator',
        'cpg_v3_adapter', 'cpg_v3_graph', 'cpg_v3_prompt',
        'flow_tracker', 'gesture_prober', 'grid_puzzle_solver', 'hero_discovery',
        'meta_scheduler', 'option_executor', 'runtime_guard',
        'som', 'topo_planner', 'ui_state', 'visual_reward', 'vllm_backend', 'vlm_server',
    ):
        importlib.import_module(f'src.game_compiler.{module_name}')
    if importlib.util.find_spec('torch') is not None:
        importlib.import_module('src.game_compiler.learned_evidence')

    entry = Path(sys.modules[official.AGENT_MODULE_NAME].__file__).resolve()
    runtime = Path(sys.modules['src.chimera_agent'].__file__).resolve()
    for name, module in tuple(sys.modules.items()):
        if name == 'src' or name.startswith('src.'):
            module_path = getattr(module, '__file__', None)
            if module_path is not None and not Path(module_path).resolve().is_relative_to(bundle):
                raise RuntimeError(f'Repository code leaked into verification: {name}')
    if entry != bundle / 'agent.py' or runtime != bundle / 'src' / 'chimera_agent.py':
        raise RuntimeError('Agent entry or runtime was imported outside the bundle')
    if (agent.mode != 'rule' or agent._compiler is not None or agent._orchestrator is not None
            or 'GGC_VLM_DIR' in os.environ):
        raise RuntimeError('The isolated smoke test must use the CPU rule backend')

    width, height = 320, 240
    jpeg_buffer = io.BytesIO()
    Image.new('RGB', (width, height), (26, 21, 13)).save(jpeg_buffer, 'JPEG')
    jpeg = jpeg_buffer.getvalue()
    obs = official._reconstruct_observation({
        'image': jpeg, 'elapsed_s': .2, 'frame': 4,
        'info': {'width': width, 'height': height, 'fps': 20, 'grid_frames': 4,
                 'remaining_s': 10., 'description': 'Follow the path.', 'controls': 'Press Space to start.'},
        'frames': [(.2, jpeg)], 'held': {'keys': [], 'buttons': [], 'pointer': None},
    })
    tools = official._reconstruct_tools([dataclasses.asdict(tool) for tool in protocol.tools(width, height)])
    action = agent.step(obs, tools)
    if not isinstance(action, protocol.Action):
        raise TypeError('Expected an actual API 1.3 Action')
    if agent.telemetry_summary()['submission']['step_faults']:
        raise RuntimeError('The agent fault guard handled an unexpected exception')
    protocol.validate(action.tool, action.params, width, height)
    json.dumps(dataclasses.asdict(action), allow_nan=False)
    dependencies = {
        name: importlib.util.find_spec(name) is not None for name in (
            'numpy', 'cv2', 'PIL', 'pandas', 'polars', 'grpc', 'rapidocr',
            'rapidocr_onnxruntime', 'openvino', 'onnxruntime', 'torch', 'transformers', 'accelerate',
            'bitsandbytes', 'safetensors',
        )
    }
    print(json.dumps({
        'api_version': protocol.API_VERSION, 'entry': 'agent.py', 'runtime': 'src/chimera_agent.py',
        'tool': action.tool, 'mode': agent.mode,
        'ocr_backend': agent.ocr.backend_name, 'ocr_warmup_ok': agent.ocr.warmup_ok,
        'dependencies': dependencies, 'weights_loaded': False, 'python_version': sys.version.split()[0],
        'compiler_imports_verified': True, 'python_network_blocked': True,
    }, sort_keys=True))
finally:
    agent.close()
"""


def verify_bundle(
    bundle_dir: Path, *, gga_root: Path | None = None, check_vlm_mount: Path | None = None,
    timeout_s: float = 45,
) -> dict[str, Any]:
    bundle = Path(bundle_dir).resolve()
    original = _validate_bundle(bundle)
    dataset = Path(gga_root or os.environ.get("GGA_ROOT") or ROOT / "data").resolve()
    official_files = ("gga/protocol.py", "kaggle_evaluation/gga/gga_inference_server.py")
    if any(not (dataset / name).is_file() for name in official_files):
        raise FileNotFoundError("Isolated verification requires the official API 1.3 dataset and Kaggle loader")
    vlm_mount = verify_model_mount(check_vlm_mount) if check_vlm_mount is not None else None
    scrub = {"PYTHONPATH", "PYTHONHOME", "GGA_ROOT", "CHIMERA_MODE", "GGC_VLM_DIR"}
    env = {name: value for name, value in os.environ.items() if name.upper() not in scrub}
    with tempfile.TemporaryDirectory(prefix="verify-", dir=_artifact_root()) as scratch:
        # Always load a fresh complete copy, including when the caller's output is in the repo.
        isolated = Path(scratch) / "working"
        shutil.copytree(bundle, isolated, symlinks=True)
        if _validate_bundle(isolated) != original:
            raise ValueError("The submission bundle changed while it was copied for verification")
        env.update({
            "CHIMERA_MODE": "rule", "GGA_ROOT": str(dataset), "KAGGLE_KERNEL_RUN_TYPE": "Interactive",
            "TMP": scratch, "TEMP": scratch, "TMPDIR": scratch,
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        })
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-W", "error", "-c", _LOADER_SMOKE, str(dataset), str(isolated)],
            cwd=scratch, env=env, timeout=timeout_s, capture_output=True, text=True, encoding="utf-8",
        )
    if proc.returncode or proc.stderr.strip():
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"Official isolated loader failed with code {proc.returncode}\n{detail[-3000:]}")
    try:
        report = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError) as exc:
        raise RuntimeError("Official isolated loader returned no JSON verification result") from exc
    offline_ready = report["ocr_warmup_ok"] is True and report["ocr_backend"] != "none"
    vlm_libraries = ("torch", "transformers", "accelerate", "bitsandbytes", "safetensors")
    return {
        "status": "passed" if offline_ready else "dependency_incomplete",
        "official_loader": True, "external_copy": True, "offline_dependencies_ready": offline_ready,
        **report, "vlm_mount": vlm_mount,
        "vlm_dependencies_ready": all(report["dependencies"][name] for name in vlm_libraries),
        "official_files_sha256": {name: _sha256((dataset / name).read_bytes()) for name in official_files},
    }


def _safe_output(path: Path) -> Path:
    resolved = Path(path).resolve()
    if resolved.is_relative_to(ROOT / "data"):
        raise ValueError("Submission output cannot be placed inside the official data directory")
    return resolved


def _zip_payload(payload: dict[str, bytes], manifest: dict[str, Any]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        files = {**payload, MANIFEST_NAME: _json_bytes(manifest)}
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return output.getvalue()


def _publish_directory(stage: Path, output: Path) -> None:
    if output.exists():
        output.rmdir()  # Only an empty output directory can reach this point.
    try:
        stage.rename(output)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        # Staging stays on the artifacts volume even for a cross-drive destination.
        output.mkdir()
        written = []
        directories = [output]
        try:
            for source in sorted(stage.rglob("*")):
                target = output / source.relative_to(stage)
                if source.is_dir():
                    target.mkdir()
                    directories.append(target)
                else:
                    with source.open("rb") as data, target.open("xb") as handle:
                        written.append(target)
                        shutil.copyfileobj(data, handle)
        except BaseException:
            for path in reversed(written):
                path.unlink()
            for path in reversed(directories):
                path.rmdir()
            raise


def build_bundle(
    out_dir: Path, *, zip_path: Path | None = None, verify_isolated: bool = False,
    gga_root: Path | None = None, check_vlm_mount: Path | None = None, timeout_s: float = 45,
) -> dict[str, Any]:
    """Stage only runtime sources, optionally smoke-test them, and publish the artifact."""
    output = _safe_output(out_dir)
    zip_target = _safe_output(zip_path) if zip_path is not None else None
    if zip_target is not None and zip_target.is_relative_to(output):
        raise ValueError("Place the optional ZIP beside the clean bundle directory")
    if check_vlm_mount is not None and not verify_isolated:
        raise ValueError("A VLM mount probe requires isolated verification")
    payload = _source_payload()
    manifest = _bundle_manifest(payload)
    existing = None
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        try:
            existing = _validate_bundle(output)
        except (ValueError, OSError) as exc:
            raise FileExistsError(f"Choose an empty output directory: {output}") from exc
        if existing["bundle_sha256"] != manifest["bundle_sha256"]:
            raise FileExistsError(f"Output contains a different submission bundle: {output}")
        manifest = existing

    with tempfile.TemporaryDirectory(prefix="build-", dir=_artifact_root()) as scratch:
        stage = Path(scratch) / "bundle"
        stage.mkdir()
        for name, data in payload.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        document = stage / MANIFEST_NAME
        document.write_bytes(_json_bytes(manifest))
        if verify_isolated:
            manifest["verification"] = verify_bundle(
                stage, gga_root=gga_root, check_vlm_mount=check_vlm_mount, timeout_s=timeout_s,
            )
            document.write_bytes(_json_bytes(manifest))
        packed = _zip_payload(payload, manifest) if zip_target is not None else None
        if zip_target is not None and zip_target.exists() and zip_target.read_bytes() != packed:
            raise FileExistsError(f"ZIP destination contains different bytes: {zip_target}")

        output.parent.mkdir(parents=True, exist_ok=True)
        if existing is None:
            _publish_directory(stage, output)
        elif verify_isolated:
            target = output / MANIFEST_NAME
            verified_bytes = document.read_bytes()
            previous_bytes = target.read_bytes()
            if verified_bytes != previous_bytes:
                try:
                    os.replace(document, target)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    try:
                        target.write_bytes(verified_bytes)
                    except OSError:
                        target.write_bytes(previous_bytes)
                        raise
        if zip_target is not None and not zip_target.exists():
            zip_target.parent.mkdir(parents=True, exist_ok=True)
            created = False
            try:
                with zip_target.open("xb") as handle:
                    created = True
                    handle.write(packed)
            except BaseException:
                if created:
                    zip_target.unlink()
                raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", "--out-dir", required=True, type=Path, help="Destination bundle directory")
    parser.add_argument("--zip", nargs="?", const="", help="Also emit a reproducible ZIP, beside --out by default")
    parser.add_argument("--verify-isolated", "--verify", action="store_true", help="Run the official loader in isolated Python")
    parser.add_argument("--gga-root", type=Path, help="Root of the official Kaggle evaluation dataset")
    parser.add_argument("--check-vlm-mount", type=Path, help="Inspect a mounted offline VLM checkpoint without loading weights")
    args = parser.parse_args()
    zip_path = None
    if args.zip is not None:
        zip_path = Path(args.zip) if args.zip else args.out.with_name(args.out.name + ".zip")
    manifest = build_bundle(
        args.out, zip_path=zip_path, verify_isolated=args.verify_isolated,
        gga_root=args.gga_root, check_vlm_mount=args.check_vlm_mount,
    )
    print(_json_bytes(manifest).decode("utf-8").rstrip())
    if args.verify_isolated and manifest["verification"]["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
