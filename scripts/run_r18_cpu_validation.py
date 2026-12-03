"""Reproduce R18 CPU checks offline, retaining failures and preflight blockers.

No packages are installed, model assets are loaded, or GPU commands are issued.
Official entry verification and the browser soak require all real preflight
gates.  The soak is a synthetic lifecycle check, never a model score or a
600-second contribution experiment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
SOURCE_DIRS = ("src", "submission", "scripts", "tests", "configs")
BASELINE_TESTS = (
    "test_ggc_compiler_worker.py", "test_r16_c0_paired.py", "test_r16_qwen_profile.py",
    "test_r16_request_identity.py", "test_wave12_kaggle_packaging.py",
)
FEATURES = {name: "1" for name in (
    "GGC_CONTROL_RECOVERY", "GGC_TEMPORAL_EVIDENCE", "GGC_EPISODE_MEMORY", "GGC_PROGRAM_RUNTIME",
)}
# Conservative source-level screening for optional full discovery.  These
# modules can start a loader/browser or an evaluation subprocess; a module
# skipped here is listed explicitly, not claimed to have passed its unit tests.
LIVE_TEST_TOKENS = (
    "run_32game_soak", "run_soak(", "run_32game_soak_check", "verify_isolated=True",
    "verify_bundle(", "load_agent_from_zip", "run_bundle_evaluation", "_evaluate_game(",
    "_official_game(", "gga_inference_server", "playwright.sync_api", "run_official(",
)


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _cpu_environment() -> dict[str, str]:
    # Do not inherit a notebook's model route, treatment flags or credential
    # values into reports.  Credentials are neither inspected nor printed.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("GGC_", "CHIMERA_"))}
    env.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="-1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    return env


def _command(argv: list[str], log: Path, env: dict[str, str], *, timeout_s: float) -> dict:
    began = time.perf_counter()
    with log.open("w", encoding="utf-8") as stream:
        try:
            completed = subprocess.run(argv, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                       timeout=timeout_s, check=False)
            result = {"returncode": completed.returncode, "timed_out": False}
        except subprocess.TimeoutExpired:
            result = {"returncode": None, "timed_out": True, "reason": f"timeout after {timeout_s:g} seconds"}
        except OSError as exc:
            result = {"returncode": None, "timed_out": False, "reason": f"{type(exc).__name__}: {exc}"}
        result.update(command=argv, log=str(log), wall_s=time.perf_counter() - began)
    return result


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT, capture_output=True,
                                   text=True, check=True, timeout=5)
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _source_identity() -> dict:
    records = {}
    for directory in SOURCE_DIRS:
        for path in sorted((ROOT / directory).rglob("*")):
            if (path.is_file() and not path.is_symlink()
                    and path.suffix in {".py", ".json", ".toml", ".yaml", ".yml"}
                    and "__pycache__" not in path.parts):
                raw = path.read_bytes()
                records[path.relative_to(ROOT).as_posix()] = {"sha256": _sha(raw), "size_bytes": len(raw)}
    changed = _git("status", "--porcelain=v1", "--untracked-files=all", "--", *SOURCE_DIRS)
    return {"git_commit": _git("rev-parse", "HEAD"), "git_branch": _git("branch", "--show-current"),
            "source_dirty": bool(changed) if changed is not None else None,
            "code_files_sha256": _sha(_canonical(records)), "code_file_count": len(records), "files": records}


def _data_state() -> dict:
    # Metadata only: never recurse through symlinked directories or hash model
    # payloads.  The real preflight also checks tracked data integrity with git.
    root = ROOT / "data"
    records = {}
    for directory, folders, files in os.walk(root, followlinks=False):
        for name in sorted((*folders, *files)):
            path = Path(directory) / name
            st = path.lstat()
            records[path.relative_to(root).as_posix()] = [st.st_mode, st.st_size, st.st_mtime_ns,
                                                        os.readlink(path) if path.is_symlink() else None]
    return {"exists": root.exists(), "entry_count": len(records),
            "metadata_sha256": _sha(_canonical(records)),
            "tracked_status": _git("status", "--porcelain=v1", "--untracked-files=no", "--", "data/")}


def _environment_inventory() -> dict:
    packages = {}
    for name in ("gga", "cv2", "torch", "numpy", "PIL", "playwright", "transformers", "safetensors"):
        try:
            spec = importlib.util.find_spec(name)
            packages[name] = {"present": spec is not None, "reason": None if spec else "module not found"}
        except (ImportError, ValueError, AttributeError) as exc:
            packages[name] = {"present": False, "reason": f"{type(exc).__name__}: {exc}"}
    official = Path(os.environ.get("GGA_ROOT") or ROOT / "data").resolve()
    required = ("gga/protocol.py", "kaggle_evaluation/gga/gga_inference_server.py", "games.json")
    paths = [ROOT / "data/games.json", ROOT / "games",
             ROOT / "local_game_pool/open_js13k_54/data/extra_games/games_extra.json",
             ROOT / "runs/cpg_eval_48.tar.gz"]
    return {"python": sys.version, "python_executable": sys.executable, "packages": packages,
            "missing_packages": [name for name, item in packages.items() if not item["present"]],
            "official_data_root": str(official),
            "missing_official_data_files": [str(official / name) for name in required if not (official / name).is_file()],
            "missing_preflight_inputs": [str(path) for path in paths if not path.exists()],
            "browser_on_path": next((shutil.which(name) for name in (
                "chromium", "chromium-browser", "google-chrome") if shutil.which(name)), None),
            "gpu_query_performed": False, "package_import_scope": "find_spec only; no torch/CUDA import"}


class _RecordedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records: dict[str, dict] = {}
        self.passed_count = 0

    def _record(self, test, status, reason=None):
        record = self.records.setdefault(test.id(), {"id": test.id()})
        record["status"] = status
        if reason is not None:
            record["reason"] = reason

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_count += 1
        self._record(test, "PASS")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._record(test, "FAIL", self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err)
        self._record(test, "ERROR", self._exc_info_to_string(err, test))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._record(test, "SKIP", reason)

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self._record(test, "EXPECTED_FAILURE", self._exc_info_to_string(err, test))

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self._record(test, "UNEXPECTED_SUCCESS", "test marked expectedFailure succeeded")

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            status = "FAIL" if issubclass(err[0], test.failureException) else "ERROR"
            self._record(subtest, status, self._exc_info_to_string(err, test))


class _BlockedModule(unittest.TestCase):
    def __init__(self, module: str, reason: str):
        super().__init__("runTest")
        self.module, self.reason = module, reason

    def id(self):
        return self.module + ".BLOCKED_PREFLIGHT"

    def runTest(self):
        self.skipTest(self.reason)


def _tests_worker(output: Path, full_suite: bool, *, extra_patterns: tuple[str, ...] = (),
                  result_class=None) -> int:
    sys.path[:0] = [str(TESTS), str(ROOT)]
    preflight = json.loads((output / "preflight.json").read_text(encoding="utf-8"))
    focused = sorted({path.name for path in TESTS.glob("test_r18_*.py")} | set(BASELINE_TESTS))
    focused = sorted(set(focused) | {path.name for pattern in extra_patterns for path in TESTS.glob(pattern)})
    selected = sorted(path.name for path in TESTS.glob("test_*.py")) if full_suite else focused
    suite, blocked = unittest.TestSuite(), []
    for name in selected:
        path = TESTS / name
        if full_suite and name not in focused and not preflight.get("passed", False):
            content = path.read_text(encoding="utf-8")
            if any(token in content for token in LIVE_TEST_TOKENS):
                reason = "BLOCKED_PREFLIGHT: module may execute official loader/browser games; not imported"
                suite.addTest(_BlockedModule(name.removesuffix(".py"), reason))
                blocked.append({"module": name, "reason": reason})
                continue
        loader = unittest.TestLoader()
        if path.is_file():
            suite.addTests(loader.discover(str(TESTS), pattern=name))
        else:
            suite.addTests(loader.loadTestsFromName(name.removesuffix(".py")))
    began = time.perf_counter()
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2,
                                    resultclass=result_class or _RecordedResult).run(suite)
    counts = {"testsRun": result.testsRun, "pass": result.passed_count, "fail": len(result.failures),
              "error": len(result.errors), "skip": len(result.skipped),
              "expectedFailure": len(result.expectedFailures), "unexpectedSuccess": len(result.unexpectedSuccesses)}
    _json(output / "unit-tests.json", {
        "schema": "r18_cpu_unittest_v1", "suite": "full" if full_suite else "focused",
        "passed": result.wasSuccessful(), "all_tests_executed_without_skips": not result.skipped,
        **counts, "selected_modules": selected, "blocked_modules": blocked,
        "discovery_note": "blocked full-suite integration modules count as one skip each; no passing claim for them",
        "wall_s": time.perf_counter() - began, "results": list(result.records.values()),
    })
    return 0 if result.wasSuccessful() else 1


def run(output: Path, *, full_suite: bool = False, worker_script: Path | None = None,
        soak_features: dict | None = None) -> dict:
    output = output.resolve()
    if any(output.is_relative_to(ROOT / name) for name in (*SOURCE_DIRS, "data")):
        raise ValueError("Output must be outside source directories and data/")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Choose an empty --output-dir; existing validation logs are preserved")
    began = time.perf_counter()
    env = _cpu_environment()
    before_data, source = _data_state(), _source_identity()
    _json(output / "source-files.json", source)
    # Execute the real CLI first, without substituted gates or generated data.
    print("Running real Blackwell preflight...", flush=True)
    preflight_run = _command([sys.executable, "-B", str(ROOT / "scripts/verify_blackwell_preflight.py"),
                              "--json-out", str(output / "preflight.json")], output / "preflight.log", env, timeout_s=120)
    try:
        preflight = json.loads((output / "preflight.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        preflight = {"passed": False, "checks": [], "reason": f"Preflight report unavailable: {exc}"}
    preflight["passed"] = bool(preflight.get("passed") and preflight_run["returncode"] == 0
                               and len(preflight.get("checks", [])) == 5
                               and all(check.get("passed") is True for check in preflight["checks"]))
    _json(output / "preflight.json", preflight)
    inventory = _environment_inventory()
    _json(output / "environment.json", inventory)
    print("Running offline CPU unittest suite...", flush=True)
    argv = [sys.executable, "-B", str(worker_script or Path(__file__).resolve()),
            "--output-dir", str(output), "--tests-worker"]
    if full_suite:
        argv.append("--full-suite")
    test_run = _command(argv, output / "unit-tests.log", env, timeout_s=1800 if full_suite else 600)
    try:
        tests = json.loads((output / "unit-tests.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        tests = {"passed": False, "testsRun": None, "pass": None, "fail": None, "error": None,
                 "skip": None, "reason": f"Test worker did not complete a structured report: {exc}"}
    official_command = [sys.executable, "-B", str(ROOT / "scripts/build_submission_bundle.py"),
                        "--out", str(output / "submission-bundle"), "--zip", str(output / "submission.zip"),
                        "--verify-isolated"]
    soak_command = [sys.executable, "-B", str(ROOT / "scripts/run_32game_soak_check.py"),
                   "--games", "32", "--steps-per-game", "120", "--json-out", str(output / "soak-details.json")]
    if not preflight["passed"]:
        reason = "Real preflight did not pass all five gates; no official loader or browser game was started"
        official = {"status": "BLOCKED_PREFLIGHT", "executed": False, "reason": reason, "command": official_command}
        soak = {"status": "BLOCKED_PREFLIGHT", "executed": False, "reason": reason, "command": soak_command}
    else:
        print("Preflight passed; verifying official entry and running 32-game short soak...", flush=True)
        official = _command(official_command, output / "official-entry.log", env, timeout_s=120)
        official.update(status="PASS" if official["returncode"] == 0 else "FAIL", executed=True)
        soak = _command(soak_command, output / "soak.log", {**env, **(soak_features or FEATURES)}, timeout_s=900)
        try:
            details = json.loads((output / "soak-details.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            details = {}
        soaked = (soak["returncode"] == 0 and details.get("passed") is True
                  and details.get("games") == 32 and details.get("steps_per_game") == 120
                  and details.get("steps_completed") == 3840 and details.get("terminal_actions") == 32)
        soak.update(status="PASS" if soaked else "FAIL", executed=True, report=details)
    soak.update(features=soak_features or FEATURES, games=32, steps_per_game=120, virtual_seconds_per_game=24,
                scope="synthetic CPU lifecycle/latency/isolation check; no learned-model or contribution score")
    _json(output / "official-entry.json", official)
    _json(output / "soak.json", soak)
    after_data, final_source = _data_state(), _source_identity()
    source_unchanged = source["code_files_sha256"] == final_source["code_files_sha256"]
    passed = bool(preflight["passed"] and tests.get("passed") and test_run["returncode"] == 0
                  and official["status"] == "PASS" and soak["status"] == "PASS"
                  and before_data == after_data and source_unchanged)
    summary = {
        "schema": "r18_cpu_validation_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "BLOCKED_PREFLIGHT" if not preflight["passed"] else "FAIL",
        "passed": passed, "no_gpu": True, "gpu_execution": False, "model_score": None,
        "kaggle_public_score": None, "model_assets_loaded": False,
        "score_scope": "CPU checks provide no evidence of a Kaggle or model score improvement",
        "git_commit": source["git_commit"], "git_branch": source["git_branch"],
        "source_dirty": source["source_dirty"], "code_files_sha256": source["code_files_sha256"],
        "code_file_count": source["code_file_count"], "source_unchanged_during_run": source_unchanged,
        "source_file_manifest": str(output / "source-files.json"),
        "data_unchanged": before_data == after_data, "data_before": before_data, "data_after": after_data,
        "data_check_scope": "metadata tree plus tracked git status; no data writes or large payload hashes",
        "environment": inventory, "preflight": {**preflight, "execution": preflight_run},
        "unit_tests": {key: value for key, value in tests.items() if key != "results"},
        "unit_test_execution": test_run, "unit_test_details": str(output / "unit-tests.json"),
        "official_entry": official, "short_soak": soak, "wall_s": time.perf_counter() - began,
    }
    _json(output / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="New or empty directory for logs and JSON reports")
    parser.add_argument("--full-suite", action="store_true", help="Discover all unittest modules, retaining preflight gates")
    parser.add_argument("--tests-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.tests_worker:
        return _tests_worker(args.output_dir.resolve(), args.full_suite)
    result = run(args.output_dir, full_suite=args.full_suite)
    print(json.dumps({"status": result["status"], "summary": str(args.output_dir.resolve() / "summary.json"),
                      "unit_tests": {key: result["unit_tests"].get(key) for key in
                                     ("testsRun", "pass", "fail", "error", "skip")}}, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
