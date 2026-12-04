"""R19 offline CPU validation in a fresh Linux network namespace.

Preparation may install pinned test-only dependencies in a separate venv.
This runner installs nothing, invokes real preflight first, and has no route to
external networks. Loopback is enabled only for local transport fixture tests.
Official entry/32-game lifecycle checks retain all R18 preflight gates.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys

import run_r18_cpu_validation as base

EXTRA_TESTS = (
    "test_r19_*.py", "test_wave15_budget_aware_schedule.py",
    "test_wave12_hero_discovery.py", "test_wave12_hero_discovery_wiring.py",
    "test_wave14_vllm_mtp_and_challengers.py",
    "test_r16_profile_integration.py",
)
FEATURES = {**base.FEATURES, **{name: "1" for name in (
    "GGC_CONSULT_EFFECT_AUDIT", "GGC_QUEUE_CONTEXT", "GGC_TEMPORAL_MOTION",
    "GGC_TYPED_FACT_MEMORY", "GGC_CAUSAL_TRACKING", "GGC_EARLY_BLOCK_AUDIT",
)}}


class RecordedResult(base._RecordedResult):
    def _record(self, test, status, reason=None):
        super()._record(test, status, reason)
        if getattr(test, "_fault_measurement", None) is not None:
            self.records[test.id()]["fault_measurement"] = test._fault_measurement


def _network_proof(parent: str) -> dict:
    current = os.readlink("/proc/self/ns/net")
    if not parent or parent == current:
        raise RuntimeError("Offline validation requires a new network namespace; no fallback")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as handle:
        flags = fcntl.ioctl(handle.fileno(), 0x8913, struct.pack("16sh", b"lo", 0))  # SIOCGIFFLAGS
        value = struct.unpack("16sh", flags[:18])[1]
        fcntl.ioctl(handle.fileno(), 0x8914, struct.pack("16sh", b"lo", value | 1))  # SIOCSIFFLAGS, IFF_UP
    # Some sandboxes prohibit netlink enumeration even inside an unprivileged
    # namespace. /proc/self/net is the same kernel-maintained namespace view.
    interfaces = [line.split(":", 1)[0].strip() for line in Path("/proc/self/net/dev").read_text().splitlines()
                  if ":" in line]
    routes = Path("/proc/net/route").read_text().splitlines()[1:]
    if interfaces != ["lo"] or any(line.split()[1] == "00000000" for line in routes if line.split()):
        raise RuntimeError("Network namespace has an external interface or default route")
    return {"offline_network_verified": True, "method": "unshare_user_and_network_namespace",
            "parent_namespace": parent, "validation_namespace": current,
            "interfaces": interfaces, "external_routes": False, "loopback_enabled": True}


def _fault_report(output: Path, summary: dict, network: dict) -> dict:
    test_report = json.loads((output / "unit-tests.json").read_text())
    cases = []
    for row in test_report.get("results", ()):
        match = re.fullmatch(r"test_r19_causal_ledger\.CausalFaultMatrixTests\.test_fault_"
                             r"(scene_switch|receipt_loss|camera_only|held_input)_(\d+)ms", row["id"])
        if match:
            measured = row.get("fault_measurement", {})
            delay = int(match[2]) / 1000
            passed = (row["status"] == "PASS" and measured.get("delay_s") == delay
                      and measured.get("scenario") == match[1]
                      and measured.get("actual_worker_ms", -1) >= delay * 1000 - 5)
            cases.append({"scenario": match[1], "delay_s": delay, "passed": passed,
                          "test_id": row["id"], **measured})
    complete = {(row["scenario"], row["delay_s"]) for row in cases} == {
        (scenario, delay) for scenario in ("scene_switch", "receipt_loss", "camera_only", "held_input")
        for delay in (.5, 1.5, 3., 6.)}
    return {
        "schema": "r19_cpu_fault_report_v1", "scope": "cpu_fault_injection", "gpu_used": False,
        "code_commit": summary["git_commit"], "source_dirty": summary["source_dirty"],
        "source_files_sha256": hashlib.sha256((output / "source-files.json").read_bytes()).hexdigest(),
        "test_log_sha256": hashlib.sha256((output / "unit-tests.log").read_bytes()).hexdigest(),
        "code_files_sha256": summary["code_files_sha256"],
        "source_unchanged_during_run": summary["source_unchanged_during_run"],
        "unit_regressions_passed": test_report.get("passed") is True,
        "offline_network_verified": network["offline_network_verified"],
        "passed": bool(complete and all(row["passed"] for row in cases)
                       and summary["source_unchanged_during_run"]
                       and summary["source_dirty"] is False and test_report.get("passed") is True),
        "cases": cases,
        "scope_note": "Artificial CPU backend delay through real AsyncCompilerWorker and host ledgers; canonical release proposal only, not official input actuation or model performance",
        "official_preflight_passed": summary["preflight"]["passed"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--full-suite", action="store_true")
    parser.add_argument("--tests-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--parent-netns", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.tests_worker:
        # Child processes inherit the already isolated namespace, including
        # official source checks and local HTTP fixture servers.
        return base._tests_worker(args.output_dir, args.full_suite,
                                  extra_patterns=EXTRA_TESTS, result_class=RecordedResult)
    if args.parent_netns is None:
        unshare = shutil.which("unshare")
        if sys.platform != "linux" or unshare is None:
            parser.error("Linux unshare is required for verified offline execution")
        command = [unshare, "--user", "--map-root-user", "--net", sys.executable, "-B", str(Path(__file__).resolve()),
                   "--output-dir", str(args.output_dir.resolve()), "--parent-netns", os.readlink("/proc/self/ns/net")]
        if args.full_suite:
            command.append("--full-suite")
        return subprocess.run(command, check=False, env=base._cpu_environment()).returncode
    network = _network_proof(args.parent_netns)
    summary = base.run(args.output_dir, full_suite=args.full_suite,
                       worker_script=Path(__file__).resolve(), soak_features=FEATURES)
    summary.update(schema="r19_cpu_validation_v1", network=network,
                   dependency_versions={name: importlib.metadata.version(name) for name in
                                        ("pytest", "pytest-subtests", "opencv-python-headless", "numpy", "Pillow")})
    if (summary["unit_tests"].get("fail") or summary["unit_tests"].get("error")
            or not summary["source_unchanged_during_run"] or not summary["data_unchanged"]):
        summary["status"] = "FAIL"
        summary["passed"] = False
    base._json(args.output_dir / "network-isolation.json", network)
    base._json(args.output_dir / "fault-report.json", _fault_report(args.output_dir, summary, network))
    base._json(args.output_dir / "summary.json", summary)
    print(json.dumps({"status": summary["status"], "summary": str(args.output_dir / "summary.json"),
                      "unit_tests": {key: summary["unit_tests"].get(key) for key in
                                     ("testsRun", "pass", "fail", "error", "skip")}}, sort_keys=True))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
