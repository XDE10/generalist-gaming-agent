"""Clean build and all CPU regressions; performance collection is separate.

Uses only pinned repository source and synthetic fixtures. This never starts a
model, GPU, browser, original game, official runner or production Cell20.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from build_review import build, HERE, BASELINE_SHA, PREVIOUS_CANDIDATE_SHA


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    baseline = HERE.parent/"frozen-source/eyes-r4/candidate.ipynb"
    predecessor = HERE/"history/a4dcf7f5/entry.ipynb"
    manifest = build(baseline, out/"candidate")
    candidate = out/"candidate/entry.ipynb"
    py = sys.executable
    jobs = [
        ("rtc-final", [py, str(HERE/"tests/rtc_regressions.py"), "--candidate", str(candidate), "--out", str(out/"rtc-final.json")], False),
        ("causal-final", [py, str(HERE/"tests/test_causal.py"), str(candidate), str(out/"causal-final.json")], False),
        ("identity", [py, str(HERE/"tests/test_source_identity.py"), str(candidate), "--manifest", str(out/"candidate/manifest.json"), "--output", str(out/"identity.json")], False),
        ("build-attestation", [py, str(HERE/"tests/test_build_attestation.py"), str(baseline), str(candidate), str(out/"build-attestation.json")], False),
        ("g23-final", [py, str(HERE/"tests/test_g23.py"), str(candidate), str(out/"g23-final.json")], False),
        ("g4-final", [py, str(HERE/"tests/test_g4.py"), "--baseline", str(predecessor), "--candidate", str(candidate), "--out", str(out/"g4-final.json")], False),
        ("admission", [py, str(HERE/"test_preflight.py")], True),
        ("validator", [py, str(HERE/"test_gate_evidence.py")], True),
        ("validator-optimized", [py, "-O", str(HERE/"test_gate_evidence.py")], True),
        ("performance-validator", [py, str(HERE/"tests/test_performance_gate.py"), str(out/"performance-validator.json")], False),
        ("performance-validator-optimized", [py, "-O", str(HERE/"tests/test_performance_gate.py"), str(out/"performance-validator-optimized.json")], False),
    ]
    def execute(job):
        name, argv, stdout_json = job
        start = time.monotonic()
        proc = subprocess.run(argv, capture_output=True, text=True)
        (out/(name+".log")).write_text(proc.stdout+proc.stderr)
        if stdout_json:
            (out/(name+".json")).write_text(proc.stdout)
        result = dict(name=name, argv=argv, exit_code=proc.returncode, seconds=time.monotonic()-start,
                      evidence=name+".json", passed=proc.returncode == 0)
        if (out/result["evidence"]).exists():
            data = json.loads((out/result["evidence"]).read_text())
            result["report_sha256"] = digest(out/result["evidence"])
            result["passed_groups"] = data.get("passed", data.get("passes"))
            result["total_groups"] = data.get("total", len(data.get("tests", data.get("cases", data.get("checks", [])))))
            result["passed"] = result["passed"] and result["passed_groups"] == result["total_groups"]
        else:
            result["passed"] = False
        print(json.dumps(result), flush=True)
        return result
    # Independent isolated processes; the separate timing runner starts only
    # after this pool and all its processes have finished.
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(execute, jobs))
    sources = {str(p.relative_to(HERE)): digest(p) for p in sorted(HERE.rglob("*.py"))
               if "eyes-r4-fix" not in p.parts and "history" not in p.parts}
    summary = dict(candidate_sha256=manifest["candidate_sha256"], baseline_sha256=BASELINE_SHA,
                   predecessor_candidate_sha256=PREVIOUS_CANDIDATE_SHA,
                   completed_at_utc=datetime.now(timezone.utc).isoformat(),
                   decision="PASS_SCOPED" if all(r["passed"] for r in results) else "FAIL_SCOPED",
                   source_sha256=sources, results=results, full_performance_run=False,
                   scope="CPU synthetic regressions and deterministic source build; no production/B verdict or zero semantic drift claim")
    (out/"suite-summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.out.resolve())
    raise SystemExit(result["decision"] != "PASS_SCOPED")
