"""A falsifiable gate-only negative: oversized timing must not get a release PASS.

Real pinned inputs, runtime loading, scope check and legacy behavior checks are
retained. Only timing measurements are replaced by a deliberate failing fixture.
"""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = ROOT / "frozen-source"
path = HERE / "legacy_verifier/verify_r4.py"
spec = importlib.util.spec_from_file_location("legacy_gate_negative", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.R3_INPUTS = FROZEN / "beta-r2-r3/inputs"
module.GENERIC_NB = FROZEN / "beta-r2-r3/beta/generic/entry.ipynb"
module.ROUTE_NB = None
module.R4_PY = FROZEN / "eyes-r4/r4.py"
module.CANDIDATE_NB = FROZEN / "eyes-r4/candidate.ipynb"
module.profile_timing = lambda runtime: {
    "samples_total": 540,
    "boxes": {box: {"r4_paired_path_warm_ms": {"p95_ms": 999.0, "samples": 260}}
              for box in ("small", "worst")}}
result = module.run_verification()
evidence = {
    "negative_id": "legacy_timing_threshold_not_enforced",
    "injected_p95_ms": 999.0, "required_p95_ms_strict_upper_bound": 2.0,
    "expected_release_decision": "BLOCK", "observed_legacy_status": result["status"],
    "observed_legacy_ok": result["ok"], "legacy_scope": result["scope"],
    "explanation": "run_verification reports pass after profile_timing without checking p95; this is a deliberately injected gate-negative, not a hardware timing measurement."
}
assert result["status"] == "pass" and result["ok"] is True
(HERE / "legacy_gate_threshold_negative.json").write_text(json.dumps(evidence, indent=2) + "\n")
print(json.dumps(evidence, indent=2))
