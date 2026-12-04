"""Reproduce the bundled verifier using only hash-pinned local source and synthetic images.

The frozen files are read-only inputs. No game assets, browser, model server or GPU
is used. The two timer wrappers record original return values without changing
the timing regions or their iteration order.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time

import numpy as np
import PIL

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = ROOT / "frozen-source"
OUT = HERE / "legacy_verifier"
OUT.mkdir(exist_ok=True)
original = FROZEN / "eyes-r4/verify_r4.py"
copied = OUT / "verify_r4.py"
copied.write_bytes(original.read_bytes())
spec = importlib.util.spec_from_file_location("legacy_verify_r4", copied)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.R3_INPUTS = FROZEN / "beta-r2-r3/inputs"
module.GENERIC_NB = FROZEN / "beta-r2-r3/beta/generic/entry.ipynb"
module.ROUTE_NB = None  # deliberately absent; no code in verifier consumes this variable
module.R4_PY = FROZEN / "eyes-r4/r4.py"
module.CANDIDATE_NB = FROZEN / "eyes-r4/candidate.ipynb"
records = []
base_step = module.r3_production_step
ctrl_step = module.r4_control_step

def timed_base(runtime, image, raw, crop, *, cold):
    ns = base_step(runtime, image, raw, crop, cold=cold)
    records.append({"index": len(records), "box": "small" if image.size == (320,240) else "worst",
                    "cold": cold, "baseline_ns": ns})
    return ns

def timed_ctrl(cls, pair, shop, runtime, image, raw, crop, *, cold):
    ns = ctrl_step(cls, pair, shop, runtime, image, raw, crop, cold=cold)
    records[-1]["control_helper_ns"] = ns
    records[-1]["paired_ns"] = records[-1]["baseline_ns"] + ns
    return ns

module.r3_production_step = timed_base
module.r4_control_step = timed_ctrl
started = time.time()
report = module.run_verification()
report["independent_reproduction"] = {
    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
    "wall_seconds": time.time() - started,
    "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
    "numpy": np.__version__, "pillow": PIL.__version__,
    "verifier_original_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
    "verifier_copy_sha256": hashlib.sha256(copied.read_bytes()).hexdigest(),
    "runtime_relocations_only": {
        "R3_INPUTS": str(module.R3_INPUTS), "GENERIC_NB": str(module.GENERIC_NB),
        "R4_PY": str(module.R4_PY), "CANDIDATE_NB": str(module.CANDIDATE_NB),
        "ROUTE_NB": None},
    "gpu_used": False, "assets_read": "synthetic images only",
    "scope": "bundled legacy stub/perception timing harness, not R21 release evidence"
}
(OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
(OUT / "raw_timing.json").write_text(json.dumps(records, indent=2) + "\n")
print(json.dumps({"status": report["status"], "gaps": report["gaps"],
                  "scope": report["scope"], "timing": report["timing"],
                  "behavior": report["behavior"], "raw_count": len(records)}, indent=2))
