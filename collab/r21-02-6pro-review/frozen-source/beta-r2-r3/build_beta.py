"""Build offline CPU-gated beta pair: generic + routed entry notebooks from rtc-hotpath base."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GUARD = "and not (RTC_PREFETCH and getattr(obs, 'program_left_s', 0) > 0)"
ENV_PREFIX = (
    "import os\n"
    'os.environ.update(GGA_RTC_PREFETCH="1", GGA_BORROWED_EYES_CTL="1", GGA_DEFEAT_MODAL_HANDOFF="0")\n'
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


RTC_THRESHOLDS = {
    "nonterminal_non_skip_min": 20,
    "missed_grids_max": 12,
    "step_p95_ms_lt": 180,
    "eligible_grids": 59,
    "actor_mock_latency_ms": 350,
}


def rtc_interpolated_step_p95_ms(trace: dict) -> float:
    steps_ms: list[float] = []
    for row in trace.get("timings", []):
        agent = row.get("agent")
        if not agent or len(agent) < 2:
            continue
        steps_ms.append((agent[1] - agent[0]) * 1000.0)
    if not steps_ms:
        raise ValueError("rtc trace: no step durations")
    steps_ms.sort()
    rank = 0.95 * (len(steps_ms) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(steps_ms) - 1)
    frac = rank - lo
    return steps_ms[lo] * (1.0 - frac) + steps_ms[hi] * frac


def eyes_worst_full_path_p95_ms(eyes_cpu: dict) -> tuple[str, float]:
    worst_name, worst_p95 = "", 0.0
    for name, profile in eyes_cpu.get("profile", {}).items():
        total = profile.get("total", {})
        p95 = float(total.get("p95", 0.0))
        if p95 >= worst_p95:
            worst_name, worst_p95 = name, p95
    return worst_name, worst_p95


def cell_text(cell: dict) -> str:
    return "".join(cell["source"])


def set_cell_text(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def replace_once(text: str, before: str, after: str, label: str) -> str:
    if text.count(before) != 1:
        raise ValueError(f"{label}: expected exactly one anchor {before[:80]!r}, got {text.count(before)}")
    return text.replace(before, after, 1)


def verify_anchors(nb: dict, guard: str) -> None:
    s19 = cell_text(nb["cells"][19])
    rtc_anchor = f"self.on_menu {guard}\n                and not (hasattr(self.gemma, \"_be_host\")"
    if rtc_anchor not in s19:
        raise ValueError("cell 19: RTC+borrowed-eyes anchor missing after restore")
    eyes_anchor = 'hasattr(self.gemma, "_be_host") and\n                (obs.program_left_s > 0 or self.gemma._be_host.pending is not None)'
    if eyes_anchor not in s19:
        raise ValueError("cell 19: borrowed-eyes gate anchor missing")
    strip_anchor = "self.on_menu and not (ctl is not None and ctl.on)"
    if strip_anchor in s19:
        raise ValueError("cell 19: pre-apply_eyes ctl anchor still present without RTC/be guard context")


def prepend_env(nb: dict) -> None:
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        text = cell_text(cell)
        if text.lstrip().startswith("import os") and "GGA_RTC_PREFETCH" in text:
            return
        set_cell_text(cell, ENV_PREFIX + text)
        return
    raise ValueError("no code cell for env prepend")


def compile_notebook_cells(nb: dict) -> dict[str, str]:
    digests: dict[str, str] = {}
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = cell_text(cell)
        if src.startswith("%%writefile "):
            _, src = src.split("\n", 1)
        ast.parse(src)
        if src.strip():
            digests[f"cell_{id(cell)}"] = sha256_bytes(src.encode("utf-8"))
    return digests


def variant_metadata(base: dict, slug: str, title_suffix: str) -> dict:
    meta = copy.deepcopy(base)
    owner = meta["id"].split("/")[0]
    meta["id"] = f"{owner}/gga-r20-beta-{slug}-offline-awaiting-g4"
    meta["title"] = f"GGA R20 Beta {title_suffix} (offline awaiting G4)"
    meta["is_private"] = True
    meta["enable_internet"] = False
    return meta


def write_notebook(path: Path, nb: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    path.write_text(body, encoding="utf-8")
    return sha256_bytes(path.read_bytes())


def main() -> None:
    hotpath = ROOT / "inputs/rtc-hotpath.ipynb"
    template_path = ROOT / "inputs/route-template.ipynb"
    pr18_meta_path = ROOT / "inputs/pr18-metadata.json"
    eyes_cpu_path = ROOT / "inputs/eyes-cpu.json"
    rtc_path = ROOT / "inputs/rtc.json"
    rtc_trace_path = ROOT / "inputs/rtc.trace.json"
    evidence_path = ROOT / "inputs/evidence.py"
    integration_path = ROOT / "inputs/integration.py"

    rtc = json.loads(rtc_path.read_bytes())
    rtc_trace = json.loads(rtc_trace_path.read_bytes())
    eyes_cpu = json.loads(eyes_cpu_path.read_bytes())
    step_p95_ms = round(rtc_interpolated_step_p95_ms(rtc_trace), 2)
    worst_eyes_profile, worst_eyes_p95_ms = eyes_worst_full_path_p95_ms(eyes_cpu)

    evidence_sha = sha256_bytes(evidence_path.read_bytes())
    integration_sha = sha256_bytes(integration_path.read_bytes())
    source_hashes = eyes_cpu.get("source_hashes", {})
    if source_hashes.get("evidence.py") != evidence_sha:
        raise ValueError("eyes-cpu evidence.py hash mismatch")
    if source_hashes.get("integration.py") != integration_sha:
        raise ValueError("eyes-cpu integration.py hash mismatch")

    if rtc.get("nonterminal_non_skip", 0) < RTC_THRESHOLDS["nonterminal_non_skip_min"]:
        raise ValueError("rtc nonterminal_non_skip below gate")
    if rtc.get("missed_grids", 99) > RTC_THRESHOLDS["missed_grids_max"]:
        raise ValueError("rtc missed_grids above gate")
    if rtc.get("eligible_grids") != RTC_THRESHOLDS["eligible_grids"]:
        raise ValueError("rtc eligible_grids mismatch")
    if rtc.get("actor_mock_latency_ms") != RTC_THRESHOLDS["actor_mock_latency_ms"]:
        raise ValueError("rtc actor_mock_latency_ms mismatch")
    if step_p95_ms >= RTC_THRESHOLDS["step_p95_ms_lt"]:
        raise ValueError("rtc step p95 at or above gate")
    if not eyes_cpu.get("all_p95_under_2ms") or not eyes_cpu.get("p95_gate_passed"):
        raise ValueError("eyes cpu gate flags not passed")

    n = json.loads(hotpath.read_bytes())
    s19 = cell_text(n["cells"][19])
    s19 = replace_once(
        s19,
        "self.on_menu " + GUARD + "\n                and not (ctl is not None and ctl.on)",
        "self.on_menu and not (ctl is not None and ctl.on)",
        "pre-apply_eyes strip RTC guard",
    )
    set_cell_text(n["cells"][19], s19)

    apply_to_cells = runpy.run_path(str(ROOT / "inputs/apply_eyes.py"))["apply_to_cells"]
    n = apply_to_cells(n)

    s19 = cell_text(n["cells"][19])
    s19 = replace_once(
        s19,
        "if (self.on_menu and not (hasattr(self.gemma, \"_be_host\")",
        "if (self.on_menu " + GUARD + "\n                and not (hasattr(self.gemma, \"_be_host\")",
        "restore RTC guard after apply_eyes",
    )
    set_cell_text(n["cells"][19], s19)
    verify_anchors(n, GUARD)

    prepend_env(n)
    generic = copy.deepcopy(n)

    template = json.loads(template_path.read_bytes())
    routed = copy.deepcopy(n)
    routed["cells"] = n["cells"][:-1] + template["cells"][20:]

    base_meta = json.loads(pr18_meta_path.read_bytes())

    generic_nb_path = ROOT / "beta/generic/entry.ipynb"
    routed_nb_path = ROOT / "beta/routed/entry.ipynb"
    generic_sha = write_notebook(generic_nb_path, generic)
    routed_sha = write_notebook(routed_nb_path, routed)

    generic_meta = variant_metadata(base_meta, "generic-rtc-eyes", "Generic RTC+Eyes")
    routed_meta = variant_metadata(base_meta, "routed-rtc-eyes", "Routed RTC+Eyes")

    generic_meta_path = ROOT / "beta/generic/kernel-metadata.json"
    routed_meta_path = ROOT / "beta/routed/kernel-metadata.json"
    generic_meta_path.write_text(json.dumps(generic_meta, indent=2) + "\n", encoding="utf-8")
    routed_meta_path.write_text(json.dumps(routed_meta, indent=2) + "\n", encoding="utf-8")

    compile_notebook_cells(generic)
    compile_notebook_cells(routed)

    generic_meta_sha = sha256_bytes(generic_meta_path.read_bytes())
    routed_meta_sha = sha256_bytes(routed_meta_path.read_bytes())
    manifest = {
        "status": "CPU_GATE_PASSED",
        "scope": "offline-only drafts; do not submit",
        "no_submission": True,
        "input_sha256": {
            "rtc-hotpath.ipynb": sha256_bytes(hotpath.read_bytes()),
            "evidence.py": evidence_sha,
            "integration.py": integration_sha,
            "rtc.json": sha256_bytes(rtc_path.read_bytes()),
            "eyes-cpu.json": sha256_bytes(eyes_cpu_path.read_bytes()),
        },
        "output_readback_sha256": {
            "beta/generic/entry.ipynb": generic_sha,
            "beta/routed/entry.ipynb": routed_sha,
            "beta/generic/kernel-metadata.json": generic_meta_sha,
            "beta/routed/kernel-metadata.json": routed_meta_sha,
        },
        "variants": {
            "generic": {
                "entry": "beta/generic/entry.ipynb",
                "notebook_sha256": generic_sha,
                "kernel_metadata_sha256": generic_meta_sha,
                "metadata_id": generic_meta["id"],
            },
            "routed": {
                "entry": "beta/routed/entry.ipynb",
                "notebook_sha256": routed_sha,
                "kernel_metadata_sha256": routed_meta_sha,
                "metadata_id": routed_meta["id"],
            },
        },
        "rtc_fixture": {
            "thresholds": RTC_THRESHOLDS,
            "measured": {
                "nonterminal_non_skip": rtc.get("nonterminal_non_skip"),
                "missed_grids": rtc.get("missed_grids"),
                "eligible_grids": rtc.get("eligible_grids"),
                "step_p95_ms": step_p95_ms,
                "step_p95_method": "interpolated_p95_over_trace_timings",
            },
            "gate_passed": True,
        },
        "cpu_gate": {
            "evidence_state": eyes_cpu.get("evidence_state"),
            "p95_gate_passed": eyes_cpu.get("p95_gate_passed"),
            "all_p95_under_2ms": eyes_cpu.get("all_p95_under_2ms"),
            "worst_full_path_profile": worst_eyes_profile,
            "worst_full_path_p95_ms": round(worst_eyes_p95_ms, 4),
            "source_hashes_verified": {
                "evidence.py": evidence_sha,
                "integration.py": integration_sha,
            },
        },
        "awaited_gate": "G4",
    }
    manifest_path = ROOT / "beta/manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "generic_sha256": generic_sha, "routed_sha256": routed_sha}, indent=2))


if __name__ == "__main__":
    main()