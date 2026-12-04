"""Prepare a private, budget-only candidate from the verified R16 notebook."""

import argparse
import ast
import json
from pathlib import Path


def prepare(source: Path, destination: Path, config: Path) -> None:
    from src.game_compiler.consultation_budget import ConsultationBudget

    budget = ConsultationBudget(**json.loads(config.read_text(encoding="utf-8"))["budget"])
    budget_env = {
        "GGC_MAX_CONSULTS_PER_EPISODE": str(budget.max_consults),
        "GGC_MAX_INFERENCE_SECONDS_PER_EPISODE": str(budget.max_inference_s),
        "GGC_CONSULT_EMERGENCY_RESERVE": str(budget.emergency_reserve),
        "GGC_INFERENCE_ACCOUNTING": budget.accounting_mode,
    }
    metadata = json.loads((source / "kernel-metadata.json").read_text(encoding="utf-8"))
    if (metadata.get("enable_internet") is not False or metadata.get("enable_gpu") is not True
            or metadata.get("machine_shape") != "NvidiaRtxPro6000" or metadata.get("is_private") is not True):
        raise ValueError("Expected the private offline PRO 6000 notebook")
    notebook = json.loads((source / metadata["code_file"]).read_text(encoding="utf-8"))
    cell = notebook["cells"][-1]
    code = "".join(cell["source"])
    import_marker = "    from kaggle_evaluation.gga import gga_inference_server as official\n"
    receipt_marker = '    receipt["submission_status"] = agent.submission_status\n'
    if code.count(import_marker) != 1 or code.count(receipt_marker) != 1:
        raise ValueError("Official notebook entrypoint structure changed")
    code = code.replace(import_marker, f"    os.environ.update({budget_env!r})\n" + import_marker, 1)
    code = code.replace(receipt_marker, (
        f'    if agent.submission_status["consultation_budget_sha256"] != {budget.sha256!r}:\n'
        '        raise RuntimeError("Official agent did not load the candidate consultation budget")\n'
        + receipt_marker
    ), 1)
    ast.parse(code)
    cell["source"] = code.splitlines(keepends=True)

    owner, _ = metadata["id"].split("/", 1)
    metadata.update(id=f"{owner}/gga-r16-chimera-qwen-budget", title="GGA R16 CHIMERA Qwen Budget")
    metadata.pop("id_no", None)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / metadata["code_file"]).write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs/r16_c0.json")
    args = parser.parse_args()
    prepare(args.source, args.destination, args.config)


if __name__ == "__main__":
    main()
