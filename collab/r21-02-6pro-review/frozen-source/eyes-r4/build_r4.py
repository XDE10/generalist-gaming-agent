#!/usr/bin/env python3
"""Build candidate.ipynb: append r4.py overlay to generic entry.ipynb cell 13."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTRY_NB = (HERE / "../beta-r2-r3/beta/generic/entry.ipynb").resolve()
R4_PY = HERE / "r4.py"
CANDIDATE_NB = HERE / "candidate.ipynb"
CELL_IDX = 13
MARKER = "_be_state_init"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_notebook(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def cell_source_bytes(cell: dict) -> bytes:
    return "".join(cell.get("source", [])).encode("utf-8")


def assert_only_cell13_source_changed(orig_nb: dict, new_nb: dict, new_source: list[str]) -> None:
    orig_cells = orig_nb["cells"]
    new_cells = new_nb["cells"]
    if len(orig_cells) != len(new_cells):
        raise SystemExit("cell count mismatch after build")
    for i, (before, after) in enumerate(zip(orig_cells, new_cells)):
        if i == CELL_IDX:
            if before.get("source") == after.get("source"):
                raise SystemExit(f"cell {CELL_IDX} source unchanged")
            non_source_before = {k: v for k, v in before.items() if k != "source"}
            non_source_after = {k: v for k, v in after.items() if k != "source"}
            if non_source_before != non_source_after:
                raise SystemExit(f"cell {CELL_IDX} non-source fields changed")
            if after.get("source") != new_source:
                raise SystemExit(f"cell {CELL_IDX} source mismatch")
            continue
        if before != after:
            raise SystemExit(f"cell {i} changed unexpectedly")


def main() -> int:
    orig_nb = load_notebook(ENTRY_NB)
    cells = orig_nb.get("cells", [])
    if len(cells) <= CELL_IDX:
        raise SystemExit(f"{ENTRY_NB.name} has {len(cells)} cells; need index {CELL_IDX}")

    cell13 = cells[CELL_IDX]
    cell13_text = "".join(cell13.get("source", []))
    if MARKER not in cell13_text:
        raise SystemExit(f"cell {CELL_IDX} missing marker {MARKER!r}")

    if not R4_PY.is_file():
        compile(Path(__file__).read_text(encoding="utf-8"), str(Path(__file__)), "exec")
        print("waiting: r4.py absent; builder syntax OK")
        return 0

    overlay_bytes = R4_PY.read_bytes()
    combined_bytes = cell_source_bytes(cell13) + overlay_bytes
    combined_text = combined_bytes.decode("utf-8")
    compile(combined_text, str(CANDIDATE_NB), "exec")

    new_source = combined_text.splitlines(keepends=True)
    candidate = json.loads(json.dumps(orig_nb))
    candidate["cells"][CELL_IDX]["source"] = new_source

    assert_only_cell13_source_changed(orig_nb, candidate, new_source)

    serialized = json.dumps(candidate, ensure_ascii=False, indent=1) + "\n"
    CANDIDATE_NB.write_text(serialized, encoding="utf-8")

    reread = load_notebook(CANDIDATE_NB)
    assert_only_cell13_source_changed(orig_nb, reread, new_source)

    print(sha256_file(CANDIDATE_NB))
    return 0


if __name__ == "__main__":
    sys.exit(main())