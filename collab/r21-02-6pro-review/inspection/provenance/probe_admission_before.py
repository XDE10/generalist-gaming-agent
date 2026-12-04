"""Independent synthetic provenance negatives; files are empty test placeholders."""
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "review-fixes/asset_admission.py"
spec = importlib.util.spec_from_file_location("admission_probe", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def probe():
    rows = []
    def case(name, fn):
        try:
            fn()
        except module.AdmissionError as error:
            rows.append({"name": name, "expected": "reject", "observed": "reject", "error": str(error)})
        else:
            rows.append({"name": name, "expected": "reject", "observed": "accepted"})
    with tempfile.TemporaryDirectory(prefix="synthetic-admission-probe-") as tmp:
        root = Path(tmp)
        (root / "sample.png").write_bytes(b"")
        r = dict(asset_id="dev-001", source="synthetic_batch2:S37_prism_match3", relative_path="sample.png",
                 sha256="0"*64, approval_ref="synthetic-test", mechanism="match3")
        nested = dict(r, provenance={"original_asset": "synthetic_batch2:S24_gem_cascade"})
        case("nested_sealed_source_metadata", lambda: module.admit(nested, {r["asset_id"]: nested}, root))
        encoded = dict(r, source="https://example.invalid/%53%32%34_gem_cascade", mechanism="other")
        case("percent_encoded_sealed_source", lambda: module.admit(encoded, {r["asset_id"]: encoded}, root))
        fullwidth = dict(r, source="synthetic_batch2:Ｓ２４_gem_cascade", mechanism="other")
        case("nfkc_sealed_source", lambda: module.admit(fullwidth, {r["asset_id"]: fullwidth}, root))
        wrong_source = dict(r, source="synthetic_other", mechanism="MATCH-3")
        case("match3_spelling_bypass", lambda: module.admit(wrong_source, {r["asset_id"]: wrong_source}, root))
        case("archive_alias_duplicate", lambda: module.admit_archive_inventory(
            [{"name":"src/a.py"},{"name":"src/./a.py"}], {"src/a.py","src/./a.py"}))
        case("archive_fifo_member", lambda: module.admit_archive_inventory(
            [{"name":"special.py", "mode":stat.S_IFIFO | 0o600}], {"special.py"}))
        (root / "frame*.png").write_bytes(b"")
        glob_record = dict(r, relative_path="frame*.png")
        case("literal_glob_pattern_admitted", lambda: module.admit(glob_record, {r["asset_id"]:glob_record}, root))
    return rows

if __name__ == "__main__":
    result = {"source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "scope":"newly authored empty files and metadata only; no real assets read",
              "checks":probe()}
    (Path(__file__).parent / "admission_before.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
