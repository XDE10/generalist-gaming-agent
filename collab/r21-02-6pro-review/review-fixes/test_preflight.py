"""Independent synthetic negative controls; never opens sealed asset bytes."""
from __future__ import annotations

import ast
import json
import os
import stat
import tempfile
from pathlib import Path

from asset_admission import AdmissionError, admit, admit_archive_inventory
from source_audit import identity_branches


def main() -> dict:
    checks = []
    def rejected(name, fn):
        try:
            fn()
        except (AdmissionError, FileNotFoundError) as e:
            checks.append({"name": name, "passed": True, "reason": str(e)})
        else:
            checks.append({"name": name, "passed": False})
    # It is an executable identity router, not a string-only test: first verify
    # its output changes with game identity, then require the AST tripwire to fire.
    malicious = "def select(info):\n    identity = info.get('game_id')\n    return 'tap Space' if identity == 'invented_game' else 'hold ArrowLeft'\n"
    ns = {}
    exec(compile(malicious, "synthetic_router", "exec"), ns)
    varied = ns["select"]({"game_id": "invented_game"}) != ns["select"]({"game_id": "another"})
    findings = identity_branches(ast.parse(malicious))
    checks.append({"name": "identity_router_negative_control", "passed": varied and bool(findings), "findings": findings})
    with tempfile.TemporaryDirectory(prefix="r21-admission-") as tmp:
        base = Path(tmp)
        root = base / "approved"
        root.mkdir()
        # Empty dummy files: names model forbidden provenance. No game data exists.
        (root / "sample.png").write_bytes(b"")
        rec = dict(asset_id="dev-001", source="synthetic_batch2:S37_prism_match3",
                   relative_path="sample.png", sha256="0"*64, approval_ref="synthetic-test-approval", mechanism="match3")
        approved = {rec["asset_id"]: rec.copy()}
        checks.append({"name": "explicit_approved_synthetic_metadata", "passed": admit(rec, approved, root).name == "sample.png"})
        rejected("unlisted_identity", lambda: admit(rec, {}, root))
        for ident in ["synthetic_batch2:S24_gem_cascade", "S30", "forge_holdout_blindspot", "wild_holdout_primary", "replicated_holdout", "pulse"]:
            bad = dict(rec, source=ident)
            rejected("sealed_" + ident, lambda bad=bad: admit(bad, {bad["asset_id"]: bad}, root))
        outside = base / "outside.png"
        outside.write_bytes(b"")
        (root / "alias.png").symlink_to(outside)
        alias = dict(rec, relative_path="alias.png")
        rejected("cache_symlink_escape", lambda: admit(alias, {alias["asset_id"]: alias}, root))
        sealed_dir = base / "S24_gem_cascade"
        sealed_dir.mkdir()
        (sealed_dir / "frame.png").write_bytes(b"")
        (root / "renamed.png").symlink_to(sealed_dir / "frame.png")
        alias2 = dict(rec, relative_path="renamed.png")
        rejected("renamed_sealed_symlink", lambda: admit(alias2, {alias2["asset_id"]: alias2}, root))
        rejected("nested_zip", lambda: admit_archive_inventory([{"name":"nested.zip"}], {"nested.zip"}))
        rejected("archive_sealed_name", lambda: admit_archive_inventory([{"name":"frames/S24_gem_cascade.png"}], {"frames/S24_gem_cascade.png"}))
        rejected("archive_traversal", lambda: admit_archive_inventory([{"name":"../escape.py"}], {"../escape.py"}))
        rejected("archive_unlisted_file", lambda: admit_archive_inventory([{"name":"extra.py"}], {"allowed.py"}))
        nested = dict(rec, provenance={"original_asset": "synthetic_batch2:S24_gem_cascade"})
        rejected("nested_sealed_origin", lambda: admit(nested, {nested["asset_id"]: nested}, root))
        for origin in ("https://example.invalid/%53%32%34_gem_cascade", "synthetic_batch2:Ｓ２４_gem_cascade", "PuLsE"):
            encoded = dict(rec, source=origin, mechanism="other")
            rejected("encoded_or_case_sealed_origin_" + origin, lambda encoded=encoded: admit(encoded, {encoded["asset_id"]: encoded}, root))
        wrong_match3 = dict(rec, source="synthetic_other", mechanism="MATCH-3")
        rejected("match3_spelling_cannot_change_source_rule", lambda: admit(wrong_match3, {wrong_match3["asset_id"]: wrong_match3}, root))
        wrong_binding = dict(rec, mechanism="other")
        rejected("mechanism_bound_to_approval", lambda: admit(wrong_binding, approved, root))
        (root / "frame*.png").write_bytes(b"")
        pattern = dict(rec, relative_path="frame*.png")
        rejected("glob_path", lambda: admit(pattern, {pattern["asset_id"]:pattern}, root))
        for rel in ("../outside.png", "C:\\sample.png", "\\\\server\\share\\sample.png", "./sample.png", "sample.png."):
            alias_record = dict(rec, relative_path=rel)
            rejected("noncanonical_path_" + rel, lambda alias_record=alias_record: admit(alias_record, {alias_record["asset_id"]:alias_record}, root))
        os.link(root / "sample.png", root / "hardlink.png")
        linked = dict(rec, relative_path="hardlink.png")
        rejected("hardlink_alias", lambda: admit(linked, {linked["asset_id"]:linked}, root))
        for bad_name in ("src/./a.py", "src//a.py", "src/a.py.", "src\\a.py", "NUL.txt", "."):
            rejected("archive_alias_" + bad_name, lambda bad_name=bad_name: admit_archive_inventory([{"name":bad_name}], {bad_name}))
        rejected("archive_case_collision", lambda: admit_archive_inventory([{"name":"A.py"},{"name":"a.py"}], {"A.py","a.py"}))
        rejected("archive_fifo", lambda: admit_archive_inventory([{"name":"special.py","mode":stat.S_IFIFO | 0o600}], {"special.py"}))
        rejected("archive_symlink", lambda: admit_archive_inventory([{"name":"alias.py","mode":stat.S_IFLNK | 0o777}], {"alias.py"}))
        rejected("archive_missing_member", lambda: admit_archive_inventory([], {"needed.py"}))
        # S23/S31 are not sealed by the S24-S30 rule, and valid ordinary ZIP
        # file/directory metadata remains admissible after the negative fixes.
        admit_archive_inventory([{"name":"src/","mode":stat.S_IFDIR | 0o755},
                                 {"name":"src/S31_test.py","mode":stat.S_IFREG | 0o644}],
                                {"src/","src/S31_test.py"})
        checks.append({"name":"valid_archive_directory_and_nonsealed_boundary", "passed":True})
    return {"scope":"synthetic metadata and synthetic executable router only", "checks":checks,
            "passed":sum(bool(c["passed"]) for c in checks), "total":len(checks)}


if __name__ == "__main__":
    result = main()
    print(json.dumps(result, indent=2))
    raise SystemExit(result["passed"] != result["total"])
