"""Unit tests for Wave 18 three-mechanism source teacher adapters and dual-shard suite."""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from src.game_forge import provenance
from src.game_forge import source_teacher as teacher
from src.game_forge.provenance import SourceGraph, SourceNode, SplitAssignment
from src.game_forge.source_teacher_adapters import (
    FAMILIES,
    STUDENT_FILE,
    TRUTH_FILE,
    KinematicChargeJumpTeacherAdapter,
    PointerTarget,
    PointerTransactionTeacherAdapter,
    _KinematicSource,
    _PointerSource,
    _fixture_trial,
    build_mechanism_student_window,
    run_three_mechanism_upper_bound_suite,
)


def _hex64(tag: str) -> str:
    import hashlib
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _locked_source_graph(trials_by_family: dict) -> tuple[SourceGraph, SplitAssignment]:
    nodes = {}
    family_components = {}
    by_entry = {}
    for fam_idx, family in enumerate(FAMILIES):
        for idx, trial in enumerate(trials_by_family[family]):
            entry_id = f"entry:{family}:{idx}"
            comp_id = _hex64(f"comp:{family}:{idx}")
            js_hash = _hex64(f"js:{family}:{idx}")
            html_hash = _hex64(f"html:{family}:{idx}")
            file_hashes = ((f"{family}_{idx}/index.html", html_hash), (f"{family}_{idx}/game.js", js_hash))
            nodes[entry_id] = SourceNode(
                entry_id=entry_id,
                upstream_url=f"https://example.invalid/{family}/{idx}",
                revision=f"rev-{fam_idx}-{idx}",
                runtime_tree_sha256=provenance._sha(provenance._canonical_json(file_hashes)),
                entry_sha256=html_hash,
                identity_cluster=f"cluster:{family}:{idx}",
                engine_lineage=f"lineage:{family}:{idx}",
                template_lineage=f"template:{family}:{idx}",
                mechanics=(family,),
                license_id="MIT",
                adapter_sha256=_hex64(f"adapter:{family}"),
                clock_contract_sha256=_hex64("clock:v1"),
                normalization_sha256=_hex64(f"norm:{family}"),
                entry_path=f"{family}_{idx}/index.html",
                file_sha256=file_hashes,
                js_sha256=(js_hash,),
                html_sha256=(html_hash,),
                css_sha256=(),
                asset_sha256=(),
                family_asset_sha256=(),
                js_shingles=(frozenset({(family, str(idx), "tok")}),),
                upstream_ancestors=(),
            )
            family_components[entry_id] = comp_id
            by_entry[entry_id] = "train" if idx == 0 else "val_unseen_family"
            trials_by_family[family][idx] = replace(trial, source_entry=entry_id)
    graph = SourceGraph(nodes=nodes, edges=(), family_components=family_components)
    assignment = SplitAssignment(by_entry=by_entry)
    return graph, assignment


class _fixture_ctx:
    def __init__(self, obj):
        self._obj = obj

    def __enter__(self):
        return self._obj

    def __exit__(self, *exc):
        return False


class MechanismAdapterUnitTests(unittest.TestCase):
    def test_kinematic_charge_jump_programs_and_mechanism_labels(self):
        adapter = KinematicChargeJumpTeacherAdapter()
        trial = _fixture_trial("kinematic_charge_jump", 0)
        programs = adapter.named_programs(trial.checkpoint.state)
        self.assertEqual(set(programs), {"hold_release_charge", "run_and_jump"})

        batch = adapter.collect_recoveries(trial.checkpoint, horizons=(1, 4, 12, 40))
        self.assertEqual(batch.label_integrity["paired_records"], batch.label_integrity["total_records"])
        self.assertGreater(batch.label_integrity["total_records"], 0)
        self.assertEqual(batch.label_integrity["checkpoints_verified"], batch.label_integrity["checkpoints_total"])
        self.assertEqual(batch.label_integrity["receipts_verified"], batch.label_integrity["receipts_total"])

        charge_rows = [
            row for row in batch.records
            if row.get("mechanism") == "hold_release_charge" and row["horizon_frames"] == 40
        ]
        self.assertEqual(len(charge_rows), 1)
        labels = charge_rows[0]["mechanism_labels"]
        self.assertEqual(labels["kind"], "hold_release_charge")
        self.assertIn("charge", labels)
        self.assertTrue(labels["charge"]["zero_translation"])
        self.assertGreaterEqual(labels["charge"]["observed_hold_frames"], 1)
        self.assertGreater(charge_rows[0]["delta_raw_score"], 0)

        # Not grounded or not playing yields no legal named programs.
        airborne = replace(
            trial.checkpoint.state,
            replay_state={
                **trial.checkpoint.state.replay_state,
                "source": {**trial.checkpoint.state.replay_state["source"], "grounded": False},
            },
        )
        self.assertEqual(adapter.named_programs(airborne), {})
        gameover = replace(trial.checkpoint.state, phase="gameover")
        self.assertEqual(adapter.named_programs(gameover), {})

    def test_pointer_transaction_target_bounds_and_spend_once_labels(self):
        target = PointerTarget(instance_id=3, x=0.5, y=0.4, dx=0.05, frame=10, expires=20)
        self.assertIsNone(target.point_at(9))
        self.assertIsNotNone(target.point_at(10))
        self.assertIsNone(target.point_at(20))
        self.assertIsNone(PointerTarget(1, 0.93, 0.4, 0.05, 0, 10).point_at(2))

        adapter = PointerTransactionTeacherAdapter()
        trial = _fixture_trial("pointer_transaction", 1)
        programs = adapter.named_programs(trial.checkpoint.state)
        self.assertEqual(set(programs), {"pointer_transaction", "select"})

        batch = adapter.collect_recoveries(trial.checkpoint, horizons=(1, 4, 12, 40))
        self.assertEqual(batch.label_integrity["paired_records"], batch.label_integrity["total_records"])
        tx_rows = [
            row for row in batch.records
            if row.get("mechanism") == "pointer_transaction" and row["horizon_frames"] == 40
        ]
        self.assertEqual(len(tx_rows), 1)
        stages = tx_rows[0]["mechanism_labels"]["stages"]
        self.assertIn("select", stages)
        self.assertIn("place", stages)
        self.assertEqual(stages["spend_once"], stages["place"])
        self.assertGreater(stages["place"], stages["select"])
        self.assertEqual(tx_rows[0]["delta_raw_score"], 1)

        broke = replace(
            trial.checkpoint.state,
            replay_state={
                **trial.checkpoint.state.replay_state,
                "source": {**trial.checkpoint.state.replay_state["source"], "balance": 0},
            },
        )
        self.assertEqual(adapter.named_programs(broke), {})

    def test_extra_render_rng_breaks_replay_integrity(self):
        adapter = KinematicChargeJumpTeacherAdapter(
            lambda seed: _fixture_ctx(_KinematicSource(seed, extra_render_rng=True))
        )
        trial = _fixture_trial("kinematic_charge_jump", 2)
        batch = adapter.collect_recoveries(trial.checkpoint, horizons=(1, 4, 12))
        self.assertLess(batch.label_integrity["paired_records"], batch.label_integrity["total_records"])

    def test_observe_privileged_enforces_lockstep_stamp_and_rng(self):
        adapter = PointerTransactionTeacherAdapter()
        engine = _PointerSource(0)
        state = engine.state()
        valid_stamp = {
            "sample_phase": "pre",
            "document_epoch": 1,
            "episode_frame": state.frame,
            "phase": state.phase,
            "score": state.score,
            "rng": state.rng,
        }
        observed = asyncio.run(adapter.observe_privileged(engine, valid_stamp))
        self.assertEqual(observed.digest, state.digest)

        bad_stamp = {**valid_stamp, "episode_frame": state.frame + 1}
        with self.assertRaises(ValueError):
            asyncio.run(adapter.observe_privileged(engine, bad_stamp))

        with self.assertRaises(ValueError):
            asyncio.run(adapter.observe_privileged(object(), valid_stamp))

    def test_build_mechanism_student_window_extracts_candidates_and_validates_anchor(self):
        engine = _KinematicSource(0)
        frame = engine.public_frame()
        wid = uuid5(NAMESPACE_URL, "test/window/1").hex
        sid = uuid5(NAMESPACE_URL, "test/sample/1").hex
        window = build_mechanism_student_window(
            wid, sid, [frame], anchor_frame=frame.frame, viewport_wh=(96, 72), fps=20,
            official_control_text=engine.controls,
        )
        public = teacher.student_model_input(window)
        self.assertGreaterEqual(len(public["candidate_geometry"]), 2)
        self.assertEqual(public["frame_offsets"], [0])

        with self.assertRaises(ValueError):
            build_mechanism_student_window(
                wid, sid, [frame], anchor_frame=frame.frame + 1, viewport_wh=(96, 72), fps=20,
            )


class ThreeMechanismSuiteTests(unittest.TestCase):
    def test_cpu_fixture_suite_is_deterministic_and_stays_no_go(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            res1 = run_three_mechanism_upper_bound_suite(tmp1, seeds=(0, 1), workers=1)
            res2 = run_three_mechanism_upper_bound_suite(tmp2, seeds=(0, 1), workers=3)

            self.assertEqual(res1["rows"], len(FAMILIES) * 2)
            self.assertEqual(res1["evidence_scope"], "cpu_fixtures")
            self.assertTrue(res1["student_is_reference"])
            self.assertTrue(res1["rng_verified"])
            # Only 2 seeds (< 20 gate) and cpu_fixtures => NO_GO.
            self.assertFalse(res1["score_gate_passed"])
            self.assertEqual(res1["decision"], "NO_GO")
            self.assertFalse(res1["continue_collection"])

            for fname in (STUDENT_FILE, TRUTH_FILE):
                b1 = (Path(tmp1) / fname).read_bytes()
                b2 = (Path(tmp2) / fname).read_bytes()
                self.assertEqual(b1, b2)
                lines = b1.decode("utf-8").splitlines()
                self.assertEqual(len(lines), len(FAMILIES) * 2)
                parsed = [json.loads(line) for line in lines]
                self.assertEqual(len(parsed), len(FAMILIES) * 2)

            for fam in ("kinematic_charge_jump", "pointer_transaction"):
                scores = res1["families"][fam]["scores"]
                self.assertGreater(scores["O1"], scores["B"])
                self.assertGreaterEqual(scores["O2"], scores["O1"])

    def test_cpu_fixture_20_seeds_passes_score_gate_but_still_no_go(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = run_three_mechanism_upper_bound_suite(tmp, seeds=tuple(range(20)), workers=3)
            self.assertEqual(res["rows"], len(FAMILIES) * 20)
            self.assertTrue(res["rng_verified"])
            self.assertTrue(res["score_gate_passed"])
            self.assertEqual(res["evidence_scope"], "cpu_fixtures")
            # CPU fixtures alone never authorize GO without locked source provenance.
            self.assertEqual(res["decision"], "NO_GO")
            self.assertFalse(res["continue_collection"])

    def test_locked_provenance_suite_validates_disjoint_splits_and_blocks_leakage(self):
        trials = {fam: [_fixture_trial(fam, seed) for seed in (0, 1)] for fam in FAMILIES}
        graph, assignment = _locked_source_graph(trials)
        with tempfile.TemporaryDirectory() as tmp:
            result = run_three_mechanism_upper_bound_suite(
                tmp,
                trials=trials,
                source_graph=graph,
                split_assignment=assignment,
                workers=2,
            )
            self.assertEqual(result["evidence_scope"], "locked_sources")
            self.assertTrue(result["rng_verified"])
            self.assertEqual(result["rows"], len(FAMILIES) * 2)
            # Only 2 trials per family -> score_gate and >=200 replay audit keep decision NO_GO.
            self.assertEqual(result["decision"], "NO_GO")

        # Sharing a family_component_id across train and val_unseen_family must fail leakage audit.
        leaked_components = dict(graph.family_components)
        leaked_components["entry:timing_window:1"] = leaked_components["entry:timing_window:0"]
        leaked_graph = replace(graph, family_components=leaked_components)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "leakage"):
            run_three_mechanism_upper_bound_suite(
                tmp,
                trials=trials,
                source_graph=leaked_graph,
                split_assignment=assignment,
                workers=1,
            )

    def test_invalid_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_three_mechanism_upper_bound_suite(tmp, seeds=(0, 0))
            with self.assertRaises(ValueError):
                run_three_mechanism_upper_bound_suite(tmp, seeds=(0,), workers=0)


if __name__ == "__main__":
    unittest.main()
