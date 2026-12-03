"""CPU counterexamples for strict source-family and training-window isolation."""
from __future__ import annotations

import unittest
from dataclasses import fields, replace
from hashlib import sha256

from src.game_forge.provenance import (
    SourceProvenance,
    SplitAssignment,
    assign_grouped_splits,
    build_source_graph,
    validate_no_leakage,
)
from src.game_forge.wild_corpus import validate_grouped_splits


TRAIN = "train"
VAL = "val_unseen_family"
HOLDOUT = "wild_holdout"
SHELL = '<!doctype html><canvas></canvas><script src="logic.js"></script>'
LOOP = """
function advance(world, limit) {
    for (let index = 0; index < world.length; index++) {
        const actor = world[index];
        actor.position += actor.velocity;
        if (actor.position >= limit) {
            actor.velocity = -actor.velocity;
            actor.position = limit;
        }
    }
    return world.filter(actor => actor.active);
}
"""
EVENTS = """
document.addEventListener('pointerdown', event => {
    const node = document.createElement('button');
    node.textContent = JSON.stringify({x: event.clientX, y: event.clientY});
    document.body.appendChild(node);
}, {once: true});
"""
BOARD = """
class Board {
    #cells = new Map();
    get size() { return this.#cells.size; }
    *[Symbol.iterator]() { yield* this.#cells.entries(); }
    clear() { this.#cells.clear(); }
}
"""


def _digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _entry(key, js=LOOP, *, shell=SHELL, **overrides):
    return {
        "entry_id": key,
        "upstream_url": f"https://example.invalid/{key}",
        "revision": f"revision-{key}",
        "identity_cluster": f"identity-{key}",
        "engine_lineage": "browser-canvas",
        "template_lineage": f"template-{key}",
        "mechanics": ("pointer",),
        "license_id": "MIT",
        "adapter_sha256": _digest("adapter"),
        "clock_contract_sha256": _digest("clock"),
        "normalization_sha256": _digest("normalization"),
        "entry_path": "index.html",
        "files": {"index.html": shell, "logic.js": js},
        **overrides,
    }


def _cross_split(graph, **kwargs):
    return validate_no_leakage(graph, SplitAssignment(by_entry={"left": TRAIN, "right": VAL}), **kwargs)


def _independent_pair():
    return build_source_graph([_entry("left"), _entry("right", EVENTS)])


def _window(entry_id, split, **overrides):
    return {
        "entry_id": entry_id,
        "window_id": f"window-{entry_id}",
        "episode_id": f"episode-{entry_id}",
        "split": split,
        **overrides,
    }


class ProvenanceAndLeakageTests(unittest.TestCase):
    def test_same_template_survives_renamed_entry_and_changed_source_hashes(self):
        graph = build_source_graph([
            _entry("left", template_lineage="shared-builder"),
            _entry("right", EVENTS, shell=SHELL.replace("<canvas>", "<canvas width=320>"),
                   template_lineage="shared-builder"),
        ])

        left, right = graph.nodes["left"], graph.nodes["right"]
        self.assertNotEqual(left.runtime_tree_sha256, right.runtime_tree_sha256)
        self.assertNotEqual(left.js_sha256, right.js_sha256)
        self.assertEqual(graph.family_components["left"], graph.family_components["right"])
        report = _cross_split(graph)
        self.assertFalse(report.passed)
        self.assertIn("template_lineage", "\n".join(report.violations))

    def test_same_js_with_different_html_css_and_assets_stays_in_one_component(self):
        left = _entry("left")
        right = _entry("right", shell=SHELL.replace("<canvas>", "<canvas height=480>"))
        left["files"].update({"style.css": "canvas {color: red}", "tile.png": b"red tile"})
        right["files"].update({"style.css": "canvas {color: blue}", "tile.png": b"blue tile"})
        graph = build_source_graph([left, right])

        self.assertNotEqual(graph.nodes["left"].html_sha256, graph.nodes["right"].html_sha256)
        self.assertEqual(graph.nodes["left"].js_sha256, graph.nodes["right"].js_sha256)
        self.assertNotEqual(graph.nodes["left"].css_sha256, graph.nodes["right"].css_sha256)
        self.assertNotEqual(graph.nodes["left"].asset_sha256, graph.nodes["right"].asset_sha256)
        self.assertNotEqual(graph.nodes["left"].runtime_tree_sha256, graph.nodes["right"].runtime_tree_sha256)
        self.assertEqual(graph.family_components["left"], graph.family_components["right"])
        report = _cross_split(graph)
        self.assertFalse(report.passed)
        self.assertIn("shared_js", "\n".join(report.violations))

    def test_identical_html_shell_with_swapped_js_can_cross_splits(self):
        graph = _independent_pair()

        self.assertEqual(graph.nodes["left"].html_sha256, graph.nodes["right"].html_sha256)
        self.assertNotEqual(graph.nodes["left"].js_sha256, graph.nodes["right"].js_sha256)
        self.assertNotEqual(graph.family_components["left"], graph.family_components["right"])
        self.assertTrue(_cross_split(graph).passed)

    def test_inline_logic_is_separate_from_html_shell(self):
        shell = '<!doctype html><canvas></canvas><script>{}</script>'
        graph = build_source_graph([
            _entry("left", files={"index.html": shell.format(LOOP)}),
            _entry("right", files={"index.html": shell.format(EVENTS)}),
        ])

        self.assertEqual(graph.nodes["left"].html_sha256, graph.nodes["right"].html_sha256)
        self.assertNotEqual(graph.nodes["left"].js_sha256, graph.nodes["right"].js_sha256)
        self.assertTrue(_cross_split(graph).passed)

    def test_near_clone_is_detected_after_renaming_locals_and_perturbing_logic(self):
        clone = """
// Renamed locals and an additional boundary adjustment.
function step(entities, edge) {
    for (let i = 0; i < entities.length; i++) {
        const entity = entities[i];
        entity.position += entity.velocity;
        if (entity.position >= edge) {
            entity.velocity = -entity.velocity;
            entity.position = edge - 1;
        }
    }
    return entities.filter(entity => entity.active);
}
"""
        graph = build_source_graph([
            _entry("left"), _entry("right", clone),
        ])

        self.assertNotEqual(graph.nodes["left"].js_sha256, graph.nodes["right"].js_sha256)
        self.assertEqual(graph.family_components["left"], graph.family_components["right"])
        report = _cross_split(graph)
        self.assertFalse(report.passed)
        self.assertIn("js_shingle", "\n".join(report.violations))

    def test_shared_engine_dependency_does_not_make_a_source_family(self):
        entries = [_entry("left"), _entry("right", EVENTS)]
        for entry in entries:
            entry["engine_dependencies"] = ("utility.js",)
            entry["files"]["utility.js"] = "export const noop = () => {};"
            entry["files"]["index.html"] += '<script src="utility.js"></script>'

        graph = build_source_graph(entries)

        self.assertNotEqual(graph.family_components["left"], graph.family_components["right"])
        self.assertTrue(_cross_split(graph).passed)

    def test_declared_core_asset_connects_different_runtime_trees(self):
        entries = [_entry("left"), _entry("right", EVENTS)]
        for entry, path in zip(entries, ("map.bin", "renamed-level.bin")):
            entry["family_assets"] = (path,)
            entry["files"][path] = b"copied level with distinct geometry"

        graph = build_source_graph(entries)
        self.assertEqual(graph.family_components["left"], graph.family_components["right"])
        self.assertFalse(_cross_split(graph).passed)

    def test_fork_ancestry_connects_entries_even_after_code_diverges(self):
        left = _entry("left")
        right = _entry("right", EVENTS, upstream_ancestors=(left["upstream_url"],))
        graph = build_source_graph([left, right])

        self.assertEqual(graph.family_components["left"], graph.family_components["right"])
        self.assertFalse(_cross_split(graph).passed)

    def test_unknown_empty_or_malformed_hashes_are_rejected(self):
        for value in (None, "unknown", "", "f" * 63, "z" * 64):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "adapter_sha256"):
                build_source_graph([_entry("left", adapter_sha256=value)])

    def test_missing_calibration_hash_is_rejected(self):
        entry = _entry("left")
        del entry["normalization_sha256"]

        with self.assertRaisesRegex(ValueError, "normalization_sha256"):
            build_source_graph([entry])

    def test_well_formed_but_incorrect_source_hash_is_rejected(self):
        for field in ("entry_sha256", "runtime_tree_sha256"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                build_source_graph([_entry("left", **{field: _digest("the wrong bytes")})])

    def test_unresolved_script_dependency_is_rejected(self):
        with self.assertRaisesRegex(ValueError, r"logic\.js"):
            build_source_graph([_entry("left", files={"index.html": SHELL})])

    def test_static_module_and_stylesheet_dependencies_must_be_pinned(self):
        files = {
            "index.html": SHELL.replace("<script ", '<link rel="stylesheet" href="ui/layout.css"><script type="module" '),
            "logic.js": 'import {update} from "./lib/step.js"; update();',
            "lib/step.js": "export const update = () => 1;",
            "ui/layout.css": "canvas { background: url(../media/palette.png); }",
            "media/palette.png": b"opaque test asset bytes",
        }
        self.assertTrue(build_source_graph([_entry("left", files=files)]).nodes["left"].asset_sha256)
        for dependency in ("lib/step.js", "media/palette.png"):
            incomplete = {path: data for path, data in files.items() if path != dependency}
            with self.subTest(dependency=dependency), self.assertRaisesRegex(ValueError, dependency):
                build_source_graph([_entry("left", files=incomplete)])

    def test_strict_audit_rejects_an_inconsistent_frozen_tree_hash(self):
        graph = build_source_graph([_entry("left")])
        forged = replace(graph.nodes["left"], runtime_tree_sha256=_digest("different runtime"))
        report = validate_no_leakage(replace(graph, nodes={"left": forged}), SplitAssignment({"left": TRAIN}))
        self.assertFalse(report.passed)
        self.assertIn("runtime file hashes", "\n".join(report.violations))

    def test_missing_source_or_invalid_split_in_assignment_is_rejected(self):
        graph = _independent_pair()
        for by_entry in ({"left": TRAIN}, {"left": TRAIN, "right": "val"},
                         {"left": TRAIN, "right": VAL, "absent": HOLDOUT}):
            with self.subTest(by_entry=by_entry):
                self.assertFalse(validate_no_leakage(graph, SplitAssignment(by_entry=by_entry)).passed)

    def test_shared_window_provenance_crossing_splits_is_rejected(self):
        graph = _independent_pair()
        self.assertTrue(_cross_split(graph).passed)
        for field, value in (
            ("episode_id", "shared-episode"),
            ("checkpoint_id", "shared-checkpoint"),
            ("replay_prefix_sha256", _digest("replay prefix")),
            ("counterfactual_group_id", "shared-branch-point"),
        ):
            with self.subTest(field=field):
                windows = [_window("left", TRAIN, **{field: value}), _window("right", VAL, **{field: value})]
                report = _cross_split(graph, windows=windows)
                self.assertFalse(report.passed)
                self.assertIn(field, "\n".join(report.violations))

    def test_explicit_window_links_cannot_cross_entry_or_split_boundaries(self):
        graph = _independent_pair()
        self.assertTrue(_cross_split(graph).passed)
        for field in ("adjacent_window_ids", "counterfactual_sibling_ids"):
            with self.subTest(field=field):
                windows = [_window("left", TRAIN, **{field: ["window-right"]}), _window("right", VAL)]
                self.assertFalse(_cross_split(graph, windows=windows).passed)

    def test_window_cannot_override_its_source_split(self):
        graph = build_source_graph([_entry("left")])
        assignment = SplitAssignment(by_entry={"left": TRAIN})

        self.assertFalse(validate_no_leakage(graph, assignment, windows=[_window("left", VAL)]).passed)

    def test_private_field_canary_detects_nested_student_fields(self):
        graph = build_source_graph([_entry("left")])
        assignment = SplitAssignment(by_entry={"left": TRAIN})
        clean = _window("left", TRAIN, student_features={"pixels": [1, 2]})
        self.assertTrue(validate_no_leakage(graph, assignment, windows=[clean]).passed)
        for field in ("game_id", "title", "path", "source_path", "dom_state"):
            with self.subTest(field=field):
                tainted = _window("left", TRAIN, student_features={"pixels": [1, 2], "facts": [{field: "canary"}]})
                report = validate_no_leakage(graph, assignment, windows=[tainted])
                self.assertFalse(report.passed)
                self.assertIn(field, "\n".join(report.violations))

    def test_private_metadata_canary_keeps_projected_student_input_equal(self):
        graph = build_source_graph([_entry("left")])
        assignment = SplitAssignment(by_entry={"left": TRAIN})
        base = _window("left", TRAIN, student_features={"pixels": [1, 2]},
                       student_features_canary={"pixels": [1, 2]})
        changed = {**base, "student_features_canary": {"pixels": [2, 1]}}

        self.assertTrue(validate_no_leakage(graph, assignment, windows=[base]).passed)
        self.assertFalse(validate_no_leakage(graph, assignment, windows=[changed]).passed)

    def test_clean_grouped_assignment_is_reproducible_and_freezes_manifest(self):
        entries = [_entry("left"), _entry("left-reskin"), _entry("right", EVENTS), _entry("third", BOARD)]
        graph = build_source_graph(entries)
        assignment = assign_grouped_splits(graph, ratios=(1, 1, 1), seed=17)
        reordered = build_source_graph(reversed(entries))

        self.assertEqual(assignment, assign_grouped_splits(graph, ratios=(1, 1, 1), seed=17))
        self.assertEqual(assignment, assign_grouped_splits(reordered, ratios=(1, 1, 1), seed=17))
        self.assertEqual(set(assignment.by_entry.values()), {TRAIN, VAL, HOLDOUT})
        self.assertEqual(assignment.by_entry["left"], assignment.by_entry["left-reskin"])
        split = assignment.by_entry["left"]
        windows = [
            _window("left", split, episode_id="same-episode", counterfactual_group_id="branch",
                    adjacent_window_ids=["window-left-reskin"]),
            _window("left-reskin", split, episode_id="same-episode", counterfactual_group_id="branch"),
        ]
        self.assertTrue(validate_no_leakage(graph, assignment, windows=windows).passed)

        manifest = assignment.manifest(graph)
        self.assertEqual(tuple(field.name for field in fields(SourceProvenance)), (
            "entry_id", "upstream_url", "revision", "runtime_tree_sha256", "entry_sha256",
            "identity_cluster", "engine_lineage", "template_lineage", "mechanics", "license_id",
            "adapter_sha256", "clock_contract_sha256", "normalization_sha256", "family_component_id", "split",
        ))
        self.assertEqual({row.entry_id for row in manifest}, set(graph.nodes))
        self.assertTrue(all(row.split == assignment.by_entry[row.entry_id] for row in manifest))
        self.assertTrue(all(row.family_component_id == graph.family_components[row.entry_id] for row in manifest))

    def test_strict_wild_validator_preserves_legacy_default_and_checks_new_rows(self):
        legacy_rows = [{"request_id": "historical-sample"}]
        self.assertIs(validate_grouped_splits(legacy_rows), None)
        with self.assertRaises(ValueError):
            validate_grouped_splits(legacy_rows, strict=True)

        left = {"provenance": _entry("left"), "split_hint": TRAIN, "student_features": {"pixels": [1]}}
        clean = {"provenance": _entry("right", EVENTS), "split_hint": VAL}
        self.assertIs(validate_grouped_splits(iter([left, clean]), strict=True), None)

        leaking = {**clean, "provenance": _entry("right")}
        with self.assertRaises(ValueError):
            validate_grouped_splits(iter([left, leaking]), strict=True)
        with self.assertRaisesRegex(ValueError, "title"):
            validate_grouped_splits([{**left, "student_features": {"title": "private"}}], strict=True)
        neighboring_rows = [
            {**left, "window": {"window_id": "earlier", "episode_id": "shared-episode"}},
            {**clean, "window": {"window_id": "later", "episode_id": "shared-episode"}},
        ]
        with self.assertRaisesRegex(ValueError, "episode_id"):
            validate_grouped_splits(neighboring_rows, strict=True)
