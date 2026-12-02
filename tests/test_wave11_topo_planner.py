"""Wave 11 world mapping, bounded routing, and push deadlock regressions."""

from __future__ import annotations

import math
import time
import unittest

from src.game_compiler.topo_planner import NodeState, WorldTopoMap, is_push_deadlock


CELL_SIZE = 1 / 16
CENTERED_HERO = (0.5, 0.5)
UP = (0, -1)
DOWN = (0, 1)
LEFT = (-1, 0)
RIGHT = (1, 0)


def _screen_position(node: tuple[int, int]) -> tuple[float, float]:
    x, y = node
    return (x + 0.25) * CELL_SIZE, (y + 0.25) * CELL_SIZE


class WorldTopoMapTests(unittest.TestCase):
    def test_stationary_screen_hero_moves_with_world_camera_offset(self) -> None:
        world = WorldTopoMap(cell_size=CELL_SIZE)
        initial = world.observe_frame(CENTERED_HERO)
        east = world.observe_frame(CENTERED_HERO, (CELL_SIZE, 0), RIGHT)
        northeast = world.observe_frame(CENTERED_HERO, (0, -CELL_SIZE), UP)
        self.assertEqual(east, (initial[0] + 1, initial[1]))
        self.assertEqual(northeast, (east[0], east[1] - 1))
        self.assertEqual((world.cam_x, world.cam_y), (CELL_SIZE, -CELL_SIZE))
        self.assertEqual(world.observe_frame(CENTERED_HERO), northeast)
        self.assertEqual(world.current_node, northeast)
        self.assertEqual(set(world.nodes), {initial, east, northeast})
        self.assertEqual(world.nodes[initial].transitions[RIGHT], east)
        self.assertEqual(world.nodes[east].transitions[UP], northeast)
        world.mark_node(northeast, NodeState.GOAL)
        self.assertEqual(world.plan_next_direction(initial), RIGHT)
        self.assertEqual(world.plan_next_direction(east), UP)

    def test_motion_within_a_cell_does_not_block_its_exit(self) -> None:
        world = WorldTopoMap(cell_size=CELL_SIZE)
        start = world.observe_frame(CENTERED_HERO)
        east = start[0] + 1, start[1]
        world.mark_node(east, NodeState.GOAL)
        self.assertEqual(world.observe_frame(CENTERED_HERO, (CELL_SIZE / 2, 0), RIGHT), start)
        self.assertEqual(world.plan_next_direction(), RIGHT)
        self.assertEqual(world.observe_frame(CENTERED_HERO, (CELL_SIZE / 2, 0), RIGHT), east)
        self.assertEqual(world.nodes[start].transitions[RIGHT], east)

    def test_astar_replans_around_a_maze_after_a_reported_blocked_action(self) -> None:
        world = WorldTopoMap(cell_size=CELL_SIZE)
        start = (4, 4)
        goal = (7, 4)
        world.observe_frame(_screen_position(start))
        for node in ((5, 4), (6, 4), (4, 5), (4, 6), (5, 6), (6, 6), (7, 6), (7, 5)):
            world.mark_node(node, NodeState.FREE)
        for wall in ((5, 5), (6, 5)):
            world.mark_node(wall, NodeState.BLOCKED)
        world.mark_node(goal, NodeState.GOAL)

        self.assertEqual(world.plan_next_direction(), RIGHT)
        self.assertEqual(world.observe_frame(_screen_position(start), attempted_direction=RIGHT), start)
        steps = (
            (DOWN, (4, 5)),
            (DOWN, (4, 6)),
            (RIGHT, (5, 6)),
            (RIGHT, (6, 6)),
            (RIGHT, (7, 6)),
            (UP, (7, 5)),
            (UP, goal),
        )
        for direction, destination in steps:
            with self.subTest(destination=destination):
                self.assertEqual(world.plan_next_direction(), direction)
                self.assertEqual(world.observe_frame(_screen_position(destination), attempted_direction=direction), destination)
        self.assertEqual(world.current_node, goal)

    def test_frontier_exploration_probes_a_reachable_exit_again_after_state_bump(self) -> None:
        world = WorldTopoMap(cell_size=CELL_SIZE)
        start, frontier, exit_node = (4, 4), (5, 4), (5, 3)
        world.observe_frame(_screen_position(start))
        self.assertIsNone(world.plan_next_direction())

        world.mark_node(exit_node, NodeState.UNKNOWN)
        for wall in ((3, 4), (4, 3), (4, 5), (5, 5), (6, 4)):
            world.mark_node(wall, NodeState.BLOCKED)
        world.observe_frame(_screen_position(frontier), attempted_direction=RIGHT)
        world.observe_frame(_screen_position(start), attempted_direction=LEFT)

        self.assertEqual(world.plan_next_direction(), RIGHT)
        world.observe_frame(_screen_position(frontier), attempted_direction=RIGHT)
        self.assertEqual(world.plan_next_direction(), UP)
        world.observe_frame(_screen_position(frontier), attempted_direction=UP)
        self.assertIsNone(world.plan_next_direction())

        world.mark_node(frontier, NodeState.KEY_OR_SWITCH)
        previous_version = world.state_version
        world.bump_state_version()
        self.assertGreater(world.state_version, previous_version)
        self.assertEqual(world.nodes[frontier].state, NodeState.FREE)
        self.assertEqual(world.plan_next_direction(), UP)
        self.assertEqual(world.observe_frame(_screen_position(exit_node), attempted_direction=UP), exit_node)

    def test_eviction_removes_incoming_links_and_target_references(self) -> None:
        world = WorldTopoMap(cell_size=CELL_SIZE, max_nodes=3)
        start, shortcut = (4, 4), (8, 4)
        world.observe_frame(_screen_position(start))
        world.observe_frame(_screen_position(shortcut), attempted_direction=RIGHT)
        world.mark_node(shortcut, NodeState.GOAL)
        world.mark_node((4, 5), NodeState.FREE)
        world.mark_node(start, NodeState.FREE)
        self.assertEqual(world.plan_next_direction(start), RIGHT)

        world.mark_node((4, 6), NodeState.GOAL)
        self.assertNotIn(shortcut, world.nodes)
        self.assertFalse(world.nodes[start].transitions)
        self.assertEqual(world.plan_next_direction(start), DOWN)

    def test_search_respects_caller_budget_and_never_exceeds_512_expansions(self) -> None:
        world = WorldTopoMap(cell_size=CELL_SIZE, max_expansions=512)
        world.observe_frame(_screen_position((0, 0)))
        for x in range(521):
            world.mark_node((x, 0), NodeState.FREE)
            world.mark_node((x, -1), NodeState.BLOCKED)
            world.mark_node((x, 1), NodeState.BLOCKED)
        world.mark_node((-1, 0), NodeState.BLOCKED)
        world.mark_node((521, 0), NodeState.BLOCKED)
        world.mark_node((520, 0), NodeState.GOAL)

        self.assertIsNone(world.plan_next_direction())
        self.assertIsNone(world.plan_next_direction(max_expansions=1024))
        world.mark_node((20, 0), NodeState.KEY_OR_SWITCH)
        self.assertIsNone(world.plan_next_direction(max_expansions=3))
        self.assertEqual(world.plan_next_direction(), RIGHT)

    def test_5000_and_12000_observed_cells_stay_within_node_cap(self) -> None:
        world = WorldTopoMap(cell_size=CELL_SIZE, max_nodes=2048)
        initial = world.observe_frame(CENTERED_HERO)
        for step in range(1, 12000):
            node = world.observe_frame(CENTERED_HERO, (CELL_SIZE, 0), RIGHT)
            self.assertEqual(node, (initial[0] + step, initial[1]))
            self.assertLessEqual(len(world.nodes), 2048)
            if step == 4999:
                self.assertEqual(len(world.nodes), 2048)
        self.assertIn(node, world.nodes)
        self.assertNotIn(initial, world.nodes)

    def test_12000_frames_and_32_resets_clear_episode_state(self) -> None:
        world = WorldTopoMap(cell_size=CELL_SIZE, max_nodes=2048)
        initial = world.observe_frame(CENTERED_HERO)
        frame_count = 1
        for episode in range(32):
            if episode:
                self.assertEqual(world.observe_frame(CENTERED_HERO), initial)
                frame_count += 1
            world.mark_node((initial[0], initial[1] + 1), NodeState.GOAL)
            for _ in range(374):
                world.observe_frame(CENTERED_HERO, (CELL_SIZE, 0), RIGHT)
                frame_count += 1
            world.bump_state_version()
            self.assertEqual(len(world.nodes), 376)
            self.assertEqual((world.cam_x, world.cam_y), (374 * CELL_SIZE, 0))
            world.reset_game()
            self.assertFalse(world.nodes)
            self.assertIsNone(world.current_node)
            self.assertEqual(world.state_version, 0)
            self.assertEqual((world.cam_x, world.cam_y), (0, 0))
            self.assertIsNone(world.plan_next_direction())
        self.assertEqual(frame_count, 12_000)

    def test_cpu_planner_p95_under_two_ms(self) -> None:
        world = WorldTopoMap(cell_size=CELL_SIZE, max_expansions=512)
        for x in range(448):
            world.mark_node((x, 0), NodeState.FREE)
        world.mark_node((448, 0), NodeState.GOAL)
        for x in range(128, 136):
            self.assertEqual(world.plan_next_direction((x, 0)), RIGHT)

        samples_ms = []
        for x in range(128):
            start = (x, 0)
            start_ns = time.perf_counter_ns()
            direction = world.plan_next_direction(start)
            samples_ms.append((time.perf_counter_ns() - start_ns) / 1_000_000)
            self.assertEqual(direction, RIGHT)
        p95 = sorted(samples_ms)[math.ceil(0.95 * len(samples_ms)) - 1]
        self.assertLess(p95, 2.0, f"CPU planner p95 was {p95:.3f} ms")
        print(f"\nCPU planner p95 {p95:.3f} ms across {len(samples_ms)} routes")


class PushDeadlockTests(unittest.TestCase):
    def test_push_into_a_corner_is_dead_unless_the_destination_is_a_goal(self) -> None:
        walls = {(1, -1), (2, 0)}
        self.assertTrue(is_push_deadlock(walls, set(), (0, 0), RIGHT))
        self.assertTrue(is_push_deadlock(walls, {(0, 0)}, (0, 0), RIGHT))
        self.assertFalse(is_push_deadlock(walls, {(1, 0)}, (0, 0), RIGHT))

    def test_wall_run_requires_end_caps_and_no_goal_on_the_reachable_line(self) -> None:
        walls = {(x, -1) for x in range(5)} | {(-1, 0), (5, 0)}
        self.assertTrue(is_push_deadlock(walls, {(2, 1), (7, 0)}, (1, 0), RIGHT))
        self.assertFalse(is_push_deadlock(walls, {(3, 0)}, (1, 0), RIGHT))
        self.assertFalse(is_push_deadlock(walls - {(5, 0)}, {(6, 1)}, (1, 0), RIGHT))
        self.assertFalse(is_push_deadlock(walls - {(3, -1)}, {(3, 1)}, (1, 0), RIGHT))

    def test_two_by_two_freeze_uses_the_box_positions_after_the_push(self) -> None:
        self.assertTrue(is_push_deadlock({(2, 1)}, set(), (0, 0), RIGHT, boxes={(2, 0), (1, 1)}))
        boxes = {(2, 0), (1, 1), (2, 1)}
        self.assertTrue(is_push_deadlock(set(), set(), (0, 0), RIGHT, boxes=boxes))
        self.assertTrue(is_push_deadlock(set(), {(1, 0)}, (0, 0), RIGHT, boxes=boxes))
        self.assertFalse(is_push_deadlock(set(), boxes | {(1, 0)}, (0, 0), RIGHT, boxes=boxes))
        self.assertFalse(is_push_deadlock(set(), set(), (0, 0), RIGHT, boxes=boxes - {(2, 1)}))
        self.assertFalse(is_push_deadlock(set(), set(), (0, 0), RIGHT, boxes={(0, 0), (0, 1), (1, 1)}))


if __name__ == "__main__":
    unittest.main()
