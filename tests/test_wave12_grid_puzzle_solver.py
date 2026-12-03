"""Deterministic correctness and CPU latency checks for the grid planners."""

import random
import unittest
from dataclasses import FrozenInstanceError
from math import ceil
from time import perf_counter_ns

from src.game_compiler.grid_puzzle_solver import (
    BoundedSlidePlanner,
    CyclicRotationPlanner,
    MatchSwapPlanner,
    RotationPlan,
    SlideMove,
    SwapMove,
)


GOAL_3 = ((1, 2, 3), (4, 5, 6), (7, 8, 0))
GOAL_4 = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 0))
OFFSETS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def move_blank(grid, direction):
    row, col = next(
        (row, tiles.index(0)) for row, tiles in enumerate(grid) if 0 in tiles
    )
    dr, dc = OFFSETS[direction]
    new_row, new_col = row + dr, col + dc
    if not (0 <= new_row < len(grid) and 0 <= new_col < len(grid[0])):
        raise ValueError(f"Illegal blank move {direction} from {(row, col)}")
    updated = [list(tiles) for tiles in grid]
    updated[row][col], updated[new_row][new_col] = updated[new_row][new_col], 0
    return tuple(map(tuple, updated))


def scramble(goal, directions):
    grid = goal
    for direction in directions:
        grid = move_blank(grid, direction)
    return grid


class BoundedSlidePlannerTests(unittest.TestCase):
    def test_solved_returns_none(self):
        planner = BoundedSlidePlanner()
        self.assertIsNone(planner.next_move(GOAL_3))
        self.assertIsNone(planner.next_move(GOAL_4))

    def test_solves_three_by_three_and_reports_remaining_path(self):
        planner = BoundedSlidePlanner()
        grid = scramble(GOAL_3, ("up", "left", "up", "left", "down", "right"))
        for remaining in range(6, 0, -1):
            move = planner.next_move(grid)
            self.assertIsInstance(move, SlideMove)
            self.assertEqual(move.solved_path_len, remaining)
            self.assertLess(move.heuristic_after, move.heuristic_before)
            self.assertLessEqual(move.expansions, 512)
            grid = move_blank(grid, move.direction)
        self.assertEqual(grid, GOAL_3)

    def test_solves_six_to_twelve_move_four_by_four_scrambles(self):
        directions = (
            "up", "left", "up", "left", "up", "right",
            "right", "down", "left", "up", "right", "down",
        )
        for depth in (6, 9, 12):
            with self.subTest(depth=depth):
                planner = BoundedSlidePlanner()
                grid = scramble(GOAL_4, directions[:depth])
                visited = {grid}
                for _ in range(depth):
                    move = planner.next_move(grid)
                    self.assertIsInstance(move, SlideMove)
                    self.assertLessEqual(move.expansions, 512)
                    self.assertLess(move.heuristic_after, move.heuristic_before)
                    grid = move_blank(grid, move.direction)
                    self.assertNotIn(grid, visited)
                    visited.add(grid)
                self.assertEqual(grid, GOAL_4)
                self.assertIsNone(planner.next_move(grid))

    def test_linear_conflict_and_tabu_when_every_first_move_worsens_order(self):
        grid = ((2, 1, 3), (5, 4, 6), (7, 8, 0))
        planner = BoundedSlidePlanner(max_expansions=1)
        first = planner.next_move(grid)
        self.assertIsInstance(first, SlideMove)
        self.assertEqual(first.heuristic_before, 8)
        self.assertEqual(first.heuristic_after, 9)
        self.assertLessEqual(first.expansions, 1)
        self.assertIsNone(first.solved_path_len)

        following = move_blank(grid, first.direction)
        second = planner.next_move(following)
        self.assertIsInstance(second, SlideMove)
        self.assertLessEqual(second.expansions, 1)
        self.assertNotEqual(move_blank(following, second.direction), grid)

        planner.reset()
        retry = planner.next_move(following)
        self.assertEqual(move_blank(following, retry.direction), grid)

    def test_respects_a_small_search_budget_on_a_deeper_scramble(self):
        grid = scramble(GOAL_4, ("up", "left", "up", "left", "up", "right"))
        for budget in (1, 2, 3):
            with self.subTest(budget=budget):
                move = BoundedSlidePlanner(max_expansions=budget).next_move(grid)
                self.assertIsInstance(move, SlideMove)
                self.assertLessEqual(move.expansions, budget)
                self.assertIsNone(move.solved_path_len)
                self.assertLess(move.heuristic_after, move.heuristic_before)

    def test_custom_rectangular_goal_with_nonconsecutive_tile_ids(self):
        goal = ((11, 45, 0), (3, 4, 88))
        planner = BoundedSlidePlanner()
        grid = move_blank(goal, "down")
        move = planner.next_move(grid, goal)
        self.assertEqual(move.direction, "up")
        self.assertEqual(move.heuristic_before, 1)
        self.assertEqual(move.heuristic_after, 0)
        self.assertEqual(move.solved_path_len, 1)
        self.assertIsNone(planner.next_move(goal, goal))


class MatchSwapPlannerTests(unittest.TestCase):
    def test_four_run_and_two_cascades_outrank_other_adjacent_swaps(self):
        grid = (
            (3, 1, 1, 3, 3),
            (2, 3, 3, 2, 0),
            (3, 2, 2, 1, 2),
            (3, 0, 3, 3, 1),
            (1, 3, 1, 0, 2),
        )
        # Other legal swaps clear 3, 4, or even 9 tiles in total.
        self.assertEqual(
            MatchSwapPlanner().best_swap(grid),
            SwapMove(
                cell_a=(1, 3), cell_b=(2, 3), immediate_cleared=4,
                cascade_cleared=6, score=10.0,
            ),
        )

    def test_zero_is_a_color_and_input_is_unchanged(self):
        grid = [[0, 1, 0], [2, 0, 3]]
        self.assertEqual(
            MatchSwapPlanner().best_swap(grid), SwapMove((0, 1), (1, 1), 3, 0, 3.0)
        )
        self.assertEqual(grid, [[0, 1, 0], [2, 0, 3]])

    def test_caps_gravity_at_eight_cascades(self):
        layers = (1, 2) * 5
        left = [color for color in layers for _ in range(2)] + [0, 9, 0] + list(reversed(layers))
        center = 2 * len(layers) + 1
        grid = [(color, 0 if row == center else 100 + row) for row, color in enumerate(left)]
        # The middle swap clears the zeros and exposes ten successive triples.
        self.assertEqual(
            MatchSwapPlanner().best_swap(grid),
            SwapMove((center, 0), (center, 1), 3, 24, 27.0),
        )

    def test_deadlocked_board_and_preexisting_run_without_a_new_match(self):
        planner = MatchSwapPlanner()
        for grid in (
            ((0, 1, 2), (1, 2, 0), (2, 0, 1)),
            ((1, 1, 1), (2, 3, 4)),
            ((0, 7), (7, 7)),
        ):
            with self.subTest(grid=grid):
                self.assertIsNone(planner.best_swap(grid))


class CyclicRotationPlannerTests(unittest.TestCase):
    def test_short_wraparound_in_both_directions(self):
        planner = CyclicRotationPlanner()
        self.assertEqual(
            planner.plan_turn(current_deg=350, target_deg=10, step_deg=5, tolerance_deg=0),
            RotationPlan("right", 4, 20.0),
        )
        self.assertEqual(
            planner.plan_turn(current_deg=10, target_deg=350, step_deg=5, tolerance_deg=0),
            RotationPlan("left", 4, -20.0),
        )

    def test_drift_during_input_lead_can_change_direction_or_hold(self):
        planner = CyclicRotationPlanner()
        self.assertEqual(
            planner.plan_turn(
                current_deg=350, target_deg=10, step_deg=2,
                angular_drift_deg=27, tolerance_deg=1,
            ),
            RotationPlan("left", 3, -7.0),
        )
        self.assertEqual(
            planner.plan_turn(
                current_deg=350, target_deg=10, step_deg=5, angular_drift_deg=15,
            ),
            RotationPlan("hold", 0, 5.0),
        )

    def test_normalizes_unwrapped_angles_and_quantizes_turns(self):
        planner = CyclicRotationPlanner()
        self.assertEqual(
            planner.plan_turn(current_deg=-10, target_deg=730, step_deg=7, tolerance_deg=0),
            RotationPlan("right", 3, 20.0),
        )
        self.assertEqual(
            planner.plan_turn(current_deg=0, target_deg=28, step_deg=6, tolerance_deg=5),
            RotationPlan("right", 4, 28.0),
        )


class GridPuzzlePlannerContractTests(unittest.TestCase):
    def test_move_and_plan_results_are_frozen(self):
        for result, attribute in (
            (SlideMove("up", 1, 0, 1, 1), "direction"),
            (SwapMove((0, 0), (0, 1), 3, 0, 3.0), "score"),
            (RotationPlan("hold", 0, 0.0), "steps"),
        ):
            with self.subTest(result=result):
                with self.assertRaises(FrozenInstanceError):
                    setattr(result, attribute, None)


class GridPuzzleBudgetTests(unittest.TestCase):
    def test_p95_cpu_latency_over_100_calls_each(self):
        slide = BoundedSlidePlanner()
        match = MatchSwapPlanner()
        rotation = CyclicRotationPlanner()
        rng = random.Random(1212)
        slide_boards = []
        match_boards = []
        for _ in range(100):
            grid, previous = GOAL_4, None
            for _ in range(24):
                neighbors = []
                for direction in OFFSETS:
                    try:
                        candidate = move_blank(grid, direction)
                    except ValueError:
                        continue
                    if candidate != previous:
                        neighbors.append(candidate)
                previous, grid = grid, rng.choice(neighbors)
            slide_boards.append(grid)

            board = []
            for row in range(8):
                board.append([])
                for col in range(8):
                    allowed = set(range(4))
                    if col >= 2 and board[row][col - 1] == board[row][col - 2]:
                        allowed.discard(board[row][col - 1])
                    if row >= 2 and board[row - 1][col] == board[row - 2][col]:
                        allowed.discard(board[row - 1][col])
                    board[row].append(rng.choice(sorted(allowed)))
            match_boards.append(board)

        samples = {"slide 4x4": [], "match swap 8x8": [], "rotation": []}
        for index, (slide_board, match_board) in enumerate(zip(slide_boards, match_boards)):
            slide.reset()
            start = perf_counter_ns()
            slide_move = slide.next_move(slide_board)
            samples["slide 4x4"].append(perf_counter_ns() - start)
            self.assertIsNotNone(slide_move)

            start = perf_counter_ns()
            swap_move = match.best_swap(match_board)
            samples["match swap 8x8"].append(perf_counter_ns() - start)
            self.assertIsNotNone(swap_move)

            start = perf_counter_ns()
            turn = rotation.plan_turn(
                current_deg=350 + index, target_deg=10, step_deg=7, angular_drift_deg=2,
            )
            samples["rotation"].append(perf_counter_ns() - start)
            self.assertIsInstance(turn, RotationPlan)

        for planner, timings_ns in samples.items():
            with self.subTest(planner=planner):
                p95_ms = sorted(timings_ns)[ceil(0.95 * len(timings_ns)) - 1] / 1e6
                print(f"{planner} P95 over {len(timings_ns)} calls: {p95_ms:.3f} ms", flush=True)
                self.assertLess(p95_ms, 2.0)


if __name__ == "__main__":
    unittest.main()
