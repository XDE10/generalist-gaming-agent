"""Bounded planners for recognized puzzle states."""

from bisect import bisect_left
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count
from math import fsum, isfinite, remainder
from operator import index
from time import perf_counter_ns


@dataclass(frozen=True)
class SlideMove:
    """A blank move and its immediate heuristic change."""

    direction: str
    heuristic_before: int
    heuristic_after: int
    expansions: int
    solved_path_len: int | None


@dataclass(frozen=True)
class SwapMove:
    """A swap scored by its immediate and subsequent clear counts."""

    cell_a: tuple[int, int]
    cell_b: tuple[int, int]
    immediate_cleared: int
    cascade_cleared: int
    score: float


@dataclass(frozen=True)
class RotationPlan:
    """A quantized turn with the signed angle needed after input lead."""

    direction: str
    steps: int
    signed_error_deg: float


def _flatten(grid: Sequence[Sequence[int]]) -> tuple[int, int, tuple[int, ...]]:
    rows = len(grid)
    columns = len(grid[0]) if rows else 0
    if any(len(row) != columns for row in grid):
        raise ValueError("grid must be rectangular")
    return rows, columns, tuple(index(cell) for row in grid for cell in row)


@lru_cache(maxsize=8192)
def _line_conflict(tiles: tuple[int, ...], line: int, width: int, vertical: bool) -> int:
    # Each tile removed from the longest ordered subsequence needs an extra round trip.
    ordered: list[int] = []
    eligible = 0
    for tile in tiles:
        if tile < 0 or (tile % width if vertical else tile // width) != line:
            continue
        eligible += 1
        position = bisect_left(ordered, tile)
        if position == len(ordered):
            ordered.append(tile)
        else:
            ordered[position] = tile
    return 2 * (eligible - len(ordered))


class _SlideGoal:
    def __init__(self, rows: int, columns: int, tiles: tuple[int, ...]) -> None:
        self.key = rows, columns, tiles
        self.columns = columns
        self.positions = {tile: position for position, tile in enumerate(tiles)}
        if len(self.positions) != len(tiles) or 0 not in self.positions:
            raise ValueError("goal must contain unique tiles including zero")
        self.positions[0] = -1
        coords = tuple(divmod(position, columns) for position in range(len(tiles)))
        self.distance = tuple(
            tuple(abs(row - rr) + abs(col - cc) for rr, cc in coords)
            for row, col in coords
        )
        self.lines = (
            tuple(tuple(range(row * columns, (row + 1) * columns)) for row in range(rows)),
            tuple(tuple(range(col, len(tiles), columns)) for col in range(columns)),
        )
        self.edges = tuple(
            tuple(
                (direction, rr * columns + cc, vertical, old_line, new_line)
                for direction, rr, cc, vertical, old_line, new_line in (
                    ("up", row - 1, col, False, row, row - 1),
                    ("down", row + 1, col, False, row, row + 1),
                    ("left", row, col - 1, True, col, col - 1),
                    ("right", row, col + 1, True, col, col + 1),
                )
                if 0 <= rr < rows and 0 <= cc < columns
            )
            for row, col in coords
        )

    def encode(self, tiles: tuple[int, ...]) -> tuple[int, ...]:
        try:
            board = tuple(self.positions[tile] for tile in tiles)
        except KeyError as exc:
            raise ValueError("grid and goal must contain the same tiles") from exc
        if len(set(board)) != len(board):
            raise ValueError("grid must contain unique tiles")
        return board

    def heuristic(self, board: tuple[int, ...]) -> int:
        return sum(self.distance[tile][pos] for pos, tile in enumerate(board) if tile >= 0) + sum(
            self.conflict(board, line, vertical)
            for vertical in (False, True)
            for line in range(len(self.lines[vertical]))
        )

    def conflict(self, board: tuple[int, ...], line: int, vertical: bool) -> int:
        return _line_conflict(
            tuple(board[pos] for pos in self.lines[vertical][line]), line, self.columns, vertical
        )

    def neighbors(
        self, board: tuple[int, ...], blank: int, heuristic: int
    ) -> Iterator[tuple[str, tuple[int, ...], int, int]]:
        for direction, neighbor, vertical, old_line, new_line in self.edges[blank]:
            tile = board[neighbor]
            updated = list(board)
            updated[blank], updated[neighbor] = tile, -1
            child = tuple(updated)
            distance = self.distance[tile]
            child_h = heuristic + distance[blank] - distance[neighbor]
            # A single move preserves tile order along its axis. On the other
            # axis only the moved tile's goal line can gain or lose a conflict.
            line = tile % self.columns if vertical else tile // self.columns
            if line == old_line or line == new_line:
                child_h += self.conflict(child, line, vertical) - self.conflict(board, line, vertical)
            yield direction, child, neighbor, child_h


class BoundedSlidePlanner:
    """Choose a blank move with bounded A* and a history of observed boards.

    Either the expansion limit or the time budget can terminate the search.
    """

    _SEARCH_BUDGET_NS = 1_350_000

    def __init__(self, *, max_expansions: int = 512, tabu_size: int = 16) -> None:
        max_expansions, tabu_size = index(max_expansions), index(tabu_size)
        if not 1 <= max_expansions <= 512:
            raise ValueError("max_expansions must be between 1 and 512")
        if tabu_size < 0:
            raise ValueError("tabu_size must be nonnegative")
        self._max_expansions = max_expansions
        self._history: deque[tuple[int, ...]] = deque(maxlen=tabu_size)
        self._goal: _SlideGoal | None = None

    def reset(self) -> None:
        self._history.clear()

    def next_move(
        self, grid: Sequence[Sequence[int]], goal: Sequence[Sequence[int]] | None = None
    ) -> SlideMove | None:
        deadline = perf_counter_ns() + self._SEARCH_BUDGET_NS
        rows, columns, tiles = _flatten(grid)
        if not tiles:
            return None
        if goal is None:
            goal_key = rows, columns, tuple(range(1, len(tiles))) + (0,)
        else:
            goal_key = _flatten(goal)
        if goal_key[:2] != (rows, columns):
            raise ValueError("grid and goal dimensions must agree")
        prepared = self._goal
        if prepared is None or prepared.key != goal_key:
            prepared = _SlideGoal(*goal_key)
            self._goal = prepared
            self.reset()
        board = prepared.encode(tiles)
        if tiles == goal_key[2]:
            self.reset()
            return None

        tabu = set(self._history)
        before = prepared.heuristic(board)
        neighbors = list(prepared.neighbors(board, board.index(-1), before))
        roots = [step for step in neighbors if step[1] not in tabu]
        if not roots:
            # All exits were visited. Prefer the least recently observed exit.
            roots = [min(neighbors, key=lambda step: self._history.index(step[1]))]
        if board in tabu:
            self._history.remove(board)
        self._history.append(board)
        frontier = []
        serial = count()
        depths = {board: 0}
        for first, (_, child, blank, child_h) in enumerate(roots):
            depths[child] = 1
            heappush(frontier, (1 + child_h, child_h, next(serial), child, blank, first))
        best_h, best_first, best_depth = frontier[0][1], frontier[0][5], 1
        expansions = 1  # The root's successors were evaluated above.
        solved_path_len = None

        while frontier:
            priority, heuristic, _, state, blank, first = heappop(frontier)
            depth = priority - heuristic
            if depth != depths[state]:
                continue
            if heuristic == 0:
                best_first, solved_path_len = first, depth
                break
            if expansions >= self._max_expansions or perf_counter_ns() >= deadline:
                break
            expansions += 1
            child_depth = depth + 1
            for _, child, child_blank, child_h in prepared.neighbors(state, blank, heuristic):
                if child in tabu or depths.get(child, child_depth + 1) <= child_depth:
                    continue
                depths[child] = child_depth
                heappush(frontier, (child_depth + child_h, child_h, next(serial), child, child_blank, first))
                if (child_h, child_depth) < (best_h, best_depth):
                    best_h, best_first, best_depth = child_h, first, child_depth

        direction, _, _, after = roots[best_first]
        return SlideMove(direction, before, after, expansions, solved_path_len)


class _MatchLayout:
    def __init__(self, rows: int, columns: int) -> None:
        self.columns = columns
        self.area = rows * columns
        self.row_mask = (1 << columns) - 1
        self.board_mask = (1 << self.area) - 1
        first_column = self.board_mask // self.row_mask
        self.above_row = tuple(((1 << (row * columns)) - 1) // self.row_mask for row in range(rows))
        self.horizontal_pairs = ((1 << max(0, columns - 1)) - 1) * first_column
        self.horizontal_triples = ((1 << max(0, columns - 2)) - 1) * first_column
        self.swaps = tuple(
            (a, b, 1 << a, 1 << b, (1 << a) | (1 << b))
            for a in range(self.area)
            for allowed, b in ((a % columns < columns - 1, a + 1), (a // columns < rows - 1, a + columns))
            if allowed
        )

    def runs(self, bits: int) -> int:
        width = self.columns
        horizontal = bits & (bits >> 1) & (bits >> 2) & self.horizontal_triples
        vertical = bits & (bits >> width) & (bits >> (2 * width))
        return horizontal | (horizontal << 1) | (horizontal << 2) | vertical | (vertical << width) | (
            vertical << (2 * width)
        )

    def potential(self, bits: int) -> int:
        """Mark cells where adding this color could complete a triple."""
        width = self.columns
        pairs = bits & (bits >> 1) & self.horizontal_pairs
        spaced = bits & (bits >> 2) & self.horizontal_triples
        horizontal = ((pairs >> 1) & self.horizontal_triples) | ((pairs & self.horizontal_triples) << 2) | (
            spaced << 1
        )
        pairs = bits & (bits >> width)
        spaced = bits & (bits >> (2 * width))
        return horizontal | (pairs >> width) | ((pairs << (2 * width)) & self.board_mask) | (spaced << width)

    def cascade(self, packed: int, cleared: int, repeat: int, above_row: tuple[int, ...]) -> int:
        """Clear and compact each column, counting up to eight follow-on clears."""
        total = 0
        width = self.columns
        for _ in range(8):
            # The color bitboards are packed end to end. Each row's mask moves
            # tiles in all colors at once, with rows processed from top to bottom.
            packed &= ~(cleared * repeat)
            pending = cleared >> width
            row = 1
            while pending:
                cleared_columns = pending & self.row_mask
                moved = packed & (cleared_columns * above_row[row])
                packed = (packed ^ moved) | (moved << width)
                pending >>= width
                row += 1

            cleared = 0
            planes = packed
            while planes:
                cleared |= self.runs(planes & self.board_mask)
                planes >>= self.area
            if not cleared:
                break
            total += cleared.bit_count()
        return total


@lru_cache(maxsize=32)
def _match_layout(rows: int, columns: int) -> _MatchLayout:
    return _MatchLayout(rows, columns)


class MatchSwapPlanner:
    """Score swaps by total clears with gravity and no unknown tile refills."""

    def best_swap(self, grid: Sequence[Sequence[int]]) -> SwapMove | None:
        rows, columns, tiles = _flatten(grid)
        if not tiles or max(rows, columns) < 3:
            return None
        layout = _match_layout(rows, columns)
        colors: list[int] = []
        color_ids: dict[int, int] = {}
        ids = []
        for position, tile in enumerate(tiles):
            color = color_ids.get(tile)
            if color is None:
                color = color_ids[tile] = len(colors)
                colors.append(0)
            colors[color] |= 1 << position
            ids.append(color)

        potential = [layout.potential(bits) for bits in colors]
        if not any(potential):
            return None
        initial_runs = [layout.runs(bits) for bits in colors]
        all_initial_runs = 0
        for bits in initial_runs:
            all_initial_runs |= bits

        offsets = tuple(range(0, len(colors) * layout.area, layout.area))
        packed = sum(bits << offset for bits, offset in zip(colors, offsets))
        repeat = ((1 << (len(colors) * layout.area)) - 1) // layout.board_mask
        above_row = tuple(mask * repeat for mask in layout.above_row)
        best = None
        best_score = 0
        for a, b, mask_a, mask_b, swap_mask in layout.swaps:
            color_a, color_b = ids[a], ids[b]
            if color_a == color_b or not (potential[color_a] & mask_b or potential[color_b] & mask_a):
                continue
            swapped_a, swapped_b = colors[color_a] ^ swap_mask, colors[color_b] ^ swap_mask
            changed_runs = layout.runs(swapped_a) | layout.runs(swapped_b)
            if not changed_runs & swap_mask:
                continue
            cleared = changed_runs | (all_initial_runs & ~(initial_runs[color_a] | initial_runs[color_b]))
            immediate = cleared.bit_count()
            updated = packed ^ ((swap_mask << offsets[color_a]) | (swap_mask << offsets[color_b]))
            cascade = layout.cascade(updated, cleared, repeat, above_row)
            score = immediate + cascade
            if score > best_score:
                best_score = score
                best = SwapMove(divmod(a, columns), divmod(b, columns), immediate, cascade, float(score))
        return best


class CyclicRotationPlanner:
    """Quantize the shortest turn after applying the predicted input-time drift."""

    def plan_turn(
        self,
        *,
        current_deg: float,
        target_deg: float,
        step_deg: float,
        angular_drift_deg: float = 0.0,
        tolerance_deg: float = 5.0,
    ) -> RotationPlan:
        step_deg, tolerance_deg = float(step_deg), float(tolerance_deg)
        if not all(map(isfinite, (current_deg, target_deg, step_deg, angular_drift_deg, tolerance_deg))):
            raise ValueError("angles must be finite")
        if step_deg <= 0 or tolerance_deg < 0:
            raise ValueError("step_deg must be positive and tolerance_deg must be nonnegative")
        error = remainder(fsum((
            remainder(target_deg, 360.0),
            -remainder(current_deg, 360.0),
            -remainder(angular_drift_deg, 360.0),
        )), 360.0)
        if error == -180.0:
            error = 180.0
        distance = abs(error)
        if distance <= tolerance_deg:
            return RotationPlan("hold", 0, error)

        # Work in common integer units so step counts stay exact even for tiny increments.
        angle_num, angle_den = distance.as_integer_ratio()
        step_num, step_den = step_deg.as_integer_ratio()
        tol_num, tol_den = tolerance_deg.as_integer_ratio()
        scale = max(angle_den, step_den, tol_den)
        angle = angle_num * (scale // angle_den)
        step = step_num * (scale // step_den)
        tolerance = tol_num * (scale // tol_den)
        steps = (angle - tolerance + step - 1) // step
        if steps * step > angle + tolerance:
            steps = max(1, (2 * angle + step - 1) // (2 * step))
        return RotationPlan("right" if error > 0 else "left", steps, error)
