"""Bounded world-grid navigation and static push-deadlock checks."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from math import floor, isfinite


GridNode = tuple[int, int]
Direction = tuple[int, int]
DIRECTIONS: tuple[Direction, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))
_MAX_NODES = 2048
_MAX_EXPANSIONS = 512


class NodeState:
    UNKNOWN = "unknown"
    FREE = "free"
    BLOCKED = "blocked"
    GOAL = "goal"
    KEY_OR_SWITCH = "key_or_switch"


_TARGET_STATES = (NodeState.GOAL, NodeState.KEY_OR_SWITCH)
_NODE_STATES = (NodeState.UNKNOWN, NodeState.FREE, NodeState.BLOCKED, *_TARGET_STATES)


@dataclass(slots=True)
class _TopoNode:
    state: str
    slot: int
    neighbors: tuple[GridNode, ...]
    transitions: dict[Direction, GridNode] = field(default_factory=dict)
    blocked_directions: dict[Direction, int] = field(default_factory=dict)
    incoming: set[tuple[GridNode, Direction]] = field(default_factory=set)
    moves: tuple[tuple[Direction, GridNode, int], ...] = ()
    probes: tuple[Direction, ...] = ()


class WorldTopoMap:
    """An episode-local world grid with LRU eviction and cardinal unit-cost actions.

    Use ``observe_frame`` for the hero and ``mark_node`` for classified cells.
    A failed action blocks a directed edge until the world state advances.
    Explicit ``BLOCKED`` cells represent static walls and persist across versions.
    """

    def __init__(
        self,
        cell_size: float = 0.05,
        max_nodes: int = _MAX_NODES,
        max_expansions: int = _MAX_EXPANSIONS,
    ) -> None:
        if not isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be finite and positive")
        if not isinstance(max_nodes, int) or not isinstance(max_expansions, int):
            raise TypeError("max_nodes and max_expansions must be integers")
        if max_nodes <= 0 or max_expansions <= 0:
            raise ValueError("max_nodes and max_expansions must be positive")
        self.cell_size = cell_size
        self.max_nodes = min(max_nodes, _MAX_NODES)
        self.max_expansions = min(max_expansions, _MAX_EXPANSIONS)
        self.nodes: OrderedDict[GridNode, _TopoNode] = OrderedDict()
        self._targets: set[GridNode] = set()
        self._target_bounds: tuple[int, int, int, int] | None = None
        self._dead_ends: set[tuple[GridNode, Direction]] = set()
        self.reset_game()

    def reset_game(self) -> None:
        """Discard all observations, inferred dead ends and camera state."""
        self.nodes.clear()
        self._targets.clear()
        self._target_bounds = None
        self._dead_ends.clear()
        self.cam_x = self.cam_y = 0.0
        self._cam_error_x = self._cam_error_y = 0.0
        self._hero_world: tuple[float, float] | None = None
        self.current_node: GridNode | None = None
        self.state_version = 0
        self._long_transitions = 0
        self._probe_nodes = 0

    def _world_to_node(self, world_x: float, world_y: float) -> GridNode:
        # Prevent floating-point roundoff at grid lines from splitting an observation.
        return floor(world_x / self.cell_size + 1e-9), floor(world_y / self.cell_size + 1e-9)

    def screen_to_world_node(self, screen_position: tuple[float, float]) -> GridNode:
        """Project a normalized viewport point using the latest camera offset."""
        x, y = screen_position
        return self._world_to_node(x + self.cam_x, y + self.cam_y)

    def observe_frame(
        self,
        hero_position: tuple[float, float],
        camera_delta: tuple[float, float] | None = None,
        attempted_direction: Direction | None = None,
        *,
        state_version: int | None = None,
    ) -> GridNode:
        """Observe the hero after an optional action issued on the previous frame.

        ``camera_delta`` is the viewport origin's world displacement in normalized
        units, with positive x moving right and positive y moving down. Image
        motion of stationary scenery has the opposite sign.
        """
        if attempted_direction is not None and attempted_direction not in DIRECTIONS:
            raise ValueError("attempted_direction must be a cardinal direction")
        if state_version is not None:
            if not isinstance(state_version, int):
                raise TypeError("state_version must be an integer")
            if state_version < self.state_version:
                raise ValueError("state_version must be nondecreasing during an episode")
        cam_x, cam_y = self.cam_x, self.cam_y
        error_x, error_y = self._cam_error_x, self._cam_error_y
        if camera_delta is not None:
            # Compensate accumulation error across long sequences of fractional deltas.
            dx, dy = camera_delta
            dx -= error_x
            dy -= error_y
            cam_x, cam_y = cam_x + dx, cam_y + dy
            error_x = (cam_x - self.cam_x) - dx
            error_y = (cam_y - self.cam_y) - dy

        x, y = hero_position
        world_x, world_y = x + cam_x, y + cam_y
        node = self._world_to_node(world_x, world_y)
        self.cam_x, self.cam_y = cam_x, cam_y
        self._cam_error_x, self._cam_error_y = error_x, error_y
        previous = self.current_node
        previous_position = self._hero_world
        record = self.nodes.get(node)
        if record is None or record.state in (NodeState.UNKNOWN, NodeState.BLOCKED):
            self.mark_node(node, NodeState.FREE)
        else:
            self.nodes.move_to_end(node)

        if attempted_direction is not None and previous_position is not None and previous in self.nodes:
            previous_x, previous_y = previous_position
            dx, dy = world_x - previous_x, world_y - previous_y
            tolerance = self.cell_size * 1e-6
            if previous == node and abs(dx) <= tolerance and abs(dy) <= tolerance:
                blocked = self.nodes[previous].blocked_directions
                if blocked.get(attempted_direction) != self.state_version:
                    blocked[attempted_direction] = self.state_version
                    self._dead_ends.clear()
            elif previous != node and dx * attempted_direction[0] + dy * attempted_direction[1] > tolerance:
                self._record_transition(previous, attempted_direction, node)

        self._hero_world = (world_x, world_y)
        self.current_node = node
        if state_version is not None and state_version > self.state_version:
            self._set_state_version(state_version)
        return node

    def mark_node(self, node: GridNode, state: str) -> None:
        """Annotate a world cell, evicting the least recently observed cell if full."""
        if state not in _NODE_STATES:
            raise ValueError(f"unknown node state {state!r}")
        record = self.nodes.get(node)
        if record is None:
            slot = len(self.nodes)
            if slot == self.max_nodes:
                slot = self._evict_oldest()
            x, y = node
            record = _TopoNode(state, slot, tuple((x + dx, y + dy) for dx, dy in DIRECTIONS))
            self.nodes[node] = record
        else:
            self.nodes.move_to_end(node)
            if record.state == state:
                return
            record.state = state

        is_target = state in _TARGET_STATES
        if is_target != (node in self._targets):
            if is_target:
                self._targets.add(node)
            else:
                self._targets.remove(node)
            self._target_bounds = None

        self._refresh_moves(record)
        self._refresh_sources(record, record.incoming)
        self._dead_ends.clear()

    def _evict_oldest(self) -> int:
        node = next(iter(self.nodes))
        record = self.nodes[node]
        incoming = tuple(record.incoming)
        for source, direction in incoming:
            self._remove_transition(source, direction)
        for direction in tuple(record.transitions):
            self._remove_transition(node, direction)
        self._probe_nodes -= bool(record.probes)
        del self.nodes[node]
        if node in self._targets:
            self._targets.remove(node)
            self._target_bounds = None
        self._refresh_sources(record, incoming)
        return record.slot

    def _refresh_sources(
        self,
        record: _TopoNode,
        incoming: set[tuple[GridNode, Direction]] | tuple[tuple[GridNode, Direction], ...],
    ) -> None:
        for neighbor in record.neighbors:
            source = self.nodes.get(neighbor)
            if source is not None:
                self._refresh_moves(source)
        for source, _ in incoming:
            if source not in record.neighbors:
                self._refresh_moves(self.nodes[source])

    def _refresh_moves(self, record: _TopoNode) -> None:
        moves = []
        probes = []
        if record.state not in (NodeState.UNKNOWN, NodeState.BLOCKED):
            for direction, adjacent in zip(DIRECTIONS, record.neighbors):
                target = record.transitions.get(direction, adjacent)
                neighbor = self.nodes.get(target)
                if neighbor is None or neighbor.state == NodeState.UNKNOWN:
                    probes.append(direction)
                elif neighbor.state != NodeState.BLOCKED:
                    moves.append((direction, target, neighbor.slot))
        self._probe_nodes += bool(probes) - bool(record.probes)
        record.moves = tuple(moves)
        record.probes = tuple(probes)

    def _remove_transition(self, source: GridNode, direction: Direction) -> None:
        record = self.nodes[source]
        target = record.transitions.pop(direction)
        self.nodes[target].incoming.remove((source, direction))
        if target != record.neighbors[DIRECTIONS.index(direction)]:
            self._long_transitions -= 1

    def _record_transition(self, source: GridNode, direction: Direction, target: GridNode) -> None:
        record = self.nodes[source]
        old_target = record.transitions.get(direction)
        was_blocked = record.blocked_directions.pop(direction, None) is not None
        if old_target == target:
            if was_blocked:
                self._dead_ends.clear()
            return
        if old_target is not None:
            self._remove_transition(source, direction)
        record.transitions[direction] = target
        self.nodes[target].incoming.add((source, direction))
        if target != record.neighbors[DIRECTIONS.index(direction)]:
            self._long_transitions += 1
        self._refresh_moves(record)
        self._dead_ends.clear()

    def _set_state_version(self, version: int) -> None:
        self.state_version = version
        self._dead_ends.clear()
        record = self.nodes.get(self.current_node)
        if record is not None and record.state == NodeState.KEY_OR_SWITCH:
            self.mark_node(self.current_node, NodeState.FREE)

    def bump_state_version(self) -> int:
        """Reopen failed edges after a state change and retire a reached key or switch."""
        self._set_state_version(self.state_version + 1)
        return self.state_version

    def plan_next_direction(
        self,
        start: GridNode | None = None,
        *,
        max_expansions: int | None = None,
    ) -> Direction | None:
        """Return the first action toward the closest reachable target or frontier.

        The search uses observed transitions and classified neighboring cells.
        Probing an unknown neighbor requires local connectivity evidence or a
        previously blocked action reopened by a state change.
        """
        if start is None:
            start = self.current_node
        nodes = self.nodes
        record = nodes.get(start)
        if record is None or record.state in (NodeState.UNKNOWN, NodeState.BLOCKED, NodeState.GOAL):
            return None
        limit = self.max_expansions
        if max_expansions is not None:
            if not isinstance(max_expansions, int):
                raise TypeError("max_expansions must be an integer")
            limit = min(limit, max_expansions)

        targets = self._targets
        search_targets = len(targets) > (start in targets)
        if not self._probe_nodes:
            if not search_targets:
                return None
            if len(targets) == 1:
                target = next(iter(targets))
                target_record = nodes[target]
                # A fully mapped area cannot reach a target with no incoming action.
                if not target_record.incoming:
                    for source_node in target_record.neighbors:
                        source = nodes.get(source_node)
                        if source is not None and any(move[2] == target_record.slot for move in source.moves):
                            break
                    else:
                        return None
        bounds = None
        exact_target = False
        if search_targets and not self._long_transitions:
            # Distance to the target bounding box is consistent for unit grid moves.
            bounds = self._target_bounds
            if bounds is None:
                min_x, min_y = max_x, max_y = next(iter(targets))
                for x, y in targets:
                    min_x, max_x = min(min_x, x), max(max_x, x)
                    min_y, max_y = min(min_y, y), max(max_y, y)
                bounds = self._target_bounds = min_x, min_y, max_x, max_y
            min_x, min_y, max_x, max_y = bounds
            exact_target = len(targets) == 1

        # The heuristic changes by at most one per move, so any new priority
        # is at most two above the current one. Three buckets replace a heap.
        priority = 0
        if bounds is not None:
            x, y = start
            priority = max(min_x - x, x - max_x, 0) + max(min_y - y, y - max_y, 0)
        queues = ([], [], [])
        queues[priority % 3].append((0, start, record.slot, None, None, None))
        queued = 1
        # Each resident node owns one dense slot, reused when it is evicted.
        costs = [limit + 1] * len(nodes)
        costs[record.slot] = 0
        dead_ends = self._dead_ends
        version = self.state_version
        best_frontier = None
        frontier_cost = limit + 1
        expansions = 0

        while queued and expansions < limit:
            queue = queues[priority % 3]
            if not queue:
                priority += 1
                continue
            cost, node, slot, first, parent, arrival = queue.pop()
            queued -= 1
            if costs[slot] != cost:
                continue
            if first is not None and node in targets:
                return first

            expansions += 1
            next_cost = cost + 1
            record = nodes[node]
            moves = record.moves
            blockers = record.blocked_directions
            if blockers:
                moves = tuple(move for move in moves if blockers.get(move[0]) != version)

            probe = None
            if record.probes:
                known_move = moves or record.incoming
                if blockers:
                    for direction in record.probes:
                        failed_at = blockers.get(direction)
                        if failed_at is not None:
                            if failed_at != version:
                                probe = direction
                                break
                        elif probe is None and known_move:
                            probe = direction
                elif known_move:
                    probe = record.probes[0]
            if probe is not None and next_cost < frontier_cost:
                best_frontier = probe if first is None else first
                frontier_cost = next_cost
                if not search_targets:
                    return best_frontier

            for direction, neighbor, neighbor_slot in moves:
                if costs[neighbor_slot] <= next_cost:
                    continue
                if dead_ends and (node, direction) in dead_ends:
                    continue

                costs[neighbor_slot] = next_cost
                action = direction if first is None else first
                next_priority = next_cost
                if exact_target:
                    x, y = neighbor
                    next_priority += abs(x - min_x) + abs(y - min_y)
                elif bounds is not None:
                    x, y = neighbor
                    next_priority += max(min_x - x, x - max_x, 0) + max(min_y - y, y - max_y, 0)
                queues[next_priority % 3].append((next_cost, neighbor, neighbor_slot, action, node, direction))
                queued += 1

            if probe is None and parent is not None and (len(moves) <= 1 or dead_ends) and all(
                neighbor == parent or (node, direction) in dead_ends for direction, neighbor, _ in moves
            ):
                # Entering from this parent adds no route beyond the parent itself.
                dead_ends.add((parent, arrival))

        return best_frontier


def plan_next_direction(
    world: WorldTopoMap,
    start: GridNode | None = None,
    *,
    max_expansions: int | None = None,
) -> Direction | None:
    return world.plan_next_direction(start, max_expansions=max_expansions)


def _sealed_wall_run(
    walls: set[GridNode], goals: set[GridNode], x: int, y: int, wall_dx: int, wall_dy: int,
) -> bool:
    # Along a wall, every inward move would require the player to stand in the wall.
    for step in (-1, 1):
        dx, dy = step * wall_dy, step * wall_dx
        cell = x + dx, y + dy
        while cell not in walls:
            xx, yy = cell
            if cell in goals or (xx + wall_dx, yy + wall_dy) not in walls:
                return False
            cell = xx + dx, yy + dy
    return True


def is_push_deadlock(
    walls: set[GridNode],
    goals: set[GridNode],
    box_position: GridNode,
    direction: Direction,
    boxes: set[GridNode] | frozenset[GridNode] = frozenset(),
) -> bool:
    """Check a cardinal push against corners, sealed wall runs and rigid 2×2 blocks.

    ``boxes`` is the pre-push occupancy and may include ``box_position``.
    A destination occupied by a wall or another box also rejects the push.
    """
    if direction not in DIRECTIONS:
        raise ValueError("direction must be a cardinal direction")
    x, y = box_position[0] + direction[0], box_position[1] + direction[1]
    destination = (x, y)
    if destination in walls or destination in boxes:
        return True
    on_goal = destination in goals
    wall_neighbors = [(dx, dy) for dx, dy in DIRECTIONS if (x + dx, y + dy) in walls]
    if not on_goal and any(dx for dx, _ in wall_neighbors) and any(dy for _, dy in wall_neighbors):
        return True

    for dx in (-1, 1):
        for dy in (-1, 1):
            other_cells = ((x + dx, y), (x, y + dy), (x + dx, y + dy))
            if box_position in other_cells:
                continue
            if all(cell in walls or cell in boxes for cell in other_cells):
                if not on_goal or any(cell in boxes and cell not in goals for cell in other_cells):
                    return True

    if not on_goal:
        return any(_sealed_wall_run(walls, goals, x, y, dx, dy) for dx, dy in wall_neighbors)
    return False
