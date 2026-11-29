import heapq
from collections import deque

INF = float("inf")


def manhattan_distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _reconstruct_path(came_from, current):
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def astar(world_map, start, goal):
    if not world_map.is_free(start) or not world_map.is_free(goal):
        return [], INF, 0

    if start == goal:
        return [start], 0, 1

    open_heap = [(manhattan_distance(start, goal), 0, start)]
    came_from = {}
    g_score = {start: 0}
    closed_set = set()
    nodes_explored = 0

    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)

        if current in closed_set:
            continue

        closed_set.add(current)
        nodes_explored += 1

        if current == goal:
            return _reconstruct_path(came_from, current), current_g, nodes_explored

        for nxt in world_map.neighbors(current):
            if nxt in closed_set:
                continue

            step_cost = world_map.cell_cost(nxt)
            if step_cost == INF:
                continue

            tentative_g = current_g + step_cost
            if tentative_g < g_score.get(nxt, INF):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                f_score = tentative_g + manhattan_distance(nxt, goal)
                heapq.heappush(open_heap, (f_score, tentative_g, nxt))

    return [], INF, nodes_explored


def bfs(world_map, start, goal):
    if not world_map.is_free(start) or not world_map.is_free(goal):
        return [], INF, 0

    if start == goal:
        return [start], 0, 1

    queue = deque([start])
    came_from = {}
    visited = {start}
    nodes_explored = 0

    while queue:
        current = queue.popleft()
        nodes_explored += 1

        if current == goal:
            path = _reconstruct_path(came_from, current)
            total_cost = sum(world_map.cell_cost(cell) for cell in path[1:])
            return path, total_cost, nodes_explored

        for nxt in world_map.neighbors(current):
            if nxt not in visited:
                visited.add(nxt)
                came_from[nxt] = current
                queue.append(nxt)

    return [], INF, nodes_explored


def _iter_cells(world_map):
    if hasattr(world_map, "rows") and hasattr(world_map, "cols"):
        for y in range(world_map.rows):
            for x in range(world_map.cols):
                yield (x, y)
    elif hasattr(world_map, "_compute_bounds"):
        min_x, max_x, min_y, max_y = world_map._compute_bounds()
        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                yield (x, y)


def find_dead_ends(world_map, protected_cells=None):
    """Display/debug only. Do NOT use inside plan(): frontier cells look like dead ends."""
    protected = set(protected_cells or [])
    dead_ends = set()
    for cell in _iter_cells(world_map):
        if cell in protected or cell == world_map.goal_cell():
            continue
        if world_map.is_free(cell) and len(world_map.neighbors(cell)) <= 1:
            dead_ends.add(cell)
    return dead_ends


class _BlockedView:
    """Wraps map, hides blocked cells. Goal never hidden. No monkey-patch."""
    def __init__(self, world_map, blocked, goal):
        self.m, self.blocked, self.goal = world_map, blocked, goal

    def is_free(self, c):
        return (c == self.goal or c not in self.blocked) and self.m.is_free(c)

    def cell_cost(self, c):
        return self.m.cell_cost(c) if self.is_free(c) else INF

    def neighbors(self, c):
        return [n for n in self.m.neighbors(c) if self.is_free(n)]

    def goal_cell(self):
        return self.goal


def plan(world_map, start, goal, max_replans=5, blocked_cells=None, backtrack_history=None):
    """A* from robot cell. Fail -> mark current cell dead, step back along history, retry.
    history = adjacent cells robot walked, last = current.
    Returned path always starts at robot's real cell (walk-back cells first)."""
    blocked = set(blocked_cells or [])
    history = list(backtrack_history or [start])
    if history[-1] != start:
        history.append(start)

    dead = set()
    back = [start]                     # walk-back route, starts at robot's real cell
    total_explored = 0
    view = _BlockedView(world_map, blocked, goal)
    replans = 0

    while True:
        origin = history[-1]
        view.blocked = blocked | dead
        path, cost, explored = astar(view, origin, goal)
        total_explored += explored

        if path:
            return {
                "status": "ok",
                "path": back + path[1:],
                "cost": cost,
                "explored": total_explored,
                "replans_used": replans,
                "dead_ends": sorted(dead),
                "backtrack_stack": history,
            }

        dead.add(origin)
        if len(history) == 1 or replans >= max_replans:
            break
        replans += 1
        history.pop()
        back.append(history[-1])

    return {
        "status": "no_path",
        "path": [],
        "cost": INF,
        "explored": total_explored,
        "replans_used": replans,
        "dead_ends": sorted(dead),
        "backtrack_stack": history,
    }