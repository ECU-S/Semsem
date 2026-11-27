import heapq
from collections import deque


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
        return [], float("inf"), 0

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
            path = _reconstruct_path(came_from, current)
            return path, current_g, nodes_explored

        for nxt in world_map.neighbors(current):
            if nxt in closed_set:
                continue

            step_cost = world_map.cell_cost(nxt)
            if step_cost == float("inf"):
                continue

            tentative_g = current_g + step_cost
            if tentative_g < g_score.get(nxt, float("inf")):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                f_score = tentative_g + manhattan_distance(nxt, goal)
                heapq.heappush(open_heap, (f_score, tentative_g, nxt))

    return [], float("inf"), nodes_explored


def bfs(world_map, start, goal):
    if not world_map.is_free(start) or not world_map.is_free(goal):
        return [], float("inf"), 0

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

    return [], float("inf"), nodes_explored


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
    protected = set(protected_cells or [])
    dead_ends = set()
    for cell in _iter_cells(world_map):
        if cell in protected or cell == world_map.goal_cell():
            continue
        if world_map.is_free(cell) and len(world_map.neighbors(cell)) <= 1:
            dead_ends.add(cell)
    return dead_ends


def plan(world_map, start, goal, max_replans=5, blocked_cells=None, backtrack_history=None):
    blocked = set(blocked_cells or [])
    history = list(backtrack_history or [start])
    replans_used = 0
    dead_ends_found = set()
    temp_blocked = set()
    current_start = start

    orig_is_free = world_map.is_free
    orig_neighbors = world_map.neighbors

    def is_temp_blocked(cell):
        return cell in blocked or cell in dead_ends_found or cell in temp_blocked

    def patched_is_free(cell):
        if cell != goal and is_temp_blocked(cell):
            return False
        return orig_is_free(cell)

    def patched_neighbors(cell):
        return [n for n in orig_neighbors(cell) if patched_is_free(n)]

    world_map.is_free = patched_is_free
    world_map.neighbors = patched_neighbors

    try:
        while replans_used <= max_replans:
            path, cost, explored = astar(world_map, current_start, goal)

            if path:
                return {
                    "status": "ok",
                    "path": path,
                    "cost": cost,
                    "explored": explored,
                    "replans_used": replans_used,
                    "dead_ends": sorted(dead_ends_found),
                    "backtrack_stack": history,
                }

            if replans_used == max_replans:
                break

            replans_used += 1
            new_dead_ends = find_dead_ends(world_map, protected_cells={start, goal})
            dead_ends_found.update(new_dead_ends)

            if len(history) > 1:
                dead_cell = history.pop()
                temp_blocked.add(dead_cell)
                current_start = history[-1]
            else:
                current_start = start
                if not new_dead_ends and not blocked:
                    break
    finally:
        world_map.is_free = orig_is_free
        world_map.neighbors = orig_neighbors

    return {
        "status": "no_path",
        "path": [],
        "cost": float("inf"),
        "explored": 0,
        "replans_used": replans_used,
        "dead_ends": sorted(dead_ends_found),
        "backtrack_stack": history,
    }