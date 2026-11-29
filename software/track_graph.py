from collections import deque
import math

import track


GOAL_NODE = "G"


def _build_graph():
    graph = {node: [] for node in track.NODES}
    for a, b in track.EDGES:
        length = float(track.edge_len(a, b))
        graph[a].append((b, length))
        graph[b].append((a, length))
    return graph


GRAPH = _build_graph()


def neighbors(node):
    if node not in GRAPH:
        raise ValueError(f"Unknown node: {node!r}")
    return [name for name, _ in GRAPH[node]]


def _edge_length(a, b):
    for nxt, length in GRAPH[a]:
        if nxt == b:
            return length
    raise ValueError(f"No edge between {a!r} and {b!r}")


def _manhattan_to_goal(node):
    x, y = track.NODES[node]
    gx, gy = track.NODES[GOAL_NODE]
    return abs(x - gx) + abs(y - gy)


def _turn_magnitude(current_yaw, a, b):
    delta = (track.edge_heading(a, b) - current_yaw + 180) % 360 - 180
    return abs(delta)


def bfs_path(a, b):
    if a not in GRAPH or b not in GRAPH:
        raise ValueError(f"Unknown node: {a!r} or {b!r}")

    queue = deque([a])
    parent = {a: None}
    explored = 0

    while queue:
        current = queue.popleft()
        explored += 1

        if current == b:
            break

        for nxt in neighbors(current):
            if nxt not in parent:
                parent[nxt] = current
                queue.append(nxt)

    if b not in parent:
        return {
            "path": [],
            "distance_cm": math.inf,
            "explored": explored,
        }

    path = []
    node = b
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()

    distance = sum(
        _edge_length(path[i], path[i + 1])
        for i in range(len(path) - 1)
    )

    return {
        "path": path,
        "distance_cm": distance,
        "explored": explored,
    }


def greedy_path(start, goal=GOAL_NODE, start_yaw=None):
    if start not in GRAPH:
        raise ValueError(f"Unknown start node: {start!r}")
    if goal not in GRAPH:
        raise ValueError(f"Unknown goal node: {goal!r}")

    current = start
    yaw = track.START_YAW if start_yaw is None else float(start_yaw)

    visited = {start}
    stack = [start]
    visit_order = [start]
    dead_ends_entered = []
    total_distance = 0.0
    backtracks = 0

    while current != goal:
        candidates = [
            node for node in neighbors(current)
            if node not in visited
        ]

        if candidates:
            def score(node):
                estimate = _edge_length(current, node) + _manhattan_to_goal(node)
                turn = (track.edge_heading(current, node) - yaw + 180) % 360 - 180
                straight_penalty = 0 if abs(turn) < 1e-9 else 1
                return (estimate, straight_penalty, abs(turn))

            nxt = min(candidates, key=score)

            total_distance += _edge_length(current, nxt)
            yaw = track.edge_heading(current, nxt)
            current = nxt
            visited.add(current)
            stack.append(current)
            visit_order.append(current)

            if current in track.DEAD_ENDS:
                dead_ends_entered.append(current)
            continue

        # Dead end / exhausted branch: return to the DFS parent.
        if len(stack) == 1:
            break

        child = stack.pop()
        parent = stack[-1]
        total_distance += _edge_length(child, parent)
        yaw = track.edge_heading(child, parent)
        current = parent
        visit_order.append(current)
        backtracks += 1

    return {
        "visit_order": visit_order,
        "reached_goal": current == goal,
        "total_distance_cm": total_distance,
        "backtracks": backtracks,
        "dead_ends_entered": dead_ends_entered,
        "visited_nodes": sorted(visited),
    }


if __name__ == "__main__":
    b = bfs_path("S", "G")
    assert b["path"] == ["S", "J1", "J2", "J3", "G"], b
    assert b["distance_cm"] == 200, b

    g = greedy_path("S")
    assert g["reached_goal"], g
    assert g["visit_order"] == ["S", "J1", "D1", "J1", "J2", "D2", "J2", "J3", "G"], g
    assert g["dead_ends_entered"] == ["D1", "D2"], g
    assert g["total_distance_cm"] == 360, g
    assert g["backtracks"] == 2, g
    print("track_graph ok: bfs 200 cm, greedy 360 cm, dead ends", g["dead_ends_entered"])
