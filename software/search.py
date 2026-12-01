# search.py -- Search pillar on the live robot: A* on the map the robot built itself while driving.
import math

import planner
from spec import Action
from slam import GridConfig, world_to_grid_cell
from world_map import _GridMapBase, FREE, UNKNOWN

CFG = GridConfig()


def cell(p):
    return world_to_grid_cell(p[0], p[1], CFG)


class LearnedMap(_GridMapBase):
    """Free cells = every forward leg the robot drove (dead-end spurs included). Same interface as world_map."""

    def __init__(self, env):
        self.cells = set()
        for a, b in env.legs:
            n = max(1, int(math.dist(a, b)))
            for i in range(n + 1):
                t = i / n
                self.cells.add(cell((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))))
        self.start = cell((0.0, 0.0))
        self.goal = cell(env.goal_pos)
        self.junctions = {cell(p): j for j, p in env.jpos.items()}

    def is_free(self, c):
        return c in self.cells

    def get_cell_value(self, c):
        return FREE if c in self.cells else UNKNOWN

    def goal_cell(self):
        return self.goal


def _heading(a, b):
    return {(1, 0): 0, (0, 1): 90, (-1, 0): 180, (0, -1): -90}[(b[0] - a[0], b[1] - a[1])]


def plan_actions(env):
    """Call after an episode that reached the goal. Returns A* path + LEFT/STRAIGHT/RIGHT per junction."""
    if env.goal_pos is None:
        return None
    m = LearnedMap(env)
    path, cost, explored = planner.astar(m, m.start, m.goal)
    if not path:
        return None
    actions = []
    for i in range(1, len(path) - 1):
        if path[i] in m.junctions:
            d = (_heading(path[i], path[i + 1]) - _heading(path[i - 1], path[i]) + 180) % 360 - 180
            actions.append({90: Action.LEFT, 0: Action.STRAIGHT, -90: Action.RIGHT}[d])
    _, _, bfs_explored = planner.bfs(m, m.start, m.goal)
    return {"actions": actions, "path": path, "cost": cost, "explored": explored,
            "bfs_explored": bfs_explored, "map_cells": len(m.cells)}