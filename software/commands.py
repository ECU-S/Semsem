from software.Task_1.slam import GridConfig

_CFG = GridConfig()
TICKS_PER_CELL = max(1, round(_CFG.CELL_SIZE_CM / _CFG.STEP_CM))   # 10 cm / 2 cm = 5
MAX_TICKS = 50                                                       # protocol: n = 1..50

GAP, WALK = 1, 2   # same as world_map.py

DIR_TO_YAW = {
    (0, 1): 90,
    (1, 0): 0,
    (0, -1): -90,
    (-1, 0): 180,
}


def _normalize_angle(angle):
    return (angle + 180) % 360 - 180


def _step_vector(a, b):
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    if abs(dx) + abs(dy) != 1:
        raise ValueError(f"Non-adjacent step between {a} and {b}")
    return (dx, dy)


def _get_cell_val(world_map, cell):
    if world_map is None:
        return 0
    if hasattr(world_map, "get_cell_value"):
        return world_map.get_cell_value(cell)
    if hasattr(world_map, "grid") and hasattr(world_map, "in_bounds") and world_map.in_bounds(cell):
        return world_map.grid[cell[1]][cell[0]]
    return 0


def to_commands(path, world_map=None, initial_yaw=0):
    """path = adjacent grid cells. initial_yaw = robot's REAL yaw (tracker yaw), not a guess.
    Returns strings: 'turn 90', 'follow 15', 'walk 10'. Each n is in ticks, max 50."""
    if not path or len(path) < 2:
        return []

    steps = []                       # ["turn", deg] or [cmd, ticks]
    current_yaw = initial_yaw

    for i in range(len(path) - 1):
        target_yaw = DIR_TO_YAW[_step_vector(path[i], path[i + 1])]
        delta = _normalize_angle(target_yaw - current_yaw)
        if abs(delta) > 1e-6:
            steps.append(["turn", delta])
            current_yaw = target_yaw

        val = _get_cell_val(world_map, path[i + 1])
        cmd = "walk" if val in (GAP, WALK) else "follow"   # no line there -> blind drive
        if steps and steps[-1][0] == cmd:
            steps[-1][1] += TICKS_PER_CELL
        else:
            steps.append([cmd, TICKS_PER_CELL])

    out = []
    for kind, v in steps:
        if kind == "turn":
            out.append(f"turn {v:g}")
        else:
            while v > 0:             # split long runs, protocol cap
                n = min(v, MAX_TICKS)
                out.append(f"{kind} {n}")
                v -= n
    return out