DIR_TO_YAW = {
    (0, 1): 90,
    (1, 0): 0,
    (0, -1): -90,
    (-1, 0): 180,
}


def _normalize_angle(angle):
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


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


def to_commands(path, world_map=None, initial_yaw=90):
    if not path or len(path) < 2:
        return []

    raw_steps = []
    current_yaw = initial_yaw

    for i in range(len(path) - 1):
        vec = _step_vector(path[i], path[i + 1])
        target_yaw = DIR_TO_YAW[vec]
        delta_deg = _normalize_angle(target_yaw - current_yaw)

        if delta_deg != 0:
            raw_steps.append({"type": "turn", "deg": delta_deg})
            current_yaw = target_yaw

        cell_val = _get_cell_val(world_map, path[i + 1])
        move_cmd = "walk" if cell_val == 2 else "follow"
        raw_steps.append({"type": move_cmd, "n": 1})

    merged = []
    for step in raw_steps:
        if step["type"] == "turn":
            merged.append(f"turn {step['deg']}")
        else:
            cmd_name = step["type"]
            if merged and merged[-1].startswith(f"{cmd_name} "):
                prev_count = int(merged[-1].split()[1])
                merged[-1] = f"{cmd_name} {prev_count + step['n']}"
            else:
                merged.append(f"{cmd_name} {step['n']}")

    return merged