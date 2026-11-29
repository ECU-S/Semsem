import math
import json
OBSTACLE = 3                    # same value as world_map.py
from dataclasses import dataclass


@dataclass
class GridConfig:
    CELL_SIZE_CM: float = 10.0
    STEP_CM: float = 2.0            # SINGLE source of truth. calibrate here only
    START_X: float = 0.0            # robot-relative origin (fix 1)
    START_Y: float = 0.0
    START_YAW: float = 0.0
    YAW_DIRECTION: str = "CCW"
    YAW_OFFSET: float = 0.0
    GRID_ORIGIN_X: int = 0          # shifts cell indices only, not world coords
    GRID_ORIGIN_Y: int = 0
    MIN_RANGE_CM: float = 2.0
    MAX_RANGE_CM: float = 200.0     # >= this or None = no echo = open space
    MAX_FREE_RAY_CM: float = 100.0  # how far a "no echo" ray is trusted as free
    SENSOR_OFFSET_CM: float = 0.0   # ultrasonic ahead of robot centre
    

    def validate(self):
        if self.CELL_SIZE_CM <= 0 or self.STEP_CM <= 0:
            raise ValueError("Cell size and step size must be positive")
        if self.YAW_DIRECTION not in ("CCW", "CW"):
            raise ValueError("Invalid yaw direction")
        if not (0 < self.MIN_RANGE_CM < self.MAX_RANGE_CM):
            raise ValueError("Bad range limits")


def world_to_grid_cell(x, y, config: GridConfig):
    def to_cell(val, origin):
        cell = val / config.CELL_SIZE_CM
        nearest = round(cell)
        if abs(cell - nearest) < 1e-9:
            cell = nearest
        return math.floor(cell) + origin
    return to_cell(x, config.GRID_ORIGIN_X), to_cell(y, config.GRID_ORIGIN_Y)


class PositionTracker:
    def __init__(self, config=None):
        self.config = config or GridConfig()
        self.config.validate()
        self.reset()

    @staticmethod
    def wrap_angle(angle):
        return (angle + 180.0) % 360.0 - 180.0

    def convert_yaw(self, yaw):
        if self.config.YAW_DIRECTION == "CW":
            yaw = -yaw
        return self.wrap_angle(yaw + self.config.YAW_OFFSET)

    def world_to_grid(self, x=None, y=None):
        return world_to_grid_cell(self.x if x is None else x,
                                  self.y if y is None else y, self.config)

    def update(self, reply, direction=1, expected_id=None):
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            raise ValueError("Invalid or failed reply")
        if expected_id is not None and reply.get("id") != expected_id:
            raise ValueError("Response ID mismatch")
        if "yaw" not in reply or "steps" not in reply:
            raise ValueError("Missing yaw or steps")
        if isinstance(reply["steps"], bool):
            raise ValueError("Steps must be an integer")

        raw_yaw = float(reply["yaw"])
        steps = float(reply["steps"])
        if not (math.isfinite(raw_yaw) and math.isfinite(steps)
                and steps.is_integer() and steps >= 0):
            raise ValueError("Invalid yaw or steps value")
        if direction not in (-1, 1):
            raise ValueError("Direction must be 1 or -1")

        current_steps = int(steps)
        if current_steps < self.last_steps:
            raise ValueError("Steps counter decreased (did you reset robot without tracker.reset?)")

        movement_steps = current_steps - self.last_steps      # real ticks, NOT requested n (fix 6)
        new_yaw = self.convert_yaw(raw_yaw)

        if movement_steps > 0:
            avg_yaw = self.yaw + self.wrap_angle(new_yaw - self.yaw) / 2.0
            dist = movement_steps * self.config.STEP_CM * direction
            rad = math.radians(avg_yaw)
            self.x += dist * math.cos(rad)
            self.y += dist * math.sin(rad)

        self.last_steps = current_steps
        self.yaw = new_yaw
        return self.get_position()

    def update_json(self, json_line, direction=1, expected_id=None):
        try:
            reply = json.loads(json_line)
        except (json.JSONDecodeError, TypeError):
            raise ValueError("Invalid JSON response")
        return self.update(reply, direction, expected_id)

    def get_position(self):
        gx, gy = self.world_to_grid()
        return {"x": self.x, "y": self.y, "yaw": self.yaw, "grid_x": gx, "grid_y": gy}

    def reset(self, x=None, y=None, yaw=None, steps=0):
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("Invalid steps value")
        self.x = self.config.START_X if x is None else float(x)
        self.y = self.config.START_Y if y is None else float(y)
        init_yaw = self.config.START_YAW if yaw is None else float(yaw)
        if not all(math.isfinite(v) for v in (self.x, self.y, init_yaw)):
            raise ValueError("Invalid initial state")
        self.yaw = self.convert_yaw(init_yaw)
        self.last_steps = steps
        return self.get_position()

    def reset_from_reply(self, reply):
        """Call right after robot.reset(). Takes steps + IMU yaw from the reply (fix 3)."""
        return self.reset(yaw=reply["yaw"], steps=int(reply["steps"]))


class MapUpdater:
    """Sparse dict grid: {(gx, gy): 0 free | 1 obstacle}. Missing = unknown.
    Dict => negative coords safe, no bounds needed (fix 2)."""

    def __init__(self, config=None, sensor_angles=None):
        self.config = config or GridConfig()
        self.config.validate()
        # real robot = front ultrasonic only. add left/right only if hardware has them
        self.sensor_angles = sensor_angles or {"front": 0.0}
        self.grid = {}

    def world_to_grid(self, x, y):
        return world_to_grid_cell(x, y, self.config)

    def _classify(self, val):
        """-> ("hit", d) | ("free", None) | ("skip", None)"""
        if val is None:
            return "free", None                   # protocol: None = open space, NOT error
        if isinstance(val, bool):
            return "skip", None
        try:
            d = float(val)
        except (TypeError, ValueError):
            return "skip", None
        if not math.isfinite(d):
            return "skip", None
        if d >= self.config.MAX_RANGE_CM:
            return "free", None
        return "hit", max(d, self.config.MIN_RANGE_CM)   # clamp, don't drop

    def _ray_cells(self, x, y, angle_rad, dist):
        step = max(self.config.CELL_SIZE_CM * 0.25, 0.5)
        cells, seen, cur = [], set(), 0.0
        while True:
            c = self.world_to_grid(x + cur * math.cos(angle_rad),
                                   y + cur * math.sin(angle_rad))
            if c not in seen:
                seen.add(c)
                cells.append(c)
            if cur >= dist:
                break
            cur = min(cur + step, dist)
        return cells

    def update(self, pos, sensors):
        cfg = self.config
        rx, ry, ryaw = float(pos["x"]), float(pos["y"]), float(pos["yaw"])
        robot_cell = self.world_to_grid(rx, ry)
        yaw_r = math.radians(ryaw)
        ox = rx + cfg.SENSOR_OFFSET_CM * math.cos(yaw_r)
        oy = ry + cfg.SENSOR_OFFSET_CM * math.sin(yaw_r)

        for name, rel_deg in self.sensor_angles.items():
            if name not in sensors:
                continue
            kind, d = self._classify(sensors[name])
            if kind == "skip":
                continue
            ang = math.radians(ryaw + rel_deg)       # CCW frame: left = +90, right = -90

            if kind == "free":
                reach = min(cfg.MAX_FREE_RAY_CM, cfg.MAX_RANGE_CM)
                for c in self._ray_cells(ox, oy, ang, reach):
                    if self.grid.get(c) != OBSTACLE:
                        self.grid[c] = 0
                continue

            cells = self._ray_cells(ox, oy, ang, d)
            hit = cells[-1]
            if hit == robot_cell:
                # obstacle closer than 1 cell (mock STOP_DIST = 8 < cell 10).
                # mark first cell ahead as occupied, never the robot's own cell
                ahead = self._ray_cells(ox, oy, ang, d + cfg.CELL_SIZE_CM)
                hit = next((c for c in ahead if c != robot_cell), hit)
            for c in cells:
                if c != hit and c != robot_cell and self.grid.get(c) != OBSTACLE:
                    self.grid[c] = 0
            if hit != robot_cell:
                self.grid[hit] = OBSTACLE

        self.grid[robot_cell] = 0                    # robot stands here = free
        return self.grid


class RobotSLAM:
    def __init__(self, config=None, sensor_angles=None):
        self.config = config or GridConfig()
        self.config.validate()
        self.tracker = PositionTracker(self.config)
        self.mapper = MapUpdater(self.config, sensor_angles=sensor_angles)

    def step(self, reply, sensors=None, direction=1, expected_id=None):
        pos = self.tracker.update(reply, direction=direction, expected_id=expected_id)
        if sensors:
            self.mapper.update(pos, sensors)
        return pos, self.mapper.grid

    def reset(self, x=None, y=None, yaw=None, steps=0, clear_grid=False):
        pos = self.tracker.reset(x=x, y=y, yaw=yaw, steps=steps)
        if clear_grid:
            self.mapper.grid.clear()
        return pos

    def reset_from_reply(self, reply, clear_grid=True):
        pos = self.tracker.reset_from_reply(reply)
        if clear_grid:
            self.mapper.grid.clear()
        return pos


def plot_grid(slam, path=None, goal=None):
    import matplotlib.pyplot as plt                 # lazy import (fix 7)
    from matplotlib.patches import Rectangle
    c = slam.config.CELL_SIZE_CM
    fig, ax = plt.subplots()
    for (gx, gy), v in slam.mapper.grid.items():
        ax.add_patch(Rectangle((gx * c, gy * c), c, c,
                               color="black" if v == 1 else "#dddddd"))
    p = slam.tracker.get_position()
    ax.plot(p["x"], p["y"], "ro")
    if path:
        ax.plot([(x + .5) * c for x, _ in path], [(y + .5) * c for _, y in path], "b-")
    if goal:
        ax.plot((goal[0] + .5) * c, (goal[1] + .5) * c, "g*", markersize=15)
    ax.set_aspect("equal"); ax.autoscale_view()
    plt.show()