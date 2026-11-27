import math, json
from dataclasses import dataclass

@dataclass
class GridConfig:
    CELL_SIZE_CM: float = 10.0
    STEP_CM: float = 2.0
    START_X: float = 20.0
    START_Y: float = 20.0
    START_YAW: float = 0.0
    YAW_DIRECTION: str = "CCW"
    YAW_OFFSET: float = 0.0
    GRID_ORIGIN_X: int = 0
    GRID_ORIGIN_Y: int = 0
    MIN_RANGE_CM: float = 2.0
    MAX_RANGE_CM: float = 200.0

    def validate(self):
        if self.CELL_SIZE_CM <= 0 or self.STEP_CM <= 0:
            raise ValueError("Cell size and step size must be positive")
        if self.YAW_DIRECTION not in ("CCW", "CW"):
            raise ValueError("Invalid yaw direction")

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
        return world_to_grid_cell(self.x if x is None else x, self.y if y is None else y, self.config)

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
        if not (math.isfinite(raw_yaw) and math.isfinite(steps) and steps.is_integer() and steps >= 0):
            raise ValueError("Invalid yaw or steps value")
        if direction not in (-1, 1):
            raise ValueError("Direction must be 1 or -1")

        current_steps = int(steps)
        if current_steps < self.last_steps:
            raise ValueError("Steps counter decreased")

        movement_steps = current_steps - self.last_steps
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

class MapUpdater:
    def __init__(self, config=None, sensor_angles=None):
        self.config = config or GridConfig()
        self.config.validate()
        self.sensor_angles = sensor_angles or {"front": 0.0, "left": 90.0, "right": -90.0}
        self.grid = {}

    def world_to_grid(self, x, y):
        return world_to_grid_cell(x, y, self.config)

    def _valid_reading(self, val):
        if val is None or isinstance(val, bool):
            return None
        try:
            d = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(d) or d < self.config.MIN_RANGE_CM or d > self.config.MAX_RANGE_CM:
            return None
        return d

    def _ray_cells(self, x, y, angle_rad, dist):
        step = max(self.config.CELL_SIZE_CM * 0.25, 0.5)
        cells, seen = [], set()
        cur = 0.0
        while True:
            px = x + cur * math.cos(angle_rad)
            py = y + cur * math.sin(angle_rad)
            c = self.world_to_grid(px, py)
            if c not in seen:
                seen.add(c)
                cells.append(c)
            if cur >= dist:
                break
            cur = min(cur + step, dist)
        return cells

    def update(self, pos, sensors):
        rx, ry, ryaw = float(pos["x"]), float(pos["y"]), float(pos["yaw"])
        self.grid[self.world_to_grid(rx, ry)] = 0
        for name, rel_deg in self.sensor_angles.items():
            dist = self._valid_reading(sensors.get(name))
            if dist is None:
                continue
            ray = self._ray_cells(rx, ry, math.radians(ryaw + rel_deg), dist)
            if not ray:
                continue
            for cell in ray[:-1]:
                if self.grid.get(cell) != 1:
                    self.grid[cell] = 0
            self.grid[ray[-1]] = 1
        return self.grid

class RobotSLAM:
    def __init__(self, config=None, enable_live_view=False, sensor_angles=None):
        self.config = config or GridConfig()
        self.config.validate()
        self.tracker = PositionTracker(self.config)
        self.mapper = MapUpdater(self.config, sensor_angles=sensor_angles)
        self.view = None

    def step(self, reply, sensors=None, direction=1, expected_id=None, goal=None, path=None, pause_sec=0.05):
        pos = self.tracker.update(reply, direction=direction, expected_id=expected_id)
        if sensors:
            self.mapper.update(pos, sensors)
        return pos, self.mapper.grid

    def reset(self, x=None, y=None, yaw=None, steps=0, clear_grid=False):
        pos = self.tracker.reset(x=x, y=y, yaw=yaw, steps=steps)
        if clear_grid:
            self.mapper.grid.clear()
        return pos

print("RobotSLAM ready:", RobotSLAM)