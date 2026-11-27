from world_map import UNKNOWN, FREE, GAP, WALK, OBSTACLE
UNKNOWN, FREE, GAP, WALK, OBSTACLE = -1, 0, 1, 2, 3
INF = float("inf")
COST = {UNKNOWN: 2, FREE: 1, GAP: 4, WALK: 8}   # OBSTACLE not in dict -> INF


class _GridMapBase:
    def cell_cost(self, cell):
        if not self.is_free(cell):
            return INF
        return COST.get(self.get_cell_value(cell), INF)

    def neighbors(self, cell):
        x, y = cell
        return [c for c in ((x, y + 1), (x, y - 1), (x + 1, y), (x - 1, y))
                if self.is_free(c)]


class SLAMWorldMap(_GridMapBase):
    def __init__(self, slam, goal=(0, 0), bounds=None, allow_unknown=False):
        self.slam = slam
        self._goal = tuple(goal)
        self.allow_unknown = allow_unknown
        self.bounds = bounds  # (min_x, max_x, min_y, max_y)
        self._bkey, self._bval = None, None

    @property
    def yaw(self):
        return self.slam.tracker.get_position()["yaw"]

    def robot_cell(self):
        pos = self.slam.tracker.get_position()
        return (int(pos["grid_x"]), int(pos["grid_y"]))

    def goal_cell(self):
        return self._goal

    def set_goal(self, goal):
        self._goal = tuple(goal)

    def _compute_bounds(self):
        if self.bounds is not None:
            return self.bounds
        grid = self.slam.mapper.grid
        key = (len(grid), self.robot_cell(), self._goal)
        if key != self._bkey:
            rx, ry = key[1]
            gx, gy = self._goal
            xs = [rx, gx] + [x for x, _ in grid]
            ys = [ry, gy] + [y for _, y in grid]
            self._bval = (min(xs) - 2, max(xs) + 2, min(ys) - 2, max(ys) + 2)
            self._bkey = key
        return self._bval

    def in_bounds(self, cell):
        x, y = cell
        min_x, max_x, min_y, max_y = self._compute_bounds()
        return min_x <= x <= max_x and min_y <= y <= max_y

    def get_cell_value(self, cell):
        # -1 unknown, 0 free, 1 gap, 2 walk, 3 obstacle
        return self.slam.mapper.grid.get(cell, UNKNOWN)

    def is_free(self, cell):
        if not self.in_bounds(cell):
            return False
        val = self.get_cell_value(cell)
        if val == OBSTACLE:
            return False
        if val == UNKNOWN and not self.allow_unknown:
            return False
        return True

    def mark(self, cell, value):
        """Line sensor tells us GAP/WALK cells; ultrasonic mapper only knows FREE/OBSTACLE."""
        self.slam.mapper.grid[tuple(cell)] = value


class MockWorldMap(_GridMapBase):
    def __init__(self, grid, start=(0, 0), goal=None, yaw=0):
        self.grid = [row[:] for row in grid]
        self.rows = len(self.grid)
        self.cols = len(self.grid[0]) if self.rows > 0 else 0
        self._robot_cell = start
        self._goal = goal if goal is not None else (self.cols - 1, self.rows - 1)
        self.yaw = yaw

    def robot_cell(self):
        return self._robot_cell

    def goal_cell(self):
        return self._goal

    def in_bounds(self, cell):
        x, y = cell
        return 0 <= x < self.cols and 0 <= y < self.rows

    def get_cell_value(self, cell):
        return OBSTACLE if not self.in_bounds(cell) else self.grid[cell[1]][cell[0]]

    def is_free(self, cell):
        return self.get_cell_value(cell) != OBSTACLE

    def set_cell(self, cell, value):
        if self.in_bounds(cell):
            x, y = cell
            self.grid[y][x] = value

    def update(self, reply=None):
        if not reply:
            return
        if "cell" in reply and self.in_bounds(reply["cell"]):
            self._robot_cell = reply["cell"]
        if "yaw" in reply:
            self.yaw = reply["yaw"]
        if "obstacle_cell" in reply and self.in_bounds(reply["obstacle_cell"]):
            self.set_cell(reply["obstacle_cell"], OBSTACLE)
        if "gap_cell" in reply and self.in_bounds(reply["gap_cell"]):
            self.set_cell(reply["gap_cell"], GAP)