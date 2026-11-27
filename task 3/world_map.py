class SLAMWorldMap:
    def __init__(self, slam, goal=(0, 0), bounds=None, allow_unknown=False):
        self.slam = slam
        self._goal = tuple(goal)
        self.allow_unknown = allow_unknown
        self.bounds = bounds  # (min_x, max_x, min_y, max_y)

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
        rx, ry = self.robot_cell()
        gx, gy = self._goal
        xs = [rx, gx] + [x for x, _ in self.slam.mapper.grid.keys()]
        ys = [ry, gy] + [y for _, y in self.slam.mapper.grid.keys()]
        return (min(xs) - 2, max(xs) + 2, min(ys) - 2, max(ys) + 2)

    def in_bounds(self, cell):
        x, y = cell
        min_x, max_x, min_y, max_y = self._compute_bounds()
        return min_x <= x <= max_x and min_y <= y <= max_y

    def get_cell_value(self, cell):
        # Task 2 grid: -1 unknown, 0 free, 1 obstacle
        return self.slam.mapper.grid.get(cell, -1)

    def is_free(self, cell):
        if not self.in_bounds(cell):
            return False
        val = self.get_cell_value(cell)
        if val in (1, 3):
            return False
        if val == -1 and not self.allow_unknown:
            return False
        return True

    def cell_cost(self, cell):
        if not self.is_free(cell):
            return float("inf")
        val = self.get_cell_value(cell)
        if val == 0:
            return 1
        if val == -1 and self.allow_unknown:
            return 2
        if val == 2:
            return 8
        return float("inf")

    def neighbors(self, cell):
        x, y = cell
        candidates = [(x, y + 1), (x, y - 1), (x + 1, y), (x - 1, y)]
        return [c for c in candidates if self.is_free(c)]


class MockWorldMap:
    def __init__(self, grid, start=(0, 0), goal=None, yaw=90):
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
        if not self.in_bounds(cell):
            return 3
        x, y = cell
        return self.grid[y][x]

    def is_free(self, cell):
        if not self.in_bounds(cell):
            return False
        x, y = cell
        return self.grid[y][x] != 3

    def cell_cost(self, cell):
        if not self.is_free(cell):
            return float("inf")
        x, y = cell
        val = self.grid[y][x]
        if val == 0:
            return 1
        if val == 1:
            return 4
        if val == 2:
            return 8
        return float("inf")

    def set_cell(self, cell, value):
        if self.in_bounds(cell):
            x, y = cell
            self.grid[y][x] = value

    def neighbors(self, cell):
        x, y = cell
        candidates = [(x, y + 1), (x, y - 1), (x + 1, y), (x - 1, y)]
        return [c for c in candidates if self.is_free(c)]

    def update(self, reply=None):
        if not reply:
            return
        if "cell" in reply and self.in_bounds(reply["cell"]):
            self._robot_cell = reply["cell"]
        if "yaw" in reply:
            self.yaw = reply["yaw"]
        if "obstacle_cell" in reply and self.in_bounds(reply["obstacle_cell"]):
            self.set_cell(reply["obstacle_cell"], 3)
        if "gap_cell" in reply and self.in_bounds(reply["gap_cell"]):
            self.set_cell(reply["gap_cell"], 1)