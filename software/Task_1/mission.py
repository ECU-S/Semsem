# mission.py -- main mission loop for the line follower, written against robot_api.Robot (sim or real)
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

from robot_api import Robot, RobotError
from sim_robot import SimRobot

STEP_CM = 2.0   # nominal cm per tick; must match mock/firmware, calibrate on the real robot
LEAD_CM = 6.0   # line array sits this far ahead of the wheel centre


def wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def clear(d: Optional[float]) -> float:
    """Protocol: None = no echo within 200 cm = open space (NOT a failed scan)."""
    return float("inf") if d is None else d


@dataclass
class Pose:
    x: float = 0.0
    y: float = 0.0
    yaw_deg: float = 0.0


@dataclass
class MoveCommand:
    action: str             # follow | walk | cross | turn_left | turn_right | stop
    value: float = 0.0      # cm (follow/walk; cross = max cm to search) or degrees (turns)
    kind: str = "progress"  # progress | detour | gap  (decides which counter the distance goes to)


# ==========================================
# Dead reckoning: robot only reports steps + yaw, never x/y
# ==========================================
class Odometry:
    def __init__(self) -> None:
        self.reset_to(0, 0.0)

    def reset_to(self, steps: int, yaw: float) -> None:
        self.x = self.y = 0.0
        self.steps, self.yaw = steps, yaw

    def update(self, reply: dict[str, Any]) -> None:
        steps, yaw = reply["steps"], reply["yaw"]
        d_steps = steps - self.steps
        if d_steps > 0:
            heading = self.yaw + wrap(yaw - self.yaw) / 2   # average heading during the move
            r = math.radians(heading)
            self.x += d_steps * STEP_CM * math.cos(r)
            self.y += d_steps * STEP_CM * math.sin(r)
        self.steps, self.yaw = steps, yaw

    def pose(self) -> Pose:
        return Pose(self.x, self.y, self.yaw)


# ==========================================
# Stubs for Map & Planner teams
# ==========================================
class StubMap:
    def __init__(self) -> None:
        self.last_scan: Optional[dict[str, Any]] = None
        self.last_line: Optional[dict[str, Any]] = None
        self.last_pose: Optional[Pose] = None

    def update(self, scan: dict[str, Any], line: dict[str, Any], pose: Pose) -> None:
        self.last_scan, self.last_line, self.last_pose = scan, line, pose   # Map team replaces this


class StubPlanner:
    """Follow the line. Obstacle -> rectangle detour. Line lost -> cross the gap, then sweep, then give up."""

    def __init__(
        self,
        obstacle_cm: float = 20.0,    # front closer than this -> detour
        follow_cm: float = 20.0,      # distance per follow command
        gap_max_cm: float = 30.0,     # how far to drive blind looking for the line
        side_cm: float = 16.0,        # detour: sidestep distance
        pass_cm: float = 45.0,        # detour: distance to drive past the obstacle
        search_deg: float = 25.0,     # sweep angle when the gap crossing finds nothing
    ) -> None:
        self.obstacle_cm, self.follow_cm, self.gap_max_cm = obstacle_cm, follow_cm, gap_max_cm
        self.side_cm, self.pass_cm, self.search_deg = side_cm, pass_cm, search_deg
        self.queue: deque[MoveCommand] = deque()
        self._search = 0

    def _detour(self) -> None:
        d = "detour"
        self.queue.extend([
            MoveCommand("turn_left", 90, d),
            MoveCommand("walk", self.side_cm, d),
            MoveCommand("turn_right", 90, d),
            MoveCommand("walk", self.pass_cm, d),
            MoveCommand("turn_right", 90, d),
            MoveCommand("cross", self.side_cm + 10, d),   # drive back until the line shows up
            MoveCommand("walk", LEAD_CM, d),              # centre the wheels over the line
            MoveCommand("turn_left", 90, d),              # face along the line again
        ])

    def plan(self, map_data: StubMap, pose: Pose, last_reason: Optional[str]) -> MoveCommand:
        if self.queue:
            return self.queue.popleft()

        front = clear((map_data.last_scan or {}).get("front"))
        on_line = bool((map_data.last_line or {}).get("on_line"))

        if last_reason == "blocked" or front < self.obstacle_cm:
            self._search = 0
            self._detour()
            return self.queue.popleft()

        if on_line:
            self._search = 0
            return MoveCommand("follow", self.follow_cm, "progress")

        # line lost
        stage, self._search = self._search, self._search + 1
        if stage == 0:
            return MoveCommand("cross", self.gap_max_cm, "gap")
        if stage == 1:
            return MoveCommand("turn_left", self.search_deg, "gap")
        if stage == 2:
            return MoveCommand("turn_right", 2 * self.search_deg, "gap")
        return MoveCommand("stop")


# ==========================================
# Mission loop
# ==========================================
@dataclass
class MissionConfig:
    max_stuck_cycles: int = 10         # consecutive cycles with no position change
    max_empty_scans: int = 3           # consecutive failed scans
    max_cycles: int = 500              # hard cap so the loop can never run forever
    max_progress_cm: float = 2000.0    # hard cap on distance walked along the line
    loop_delay_sec: float = 0.02


class MissionRunner:
    def __init__(self, robot: Robot, mapper: StubMap, planner: StubPlanner, config: MissionConfig) -> None:
        self.robot, self.mapper, self.planner, self.cfg = robot, mapper, planner, config
        self.odo = Odometry()
        # three separate distance counters; none of them is ever reduced
        self.progress = 0.0   # distance followed along the line
        self.gap = 0.0        # distance driven blind across gaps / searching
        self.detour = 0.0     # distance driven in obstacle detours
        self.stuck = 0
        self.empty_scans = 0

    @staticmethod
    def _ticks(cm: float) -> int:
        return min(50, max(1, round(cm / STEP_CM)))      # protocol: n = 1..50

    def _cross(self, max_cm: float) -> dict[str, Any]:
        """Drive straight one tick at a time until the line array sees the line (or give up)."""
        reply: dict[str, Any] = {}
        for _ in range(self._ticks(max_cm)):
            reply = self.robot.walk(1)
            if reply.get("reason") == "blocked":
                return reply
            if self.robot.line().get("on_line"):
                reply["reason"] = "line_found"
                return reply
        return reply

    def _execute(self, cmd: MoveCommand) -> dict[str, Any]:
        if cmd.action == "follow":
            return self.robot.follow(self._ticks(cmd.value))
        if cmd.action == "walk":
            return self.robot.walk(self._ticks(cmd.value))
        if cmd.action == "cross":
            return self._cross(cmd.value)
        if cmd.action == "turn_left":
            return self.robot.turn(min(180.0, cmd.value))
        if cmd.action == "turn_right":
            return self.robot.turn(-min(180.0, cmd.value))
        raise ValueError(f"unknown action {cmd.action}")

    def _scan(self) -> Optional[dict[str, Any]]:
        """None = scan failed (timeout / lost reply). Any other robot error aborts the mission."""
        try:
            scan = self.robot.scan()
        except RobotError as e:
            if e.code not in ("SENSOR_TIMEOUT", "TIMEOUT"):
                raise
            self.empty_scans += 1
            print(f"[Warn] scan failed ({self.empty_scans}/{self.cfg.max_empty_scans})")
            return None
        self.empty_scans = 0
        return scan

    def _safe_stop(self) -> None:
        try:
            self.robot.stop()
        except RobotError:
            pass   # link is already down; the firmware's own safety stop has to cover this

    def run(self) -> str:
        print("\n[Mission] Started | follow the line to the goal")
        try:
            return self._run()
        except RobotError as e:
            return f"ABORTED: robot error {e.code} ({e})"
        finally:
            self._safe_stop()

    def _summary(self) -> str:
        return f"progress {self.progress:.1f} | gaps {self.gap:.1f} | detours {self.detour:.1f}"

    def _run(self) -> str:
        reply = self.robot.reset()                       # new origin: steps and yaw to zero
        self.odo.reset_to(reply["steps"], reply["yaw"])
        last_reason: Optional[str] = None

        for _ in range(self.cfg.max_cycles):
            if self.progress >= self.cfg.max_progress_cm:
                return f"ABORTED: progress limit reached ({self._summary()})"

            # 1. scan (front only) + read the line array
            scan = self._scan()
            if scan is None:
                if self.empty_scans >= self.cfg.max_empty_scans:
                    return "ABORTED: scan failed repeatedly"
                time.sleep(self.cfg.loop_delay_sec)
                continue
            line = self.robot.line()

            # 2. update map
            self.odo.update(scan)
            before = self.odo.pose()
            before_steps = self.odo.steps
            self.mapper.update(scan, line, before)

            # 3. plan
            cmd = self.planner.plan(self.mapper, before, last_reason)
            if cmd.action == "stop" or (cmd.action not in ("turn_left", "turn_right") and cmd.value <= 0):
                return f"STOPPED by planner: {self._summary()}"

            # 4. send move
            reply = self._execute(cmd)
            self.odo.update(reply)
            after = self.odo.pose()
            last_reason = reply.get("reason")

            # 5. account: each kind of motion has its own counter, none is ever reduced
            dist = (self.odo.steps - before_steps) * STEP_CM
            if cmd.kind == "progress":
                self.progress += dist
            elif cmd.kind == "gap":
                self.gap += dist
            else:
                self.detour += dist

            print(
                f"[Loop] {cmd.action:<9} {cmd.kind:<8} reason={str(last_reason):<10} | "
                f"progress={self.progress:6.1f} gap={self.gap:5.1f} detour={self.detour:5.1f} | "
                f"yaw={after.yaw_deg:6.1f} batt={reply.get('battery_v')}"
            )

            # 6. goal marker seen by the firmware
            if last_reason == "goal":
                return f"COMPLETED: goal reached ({self._summary()})"

            # 7. stuck = position not changing for N cycles in a row
            moved = math.hypot(after.x - before.x, after.y - before.y)
            self.stuck = self.stuck + 1 if moved < 0.5 else 0
            if self.stuck >= self.cfg.max_stuck_cycles:
                return f"ABORTED: stuck for {self.stuck} cycles"

            time.sleep(self.cfg.loop_delay_sec)

        return "ABORTED: max cycles reached"


# ==========================================
# Offline tests: SimRobot (same world as the mock) plus scripted faults, no network
# ==========================================
class ScriptedRobot(SimRobot):
    def __init__(self, fail_scan_from=None, link_down_at_scan=None, block_all=False, **kw):
        super().__init__(seed=1, **kw)
        self.fail_scan_from, self.link_down_at_scan, self.block_all = fail_scan_from, link_down_at_scan, block_all
        self.n_scans = 0

    def scan(self):
        self.n_scans += 1
        if self.link_down_at_scan and self.n_scans >= self.link_down_at_scan:
            raise RobotError("LINK_DOWN", "connection lost")
        if self.fail_scan_from and self.n_scans >= self.fail_scan_from:
            raise RobotError("SENSOR_TIMEOUT", "ultrasonic did not answer")
        return super().scan()

    def walk(self, steps):
        if self.block_all:
            return {**self._state(), "done": 0, "reason": "blocked"}
        return super().walk(steps)

    def follow(self, steps):
        if self.block_all:
            return {**self._state(), "done": 0, "reason": "blocked"}
        return super().follow(steps)


def run_test_suite() -> None:
    cfg = MissionConfig()

    def go(label, robot):
        print("->", label, ":", MissionRunner(robot, StubMap(), StubPlanner(), cfg).run())

    go("Scenario 1 (full track: 2 gaps + book on the line)", ScriptedRobot())
    go("Scenario 2 (gaps only, no book)", ScriptedRobot(book=False))
    go("Scenario 3 (scan keeps failing)", ScriptedRobot(fail_scan_from=2))
    go("Scenario 4 (link drops)", ScriptedRobot(link_down_at_scan=3))
    go("Scenario 5 (stuck, every move blocked)", ScriptedRobot(block_all=True))
    go("Scenario 6 (low battery)", ScriptedRobot(battery=6.2))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "real":
        from robot_factory import make_robot
        robot = make_robot("real")          # needs mock_robot.py (or the ESP32) running
        try:
            print(MissionRunner(robot, StubMap(), StubPlanner(), MissionConfig()).run())
            try:
                print("mock truth:", robot._request("truth"))   # mock only: compare with odometry
            except RobotError as e:
                print("mock truth unavailable:", e)
        finally:
            robot.close()
    else:
        run_test_suite()