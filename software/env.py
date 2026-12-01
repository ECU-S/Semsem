# env.py -- Task 5 environment. Wraps a Robot (sim / mock / real). Knows nothing about track.py.
# Also dead-reckons its own map (pos, legs, jpos, goal_pos) for the A* search in search.py.
import random

import spec
from spec import Action, Edge
from slam import GridConfig

NO_BRANCH = -1          # obs value: no branch in that direction
GOAL_JUNCTION = 3       # goal bar counts only on a forward edge leaving junction #3 (spec.GOAL_EDGE)
ARRIVE_WALK = spec.WALK_AFTER_JUNCTION
STEP_CM = GridConfig().STEP_CM
DIRS = {0: (1, 0), 90: (0, 1), 180: (-1, 0), -180: (-1, 0), -90: (0, -1)}   # exact, no trig noise


def _wrap(deg):
    """Heading arithmetic in whole degrees, result in -180..179."""
    return (int(deg) + 180) % 360 - 180


def _snap(yaw):
    """IMU yaw -> nearest multiple of 90. Tape is axis-aligned, so small turn error is thrown away."""
    return _wrap(int(round(yaw / 90.0)) * 90)


class Env:
    def __init__(self, robot, noise=spec.TRAIN_NOISE, seed=spec.TRAIN_SEED):
        self.robot = robot
        self.noise = spec.NOISE[noise]
        self.rng = random.Random(seed)

    # ---------- noise (wrapper only; real robot runs with "clean") ----------
    def _noisy(self, reason):
        if reason == "junction":
            if self.rng.random() < self.noise["false_dead_end"]:
                return "dead_end"
            if self.rng.random() < self.noise["missed_junction"]:
                self.robot.walk(ARRIVE_WALK)       # array rides past the junction
                return "done"
        return reason

    # ---------- own map: dead reckoning, relative to start (0, 0) ----------
    def _move(self, ticks):
        dx, dy = DIRS[self.heading]
        a = self.pos
        self.pos = (a[0] + ticks * STEP_CM * dx, a[1] + ticks * STEP_CM * dy)
        if self.recording:
            self.legs.append((a, self.pos))

    # ---------- low level ----------
    def _confirm_dead_end(self):
        """Debounce. Real dead end repeats on re-read. False one (junction misread) does not:
        follow right after a junction stop returns the junction again, done 0."""
        for _ in range(2):
            reply = self.robot.follow(1)
            self.ticks += reply["done"]
            self._move(reply["done"])
            reason = self._noisy(reply["reason"])
            if reason != "dead_end":
                return reason, reply
        return "dead_end", reply

    def _follow_until_event(self, noisy=True):
        """follow in chunks until the reason is not 'done'. Returns (reason, reply)."""
        for _ in range(20):
            if self.ticks >= spec.MAX_TICKS:
                return "timeout", None
            n = min(spec.MAX_FOLLOW_TICKS, spec.MAX_TICKS - self.ticks)
            reply = self.robot.follow(n)
            self.ticks += reply["done"]
            self._move(reply["done"])
            reason = self._noisy(reply["reason"]) if noisy else reply["reason"]
            if reason == "dead_end" and noisy:
                reason, reply = self._confirm_dead_end()
            if reason != "done":
                return reason, reply
        return "timeout", None

    def _face(self, target):
        delta = _wrap(target - self.heading)
        if delta:
            self.heading = _snap(self.robot.turn(delta)["yaw"])

    # ---------- arriving at junctions ----------
    def _arrive_known(self, reply):
        """Junction we already know (after backtrack / dead-end return). Axle over junction, nothing to learn."""
        self.heading = _snap(reply["yaw"])
        self.robot.walk(ARRIVE_WALK)
        self.pos = self.jpos[self.jc]              # loop closure: snap back to the recorded junction

    def _arrive(self, reply):
        """Forward arrival. Counter +1. New junction -> learn its branches."""
        self.jc += 1
        if self.jc in self.edges:                  # seen before: keep what we learned
            self._arrive_known(reply)
            return
        self.heading = _snap(reply["yaw"])
        self.robot.walk(ARRIVE_WALK)               # axle over junction, always before turning
        self._move(ARRIVE_WALK)
        self.jpos[self.jc] = self.pos
        found = {}
        for side in reply.get("branches", ["left", "right"]):    # no list = all-black stop (T from stem)
            found[_wrap(self.heading + (90 if side == "left" else -90))] = Edge.UNKNOWN
        if self.robot.line()["on_line"]:           # straight only knowable after the walk
            found[self.heading] = Edge.UNKNOWN
        self.edges[self.jc] = found
        if self.jc >= 2:
            self.back_of[self.jc] = _wrap(self.heading + 180)

    # ---------- gym-style API ----------
    def reset(self):
        r = self.robot.reset()
        self.heading = _snap(r["yaw"])
        self.ticks = self.decisions = self.jc = 0
        self.edges = {}        # jc -> {abs heading: Edge}, reset every episode (Q-table is not)
        self.back_of = {}      # jc -> abs heading of the edge back to previous junction
        self.pos = (0.0, 0.0)  # cm, relative to start
        self.legs = []         # forward legs ((x0,y0),(x1,y1)): the map search.py plans on
        self.jpos = {}         # jc -> junction position
        self.goal_pos = None
        self.recording = True
        reason, reply = self._follow_until_event(noisy=False)
        if reason != "junction":
            raise RuntimeError(f"start edge did not reach J1, got {reason}")
        self._arrive(reply)
        return self._obs()

    def _rel(self):
        h = self.heading
        return {Action.LEFT: _wrap(h + 90), Action.STRAIGHT: h, Action.RIGHT: _wrap(h - 90)}

    def valid_actions(self):
        t, e = self._rel(), self.edges[self.jc]
        out = [a for a in (Action.LEFT, Action.STRAIGHT, Action.RIGHT) if t[a] in e]
        if self.jc >= 2:
            out.append(Action.BACKTRACK)
        return out

    def _obs(self):
        t, e = self._rel(), self.edges[self.jc]
        return (self.jc,) + tuple(int(e[t[a]]) if t[a] in e else NO_BRANCH
                                  for a in (Action.LEFT, Action.STRAIGHT, Action.RIGHT))

    def step(self, action):
        action = Action(action)
        self.decisions += 1
        if action in self.valid_actions():
            reward, done, reason = self._execute(action)
        else:
            reward, done, reason = spec.R_INVALID, False, "invalid"
        if not done and self.decisions >= spec.MAX_DECISIONS:
            reward, done, reason = reward + spec.R_TIMEOUT, True, "timeout"
        if done:
            self.robot.stop()
        info = {"reason": reason, "jc": self.jc, "ticks": self.ticks, "decisions": self.decisions}
        return self._obs(), reward, done, info

    def _ended(self, reward, reason):
        if reason == "blocked":
            return reward + spec.R_BLOCKED, True, "blocked"
        return reward + spec.R_TIMEOUT, True, reason if reason == "timeout" else "lost_" + reason

    def _execute(self, action):
        reward = spec.R_DECISION

        if action == Action.BACKTRACK:             # to previous junction, counter -1
            self._face(self.back_of[self.jc])
            self.recording = False                 # return leg is not new map
            reason, reply = self._follow_until_event()
            self.recording = True
            if reason in ("junction", "goal"):     # 'goal' = all-black = T seen from its stem
                self.jc -= 1
                self._arrive_known(reply)
                return reward, False, "backtracked"
            return self._ended(reward, reason)

        target = self._rel()[action]
        edge = self.edges[self.jc]
        if edge[target] == Edge.DEAD:
            reward += spec.R_KNOWN_DEAD
        elif edge[target] == Edge.UNKNOWN:
            edge[target] = Edge.TRIED
        leaving = self.jc
        self._face(target)
        reason, reply = self._follow_until_event()

        if leaving == GOAL_JUNCTION and reason in ("junction", "goal"):
            self.goal_pos = self.pos
            return reward + spec.R_GOAL, True, "goal"   # edges out of J3 have no junction: any stop = bar
        if reason in ("junction", "goal"):              # goal elsewhere = T seen from its stem
            self._arrive(reply)
            return reward, False, "junction"
        if reason == "dead_end":                   # env backtracks itself: turn 180, follow back
            edge[target] = Edge.DEAD
            reward += spec.R_DEAD_END
            self.heading = _snap(reply["yaw"])
            self._face(_wrap(self.heading + 180))
            self.recording = False
            reason, reply = self._follow_until_event()
            self.recording = True
            if reason in ("junction", "goal"):
                self._arrive_known(reply)          # same junction, counter unchanged
                return reward, False, "dead_end"
        return self._ended(reward, reason)


if __name__ == "__main__":
    from sim_robot import SimRobot
    L, S, R = Action.LEFT, Action.STRAIGHT, Action.RIGHT

    def run(actions):
        env = Env(SimRobot(seed=1), noise="clean")
        env.reset()
        total, info = 0.0, {}
        for a in actions:
            _, r, done, info = env.step(a)
            total += r
            if done:
                break
        return total, info

    env = Env(SimRobot(seed=1), noise="clean")
    assert env.reset() == (1, Edge.UNKNOWN, Edge.UNKNOWN, NO_BRANCH), "J1 obs"
    _, r, done, info = env.step(R)                 # no right branch at J1
    assert (r, done, info["reason"]) == (spec.R_INVALID, False, "invalid"), (r, done, info)

    route, info = run([L, R, L])                   # correct route
    assert info["reason"] == "goal" and route == 3 * spec.R_DECISION + spec.R_GOAL, (route, info)

    greedy, info = run([S, R, S, L, L])            # same walk as track_graph.greedy_path
    assert info["reason"] == "goal", info
    assert greedy == 5 * spec.R_DECISION + 2 * spec.R_DEAD_END + spec.R_GOAL, greedy

    env = Env(SimRobot(seed=1), noise="clean")
    env.reset()
    for _ in range(spec.MAX_DECISIONS):
        _, r, done, info = env.step(R)
    assert done and info["reason"] == "timeout" and r == spec.R_INVALID + spec.R_TIMEOUT, (r, info)
    print("env ok: route", route, "greedy", greedy)