"""
mock_robot.py: fake ESP32 for the line-follower robot. Speaks the same protocol as the real firmware.

PROTOCOL v2
  Transport: TCP (default port 5000). One JSON object per line, "\n" terminated, UTF-8.
  Units: cm, degrees, volts. Yaw is -180..180, 0 = start heading, positive = turning left (CCW).

  Request : {"id": 7, "cmd": "follow", "n": 5}
  Success : {"id": 7, "ok": true, "yaw": 12.5, "steps": 15, "battery_v": 8.1, ...cmd-specific fields}
  Failure : {"id": 7, "ok": false, "error": "BAD_ARGS", "msg": "n must be an int 1..50"}

  Reply always echoes request "id". Every successful reply carries:
    yaw        IMU heading
    steps      cumulative ticks since reset (1 tick ~ 2 cm, calibrate on the real robot)
    battery_v  pack voltage (2S Li-ion, full ~8.2, no BMS)

  Commands
    ping | status | stop | reset      -> {}      (reset zeroes steps/yaw = new origin)
    scan                              -> {"front": cm|null}
                                         front-only ultrasonic. null = no echo within 200 cm (open space)
    line                              -> {"line": [0|1 x5], "on_line": bool, "pos": -1..1|null}
                                         index 0 = leftmost sensor. pos -1 = line under leftmost,
                                         +1 = under rightmost, null = no sensor sees the line
    walk   n (int 1..50)              -> {"done": ticks, "reason": "done"|"blocked"}
                                         straight drive, heading hold, NO line following
    follow n (int 1..50)              -> {"done": ticks, "reason": "done"|"line_lost"|"blocked"|"goal"}
                                         line following runs ON the ESP32 (closed loop, not over Wi-Fi).
                                         Stops early: line lost, obstacle, goal marker.
                                         Early stop is NOT an error, the planner needs the reason.
    turn   deg (-180..180)            -> {}      spin in place using IMU
    truth                             -> {"x": cm, "y": cm}   MOCK ONLY. Real firmware answers UNKNOWN_CMD.

  walk / follow / turn are refused with LOW_BATTERY when battery_v < 6.4.
  Error codes: BAD_JSON, UNKNOWN_CMD, BAD_ARGS, SENSOR_TIMEOUT, LOW_BATTERY
"""
import argparse, json, math, random, socket, time

STEP_CM = 2.0                     # nominal distance per tick
MAX_RANGE = 200                   # ultrasonic max range (cm)
STOP_DIST = 8                     # walk/follow halt if front obstacle closer than this (cm)
ROOM = (300, 300)
START = (20.0, 20.0)
LEAD_CM = 6.0                     # line array sits this far ahead of robot centre
LINE_LAT = [5.0, 2.5, 0.0, -2.5, -5.0]   # sensor offsets, + = left of heading, index 0 = leftmost
LINE_HALF = 1.5                   # half width of the tape (cm)
FOLLOW_GAIN = 15.0                # steering deg per tick at |pos| = 1
LOW_BATTERY_V = 6.4               # 3.2 V per cell
OBSTACLES = [(135, 14, 147, 26)]  # "book" ON the line: (x1, y1, x2, y2)

# Broken line: three pieces, two gaps (20 cm each). Robot starts on piece 1, facing +x.
TRACK = [
    [(10, 20), (90, 20)],
    [(110, 20), (170, 20), (185, 28), (195, 45), (195, 100)],
    [(195, 120), (195, 150), (189, 160), (178, 165), (138, 165)],
]
GOAL, GOAL_R = (138.0, 165.0), 4.0   # goal marker at the end of the last piece
SEGMENTS = [(p[i], p[i + 1]) for p in TRACK for i in range(len(p) - 1)]


class ProtoError(Exception):
    def __init__(self, code, msg):
        self.code, self.msg = code, msg


def wrap(a):
    return (a + 180) % 360 - 180


def seg_dist(px, py, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def on_tape(x, y):
    return any(seg_dist(x, y, a, b) <= LINE_HALF for a, b in SEGMENTS)


def line_pos(bits):
    """-1 = line under leftmost sensor, +1 = rightmost. Only call when any(bits)."""
    return -sum(l for l, b in zip(LINE_LAT, bits) if b) / sum(bits) / max(LINE_LAT) + 0.0


class World:
    def __init__(self, args):
        self.args = args
        self.obstacles = [] if args.no_book else OBSTACLES
        self.batt = args.battery
        self.reset()

    def reset(self):
        self.x, self.y = START          # true state, robot never sees x, y
        self.yaw, self.steps = 0.0, 0

    def battery_v(self):
        return round(self.batt, 2)

    def check_battery(self):
        if self.batt < LOW_BATTERY_V:
            raise ProtoError("LOW_BATTERY", f"battery {self.battery_v()} V below {LOW_BATTERY_V} V")

    def hit(self, x, y):
        w, h = ROOM
        if not (0 <= x <= w and 0 <= y <= h):
            return True
        return any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in self.obstacles)

    def ray(self, deg):
        r = math.radians(deg)
        for d in range(1, MAX_RANGE + 1):
            if self.hit(self.x + d * math.cos(r), self.y + d * math.sin(r)):
                return d
        return None

    def imu_yaw(self):
        return round(wrap(self.yaw + random.gauss(0, 0.5)), 1)

    def blocked(self):
        d = self.ray(self.yaw)
        return d is not None and d < STOP_DIST

    def sensors(self):
        r = math.radians(self.yaw)
        fx, fy, lx, ly = math.cos(r), math.sin(r), -math.sin(r), math.cos(r)
        return [1 if on_tape(self.x + LEAD_CM * fx + lat * lx, self.y + LEAD_CM * fy + lat * ly) else 0
                for lat in LINE_LAT]

    def at_goal(self):
        r = math.radians(self.yaw)
        return math.hypot(self.x + LEAD_CM * math.cos(r) - GOAL[0],
                          self.y + LEAD_CM * math.sin(r) - GOAL[1]) <= GOAL_R

    def scan(self):
        if random.random() < self.args.fail:
            raise ProtoError("SENSOR_TIMEOUT", "ultrasonic did not answer")
        d = self.ray(self.yaw)
        return {"front": None if d is None else round(max(2.0, d + random.gauss(0, 1.0)), 1)}

    def line(self):
        bits = self.sensors()
        on = any(bits)
        return {"line": bits, "on_line": on, "pos": round(line_pos(bits), 2) if on else None}

    def tick(self, steer_deg=0.0):
        self.yaw = wrap(self.yaw + steer_deg + random.gauss(0, 0.3))   # steering + drift
        step = STEP_CM * random.uniform(0.9, 1.05)                     # imperfect ticks
        r = math.radians(self.yaw)
        self.x += step * math.cos(r)
        self.y += step * math.sin(r)
        self.steps += 1
        self.batt -= 0.003
        time.sleep(self.args.step_time)

    def walk(self, n):
        done, reason = 0, "done"
        for _ in range(n):
            if self.blocked():
                reason = "blocked"
                break
            self.tick()
            done += 1
        return {"done": done, "reason": reason}

    def follow(self, n):
        done, reason = 0, "done"
        for _ in range(n):
            if self.blocked():
                reason = "blocked"
                break
            bits = self.sensors()
            if not any(bits):
                reason = "line_lost"
                break
            self.tick(-line_pos(bits) * FOLLOW_GAIN)    # line on left (pos<0) -> steer left (+)
            done += 1
            if self.at_goal():
                reason = "goal"
                break
        return {"done": done, "reason": reason}

    def turn(self, deg):
        self.yaw = wrap(self.yaw + deg * random.uniform(0.95, 1.05))   # imperfect turns
        time.sleep(abs(deg) * self.args.step_time / 10)


def dispatch(world, req):
    cmd = req.get("cmd")
    if cmd in ("ping", "status", "stop"):
        return {}
    if cmd == "scan":
        return world.scan()
    if cmd == "line":
        return world.line()
    if cmd in ("walk", "follow"):
        n = req.get("n")
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 50:
            raise ProtoError("BAD_ARGS", "n must be an int 1..50")
        world.check_battery()
        return world.walk(n) if cmd == "walk" else world.follow(n)
    if cmd == "turn":
        deg = req.get("deg")
        if not isinstance(deg, (int, float)) or isinstance(deg, bool) or not -180 <= deg <= 180:
            raise ProtoError("BAD_ARGS", "deg must be a number -180..180")
        world.check_battery()
        world.turn(deg)
        return {}
    if cmd == "reset":
        world.reset()
        return {}
    if cmd == "truth":
        return {"x": round(world.x, 1), "y": round(world.y, 1)}
    raise ProtoError("UNKNOWN_CMD", f"unknown cmd: {cmd!r}")


def ok_reply(world, body):
    return {"ok": True, **body, "yaw": world.imu_yaw(), "steps": world.steps,
            "battery_v": world.battery_v()}


def serve(conn, world, args):
    f = conn.makefile("rwb")
    for line in f:
        if args.latency:
            time.sleep(args.latency)
        rid = None
        try:
            try:
                req = json.loads(line)
            except ValueError:
                raise ProtoError("BAD_JSON", "not valid JSON")
            if not isinstance(req, dict):
                raise ProtoError("BAD_JSON", "expected a JSON object")
            rid = req.get("id")
            reply = {"id": rid, **ok_reply(world, dispatch(world, req))}
        except ProtoError as e:
            reply = {"id": rid, "ok": False, "error": e.code, "msg": e.msg}
        if random.random() < args.drop:
            continue        # command ran, reply "lost": tests the client's timeout path
        f.write((json.dumps(reply) + "\n").encode())
        f.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--latency", type=float, default=0.0, help="extra delay per command (s)")
    p.add_argument("--drop", type=float, default=0.0, help="probability a reply is lost")
    p.add_argument("--fail", type=float, default=0.0, help="probability a scan times out")
    p.add_argument("--step-time", type=float, default=0.05, help="seconds per simulated tick")
    p.add_argument("--battery", type=float, default=8.2, help="starting pack voltage (try 6.2)")
    p.add_argument("--no-book", action="store_true", help="remove the obstacle on the line")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    random.seed(args.seed)

    world = World(args)
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.port))
    srv.listen(1)
    print(f"mock robot listening on :{args.port}")
    while True:                         # one client at a time, like the real ESP32
        conn, addr = srv.accept()
        print("client connected:", addr)
        try:
            serve(conn, world, args)
        except (ConnectionError, OSError):
            pass
        print("client disconnected")   # a real robot would stop here (safety)


if __name__ == "__main__":
    main()