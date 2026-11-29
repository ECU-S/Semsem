"""
hardware_test_logger.py - Task A: hardware test logger for the line-follower robot.

    python mock_robot.py                                        # start the mock first
    python hardware_test_logger.py --sim                        # all 4 tests against the mock
    python hardware_test_logger.py --host 192.168.4.1 --test 1  # real robot, Test 1 only

Test 1: 20 turns of 90 and 20 of 180 -> mean / max yaw error (deg)
Test 2: at a dead end, turn 180 and follow, 10 times -> how often it re-locks
Test 3: 20 line() reads at J1, J2, J3, a dead end tip and the goal bar
Test 4: follow into the goal bar -> does it stop, and where (cm)
SIM NOTE: reset cannot move the robot, so in --sim only Tests 1 and 4 mean anything.
Every request/reply goes to hw_test_log.jsonl. The summary goes to a timestamped CSV.
"""
import argparse, csv, json, socket, sys, time
from collections import Counter

TIMEOUT_S = 5.0
LONG_TIMEOUT_S = 30.0
LONG_CMDS = {"follow", "walk", "turn"}            # these take real time
RETRY_CMDS = {"ping", "status", "line", "scan"}   # safe to resend; movement is NEVER retried
LOG_FILE = "hw_test_log.jsonl"
CSV_FILE = time.strftime("hw_test_results_%Y%m%d_%H%M%S.csv")


class Log:
    def __init__(self, path=LOG_FILE):
        self.f = open(path, "a", encoding="utf-8")

    def write(self, direction, msg):
        self.f.write(json.dumps({"t": time.time(), "dir": direction, "msg": msg}) + "\n")
        self.f.flush()


class RobotError(Exception):
    """The robot answered ok:false (or never answered)."""


class Robot:
    def __init__(self, host, port, log):
        self.log = log
        self.next_id = 1
        self.sock = socket.create_connection((host, port), timeout=TIMEOUT_S)
        self.buf = b""

    def read_line(self):
        while b"\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("robot closed the connection")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line.decode("utf-8")

    def send(self, cmd, **args):
        self.sock.settimeout(LONG_TIMEOUT_S if cmd in LONG_CMDS else TIMEOUT_S)
        attempts = (1, 2) if cmd in RETRY_CMDS else (1,)
        for attempt in attempts:
            req = {"id": self.next_id, "cmd": cmd, **args}
            self.next_id += 1
            self.log.write("out", req)
            self.sock.sendall((json.dumps(req) + "\n").encode())
            try:
                while True:                          # skip late replies to older ids
                    reply = json.loads(self.read_line())
                    self.log.write("in", reply)
                    if reply.get("id") == req["id"]:
                        break
            except socket.timeout:
                self.log.write("event", f"timeout on {cmd} (attempt {attempt})")
                continue
            if not reply.get("ok"):
                raise RobotError(f"{cmd}: {reply.get('error')} - {reply.get('msg')}")
            return reply
        if cmd in LONG_CMDS:
            self.stop()
            raise RobotError(f"{cmd}: no reply, NOT retried (movement) - stop sent")
        raise RobotError(f"{cmd}: no reply after {len(attempts)} tries")

    def yaw(self):
        return self.send("status")["yaw"]

    def stop(self):
        try:
            self.send("stop")
        except Exception as e:
            print("WARNING: stop failed:", e)


def angle_diff(a, b):
    """Shortest signed angle from b to a, -180..180."""
    return (a - b + 180) % 360 - 180


def ask(prompt):
    ans = input(prompt).strip()
    if not sys.stdin.isatty():
        print(ans)
    return ans


def place(robot, sim, where):
    ask(f"\n>> Put the robot {where}, then press Enter ")
    if sim:
        robot.send("reset")
    robot.log.write("event", f"placed: {where}")


# Each test appends (test, measurement, value) rows to the shared list as it goes.

def test1_turns(robot, sim, rows):
    print("\n=== Test 1: turn accuracy ===")
    place(robot, sim, "on open floor with room to spin")
    for cmd_deg in (90, 180):
        errors = []
        for i in range(20):
            before = robot.yaw()
            robot.send("turn", deg=cmd_deg)
            after = robot.yaw()
            err = abs(angle_diff(angle_diff(after, before), cmd_deg))
            errors.append(err)
            print(f"  turn {cmd_deg:3d} #{i + 1:2d}: yaw {before:7.1f} -> {after:7.1f}  error {err:4.1f}")
        rows += [("1", f"turn {cmd_deg}: mean error (deg)", round(sum(errors) / len(errors), 2)),
                 ("1", f"turn {cmd_deg}: max error (deg)", round(max(errors), 2))]


def test2_relock(robot, sim, rows):
    print("\n=== Test 2: dead-end re-lock (10 trials) ===")
    if sim:
        print("  (sim: reset cannot move the robot to a dead end, numbers are meaningless)")
    relocked, ticks = 0, []
    for i in range(10):
        place(robot, sim, f"at a dead end tip, on the line (trial {i + 1}/10)")
        robot.send("turn", deg=180)
        r = robot.send("follow", n=10)
        ticks.append(r["done"])
        ans = ask(f"   follow: {r['done']} ticks, reason '{r['reason']}'. Did it re-lock on the line? (y/n) ")
        relocked += ans.lower().startswith("y")
        robot.log.write("event", {"test": 2, "trial": i + 1, "relocked": ans})
        rows[:] = [x for x in rows if x[0] != "2"] + [
            ("2", f"re-locked (of {i + 1} done)", relocked),
            ("2", "mean follow ticks after turn", round(sum(ticks) / len(ticks), 1))]


def test3_line_dump(robot, sim, rows):
    print("\n=== Test 3: line() sensor dump (20 reads per spot) ===")
    if sim:
        print("  (sim: every spot reads the start pose, numbers are meaningless)")
    for spot in ("J1", "J2", "J3", "dead end tip", "goal bar"):
        place(robot, sim, f"with the sensors over {spot}")
        bits = ["".join(str(b) for b in robot.send("line")["line"]) for _ in range(20)]
        print(f"  {spot}: {' '.join(bits)}")
        pattern, count = Counter(bits).most_common(1)[0]
        rows.append(("3", f"{spot}: most common bits (of 20)", f"{pattern} x{count}"))


def drive_route_sim(robot):
    """Sim only: S -> J1 left -> J2 right -> J3 left -> goal. Always walk 3 before turning."""
    turns = iter([90, -90, 90])
    r = {}
    for _ in range(10):
        r = robot.send("follow", n=50)
        if r["reason"] != "junction":
            return r
        robot.send("walk", n=3)
        robot.send("turn", deg=next(turns, 0))
    return r


def test4_goal(robot, sim, rows):
    print("\n=== Test 4: stop at the goal bar ===")
    if sim:
        place(robot, sim, "at the start (sim drives the whole route)")
        r = drive_route_sim(robot)
    else:
        place(robot, sim, "on the J3->G line about 30 cm before the goal bar, facing it")
        for _ in range(20):
            r = robot.send("follow", n=50)
            if r["reason"] != "done":
                break
    print(f"  follow stopped: reason '{r['reason']}'")
    rows += [("4", "stop reason", r["reason"]),
             ("4", "stopped by goal marker", "yes" if r["reason"] == "goal" else "no")]
    if sim:
        t = robot.send("truth")
        rows.append(("4", "mock truth x, y (cm)", f"{t['x']}, {t['y']}"))
    while True:
        s = ask(">> Measure where it stopped: cm relative to the bar (+ past, - before): ")
        try:
            rows.append(("4", "stop position vs bar (cm, typed)", float(s)))
            break
        except ValueError:
            print("   not a number, try again")


def main():
    p = argparse.ArgumentParser(description="Task A hardware test logger")
    p.add_argument("--sim", action="store_true", help="talk to mock_robot.py (uses reset + truth)")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--test", choices=["1", "2", "3", "4", "all"], default="all")
    args = p.parse_args()

    tests = {"1": test1_turns, "2": test2_relock, "3": test3_line_dump, "4": test4_goal}
    chosen = list(tests) if args.test == "all" else [args.test]

    log = Log()
    log.write("event", f"start: tests {chosen}, sim={args.sim}, {args.host}:{args.port}")
    try:
        robot = Robot(args.host, args.port, log)
    except OSError as e:
        sys.exit(f"Cannot connect to {args.host}:{args.port} - {e}")
    rows = []
    try:
        for t in chosen:
            tests[t](robot, args.sim, rows)
    except KeyboardInterrupt:
        print("\nCtrl+C - stopping the robot.")
    except Exception as e:
        print("\nERROR:", e, "- stopping the robot.")
        log.write("event", f"error: {e}")
    finally:
        robot.stop()

    print("\n" + "=" * 60 + f"\nSUMMARY  ({'SIM / mock' if args.sim else 'REAL robot'})\n" + "=" * 60)
    print(f"{'Test':<5}{'Measurement':<42}Value")
    for test, what, value in rows:
        print(f"{test:<5}{what:<42}{value}")
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test", "measurement", "value"])
        w.writerows(rows)
    print(f"\nSaved {CSV_FILE}; full message log in {LOG_FILE}")


if __name__ == "__main__":
    main()