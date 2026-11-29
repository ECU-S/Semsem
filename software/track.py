# track.py -- single source of truth for track v2. Units: cm, degrees. Yaw 0 = +x, CCW positive.
import math

START = (20.0, 20.0)       # absolute floor coords (mock only; robot and planner use relative)
START_YAW = 0.0
GOAL = (100.0, 140.0)
GOAL_BAR_HALF = 7.5        # 15 cm transverse bar at GOAL
TAPE_W = 3.0

# Tape strips exactly as laid on the floor
TRACK = [
    [(20, 20), (100, 20)],
    [(60, 20), (60, 120)],
    [(60, 80), (140, 80)],
    [(100, 80), (100, 140)],
]
GOAL_BAR = [(GOAL[0] - GOAL_BAR_HALF, GOAL[1]), (GOAL[0] + GOAL_BAR_HALF, GOAL[1])]
TAPE_SEGMENTS = [(p[i], p[i + 1]) for p in TRACK for i in range(len(p) - 1)] + [tuple(GOAL_BAR)]

# Named points
NODES = {
    "S": (20, 20), "J1": (60, 20), "J2": (60, 80), "J3": (100, 80), "G": (100, 140),
    "D1": (100, 20), "D2": (60, 120), "D3": (140, 80),
}
JUNCTIONS = ["J1", "J2", "J3"]          # order met along the correct route
DEAD_ENDS = ["D1", "D2", "D3"]

# Edges, named "A->B". Undirected; length from coordinates.
EDGES = [("S", "J1"), ("J1", "D1"), ("J1", "J2"), ("J2", "D2"),
         ("J2", "J3"), ("J3", "D3"), ("J3", "G")]
ROUTE = [("S", "J1"), ("J1", "J2"), ("J2", "J3"), ("J3", "G")]   # correct path, 200 cm


def edge_name(a, b):
    return f"{a}->{b}"


def edge_len(a, b):
    (ax, ay), (bx, by) = NODES[a], NODES[b]
    return math.hypot(bx - ax, by - ay)


def edge_heading(a, b):
    """Yaw (deg) when travelling a -> b. Snapped to 90s, tape is axis-aligned."""
    (ax, ay), (bx, by) = NODES[a], NODES[b]
    return round(math.degrees(math.atan2(by - ay, bx - ax)) / 90) * 90 % 360 - (360 if round(math.degrees(math.atan2(by - ay, bx - ax)) / 90) * 90 % 360 > 180 else 0)


def turn_needed(current_yaw, a, b):
    """Degrees to turn (CCW +) to face edge a -> b. Result in -180..180."""
    d = edge_heading(a, b) - current_yaw
    return (d + 180) % 360 - 180


# ---- self-checks, run: python track.py ----
if __name__ == "__main__":
    tape = sum(edge_len(*s) if False else math.dist(*s) for s in TAPE_SEGMENTS)
    assert tape == 335, tape
    assert sum(edge_len(a, b) for a, b in ROUTE) == 200
    assert turn_needed(0, "J1", "J2") == 90      # J1: left
    assert turn_needed(90, "J2", "J3") == -90    # J2: right
    assert turn_needed(0, "J3", "G") == 90       # J3: left
    assert turn_needed(180, "J1", "J2") == -90   # back from D1 heading -x: J1->J2 is RIGHT
    print("track ok: tape", tape, "cm, route", sum(edge_len(a, b) for a, b in ROUTE), "cm")