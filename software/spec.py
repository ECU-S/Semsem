# spec.py -- Task 5 settings. Every other Task 5 file imports from here. Change numbers only here.
from enum import IntEnum

# ---------- actions and edge status ----------
class Action(IntEnum):
    LEFT = 0
    STRAIGHT = 1
    RIGHT = 2
    BACKTRACK = 3          # turn 180, follow to previous junction

class Edge(IntEnum):
    UNKNOWN = 0
    TRIED = 1
    DEAD = 2               # reset every episode, Q-table is not

N_ACTIONS = len(Action)
GOAL_EDGE = "J3->G"        # 'goal' reason counts only on this edge (all-black is ambiguous elsewhere)

# ---------- protocol constants ----------
WALK_AFTER_JUNCTION = 3    # ticks, moves axle over the junction before turning
MAX_FOLLOW_TICKS = 50      # protocol cap per call

# ---------- episode caps ----------
MAX_TICKS = 300
MAX_DECISIONS = 20         # junction decisions; BACKTRACK counts

# ---------- rewards ----------
# No speed term (Task 4 rule). Small per-decision cost only so loops are not free.
R_GOAL = 100.0
R_DEAD_END = -10.0         # entered a dead end
R_DECISION = -1.0          # every action
R_KNOWN_DEAD = -5.0        # took an edge already marked DEAD this episode
R_INVALID = -5.0           # action has no branch (e.g. LEFT at J2 when only RIGHT exists)
R_BLOCKED = -50.0          # ultrasonic stop, episode ends
R_TIMEOUT = -20.0          # hit MAX_TICKS or MAX_DECISIONS, episode ends

# ---------- Q-learning ----------
ALPHA = 0.2
GAMMA = 0.95
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.995          # per episode, exponential
TRAIN_EPISODES = 2000
Q_TABLE_PATH = "q_table.json"

def epsilon(episode):
    return max(EPS_END, EPS_START * EPS_DECAY ** episode)

# ---------- noise (env wrapper on top of mock noise; per call) ----------
NOISE = {
    "clean":   {"false_dead_end": 0.00, "missed_junction": 0.00, "scan_fail": 0.00},
    "nominal": {"false_dead_end": 0.02, "missed_junction": 0.02, "scan_fail": 0.02},
    "high":    {"false_dead_end": 0.08, "missed_junction": 0.08, "scan_fail": 0.08},
}
TRAIN_NOISE = "nominal"

# ---------- seeds ----------
TRAIN_SEED = 0
EVAL_SEEDS = list(range(1000, 1020))   # 20 fixed seeds, never used in training

if __name__ == "__main__":
    assert N_ACTIONS == 4
    assert abs(epsilon(0) - 1.0) < 1e-9
    assert epsilon(TRAIN_EPISODES) == EPS_END, epsilon(TRAIN_EPISODES)
    assert len(set(EVAL_SEEDS)) == 20 and TRAIN_SEED not in EVAL_SEEDS
    print("spec ok: eps at 0/1000/2000 =", round(epsilon(0), 2), round(epsilon(1000), 3), round(epsilon(2000), 3))