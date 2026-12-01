# evaluate.py -- Task 5 evaluation. Same Env, same 20 held-out seeds for every policy.
import sys
import random

import spec
from spec import Action, Edge
from env import Env
from sim_robot import SimRobot
from train import QTable
import track_graph


def random_policy(env, obs, rng, q):
    return rng.choice(env.valid_actions())


def straight_first(env, obs, rng, q):
    """Online greedy: no coordinates, so try straight first, then unknown sides. Walks into dead ends."""
    valid = env.valid_actions()
    _, left, straight, right = obs
    if Action.STRAIGHT in valid and straight == Edge.UNKNOWN:
        return Action.STRAIGHT
    for a, st in ((Action.LEFT, left), (Action.RIGHT, right)):
        if a in valid and st == Edge.UNKNOWN:
            return a
    return rng.choice(valid)


def oracle(env, obs, rng, q):
    """Knows the route (what A* finds on the known grid). Upper bound."""
    return {1: Action.LEFT, 2: Action.RIGHT, 3: Action.LEFT}[obs[0]]


def q_policy(env, obs, rng, q):
    return q.best(obs, env.valid_actions(), rng)


def run_episode(policy, seed, q, noise="clean"):
    rng = random.Random(seed)
    env = Env(SimRobot(seed=seed), noise=noise, seed=seed)
    obs, done, total, dead_ends, info = env.reset(), False, 0.0, 0, {}
    while not done:
        obs, r, done, info = env.step(policy(env, obs, rng, q))
        total += r
        dead_ends += info["reason"] == "dead_end"
    return {"goal": info["reason"] == "goal", "reward": total, "ticks": info["ticks"],
            "decisions": info["decisions"], "dead_ends": dead_ends}


def evaluate(policy, q=None, noise="clean"):
    runs = [run_episode(policy, s, q, noise) for s in spec.EVAL_SEEDS]
    n = len(runs)
    return {k: sum(r[k] for r in runs) / n for k in ("goal", "reward", "ticks", "decisions", "dead_ends")}


if __name__ == "__main__":
    import sys
    noise = sys.argv[1] if len(sys.argv) > 1 else "clean"
    q = QTable.load()
    print("noise:", noise)
    print(f"{'policy':<15}{'goal %':>8}{'reward':>9}{'ticks':>8}{'decisions':>11}{'dead ends':>11}")
    for name, pol in (("random", random_policy), ("straight-first", straight_first),
                      ("q-learning", q_policy), ("oracle", oracle)):
        m = evaluate(pol, q, noise)
        print(f"{name:<15}{100 * m['goal']:>8.1f}{m['reward']:>9.1f}{m['ticks']:>8.1f}"
              f"{m['decisions']:>11.1f}{m['dead_ends']:>11.1f}")
    g, b = track_graph.greedy_path("S"), track_graph.bfs_path("S", "G")
    print(f"graph oracle: greedy {g['total_distance_cm']:.0f} cm (enters {g['dead_ends_entered']}), "
          f"A*/BFS {b['distance_cm']:.0f} cm")