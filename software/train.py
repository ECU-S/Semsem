# train.py -- Task 5 tabular Q-learning on Env. Q-table persists, edge status resets per episode.
import argparse
import json
import random
from pathlib import Path

import spec
from spec import Action
from env import Env
from sim_robot import SimRobot


def key(obs):
    return ",".join(str(x) for x in obs)       # JSON keys must be strings


class QTable:
    def __init__(self):
        self.q = {}                            # "jc,l,s,r" -> [Q per action]

    def values(self, obs):
        return self.q.setdefault(key(obs), [0.0] * spec.N_ACTIONS)

    def value(self, obs, valid):               # max Q over valid actions only
        v = self.values(obs)
        return max(v[a] for a in valid)

    def best(self, obs, valid, rng):           # greedy, random tie-break
        v = self.values(obs)
        top = max(v[a] for a in valid)
        return rng.choice([a for a in valid if v[a] == top])

    def save(self, path=spec.Q_TABLE_PATH):
        Path(path).write_text(json.dumps(self.q, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path=spec.Q_TABLE_PATH):
        t = cls()
        t.q = json.loads(Path(path).read_text(encoding="utf-8"))
        return t


def train(episodes=spec.TRAIN_EPISODES, noise="clean", seed=spec.TRAIN_SEED, report=200):
    rng = random.Random(seed)
    env = Env(SimRobot(seed=seed), noise=noise, seed=seed)
    q = QTable()
    window = []                                # (reward, reached_goal) of last `report` episodes

    for ep in range(episodes):
        obs = env.reset()
        eps = spec.epsilon(ep)
        total, done, info = 0.0, False, {}
        while not done:
            valid = env.valid_actions()
            a = rng.choice(valid) if rng.random() < eps else q.best(obs, valid, rng)
            nxt, r, done, info = env.step(a)
            target = r if done else r + spec.GAMMA * q.value(nxt, env.valid_actions())
            row = q.values(obs)
            row[a] += spec.ALPHA * (target - row[a])
            obs, total = nxt, total + r
        window.append((total, info["reason"] == "goal"))

        if (ep + 1) % report == 0:
            w = window[-report:]
            print(f"ep {ep + 1:5d} | eps {eps:.2f} | mean reward {sum(x for x, _ in w) / len(w):7.1f}"
                  f" | goal {100 * sum(g for _, g in w) / len(w):5.1f}%")
    return q


def play(q, noise="clean", seed=spec.EVAL_SEEDS[0]):
    """One greedy episode (epsilon 0). Returns (actions, reward, reason)."""
    rng = random.Random(seed)
    env = Env(SimRobot(seed=seed), noise=noise, seed=seed)
    obs, done, total, actions, info = env.reset(), False, 0.0, [], {}
    while not done:
        a = q.best(obs, env.valid_actions(), rng)
        obs, r, done, info = env.step(a)
        actions.append(Action(a).name)
        total += r
    return actions, total, info["reason"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=spec.TRAIN_EPISODES)
    p.add_argument("--noise", default="clean", choices=list(spec.NOISE))
    p.add_argument("--seed", type=int, default=spec.TRAIN_SEED)
    args = p.parse_args()

    q = train(args.episodes, args.noise, args.seed)
    q.save()
    print(f"saved {spec.Q_TABLE_PATH}: {len(q.q)} states")

    actions, total, reason = play(q)           # run 2: learned policy, no exploration
    print("greedy policy:", " ".join(actions), "| reward", total, "|", reason)
    print("policy ok" if actions == ["LEFT", "RIGHT", "LEFT"] else "policy NOT optimal, paste me this output")