"""t4.py -- Task 4: GA vs PSO tuning of line-follow parameters on track v2.
Fitness = drive the real route (LEFT, RIGHT, LEFT) in the simulator on fixed tuning seeds.
No speed term. Final check on spec.EVAL_SEEDS, which tuning never sees.
Needs SWEEP_DEG in mock_robot.py. set_params is NOT in protocol v2: firmware must add it."""
import argparse
import json
import math
import random
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import mock_robot as mock
import env as envmod
import spec
from env import Env
from sim_robot import SimRobot
from robot_api import RobotError
from spec import Action

PARAM_BOUNDS = {
    "steering_gain": (5.0, 30.0),   # deg of steering per tick at |pos| = 1
    "sweep_deg": (10.0, 60.0),      # dead-end sweep angle
    "arrive_walk": (1, 6),          # ticks walked after a junction stop
}
INT_PARAMS = ("arrive_walk",)
PARAM_NAMES = tuple(PARAM_BOUNDS)
ROUTE = (Action.LEFT, Action.RIGHT, Action.LEFT)
TUNE_SEEDS = list(range(2000, 2008))     # disjoint from spec.EVAL_SEEDS (1000..1019)


@dataclass
class DecisionParams:
    steering_gain: float = 15.0          # = mock.FOLLOW_GAIN default
    sweep_deg: float = 25.0              # = mock sweep default
    arrive_walk: int = spec.WALK_AFTER_JUNCTION

    def validate(self):
        for name, (lo, hi) in PARAM_BOUNDS.items():
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{name} must be a finite number")
            if not lo <= v <= hi:
                raise ValueError(f"{name} must be between {lo} and {hi}")
        for name in INT_PARAMS:
            if float(getattr(self, name)) != int(getattr(self, name)):
                raise ValueError(f"{name} must be an integer")
            setattr(self, name, int(getattr(self, name)))
        return self

    def to_dict(self):
        self.validate()
        return asdict(self)

    def to_set_params_payload(self, msg_id=1):
        return {"id": msg_id, "cmd": "set_params", "params": self.to_dict()}

    @classmethod
    def from_dict(cls, data):
        unknown = set(data) - set(PARAM_BOUNDS)
        if unknown:
            raise ValueError(f"Unknown parameter(s): {sorted(unknown)}")
        return cls(**{**asdict(cls()), **data}).validate()


def save_params(params, path="best_params.json"):
    p = params if isinstance(params, DecisionParams) else DecisionParams.from_dict(params)
    Path(path).write_text(json.dumps(p.to_dict(), indent=2), encoding="utf-8")
    return str(path)


# ---------- evaluator: real route on the simulator ----------
@contextmanager
def applied(p):
    old = (mock.FOLLOW_GAIN, mock.SWEEP_DEG, envmod.ARRIVE_WALK)
    mock.FOLLOW_GAIN, mock.SWEEP_DEG, envmod.ARRIVE_WALK = p.steering_gain, p.sweep_deg, p.arrive_walk
    try:
        yield
    finally:
        mock.FOLLOW_GAIN, mock.SWEEP_DEG, envmod.ARRIVE_WALK = old


def run_route(seed):
    env = Env(SimRobot(seed=seed), noise="clean", seed=seed)
    events, info = 0, {"reason": "none"}
    try:
        env.reset()
        for a in ROUTE:
            _, _, done, info = env.step(a)
            events += info["reason"] not in ("junction", "goal")   # dead end / lost / invalid on the CORRECT route
            if done:
                break
    except (RuntimeError, RobotError):
        return 0.0, 3.0
    return float(info["reason"] == "goal"), float(min(events, 3))


def score(params, seeds=TUNE_SEEDS):
    """0..100: success rate minus line-recovery failures. No speed or duration term."""
    p = params if isinstance(params, DecisionParams) else DecisionParams.from_dict(params)
    with applied(p):
        runs = [run_route(s) for s in seeds]
    succ = sum(r[0] for r in runs) / len(runs)
    fail = sum(r[1] for r in runs) / len(runs)
    return round(max(0.0, min(100.0, 100.0 * succ - 15.0 * fail)), 4)


def make_fitness(seeds):
    cache = {}
    def fit(p):
        k = tuple(p.to_dict().values())
        if k not in cache:
            cache[k] = score(p, seeds)
        return cache[k]
    return fit


# ---------- GA ----------
def _random_params(rng):
    v = {}
    for n, (lo, hi) in PARAM_BOUNDS.items():
        v[n] = rng.randint(lo, hi) if n in INT_PARAMS else rng.uniform(lo, hi)
    return DecisionParams.from_dict(v)


def _blend(a, b, rng):
    av, bv, c = a.to_dict(), b.to_dict(), {}
    for n, (lo, hi) in PARAM_BOUNDS.items():
        if n in INT_PARAMS:
            c[n] = av[n] if rng.random() < 0.5 else bv[n]
        else:
            c[n] = max(lo, min(hi, av[n] + rng.uniform(-0.2, 1.2) * (bv[n] - av[n])))
    return DecisionParams.from_dict(c)


def _mutate(p, rng, rate):
    v = p.to_dict()
    for n, (lo, hi) in PARAM_BOUNDS.items():
        if rng.random() < rate:
            v[n] = rng.randint(lo, hi) if n in INT_PARAMS else max(lo, min(hi, v[n] + rng.gauss(0, 0.15 * (hi - lo))))
    return DecisionParams.from_dict(v)


def _tournament(pop, scores, rng, k=3):
    idx = rng.sample(range(len(pop)), min(k, len(pop)))
    return pop[max(idx, key=lambda i: scores[i])]


def run_ga(fit, population_size=16, generations=15, seed=42, elite_count=2, mutation_rate=0.2):
    rng = random.Random(seed)
    pop = [DecisionParams()] + [_random_params(rng) for _ in range(population_size - 1)]   # default included
    best, best_s, history = None, float("-inf"), []
    for gen in range(generations):
        sc = [fit(p) for p in pop]
        order = sorted(range(len(pop)), key=lambda i: sc[i], reverse=True)
        if sc[order[0]] > best_s:
            best_s, best = sc[order[0]], DecisionParams.from_dict(pop[order[0]].to_dict())
        history.append({"generation": gen, "best_score": best_s, "mean_score": round(sum(sc) / len(sc), 4)})
        nxt = [DecisionParams.from_dict(pop[i].to_dict()) for i in order[:elite_count]]
        while len(nxt) < population_size:
            nxt.append(_mutate(_blend(_tournament(pop, sc, rng), _tournament(pop, sc, rng), rng), rng, mutation_rate))
        pop = nxt
    return {"algorithm": "GA", "best_params": best.to_dict(), "best_score": best_s, "history": history}


# ---------- PSO ----------
def _from_unit(u):
    d = {}
    for n, c in zip(PARAM_NAMES, u):
        lo, hi = PARAM_BOUNDS[n]
        v = lo + max(0.0, min(1.0, c)) * (hi - lo)
        d[n] = max(lo, min(hi, int(round(v)))) if n in INT_PARAMS else v
    return DecisionParams.from_dict(d)


def _to_unit(p):
    d = p.to_dict()
    return [(d[n] - PARAM_BOUNDS[n][0]) / (PARAM_BOUNDS[n][1] - PARAM_BOUNDS[n][0]) for n in PARAM_NAMES]


def run_pso(fit, particles=16, iterations=15, seed=42, inertia=0.7, cognitive=1.4, social=1.4):
    rng = random.Random(seed)
    dims = len(PARAM_NAMES)
    pos = [_to_unit(DecisionParams())] + [[rng.random() for _ in range(dims)] for _ in range(particles - 1)]
    vel = [[rng.uniform(-0.1, 0.1) for _ in range(dims)] for _ in range(particles)]
    pbest = [p[:] for p in pos]
    pscore = [fit(_from_unit(p)) for p in pbest]
    g = max(range(particles), key=lambda i: pscore[i])
    gbest, gscore, history = pbest[g][:], pscore[g], []
    for it in range(iterations):
        for i in range(particles):
            for j in range(dims):
                vel[i][j] = (inertia * vel[i][j] + cognitive * rng.random() * (pbest[i][j] - pos[i][j])
                             + social * rng.random() * (gbest[j] - pos[i][j]))
                pos[i][j] = max(0.0, min(1.0, pos[i][j] + vel[i][j]))
            s = fit(_from_unit(pos[i]))
            if s > pscore[i]:
                pbest[i], pscore[i] = pos[i][:], s
                if s > gscore:
                    gbest, gscore = pos[i][:], s
        history.append({"generation": it, "best_score": gscore})
    return {"algorithm": "PSO", "best_params": _from_unit(gbest).to_dict(), "best_score": gscore, "history": history}


def plot_convergence(ga, pso, path="ga_vs_pso.png"):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(9, 5))
    plt.plot([r["best_score"] for r in ga["history"]], label="GA")
    plt.plot([r["best_score"] for r in pso["history"]], label="PSO")
    plt.xlabel("Generation / Iteration"); plt.ylabel("Fitness (0-100)")
    plt.title("GA vs PSO on track v2 (no speed term)")
    plt.grid(True); plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--particles", type=int, default=16)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=len(TUNE_SEEDS), help="tuning seeds used")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    seeds = TUNE_SEEDS[:a.seeds]
    fit = make_fitness(seeds)
    base = DecisionParams()
    print("baseline:", base.to_dict(), "tuning score:", fit(base))

    ga = run_ga(fit, a.pop, a.gens, a.seed)
    pso = run_pso(fit, a.particles, a.iters, a.seed)
    print("GA :", ga["best_score"], ga["best_params"])
    print("PSO:", pso["best_score"], pso["best_params"])

    win = ga if ga["best_score"] >= pso["best_score"] else pso
    print(f"holdout ({len(spec.EVAL_SEEDS)} eval seeds): baseline {score(base, spec.EVAL_SEEDS)}"
          f" | {win['algorithm']} best {score(win['best_params'], spec.EVAL_SEEDS)}")

    save_params(win["best_params"])
    Path("task4_results.json").write_text(json.dumps({"GA": ga, "PSO": pso}, indent=2), encoding="utf-8")
    try:
        print("saved", plot_convergence(ga, pso))
    except ImportError:
        print("matplotlib missing, plot skipped")
    print("set_params payload (firmware must implement):")
    print(json.dumps(DecisionParams.from_dict(win["best_params"]).to_set_params_payload(msg_id=21), indent=2))


if __name__ == "__main__":
    main()