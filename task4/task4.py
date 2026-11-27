"""Task 4 (All-in-one): Decision parameters, GA & PSO optimizer, map/planner adapters,
JSON export for `set_params`, convergence plot, and CLI runner.

Note: The default track evaluator is a temporary deterministic surrogate until
the multi-branch / dead-end track simulator evaluator is connected.
Fitness intentionally excludes speed, duration, or shortest-path distance.
"""

from __future__ import annotations

import argparse
import json
import math
import importlib
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "gap_cost": (3.0, 5.0),
    "unknown_cost": (6.0, 15.0),
    "dead_end_steps": (2, 20),
    "lost_line_limit": (1, 6),
    "gap_cross_steps": (2, 25),
    "search_width": (10.0, 90.0),
    "steering_gain": (5.0, 30.0),
}

INT_PARAMS = ("dead_end_steps", "lost_line_limit", "gap_cross_steps")
PARAM_NAMES = tuple(PARAM_BOUNDS.keys())

DEFAULT_TRACKS: list[dict[str, Any]] = [
    {"name": "straight", "gap_steps": 0, "branches": 0, "dead_ends": 0, "noise": 0.0},
    {"name": "single_gap", "gap_steps": 8, "branches": 0, "dead_ends": 0, "noise": 0.05},
    {"name": "gap_and_obstacle", "gap_steps": 14, "branches": 0, "dead_ends": 0, "noise": 0.10},
    {"name": "false_branches", "gap_steps": 5, "branches": 3, "dead_ends": 2, "noise": 0.10},
    {"name": "closed_route", "gap_steps": 10, "branches": 3, "dead_ends": 3, "noise": 0.15},
]


def _is_int_value(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value) and value.is_integer()
    return False


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


@dataclass
class DecisionParams:
    gap_cost: float = 4.0
    unknown_cost: float = 10.0
    dead_end_steps: int = 6
    lost_line_limit: int = 3
    gap_cross_steps: int = 15
    search_width: float = 30.0
    steering_gain: float = 15.0

    def validate(self) -> "DecisionParams":
        values = asdict(self)
        for name, (low, high) in PARAM_BOUNDS.items():
            val = values[name]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite number")
            if not (low <= float(val) <= high):
                raise ValueError(f"{name} must be between {low} and {high}")
        for name in INT_PARAMS:
            if not _is_int_value(values[name]):
                raise ValueError(f"{name} must be an integer")
            values[name] = int(values[name])
            setattr(self, name, values[name])
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    def to_set_params_payload(self, msg_id: int = 1) -> dict[str, Any]:
        return {"id": msg_id, "cmd": "set_params", "params": self.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DecisionParams":
        if not isinstance(data, Mapping):
            raise ValueError("params must be a JSON object")
        allowed = set(PARAM_BOUNDS.keys())
        unknown = set(data.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown parameter(s): {', '.join(sorted(unknown))}")

        values = asdict(cls())
        values.update(data)
        for key in INT_PARAMS:
            if not _is_int_value(values[key]):
                raise ValueError(f"{key} must be an integer")
            values[key] = int(values[key])

        return cls(**values).validate()


def load_params(path: str | Path = "best_params.json") -> DecisionParams:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return DecisionParams.from_dict(raw)


def save_params(params: DecisionParams | Mapping[str, Any], path: str | Path = "best_params.json") -> str:
    p = params if isinstance(params, DecisionParams) else DecisionParams.from_dict(params)
    out_path = Path(path)
    out_path.write_text(json.dumps(p.to_dict(), indent=2), encoding="utf-8")
    return str(out_path)


def surrogate_track_result(params: DecisionParams, track: Mapping[str, Any]) -> dict[str, float]:
    """Temporary deterministic surrogate evaluator (normalized metrics in [0, 1])."""
    gap = float(track.get("gap_steps", 0))
    branches = int(track.get("branches", 0))
    dead_ends = int(track.get("dead_ends", 0))
    noise = float(track.get("noise", 0.0))

    gap_recovery = 1.0 if gap <= 0 else _clamp01(
        min(params.gap_cross_steps, params.dead_end_steps * 2) / max(gap, 1.0)
    )
    recovery_penalty = _clamp01(noise * 1.5 + max(0, 2 - params.lost_line_limit) * 0.08)
    recovery_success = _clamp01(gap_recovery - recovery_penalty)

    exploration = _clamp01((16.0 - params.unknown_cost) / 10.0)
    branch_risk = _clamp01(
        branches * (0.10 + exploration * 0.12)
        + max(0.0, 25.0 - params.search_width) / 250.0
    )
    branch_penalty = _clamp01(branch_risk * (1.0 + dead_ends / 3.0))

    steering_error = abs(params.steering_gain - 15.0) / 25.0
    collision_risk = _clamp01(
        noise * 1.5
        + steering_error * 0.18
        + max(0.0, float(params.gap_cross_steps) - 18.0) * 0.012
    )
    planner_risk = abs(params.gap_cost - 4.0) / 4.0

    success = _clamp01(
        1.0
        - 0.55 * (1.0 - recovery_success)
        - 0.25 * branch_penalty
        - 0.20 * collision_risk
        - 0.05 * planner_risk
    )

    return {
        "success": success,
        "wrong_branches": branch_penalty,
        "line_recovery_failures": 1.0 - recovery_success,
        "collisions": collision_risk,
    }


EvaluatorFn = Callable[[DecisionParams, Mapping[str, Any]], Mapping[str, Any]]


def score(
    params: DecisionParams | Mapping[str, Any],
    tracks: Iterable[Mapping[str, Any]] = DEFAULT_TRACKS,
    evaluator: Optional[EvaluatorFn] = None,
) -> float:
    """Fitness score in [0, 100]: mean success percentage minus weighted penalties."""
    p = params if isinstance(params, DecisionParams) else DecisionParams.from_dict(params)
    track_list = list(tracks)
    if not track_list:
        raise ValueError("tracks must contain at least one test track")

    evaluate = evaluator or surrogate_track_result
    successes, wrong, recovery, collisions = [], [], [], []

    for track in track_list:
        m = evaluate(p, track)
        if not isinstance(m, Mapping):
            raise ValueError("evaluator must return a mapping of normalized metrics")

        def metric(name: str) -> float:
            value = m.get(name, 0.0)
            if isinstance(value, bool):
                value = float(value)
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"evaluator metric '{name}' must be a number in [0, 1]") from exc
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"evaluator metric '{name}' must be finite and in [0, 1]")
            return value

        successes.append(metric("success"))
        wrong.append(metric("wrong_branches"))
        recovery.append(metric("line_recovery_failures"))
        collisions.append(metric("collisions"))

    n = len(track_list)
    raw = (
        100.0 * (sum(successes) / n)
        - 12.0 * (sum(wrong) / n)
        - 15.0 * (sum(recovery) / n)
        - 25.0 * (sum(collisions) / n)
    )
    return round(max(0.0, min(100.0, raw)), 4)


def _random_params(rng: random.Random) -> DecisionParams:
    values: dict[str, Any] = {}
    for name, (lo, hi) in PARAM_BOUNDS.items():
        if name in INT_PARAMS:
            values[name] = rng.randint(int(lo), int(hi))
        else:
            values[name] = rng.uniform(lo, hi)
    return DecisionParams.from_dict(values)


def _blend(a: DecisionParams, b: DecisionParams, rng: random.Random) -> DecisionParams:
    av, bv = a.to_dict(), b.to_dict()
    child: dict[str, Any] = {}
    for name in PARAM_NAMES:
        if name in INT_PARAMS:
            child[name] = av[name] if rng.random() < 0.5 else bv[name]
        else:
            alpha = rng.uniform(-0.2, 1.2)
            lo, hi = PARAM_BOUNDS[name]
            val = max(lo, min(hi, av[name] + alpha * (bv[name] - av[name])))
            child[name] = val
    return DecisionParams.from_dict(child)


def _mutate(p: DecisionParams, rng: random.Random, rate: float = 0.15) -> DecisionParams:
    values = p.to_dict()
    for name, (lo, hi) in PARAM_BOUNDS.items():
        if rng.random() < rate:
            if name in INT_PARAMS:
                values[name] = rng.randint(int(lo), int(hi))
            else:
                span = hi - lo
                val = values[name] + rng.gauss(0.0, 0.15 * span)
                values[name] = max(lo, min(hi, val))
    return DecisionParams.from_dict(values)


def _tournament(
    population: list[DecisionParams],
    scores: list[float],
    rng: random.Random,
    k: int = 3,
) -> DecisionParams:
    indices = rng.sample(range(len(population)), min(k, len(population)))
    best_idx = max(indices, key=lambda idx: scores[idx])
    return population[best_idx]


def run_ga(
    tracks: Optional[Iterable[Mapping[str, Any]]] = None,
    population_size: int = 40,
    generations: int = 60,
    seed: int = 42,
    elite_count: int = 2,
    mutation_rate: float = 0.15,
    evaluator: Optional[EvaluatorFn] = None,
) -> dict[str, Any]:
    if population_size < 4 or generations < 1:
        raise ValueError("population_size must be >= 4 and generations >= 1")
    if (
        isinstance(mutation_rate, bool)
        or not isinstance(mutation_rate, (int, float))
        or not math.isfinite(float(mutation_rate))
        or not 0.0 <= mutation_rate <= 1.0
    ):
        raise ValueError("mutation_rate must be a finite number between 0 and 1")
    if not (1 <= elite_count < population_size):
        raise ValueError("elite_count must be between 1 and population_size - 1")

    track_list = DEFAULT_TRACKS if tracks is None else list(tracks)
    rng = random.Random(seed)
    population = [_random_params(rng) for _ in range(population_size)]

    best_params: Optional[DecisionParams] = None
    best_score = float("-inf")
    history: list[dict[str, Any]] = []

    for gen in range(generations):
        gen_scores = [score(ind, track_list, evaluator) for ind in population]
        ranked_indices = sorted(range(population_size), key=lambda idx: gen_scores[idx], reverse=True)

        top_idx = ranked_indices[0]
        if gen_scores[top_idx] > best_score:
            best_score = gen_scores[top_idx]
            best_params = DecisionParams.from_dict(population[top_idx].to_dict())

        history.append(
            {
                "generation": gen,
                "best_score": gen_scores[top_idx],
                "mean_score": round(sum(gen_scores) / population_size, 4),
                "best_params": population[top_idx].to_dict(),
            }
        )

        next_pop = [DecisionParams.from_dict(population[idx].to_dict()) for idx in ranked_indices[:elite_count]]
        while len(next_pop) < population_size:
            p1 = _tournament(population, gen_scores, rng)
            p2 = _tournament(population, gen_scores, rng)
            child = _mutate(_blend(p1, p2, rng), rng, rate=mutation_rate)
            next_pop.append(child)
        population = next_pop

    final_scores = [score(ind, track_list, evaluator) for ind in population]
    final_best_idx = max(range(population_size), key=lambda idx: final_scores[idx])
    if final_scores[final_best_idx] > best_score:
        best_score = final_scores[final_best_idx]
        best_params = DecisionParams.from_dict(population[final_best_idx].to_dict())

    assert best_params is not None
    return {
        "algorithm": "GA",
        "best_params": best_params.to_dict(),
        "best_score": best_score,
        "history": history,
    }


def _from_unit_vector(u: list[float]) -> DecisionParams:
    if len(u) != len(PARAM_NAMES):
        raise ValueError(f"unit vector must contain exactly {len(PARAM_NAMES)} values")
    d: dict[str, Any] = {}
    for name, coord in zip(PARAM_NAMES, u):
        if isinstance(coord, bool) or not isinstance(coord, (int, float)) or not math.isfinite(float(coord)):
            raise ValueError("unit-vector coordinates must be finite numbers")
        lo, hi = PARAM_BOUNDS[name]
        val = lo + max(0.0, min(1.0, float(coord))) * (hi - lo)
        if name in INT_PARAMS:
            val = int(round(val))
            val = max(int(lo), min(int(hi), val))
        d[name] = val
    return DecisionParams.from_dict(d)


def run_pso(
    tracks: Optional[Iterable[Mapping[str, Any]]] = None,
    particles: int = 35,
    iterations: int = 60,
    seed: int = 42,
    inertia: float = 0.7,
    cognitive: float = 1.4,
    social: float = 1.4,
    evaluator: Optional[EvaluatorFn] = None,
) -> dict[str, Any]:
    if particles < 3 or iterations < 1:
        raise ValueError("particles must be >= 3 and iterations >= 1")
    for name, value in (("inertia", inertia), ("cognitive", cognitive), ("social", social)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number")

    track_list = DEFAULT_TRACKS if tracks is None else list(tracks)
    rng = random.Random(seed)
    dims = len(PARAM_NAMES)

    positions = [[rng.random() for _ in range(dims)] for _ in range(particles)]
    velocities = [[rng.uniform(-0.1, 0.1) for _ in range(dims)] for _ in range(particles)]

    pbest = [pos[:] for pos in positions]
    pbest_scores = [score(_from_unit_vector(pos), track_list, evaluator) for pos in pbest]

    g_idx = max(range(particles), key=lambda i: pbest_scores[i])
    gbest = pbest[g_idx][:]
    gbest_score = pbest_scores[g_idx]

    history: list[dict[str, Any]] = []
    for it in range(iterations):
        for i in range(particles):
            for j in range(dims):
                r1, r2 = rng.random(), rng.random()
                velocities[i][j] = (
                    inertia * velocities[i][j]
                    + cognitive * r1 * (pbest[i][j] - positions[i][j])
                    + social * r2 * (gbest[j] - positions[i][j])
                )
                positions[i][j] = max(0.0, min(1.0, positions[i][j] + velocities[i][j]))

            cur_score = score(_from_unit_vector(positions[i]), track_list, evaluator)
            if cur_score > pbest_scores[i]:
                pbest[i] = positions[i][:]
                pbest_scores[i] = cur_score
                if cur_score > gbest_score:
                    gbest = positions[i][:]
                    gbest_score = cur_score

        history.append({"generation": it, "best_score": round(gbest_score, 4)})

    best_params = _from_unit_vector(gbest)
    return {
        "algorithm": "PSO",
        "best_params": best_params.to_dict(),
        "best_score": score(best_params, track_list, evaluator),
        "history": history,
    }


def apply_to_planner(params: DecisionParams | Mapping[str, Any], planner: Any) -> Any:
    p = params if isinstance(params, DecisionParams) else DecisionParams.from_dict(params)
    planner.task4_params = p.to_dict()
    planner.dead_end_steps = p.dead_end_steps
    planner.lost_line_limit = p.lost_line_limit
    planner.gap_cross_steps = p.gap_cross_steps
    planner.search_width = p.search_width
    planner.steering_gain = p.steering_gain
    return planner


def apply_to_world_map(params: DecisionParams | Mapping[str, Any], world_map: Any) -> Any:
    """Apply tuned gap/unknown costs cleanly to Task-2/Task-3 map objects."""
    p = params if isinstance(params, DecisionParams) else DecisionParams.from_dict(params)
    # Keep the original callbacks so applying Task 4 more than once does not
    # wrap the already-configured callbacks recursively.
    orig_is_free = getattr(world_map, "_task4_original_is_free", world_map.is_free)
    orig_cost = getattr(world_map, "_task4_original_cell_cost", world_map.cell_cost)
    world_map._task4_original_is_free = orig_is_free
    world_map._task4_original_cell_cost = orig_cost
    has_allow_unknown = hasattr(world_map, "allow_unknown")

    def configured_is_free(cell: Any) -> bool:
        val = world_map.get_cell_value(cell) if hasattr(world_map, "get_cell_value") else None
        if val == -1 and has_allow_unknown and not getattr(world_map, "allow_unknown", False):
            if hasattr(world_map, "in_bounds") and not world_map.in_bounds(cell):
                return False
            return True
        return orig_is_free(cell)

    def configured_cell_cost(cell: Any) -> float:
        if not configured_is_free(cell):
            return float("inf")
        val = world_map.get_cell_value(cell) if hasattr(world_map, "get_cell_value") else None
        if val == -1 or (not has_allow_unknown and val == 2):
            return float(p.unknown_cost)
        if val == 2 or (not has_allow_unknown and val == 1):
            return float(p.gap_cost)
        return orig_cost(cell)

    world_map.is_free = configured_is_free
    world_map.cell_cost = configured_cell_cost
    return world_map


def save_results(ga_result: dict[str, Any], pso_result: dict[str, Any], path: str | Path = "task4_results.json") -> str:
    payload = {"GA": ga_result, "PSO": pso_result}
    out_path = Path(path)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(out_path)


def export_best_params(result: Mapping[str, Any], path: str | Path = "best_params.json") -> str:
    return save_params(result["best_params"], path)


def plot_convergence(
    ga_result: Mapping[str, Any],
    pso_result: Mapping[str, Any],
    path: str | Path = "ga_vs_pso.png",
) -> str:
    # Load matplotlib dynamically so the optimizer remains usable even when
    # the optional plotting dependency is not installed.
    plt = importlib.import_module("matplotlib.pyplot")

    ga_curve = [row["best_score"] for row in ga_result["history"]]
    pso_curve = [row["best_score"] for row in pso_result["history"]]

    plt.figure(figsize=(9, 5))
    plt.plot(range(len(ga_curve)), ga_curve, label="GA")
    plt.plot(range(len(pso_curve)), pso_curve, label="PSO")
    plt.xlabel("Generation / Iteration")
    plt.ylabel("Fitness score (0-100)")
    plt.title("GA vs PSO convergence (no speed term)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 4 GA vs PSO parameter optimization.")
    parser.add_argument("--pop", type=int, default=40, help="GA population size")
    parser.add_argument("--gens", type=int, default=60, help="GA generations")
    parser.add_argument("--particles", type=int, default=35, help="PSO particle count")
    parser.add_argument("--iters", type=int, default=60, help="PSO iterations")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--best-out", default="best_params.json", help="Output path for best params")
    parser.add_argument("--results-out", default="task4_results.json", help="Output path for full results")
    parser.add_argument("--plot-out", default="ga_vs_pso.png", help="Output path for convergence plot")
    args = parser.parse_args()

    tracks = DEFAULT_TRACKS
    baseline = DecisionParams()
    print("Manual baseline:", baseline.to_dict())
    print("Manual baseline score:", score(baseline, tracks))

    ga = run_ga(tracks, population_size=args.pop, generations=args.gens, seed=args.seed)
    pso = run_pso(tracks, particles=args.particles, iterations=args.iters, seed=args.seed)

    print("GA:", ga["best_score"], ga["best_params"])
    print("PSO:", pso["best_score"], pso["best_params"])

    winner = ga if ga["best_score"] >= pso["best_score"] else pso
    export_best_params(winner, args.best_out)
    save_results(ga, pso, args.results_out)

    try:
        plot_convergence(ga, pso, args.plot_out)
        print(f"Saved {args.plot_out}")
    except (ImportError, ModuleNotFoundError):
        print("matplotlib is not installed; convergence plot skipped. Install it with: python -m pip install matplotlib")

    print(f"Saved {args.best_out} and {args.results_out}")
    print("set_params payload:")
    print(json.dumps(DecisionParams.from_dict(winner["best_params"]).to_set_params_payload(msg_id=21), indent=2))


if __name__ == "__main__":
    main()
