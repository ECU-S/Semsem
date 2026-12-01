# deploy.py -- run Task 5 on a robot over TCP (mock_robot.py now, ESP32 later).
# mode run   : greedy from q_table.json, no learning (run 2)
# mode learn : epsilon-greedy, Q updates after every step, table saved after every episode (run 1)
# mode astar : run 1 explores blind (straight-first), A* plans on the map it built, run 2 drives the plan
import argparse
import random
from pathlib import Path

import spec
import search
from spec import Action
from env import Env
from evaluate import straight_first
from robot_api import RobotError
from robot_factory import make_robot
from train import QTable


def load_q(path, fresh):
    if fresh or not Path(path).exists():
        print("starting with an empty Q-table")
        return QTable()
    q = QTable.load(path)
    print(f"loaded {path}: {len(q.q)} states")
    return q


def run_episode(env, q, rng, eps, learn):
    obs = env.reset()
    total, done, info, actions = 0.0, False, {}, []
    while not done:
        valid = env.valid_actions()
        a = rng.choice(valid) if rng.random() < eps else q.best(obs, valid, rng)
        nxt, r, done, info = env.step(a)
        if learn:
            target = r if done else r + spec.GAMMA * q.value(nxt, env.valid_actions())
            row = q.values(obs)
            row[a] += spec.ALPHA * (target - row[a])
        actions.append(Action(a).name)
        obs, total = nxt, total + r
    return {"reason": info["reason"], "reward": total, "ticks": info["ticks"],
            "decisions": info["decisions"], "actions": actions}


def drive(env, choose):
    """One episode with any chooser: choose(env, obs) -> Action."""
    obs = env.reset()
    total, done, info, actions = 0.0, False, {}, []
    while not done:
        a = choose(env, obs)
        obs, r, done, info = env.step(a)
        actions.append(Action(a).name)
        total += r
    return {"reason": info["reason"], "reward": total, "ticks": info["ticks"],
            "decisions": info["decisions"], "actions": actions}


def show(label, res):
    print(f"  {label}: {res['reason']:<8} reward {res['reward']:6.1f} ticks {res['ticks']:3d} "
          f"| {' '.join(res['actions'])}")


def ask(args, text):
    if args.no_prompt:
        return True
    return not input(f"\n>> {text} Enter = go, q = quit: ").strip().lower().startswith("q")


def run_astar(robot, env, args, rng):
    if not ask(args, "EXPLORE run: put robot on S, on the tape, facing +x."):
        return
    res1 = drive(env, lambda e, o: straight_first(e, o, rng, None))
    robot.log.write("event", {"what": "episode", "mode": "astar_explore", **res1})
    show("explore (no map)", res1)
    plan = search.plan_actions(env)                # must run BEFORE the next reset: reset wipes the map
    if plan is None:
        print("  explore did not reach the goal, no map to plan on. Run again.")
        return
    names = [Action(a).name for a in plan["actions"]]
    robot.log.write("event", {"what": "astar_plan", "actions": names, "cost": plan["cost"]})
    print(f"  A*: {plan['map_cells']} map cells, path {plan['cost']:.0f} cells, "
          f"explored {plan['explored']} (BFS {plan['bfs_explored']}) -> {' '.join(names)}")
    if not ask(args, "PLAN run: put robot back on S."):
        return
    it = iter(plan["actions"])
    res2 = drive(env, lambda e, o: next(it, Action.STRAIGHT))
    robot.log.write("event", {"what": "episode", "mode": "astar_plan", **res2})
    show("plan run (A*)   ", res2)
    print(f"\nastar: explore {res1['ticks']} ticks reward {res1['reward']:.1f} "
          f"-> plan {res2['ticks']} ticks reward {res2['reward']:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--mode", choices=["run", "learn", "astar"], default="run")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--eps", type=float, default=0.1, help="exploration in learn mode")
    ap.add_argument("--q", default=spec.Q_TABLE_PATH, help="Q-table to load AND save")
    ap.add_argument("--fresh", action="store_true", help="ignore the existing file, start empty")
    ap.add_argument("--no-prompt", action="store_true", help="mock only: reset teleports the robot")
    ap.add_argument("--tick-time", type=float, default=0.4, help="seconds per tick, measure on hardware")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    learn = args.mode == "learn"
    eps = args.eps if learn else 0.0
    q = load_q(args.q, args.fresh) if args.mode != "astar" else None
    rng = random.Random(args.seed)
    robot = make_robot("real", host=args.host, port=args.port, tick_time=args.tick_time)
    env = Env(robot, noise="clean", seed=args.seed)   # real robot: no injected noise
    results = []

    try:
        if args.mode == "astar":
            run_astar(robot, env, args, rng)
        else:
            for i in range(args.episodes):
                if not ask(args, f"Episode {i + 1}/{args.episodes}: put robot on S, on the tape, facing +x."):
                    break
                try:
                    res = run_episode(env, q, rng, eps, learn)
                except RuntimeError as e:         # env.reset: start edge never reached J1
                    print(f"  episode skipped: {e} (robot not on S?)")
                    continue
                results.append(res)
                robot.log.write("event", {"what": "episode", "mode": args.mode, **res})
                print(f"  ep {i + 1}: {res['reason']:<8} reward {res['reward']:6.1f} "
                      f"ticks {res['ticks']:3d} | {' '.join(res['actions'])}")
                if learn:
                    q.save(args.q)
    except RobotError as e:                       # LOW_BATTERY, UNSAFE, LINK_DOWN, ...
        print(f"\nSTOPPED by robot error: {e}")
    except KeyboardInterrupt:
        print("\nCtrl+C")
    finally:
        try:
            robot.stop()
        except RobotError:
            pass                                  # link down: firmware safety stop covers it
        if learn:
            q.save(args.q)
        robot.close()

    if results:
        goals = sum(r["reason"] == "goal" for r in results)
        print(f"\n{args.mode}: {goals}/{len(results)} reached goal | "
              f"mean reward {sum(r['reward'] for r in results) / len(results):.1f} | "
              f"mean ticks {sum(r['ticks'] for r in results) / len(results):.0f}")


if __name__ == "__main__":
    main()