"""Milestone A: the C++ Box2D world against pybox2d, step by step.

The S.C. Field world of a real env is exported to gsbsim; then the ball is
launched at random (walls, corners, ramps, the elevated goals, the cars) and
the two cars move at random kinematic velocities.  After every world step the
ball and both cars must be EXACTLY equal (float32 state).

    python fast/gsbsim/check_world.py --runs 40 --steps 600
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from envs.match_env import DT  # noqa: E402
from envs.screen_env import ScreenEnv  # noqa: E402
from world_export import export_world  # noqa: E402


def state(b) -> tuple:
    p, v = b.position, b.linearVelocity
    return (float(p.x), float(p.y), float(b.angle), float(v.x), float(v.y), float(b.angularVelocity), bool(b.awake))


def run(seed: int, steps: int, team: str) -> int:
    env = ScreenEnv(arena="scfield", team=team, opponent="none", episode_seconds=120.0, max_goals=99)
    env.reset(seed=seed)
    sim, names = export_world(env)
    bodies = {"ball": env.ball, "blue": env.cars["blue"].body, "orange": env.cars["orange"].body}
    rng = np.random.default_rng(seed)
    for n in range(steps):
        if n % 45 == 0:   # a new launch of the ball and new car velocities
            bvx, bvy, w = float(rng.uniform(-28, 28)), float(rng.uniform(-10, 25)), float(rng.uniform(-20, 20))
            env.ball.linearVelocity = (bvx, bvy)
            env.ball.angularVelocity = w
            sim.set_velocity(names["ball"], bvx, bvy, w)
            for t in ("blue", "orange"):
                cvx, cvy = float(rng.uniform(-15, 15)), float(rng.uniform(-6, 6))
                cw = float(rng.uniform(-5, 5))
                bodies[t].linearVelocity = (cvx, cvy)
                bodies[t].angularVelocity = cw
                sim.set_velocity(names[t], cvx, cvy, cw)
        if n % 150 == 75:   # teleport the ball (the drills and kickoffs do this)
            x, y = float(rng.uniform(-24, 24)), float(rng.uniform(2, 20))
            env.ball.transform = ((x, y), 0.0)
            sim.set_transform(names["ball"], x, y, 0.0)
        env.world.Step(DT, 8, 3)
        sim.step(DT, 8, 3)
        for k, b in bodies.items():
            a, c = state(b), sim.state(names[k])
            if a != c:
                raise AssertionError(f"seed {seed} step {n + 1}: {k} differs\n py  {a}\n c++ {c}")
    return steps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=600)
    args = ap.parse_args()
    total = 0
    for i in range(args.runs):
        total += run(1000 + i, args.steps, "orange" if i % 2 == 0 else "blue")
    print(f"MILESTONE A: {args.runs} runs, {total} world steps, ball and cars bit-identical")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
