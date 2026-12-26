"""Milestone B: the C++ car against mechanics/vehicle.py, step by step.

A real S.C. Field env is exported to gsbsim; both cars get a C++ twin that
starts from the Python car's state.  Then both sides are driven with the SAME
random game inputs (env.raw_control: the screen stick, Jump, Boost - as the
live action bridge sends them; plus the Action V2 channels), through the same
order as ActionV2Env._physics_step (pre_step both cars, world step, post_step
both cars).  Every car field and every body (ball, cars) must be EXACTLY equal
after every step.  The shot layer and the contacts are milestone C.

    python fast/gsbsim/check_car.py --runs 20 --steps 900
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
import gsbsim  # noqa: E402
from car_bridge import action_args, comparable, constants, state  # noqa: E402
from world_export import export_world  # noqa: E402

STICKS = [(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.03, 0.0), (0.7, 0.7)]


def body_state(b) -> tuple:
    p, v = b.position, b.linearVelocity
    return (float(p.x), float(p.y), float(b.angle), float(v.x), float(v.y), float(b.angularVelocity), bool(b.awake))


def random_control(env, team: str, rng, held: dict) -> dict:
    # inputs are held for a few frames (like a player / the policy at 10 Hz)
    if held.get(team) is None or held[team][1] <= 0:
        kind = rng.random()
        if kind < 0.8:
            s = STICKS[int(rng.integers(len(STICKS)))]
            c = env.raw_control(s[0], s[1], bool(rng.random() < 0.3), bool(rng.random() < 0.35), team=team,
                                flip_exact=bool(rng.random() < 0.5))
        else:   # the Action V2 channels (the scripted bots' path)
            c = {"move": float(rng.choice([-1.0, 0.0, 1.0])), "jump": bool(rng.random() < 0.3),
                 "boost": bool(rng.random() < 0.3), "flip_dir": (float(rng.choice([-1, 0, 1])), float(rng.choice([-1, 0, 1]))),
                 "air_roll": float(rng.choice([-1.0, 0.0, 1.0])), "air_control": float(rng.choice([-1.0, 0.0, 1.0]))}
        held[team] = (c, int(rng.integers(1, 8)))
    c, n = held[team]
    held[team] = (c, n - 1)
    return c


def run(seed: int, steps: int, team: str) -> int:
    env = ScreenEnv(arena="scfield", team=team, opponent="none", episode_seconds=120.0, max_goals=99)
    env.reset(seed=seed)
    sim, names = export_world(env)
    twins = {}
    for t in ("blue", "orange"):
        car = env.cars[t]
        car.mech_seed = int(seed * 7 + (0 if t == "blue" else 1))
        twins[t] = gsbsim.Car(sim, names[t], constants(car))
        twins[t].load(state(car))
    rng = np.random.default_rng(seed)
    held: dict = {}
    for n in range(steps):
        if n % 200 == 100:   # throw the ball at the cars now and then
            bvx, bvy = float(rng.uniform(-20, 20)), float(rng.uniform(-5, 20))
            env.ball.linearVelocity = (bvx, bvy)
            sim.set_velocity(names["ball"], bvx, bvy, float(env.ball.angularVelocity))
        controls = {t: random_control(env, t, rng, held) for t in ("blue", "orange")}
        for t in ("blue", "orange"):
            env.cars[t].pre_step(DT, controls[t])
            twins[t].pre_step(DT, *action_args(controls[t]))
        env.world.Step(DT, 8, 3)
        sim.step(DT, 8, 3)
        for t in ("blue", "orange"):
            env.cars[t].post_step(DT)
            twins[t].post_step(DT)
        for t in ("blue", "orange"):
            a, c = comparable(state(env.cars[t])), comparable(twins[t].dump())
            if a != c:
                bad = {k: (a[k], c[k]) for k in a if a[k] != c.get(k)}
                raise AssertionError(f"seed {seed} step {n + 1} car {t}: {bad}")
            if body_state(env.cars[t].body) != sim.state(names[t]):
                raise AssertionError(f"seed {seed} step {n + 1}: body {t} differs")
        if body_state(env.ball) != sim.state(names["ball"]):
            raise AssertionError(f"seed {seed} step {n + 1}: ball differs")
    return steps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=900)
    args = ap.parse_args()
    total = 0
    for i in range(args.runs):
        total += run(2000 + i, args.steps, "orange" if i % 2 == 0 else "blue")
        print(f"run {i + 1}/{args.runs} identical", flush=True)
    print(f"MILESTONE B: {args.runs} runs, {total} steps x 2 cars, every car field and body bit-identical")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
