"""Milestone E: the whole training env with the C++ physics against the Python one.

Two copies of the same V9f training env (same spec and seeds; the C++
observation engine of phase 1 on both) are stepped with the same actions;
one keeps the Python physics, the other runs it in C++
(fast/gsbsim/sim_env.py).  Every observation, reward, end flag, the score, the
shot events and the school results must be EXACTLY equal, and after every step
the ball and both cars must hold the same numbers.

    python fast/gsbsim/check_env.py --runs 16 --steps 3000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from car_bridge import comparable, state  # noqa: E402
from fast.check_equivalence import make_spec  # noqa: E402
from fast.obs_engine import _inner as inner_screen, enable_fast_obs  # noqa: E402
from sim_env import enable_fast_physics  # noqa: E402
from training.config import load_config  # noqa: E402
from training.parallel_slots import build_env_from_spec  # noqa: E402

INFO_KEYS = ("score", "steps", "goal", "goal_team", "scorer", "terminated_reason", "school", "start_scenario")


def body(b) -> tuple:
    p, v = b.position, b.linearVelocity
    return (float(p.x), float(p.y), float(b.angle), float(v.x), float(v.y), float(b.angularVelocity), bool(b.awake))


def compare_internal(py, cpp, where: str) -> None:
    if body(py.ball) != body(cpp.ball):
        raise AssertionError(f"{where}: ball {body(py.ball)} vs {body(cpp.ball)}")
    for t in ("blue", "orange"):
        a = comparable(state(py.cars[t]))
        c = comparable(cpp.cars[t]._c.dump())
        if a != c:
            bad = {k: (a[k], c.get(k)) for k in a if a[k] != c.get(k)}
            raise AssertionError(f"{where}: car {t} {bad}")
        if body(py.cars[t].body) != body(cpp.cars[t].body):
            raise AssertionError(f"{where}: car body {t}")


def run(cfg, team: str, opponent: str, seed: int, steps: int, fast_obs: bool = True) -> tuple[int, float, float]:
    spec = make_spec(cfg, team, opponent, seed)
    cache: dict = {}
    py_env = build_env_from_spec(spec, cache)
    c_env = build_env_from_spec(spec, cache)
    if fast_obs:
        enable_fast_obs(py_env)
        enable_fast_obs(c_env)
    enable_fast_physics(c_env)
    pe, ce = inner_screen(py_env), inner_screen(c_env)
    rng = np.random.default_rng(seed + 11)
    o1, i1 = py_env.reset(seed=seed)
    o2, i2 = c_env.reset(seed=seed)
    assert np.array_equal(o1, o2), "reset obs differ"
    compare_internal(pe, ce, f"seed {seed} reset")
    t_py = t_c = 0.0
    episode_seed = seed
    for n in range(1, steps + 1):
        a = rng.integers([3, 2, 2, 5])
        t = time.perf_counter(); r1 = py_env.step(a); t_py += time.perf_counter() - t
        t = time.perf_counter(); r2 = c_env.step(a); t_c += time.perf_counter() - t
        where = f"team {team} opp {opponent} seed {seed} step {n}"
        if not np.array_equal(r1[0], r2[0]):
            i = int(np.flatnonzero(r1[0] != r2[0])[0])
            raise AssertionError(f"{where}: obs index {i}: {r1[0][i]!r} vs {r2[0][i]!r}")
        if r1[1] != r2[1] or r1[2] != r2[2] or r1[3] != r2[3]:
            raise AssertionError(f"{where}: reward/flags {r1[1:4]} vs {r2[1:4]}")
        for k in INFO_KEYS:
            if r1[4].get(k) != r2[4].get(k):
                raise AssertionError(f"{where}: info[{k}] {r1[4].get(k)!r} vs {r2[4].get(k)!r}")
        compare_internal(pe, ce, where)
        if r1[2] or r1[3]:
            episode_seed += 1000
            o1, _ = py_env.reset(seed=episode_seed)
            o2, _ = c_env.reset(seed=episode_seed)
            assert np.array_equal(o1, o2), f"{where}: reset obs differ"
            compare_internal(pe, ce, where + " (reset)")
    return steps, t_py, t_c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--config", default="training/configs/live_v9f.json")
    args = ap.parse_args()
    cfg = load_config(ROOT / args.config)
    opponents = ("policy", "chaser_strong", "keeper", "chaser")
    total, tp, tc = 0, 0.0, 0.0
    for i in range(args.runs):
        team = "orange" if i % 2 == 0 else "blue"
        n, a, b = run(cfg, team, opponents[i % 4], 7000 + i, args.steps)
        total += n; tp += a; tc += b
        print(f"OK  team {team:<6} opp {opponents[i % 4]:<13} seed {7000 + i}: {n} steps identical", flush=True)
    print(f"MILESTONE E: {total} env steps identical (obs, rewards, flags, info, ball and car states).  "
          f"env step time: python physics {tp:.1f}s, C++ physics {tc:.1f}s -> x{tp / max(tc, 1e-9):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
