"""Bit-for-bit check: the C++ observation engine against the Python pipeline.

Two copies of the same V9f training env (same spec, same seeds) are stepped
with the same action sequence; one uses the Python bridge, the other the C++
engine (fast/obs_engine.py).  Every observation, reward and end flag must be
EXACTLY equal, and the projector's random streams must end in the same state.

    python fast/check_equivalence.py --episodes 20 --steps 3000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from fast.obs_engine import _inner, enable_fast_obs  # noqa: E402
from training.checkpoints import sha256_file  # noqa: E402
from training.config import load_config  # noqa: E402
from training.parallel_slots import build_env_from_spec  # noqa: E402

CHAMP = ROOT / "evaluation_artifacts/auto_strength/live_v9c_20261212-113956/checkpoints/iter_000480.npz"


def make_spec(cfg, team: str, opponent: str, seed: int) -> dict:
    e, rw = cfg.env, cfg.reward
    reward = dict(hold_mode=rw.hold_mode, hold_potential=rw.hold_potential, hold_gamma=cfg.ppo.gamma,
                  shot_proxy_legacy_units=rw.shot_proxy_legacy_units, manoeuvre_scale=rw.manoeuvre_scale,
                  defence_scale=rw.defence_scale, touch_height_scale=rw.touch_height,
                  touch_height_cap=rw.touch_height_cap)
    common = dict(arena=e.arena, team=team, episode_seconds=e.episode_seconds, max_goals=e.max_goals,
                  projector_seed=seed, action_repeat=e.action_repeat, obs_delay_max_steps=e.obs_delay_max_steps,
                  obs_drop_max=e.obs_drop_max, heading_mode=e.heading_mode, velocity_mode=e.velocity_mode,
                  stop_frac_max=e.stop_frac_max, random_start_prob=e.random_start_prob,
                  random_restart_after_goal=e.random_restart_after_goal, mirror_blue=e.mirror_blue,
                  memory=e.memory, opponent_decide_every=e.opponent_decide_every,
                  physics_randomization=e.physics_randomization, obs_noise=e.obs_noise,
                  act_delay_max_steps=e.act_delay_max_steps, decision_jitter=e.decision_jitter,
                  absolute_ground=e.absolute_ground, school=dict(e.school))
    if opponent == "policy":
        opp = {"kind": "policy", "checkpoint": str(CHAMP), "sha256": sha256_file(CHAMP),
               "rng_seed": seed + 1, "greedy": False}
    else:
        opp = {"kind": "scripted", "scripted_kind": opponent}
    return {"common": common, "reward": reward, "opponent": opp}


def run(cfg, team: str, opponent: str, seed: int, steps: int, modes: tuple | None = None) -> tuple[int, float, float]:
    spec = make_spec(cfg, team, opponent, seed)
    if modes:
        spec["common"]["heading_mode"], spec["common"]["velocity_mode"] = modes
    cache: dict = {}
    py_env = build_env_from_spec(spec, cache)
    c_env = enable_fast_obs(build_env_from_spec(spec, cache))
    rng = np.random.default_rng(seed + 7)
    o1, _ = py_env.reset(seed=seed)
    o2, _ = c_env.reset(seed=seed)
    assert np.array_equal(o1, o2), f"reset obs differ (seed {seed})"
    t_py = t_c = 0.0
    n = 0
    episode_seed = seed
    for n in range(1, steps + 1):
        a = rng.integers([3, 2, 2, 5])
        t = time.perf_counter(); r1 = py_env.step(a); t_py += time.perf_counter() - t
        t = time.perf_counter(); r2 = c_env.step(a); t_c += time.perf_counter() - t
        if not np.array_equal(r1[0], r2[0]):
            i = int(np.flatnonzero(r1[0] != r2[0])[0])
            raise AssertionError(f"obs differ at step {n} (team {team}, opp {opponent}, seed {seed}): "
                                 f"index {i} py {r1[0][i]!r} c {r2[0][i]!r}")
        if r1[1] != r2[1] or r1[2] != r2[2] or r1[3] != r2[3]:
            raise AssertionError(f"reward/flags differ at step {n}: {r1[1:4]} vs {r2[1:4]}")
        if r1[2] or r1[3]:
            episode_seed += 1000
            o1, _ = py_env.reset(seed=episode_seed)
            o2, _ = c_env.reset(seed=episode_seed)
            assert np.array_equal(o1, o2), f"reset obs differ at step {n}"
    s1 = _inner(py_env).projector.rng.bit_generator.state
    s2 = _inner(c_env).projector.rng.bit_generator.state
    assert s1 == s2, "projector random streams ended in different states"
    return n, t_py, t_c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=12, help="runs (team x opponent x seed)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--config", default="training/configs/live_v9f.json")
    args = ap.parse_args()
    cfg = load_config(ROOT / args.config)
    cases = []
    opponents = ("policy", "chaser_strong", "keeper", "chaser")
    for i in range(args.episodes):
        cases.append(("orange" if i % 2 == 0 else "blue", opponents[i % len(opponents)], 900 + i))
    total = 0
    tp = tc = 0.0
    for team, opp, seed in cases:
        n, a, b = run(cfg, team, opp, seed, args.steps)
        total += n; tp += a; tc += b
        print(f"OK  team {team:<6} opp {opp:<13} seed {seed}: {n} steps identical", flush=True)
    # the other bridge modes (not used by V9f, but supported)
    for modes in (("velocity", "window"), ("window", "window"), ("velocity", "frame")):
        n, _a, _b = run(cfg, "orange", "policy", 990, min(args.steps, 1500), modes=modes)
        print(f"OK  modes {modes}: {n} steps identical", flush=True)
    print(f"ALL IDENTICAL: {total} steps.  step time python {tp:.1f}s, with C++ engine {tc:.1f}s "
          f"(x{tp / max(tc, 1e-9):.2f} on these env steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
