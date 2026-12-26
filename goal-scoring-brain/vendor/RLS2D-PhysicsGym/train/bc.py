"""Behaviour cloning from the scripted baseline (a fast, reliable warm start).

REINFORCE from scratch on a sparse goal reward is slow and seed-dependent, so
the bundled pipeline boots the neural policy from the hand-written baseline:

    python train/bc.py --episodes 60 --epochs 400
    python train/reinforce.py --init train/policy.npz --episodes 200

Cloning is not the end goal — it gives the agent a policy that already touches
the ball, so policy-gradient fine-tuning gets a usable reward signal.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sideswipe.baseline import ScriptedBot  # noqa: E402
from sideswipe.env import SideswipeEnv  # noqa: E402
from sideswipe.policy import Policy  # noqa: E402


def collect(env, bot, episodes, seed0=0):
    obs_l, act_l = [], []
    goals = 0
    for i in range(episodes):
        obs, _ = env.reset(seed=seed0 + i)
        done = False
        while not done:
            action = bot.act(env)
            obs_l.append(obs)
            act_l.append(action)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        goals += info["score"]["blue"]
    return np.asarray(obs_l, dtype=np.float64), np.asarray(act_l, dtype=np.float64), goals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--opponent", default="none", choices=["none", "scripted"])
    ap.add_argument("--arena", default="longfield", choices=["basic", "longfield"])
    ap.add_argument("--out", default=os.path.join("train", "policy.npz"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    np.random.seed(args.seed)
    env = SideswipeEnv(
        action_mode="box",
        opponent=args.opponent,
        episode_seconds=args.seconds,
        frame_skip=3,
        shaping_scale=0.0,
        approach_scale=0.0,
        arena=args.arena,
    )
    bot = ScriptedBot("blue")

    obs, act, goals = collect(env, bot, args.episodes, seed0=args.seed * 1000)
    print(f"collected {len(obs)} transitions, teacher scored {goals}/{args.episodes}")

    policy = Policy(env.observation_space.shape[0], seed=args.seed)
    for k in policy.opt:
        policy.opt[k].lr = args.lr

    n = len(obs)
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        idx = rng.permutation(n)
        total = 0.0
        for start in range(0, n, args.batch):
            batch = idx[start:start + args.batch]
            total += policy.regress(obs[batch], act[batch]) * len(batch)
        if epoch == 1 or epoch % 50 == 0:
            print(f"epoch {epoch:4d}  mse {total / n:.5f}")

    # a cloned policy should be nearly deterministic
    policy.params["log_std"][:] = -2.0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    policy.save(args.out)
    print(f"saved cloned policy -> {args.out}")

    eval_env = SideswipeEnv(action_mode="box", opponent=args.opponent,
                            episode_seconds=args.seconds, frame_skip=3,
                            arena=args.arena)
    scored, rets = 0, []
    for i in range(10):
        o, _ = eval_env.reset(seed=5000 + i)
        done, total = False, 0.0
        while not done:
            o, r, te, tr, info = eval_env.step(policy.act(o, deterministic=True))
            total += r
            done = te or tr
        scored += info["score"]["blue"]
        rets.append(round(total, 1))
    print(f"eval: {scored}/10 goals, returns {rets}")


if __name__ == "__main__":
    main()
