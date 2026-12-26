"""Tiny numpy actor-critic (REINFORCE + learned baseline) for Sideswipe.

No deep-learning framework is required: the environment only needs ``box2d``,
``gymnasium`` and ``numpy``.  The policy is a two-layer tanh MLP with a
diagonal Gaussian head, the baseline is a small MLP trained by regression on
the discounted returns (see :mod:`sideswipe.policy`).

Run::

    python train/reinforce.py --episodes 200 --seconds 20
    python train/play.py --weights train/policy.npz --render ascii

Swap in Stable-Baselines3 if you prefer::

    from sideswipe import SideswipeEnv
    from stable_baselines3 import PPO
    env = SideswipeEnv(action_mode="box", frame_skip=3)
    PPO("MlpPolicy", env, verbose=1).learn(1_000_000)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sideswipe.env import SideswipeEnv  # noqa: E402
from sideswipe.policy import Policy, ValueNet  # noqa: E402


def gae_advantages(rewards, values, last_value, gamma=0.99, lam=0.95):
    """Generalised advantage estimation (one episode at a time)."""
    adv = np.zeros(len(rewards))
    acc = 0.0
    next_val = last_value
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_val - values[t]
        acc = delta + gamma * lam * acc
        adv[t] = acc
        next_val = values[t]
    return adv


def evaluate(env, policy, episodes=5, seed0=1000):
    goals, rets = [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed0 + i)
        done, total = False, 0.0
        while not done:
            obs, r, terminated, truncated, info = env.step(policy.act(obs, deterministic=True))
            total += r
            done = terminated or truncated
        goals.append(info["score"]["blue"])
        rets.append(round(total, 2))
    return goals, rets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--batch", type=int, default=8, help="episodes per update")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--value-lr", type=float, default=3e-3)
    ap.add_argument("--frame-skip", type=int, default=3)
    ap.add_argument("--opponent", default="none", choices=["none", "scripted"])
    ap.add_argument("--arena", default="longfield", choices=["basic", "longfield"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-warm-start", action="store_true",
                    help="do not bias the initial policy towards driving forwards")
    ap.add_argument("--out", default=os.path.join("train", "policy.npz"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    np.random.seed(args.seed)
    env = SideswipeEnv(
        action_mode="box",
        opponent=args.opponent,
        episode_seconds=args.seconds,
        shaping_scale=3.0,
        frame_skip=args.frame_skip,
        arena=args.arena,
    )
    policy = Policy(env.observation_space.shape[0], seed=args.seed)
    value = ValueNet(env.observation_space.shape[0], seed=args.seed + 1)
    if not args.no_warm_start:
        # tiny kick-start: prefer driving forwards, otherwise the untrained
        # Gaussian policy jitters around x=0 and never touches the ball
        policy.params["b3"][0] = 0.9
    for k in policy.opt:
        policy.opt[k].lr = args.lr
    for k in value.opt:
        value.opt[k].lr = args.value_lr

    t0 = time.perf_counter()
    total_steps = 0
    hist, goals_hist = [], []

    for ep in range(1, args.episodes + 1):
        obs_b, act_b, adv_b, tgt_b = [], [], [], []
        ep_returns, ep_goals = [], []

        for k in range(args.batch):
            obs, _ = env.reset(seed=args.seed * 100000 + ep * 100 + k)
            done, total = False, 0.0
            rewards, acts, obss = [], [], []
            terminated = truncated = False
            while not done:
                a = policy.act(obs)
                obs2, r, terminated, truncated, info = env.step(a)
                rewards.append(r)
                acts.append(a)
                obss.append(obs)
                obs = obs2
                total += r
                done = terminated or truncated
            values = value.predict(np.asarray(obss, dtype=np.float64))
            last_value = 0.0 if terminated else float(value.predict(obs)[0])
            ad = gae_advantages(rewards, values, last_value, args.gamma, args.lam)
            obs_b.extend(obss)
            act_b.extend(acts)
            adv_b.extend(ad)
            tgt_b.extend(ad + values)
            ep_returns.append(total)
            ep_goals.append(info["score"]["blue"])
            total_steps += len(rewards)

        obs_arr = np.asarray(obs_b, dtype=np.float64)
        act_arr = np.asarray(act_b, dtype=np.float64)
        adv_arr = np.asarray(adv_b, dtype=np.float64)
        tgt_arr = np.asarray(tgt_b, dtype=np.float64)

        adv = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)
        adv = np.clip(adv, -5.0, 5.0)

        policy.update(obs_arr, act_arr, adv)
        for _ in range(3):
            value.update(obs_arr, tgt_arr)

        mean_ret = float(np.mean(ep_returns))
        hist.append(mean_ret)
        goals_hist.append(int(np.sum(ep_goals)))

        if not args.quiet and (ep <= 5 or ep % 10 == 0):
            elapsed = time.perf_counter() - t0
            print(
                f"ep {ep:4d}  return {mean_ret:8.2f}  (last10 {np.mean(hist[-10:]):8.2f})"
                f"  goals {goals_hist[-1]}/{args.batch}"
                f"  steps {total_steps:7d}  {total_steps/elapsed:6.0f} st/s"
            )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    policy.save(args.out)
    print(f"saved policy -> {args.out}")

    env2 = SideswipeEnv(action_mode="box", opponent=args.opponent,
                        episode_seconds=args.seconds, frame_skip=args.frame_skip,
                        arena=args.arena)
    goals, rets = evaluate(env2, policy)
    print("eval: goals", goals, "returns", rets)


if __name__ == "__main__":
    main()
