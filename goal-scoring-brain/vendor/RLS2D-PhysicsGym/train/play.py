"""Watch a trained (or random) policy play Sideswipe.

Examples::

    python train/play.py --render ansi
    python train/play.py --weights train/policy.npz --render human
    python train/play.py --random --render ansi
    python train/play.py --scripted --arena basic --render none
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sideswipe.env import SideswipeEnv  # noqa: E402
from sideswipe.policy import Policy  # noqa: E402


def clear():
    os.system("cls" if os.name == "nt" else "clear")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join("train", "policy.npz"))
    ap.add_argument("--render", default="ansi", choices=["ansi", "human", "none"])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--frame-skip", type=int, default=3)
    ap.add_argument("--opponent", default="none", choices=["none", "scripted"])
    ap.add_argument("--arena", default="longfield", choices=["basic", "longfield"])
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--scripted", action="store_true",
                    help="play with the heuristic baseline bot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    env = SideswipeEnv(
        action_mode="box",
        opponent=args.opponent,
        episode_seconds=args.seconds,
        frame_skip=args.frame_skip,
        render_mode="ansi" if args.render == "ansi" else None,
        arena=args.arena,
    )

    policy = None
    bot = None
    if args.scripted:
        from sideswipe.baseline import ScriptedBot

        bot = ScriptedBot("blue")
        print("using the scripted baseline bot")
    elif not args.random:
        if os.path.exists(args.weights):
            policy = Policy(env.observation_space.shape[0])
            policy.load(args.weights)
            print(f"loaded {args.weights}")
        else:
            from sideswipe.baseline import ScriptedBot

            bot = ScriptedBot("blue")
            print(f"no weights at {args.weights}, using the scripted baseline bot")

    renderer = None
    if args.render == "human":
        try:
            from sideswipe.render import MatplotlibRenderer

            renderer = MatplotlibRenderer(env)
        except Exception as exc:  # pragma: no cover
            print("matplotlib renderer unavailable:", exc)
            env.render_mode = "ansi"

    rng = np.random.default_rng(args.seed)
    delay = 1.0 / max(1.0, args.fps)

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        while not done:
            if policy is not None:
                action = policy.act(obs, deterministic=True)
            elif bot is not None:
                action = bot.act(env)
            else:
                action = rng.uniform(-1, 1, size=4)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if renderer is not None:
                renderer.update(env)
                time.sleep(0.0)
            elif env.render_mode == "ansi":
                clear()
                print(env.render())
                time.sleep(max(0.0, env.frame_skip / 30.0 * 0.5))

        print(f"episode {ep + 1}: blue {info['score']['blue']} - {info['score']['orange']} orange")

    if renderer is not None:
        renderer.close()


if __name__ == "__main__":
    main()
