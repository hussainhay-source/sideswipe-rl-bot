"""Train several seeds in parallel and keep the best policy.

REINFORCE on a sparse-reward task is noisy: some seeds converge to "score",
others collapse to "own goal".  This sweeps a handful of seeds concurrently
(each in its own process), evaluates every resulting policy on the same five
deterministic episodes and copies the winner to ``train/policy.npz``.

    python train/sweep.py --seeds 0 1 2 3 --episodes 150
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOALS_RE = re.compile(r"eval: goals (\[[^\]]*\]) returns (\[[^\]]*\])")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--frame-skip", type=int, default=3)
    ap.add_argument("--opponent", default="none", choices=["none", "scripted"])
    ap.add_argument("--out", default=os.path.join(ROOT, "train", "policy.npz"))
    args = ap.parse_args()

    procs = []
    for seed in args.seeds:
        out = os.path.join(ROOT, "train", f"policy_seed{seed}.npz")
        cmd = [
            sys.executable, os.path.join(ROOT, "train", "reinforce.py"),
            "--episodes", str(args.episodes),
            "--seconds", str(args.seconds),
            "--batch", str(args.batch),
            "--frame-skip", str(args.frame_skip),
            "--opponent", args.opponent,
            "--seed", str(seed),
            "--out", out,
            "--quiet",
        ]
        print(f"[sweep] seed {seed} -> {out}")
        procs.append((seed, out, subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )))

    results = []
    for seed, out, proc in procs:
        stdout, _ = proc.communicate()
        match = GOALS_RE.search(stdout or "")
        if match:
            goals = sum(int(x) for x in re.findall(r"\d+", match.group(1)))
            rets = [float(x) for x in re.findall(r"-?\d+\.?\d*", match.group(2))]
            mean_ret = sum(rets) / len(rets) if rets else float("nan")
        else:
            goals, mean_ret = -1, float("nan")
            print(stdout[-2000:])
        results.append((goals, mean_ret, seed, out))
        print(f"[sweep] seed {seed}: goals {goals}/5  mean return {mean_ret:.2f}")

    results.sort(reverse=True)
    best = results[0]
    print(f"\n[sweep] best seed {best[2]}: goals {best[0]}/5, return {best[1]:.2f}")
    shutil.copyfile(best[3], args.out)
    print(f"[sweep] wrote {args.out}")

    for _, _, seed, out in results[1:]:
        try:
            os.remove(out)
        except OSError:
            pass


if __name__ == "__main__":
    main()
