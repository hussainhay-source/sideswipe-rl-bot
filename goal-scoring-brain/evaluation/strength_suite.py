"""Strength suite: which checkpoint is really stronger (GSB-STRENGTH-SUITE.md).

Two parts, all under the live conditions of Training V3 (10 Hz decisions,
0-3 step observation delay, <= 30 % lost frames, control stops <= 50 %,
window heading), the agent in the live colour (orange), 30 s episodes:

A. against the strongest scripted bots (chaser_strong, chaser, keeper), from
   the kickoff and from sampled game situations (defence / open / aerial);
B. head-to-head: every checkpoint against every other one, both seats (each
   plays orange against the other), half kickoffs and half situations; the
   results give a Bradley-Terry (Elo) rating anchored at the first
   checkpoint = 1000.

Every episode is seeded; the same seeds are used for every checkpoint, so the
comparison is paired.  Numbers only.

    python evaluation/strength_suite.py --ckpt base=deployed_models/.../policy.npz \
        --ckpt it800=training_runs/.../iter_000800.npz --episodes 24 --workers 4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.deterministic_eval import EvalProtocol  # noqa: E402

LIVE = dict(arena="scfield", episode_seconds=30.0, max_goals=2, greedy=True, teams=("orange",),
            paired=False, action_repeat=3, obs_delay_max_steps=3, obs_drop_max=0.3,
            heading_mode="window", velocity_mode="frame",
            # 2026-12-11: live control stops measured over 7 matches = 14.4 % of the
            # frames that wanted input; U[0, 0.3] per episode has a 15 % mean
            # (before: 0.5, a 25 % mean)
            stop_frac_max=0.3,
            # GSB-TRAINING-V5.md: the opponent's seat (sim blue) is mirrored, so
            # head-to-head compares two players of the same game
            mirror_blue=True,
            # the opponent snapshot decides at the agent's 10 Hz
            opponent_decide_every=3,
            # GSB-GROUND-LINE.md (2026-12-10): the ground line as the live S.C.
            # Field calibration measures it (comparisons before this date used
            # the car-edge mode)
            absolute_ground=True)
SCRIPTED = ("chaser_strong", "chaser", "keeper")

_AGENTS: dict[str, Any] = {}


def _play(job: tuple) -> tuple:
    """One episode in a worker: (key, agent_path, protocol, opponent, seed)."""
    from evaluation.deterministic_eval import CheckpointAgent, play_episode

    key, agent_path, protocol, opponent, seed = job
    if agent_path not in _AGENTS:
        _AGENTS[agent_path] = CheckpointAgent(Path(agent_path))
    row = play_episode(_AGENTS[agent_path], protocol, opponent, "orange", seed)
    return key, row


def _score(row: dict[str, Any]) -> float:
    return {"win": 1.0, "draw": 0.5, "loss": 0.0}[row["outcome"]]


def _summ(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    s = [_score(r) for r in rows]
    mean = float(np.mean(s)) if s else 0.0
    se = float(np.std(s, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {
        "games": n,
        "wins": sum(r["outcome"] == "win" for r in rows),
        "draws": sum(r["outcome"] == "draw" for r in rows),
        "losses": sum(r["outcome"] == "loss" for r in rows),
        "goals_for": sum(r["goals_for"] for r in rows),
        "goals_against": sum(r["goals_against"] for r in rows),
        "own_goals": sum(r["own_goals"] for r in rows),
        "touches_per_game": round(sum(r["touches"] for r in rows) / max(1, n), 1),
        "score": round(mean, 3),
        "score_ci95": [round(mean - 1.96 * se, 3), round(mean + 1.96 * se, 3)],
    }


def bradley_terry(names: list[str], pair_scores: dict[tuple[str, str], tuple[float, int]],
                  anchor: str, iters: int = 2000) -> dict[str, float]:
    """Elo ratings from (score, games) of i against j; anchor = 1000.
    A half-game prior against the anchor's level keeps unbeaten records finite."""
    r = {n: 0.0 for n in names}
    for _ in range(iters):
        for i in names:
            num = den = 0.0
            for j in names:
                if i == j or (i, j) not in pair_scores:
                    continue
                s, g = pair_scores[(i, j)]
                p = 1.0 / (1.0 + 10 ** ((r[j] - r[i]) / 400.0))
                num += s - g * p
                den += g * p * (1.0 - p)
            num += 0.5 - 1.0 / (1.0 + 10 ** ((r[anchor] - r[i]) / 400.0))   # prior
            den += 0.25
            r[i] += 400.0 / math.log(10) * num / max(den, 1e-9) * 0.5
        shift = r[anchor]
        r = {k: v - shift for k, v in r.items()}
    return {k: round(1000.0 + v, 1) for k, v in r.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", required=True, help="label=path (first = rating anchor)")
    ap.add_argument("--episodes", type=int, default=24, help="episodes per pairing and start type")
    ap.add_argument("--base-seed", type=int, default=31000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-scripted", action="store_true")
    ap.add_argument("--skip-h2h", action="store_true")
    ap.add_argument("--focus", default=None,
                    help="label: only this checkpoint plays the scripted bots, and only its pairings "
                         "are played head-to-head (the automatic comparison)")
    ap.add_argument("--episode-seconds", type=float, default=30.0,
                    help="match length (V4 trains 120 s matches)")
    ap.add_argument("--max-goals", type=int, default=2, help="goals that end a match early")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    ckpts: dict[str, str] = {}
    for item in args.ckpt:
        label, path = item.split("=", 1)
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            print(f"missing checkpoint: {p}")
            return 2
        ckpts[label] = str(p.resolve())
    names = list(ckpts)
    conditions = dict(LIVE, episode_seconds=float(args.episode_seconds), max_goals=int(args.max_goals))
    base = EvalProtocol(opponents=SCRIPTED, episodes_per_opponent=args.episodes,
                        base_seed=args.base_seed, **conditions)
    starts = {"kickoff": 0.0, "situations": 1.0}
    seeds = [args.base_seed + i for i in range(args.episodes)]

    jobs: list[tuple] = []
    focus = args.focus
    if focus is not None and focus not in ckpts:
        print(f"--focus {focus!r} is not one of {names}")
        return 2
    scripted_names = [focus] if focus else names

    def h2h_pair(a: str, b: str) -> bool:
        return a != b and (focus is None or focus in (a, b))

    if not args.skip_scripted:
        for name in scripted_names:
            for st, prob in starts.items():
                proto = replace(base, random_start_prob=prob)
                for opp in SCRIPTED:
                    for s in seeds:
                        jobs.append((("A", name, st, opp, s), ckpts[name], proto, opp, s))
    if not args.skip_h2h:
        for a in names:
            for b in names:
                if not h2h_pair(a, b):
                    continue
                for k, s in enumerate(seeds):
                    prob = 0.0 if k % 2 == 0 else 1.0
                    proto = replace(base, random_start_prob=prob)
                    jobs.append((("B", a, b, s), ckpts[a], proto, "ckpt:" + ckpts[b], s))

    t0 = time.perf_counter()
    results: dict[tuple, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for i, (key, row) in enumerate(pool.map(_play, jobs, chunksize=4)):
            results[key] = row
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} episodes ({time.perf_counter() - t0:.0f} s)", flush=True)

    out: dict[str, Any] = {"schema": "gsb.strength_suite.v1", "checkpoints": ckpts,
                           "conditions": conditions, "episodes": args.episodes, "base_seed": args.base_seed,
                           "elapsed_s": round(time.perf_counter() - t0, 1)}
    if not args.skip_scripted:
        part_a: dict[str, Any] = {}
        for name in scripted_names:
            part_a[name] = {}
            for st in starts:
                rows_all = []
                part_a[name][st] = {}
                for opp in SCRIPTED:
                    rows = [results[("A", name, st, opp, s)] for s in seeds]
                    rows_all += rows
                    part_a[name][st][opp] = _summ(rows)
                part_a[name][st]["all"] = _summ(rows_all)
        out["vs_scripted"] = part_a
    if not args.skip_h2h:
        matrix: dict[str, dict[str, Any]] = {}
        pair_scores: dict[tuple[str, str], tuple[float, int]] = {}
        for a in names:
            matrix[a] = {}
            for b in names:
                if not h2h_pair(a, b):
                    continue
                # a's games: a as agent vs b, plus b as agent vs a (mirrored)
                own = [results[("B", a, b, s)] for s in seeds]
                mirrored = [results[("B", b, a, s)] for s in seeds]
                score = sum(_score(r) for r in own) + sum(1.0 - _score(r) for r in mirrored)
                games = len(own) + len(mirrored)
                pair_scores[(a, b)] = (score, games)
                matrix[a][b] = {"score": round(score / games, 3), "games": games,
                                "as_orange": _summ(own)}
        out["head_to_head"] = matrix
        out["elo"] = bradley_terry(names, pair_scores, anchor=names[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))

    if "vs_scripted" in out:
        print("\nvs strongest scripted bots (score: win 1, draw 0.5):")
        for name in scripted_names:
            k, s = out["vs_scripted"][name]["kickoff"]["all"], out["vs_scripted"][name]["situations"]["all"]
            print(f"  {name:>10}: kickoff {k['score']:.3f} (W{k['wins']}/D{k['draws']}/L{k['losses']}, "
                  f"{k['goals_for']}:{k['goals_against']}) | situations {s['score']:.3f} "
                  f"(W{s['wins']}/D{s['draws']}/L{s['losses']}, {s['goals_for']}:{s['goals_against']}, "
                  f"own goals {s['own_goals']})")
    if "elo" in out:
        print("\nhead-to-head Elo (anchor", names[0], "= 1000):")
        for name, r in sorted(out["elo"].items(), key=lambda kv: -kv[1]):
            print(f"  {name:>10}: {r}")
    print(f"\n{out['elapsed_s']} s, written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
