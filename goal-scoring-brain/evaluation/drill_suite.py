"""Drill suite: how well a checkpoint saves and scores high balls (GSB-DRILLS.md).

Every episode starts from a drill of the checked table
(training/drills/scfield_drills.json) and lasts ``--episode-seconds``
(default 5 s; the first goal ends it), under the live conditions of the
strength suite (10 Hz, delays, lost frames, stops, window heading), the
agent in the live colour (orange).

* ``save_air`` / ``save_ramp`` - success = no goal against.  Played against
  ``none`` (the save alone) and ``chaser_strong`` (an attacker follows the
  ball up);
* ``attack_high`` / ``attack_ramp`` - success = a goal for.  Played against
  ``none`` (the shot alone) and ``keeper`` (a defended goal).

The same seeds for every checkpoint (paired).  Numbers only.

    python evaluation/drill_suite.py --ckpt it6000=.../iter_006000.npz --episodes 40 --workers 2 \
        --out evaluation_artifacts/drills/it6000.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.deterministic_eval import EvalProtocol  # noqa: E402
from evaluation.strength_suite import LIVE  # noqa: E402

DRILLS: dict[str, tuple[str, tuple[str, ...]]] = {
    "save_air": ("save", ("none", "chaser_strong")),
    "save_ramp": ("save", ("none", "chaser_strong")),
    "attack_high": ("attack", ("none", "keeper")),
    "attack_ramp": ("attack", ("none", "keeper")),
}

_AGENTS: dict[str, Any] = {}


def _play(job: tuple) -> tuple:
    from evaluation.deterministic_eval import CheckpointAgent, play_episode

    key, agent_path, protocol, opponent, seed = job
    if agent_path not in _AGENTS:
        _AGENTS[agent_path] = CheckpointAgent(Path(agent_path))
    row = play_episode(_AGENTS[agent_path], protocol, opponent, "orange", seed)
    return key, {k: row[k] for k in ("goals_for", "goals_against", "touches", "saves",
                                      "max_ball_height_cm", "steps")}


def summarise(kind: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ok = sum((r["goals_against"] == 0) if kind == "save" else (r["goals_for"] > 0) for r in rows)
    return {"episodes": n, "success": ok, "success_rate": round(ok / max(1, n), 3),
            "touched_rate": round(sum(r["touches"] > 0 for r in rows) / max(1, n), 3),
            "goals_for": sum(r["goals_for"] for r in rows),
            "goals_against": sum(r["goals_against"] for r in rows)}


def run(ckpts: dict[str, str], episodes: int, base_seed: int, workers: int,
        episode_seconds: float) -> dict[str, Any]:
    base = EvalProtocol(**dict(LIVE, episode_seconds=float(episode_seconds), max_goals=1),
                        opponents=("none",), episodes_per_opponent=episodes, base_seed=base_seed,
                        random_start_prob=1.0)
    seeds = [base_seed + i for i in range(episodes)]
    jobs = []
    for label, path in ckpts.items():
        for drill, (_kind, opponents) in DRILLS.items():
            proto = replace(base, start_scenarios=((drill, 1.0),))
            for opp in opponents:
                for s in seeds:
                    jobs.append(((label, drill, opp, s), path, proto, opp, s))
    t0 = time.perf_counter()
    results: dict[tuple, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, (key, row) in enumerate(pool.map(_play, jobs, chunksize=4)):
            results[key] = row
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)} episodes ({time.perf_counter() - t0:.0f} s)", flush=True)
    out: dict[str, Any] = {"schema": "gsb.drill_suite.v1", "checkpoints": ckpts, "episodes": episodes,
                           "base_seed": base_seed, "episode_seconds": episode_seconds,
                           "elapsed_s": round(time.perf_counter() - t0, 1), "results": {}}
    for label in ckpts:
        res: dict[str, Any] = {}
        for drill, (kind, opponents) in DRILLS.items():
            res[drill] = {opp: summarise(kind, [results[(label, drill, opp, s)] for s in seeds])
                          for opp in opponents}
        saves = [results[(label, d, o, s)] for d in ("save_air", "save_ramp")
                 for o in DRILLS[d][1] for s in seeds]
        attacks = [results[(label, d, o, s)] for d in ("attack_high", "attack_ramp")
                   for o in DRILLS[d][1] for s in seeds]
        res["defence_all"] = summarise("save", saves)
        res["attack_all"] = summarise("attack", attacks)
        out["results"][label] = res
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", required=True, help="label=path")
    ap.add_argument("--episodes", type=int, default=40, help="episodes per drill and opponent")
    ap.add_argument("--base-seed", type=int, default=52000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--episode-seconds", type=float, default=5.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    ckpts = {}
    for item in args.ckpt:
        label, path = item.split("=", 1)
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        if not p.is_file():
            print(f"missing checkpoint: {p}")
            return 2
        ckpts[label] = str(p.resolve())
    out = run(ckpts, args.episodes, args.base_seed, args.workers, args.episode_seconds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for label, res in out["results"].items():
        line = " | ".join(f"{d} " + "/".join(f"{o}:{res[d][o]['success_rate']:.2f}" for o in DRILLS[d][1])
                          for d in DRILLS)
        print(f"{label}: defence {res['defence_all']['success_rate']:.3f}  "
              f"attack {res['attack_all']['success_rate']:.3f}  ({line})")
    print("written", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
