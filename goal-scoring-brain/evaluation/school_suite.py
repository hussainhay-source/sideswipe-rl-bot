"""School suite: success rate of a checkpoint in every skills-school drill
(docs/handoff/GSB-SKILLS-SCHOOL.md).

Every episode is one drill at a fixed level (default 3, the target level),
under the live conditions of the strength suite (10 Hz, delays, lost frames,
stops, window heading, live ground line), the agent in the live colour
(orange).  The drill itself ends the episode (success / fail / timeout).

Opponents (scripted, the same for every checkpoint):

* ``keeper`` in the attacking drills (attack, air_run, keep_up);
* ``chaser_strong`` in the defending drills (recover, save, save_counter)
  and in the dribble (a defender that challenges the ball).

The same seeds for every checkpoint (paired).  Numbers only.

    python evaluation/school_suite.py --ckpt it2850=.../iter_002850.npz --episodes 48 --workers 3 \\
        --out evaluation_artifacts/school/it2850.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.skills_school import SCHOOL_DRILLS  # noqa: E402
from evaluation.deterministic_eval import EvalProtocol  # noqa: E402
from evaluation.strength_suite import LIVE  # noqa: E402

OPPONENT = {
    "school_attack": "keeper", "school_recover": "chaser_strong", "school_save": "chaser_strong",
    "school_save_counter": "chaser_strong", "school_air_run": "keeper", "school_keep_up": "keeper",
    "school_dribble": "chaser_strong", "school_real": "chaser_strong", "school_kickoff": "chaser_strong", "school_real_attack": "keeper", "school_dodge": "keeper", "school_aerial_touch": "keeper", "school_aerial_shot": "keeper", "school_power_shot": "keeper",
    "school_shadow": "chaser_strong", "school_clear_shot": "chaser_strong",
}

_AGENTS: dict[str, Any] = {}


def protocol_for(drill: str, level: int, episodes: int, base_seed: int) -> EvalProtocol:
    return EvalProtocol(**dict(LIVE, episode_seconds=30.0, max_goals=99),
                        opponents=(OPPONENT[drill],), episodes_per_opponent=episodes,
                        base_seed=base_seed, random_start_prob=0.0,
                        school={"drill_prob": 1.0, "weights": {drill: 1.0}, "levels": {drill: int(level)}})


def play(agent: Any, protocol: EvalProtocol, opponent: str, seed: int) -> dict[str, Any]:
    from evaluation.deterministic_eval import build_env

    env = build_env(protocol, opponent, "orange", seed)
    obs, _info = env.reset(seed=seed)
    agent.reset(seed, protocol.greedy)
    done, steps, info = False, 0, {}
    while not done:
        obs, _r, term, trunc, info = env.step(agent.act(obs, env))
        steps += 1
        done = bool(term or trunc)
    sch = info.get("school") or {}
    return {"result": sch.get("result", "none"), "touched": bool(sch.get("touched")),
            "saved": bool(sch.get("saved")), "steps": steps}


def _job(job: tuple) -> tuple:
    from evaluation.deterministic_eval import CheckpointAgent

    key, agent_path, protocol, opponent, seed = job
    if agent_path not in _AGENTS:
        _AGENTS[agent_path] = CheckpointAgent(Path(agent_path))
    return key, play(_AGENTS[agent_path], protocol, opponent, seed)


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    return {"episodes": len(rows),
            "success_rate": round(sum(r["result"] == "success" for r in rows) / n, 3),
            "fail_rate": round(sum(r["result"] == "fail" for r in rows) / n, 3),
            "touched_rate": round(sum(r["touched"] for r in rows) / n, 3),
            "saved_rate": round(sum(r["saved"] for r in rows) / n, 3)}


def run(ckpts: dict[str, str], episodes: int, base_seed: int, workers: int, level: int,
        drills: tuple[str, ...] = SCHOOL_DRILLS) -> dict[str, Any]:
    seeds = [base_seed + i for i in range(episodes)]
    jobs = []
    for label, path in ckpts.items():
        for drill in drills:
            proto = protocol_for(drill, level, episodes, base_seed)
            for s in seeds:
                jobs.append(((label, drill, s), path, proto, OPPONENT[drill], s))
    t0 = time.perf_counter()
    results: dict[tuple, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, (key, row) in enumerate(pool.map(_job, jobs, chunksize=4)):
            results[key] = row
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)} episodes ({time.perf_counter() - t0:.0f} s)", flush=True)
    out: dict[str, Any] = {"schema": "gsb.school_suite.v1", "checkpoints": ckpts, "episodes": episodes,
                           "base_seed": base_seed, "level": level, "opponents": OPPONENT,
                           "elapsed_s": round(time.perf_counter() - t0, 1), "results": {}}
    for label in ckpts:
        res = {d: summarise([results[(label, d, s)] for s in seeds]) for d in drills}
        res["mean_success"] = round(sum(res[d]["success_rate"] for d in drills) / len(drills), 3)
        out["results"][label] = res
    return out


def short_line(res: dict[str, Any], drills: tuple[str, ...] = SCHOOL_DRILLS) -> str:
    return " ".join(f"{d[7:]} {res[d]['success_rate']:.2f}" for d in drills)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", required=True, help="label=path")
    ap.add_argument("--episodes", type=int, default=48, help="episodes per drill")
    ap.add_argument("--base-seed", type=int, default=61000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--level", type=int, default=3, choices=(1, 2, 3))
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
    out = run(ckpts, args.episodes, args.base_seed, args.workers, args.level)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for label, res in out["results"].items():
        print(f"{label}: mean {res['mean_success']:.3f}  ({short_line(res)})")
    print("written", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
