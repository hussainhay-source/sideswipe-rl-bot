"""Select the best checkpoint using the *independent* evaluation suite.

The training loop keeps a quick "best" checkpoint from its own periodic
evaluation, but the final model that ships must be chosen on the independent
evaluation suite - the same one that produces the report numbers.

Rules
-----
* Every checkpoint is evaluated; nothing is deleted.
* ``best_v1.npz`` is only replaced when a candidate **beats** the recorded
  score of the current best.  A worse model never overwrites a better one.
* The full ranking is written to ``checkpoint_index.json`` so every candidate
  and its score stay on disk.

Usage::

    python scripts/select_best_checkpoint.py --matches 60
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.action_v2_suite import (  # noqa: E402
    DEFAULT_OPPONENTS,
    TrainedPolicy,
    evaluate,
)

ARTIFACT_DIR = ROOT / "training_artifacts"
CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"
INDEX_PATH = ARTIFACT_DIR / "checkpoint_index.json"


def score_of(summary: dict[str, Any]) -> float:
    """A single scalar used to rank the checkpoints.

    Win rate dominates, then the goal difference, then the shot success rate.
    """
    goal_diff = summary["goals_for"] - summary["goals_against"]
    return (
        summary["win_rate"] * 100.0
        + goal_diff * 0.5
        + summary["shot_success_rate"] * 2.0
        - summary["own_goals"] * 0.5
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--matches", type=int, default=60)
    parser.add_argument("--episode-seconds", type=float, default=20.0)
    parser.add_argument("--max-goals", type=int, default=2)
    parser.add_argument("--opponents", type=str, default=",".join(DEFAULT_OPPONENTS))
    parser.add_argument("--best-name", type=str, default="best_v1.npz")
    parser.add_argument(
        "--best-dir",
        type=Path,
        default=None,
        help="Where the selected best checkpoint is written (default: --checkpoint-dir).",
    )
    parser.add_argument("--index", type=Path, default=INDEX_PATH)
    parser.add_argument("--pattern", type=str, default="iter_*.npz")
    args = parser.parse_args()

    opponents = tuple(o.strip() for o in args.opponents.split(",") if o.strip())
    candidates = sorted(args.checkpoint_dir.glob(args.pattern))
    if not candidates:
        print(f"no checkpoints found in {args.checkpoint_dir}")
        return 1

    index: dict[str, Any] = {"candidates": [], "best": None}
    if args.index.is_file():
        try:
            index = json.loads(args.index.read_text(encoding="utf-8"))
        except Exception:
            index = {"candidates": [], "best": None}
    # Never lose a previous result: the new candidates are merged into the
    # existing ranking instead of replacing it.
    previous_candidates = {
        item["checkpoint"]: item for item in index.get("candidates", [])
    }

    t0 = time.perf_counter()
    results = []
    for path in candidates:
        agent = TrainedPolicy(path)
        summary, _rows = evaluate(
            agent,
            args.matches,
            opponents,
            args.episode_seconds,
            args.max_goals,
            label=path.stem,
        )
        score = score_of(summary)
        results.append(
            {
                "checkpoint": path.name,
                "path": str(path),
                "score": round(score, 4),
                "matches": summary["matches"],
                "wins": summary["wins"],
                "losses": summary["losses"],
                "draws": summary["draws"],
                "win_rate": summary["win_rate"],
                "goals_for": summary["goals_for"],
                "goals_against": summary["goals_against"],
                "own_goals": summary["own_goals"],
                "shots_executed": summary["shots_executed"],
                "shot_success_rate": summary["shot_success_rate"],
                "completion_rate": summary["completion_rate"],
                "mean_episode_return": summary["mean_episode_return"],
            }
        )
        print(
            f"{path.name:28s} score={score:7.3f} "
            f"W/L/D={summary['wins']}/{summary['losses']}/{summary['draws']} "
            f"win={summary['win_rate']:.3f} "
            f"goals={summary['goals_for']}:{summary['goals_against']}",
            flush=True,
        )

    merged = dict(previous_candidates)
    for item in results:
        merged[item["checkpoint"]] = item
    ranking = sorted(merged.values(), key=lambda r: r["score"], reverse=True)
    index["candidates"] = ranking
    best = ranking[0]
    previous = index.get("best") or {}
    previous_score = float(previous.get("score", -1e9))
    best_dir = args.best_dir or args.checkpoint_dir
    best_path = best_dir / args.best_name
    replaced = False
    if best["score"] > previous_score:
        best_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best["path"], best_path)
        index["best"] = best
        replaced = True
        print(
            f"best checkpoint updated: {best['checkpoint']} "
            f"(score {best['score']:.3f} > {previous_score:.3f}) -> {best_path}"
        )
    else:
        print(
            f"kept the existing best checkpoint "
            f"(score {previous_score:.3f} >= {best['score']:.3f})"
        )
        index["best"] = previous
    index["evaluated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    index["matches_per_candidate"] = args.matches
    index["opponents"] = list(opponents)
    index["elapsed_s"] = round(time.perf_counter() - t0, 1)
    args.index.parent.mkdir(parents=True, exist_ok=True)
    args.index.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written: {args.index}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
