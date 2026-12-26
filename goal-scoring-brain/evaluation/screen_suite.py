"""Independent evaluation suite for GSB Training V1.

This suite is **separate from the training matches**.  It never updates the
model weights; it only loads a checkpoint and plays.

What is measured
----------------
* wins / losses / draws, goals for / against, own goals
* shot usage by type (Red / Gold / Purple) and the shot success rate
* defensive blocks (a touch that stops a ball heading at the own goal)
* the rejected-move rate (mashed jumps / boosts)
* the completion rate: matches that reached a terminal state without the agent
  stalling (its position not changing for a long time) or collapsing
* baselines: an untrained (random) Action V2 policy and the rule based
  ScriptedBot, played against exactly the same opponents

Usage::

    python evaluation/action_v2_suite.py --checkpoint training_artifacts/checkpoints/best_v1.npz --matches 120
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.screen_env import ScreenEnv  # noqa: E402
from actions.v2 import ActionV2  # noqa: E402
from training.opponents import make_opponent  # noqa: E402
from training.ppo import load_checkpoint  # noqa: E402

STALL_EPS_CM = 2.0
STALL_STEPS = 45
DEFAULT_OPPONENTS = ("scripted", "chaser_weak", "chaser", "chaser_strong", "keeper")


class RandomPolicy:
    """Uniform random Action V3 policy (the 'before training' baseline)."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(
            [
                int(self.rng.integers(0, 3)),   # drive
                int(self.rng.integers(0, 2)),   # jump
                int(self.rng.integers(0, 2)),   # boost
                int(self.rng.integers(0, 5)),   # dodge (screen frame)
            ],
            dtype=np.int64,
        )


class ScriptedPolicy:
    """The rule based ScriptedBot used as the agent (the reference baseline).

    The vendored bot speaks Action V2 (a car-frame flip with eight
    directions); the screen environment speaks Action V3 (a screen-frame
    dodge with four directions).  The conversion rotates the bot's flip into
    the screen frame and snaps it to the nearest of the four directions the
    stick can express - exactly the degradation the real keyboard has.
    """

    needs_env = True

    def __init__(self, team: str, seed: int = 0):
        self.team = team
        self.bot = make_opponent("scripted", team, 1.0)

    def act(self, env: Any) -> np.ndarray:
        action = np.asarray(self.bot.act(env), dtype=np.int64).reshape(-1)
        drive = int(action[0])
        jump = int(action[1])
        boost = int(action[2])
        flip = int(action[3])
        if len(action) < 4:
            return np.asarray([drive, jump, boost, 0], dtype=np.int64)
        fx, fy = ActionV2.flip_directions[flip]
        car = env.agent_car
        angle = float(getattr(car, "angle", 0.0))
        fwd = (math.cos(angle), math.sin(angle))
        up = (-math.sin(angle), math.cos(angle))
        sx = fx * fwd[0] + fy * fwd[1]
        sy = fx * up[0] + fy * up[1]
        # snap to the nearest of: neutral, up, right, down, left
        if abs(sx) < 1e-6 and abs(sy) < 1e-6:
            index = 0
        elif abs(sx) >= abs(sy):
            index = 2 if sx > 0 else 4
        else:
            index = 1 if sy > 0 else 3
        return np.asarray([drive, jump, boost, index], dtype=np.int64)


class TrainedPolicy:
    """The trained policy, loaded from a checkpoint."""

    def __init__(self, checkpoint: Path, greedy: bool = True):
        rng = np.random.default_rng(0)
        self.policy, _optimiser, self.normaliser, self.meta = load_checkpoint(
            checkpoint, rng
        )
        self.rng = np.random.default_rng(12345)
        self.greedy = greedy

    def act(self, obs: np.ndarray) -> np.ndarray:
        batch = self.normaliser.normalise(obs[None, :])
        actions, _l, _e, _v = self.policy.act(batch, self.rng, greedy=self.greedy)
        return actions[0]


def _match_plan(matches: int, opponents: tuple[str, ...]) -> list[dict[str, Any]]:
    """A deterministic, balanced plan of matches."""
    arenas = ("basic", "longfield")
    teams = ("blue", "orange")
    plan: list[dict[str, Any]] = []
    for i in range(matches):
        plan.append(
            {
                "opponent": opponents[i % len(opponents)],
                "arena": arenas[(i // len(opponents)) % len(arenas)],
                "team": teams[(i // (len(opponents) * len(arenas))) % len(teams)],
                "seed": 1000 + i,
            }
        )
    return plan


def play_match(
    agent: Any,
    opponent: str,
    arena: str,
    team: str,
    seed: int,
    episode_seconds: float = 30.0,
    max_goals: int = 2,
    greedy: bool = True,
) -> dict[str, Any]:
    env = ScreenEnv(
        arena=arena,
        team=team,
        opponent="none" if opponent == "none" else opponent,
        episode_seconds=episode_seconds,
        max_goals=max_goals,
    )
    obs, _info = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 7)
    done = False
    steps = 0
    total_reward = 0.0
    stall_steps = 0
    last_pos = env.agent_car.to_cm()[:2]
    agent_shots = {"red": 0, "gold": 0, "purple": 0}
    agent_shots_ok = {"red": 0, "gold": 0, "purple": 0}
    agent_shots_attempted = 0
    blocks = 0
    rejected = 0
    own_goals = 0
    goals_for = 0
    goals_against = 0
    completed = False

    while not done:
        if hasattr(agent, "act") and getattr(agent, "needs_env", False):
            action = agent.act(env)
        else:
            action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        steps += 1

        pos = env.agent_car.to_cm()[:2]
        if math.hypot(pos[0] - last_pos[0], pos[1] - last_pos[1]) < STALL_EPS_CM:
            stall_steps += 1
        else:
            stall_steps = 0
        last_pos = pos

        for event in info.get("shot_events", []):
            if str(event.get("team")) != env.agent_team:
                continue
            agent_shots_attempted += 1
            if event.get("executed"):
                key = event.get("shot_type", "none")
                if key in agent_shots:
                    agent_shots[key] += 1
                if event.get("success"):
                    if key in agent_shots_ok:
                        agent_shots_ok[key] += 1
        mech = info.get("mechanics", {}).get(env.agent_team, {})
        rejected += int(mech.get("rejected_jumps", 0))
        rejected += int(mech.get("rejected_boosts", 0))
        rb = info.get("reward_breakdown", {})
        if rb.get("defence", 0.0) > 0.0:
            blocks += 1
        if info.get("own_goal"):
            own_goals += 1
        if info.get("goal"):
            if info.get("scorer") == env.agent_team:
                goals_for += 1
            else:
                goals_against += 1
        done = bool(terminated or truncated)

    agent_score = env.score[env.agent_team]
    opponent_score = env.score[env.opponent_team]
    completed = done and steps < env.max_steps + 5
    return {
        "opponent": opponent,
        "arena": arena,
        "team": team,
        "outcome": "win" if agent_score > opponent_score else (
            "loss" if agent_score < opponent_score else "draw"
        ),
        "goals_for": agent_score,
        "goals_against": opponent_score,
        "own_goals": own_goals,
        "steps": steps,
        "total_reward": total_reward,
        "shots_executed": sum(agent_shots.values()),
        "shots_attempted": agent_shots_attempted,
        "shots_by_type": agent_shots,
        "shots_ok_by_type": agent_shots_ok,
        "blocks": blocks,
        "rejected_moves": rejected,
        "stalled": stall_steps >= STALL_STEPS,
        "completed": completed,
        "final_pos": [round(env.agent_car.to_cm()[0], 1), round(env.agent_car.to_cm()[1], 1)],
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    wins = sum(1 for r in rows if r["outcome"] == "win")
    losses = sum(1 for r in rows if r["outcome"] == "loss")
    draws = sum(1 for r in rows if r["outcome"] == "draw")
    shots = sum(r["shots_executed"] for r in rows)
    shots_ok = sum(sum(r["shots_ok_by_type"].values()) for r in rows)
    by_opponent: dict[str, Any] = {}
    for opponent in sorted({r["opponent"] for r in rows}):
        subset = [r for r in rows if r["opponent"] == opponent]
        w = sum(1 for r in subset if r["outcome"] == "win")
        l = sum(1 for r in subset if r["outcome"] == "loss")
        d = sum(1 for r in subset if r["outcome"] == "draw")
        by_opponent[opponent] = {
            "matches": len(subset),
            "wins": w,
            "losses": l,
            "draws": d,
            "win_rate": w / len(subset) if subset else 0.0,
            "goals_for": sum(r["goals_for"] for r in subset),
            "goals_against": sum(r["goals_against"] for r in subset),
            "own_goals": sum(r["own_goals"] for r in subset),
        }
    by_arena: dict[str, Any] = {}
    for arena in sorted({r["arena"] for r in rows}):
        subset = [r for r in rows if r["arena"] == arena]
        w = sum(1 for r in subset if r["outcome"] == "win")
        by_arena[arena] = {
            "matches": len(subset),
            "wins": w,
            "win_rate": w / len(subset) if subset else 0.0,
            "goals_for": sum(r["goals_for"] for r in subset),
            "goals_against": sum(r["goals_against"] for r in subset),
        }
    by_team: dict[str, Any] = {}
    for team in sorted({r["team"] for r in rows}):
        subset = [r for r in rows if r["team"] == team]
        w = sum(1 for r in subset if r["outcome"] == "win")
        by_team[team] = {
            "matches": len(subset),
            "wins": w,
            "win_rate": w / len(subset) if subset else 0.0,
        }
    shots_by_type: dict[str, int] = {"red": 0, "gold": 0, "purple": 0}
    shots_ok_by_type: dict[str, int] = {"red": 0, "gold": 0, "purple": 0}
    for r in rows:
        for k, v in r["shots_by_type"].items():
            shots_by_type[k] = shots_by_type.get(k, 0) + v
        for k, v in r["shots_ok_by_type"].items():
            shots_ok_by_type[k] = shots_ok_by_type.get(k, 0) + v
    total_steps = sum(r["steps"] for r in rows)
    return {
        "matches": n,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / n if n else 0.0,
        "goals_for": sum(r["goals_for"] for r in rows),
        "goals_against": sum(r["goals_against"] for r in rows),
        "own_goals": sum(r["own_goals"] for r in rows),
        "shots_executed": shots,
        "shots_attempted": sum(r["shots_attempted"] for r in rows),
        "shot_success_rate": (shots_ok / shots) if shots else 0.0,
        "shots_by_type": shots_by_type,
        "shots_ok_by_type": shots_ok_by_type,
        "blocks": sum(r["blocks"] for r in rows),
        "rejected_moves": sum(r["rejected_moves"] for r in rows),
        "rejected_moves_per_step": (
            sum(r["rejected_moves"] for r in rows) / total_steps if total_steps else 0.0
        ),
        "stalled_matches": sum(1 for r in rows if r["stalled"]),
        "completed_matches": sum(1 for r in rows if r["completed"]),
        "completion_rate": (
            sum(1 for r in rows if r["completed"]) / n if n else 0.0
        ),
        "mean_episode_return": float(np.mean([r["total_reward"] for r in rows])) if rows else 0.0,
        "mean_episode_length": float(np.mean([r["steps"] for r in rows])) if rows else 0.0,
        "by_opponent": by_opponent,
        "by_arena": by_arena,
        "by_team": by_team,
    }


def evaluate(
    agent: Any,
    matches: int,
    opponents: tuple[str, ...],
    episode_seconds: float = 30.0,
    max_goals: int = 2,
    label: str = "agent",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    plan = _match_plan(matches, opponents)
    rows: list[dict[str, Any]] = []
    for entry in plan:
        rows.append(
            play_match(
                agent,
                entry["opponent"],
                entry["arena"],
                entry["team"],
                entry["seed"],
                episode_seconds=episode_seconds,
                max_goals=max_goals,
            )
        )
    summary = summarise(rows)
    summary["label"] = label
    return summary, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "training_artifacts" / "checkpoints" / "best_v1.npz",
    )
    parser.add_argument("--matches", type=int, default=120)
    parser.add_argument("--episode-seconds", type=float, default=30.0)
    parser.add_argument("--max-goals", type=int, default=2)
    parser.add_argument("--opponents", type=str, default=",".join(DEFAULT_OPPONENTS))
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "evaluation_artifacts" / "action_v2_evaluation.json",
    )
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args()

    opponents = tuple(o.strip() for o in args.opponents.split(",") if o.strip())
    results: dict[str, Any] = {
        "schema": "gsb.training_v2.screen_evaluation.v1",
        "checkpoint": str(args.checkpoint),
        "matches": args.matches,
        "opponents": list(opponents),
        "episode_seconds": args.episode_seconds,
        "max_goals": args.max_goals,
    }

    t0 = time.perf_counter()
    if args.checkpoint.is_file():
        agent = TrainedPolicy(args.checkpoint)
        summary, rows = evaluate(
            agent, args.matches, opponents, args.episode_seconds, args.max_goals,
            label="trained",
        )
        results["trained"] = summary
        results["trained_rows"] = rows
    else:
        print(f"checkpoint not found: {args.checkpoint}")

    if not args.skip_baselines:
        rng = np.random.default_rng(0)
        random_agent = RandomPolicy(seed=0)
        summary, rows = evaluate(
            random_agent, max(20, args.matches // 4), opponents,
            args.episode_seconds, args.max_goals, label="random",
        )
        results["baseline_random"] = summary
        results["baseline_random_rows"] = rows

        scripted = ScriptedPolicy("blue", 0)
        summary, rows = evaluate(
            scripted, max(20, args.matches // 4), opponents,
            args.episode_seconds, args.max_goals, label="scripted",
        )
        results["baseline_scripted"] = summary
        results["baseline_scripted_rows"] = rows

    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for key in ("trained", "baseline_random", "baseline_scripted"):
        if key in results:
            s = results[key]
            print(
                f"{key:18s} matches={s['matches']:4d} "
                f"W/L/D={s['wins']}/{s['losses']}/{s['draws']} "
                f"win_rate={s['win_rate']:.3f} "
                f"goals={s['goals_for']}:{s['goals_against']} "
                f"shots={s['shots_executed']} "
                f"shot_ok={s['shot_success_rate']:.3f} "
                f"own_goals={s['own_goals']} "
                f"blocks={s['blocks']} "
                f"completed={s['completion_rate']:.3f}"
            )
    print(f"written: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
