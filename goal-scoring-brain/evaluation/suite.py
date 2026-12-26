"""Reproducible evaluation suite for MatchEnv / Observation / Action / Reward V1.

The suite runs no learning.  The "agent" policy is the vendored ScriptedBot,
quantized through Action V1, and the opponent is the same ScriptedBot driven by
MatchEnv.  That satisfies the required ScriptedBot-vs-ScriptedBot evaluation
without starting PPO, BC, REINFORCE or self-play.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from Box2D import b2Vec2

from actions.v1 import ACTION_MEANINGS, ActionV1
from envs.match_env import MatchEnv
from observations.v1 import ObservationV1
from project_paths import ensure_vendor_on_path

ensure_vendor_on_path()
from sideswipe.baseline import ScriptedBot  # noqa: E402


class QuantizedScriptedBot:
    """ScriptedBot driven through the same 12-action V1 interface as the agent."""

    def __init__(self, team: str):
        self.bot = ScriptedBot(team)

    def act_dict(self, env: MatchEnv, vehicle=None) -> dict[str, Any]:
        box_action = self.bot.act(env, vehicle or env.opponent_car)
        return ActionV1.to_control(ActionV1.from_box_action(box_action))


@dataclass(frozen=True)
class MatchRecord:
    arena: str
    agent_team: str
    opponent_team: str
    seed: int
    steps: int
    score_agent: int
    score_opponent: int
    outcome: str
    terminated: bool
    truncated: bool
    goal_events: int
    own_goal_events: int
    reward_sum: float
    duration_ms: float
    last_goal: dict[str, Any] | None


def _stats(records: Iterable[MatchRecord]) -> dict[str, Any]:
    rows = list(records)
    n = len(rows)
    if n == 0:
        return {"matches": 0}
    return {
        "matches": n,
        "wins": sum(r.outcome == "win" for r in rows),
        "losses": sum(r.outcome == "loss" for r in rows),
        "draws": sum(r.outcome == "draw" for r in rows),
        "goals_for": sum(r.score_agent for r in rows),
        "goals_against": sum(r.score_opponent for r in rows),
        "goal_events": sum(r.goal_events for r in rows),
        "own_goal_events": sum(r.own_goal_events for r in rows),
        "truncated_matches": sum(r.truncated for r in rows),
        "mean_reward": statistics.fmean(r.reward_sum for r in rows),
        "mean_steps": statistics.fmean(r.steps for r in rows),
        "mean_duration_ms": statistics.fmean(r.duration_ms for r in rows),
    }


def run_scripted_match(
    arena: str,
    agent_team: str,
    *,
    seed: int,
    episode_seconds: float = 45.0,
    max_goals: int = 1,
    kickoff_jitter: float = 120.0,
) -> MatchRecord:
    """Run one complete short match with ScriptedBot on both sides."""
    env = MatchEnv(
        arena=arena,
        team=agent_team,
        opponent="scripted",
        episode_seconds=episode_seconds,
        max_goals=max_goals,
        kickoff_jitter=kickoff_jitter,
        opponent_policy=QuantizedScriptedBot("orange" if agent_team == "blue" else "blue"),
    )
    bot = ScriptedBot(agent_team)
    started = time.perf_counter()
    env.reset(seed=seed)
    reward_sum = 0.0
    goal_events = 0
    own_goal_events = 0
    info: dict[str, Any] = {}
    steps = 0
    for _ in range(env.max_steps + 1):
        action = ActionV1.from_box_action(bot.act(env, env.agent_car))
        obs, reward, terminated, truncated, info = env.step(action)
        reward_sum += reward
        steps = env.steps
        if info.get("goal"):
            goal_events += 1
            if info.get("own_goal"):
                own_goal_events += 1
        if terminated or truncated:
            break
    duration_ms = (time.perf_counter() - started) * 1000.0
    score = info.get("score", env.score)
    outcome = info.get("outcome", env.outcome)
    return MatchRecord(
        arena=arena,
        agent_team=agent_team,
        opponent_team=env.opponent_team,
        seed=seed,
        steps=steps,
        score_agent=int(score[agent_team]),
        score_opponent=int(score[env.opponent_team]),
        outcome=str(outcome),
        terminated=bool(terminated),
        truncated=bool(truncated),
        goal_events=goal_events,
        own_goal_events=own_goal_events,
        reward_sum=float(reward_sum),
        duration_ms=float(duration_ms),
        last_goal=info.get("last_goal"),
    )


def _force_ball_into_goal(env: MatchEnv, defending_team: str) -> tuple:
    gx, _gy = env.arena.goal_centres[defending_team]
    env.ball.transform = (b2Vec2(gx / 100.0, 1.5), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    return env.step([1, 0, 0])


def _own_goal_attempt(arena: str, agent_team: str, seed: int) -> dict[str, Any]:
    """Physically push the ball into the agent's own goal."""
    env = MatchEnv(arena=arena, team=agent_team, opponent="none", episode_seconds=4.0)
    env.reset(seed=seed)
    half = env.half_width
    side = 1.0 if agent_team == "blue" else -1.0
    # For blue, the own goal is left; for orange, it is right.
    ball_x = -half + side * 120.0 if agent_team == "blue" else half - 120.0
    car_x = -half + side * 520.0 if agent_team == "blue" else half - 520.0
    angle = math.pi if agent_team == "blue" else 0.0
    env.cars[agent_team].reset(car_x, 40.0, angle)
    env.ball.transform = (b2Vec2(ball_x / 100.0, 1.5), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True

    final: tuple | None = None
    for _ in range(150):
        # Backward is toward the agent's own goal in team-local Action V1.
        result = env.step([0, 0, 0])
        if result[2] or result[3]:
            final = result
            break
    if final is None:
        return {
            "arena": arena,
            "agent_team": agent_team,
            "passed": False,
            "reason": "no goal within 150 steps",
            "ball_cm": list(env.ball_cm()),
        }
    _obs, reward, terminated, truncated, info = final
    passed = (
        bool(info.get("goal"))
        and bool(info.get("own_goal"))
        and info.get("outcome") == "loss"
        and reward < -9.9
        and info["score"][agent_team] == 0
    )
    return {
        "arena": arena,
        "agent_team": agent_team,
        "passed": bool(passed),
        "reward": float(reward),
        "score": dict(info["score"]),
        "own_goal": bool(info.get("own_goal")),
        "outcome": info.get("outcome"),
        "last_goal": info.get("last_goal"),
    }


def run_protocol_checks() -> dict[str, Any]:
    """Independent checks for own goals, reset, obs/action consistency and farming."""
    own_goals = [
        _own_goal_attempt(arena, team, seed=900 + i)
        for i, (arena, team) in enumerate(
            (("basic", "blue"), ("basic", "orange"), ("longfield", "blue"), ("longfield", "orange"))
        )
    ]

    reset_env = MatchEnv(arena="basic", team="orange", opponent="none", episode_seconds=2.0)
    reset_env.reset(seed=910)
    _force_ball_into_goal(reset_env, "blue")
    reset_obs, reset_info = reset_env.reset(seed=911)
    reset_check = {
        "passed": (
            reset_env.score == {"blue": 0, "orange": 0}
            and reset_env.steps == 0
            and reset_env.outcome == "ongoing"
            and reset_env.agent_car.team == "orange"
            and reset_env.agent_car.to_cm()[0] > 0.0
            and reset_env.opponent_car.to_cm()[0] < 0.0
            and reset_env.observation_space.contains(reset_obs)
        ),
        "score": dict(reset_env.score),
        "steps": reset_env.steps,
        "outcome": reset_env.outcome,
        "agent_team": reset_env.agent_team,
        "info_keys": sorted(reset_info.keys()),
    }

    action_checks = []
    for arena, team in (("basic", "blue"), ("basic", "orange"), ("longfield", "blue"), ("longfield", "orange")):
        env = MatchEnv(arena=arena, team=team, opponent="scripted", episode_seconds=3.0)
        obs, _ = env.reset(seed=920 + len(action_checks))
        result = {
            "arena": arena,
            "agent_team": team,
            "action_space": env.action_space.nvec.tolist(),
            "observation_dimension": int(obs.shape[0]),
            "all_actions_accepted": True,
            "obs_in_space": True,
            "reward_finite": True,
        }
        for action in ACTION_MEANINGS:
            obs, reward, terminated, truncated, info = env.step(action)
            result["all_actions_accepted"] &= "reward_breakdown" in info
            result["obs_in_space"] &= bool(env.observation_space.contains(obs))
            result["reward_finite"] &= math.isfinite(float(reward))
            if terminated or truncated:
                break
        action_checks.append(result)

    farm_env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
    farm_env.reset(seed=930)
    farm_env.ball.transform = (b2Vec2(0.0, 2.0), 0.0)
    farm_env.ball.linearVelocity = b2Vec2(10.0, 0.0)
    farm_env.ball.awake = True
    _obs, farm_reward, _term, _trunc, farm_info = farm_env.step([1, 0, 0])
    anti_farm = {
        "passed": (
            farm_reward == 0.0
            and farm_info["last_touch"] is None
            and farm_info["reward_breakdown"]["shot"] == 0.0
            and farm_info["reward_breakdown"]["progress"] == 0.0
        ),
        "reward": float(farm_reward),
        "last_touch": farm_info["last_touch"],
        "breakdown": farm_info["reward_breakdown"],
    }

    return {
        "own_goal_checks": own_goals,
        "own_goal_checks_passed": all(item["passed"] for item in own_goals),
        "reset_check": reset_check,
        "action_checks": action_checks,
        "action_checks_passed": all(
            item["all_actions_accepted"] and item["obs_in_space"] and item["reward_finite"]
            for item in action_checks
        ),
        "anti_farm_check": anti_farm,
        "anti_farm_passed": bool(anti_farm["passed"]),
    }


def run_suite(
    *,
    matches_per_combo: int = 25,
    episode_seconds: float = 45.0,
    max_goals: int = 1,
    base_seed: int = 20261109,
) -> dict[str, Any]:
    """Run at least 100 short matches across both arenas and both agent teams."""
    combos = [
        ("basic", "blue"),
        ("basic", "orange"),
        ("longfield", "blue"),
        ("longfield", "orange"),
    ]
    if matches_per_combo < 25:
        raise ValueError("matches_per_combo must be >= 25 so the total is >= 100")
    started = time.perf_counter()
    records: list[MatchRecord] = []
    for combo_index, (arena, team) in enumerate(combos):
        for match_index in range(matches_per_combo):
            seed = base_seed + combo_index * 10_000 + match_index
            records.append(
                run_scripted_match(
                    arena,
                    team,
                    seed=seed,
                    episode_seconds=episode_seconds,
                    max_goals=max_goals,
                )
            )
    wall_seconds = time.perf_counter() - started
    total_steps = sum(r.steps for r in records)
    protocol = run_protocol_checks()
    per_combo = {
        f"{arena}/{team}": _stats(r for r in records if r.arena == arena and r.agent_team == team)
        for arena, team in combos
    }
    totals = _stats(records)
    timing = {
        "wall_seconds": wall_seconds,
        "total_steps": total_steps,
        "mean_ms_per_match": 1000.0 * wall_seconds / max(1, len(records)),
        "mean_ms_per_step": 1000.0 * wall_seconds / max(1, total_steps),
        "steps_per_second": total_steps / max(wall_seconds, 1e-9),
        "matches_per_second": len(records) / max(wall_seconds, 1e-9),
    }
    return {
        "schema": "gsb.evaluation.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "policy": {
            "agent": "vendored ScriptedBot quantized through Action V1",
            "opponent": "vendored ScriptedBot",
            "training": "none",
        },
        "parameters": {
            "matches_per_combo": matches_per_combo,
            "total_matches": len(records),
            "episode_seconds": episode_seconds,
            "max_goals": max_goals,
            "base_seed": base_seed,
            "combos": [f"{a}/{t}" for a, t in combos],
        },
        "totals": totals,
        "per_combo": per_combo,
        "timing": timing,
        "protocol_checks": protocol,
        "records": [asdict(record) for record in records],
    }


def write_results(results: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    return destination


def main() -> int:  # pragma: no cover - exercised through scripts/run_evaluation.py
    results = run_suite()
    print(json.dumps(results["totals"], indent=2, ensure_ascii=False))
    print(json.dumps(results["timing"], indent=2, ensure_ascii=False))
    return 0
